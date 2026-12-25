"""Convert HF SmolLM2-135M into the ARC decode files and goldens of DESIGN.md."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import transformers.models.llama.modeling_llama as llama
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

LAYERS, HIDDEN, HEAD_DIM, VOCAB = 30, 576, 64, 49152
EPS, THETA, POSITIONS = 1e-5, 100000.0, 1024
PROMPT = "The capital of France is"
NEW_TOKENS = 64


def bf16_bits(t: torch.Tensor) -> np.ndarray:
    """Round to bfloat16 (nearest even) and return the bit patterns."""
    return t.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


def tiles(w: torch.Tensor) -> np.ndarray:
    """[K, N] float32 -> [K/32, N/32, 1024] bf16 tiles, each as four 16x16 faces."""
    k, n = w.shape
    b = bf16_bits(w).reshape(k // 32, 2, 16, n // 32, 2, 16)
    return b.transpose(0, 3, 1, 4, 2, 5).reshape(k // 32, n // 32, 1024)


def row_tile(v: torch.Tensor) -> np.ndarray:
    """A row-vector tile: v (32 values) in row 0, zeros elsewhere."""
    m = torch.zeros(32, 32)
    m[0] = v
    return tiles(m)[0, 0]


def write_weights(src: Path, out: Path) -> None:
    sd = {k: v.float() for k, v in load_file(src / "model.safetensors").items()}
    emb = sd["model.embed_tokens.weight"]  # [vocab, hidden]
    if "lm_head.weight" in sd:
        assert torch.equal(sd["lm_head.weight"], emb), "expected tied embeddings"

    def layer(l, name):
        return sd[f"model.layers.{l}.{name}"]

    wqkv, wo, wgu, wd = [], [], [], []
    for l in range(LAYERS):
        g1 = layer(l, "input_layernorm.weight")[:, None]
        g2 = layer(l, "post_attention_layernorm.weight")[:, None]
        qkv = torch.cat([layer(l, "self_attn.q_proj.weight").T * 0.125,
                         layer(l, "self_attn.k_proj.weight").T,
                         layer(l, "self_attn.v_proj.weight").T], dim=1)
        wqkv.append(tiles(g1 * qkv).transpose(1, 0, 2))  # [n, k]
        wo.append(tiles(layer(l, "self_attn.o_proj.weight").T).transpose(1, 0, 2))
        gate = tiles(g2 * layer(l, "mlp.gate_proj.weight").T)
        up = tiles(g2 * layer(l, "mlp.up_proj.weight").T)
        wgu.append(np.stack([gate, up]).transpose(2, 0, 1, 3))  # [j, w, k]
        wd.append(tiles(layer(l, "mlp.down_proj.weight").T).transpose(1, 0, 2))

    gf = sd["model.norm.weight"][:, None]
    files = {
        "wqkv.bin": np.stack(wqkv),
        "wo.bin": np.stack(wo),
        "wgu.bin": np.stack(wgu),
        "wd.bin": np.stack(wd),
        "lm_head.bin": tiles(gf * emb.T).transpose(1, 0, 2),
        "embed.bin": bf16_bits(emb),
        "rope.bin": rope_tiles(),
        "ones.bin": bf16_bits(torch.ones(1024)),
    }
    for name, data in files.items():
        data.astype("<u2").tofile(out / name)
        print(f"{name}: {data.nbytes} bytes")


def rope_tiles() -> np.ndarray:
    # The same float32 arithmetic as HF's LlamaRotaryEmbedding, so the tables
    # round to the same bf16 values HF uses.
    inv_freq = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float) / HEAD_DIM))
    pages = []
    for p in range(POSITIONS):
        f = torch.tensor(float(p)) * inv_freq
        cos, sin = f.cos(), f.sin()
        pages += [row_tile(cos), row_tile(-sin), row_tile(sin)]
    return np.stack(pages)


def write_goldens(src: Path, out: Path) -> None:
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(
        src, dtype=torch.bfloat16, attn_implementation="eager").eval()

    # Largest q.k/8 over every causal (query, key) pair, post-RoPE. Wraps the
    # module-level eager attention, which LlamaAttention looks up per call.
    max_logit = {"value": -float("inf"), "layer": None}
    eager = llama.eager_attention_forward

    def probe(module, query, key, value, attention_mask, scaling, **kwargs):
        k = llama.repeat_kv(key, module.num_key_value_groups)
        w = (query.float() @ k.float().transpose(2, 3)) * scaling
        q_len, k_len = w.shape[-2:]
        causal = torch.ones(q_len, k_len, dtype=torch.bool).tril(k_len - q_len)
        m = w.masked_select(causal).max().item()
        if m > max_logit["value"]:
            max_logit.update(value=m, layer=module.layer_idx)
        return eager(module, query, key, value, attention_mask, scaling, **kwargs)

    llama.eager_attention_forward = probe

    # Residual after each decoder layer and the final norm's input and output,
    # at the last position of the current forward.
    captured = {}
    for l, dec in enumerate(model.model.layers):
        dec.register_forward_hook(
            lambda m, args, out, l=l: captured.__setitem__(l, out[0, -1].float()))
    model.model.norm.register_forward_hook(
        lambda m, args, out: captured.update(norm_in=args[0][0, -1], norm_out=out[0, -1].float()))

    ids = tok(PROMPT, return_tensors="pt").input_ids
    prompt_ids = ids[0].tolist()
    generated, step = [], None
    with torch.no_grad():
        res = model(ids, use_cache=True)
        for i in range(NEW_TOKENS):
            logits = res.logits[0, -1]
            if i == 0:
                x = captured["norm_in"].float()
                # What the device holds: the normed vector before gamma, which
                # convert.py folds into the LM head. Same arithmetic as LlamaRMSNorm.
                unscaled = (x * torch.rsqrt(x.pow(2).mean() + EPS)).to(torch.bfloat16).float()
                step = dict(
                    token=np.int64(prompt_ids[-1]), pos=np.int64(len(prompt_ids) - 1),
                    residual=torch.stack([captured[l] for l in range(LAYERS)]).numpy(),
                    final_norm=captured["norm_out"].numpy(),
                    final_norm_unscaled=unscaled.numpy(),
                    logits=logits.float().numpy())
            nxt = int(logits.argmax())
            generated.append(nxt)
            if i + 1 < NEW_TOKENS:
                res = model(torch.tensor([[nxt]]), past_key_values=res.past_key_values,
                            use_cache=True)
    llama.eager_attention_forward = eager
    assert max_logit["layer"] is not None, "attention probe never ran"

    np.savez(out / "golden_step.npz", **step)
    golden = dict(prompt=PROMPT, prompt_ids=prompt_ids, generated_ids=generated,
                  generated_text=tok.decode(generated),
                  max_attention_logit=max_logit["value"])
    (out / "golden.json").write_text(json.dumps(golden, indent=2) + "\n")
    print(json.dumps(golden, indent=2))
    print(f"max attention logit in layer {max_logit['layer']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True,
                    help="a Hugging Face SmolLM2-135M checkout")
    ap.add_argument("--out", type=Path, required=True,
                    help="the directory to write the decode files and goldens to")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write_weights(args.src, args.out)
    write_goldens(args.src, args.out)


if __name__ == "__main__":
    main()
