# SmolLM2-135M decode on ARC

This file records the design that the weight converter (`convert.py`), the
device op recipes (`ops.hpp`), and the decode megakernel (`decode/`) share.
`model.hpp` holds the constants and page orders that the host and the kernels
both index with.

## One launch per run

A full-grid launch costs 2.2 ms (`bench/costs`), more than a decode step, so
one launch runs the prompt and every generated token on all 130 cores, with
the token loop on the device. Matmul output tiles are spread over the cores,
and activations are multicast between them.

## Model constants

`model.hpp` and `ops.hpp` hold the model's sizes, and `convert.py` its RoPE
and norm constants. Embeddings are tied: the LM head is the embedding matrix.

## Tiles and row vectors

Every tensor on the device is bfloat16 in 32x32 tiles, each tile four 16x16
faces (top-left, top-right, bottom-left, bottom-right), each face row-major.
`test/common/matmul_host.hpp` `tilize` uses this order.

Decode works on one token, so every activation is a **row vector**: a vector
of n*32 values is n tiles, and value i sits at row 0, column i % 32 of tile
i / 32. Rows 1-31 are zero in host files and unspecified on the device. Every
op below is row-independent, so garbage in rows 1-31 never reaches row 0.

## Host folds

`convert.py` folds these into the weights, so the device never applies them:

- Each RMSNorm gamma into the matrix that consumes the normed vector:
  `input_layernorm` into Wq, Wk, Wv; `post_attention_layernorm` into Wgate
  and Wup; the final `norm` into the LM head. Fold as `diag(gamma) @ W` with W
  in [in, out] orientation, in float32, then round to bf16.
- The attention scale 1/sqrt(64) = 0.125 into Wq. It commutes with RoPE.

## Files

`convert.py --out DIR` writes the weight files and the goldens to DIR, the
directory `smollm2_decode_arc --model-dir DIR` reads. Weights are raw
little-endian bf16, one tile per page, in [in, out] orientation (HF
`nn.Linear.weight.T`). Q, K, and V share one file, `wqkv.bin`, and gate and up
share `wgu.bin`, interleaved per output tile. The page functions in
`model.hpp` give each file's order. Each matrix is stored in the order the
compute kernel consumes it, so the reader streams pages sequentially.
`embed.bin` is the exception: row-major, one token per page, with no gamma
folded in, because the LM head already holds the final norm's gamma.

`compare.py step` reports the PCC of a device step dump against
`golden_step.npz`. With bf16 accumulation in DST, `matmul_tiles`' bf16
running sum makes greedy decode diverge at the second generated token, where
golden's top two logits differ by 0.047. The device uses
`arc::dst_accumulation::float32` and matches all 64 golden tokens.

## KV cache

The cache lives in device DRAM, zeroed by the host before the first token. K
is stored transposed, so scores need no transpose. `k_cache_page` and
`v_cache_page` in `model.hpp` give the page orders. `decode/kernels.hpp`
describes how the kv cores append each position and hand the new k and v to
the attention heads.

## Decode step

One launch runs every step of a prompt and its continuation on 130 cores;
`decode/kernels.hpp` gives each core's role and the six events per
layer. Per step, with `token` at `pos`:

1. **Embed.** Read page `token` of `embed.bin` and scatter it into 18
   row-vector tiles: x. Every core holds a copy of x.
2. **Per layer:**
   1. **Norm.** `r = rsqrt(mean(x^2) + eps)`. Each core that needs a norm
      computes r itself: its compute or x's owners supply the sum of
      squares, and the sync RISC turns it into r (see "Scalars" below). The
      matvec that follows multiplies its outputs by r instead of its inputs.
   2. **QKV and RoPE.** For a head's tiles t0, t1 and the position's cos,
      -sin, sin tiles: `out0 = t0*cos + t1*(-sin)`, `out1 = t1*cos + t0*sin`,
      each as two accumulating mul_tiles into one DST tile. (rotate_half of
      a 64-wide head is exactly [-t1, t0].)
   3. **Attention** per q head h over kv head g = h / 3: scores against the
      cached K, `exp`, a causal mask on the last position tile, then
      `o_h = (e @ V[g]) / sum(e)`. No max subtraction: `golden.json` records
      the largest logit, which must stay well below 88 (exp overflow).
   4. **O projection and residual.** `x += o @ Wo`: 18 matmul_tiles per
      output tile, then `mul_tiles(x, ones)` adds x into the same DST tile
      (mul_tiles accumulates).
   5. **Norm, gate, up, SiLU.** `h = silu(g) * u` with g and u the gate and
      up outputs scaled by the norm's r.
   6. **Down projection and residual** as in 4, with K = 48 split over four
      cores per output tile.
3. **Final norm**, then **LM head**: 1536 output tiles of 18 matmul_tiles,
   split over all cores.
4. **Argmax.** Each core reduces its logits to (value, index) and the hub
   picks the token. Only a strictly greater value replaces the best, so the
   first index wins a tie, as `torch.argmax` does; bf16 logits do tie.

### Scalars: rsqrt and reciprocal

The SFPU has `+`, `-`, `*`, `min` and `max` with a float, and nothing that
reads an exponent. The norm's `rsqrt(sum/576 + eps)` and the softmax's
`1/sum` therefore run on the sync RISC in integer arithmetic
(`scalar_bits` in `decode/kernels.hpp`), accurate to about 2^-24.
The sync RISC writes the scalar as a page holding its bf16 high part and the
rest, and compute adds the two in the SFPU pass that applies it.

### SiLU

With g the gate value: `a = max(g, 0) - min(g, 0)` (|g|), `c = exp(-a)`
(exp_tile), `s = 1/(1 + c)` by 2 Newton steps from `24/17 - 8/17 (1 + c)`
(1 + c is in (1, 2]), then `silu(g) = 0.5*g + a*(s - 0.5)`.
