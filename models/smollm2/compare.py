"""Compare the decode megakernel's step dump with convert.py's HF golden.

  compare.py --dir MODEL_DIR step DUMP_DIR
      DUMP_DIR is what `smollm2_decode_arc --out DUMP_DIR` wrote.
      Prints the PCC of each layer's residual, the final normed vector, and
      the logits against MODEL_DIR/golden_step.npz (HF in float32).
"""

import argparse
import json
from pathlib import Path

import numpy as np

LAYERS, HIDDEN = 30, 576


def pcc(a, b):
    return float(np.corrcoef(np.asarray(a, np.float64).ravel(),
                             np.asarray(b, np.float64).ravel())[0, 1])


def max_diff(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def step(args):
    golden = json.loads((args.dir / "golden.json").read_text())
    ref = np.load(args.dir / "golden_step.npz")
    residual = np.fromfile(args.dump / "residual.f32", np.float32).reshape(-1, HIDDEN)
    normed = np.fromfile(args.dump / "final_norm.f32", np.float32)
    logits = np.fromfile(args.dump / "logits.f32", np.float32)
    layers = residual.shape[0]

    print(f"step: token {int(ref['token'])} at pos {int(ref['pos'])}, {layers} layers")
    print("layer  PCC vs golden")
    per_layer = [pcc(residual[l], ref["residual"][l]) for l in range(layers)]
    for l, p in enumerate(per_layer):
        print(f"{l:5d}  {p:13.6f}")
    worst = min(range(layers), key=lambda l: per_layer[l])
    print(f"min residual PCC vs golden {per_layer[worst]:.6f} at layer {worst}")
    if layers == LAYERS:
        print(f"final normed: PCC vs golden {pcc(normed, ref['final_norm_unscaled']):.6f}")
        print(f"logits: PCC vs golden {pcc(logits, ref['logits']):.6f}, "
              f"max|device - golden| {max_diff(logits, ref['logits']):.4f}")
        print(f"argmax: device {int(np.argmax(logits))}, "
              f"golden logits {int(np.argmax(ref['logits']))}, "
              f"golden.json {golden['generated_ids'][0]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True,
                    help="the directory convert.py --out wrote")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("step")
    p.add_argument("dump", type=Path)
    args = ap.parse_args()
    {"step": step}[args.command](args)


if __name__ == "__main__":
    main()
