"""Export a trained N-tuple agent to ai_weights.js for the browser.

The generated file sets window.AI_WEIGHTS = {symbols, shapes:[{length,powers,variants,offset,size}],
data:<base64 float32>}. The JS side decodes `data` into a Float32Array and looks up V(board)
exactly as the Python side does.

Usage:
  python3 rl/export_web.py --agent rl/agent.npz --out ai_weights.js
"""

import argparse
import base64
import os

import numpy as np

from ntuple import NTupleNetwork


def export_net(net, out_path):
    """Write the network as the browser ai_weights.js; return the base64 byte length."""
    shapes_meta = []
    offset = 0
    buffers = []
    for si in range(len(net.shapes)):
        table = net.tables[si].astype("<f4")          # little-endian float32
        buffers.append(table.tobytes())
        shapes_meta.append({
            "length": net.lengths[si],
            "powers": [int(p) for p in net.powers[si]],
            # Each symmetric variant: flat cell indices (0..15), order matching `powers`
            "variants": [[int(x) for x in v] for v in net.variants[si]],
            "offset": offset,                          # start index in the big array (in floats)
            "size": int(table.size),
        })
        offset += int(table.size)

    blob = b"".join(buffers)
    b64 = base64.b64encode(blob).decode("ascii")

    manifest = {
        "symbols": net.symbols,
        "total": offset,
        "shapes": shapes_meta,
    }

    import json
    out_path = os.path.abspath(out_path)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        f.write("// Auto-generated: 2048 RL agent weights (N-tuple network). Do not edit by hand.\n")
        f.write("window.AI_WEIGHTS = ")
        f.write(json.dumps(manifest, separators=(",", ":")))
        f.write(";\n")
        f.write('window.AI_WEIGHTS.data = "')
        f.write(b64)
        f.write('";\n')
    os.replace(tmp, out_path)            # atomic swap so the browser never reads a half-written file
    return len(b64)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(__file__)
    ap.add_argument("--agent", default=os.path.join(here, "agent.npz"))
    ap.add_argument("--out", default=os.path.join(here, "..", "ai_weights.js"))
    args = ap.parse_args()

    net = NTupleNetwork.load(args.agent)
    n = export_net(net, args.out)
    print(f"Exported {os.path.abspath(args.out)}")
    print(f"{net.param_count():,} params, file ~{n / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
