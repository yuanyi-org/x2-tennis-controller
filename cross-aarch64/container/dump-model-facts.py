#!/usr/bin/env python3
"""dump-model-facts.py — extract the ONNX contract facts for verification + manifest.

Runs inside the builder image (which has the `onnx` python package). Prints JSON:
  {obs_dim, action_dim, motion_frames, inputs, outputs, run_path, observation_names}

Usage: dump-model-facts.py <model.onnx> [--out <json>]
"""
import argparse
import json
import sys

try:
    import onnx
except ImportError as e:  # pragma: no cover
    print("dump-model-facts: onnx python module unavailable", file=sys.stderr)
    sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    m = onnx.load(args.model)

    def dims(t):
        return [d.dim_value for d in t.dim]

    inputs = {i.name: dims(i.type.tensor_type.shape) for i in m.graph.input}
    outputs = {o.name: dims(o.type.tensor_type.shape) for o in m.graph.output}
    props = {p.key: p.value for p in m.metadata_props}

    obs_dim = inputs.get("obs", [None, None])[1]
    action_dim = outputs.get("actions", [None, None])[1]
    # body_pos_w[1] is the *body* count (20), not the motion frame count; frame
    # count is config-driven (phase.end_count, 2286 for the qianghuo clip) and is
    # supplied by the caller via X2_MOTION_FRAMES / package.sh.
    facts = {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "body_count": (outputs.get("body_pos_w") or [None, None, None])[1],
        "inputs": inputs,
        "outputs": outputs,
        "run_path": props.get("run_path", ""),
        "observation_names": props.get("observation_names", ""),
        "anchor_body_name": props.get("anchor_body_name", ""),
    }
    text = json.dumps(facts, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
