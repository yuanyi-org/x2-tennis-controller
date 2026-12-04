#!/usr/bin/env python3
"""Generate disposable observation-SENSITIVE synthetic tracking actors for numerical parity.

Unlike generate_policy_loader_fixtures.py (constant actions, loader-shape evidence only), each
actor here computes ``actions = tanh(obs @ W + b)`` so a wrong observation element, order, scale,
or double-scaling produces a different action. The exact same W/b are written to a text file so
the independent mjlab-based Python oracle (check_tracking_numeric_parity.py) reproduces the actor
arithmetic from its own observation, and the C++ production adapter's observation+action are
compared element-by-element.

These are deterministic TEST-ONLY models under a caller-provided /tmp directory. They are never
trained, never deployed, and never written to config/rl_model.

Usage (offline mjlab env):
  PYTHONDONTWRITEBYTECODE=1 uv run --offline --project /home/agiuser/projects/mjlab --no-sync \\
    python tests/generate_parity_actor_fixtures.py /tmp/x2_parity_fixtures
"""
import argparse
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

N = 31  # X2 joints

# The four supported current mjlab contracts. Each is (term_names, term_scales).
CONTRACTS = {
    "baseline164": (["command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                     "joint_pos", "joint_vel", "actions"], [1, 1, 1, 1, 1, 1, 1]),
    "gravity161": (["command", "motion_lookahead", "projected_gravity", "base_ang_vel",
                    "joint_pos", "joint_vel", "actions"], [1, 1, 1, 1, 1, 1, 1]),
    "anchor167": (["command", "motion_lookahead", "projected_gravity", "motion_anchor_ori_b",
                   "base_ang_vel", "joint_pos", "joint_vel", "actions"], [1, 1, 1, 1, 1, 1, 1, 1]),
    "scaled164": (["command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                   "joint_pos", "joint_vel", "actions"], [1, 1, 1, 0.25, 1, 0.05, 1]),
    "pelvis164": (["command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                    "joint_pos", "joint_vel", "actions"], [1, 1, 1, 1, 1, 1, 1]),
}
TERM_WIDTH = {"command": 2 * N, "motion_lookahead": 0, "projected_gravity": 3,
              "motion_anchor_ori_b": 6, "base_ang_vel": 3, "joint_pos": N, "joint_vel": N,
              "actions": N}


def obs_width(names):
    return sum(TERM_WIDTH[n] for n in names)


# X2 real joint names (matching x2_qianghuo_dr.onnx). Waist at indices 12,13,14.
X2_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
    "head_yaw_joint", "head_pitch_joint",
]
assert len(X2_JOINT_NAMES) == N

# Pelvis164 fixture body_names with pelvis at index 0 and torso_link at index 7.
PELVIS_BODY_NAMES = "pelvis,link_1,link_2,link_3,link_4,link_5,link_6,torso_link"
PELVIS_NUM_BODIES = 8


def meta(names, scales, contract_name=None):
    pairs = {
        "joint_names": ",".join(X2_JOINT_NAMES),
        "default_joint_pos": ",".join("0" for _ in range(N)),
        "joint_stiffness": ",".join("1" for _ in range(N)),
        "joint_damping": ",".join("1" for _ in range(N)),
        "action_scale": ",".join("1" for _ in range(N)),
        "observation_names": ",".join(names),
        "observation_terms_scale": ",".join(map(str, scales)),
        "command_names": "motion",
        "observation_terms_history_length": ",".join("0" for _ in names),
        "observation_terms_flatten_history_dim": ",".join("1" for _ in names),
        "observation_terms_clip": ",".join("-inf;inf" for _ in names),
        "body_names": PELVIS_BODY_NAMES if contract_name == "pelvis164" else "torso_link",
    }
    if "motion_anchor_ori_b" in names:
        if contract_name == "pelvis164":
            pairs["anchor_body_name"] = "pelvis"
        else:
            pairs["anchor_body_name"] = "torso_link"
    return pairs


def const(name, values, dims, dtype=TensorProto.FLOAT):
    tensor = helper.make_tensor(name + "_v", dtype, dims, values)
    return helper.make_node("Constant", [], [name], value=tensor)


def build_actor(path, weights_path, names, scales, contract_name=None):
    width = obs_width(names)
    rng = np.random.default_rng(0xA2 + width)  # deterministic per contract width
    W = (rng.standard_normal((width, N)) * 0.1).astype(np.float64)
    b = (rng.standard_normal(N) * 0.1).astype(np.float64)
    # Persist exact weights (float64 text) for the independent oracle.
    with open(weights_path, "w") as f:
        f.write(f"{width} {N}\n")
        f.write(" ".join(repr(float(x)) for x in W.flatten()) + "\n")
        f.write(" ".join(repr(float(x)) for x in b) + "\n")

    ins = [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, width]),
           helper.make_tensor_value_info("time_step", TensorProto.FLOAT, [1, 1])]
    nodes = [
        const("W", W.astype(np.float32).flatten().tolist(), [width, N]),
        const("b", b.astype(np.float32).tolist(), [N]),
        helper.make_node("MatMul", ["obs", "W"], ["lin"]),
        helper.make_node("Add", ["lin", "b"], ["biased"]),
        helper.make_node("Tanh", ["biased"], ["actions"]),
    ]
    outs = [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, N])]
    # Reference/body outputs are deterministic constants: the C++ harness seeds the reference
    # directly through BeginTracking, so these only need valid shapes for the ORT contract.
    # pelvis164 needs 8 body rows to match its body_names with pelvis and torso_link at
    # distinct indices. All other contracts use 1 body row (legacy layout).
    num_bodies = PELVIS_NUM_BODIES if contract_name == "pelvis164" else 1
    ref_shapes = [("joint_pos", (1, N)), ("joint_vel", (1, N)),
                  ("body_pos_w", (1, num_bodies, 3)),
                  ("body_quat_w", (1, num_bodies, 4)),
                  ("body_lin_vel_w", (1, num_bodies, 3)),
                  ("body_ang_vel_w", (1, num_bodies, 3))]
    for nm, shp in ref_shapes:
        vals = [0.0] * int(math.prod(shp))
        if nm == "body_quat_w":
            # Identity quaternion for each body row.
            vals = [1.0, 0.0, 0.0, 0.0] * num_bodies
        nodes.append(const(nm, vals, list(shp)))
        outs.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, list(shp)))
    g = helper.make_graph(nodes, "synthetic_parity_actor", ins, outs)
    m = helper.make_model(g, producer_name="x2_parity_actor", opset_imports=[helper.make_operatorsetid("", 14)])
    m.ir_version = 10
    for k, v in meta(names, scales, contract_name=contract_name).items():
        p = m.metadata_props.add(); p.key = k; p.value = v
    onnx.save(m, path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for name, (names, scales) in CONTRACTS.items():
        build_actor(out / f"{name}.onnx", out / f"{name}.weights.txt", names, scales, contract_name=name)
    print(f"generated {len(CONTRACTS)} observation-sensitive parity actors in {out}")


if __name__ == "__main__":
    main()
