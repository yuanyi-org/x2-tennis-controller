#!/usr/bin/env python3
"""Generate the X2 kinematic table from the deployment MJCF.

The trained X2 diffusion policy consumes a 135-value world state that contains
the origins and linear velocities of 20 tracked bodies.  On hardware those
bodies are not measured: they must be reconstructed by forward kinematics from
the measured joint positions and velocities.  This script produces the small
table that reconstruction needs, and validates it against MuJoCo.

    python3 generate_x2_body_table.py \
      --mjcf /home/agiuser/projects/mjlab/src/mjlab/asset_zoo/robots/agibot_x2/xmls/x2_ultra.xml \
      --out x2_body_table.json

Requires `mujoco` (the mjlab virtual environment has it).  The emitted table is
plain data: the reader in `x2_fk.py`, and the C++ port, need numpy only.

The table carries:

* `bodies`   the whole body tree in MuJoCo's topological order, each entry with
             its parent index, its offset and orientation in the parent frame,
             and the hinge joint that moves it (name, axis, index in `joints`).
* `joints`   the hinge joints in MuJoCo DOF order, without the floating base.
* `tracked`  the frozen 20-body contract order of the trained policy, copied
             from `mjlab/src/mjlab/tasks/tracking/config/agibot_x2/env_cfgs.py`
             (`motion_cmd.body_names`).

MuJoCo resolves the MJCF defaults and offsets before this script reads them, so
the table holds resolved numbers, not XML text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# The frozen contract order of the trained policy.  Source:
# mjlab/src/mjlab/tasks/tracking/config/agibot_x2/env_cfgs.py, motion_cmd.body_names.
TRACKED_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "left_wrist_pitch_link",
    "left_wrist_roll_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
    "right_wrist_pitch_link",
    "right_wrist_roll_link",
    "head_yaw_link",
    "head_pitch_link",
)


def build_table(mjcf: str) -> dict:
    import mujoco

    model = mujoco.MjModel.from_xml_path(mjcf)
    body_name = lambda i: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)  # noqa: E731
    joint_name = lambda i: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)  # noqa: E731

    # The floating base is the only free joint and must move the root body.
    free_bodies = [
        b for b in range(model.nbody)
        if model.body_jntnum[b] and model.jnt_type[model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE
    ]
    if len(free_bodies) != 1 or free_bodies[0] != 1:
        raise SystemExit(f"expected exactly one floating base on body 1, got {free_bodies}")

    joints: list[dict] = []
    joint_index: dict[str, int] = {}
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = joint_name(j)
        if name is None:
            raise SystemExit(f"hinge joint {j} has no name")
        joint_index[name] = len(joints)
        joints.append({
            "name": name,
            "axis": [float(v) for v in model.jnt_axis[j]],
            "body": body_name(model.jnt_bodyid[j]),
            "qpos_lower": float(model.jnt_range[j][0]),
            "qpos_upper": float(model.jnt_range[j][1]),
        })

    bodies: list[dict] = []
    for b in range(model.nbody):
        entry = {
            "name": body_name(b),
            "parent": int(model.body_parentid[b]),
            "pos": [float(v) for v in model.body_pos[b]],
            "quat": [float(v) for v in model.body_quat[b]],
            "joint": None,
        }
        for k in range(model.body_jntnum[b]):
            j = model.body_jntadr[b] + k
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                entry["joint"] = joint_name(j)
        bodies.append(entry)

    missing = [name for name in TRACKED_BODIES if name not in {b["name"] for b in bodies}]
    if missing:
        raise SystemExit(f"tracked bodies missing from the model: {missing}")

    return {
        "model": Path(mjcf).name,
        "source_mjcf": str(mjcf),
        "convention": {
            "quat": "wxyz, Hamilton product, parent -> child",
            "frame": "body frames as resolved by MuJoCo; hinge anchors are at the body origin (jnt_pos is zero for every hinge here)",
        },
        "root_body": body_name(1),
        "bodies": bodies,
        "joints": joints,
        "tracked_bodies": list(TRACKED_BODIES),
        "dof_order_note": "joints are in MuJoCo DOF order; map measured joint names onto this list by name",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mjcf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-samples", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    table = build_table(args.mjcf)
    out = Path(args.out)
    out.write_text(json.dumps(table, indent=1, sort_keys=False) + "\n")
    print(f"wrote {out}: {len(table['bodies'])} bodies, {len(table['joints'])} hinges, "
          f"{len(table['tracked_bodies'])} tracked")

    # Validate immediately: the table is only useful if the reconstruction from it
    # matches MuJoCo itself.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from verify_x2_fk import verify  # local import; needs mujoco

    result = verify(str(out), args.mjcf, samples=args.check_samples, seed=args.seed)
    for key, value in result.items():
        print(f"  {key}: {value}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
