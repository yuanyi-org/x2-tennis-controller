#!/usr/bin/env python3
"""Generate the deterministic MuJoCo fixtures for the C++ body-kinematics port.

    /home/agiuser/projects/mjlab/.venv/bin/python3 generate_cpp_kinematics_fixtures.py \
      --table x2_body_table.json \
      --out ../../tests/fixtures/x2_body_kinematics_fixtures.json

The C++ port in `src/x2_body_kinematics.cc` must reproduce the model.  The strongest
available check is against MuJoCo itself, so this script records, for each case, the exact
inputs the port takes and the origins and world linear velocities MuJoCo reports for the 20
tracked bodies:

* origins: `data.xpos` after `mj_forward`;
* body-origin linear velocities: the full Jacobian at `data.xpos[b]` (`mj_jac`), times
  `data.qvel`, which covers the root twist and all hinges;
* the free joint's angular velocity is converted to the world frame before it enters
  `qvel[3:6]`, because MuJoCo's free-joint velocity is global-linear and body-angular.

`--check` regenerates the fixture into memory and compares it with the file on disk, so a
stale fixture cannot pass CI.  MuJoCo is needed for both modes; the C++ test reads the
recorded JSON with no simulator.

Only `mujoco` and `numpy` are imported: the expected values do not come from `x2_fk.py`,
which keeps the oracle independent of the reference implementation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_MJCF = "/home/agiuser/projects/mjlab/src/mjlab/asset_zoo/robots/agibot_x2/xmls/x2_ultra.xml"


def random_unit_quat(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    s = 2.0 / n
    return np.array([
        [1.0 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1.0 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1.0 - s * (x * x + y * y)],
    ])


def shuffled(values: list, rng: np.random.Generator) -> list:
    """A copy in a random order, so a case proves the name mapping and not the order."""
    order = rng.permutation(len(values))
    return [values[i] for i in order]


def build_cases(table: dict, mjcf: str, cases: int, seed: int) -> list[dict]:
    import mujoco

    model = mujoco.MjModel.from_xml_path(mjcf)
    data = mujoco.MjData(model)

    joint_names = [j["name"] for j in table["joints"]]
    tracked = list(table["tracked_bodies"])
    body_names = [b["name"] for b in table["bodies"]]

    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
    for name, jid in zip(joint_names, joint_ids):
        if jid < 0:
            raise SystemExit(f"joint {name} is missing from {mjcf}")
    tracked_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in tracked]
    for name, bid in zip(tracked, tracked_ids):
        if bid < 0:
            raise SystemExit(f"body {name} is missing from {mjcf}")

    rng = np.random.default_rng(seed)
    lower = np.array([j["qpos_lower"] for j in table["joints"]])
    upper = np.array([j["qpos_upper"] for j in table["joints"]])
    # Keep clear of the limits: this checks kinematics, not contacts.
    span = 0.8 * (upper - lower) / 2.0
    centre = 0.5 * (upper + lower)

    planned: list[dict] = [
        {"name": "neutral", "note": "zero joints, identity root, zero twist",
         "q": np.zeros(len(joint_names)), "qd": np.zeros(len(joint_names)),
         "root_pos": np.array([0.0, 0.0, 0.68]), "root_quat": np.array([1.0, 0.0, 0.0, 0.0]),
         "root_vel": np.zeros(3), "root_omega": np.zeros(3)},
        {"name": "far-root", "note": "root far from the world origin, zero joints, rotated root",
         "q": np.zeros(len(joint_names)), "qd": np.zeros(len(joint_names)),
         "root_pos": np.array([10.0, -25.0, 1.5]),
         "root_quat": np.array([0.5, 0.5, 0.5, 0.5]),
         "root_vel": np.array([1.0, -2.0, 0.25]), "root_omega": np.array([0.0, 0.0, 1.5])},
    ]
    for i in range(cases):
        planned.append({
            "name": f"random-{i:02d}",
            "note": "random joints inside 80 % of the ranges, random root pose and twist",
            "q": centre + span * rng.uniform(-1.0, 1.0, size=len(joint_names)),
            "qd": rng.uniform(-2.0, 2.0, size=len(joint_names)),
            "root_pos": rng.uniform(-2.0, 2.0, size=3),
            "root_quat": random_unit_quat(rng),
            "root_vel": rng.uniform(-2.0, 2.0, size=3),
            "root_omega": rng.uniform(-2.0, 2.0, size=3),
        })

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    out: list[dict] = []
    shuffle_rng = np.random.default_rng(seed + 1)
    for case in planned:
        data.qpos[:] = 0.0
        data.qpos[0:3] = case["root_pos"]
        data.qpos[3:7] = case["root_quat"]
        data.qvel[:] = 0.0
        data.qvel[0:3] = case["root_vel"]
        data.qvel[3:6] = quat_to_mat(case["root_quat"]).T @ case["root_omega"]
        for index, jid in enumerate(joint_ids):
            data.qpos[model.jnt_qposadr[jid]] = case["q"][index]
            data.qvel[model.jnt_dofadr[jid]] = case["qd"][index]
        mujoco.mj_forward(model, data)

        positions = np.array([data.xpos[bid] for bid in tracked_ids])
        velocities = np.zeros((len(tracked_ids), 3))
        for row, bid in enumerate(tracked_ids):
            mujoco.mj_jac(model, data, jacp, jacr, data.xpos[bid], bid)
            velocities[row] = jacp @ data.qvel

        pairs_q = [{"name": name, "value": float(case["q"][i])}
                   for i, name in enumerate(joint_names)]
        pairs_qd = [{"name": name, "value": float(case["qd"][i])}
                    for i, name in enumerate(joint_names)]
        out.append({
            "name": case["name"],
            "note": case["note"],
            "root_position": [float(v) for v in case["root_pos"]],
            "root_quaternion_wxyz": [float(v) for v in case["root_quat"]],
            "root_linear_velocity": [float(v) for v in case["root_vel"]],
            "root_angular_velocity": [float(v) for v in case["root_omega"]],
            "joint_positions": {e["name"]: e["value"] for e in shuffled(pairs_q, shuffle_rng)},
            "joint_velocities": {e["name"]: e["value"] for e in shuffled(pairs_qd, shuffle_rng)},
            "tracked_positions": [[float(v) for v in p] for p in positions],
            "tracked_linear_velocities": [[float(v) for v in v] for v in velocities],
        })

    model_body_order = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(model.nbody)]
    if model_body_order != body_names:
        raise SystemExit("the model body order differs from the table")
    return out


def render_fixture(table: dict, cases: list[dict], mjcf: str) -> str:
    payload = {
        "model": Path(mjcf).name,
        "source_mjcf": str(mjcf),
        "generator": "tools/x2_kinematics/generate_cpp_kinematics_fixtures.py",
        "oracle": ("MuJoCo: data.xpos for the tracked origins, and the body Jacobian "
                   "(mj_jac) times data.qvel for the tracked world linear velocities"),
        "frame_note": ("the root pose, the root twist and every body output are world frame; "
                       "the recorded free-joint angular velocity is already world frame"),
        "joint_names": [j["name"] for j in table["joints"]],
        "tracked_body_names": list(table["tracked_bodies"]),
        "case_count": len(cases),
        "cases": cases,
    }
    return json.dumps(payload, indent=1) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", default=str(HERE / "x2_body_table.json"))
    ap.add_argument("--mjcf", default=DEFAULT_MJCF)
    ap.add_argument("--out", default=str(HERE.parent.parent / "tests" / "fixtures"
                                        / "x2_body_kinematics_fixtures.json"))
    ap.add_argument("--cases", type=int, default=12, help="random cases, in addition to the fixed ones")
    ap.add_argument("--seed", type=int, default=20261012)
    ap.add_argument("--check", action="store_true",
                    help="compare the generated fixture with the file on disk; do not write it")
    args = ap.parse_args()

    table = json.loads(Path(args.table).read_text())
    cases = build_cases(table, args.mjcf, args.cases, args.seed)
    rendered = render_fixture(table, cases, args.mjcf)
    out = Path(args.out)

    if args.check:
        if not out.exists():
            print(f"FAIL  {out} is missing")
            return 1
        if out.read_text() != rendered:
            print(f"FAIL  {out} is stale; rerun without --check")
            return 1
        print(f"PASS  {out} is current ({len(cases)} cases)")
        return 0

    out.write_text(rendered)
    print(f"wrote {out}: {len(cases)} cases, {len(table['tracked_bodies'])} tracked bodies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
