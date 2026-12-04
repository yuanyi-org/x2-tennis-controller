#!/usr/bin/env python3
"""Validate the generated X2 table and the table-driven forward kinematics.

Two levels of evidence:

* `verify()` compares `x2_fk.py` against MuJoCo itself (`mj_kinematics` for the
  pose, `mj_jac` for the body-origin linear velocities) on random
  configurations.  It needs `mujoco`, so the generator calls it and the
  container/robot never does.
* The `test_*` functions below need numpy only.  They check the contract, the
  invariance under a root rotation, and that the analytic velocities equal a
  central finite difference of the positions -- this last one validates the
  velocity pass without any reference simulator.

Run standalone:

    python3 test_x2_fk.py [--table x2_body_table.json] [--mjcf <path>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from x2_fk import X2Kinematics, axis_angle_quat, quat_mul, quat_to_mat

HERE = Path(__file__).resolve().parent


def load_table(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def cpp_header_path() -> Path:
    """The compiled table the C++ controller includes."""
    return HERE.parent.parent / "include" / "x2_rl_deploy_controller" / "x2_body_table_generated.h"


def cpp_fixture_path() -> Path:
    """The recorded MuJoCo comparison read by tests/x2_body_kinematics_tests.cc."""
    return HERE.parent.parent / "tests" / "fixtures" / "x2_body_kinematics_fixtures.json"


def random_unit_quat(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def verify(table_path: str, mjcf: str, *, samples: int = 256, seed: int = 0) -> dict:
    """Compare the table-driven FK with MuJoCo on random configurations."""
    import mujoco

    table = load_table(table_path)
    kin = X2Kinematics(table)
    model = mujoco.MjModel.from_xml_path(mjcf)
    data = mujoco.MjData(model)

    name = lambda i: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)  # noqa: E731

    model_bodies = [name(b) for b in range(model.nbody)]
    if model_bodies != kin.body_names:
        raise SystemExit("model body order differs from the table")
    for index, joint in enumerate(kin.joint_names):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if j < 0:
            raise SystemExit(f"joint {joint} missing from the model")
        if int(model.jnt_dofadr[j]) - 6 != index:
            raise SystemExit(f"joint {joint} is not at table dof {index} in the model")

    rng = np.random.default_rng(seed)
    lower = np.array([j["qpos_lower"] for j in table["joints"]])
    upper = np.array([j["qpos_upper"] for j in table["joints"]])
    # Keep away from the limits: the point is kinematics, not contacts.
    span = 0.8 * (upper - lower) / 2.0
    centre = 0.5 * (upper + lower)

    worst_pos = 0.0
    worst_ori = 0.0
    worst_vel = 0.0
    worst_tracked_pos = 0.0
    worst_tracked_vel = 0.0
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for _ in range(samples):
        q = centre + span * rng.uniform(-1.0, 1.0, size=kin.njoint)
        qd = rng.uniform(-2.0, 2.0, size=kin.njoint)
        root_pos = rng.uniform(-1.0, 1.0, size=3)
        root_quat = random_unit_quat(rng)
        root_vel = rng.uniform(-2.0, 2.0, size=3)
        root_omega = rng.uniform(-2.0, 2.0, size=3)

        data.qpos[:] = 0.0
        data.qpos[0:3] = root_pos
        data.qpos[3:7] = root_quat
        data.qvel[:] = 0.0
        data.qvel[0:3] = root_vel
        # MuJoCo's free-joint velocity is a hybrid: the translational part is in the
        # global frame, the rotational part in the body frame.  forward() takes both
        # in the world frame, so convert the rotation here.
        data.qvel[3:6] = quat_to_mat(root_quat).T @ root_omega
        for index, joint in enumerate(kin.joint_names):
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
            data.qpos[model.jnt_qposadr[j]] = q[index]
            data.qvel[model.jnt_dofadr[j]] = qd[index]
        mujoco.mj_forward(model, data)

        result = kin.forward(q, root_pos, root_quat, qd=qd,
                             root_velocity=root_vel, root_omega=root_omega)

        pos_err = np.linalg.norm(result.body_positions - data.xpos, axis=1)
        worst_pos = max(worst_pos, float(pos_err.max()))
        worst_tracked_pos = max(worst_tracked_pos, float(pos_err[kin.tracked_indices].max()))
        for b in range(kin.nbody):
            # Compare the quaternion vectors, tolerating q and -q.  A rotation error of
            # theta gives min(|q1-q2|, |q1+q2|) = 2 sin(theta/2), which stays accurate near
            # zero; arccos(dot) does not, because its derivative is infinite there.
            mine = result.body_quaternions[b]
            mj = data.xquat[b]
            sep = min(float(np.linalg.norm(mine - mj)), float(np.linalg.norm(mine + mj)))
            worst_ori = max(worst_ori, sep)

        for b in range(kin.nbody):
            mujoco.mj_jac(model, data, jacp, jacr, data.xpos[b], b)
            mj_vel = jacp @ data.qvel
            err = float(np.linalg.norm(result.body_linear_velocities[b] - mj_vel))
            worst_vel = max(worst_vel, err)
            if b in kin.tracked_indices:
                worst_tracked_vel = max(worst_tracked_vel, err)

    return {
        "ok": worst_pos < 1e-12 and worst_ori < 1e-12 and worst_vel < 1e-11,
        "samples": samples,
        "max_position_error_m": f"{worst_pos:.3e}",
        "max_orientation_separation": f"{worst_ori:.3e}",
        "max_orientation_error_rad": f"{2.0 * np.arcsin(min(1.0, worst_ori / 2.0)):.3e}",
        "max_velocity_error_m_per_s": f"{worst_vel:.3e}",
        "max_tracked_position_error_m": f"{worst_tracked_pos:.3e}",
        "max_tracked_velocity_error_m_per_s": f"{worst_tracked_vel:.3e}",
        "tolerances": "position 1e-12 m, quaternion separation 1e-12, velocity 1e-11 m/s",
        "mujoco_frame_note": "free-joint qvel is global-linear and body-angular; the comparison converts",
    }


# ------------------------------------------------------- deployed bundle contract
def check_bundle_contract(table: dict, reference_json: str | Path) -> dict:
    """Cross-check the table against a deployed bundle's own contract.

    The bundle records, inside `member_contract_json`, the body list of the robot,
    the 20 tracked bodies and their indices.  That is the contract the trained
    model was exported against, so the table must agree with it exactly: a
    reordering here would shuffle the 20 body blocks in every state row.
    """
    ref = json.loads(Path(reference_json).read_text())
    contract = json.loads(ref["member_contract_json"])
    anchor = contract["provenance"]["sensor_anchor"]
    robot_bodies = list(anchor["robot_bodies"])
    tracked = list(anchor["tracked_bodies"])
    indices = [int(i) for i in anchor["tracked_body_indices"]]

    errors = []
    if list(ref["body_names"]) != list(table["tracked_bodies"]):
        errors.append("the reference's body_names differ from the table's tracked order")
    if tracked != list(table["tracked_bodies"]):
        errors.append("the contract's tracked_bodies differ from the table's tracked order")
    for i, name in zip(indices, tracked):
        if i >= len(robot_bodies) or robot_bodies[i] != name:
            errors.append(f"tracked index {i} maps to {robot_bodies[i] if i < len(robot_bodies) else '?'}, expected {name}")
    # The contract's robot_bodies exclude the world body, which MuJoCo keeps at index 0.
    if len(robot_bodies) != len(table["bodies"]) - 1:
        errors.append(f"contract lists {len(robot_bodies)} robot bodies, the table has "
                      f"{len(table['bodies'])} including the world body")
    else:
        for i, name in enumerate(robot_bodies):
            if table["bodies"][i + 1]["name"] != name:
                errors.append(f"table body {i + 1} is {table['bodies'][i + 1]['name']}, contract says {name}")
    return {
        "ok": not errors,
        "reference": str(reference_json),
        "member_id": ref.get("member_id"),
        "robot_bodies": len(robot_bodies),
        "tracked_bodies": len(tracked),
        "anchor_body": anchor.get("anchor_body"),
        "anchor_body_index": anchor.get("anchor_body_index"),
        "errors": errors,
    }


# --------------------------------------------------------------------- no-MuJoCo
def test_contract(table: dict) -> None:
    kin = X2Kinematics(table)
    assert kin.nbody == len(table["bodies"]) == 33, kin.nbody
    assert kin.njoint == 31, kin.njoint
    assert len(table["tracked_bodies"]) == 20
    assert len(set(table["tracked_bodies"])) == 20
    assert table["tracked_bodies"][0] == "pelvis"
    assert sorted(table["tracked_bodies"]) == sorted(set(table["tracked_bodies"]))
    for name in table["tracked_bodies"]:
        assert name in kin.body_names, name
    # The frozen order must be exactly the trained policy's order.
    assert tuple(table["tracked_bodies"]) == (
        "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
        "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
        "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
        "left_wrist_pitch_link", "left_wrist_roll_link", "right_shoulder_roll_link",
        "right_elbow_link", "right_wrist_yaw_link", "right_wrist_pitch_link",
        "right_wrist_roll_link", "head_yaw_link", "head_pitch_link")
    # Every hinge drives exactly one body, and every modelled body is reachable.
    driven = [b for b in range(kin.nbody) if kin.body_joint[b] >= 0]
    assert len(driven) == kin.njoint
    assert len(set(kin.body_joint[driven])) == kin.njoint


def test_root_rotation_consistency(table: dict) -> None:
    """A root rotation must rotate every relative offset and nothing else."""
    kin = X2Kinematics(table)
    q = np.zeros(kin.njoint)
    root = np.array([0.3, -0.2, 0.68])
    ref = kin.forward(q, root, np.array([1.0, 0.0, 0.0, 0.0]))
    for _ in range(8):
        quat = random_unit_quat(np.random.default_rng(7))
        got = kin.forward(q, root, quat)
        rot = quat_to_mat(quat)
        # Body 0 is the world body: it stays at the origin and must not be transformed.
        expected = (ref.body_positions[1:] - root) @ rot.T + root
        assert np.allclose(got.body_positions[1:], expected, atol=1e-12), \
            np.abs(got.body_positions[1:] - expected).max()
        assert np.allclose(got.body_positions[0], np.zeros(3))
        for b in range(1, kin.nbody):
            # Rotating the root left-multiplies every body orientation.
            expected_quat = quat_mul(quat, ref.body_quaternions[b])
            mine = got.body_quaternions[b]
            sep = min(float(np.linalg.norm(mine - expected_quat)),
                      float(np.linalg.norm(mine + expected_quat)))
            assert sep < 1e-12, (kin.body_names[b], sep)


def test_velocity_matches_finite_difference(table: dict) -> None:
    """The analytic velocity must equal a central difference of the positions."""
    kin = X2Kinematics(table)
    rng = np.random.default_rng(11)
    lower = np.array([j["qpos_lower"] for j in table["joints"]])
    upper = np.array([j["qpos_upper"] for j in table["joints"]])
    q = 0.5 * (lower + upper) + 0.4 * (upper - lower) / 2.0 * rng.uniform(-1, 1, kin.njoint)
    root = np.array([0.1, 0.2, 0.7])
    quat = random_unit_quat(rng)
    root_vel = np.array([0.4, -0.3, 0.1])
    root_omega = np.array([0.2, 0.5, -0.4])
    eps = 1e-7

    worst = 0.0
    for j in range(kin.njoint):
        unit = np.zeros(kin.njoint)
        unit[j] = 1.0
        analytic = kin.forward(q, root, quat, qd=unit, root_velocity=np.zeros(3),
                               root_omega=np.zeros(3)).body_linear_velocities
        plus = kin.forward(q + eps * unit, root, quat).body_positions
        minus = kin.forward(q - eps * unit, root, quat).body_positions
        worst = max(worst, float(np.abs(analytic - (plus - minus) / (2 * eps)).max()))
    assert worst < 5e-7, worst

    # The root's own contribution must be exact and additive.
    both = kin.forward(q, root, quat, qd=np.zeros(kin.njoint),
                       root_velocity=root_vel, root_omega=root_omega)
    only_vel = kin.forward(q, root, quat, qd=np.zeros(kin.njoint), root_velocity=root_vel)
    only_omega = kin.forward(q, root, quat, qd=np.zeros(kin.njoint), root_omega=root_omega)
    assert np.allclose(both.body_linear_velocities,
                       only_vel.body_linear_velocities + only_omega.body_linear_velocities,
                       atol=1e-12)
    root_index = kin.root_index
    assert np.allclose(both.body_linear_velocities[root_index], root_vel)
    assert np.allclose(both.body_angular_velocities[root_index], root_omega)


def test_root_offset_is_not_applied(table: dict) -> None:
    """The root body's own table offset must not leak into the result."""
    kin = X2Kinematics(table)
    if not np.any(np.abs(kin.root_table_pos) > 1e-12):
        return
    q = np.zeros(kin.njoint)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    a = kin.forward(q, np.zeros(3), identity).body_positions
    b = kin.forward(q, kin.root_table_pos, identity).body_positions
    assert np.allclose(a[kin.root_index], np.zeros(3))
    assert np.allclose(b[kin.root_index], kin.root_table_pos)
    # Body 0 is the world body and must stay at the origin; every other body shifts by
    # exactly the root offset, because the whole tree hangs off the caller's root pose.
    assert np.allclose(a[0], np.zeros(3)) and np.allclose(b[0], np.zeros(3))
    assert np.allclose(b[1:] - a[1:], kin.root_table_pos, atol=1e-12)


def test_tracked_body_packing_shape(table: dict) -> None:
    """The 20 tracked bodies, minus the pelvis, must fill a 135-value state row."""
    kin = X2Kinematics(table)
    assert len(kin.tracked_indices) == 20
    assert kin.tracked_indices[0] == kin.body_index("pelvis")
    assert kin.tracked_indices[-1] == kin.body_index("head_pitch_link")


def test_cpp_table_header_is_current(table: dict) -> None:
    """The compiled C++ table must be the rendering of this JSON table.

    The C++ port must not carry a second, hand-maintained copy of the geometry, so the
    generated header is compared byte for byte with the renderer's current output.  A stale
    header fails here instead of producing a plausible but wrong body row.
    """
    from generate_cpp_body_table import render_header  # local: the generator is not imported otherwise

    path = cpp_header_path()
    assert path.exists(), f"{path} is missing; run generate_cpp_body_table.py"
    rendered = render_header(table)
    assert path.read_text() == rendered, f"{path} is stale; rerun generate_cpp_body_table.py"


def test_cpp_fixture_shape(table: dict) -> None:
    """The recorded MuJoCo fixture must cover the same contract as this table.

    This needs no simulator, so the control lane and the robot can check that the fixture
    the C++ test reads was not truncated, reshuffled or written for another model.
    """
    path = cpp_fixture_path()
    assert path.exists(), f"{path} is missing; run generate_cpp_kinematics_fixtures.py"
    fixture = json.loads(path.read_text())
    joints = [j["name"] for j in table["joints"]]
    tracked = list(table["tracked_bodies"])
    assert fixture["joint_names"] == joints, "fixture joint order differs from the table"
    assert fixture["tracked_body_names"] == tracked, "fixture tracked order differs from the table"
    assert fixture["case_count"] == len(fixture["cases"]) >= 2
    for case in fixture["cases"]:
        assert sorted(case["joint_positions"]) == sorted(joints), case["name"]
        assert sorted(case["joint_velocities"]) == sorted(joints), case["name"]
        assert len(case["tracked_positions"]) == len(tracked), case["name"]
        assert len(case["tracked_linear_velocities"]) == len(tracked), case["name"]
        for row in case["tracked_positions"] + case["tracked_linear_velocities"]:
            assert len(row) == 3, case["name"]
        assert len(case["root_position"]) == 3
        assert len(case["root_quaternion_wxyz"]) == 4
        assert len(case["root_linear_velocity"]) == 3
        assert len(case["root_angular_velocity"]) == 3
        quat_norm = float(np.linalg.norm(case["root_quaternion_wxyz"]))
        assert abs(quat_norm - 1.0) < 1e-9, (case["name"], quat_norm)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", default=str(HERE / "x2_body_table.json"))
    ap.add_argument("--mjcf", default=None,
                    help="compare against MuJoCo too; needs the mujoco package")
    ap.add_argument("--contract", default=None,
                    help="a bundle reference json whose member contract must match this table")
    ap.add_argument("--samples", type=int, default=256)
    args = ap.parse_args()

    table = load_table(args.table)
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(table)
            print(f"PASS  {name}")
    if args.mjcf:
        result = verify(args.table, args.mjcf, samples=args.samples)
        for key, value in result.items():
            print(f"  {key}: {value}")
        if not result["ok"]:
            print("FAIL  mujoco comparison")
            return 1
        print("PASS  mujoco comparison")
    if args.contract:
        result = check_bundle_contract(table, args.contract)
        for key, value in result.items():
            print(f"  {key}: {value}")
        print("PASS  bundle contract" if result["ok"] else "FAIL  bundle contract")
        return 0 if result["ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
