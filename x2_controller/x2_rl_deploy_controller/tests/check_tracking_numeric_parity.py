#!/usr/bin/env python3
"""Independent mjlab-based numerical parity oracle (plan section 12, finding D).

This is the INDEPENDENT observation oracle: it does not import the C++ registry or reimplement
its layout by copying it. It builds each supported tracking observation term from mjlab's own
math functions (matrix_from_quat, subtract_frame_transforms) on the SAME frozen nonzero inputs
the C++ parity_harness used, applies the metadata term scales exactly once, then reproduces the
observation-sensitive synthetic actor arithmetic (tanh(obs @ W + b)) from the shared weights the
actor was built with. It compares, element-by-element, the observation and the resulting action
against the C++ production adapter + ORT output captured in the harness file.

Failure modes:
- Missing expected record → FAIL
- Truncated/wrong count → FAIL
- Nonfinite NaN/Inf values → FAIL
- Wrong observation/action shape → FAIL
- Observation abs error > 1e-5 → FAIL
- Action error > atol=1e-5/rtol=1e-4 → FAIL

Usage (offline mjlab env):
  PYTHONDONTWRITEBYTECODE=1 uv run --offline --project /home/agiuser/projects/mjlab --no-sync \\
    python tests/check_tracking_numeric_parity.py /tmp/x2_parity_fixtures /tmp/x2_parity_out.txt
"""
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import onnxruntime

# Independent observation math: mjlab's own functions, not a C++ copy.
from mjlab.utils.lab_api.math import matrix_from_quat, subtract_frame_transforms

N = 31
OBS_ATOL = 1e-5
ACT_ATOL = 1e-5
ACT_RTOL = 1e-4

# Real x2_qianghuo_dr policy (torso_link anchor, legacy pelvis-IMU provenance), resolved
# relative to this script so the oracle can load and query the same embedded reference
# tables the C++ harness used.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent.parent
REAL_POLICY_PATH = (REPO_ROOT / "x2_controller" / "x2_rl_deploy_controller"
                    / "config" / "rl_model" / "x2_qianghuo_dr.onnx")
REAL_REF_FRAMES = (0.0, 10.0, 50.0)

CONTRACTS = {
    "baseline164": (["command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                     "joint_pos", "joint_vel", "actions"], [1, 1, 1, 1, 1, 1, 1]),
    "gravity161": (["command", "motion_lookahead", "projected_gravity", "base_ang_vel",
                    "joint_pos", "joint_vel", "actions"], [1, 1, 1, 1, 1, 1, 1]),
    "anchor167": (["command", "motion_lookahead", "projected_gravity", "motion_anchor_ori_b",
                   "base_ang_vel", "joint_pos", "joint_vel", "actions"], [1, 1, 1, 1, 1, 1, 1, 1]),
    "scaled164": (["command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                   "joint_pos", "joint_vel", "actions"], [1, 1, 1, 0.25, 1, 0.05, 1]),
}

# Term layout for 164-wide tracking obs (validated against --check-config output):
# command[0:62], motion_lookahead[62:62], motion_anchor_ori_b[62:68],
# base_ang_vel[68:71], joint_pos[71:102], joint_vel[102:133], actions[133:164]
JOINT_POS_SLICE = slice(71, 102)  # 31 joint positions
BASE_ANG_VEL_SLICE = slice(68, 71)  # 3 values


def frozen_joint_pos():
    return np.array([0.30 * math.sin(0.7 * i + 0.1) for i in range(N)], dtype=np.float32)


def frozen_joint_vel():
    return np.array([0.20 * math.cos(0.5 * i + 0.2) for i in range(N)], dtype=np.float32)


def frozen_prev_action():
    return np.array([0.15 * math.sin(0.3 * i + 0.4) for i in range(N)], dtype=np.float32)


def frozen_ref_pos():
    return np.array([0.25 * math.cos(0.6 * i + 0.3) for i in range(N)], dtype=np.float32)


def frozen_ref_vel():
    return np.array([0.10 * math.sin(0.4 * i + 0.5) for i in range(N)], dtype=np.float32)


def unit_gravity():
    g = np.array([0.2, -0.3, 0.0], dtype=np.float64)
    g[2] = -math.sqrt(max(0.0, 1.0 - g[0] * g[0] - g[1] * g[1]))
    return (g / np.linalg.norm(g)).astype(np.float32)


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / norm


def yaw_only(q):
    """Replicates TrackingAdapter::YawOnly (w,x,y,z) -> yaw-only (w,x,y,z)."""
    w, x, y, z = q
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


def quat_mul_np(a, b):
    """Hamilton product (w,x,y,z), matches Eigen quaternion multiplication."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def compute_torso_fk(pelvis_quat, waist_ypr):
    """Replicate ComputeX2TorsoOrientation: pelvis_w * Rz(yaw) * Ry(pitch) * Rx(roll)."""
    yaw, pitch, roll = waist_ypr
    return quat_mul_np(
        pelvis_quat,
        quat_mul_np(
            np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]),
            quat_mul_np(
                np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0]),
                np.array([math.cos(roll / 2), math.sin(roll / 2), 0, 0])
            )
        )
    )


def compute_observation(names, scales, robot_anchor, ref_anchor,
                        joint_pos_override=None, use_torso_anchor=False,
                        raw_pelvis_imu=None, waist_ypr=None,
                        ref_pos_override=None, ref_vel_override=None,
                        default_joint_pos_override=None,
                        preserved_align_rot=None):
    """Build observation for any mjlab tracking contract.

    Args:
        names: term names list
        scales: term scales list
        robot_anchor: robot anchor quat (w,x,y,z)
        ref_anchor: reference anchor quat (w,x,y,z)
        joint_pos_override: optional override for joint positions
        use_torso_anchor: if True, compute torso FK from raw inputs
        raw_pelvis_imu: raw pelvis IMU quat
        waist_ypr: waist angles (yaw,pitch,roll)
        ref_pos_override: optional reference joint positions (real policy)
        ref_vel_override: optional reference joint velocities (real policy)
        default_joint_pos_override: optional default joint positions
        preserved_align_rot: optional precomputed yaw alignment rotation;
            when set, uses this instead of computing from robot_anchor/ref_anchor
            (for live frames where yaw alignment is preserved from entry)
    """
    ang_vel = np.array([0.12, -0.34, 0.56], dtype=np.float32)
    if ref_pos_override is not None:
        ref_pos = np.asarray(ref_pos_override, dtype=np.float32)
    else:
        ref_pos = frozen_ref_pos()
    if ref_vel_override is not None:
        ref_vel = np.asarray(ref_vel_override, dtype=np.float32)
    else:
        ref_vel = frozen_ref_vel()

    if joint_pos_override is not None:
        joint_pos = np.asarray(joint_pos_override, dtype=np.float32)
    else:
        joint_pos = frozen_joint_pos()
    joint_vel = frozen_joint_vel()
    prev_action = frozen_prev_action()
    if default_joint_pos_override is not None:
        default_pos = np.asarray(default_joint_pos_override, dtype=np.float32)
    else:
        default_pos = np.zeros(N, dtype=np.float32)

    effective_robot_anchor = robot_anchor
    if use_torso_anchor and raw_pelvis_imu is not None and waist_ypr is not None:
        effective_robot_anchor = normalize_quat(compute_torso_fk(raw_pelvis_imu, waist_ypr))

    if preserved_align_rot is not None:
        aligned = normalize_quat(quat_mul_np(preserved_align_rot, ref_anchor))
    else:
        align_rot = quat_mul_np(yaw_only(effective_robot_anchor),
                                quat_conj(yaw_only(ref_anchor)))
        aligned = normalize_quat(quat_mul_np(align_rot, ref_anchor))

    q_robot = torch.tensor(effective_robot_anchor, dtype=torch.float64).view(1, 4)
    q_aligned = torch.tensor(aligned, dtype=torch.float64).view(1, 4)
    zero_pos = torch.zeros(1, 3, dtype=torch.float64)
    _, ori = subtract_frame_transforms(zero_pos, q_robot, zero_pos, q_aligned)
    mat = matrix_from_quat(ori)
    anchor6 = mat[..., :2].reshape(1, -1).numpy().astype(np.float32).flatten()

    segments = {
        "command": np.concatenate([ref_pos, ref_vel]),
        "motion_lookahead": np.zeros(0, dtype=np.float32),
        "projected_gravity": unit_gravity(),
        "motion_anchor_ori_b": anchor6,
        "base_ang_vel": ang_vel.astype(np.float32),
        "joint_pos": (joint_pos - default_pos),
        "joint_vel": joint_vel,
        "actions": prev_action,
    }
    obs_parts = []
    for name, scale in zip(names, scales):
        obs_parts.append(segments[name] * np.float32(scale))
    return np.concatenate(obs_parts).astype(np.float32)


def build_observation(names, scales):
    """Standard observation builder for existing contracts (torso anchor)."""
    robot_anchor = normalize_quat([0.9239, 0.0, 0.0, 0.3827])
    ref_anchor = normalize_quat([0.8536, 0.1464, 0.3536, 0.3536])
    return compute_observation(names, scales, robot_anchor, ref_anchor)


def load_weights(path):
    with open(path) as f:
        width, n = (int(x) for x in f.readline().split())
        W = np.array([float(x) for x in f.readline().split()],
                     dtype=np.float64).reshape(width, n)
        b = np.array([float(x) for x in f.readline().split()], dtype=np.float64)
    return W, b


def parse_harness(path):
    """Parse harness output with strict validation.

    Returns a dict mapping record name -> {obs: ndarray, action: ndarray}.
    Raises ValueError on malformed records (wrong count, nonfinite values,
    duplicate names, missing obs/action pair).
    """
    data = {}
    with open(path) as f:
        content = f.read().strip()
    if not content:
        raise ValueError("empty harness output file")

    lines = content.split("\n")
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            raise ValueError("malformed line (need name+kind+count): %s" % line)
        name = parts[0]
        kind = parts[1]
        try:
            count = int(parts[2])
        except ValueError:
            raise ValueError("malformed count in: %s" % line)
        if count <= 0:
            raise ValueError("non-positive count %d in: %s" % (count, line))
        if len(parts[3:]) != count:
            raise ValueError("truncated record %s %s: expected %d values, got %d" %
                             (name, kind, count, len(parts[3:])))
        vals = np.array([float(x) for x in parts[3:3 + count]], dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            idx = int(np.argmax(~np.isfinite(vals)))
            raise ValueError("nonfinite value at index %d in %s %s" %
                             (idx, name, kind))
        if kind == "obs":
            count_key = "obs_count"
        elif kind == "action":
            count_key = "action_count"
        else:
            raise ValueError("unknown record kind '%s' in: %s" % (kind, line))
        entry = data.setdefault(name, {})
        if kind in entry:
            raise ValueError("duplicate %s for '%s'" % (kind, name))
        entry[kind] = vals
        entry[count_key] = count

    # Validate each entry has both obs and action.
    for name, entry in data.items():
        if "obs" not in entry:
            raise ValueError("entry '%s' missing obs" % name)
        if "action" not in entry:
            raise ValueError("entry '%s' missing action" % name)
        if entry["obs"].shape[0] != entry.get("obs_count", 0):
            raise ValueError("entry '%s' obs shape mismatch" % name)
        if entry["action"].shape[0] != N:
            raise ValueError("entry '%s' action has %d entries, expected %d" %
                             (name, entry["action"].shape[0], N))
    return data


def compare_obs_action(fixtures, captured, name, names, scales, oracle_obs_fn=None,
                       weights_model=None):
    """Compare C++ output with oracle for a named contract.

    Returns (failures, True if skipped).  Unlike the earlier version this does
    NOT skip missing records — the parser already rejects missing entries.
    """
    if name not in captured:
        print("FAIL %s: missing from harness output (expected %s)"
              % (name, ", ".join(captured.keys())))
        return 1, False

    if oracle_obs_fn is not None:
        oracle_obs = oracle_obs_fn().astype(np.float32)
    else:
        oracle_obs = build_observation(names, scales)

    cpp_obs = captured[name]["obs"].astype(np.float32)
    if oracle_obs.shape != cpp_obs.shape:
        print("FAIL %s: obs width %s != oracle %s" %
              (name, cpp_obs.shape, oracle_obs.shape))
        return 1, False

    obs_err = np.max(np.abs(oracle_obs.astype(np.float64) - cpp_obs.astype(np.float64)))
    if obs_err > OBS_ATOL:
        idx = int(np.argmax(np.abs(oracle_obs - cpp_obs)))
        print("FAIL %s: max obs abs error %.3e > %s at index %d "
              "(oracle %.6f vs cpp %.6f)" %
              (name, obs_err, OBS_ATOL, idx, oracle_obs[idx], cpp_obs[idx]))
        return 1, False

    wname = weights_model if weights_model else name
    W_path = "%s/%s.weights.txt" % (fixtures, wname)
    W, b = load_weights(W_path)
    oracle_action = np.tanh(oracle_obs.astype(np.float64) @ W + b)
    cpp_action = captured[name]["action"]
    if not np.allclose(oracle_action, cpp_action, atol=ACT_ATOL, rtol=ACT_RTOL):
        diff = np.max(np.abs(oracle_action - cpp_action))
        idx = int(np.argmax(np.abs(oracle_action - cpp_action)))
        print("FAIL %s: max action abs error %.3e at index %d "
              "(oracle %.6f vs cpp %.6f)" %
              (name, diff, idx, oracle_action[idx], cpp_action[idx]))
        return 1, False
    print("PASS %s: obs max abs err %.2e, action within atol=%s/rtol=%s" %
          (name, obs_err, ACT_ATOL, ACT_RTOL))
    return 0, False


def check_pelvis164_waist_change(fixtures, captured, pelvis_oracle_obs):
    """Check waist-change scenario with correct joint_pos slice [71:102].

    Verifies:
    1. The anchor term [62:68] matches the entry (pelvis anchor is waist-invariant)
    2. The joint_pos term [71:102] differs from entry (waist joints modified)
    3. The full observation and action match oracle built with modified waist
    """
    if "pelvis164_waist_change" not in captured:
        print("FAIL pelvis164_waist_change: missing from harness output")
        return 1
    cpp_obs = captured["pelvis164_waist_change"]["obs"].astype(np.float32)
    # Anchor term [62:68] should be waist-invariant.
    anchor_err = np.max(np.abs(
        cpp_obs[62:68].astype(np.float64) - pelvis_oracle_obs[62:68].astype(np.float64)))
    if anchor_err > OBS_ATOL:
        print("FAIL pelvis164_waist_change: anchor term deviates (err %.3e > %s)" %
              (anchor_err, OBS_ATOL))
        return 1
    # Joint_pos [71:102] must differ (waist joints modified).
    joint_err = np.max(np.abs(
        cpp_obs[JOINT_POS_SLICE].astype(np.float64) -
        pelvis_oracle_obs[JOINT_POS_SLICE].astype(np.float64)))
    if joint_err < 1e-6:
        print("FAIL pelvis164_waist_change: joint_pos unchanged despite waist "
              "modification (max diff %.3e)" % joint_err)
        return 1

    # Build full oracle observation with modified waist joints.
    modified_jp = frozen_joint_pos().copy()
    modified_jp[12] += 0.05
    modified_jp[13] -= 0.03
    modified_jp[14] += 0.02
    robot_anchor = normalize_quat([0.85, 0.15, -0.25, 0.35])
    ref_pelvis = normalize_quat([0.80, 0.30, -0.20, 0.40])
    names = ["command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
             "joint_pos", "joint_vel", "actions"]
    scales = [1, 1, 1, 1, 1, 1, 1]
    oracle_obs = compute_observation(names, scales, robot_anchor, ref_pelvis,
                                      joint_pos_override=modified_jp)
    cpp_action = captured["pelvis164_waist_change"]["action"]
    W_path = "%s/pelvis164.weights.txt" % fixtures
    W, b = load_weights(W_path)
    oracle_action = np.tanh(oracle_obs.astype(np.float64) @ W + b)
    if not np.allclose(oracle_action, cpp_action, atol=ACT_ATOL, rtol=ACT_RTOL):
        diff = np.max(np.abs(oracle_action - cpp_action))
        idx = int(np.argmax(np.abs(oracle_action - cpp_action)))
        print("FAIL pelvis164_waist_change: max action abs error %.3e at index %d" %
              (diff, idx))
        return 1
    print("PASS pelvis164_waist_change: anchor invariant, joint_pos differs, "
          "action OK (anchor err %.2e, joint diff %.2e)" % (anchor_err, joint_err))
    return 0


def check_pelvis164_wrong_torso(fixtures, captured, pelvis_oracle_obs):
    """Check wrong-torso scenario: torso FK oracle matches, differs from pelvis."""
    if "pelvis164_wrong_torso" not in captured:
        print("FAIL pelvis164_wrong_torso: missing from harness output")
        return 1
    names = ["command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
             "joint_pos", "joint_vel", "actions"]
    scales = [1, 1, 1, 1, 1, 1, 1]
    raw_pelvis = normalize_quat([0.85, 0.15, -0.25, 0.35])
    waist = np.array([0.12, -0.08, 0.05])
    ref_pelvis = normalize_quat([0.80, 0.30, -0.20, 0.40])
    torso_oracle = compute_observation(names, scales, raw_pelvis, ref_pelvis,
                                        use_torso_anchor=True,
                                        raw_pelvis_imu=raw_pelvis, waist_ypr=waist)
    cpp_obs = captured["pelvis164_wrong_torso"]["obs"].astype(np.float32)
    if torso_oracle.shape != cpp_obs.shape:
        print("FAIL pelvis164_wrong_torso: obs width %s != oracle %s" %
              (cpp_obs.shape, torso_oracle.shape))
        return 1
    obs_err = np.max(np.abs(torso_oracle.astype(np.float64) - cpp_obs.astype(np.float64)))
    if obs_err > OBS_ATOL:
        idx = int(np.argmax(np.abs(torso_oracle - cpp_obs)))
        print("FAIL pelvis164_wrong_torso: max obs abs error %.3e > %s at idx %d" %
              (obs_err, OBS_ATOL, idx))
        return 1
    pelvis_diff = np.max(np.abs(
        pelvis_oracle_obs.astype(np.float64) - torso_oracle.astype(np.float64)))
    if pelvis_diff < 1e-4:
        print("FAIL pelvis164_wrong_torso: torso obs unexpectedly matches pelvis "
              "(max diff %.3e)" % pelvis_diff)
        return 1
    W_path = "%s/pelvis164.weights.txt" % fixtures
    W, b = load_weights(W_path)
    oracle_action = np.tanh(torso_oracle.astype(np.float64) @ W + b)
    cpp_action = captured["pelvis164_wrong_torso"]["action"]
    if not np.allclose(oracle_action, cpp_action, atol=ACT_ATOL, rtol=ACT_RTOL):
        diff = np.max(np.abs(oracle_action - cpp_action))
        idx = int(np.argmax(np.abs(oracle_action - cpp_action)))
        print("FAIL pelvis164_wrong_torso: max action abs error %.3e at index %d" %
              (diff, idx))
        return 1
    print("PASS pelvis164_wrong_torso: match torso oracle, differs from pelvis "
          "(max pelvis diff %.3e)" % pelvis_diff)
    return 0


def check_pelvis164_update(fixtures, captured):
    """Check UpdateReference scenario: reference changes but yaw alignment preserved."""
    if "pelvis164_update" not in captured:
        print("FAIL pelvis164_update: missing from harness output")
        return 1

    # Reproduce the C++ harness steps:
    # 1. BeginTracking (entry) with same inputs
    # 2. UpdateReference with new ref pos/vel and new body_quat_w(0) = [0.92,0.15,0.30,0.25]
    # 3. BuildObservation with same robot anchor
    names = ["command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
             "joint_pos", "joint_vel", "actions"]
    scales = [1, 1, 1, 1, 1, 1, 1]
    robot_anchor = normalize_quat([0.85, 0.15, -0.25, 0.35])
    initial_ref_anchor = normalize_quat([0.80, 0.30, -0.20, 0.40])

    # Compute the yaw alignment from entry (same as harness).
    align_rot = quat_mul_np(yaw_only(robot_anchor), quat_conj(yaw_only(initial_ref_anchor)))

    # New reference after UpdateReference.
    new_ref_pos = np.array([frozen_ref_pos()[i] * 0.8 for i in range(N)], dtype=np.float32)
    new_ref_vel = np.array([frozen_ref_vel()[i] * 1.2 for i in range(N)], dtype=np.float32)
    new_ref_anchor = normalize_quat([0.92, 0.15, 0.30, 0.25])

    oracle_obs = compute_observation(
        names, scales, robot_anchor, new_ref_anchor,
        ref_pos_override=new_ref_pos, ref_vel_override=new_ref_vel,
        preserved_align_rot=align_rot)

    cpp_obs = captured["pelvis164_update"]["obs"].astype(np.float32)
    if oracle_obs.shape != cpp_obs.shape:
        print("FAIL pelvis164_update: obs width %s != oracle %s" %
              (cpp_obs.shape, oracle_obs.shape))
        return 1

    obs_err = np.max(np.abs(oracle_obs.astype(np.float64) - cpp_obs.astype(np.float64)))
    if obs_err > OBS_ATOL:
        idx = int(np.argmax(np.abs(oracle_obs - cpp_obs)))
        print("FAIL pelvis164_update: max obs abs error %.3e > %s at index %d "
              "(oracle %.6f vs cpp %.6f)" %
              (obs_err, OBS_ATOL, idx, oracle_obs[idx], cpp_obs[idx]))
        return 1

    W_path = "%s/pelvis164.weights.txt" % fixtures
    W, b = load_weights(W_path)
    oracle_action = np.tanh(oracle_obs.astype(np.float64) @ W + b)
    cpp_action = captured["pelvis164_update"]["action"]
    if not np.allclose(oracle_action, cpp_action, atol=ACT_ATOL, rtol=ACT_RTOL):
        diff = np.max(np.abs(oracle_action - cpp_action))
        idx = int(np.argmax(np.abs(oracle_action - cpp_action)))
        print("FAIL pelvis164_update: max action abs error %.3e at index %d" %
              (diff, idx))
        return 1
    print("PASS pelvis164_update: UpdateReference frame matches oracle "
          "(obs err %.2e)" % obs_err)
    return 0


def check_real_policy_full(captured):
    """Full observation/action parity at multiple frames for x2_qianghuo_dr.onnx.

    The C++ harness queries the ONNX's embedded reference tables at several time steps,
    seeds BeginTracking with actual reference data, then builds observations and runs
    inference. This oracle independently loads the real ONNX with onnxruntime,
    queries reference tables at the same time steps, builds expected observations,
    and compares ALL terms element-by-element. The policy declares a torso_link anchor
    with no sensor metadata (legacy pelvis IMU), so the measured anchor is the pelvis
    IMU composed with the waist yaw/pitch/roll FK.
    """
    if not REAL_POLICY_PATH.exists():
        print("FAIL torso164_real: model not found at %s" % REAL_POLICY_PATH)
        return 1, False

    try:
        real_sess = onnxruntime.InferenceSession(
            str(REAL_POLICY_PATH),
            providers=["CPUExecutionProvider"])
    except Exception as e:
        print("FAIL torso164_real: cannot load ONNX: %s" % e)
        return 1, False

    meta = real_sess.get_modelmeta().custom_metadata_map
    body_names = [n.strip() for n in meta.get("body_names", "").split(",") if n.strip()]
    try:
        anchor_idx = body_names.index("torso_link")
    except ValueError:
        print("FAIL torso164_real: 'torso_link' not in body_names: %s" % body_names)
        return 1, False

    # Validate anchor_body_name metadata.
    anchor_body_name = meta.get("anchor_body_name", "")
    if anchor_body_name != "torso_link":
        print("FAIL torso164_real: anchor_body_name='%s', expected 'torso_link'" %
              anchor_body_name)
        return 1, False

    # Validate observation_names.
    obs_names_raw = [n.strip() for n in meta.get("observation_names", "").split(",")]
    expected_obs = ["command", "motion_lookahead", "motion_anchor_ori_b",
                    "base_ang_vel", "joint_pos", "joint_vel", "actions"]
    if obs_names_raw != expected_obs:
        print("FAIL torso164_real: observation_names %s != expected %s" %
              (obs_names_raw, expected_obs))
        return 1, False

    # Validate observation_terms_scale = all 1.0 for this policy.
    obs_scales_raw = [float(s.strip()) for s in meta.get("observation_terms_scale", "").split(",")]
    if len(obs_scales_raw) != len(expected_obs):
        print("FAIL torso164_real: observation_terms_scale length %d != %d" %
              (len(obs_scales_raw), len(expected_obs)))
        return 1, False
    for i, s in enumerate(obs_scales_raw):
        if abs(s - 1.0) > 1e-6:
            print("FAIL torso164_real: %s scale %.3f != 1.0" % (expected_obs[i], s))
            return 1, False

    # Validate default_joint_pos.
    try:
        default_joint_pos = np.array(
            [float(x) for x in meta["default_joint_pos"].split(",")],
            dtype=np.float32)
    except (KeyError, ValueError):
        print("FAIL torso164_real: cannot parse default_joint_pos")
        return 1, False
    if default_joint_pos.shape[0] != N:
        print("FAIL torso164_real: default_joint_pos has %d entries, expected %d" %
              (default_joint_pos.shape[0], N))
        return 1, False

    raw_pelvis_anchor = normalize_quat([0.85, 0.15, -0.25, 0.35])
    waist_ypr = (0.12, -0.08, 0.05)  # matches parity_harness.cc waist_ypr
    # torso_link anchor with legacy (pelvis-IMU) provenance: the measured anchor is the
    # pelvis IMU composed with the waist yaw/pitch/roll FK (ComputeX2TorsoOrientation).
    robot_anchor = raw_pelvis_anchor

    name_pairs = [(f"torso164_real_f{int(f)}", f) for f in REAL_REF_FRAMES]
    failures = 0

    for cpp_name, ts in name_pairs:
        if cpp_name not in captured:
            print("FAIL %s: expected frame missing from harness output" % cpp_name)
            failures += 1
            continue

        feed = {
            "obs": np.zeros((1, 164), dtype=np.float32),
            "time_step": np.array([[ts]], dtype=np.float32),
        }
        ref = real_sess.run(["joint_pos", "joint_vel", "body_quat_w"], feed)
        ref_pos = ref[0][0].astype(np.float64)
        ref_vel = ref[1][0].astype(np.float64)
        body_quat = ref[2][0]
        ref_anchor_q = normalize_quat(body_quat[anchor_idx])

        oracle_obs = compute_observation(
            expected_obs, obs_scales_raw, robot_anchor, ref_anchor_q,
            use_torso_anchor=True, raw_pelvis_imu=raw_pelvis_anchor, waist_ypr=waist_ypr,
            ref_pos_override=ref_pos, ref_vel_override=ref_vel,
            default_joint_pos_override=default_joint_pos)
        cpp_obs = captured[cpp_name]["obs"].astype(np.float32)

        if oracle_obs.shape != cpp_obs.shape:
            print("FAIL %s: obs width %s != oracle %s" %
                  (cpp_name, cpp_obs.shape, oracle_obs.shape))
            failures += 1
            continue

        obs_err = np.max(np.abs(oracle_obs.astype(np.float64) - cpp_obs.astype(np.float64)))
        if obs_err > OBS_ATOL:
            idx = int(np.argmax(np.abs(oracle_obs - cpp_obs)))
            print("FAIL %s: max obs abs error %.3e > %s at index %d "
                  "(oracle %.6f vs cpp %.6f)" %
                  (cpp_name, obs_err, OBS_ATOL, idx,
                   oracle_obs[idx], cpp_obs[idx]))
            failures += 1
            continue

        oracle_feed = {
            "obs": oracle_obs.reshape(1, -1).astype(np.float32),
            "time_step": np.array([[ts]], dtype=np.float32),
        }
        oracle_action = real_sess.run(["actions"], oracle_feed)[0][0]
        cpp_action = captured[cpp_name]["action"]

        if not np.allclose(oracle_action, cpp_action, atol=ACT_ATOL, rtol=ACT_RTOL):
            diff = np.max(np.abs(oracle_action - cpp_action))
            idx = int(np.argmax(np.abs(oracle_action - cpp_action)))
            print("FAIL %s: max action abs error %.3e at index %d" %
                  (cpp_name, diff, idx))
            failures += 1
            continue

        print("PASS %s: obs max err %.2e, action within atol/rtol" %
              (cpp_name, obs_err))

    if failures:
        return failures, False
    print("PASS torso164_real: all %d frames verified via Python ORT" %
          len(name_pairs))
    return 0, False


def negative_tests():
    """Run negative tests on parse_harness and comparison logic."""
    failures = 0

    # Helper to run a negative test.
    def run_neg(name, content, expected_fragment):
        try:
            tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                               delete=False)
            tmp.write(content)
            tmp.close()
            parse_harness(tmp.name)
            print("FAIL negative/%s: parse_harness did not raise" % name)
            os.unlink(tmp.name)
            return 1
        except (ValueError, Exception) as e:
            if expected_fragment in str(e):
                print("PASS negative/%s: %s" % (name, e))
                os.unlink(tmp.name)
                return 0
            print("FAIL negative/%s: unexpected error '%s' (expected '%s')" %
                  (name, e, expected_fragment))
            os.unlink(tmp.name)
            return 1

    failures += run_neg("empty", "", "empty")
    failures += run_neg("truncated_obs",
                        "test obs 164 " + "0.0 " * 100,  # only 100 values out of 164
                        "truncated")
    failures += run_neg("missing_action",
                        "test obs 164 " + "0.0 " * 164 + "\n",
                        "missing action")
    failures += run_neg("nonfinite_nan",
                        "test obs 164 " + "0.0 " * 163 + "nan\n"
                        "test action 31 " + "0.0 " * 31 + "\n",
                        "nonfinite")
    failures += run_neg("wrong_action_count",
                        "test obs 164 " + "0.0 " * 164 + "\n"
                        "test action 30 " + "0.0 " * 30 + "\n",
                        "expected 31")
    failures += run_neg("duplicate_obs",
                        "test obs 164 " + "0.0 " * 164 + "\n"
                        "test action 31 " + "0.0 " * 31 + "\n"
                        "test obs 164 " + "0.0 " * 164 + "\n",
                        "duplicate")
    failures += run_neg("negative_count",
                        "test obs -1 garbage\n",
                        "non-positive")
    return failures


def main():
    fixtures = sys.argv[1]
    harness = sys.argv[2]

    # Run negative tests first.
    neg_failures = negative_tests()
    if neg_failures:
        print("negative tests: %d FAILED" % neg_failures)
        sys.exit(1)
    print("negative tests: all passed")

    # Parse harness output (raises on malformed input).
    try:
        captured = parse_harness(harness)
    except ValueError as e:
        print("FAIL harness parse: %s" % e)
        sys.exit(1)

    failures = 0

    # Standard contracts (torso anchor, precomputed inputs).
    for name, (names, scales) in CONTRACTS.items():
        f, _ = compare_obs_action(fixtures, captured, name, names, scales)
        failures += f

    # -- Pelvis164 entry (fresh engagement from raw pelvis IMU + waist) --
    pelvis_names = ["command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                    "joint_pos", "joint_vel", "actions"]
    pelvis_scales = [1, 1, 1, 1, 1, 1, 1]
    robot_pelvis = normalize_quat([0.85, 0.15, -0.25, 0.35])
    ref_pelvis_anchor = normalize_quat([0.80, 0.30, -0.20, 0.40])

    def pelvis_oracle():
        return compute_observation(pelvis_names, pelvis_scales,
                                    robot_pelvis, ref_pelvis_anchor)

    pelvis_oracle_obs = pelvis_oracle()
    f, _ = compare_obs_action(fixtures, captured, "pelvis164", pelvis_names, pelvis_scales,
                               oracle_obs_fn=pelvis_oracle)
    failures += f

    # -- Pelvis164 re-entry (changed robot heading) --
    # Re-entry with different robot yaw: compute new robot anchor.
    rotated_pelvis = normalize_quat([0.70, 0.25, 0.10, 0.60])

    def reentry_oracle():
        return compute_observation(pelvis_names, pelvis_scales,
                                    rotated_pelvis, ref_pelvis_anchor)

    f, _ = compare_obs_action(fixtures, captured, "pelvis164_reentry", pelvis_names,
                               pelvis_scales, oracle_obs_fn=reentry_oracle,
                               weights_model="pelvis164")
    failures += f

    # -- Pelvis164 waist change --
    failures += check_pelvis164_waist_change(fixtures, captured, pelvis_oracle_obs)

    # -- Pelvis164 wrong torso --
    failures += check_pelvis164_wrong_torso(fixtures, captured, pelvis_oracle_obs)

    # -- Pelvis164 UpdateReference frame --
    failures += check_pelvis164_update(fixtures, captured)

    # -- Real x2_qianghuo_dr.onnx (full multi-frame parity) --
    f, _ = check_real_policy_full(captured)
    failures += f

    if failures:
        print("tracking numeric parity: %d FAILED" % failures)
        sys.exit(1)
    print("tracking numeric parity: all passed")


if __name__ == "__main__":
    main()