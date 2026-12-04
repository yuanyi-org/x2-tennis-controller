#!/usr/bin/env python3
"""Frozen reference-motion window extraction for the D5 numeric oracle fixture.

The oracle fixture's world-state input must be pelvis-consistent: `root_position`,
`root_quaternion_wxyz`, `root_linear_velocity` and `root_angular_velocity` come from the SAME
pelvis body that supplies `body_positions[0]` / `body_linear_velocities[0]`.  The synthetic probe
previously broke that relation, which made the six physically-zero hybrid channels of a realistic
window explode through the 1e-6 standard deviation into ~7.6e4 normalized values.

This module reads one bounded window from a frozen mjlab tracking export (`body_pos_w`,
`body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`, wxyz quaternions, 32 bodies) and maps the
contract's tracked bodies onto the 20 D5 body slots.  Values are canonicalised to float32 FIRST;
the caller then runs the frozen mjlab float64 `world_to_hybrid`/normalization on exactly those
stored values.  The reference poses are KINEMATIC numeric test inputs, never measured history.

`load_reference_frames` is the general reader used by the guidance-reference exporter (a full
clip, at least 17 frames); `load_reference_window` is the frozen nine-row oracle entry point.

No model, torch or ONNX dependency: the extraction is testable on its own.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

WINDOW_ROWS = 9
CURRENT_ROW = 8
D5_BODY_COUNT = 20
ROOT_BODY_NAME = "pelvis"
STATE_KEYS = (
    "root_position",
    "root_quaternion_wxyz",
    "root_linear_velocity",
    "root_angular_velocity",
    "body_positions",
    "body_linear_velocities",
)
EXPECTED_SHAPES = {
    "root_position": (WINDOW_ROWS, 3),
    "root_quaternion_wxyz": (WINDOW_ROWS, 4),
    "root_linear_velocity": (WINDOW_ROWS, 3),
    "root_angular_velocity": (WINDOW_ROWS, 3),
    "body_positions": (WINDOW_ROWS, D5_BODY_COUNT, 3),
    "body_linear_velocities": (WINDOW_ROWS, D5_BODY_COUNT, 3),
}


class WorldMotionError(ValueError):
    """The reference motion window or the tracked-body mapping is invalid."""


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_tracked_body_indices(contract: dict) -> tuple[list[int], str]:
    """Return (tracked_body_indices, root_body_name) from the frozen deployment contract.

    The mapping lives in `provenance.sensor_anchor.tracked_bodies` +
    `provenance.sensor_anchor.tracked_body_indices`; the first tracked body is the pelvis that
    supplies the root pose/twist, and it must be the same body that fills D5 body slot 0.
    """
    provenance = contract.get("provenance")
    if not isinstance(provenance, dict):
        raise WorldMotionError("deployment contract has no provenance block")
    sensor = provenance.get("sensor_anchor")
    if not isinstance(sensor, dict):
        raise WorldMotionError("deployment contract has no provenance.sensor_anchor block")
    names = sensor.get("tracked_bodies")
    indices = sensor.get("tracked_body_indices")
    if not isinstance(names, list) or not isinstance(indices, list):
        raise WorldMotionError("sensor_anchor must declare tracked_bodies and tracked_body_indices")
    if len(names) != D5_BODY_COUNT or len(indices) != D5_BODY_COUNT:
        raise WorldMotionError(
            f"tracked body mapping must have {D5_BODY_COUNT} entries, got {len(names)}/{len(indices)}"
        )
    if any(isinstance(value, bool) or not isinstance(value, int) for value in indices):
        raise WorldMotionError("tracked_body_indices must be integers")
    if len(set(indices)) != D5_BODY_COUNT:
        raise WorldMotionError("tracked_body_indices must be unique")
    if any(value < 0 for value in indices):
        raise WorldMotionError("tracked_body_indices must be non-negative")
    if names[0] != ROOT_BODY_NAME:
        raise WorldMotionError(
            f"the first tracked body must be the {ROOT_BODY_NAME} root body, got {names[0]!r}"
        )
    anchor_body = sensor.get("anchor_body")
    if isinstance(anchor_body, str) and anchor_body not in names:
        raise WorldMotionError("sensor_anchor.anchor_body is not a tracked body")
    return list(indices), names[0]


def load_reference_frames(motion_path: str | Path, *, tracked_body_indices: list[int],
                          start_frame: int, frame_count: int | None = None) -> dict[str, np.ndarray]:
    """Read consecutive poses from `start_frame` and return canonical float32 D5 world states.

    `frame_count=None` reads from `start_frame` to the end of the motion.  The returned arrays
    have leading dimension `rows`; the caller validates any minimum frame count (the guidance
    reference needs at least 17).  `load_reference_window` is the frozen nine-row entry point on
    top of this reader.
    """
    if isinstance(start_frame, bool) or not isinstance(start_frame, int) or start_frame < 0:
        raise WorldMotionError("start_frame must be a non-negative integer")
    if frame_count is not None and (isinstance(frame_count, bool) or
                                    not isinstance(frame_count, int) or frame_count <= 0):
        raise WorldMotionError("frame_count must be a positive integer or None")
    path = Path(motion_path)
    if not path.is_file():
        raise WorldMotionError(f"reference motion is missing: {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            required = ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
            missing = [key for key in required if key not in data.files]
            if missing:
                raise WorldMotionError(f"reference motion is missing arrays: {missing}")
            arrays = {key: np.asarray(data[key]) for key in required}
    except (OSError, ValueError) as exc:
        raise WorldMotionError(f"cannot read reference motion {path}: {exc}") from exc
    for key, value in arrays.items():
        if value.dtype.kind != "f" or not np.isfinite(value).all():
            raise WorldMotionError(f"reference motion {key} must be finite floating point")
    total_frames = arrays["body_pos_w"].shape[0]
    if arrays["body_pos_w"].shape[1:] != (32, 3) or arrays["body_quat_w"].shape[1:] != (32, 4) or \
            arrays["body_lin_vel_w"].shape[1:] != (32, 3) or arrays["body_ang_vel_w"].shape[1:] != (32, 3):
        raise WorldMotionError("reference motion body arrays must be [frames, 32, 3|4]")
    rows = total_frames - start_frame if frame_count is None else frame_count
    if rows <= 0:
        raise WorldMotionError("the requested reference window has no frames")
    if start_frame + rows > total_frames:
        raise WorldMotionError(
            f"window {start_frame}..{start_frame + rows - 1} exceeds {total_frames} frames"
        )
    indices = np.asarray(tracked_body_indices, dtype=np.int64)
    if (indices.size != D5_BODY_COUNT or np.unique(indices).size != D5_BODY_COUNT or
            indices.min() < 0 or indices.max() >= 32):
        raise WorldMotionError(
            "tracked body indices must be 20 unique indices inside the 32-body reference motion"
        )
    root_body = int(indices[0])
    sl = slice(start_frame, start_frame + rows)
    states = {
        "root_position": arrays["body_pos_w"][sl, root_body, :],
        "root_quaternion_wxyz": arrays["body_quat_w"][sl, root_body, :],
        "root_linear_velocity": arrays["body_lin_vel_w"][sl, root_body, :],
        "root_angular_velocity": arrays["body_ang_vel_w"][sl, root_body, :],
        "body_positions": arrays["body_pos_w"][sl][:, indices, :],
        "body_linear_velocities": arrays["body_lin_vel_w"][sl][:, indices, :],
    }
    # Canonicalise to float32 FIRST; the caller computes the reference hybrid/normalized values
    # from exactly these stored numbers.
    canonical = {
        key: np.ascontiguousarray(states[key], dtype=np.float32).copy() for key in STATE_KEYS
    }
    for key in STATE_KEYS:
        if canonical[key].shape[0] != rows or not np.isfinite(canonical[key]).all():
            raise WorldMotionError(f"{key} is not finite with {rows} rows")
    if not root_body0_alias_ok(canonical):
        raise WorldMotionError("root pose/twist does not alias D5 body slot 0 (pelvis)")
    quaternion_norms = np.linalg.norm(canonical["root_quaternion_wxyz"].astype(np.float64), axis=-1)
    if np.any(quaternion_norms < 1e-6):
        raise WorldMotionError("root quaternion is degenerate")
    return canonical


def load_reference_window(motion_path: str | Path, *, tracked_body_indices: list[int],
                          start_frame: int, rows: int = WINDOW_ROWS) -> dict[str, np.ndarray]:
    """Read the frozen nine-row oracle window from `start_frame` as canonical float32 states."""
    if rows != WINDOW_ROWS:
        raise WorldMotionError(f"the oracle window must have {WINDOW_ROWS} rows, got {rows}")
    canonical = load_reference_frames(motion_path, tracked_body_indices=tracked_body_indices,
                                      start_frame=start_frame, frame_count=rows)
    for key, shape in EXPECTED_SHAPES.items():
        if canonical[key].shape != shape:
            raise WorldMotionError(f"{key} has shape {canonical[key].shape}, expected {shape}")
    return canonical


def root_body0_alias_ok(states: dict[str, np.ndarray]) -> bool:
    """True when the root pose/twist is exactly the same pelvis values as D5 body slot 0."""
    try:
        return bool(
            np.array_equal(states["root_position"], states["body_positions"][:, 0, :])
            and np.array_equal(
                states["root_linear_velocity"], states["body_linear_velocities"][:, 0, :]
            )
        )
    except (KeyError, IndexError):
        return False
