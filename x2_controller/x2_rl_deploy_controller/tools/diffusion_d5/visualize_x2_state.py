#!/usr/bin/env python3
"""Visualize the X2 D5 135-D state window as robot poses.

The D5 plan window is 41 token rows of 167 channels: 135 robot-state channels then a 32-channel
latent.  The 135 channels are the pelvis-rooted hybrid state (`mjlab-x2-diffusion-state-hybrid-135-v1`):

    0:3    root position        relative to the window rebase root, in the rebase yaw frame
    3:9    root rotation        Rot6D, first matrix column then second, relative to the rebase
    9:12   root linear velocity relative to the rebase
    12:15  root angular velocity rotated into the rebase yaw frame
    15:75  body positions       20 origins, each minus ITS OWN row's root, rotated by its own yaw
    75:135 body linear velocities  same convention

The channels are z-scored with the bundle's `stats.json`.  This tool denormalizes them, inverts
the hybrid transform, and turns each row into a robot pose by least-squares inverse kinematics on
the twenty observed body origins.

Two hard facts drive the design:

* Only 22 of the 31 joints move any observed origin.  The nine that cannot are pinned to the
  bundle's default pose, and every image states the reprojection residual so the reader can judge
  the fit instead of trusting it.
* The twenty origins are positions only.  A row whose state block is the raw-zero token (a
  zero-fill history start) carries no pose at all and is reported, not drawn.  That token
  denormalizes to exactly zero, not to the channel mean: the packer writes the token that
  decodes to zeros, so detection is an absolute check and not a "close to the mean" test.

Generalised residual: a generated row is whatever the sampler returned, so its body origins need
not be consistent with any joint pose.  Each image states its reprojection residual, and a row
above 50 mm is marked LOW CONFIDENCE instead of being silently drawn as if it were a measurement.

Terms (docs/glossary.md): a ROW is one token of 167 values, a WINDOW is 41 rows of one denoised
trajectory, a TICK is one controller cycle, a RECORD is the window binary one controller process
wrote, and an ENTRY is one cycle's block inside that record.  The code below keeps the historical
word "record" for an entry (`TraceRecord`, `parse_record`) because those names came first; the
command line uses the glossary words.

Public functions
----------------
`X2Model`                     model, contract, statistics and the IK solver
`render_pose`                 (1) 31 joint angles -> one PNG
`body_positions_to_joints`    (2) 20 body origins -> 31 joint angles (+ residual per body)
`visualize_window`            (3) an (N,135) state window -> one labelled PNG per row
`parse_window_trace`          (4) one record -> its entries
`main`                        (5) the command-line pipeline

Usage
-----
    python3 visualize_x2_state.py --list-records
    python3 visualize_x2_state.py --record FILE --list-entries
    python3 visualize_x2_state.py --record logs/hardware_runs/d5-window-*.bin \
        --entry 2 --bundle-dir config/rl_model/flow36-baseline --out /tmp/x2_vis --sheet --gif
    python3 visualize_x2_state.py --record FILE --entry 3 --rows 8:25 --sheet
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import signal
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------------------------
# Frozen contract constants (must match include/x2_rl_deploy_controller/diffusion_types.h)
# ---------------------------------------------------------------------------------------------

STATE_DIM = 135
LATENT_DIM = 32
TOKEN_DIM = STATE_DIM + LATENT_DIM
WINDOW_ROWS = 41
CONTROL_HZ = 50.0  # the controller cycle rate the record's ticks count
CURRENT_ROW = 8
FUTURE_STEPS = 32

ROOT_POSITION = slice(0, 3)
ROOT_ROT6D = slice(3, 9)
ROOT_LINEAR_VELOCITY = slice(9, 12)
ROOT_ANGULAR_VELOCITY = slice(12, 15)
BODY_POSITIONS = slice(15, 75)
BODY_LINEAR_VELOCITIES = slice(75, 135)

BODY_NAMES = (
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

# The nine joints that move none of the twenty observed origins, measured on `x2_ultra.xml`
# (see docs: a body origin that lies on its own joint axis cannot observe that joint).  They stay
# at the default pose, because the state does not constrain them at all.
UNOBSERVABLE_JOINTS = (
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
    "head_yaw_joint",
    "head_pitch_joint",
)

# Observable in exact arithmetic but with a lever arm under 2 mm/rad, so the state barely sees them.
WEAKLY_OBSERVABLE_JOINTS = (
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_wrist_yaw_joint",
)

# Skeleton for the GL-free matplotlib backend: (parent body, child body).
BONES = (
    ("pelvis", "left_hip_roll_link"),
    ("left_hip_roll_link", "left_knee_link"),
    ("left_knee_link", "left_ankle_roll_link"),
    ("pelvis", "right_hip_roll_link"),
    ("right_hip_roll_link", "right_knee_link"),
    ("right_knee_link", "right_ankle_roll_link"),
    ("pelvis", "torso_link"),
    ("torso_link", "left_shoulder_roll_link"),
    ("left_shoulder_roll_link", "left_elbow_link"),
    ("left_elbow_link", "left_wrist_yaw_link"),
    ("left_wrist_yaw_link", "left_wrist_pitch_link"),
    ("left_wrist_pitch_link", "left_wrist_roll_link"),
    ("torso_link", "right_shoulder_roll_link"),
    ("right_shoulder_roll_link", "right_elbow_link"),
    ("right_elbow_link", "right_wrist_yaw_link"),
    ("right_wrist_yaw_link", "right_wrist_pitch_link"),
    ("right_wrist_pitch_link", "right_wrist_roll_link"),
    ("torso_link", "head_yaw_link"),
    ("head_yaw_link", "head_pitch_link"),
)


class VisualizeError(RuntimeError):
    """A refusal this tool states instead of drawing something wrong."""


# ---------------------------------------------------------------------------------------------
# Small linear algebra (no SciPy dependency for the geometry)
# ---------------------------------------------------------------------------------------------


def rot6d_to_matrix(six: Sequence[float]) -> np.ndarray:
    """Rebuild a rotation matrix from `[first column (3), second column (3)]`.

    Mirrors `Rot6DToMatrix` in src/diffusion_numerics.cc and mjlab `_rot6d_matrix`:
    Gram-Schmidt on the first column, then the second, then the cross product.
    """
    a = np.asarray(six[0:3], dtype=np.float64)
    b = np.asarray(six[3:6], dtype=np.float64)
    na = float(np.linalg.norm(a))
    if not na > 0.1:
        raise VisualizeError("root Rot6D first column is degenerate (no pose in this row)")
    a = a / na
    b = b - a * float(np.dot(a, b))
    nb = float(np.linalg.norm(b))
    if not nb > 0.1:
        raise VisualizeError("root Rot6D second column is degenerate (no pose in this row)")
    b = b / nb
    return np.column_stack((a, b, np.cross(a, b)))


def yaw_of(matrix: np.ndarray) -> float:
    return float(math.atan2(matrix[1, 0], matrix[0, 0]))


def yaw_matrix(yaw: float) -> np.ndarray:
    """Rz(yaw), the same convention as `YawToMatrix` in src/diffusion_numerics.cc."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def matrix_to_quat_wxyz(matrix: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion in w, x, y, z order (MuJoCo free-joint order)."""
    m = matrix
    trace = float(np.trace(m))
    q = np.zeros(4)
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q[0] = 0.25 * s
        q[1] = (m[2, 1] - m[1, 2]) / s
        q[2] = (m[0, 2] - m[2, 0]) / s
        q[3] = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q[0] = (m[2, 1] - m[1, 2]) / s
        q[1] = 0.25 * s
        q[2] = (m[0, 1] + m[1, 0]) / s
        q[3] = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q[0] = (m[0, 2] - m[2, 0]) / s
        q[1] = (m[0, 1] + m[1, 0]) / s
        q[2] = 0.25 * s
        q[3] = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q[0] = (m[1, 0] - m[0, 1]) / s
        q[1] = (m[0, 2] + m[2, 0]) / s
        q[2] = (m[1, 2] + m[2, 1]) / s
        q[3] = 0.25 * s
    n = float(np.linalg.norm(q))
    if not n > 1e-9:
        raise VisualizeError("rotation matrix does not produce a quaternion")
    return q / n


# ---------------------------------------------------------------------------------------------
# Hybrid state -> the twenty body origins
# ---------------------------------------------------------------------------------------------


@dataclass
class StateRow:
    """One decoded window row, expressed in the record's stored frame."""

    index: int
    root_position: np.ndarray
    root_rotation: np.ndarray
    body_positions: np.ndarray  # (20, 3)
    state_clean: bool
    latent_clean: bool
    is_zero_row: bool = False


def denormalize_state_rows(
    normalized: np.ndarray, state_mean: np.ndarray, state_std: np.ndarray
) -> np.ndarray:
    """Undo the bundle z-scoring on a (rows, 135) block of normalized state channels."""
    normalized = np.asarray(normalized, dtype=np.float64)
    if normalized.ndim != 2 or normalized.shape[1] != STATE_DIM:
        raise VisualizeError(
            f"expected a (rows, {STATE_DIM}) state block, got shape {normalized.shape}"
        )
    return normalized * np.asarray(state_std, dtype=np.float64) + np.asarray(
        state_mean, dtype=np.float64
    )


def hybrid_row_to_origins(hybrid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert the hybrid packer for one 135-channel row.

    Returns `(root_position, root_rotation, body_positions)` in the frame the row was stored in.
    The body block is the row's own root-relative offset rotated by the row's own yaw, so the
    inverse is `origin = root + Rz(row_yaw) @ offset` (packer: `offset = Rz(row_yaw)^T (body - root)`).
    """
    hybrid = np.asarray(hybrid, dtype=np.float64)
    if hybrid.shape != (STATE_DIM,):
        raise VisualizeError(f"expected a ({STATE_DIM},) state row, got {hybrid.shape}")
    root_position = hybrid[ROOT_POSITION].copy()
    root_rotation = rot6d_to_matrix(hybrid[ROOT_ROT6D])
    rotate = yaw_matrix(yaw_of(root_rotation))
    offsets = hybrid[BODY_POSITIONS].reshape(len(BODY_NAMES), 3)
    body_positions = root_position + (rotate @ offsets.T).T
    return root_position, root_rotation, body_positions


def decode_state_rows(
    states: np.ndarray, state_clean: Sequence[int] | None = None,
    latent_clean: Sequence[int] | None = None,
) -> list[StateRow]:
    """Denormalized (rows, 135) -> `StateRow` list. Zero-token rows are flagged, not decoded."""
    rows: list[StateRow] = []
    for index in range(states.shape[0]):
        clean_state = True if state_clean is None else bool(state_clean[index])
        clean_latent = True if latent_clean is None else bool(latent_clean[index])
        row = np.asarray(states[index], dtype=np.float64)
        if not np.all(np.isfinite(row)):
            raise VisualizeError(f"row {index} contains a non-finite state channel")
        if float(np.max(np.abs(row))) < 1e-6:
            # The raw-zero token round-trips through float32, so the check is absolute on purpose:
            # 2e-8 m of residue is still the zero-fill start, not a pose.
            rows.append(
                StateRow(index, np.zeros(3), np.eye(3), np.zeros((len(BODY_NAMES), 3)),
                         clean_state, clean_latent, is_zero_row=True)
            )
            continue
        try:
            root_position, root_rotation, body_positions = hybrid_row_to_origins(row)
        except VisualizeError:
            rows.append(
                StateRow(index, np.zeros(3), np.eye(3), np.zeros((len(BODY_NAMES), 3)),
                         clean_state, clean_latent, is_zero_row=True)
            )
            continue
        rows.append(
            StateRow(index, root_position, root_rotation, body_positions, clean_state, clean_latent)
        )
    return rows


def to_row_frame(rows: Sequence[StateRow], anchor: int = CURRENT_ROW) -> list[StateRow]:
    """Re-express every row in the anchor row's frame: anchor pelvis at the origin, identity yaw.

    Only the root pose is transformed; the joint angles the IK returns are unaffected, so the body
    geometry of each row is preserved exactly (up to its own residual).
    """
    if not 0 <= anchor < len(rows):
        raise VisualizeError(f"anchor row {anchor} is outside 0..{len(rows) - 1}")
    base = rows[anchor]
    if base.is_zero_row:
        raise VisualizeError(f"anchor row {anchor} carries no state, so no row frame exists")
    inverse = base.root_rotation.T
    transformed: list[StateRow] = []
    for row in rows:
        if row.is_zero_row:
            transformed.append(row)
            continue
        transformed.append(
            StateRow(
                index=row.index,
                root_position=inverse @ (row.root_position - base.root_position),
                root_rotation=inverse @ row.root_rotation,
                body_positions=(inverse @ (row.body_positions - base.root_position).T).T,
                state_clean=row.state_clean,
                latent_clean=row.latent_clean,
            )
        )
    return transformed


# ---------------------------------------------------------------------------------------------
# Model, contract and inverse kinematics
# ---------------------------------------------------------------------------------------------


def _import_window_trace_reader():
    """Import `read_window_trace.py` from this directory (the one byte-layout authority)."""
    path = Path(__file__).resolve().with_name("read_window_trace.py")
    if not path.is_file():
        raise VisualizeError(f"the trace reader is missing: {path}")
    spec = importlib.util.spec_from_file_location("x2_read_window_trace", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def default_model_path() -> Path | None:
    """Locate mjlab's X2 model: $X2_MODEL_XML, then the usual checkout locations."""
    env = os.environ.get("X2_MODEL_XML")
    if env:
        return Path(env)
    relative = "mjlab/src/mjlab/asset_zoo/robots/agibot_x2/xmls/x2_ultra.xml"
    candidates = [Path(__file__).resolve().parents[5] / relative]
    candidates += [Path(f"/home/{user}/projects/{relative}") for user in ("agiuser", "dev")]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


@dataclass
class X2Model:
    """The X2 MJCF, the bundle contract and statistics, and the IK solver over them."""

    model_path: Path
    bundle_dir: Path
    mujoco: object = field(repr=False)
    model: object = field(repr=False)
    data: object = field(repr=False)
    joint_names: list[str] = field(default_factory=list)
    q_default: np.ndarray = field(default_factory=lambda: np.zeros(0))
    action_scales: np.ndarray = field(default_factory=lambda: np.zeros(0))
    state_mean: np.ndarray = field(default_factory=lambda: np.zeros(0))
    state_std: np.ndarray = field(default_factory=lambda: np.zeros(0))
    body_ids: list[int] = field(default_factory=list)
    free_joint_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    joint_qpos_adr: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    joint_dof_adr: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    joint_lower: np.ndarray = field(default_factory=lambda: np.zeros(0))
    joint_upper: np.ndarray = field(default_factory=lambda: np.zeros(0))
    floor_geom_id: int = -1
    # The three sub-2-mm-lever joints are pinned by default: they are not observable in practice.
    pin_weak: bool = True

    # -- construction -------------------------------------------------------------------
    @classmethod
    def load(
        cls, model_path: Path | str, bundle_dir: Path | str, pin_weak: bool = True,
        floor: bool = False,
    ) -> "X2Model":
        import mujoco

        model_path = Path(model_path)
        bundle_dir = Path(bundle_dir)
        descriptor_path = bundle_dir / "descriptor.json"
        stats_path = bundle_dir / "stats.json"
        for path in (model_path, descriptor_path, stats_path):
            if not path.is_file():
                raise VisualizeError(f"missing required file: {path}")

        descriptor = json.loads(descriptor_path.read_text())
        statistics = json.loads(stats_path.read_text())
        contract = descriptor["action_contract"]
        joint_names = list(contract["joint_names"])
        q_default = np.asarray(contract["default_joint_position"], dtype=np.float64)
        action_scales = np.asarray(contract["action_scales"], dtype=np.float64)
        state_mean = np.asarray(statistics["state_mean"], dtype=np.float64)
        state_std = np.asarray(statistics["state_std"], dtype=np.float64)
        for name, array, width in (
            ("state_mean", state_mean, STATE_DIM),
            ("state_std", state_std, STATE_DIM),
            ("joint_names", joint_names, None),
        ):
            if width is not None and array.shape != (width,):
                raise VisualizeError(f"{bundle_dir}: {name} has shape {array.shape}, want ({width},)")
        if np.any(state_std <= 0.0):
            raise VisualizeError(f"{stats_path}: state_std has a non-positive entry")
        if descriptor["dimensions"]["state"] != STATE_DIM:
            raise VisualizeError(
                f"{descriptor_path}: state dim {descriptor['dimensions']['state']} != {STATE_DIM}"
            )

        spec = mujoco.MjSpec.from_file(str(model_path))
        # The floor is opt-in.  The state is expressed in the row-8 frame, so the ground height is
        # NOT known: `-rebase_z` only assumes the recorded pelvis stood that far above flat ground.
        # Drawing a plane by default would present that assumption as measured geometry.
        if floor:
            material = spec.add_material(
                name="x2vis_floor", rgba=[0.45, 0.47, 0.52, 1.0], emission=0.55
            )
            spec.worldbody.add_geom(
                name="x2vis_floor_geom",
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                size=[0.0, 0.0, 0.05],
                contype=0,
                conaffinity=0,
                material="x2vis_floor",
                pos=[0.0, 0.0, 0.0],
            )
        # The model ships one light that tracks the centre of mass; a fixed fill light keeps the
        # lower body out of pure black when the camera looks down at it.
        spec.worldbody.add_light(
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=[0.0, 0.0, 3.0],
            dir=[0.0, 0.0, -1.0],
            diffuse=[0.35, 0.35, 0.35],
            ambient=[0.30, 0.30, 0.30],
        )
        model = spec.compile()
        data = mujoco.MjData(model)

        model_joints = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)
        ]
        if model_joints != joint_names:
            differences = [
                f"{i}: model={m!r} contract={c!r}"
                for i, (m, c) in enumerate(zip(model_joints, joint_names))
                if m != c
            ]
            raise VisualizeError(
                "the model joint order does not match the bundle action contract; "
                f"the action vector would be misaligned ({len(model_joints)} vs "
                f"{len(joint_names)} joints). First differences: {differences[:5]}"
            )

        body_ids = []
        for name in BODY_NAMES:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id < 0:
                raise VisualizeError(f"the model has no body {name!r} (needed by the 135-D state)")
            body_ids.append(body_id)

        free = np.array([model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in range(1, model.njnt)])
        joint_qpos = np.array([model.jnt_qposadr[j] for j in range(1, model.njnt)])
        joint_dof = np.array([model.jnt_dofadr[j] for j in range(1, model.njnt)])
        joint_lower = np.array([model.jnt_range[j][0] for j in range(1, model.njnt)])
        joint_upper = np.array([model.jnt_range[j][1] for j in range(1, model.njnt)])
        floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "x2vis_floor_geom")
        instance = cls(
            model_path=model_path,
            bundle_dir=bundle_dir,
            mujoco=mujoco,
            model=model,
            data=data,
            joint_names=joint_names,
            q_default=q_default,
            action_scales=action_scales,
            state_mean=state_mean,
            state_std=state_std,
            body_ids=body_ids,
            free_joint_ids=free,
            joint_qpos_adr=joint_qpos,
            joint_dof_adr=joint_dof,
            joint_lower=joint_lower,
            joint_upper=joint_upper,
            floor_geom_id=floor_id,
            pin_weak=pin_weak,
        )
        return instance

    # -- validation ---------------------------------------------------------------------
    @property
    def joint_count(self) -> int:
        return len(self.joint_names)

    def validate_joint_angles(self, joints: Sequence[float]) -> np.ndarray:
        """Refuse anything that is not a full, finite, in-range joint vector in contract order."""
        values = np.asarray(joints, dtype=np.float64)
        if values.shape != (self.joint_count,):
            raise VisualizeError(
                f"the pose needs all {self.joint_count} joint angles in contract order; "
                f"got {values.size} value(s)"
            )
        if not np.all(np.isfinite(values)):
            bad = [self.joint_names[i] for i in np.where(~np.isfinite(values))[0]]
            raise VisualizeError(f"non-finite joint angle(s): {bad}")
        tolerance = 1e-6
        outside = [
            f"{self.joint_names[i]}={values[i]:+.4f} (range [{self.joint_lower[i]:+.4f}, "
            f"{self.joint_upper[i]:+.4f}])"
            for i in range(self.joint_count)
            if values[i] < self.joint_lower[i] - tolerance
            or values[i] > self.joint_upper[i] + tolerance
        ]
        if outside:
            raise VisualizeError("joint angle(s) outside the model limits: " + ", ".join(outside))
        return values

    # -- kinematics ---------------------------------------------------------------------
    def set_root(self, root_position: Sequence[float], root_quaternion_wxyz: Sequence[float]) -> None:
        q = np.asarray(root_quaternion_wxyz, dtype=np.float64)
        if q.shape != (4,) or not np.all(np.isfinite(q)):
            raise VisualizeError("the root quaternion must be four finite values (w, x, y, z)")
        norm = float(np.linalg.norm(q))
        if not norm > 1e-9:
            raise VisualizeError("the root quaternion is degenerate")
        self.data.qpos[0:3] = np.asarray(root_position, dtype=np.float64)
        self.data.qpos[3:7] = q / norm

    def set_joints(self, joints: Sequence[float]) -> np.ndarray:
        values = self.validate_joint_angles(joints)
        self.data.qpos[self.joint_qpos_adr] = values
        return values

    def forward(self) -> None:
        self.mujoco.mj_kinematics(self.model, self.data)
        self.mujoco.mj_comPos(self.model, self.data)

    def body_positions(self) -> np.ndarray:
        """The twenty observed origins, (20, 3), in the current model state."""
        self.forward()
        return np.array([self.data.xpos[i].copy() for i in self.body_ids])

    def body_position_jacobian(self) -> np.ndarray:
        """(60, njnt) d(origin)/dq, world frame, joint columns only."""
        jacobian = np.zeros((3 * len(self.body_ids), self.model.nv))
        for k, body_id in enumerate(self.body_ids):
            point = np.zeros((3, self.model.nv))
            rotate = np.zeros((3, self.model.nv))
            self.mujoco.mj_jacBody(self.model, self.data, point, rotate, body_id)
            jacobian[3 * k : 3 * k + 3] = point
        return jacobian[:, self.joint_dof_adr]

    # -- inverse kinematics -------------------------------------------------------------
    def solve_body_positions(
        self,
        target: np.ndarray,
        root_position: Sequence[float],
        root_rotation: np.ndarray,
        seed: Sequence[float] | None = None,
        prior_weight: float = 5e-3,
        max_evaluations: int = 200,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Least-squares IK: 20 target origins -> 31 joint angles.

        Free variables are the joints that move any observed origin.  The unobservable nine stay
        at the bundle default, and so do the three sub-2-mm-lever joints unless `pin_weak` is off:
        a joint that moves an observed origin by 0.3 mm per 10 degrees is not determined by a state
        fitted to about 1 mm, and it drifts to a joint limit instead.

        Returns `(joints, residual_per_body)` with the residual in metres.
        """
        from scipy.optimize import least_squares

        target = np.asarray(target, dtype=np.float64)
        if target.shape != (len(BODY_NAMES), 3):
            raise VisualizeError(f"target origins must be ({len(BODY_NAMES)}, 3), got {target.shape}")
        if not np.all(np.isfinite(target)):
            raise VisualizeError("target origins contain a non-finite value")

        seed = self.q_default.copy() if seed is None else self.validate_joint_angles(seed)
        self.set_root(root_position, matrix_to_quat_wxyz(root_rotation))
        free = self.free_joint_mask()
        free_index = np.where(free)[0]
        if free_index.size == 0:
            raise VisualizeError("no joint can move an observed origin; the IK has no variable")

        def assign(values: np.ndarray) -> np.ndarray:
            joints = self.q_default.copy()
            joints[free] = values
            self.data.qpos[self.joint_qpos_adr] = joints
            return joints

        def residuals(values: np.ndarray) -> np.ndarray:
            assign(values)
            error = (self.body_positions() - target).ravel()
            prior = prior_weight * (values - seed[free_index])
            return np.concatenate((error, prior))

        def jacobian(values: np.ndarray) -> np.ndarray:
            assign(values)
            return np.vstack(
                (self.body_position_jacobian()[:, free_index], prior_weight * np.eye(free_index.size))
            )

        solution = least_squares(
            residuals,
            seed[free_index],
            jac=jacobian,
            bounds=(self.joint_lower[free_index], self.joint_upper[free_index]),
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-10,
            max_nfev=max_evaluations,
        )
        joints = assign(solution.x)
        residual = np.linalg.norm(self.body_positions() - target, axis=1)
        return joints, residual

    def free_joint_mask(self) -> np.ndarray:
        pinned = set(UNOBSERVABLE_JOINTS)
        if self.pin_weak:
            pinned |= set(WEAKLY_OBSERVABLE_JOINTS)
        return np.array([name not in pinned for name in self.joint_names])

    def saturated_joints(self, joints: Sequence[float]) -> tuple[str, ...]:
        """Joints that sit on a model limit in this solution.

        A joint at a limit is a warning: the state usually does not determine it, so the solver
        stops at the bound rather than at the pose the row describes.
        """
        limit = 1e-3
        return tuple(
            name
            for index, name in enumerate(self.joint_names)
            if min(abs(joints[index] - self.joint_lower[index]),
                   abs(joints[index] - self.joint_upper[index])) < limit
        )

    def set_floor_height(self, height: float) -> None:
        if self.floor_geom_id >= 0:
            self.model.geom_pos[self.floor_geom_id, 2] = float(height)

    def action_to_joints(self, raw_action: Sequence[float]) -> np.ndarray:
        """The contract's command map: q = q_default + action_scale * raw decoder output."""
        values = np.asarray(raw_action, dtype=np.float64)
        if values.shape != (self.joint_count,):
            raise VisualizeError(
                f"a decoded action must have {self.joint_count} values, got {values.size}"
            )
        if not np.all(np.isfinite(values)):
            raise VisualizeError("the decoded action contains a non-finite value")
        return self.q_default + self.action_scales * values


# ---------------------------------------------------------------------------------------------
# (1) joint angles -> one PNG
# ---------------------------------------------------------------------------------------------

DEFAULT_AZIMUTH = 120.0
# Positive elevation puts the camera ABOVE the target.  A negative value puts it under the floor
# plane, which then hides the legs, so the default stays above the horizon.
DEFAULT_ELEVATION = 12.0


def painted_joint_note(model: X2Model) -> str:
    """Footer naming the joints that are not drawn from the state but sit at the default pose."""
    names = list(UNOBSERVABLE_JOINTS)
    if model.pin_weak:
        names += list(WEAKLY_OBSERVABLE_JOINTS)
    return (f"{len(names)} of {model.joint_count} joints cannot be read from the 20 origins and stay "
            f"at the default pose: " + ", ".join(n.replace("_joint", "").replace("_", " ") for n in names))


def make_camera(model: X2Model, points: np.ndarray, azimuth: float, elevation: float):
    """One camera framing every supplied point, so successive images are comparable."""
    mujoco = model.mujoco
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model.model, camera)
    if points.size == 0:
        camera.lookat = np.zeros(3)
        camera.distance = 2.5
    else:
        low = points.min(axis=0)
        high = points.max(axis=0)
        camera.lookat = 0.5 * (low + high)
        extent = float(np.max(high - low))
        camera.distance = max(0.9, 1.7 * extent)
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def render_pose(
    model: X2Model,
    joints: Sequence[float],
    out_path: Path | str,
    root_position: Sequence[float] = (0.0, 0.0, 0.0),
    root_quaternion_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    camera=None,
    width: int = 640,
    height: int = 480,
    renderer=None,
) -> Path:
    """(1) Render one robot pose from all 31 joint angles and save it as a PNG.

    `joints` must hold every joint of the model, in the bundle's contract order; a short, long,
    non-finite or out-of-range vector is refused with a message naming the offending joints.
    The root pose defaults to the origin with identity orientation.
    """
    model.set_root(root_position, root_quaternion_wxyz)
    model.set_joints(joints)
    model.forward()
    if camera is None:
        camera = make_camera(model, model.body_positions(), DEFAULT_AZIMUTH, DEFAULT_ELEVATION)
    own_renderer = renderer is None
    if own_renderer:
        renderer = model.mujoco.Renderer(model.model, height, width)
    try:
        renderer.update_scene(model.data, camera)
        image = renderer.render()
    finally:
        if own_renderer:
            renderer.close()
    from PIL import Image

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out_path)
    return out_path


# ---------------------------------------------------------------------------------------------
# (2) 20 body origins -> 31 joint angles
# ---------------------------------------------------------------------------------------------

def body_positions_to_joints(
    model: X2Model,
    body_positions: np.ndarray,
    root_position: Sequence[float] = (0.0, 0.0, 0.0),
    root_rotation: np.ndarray | None = None,
    seed: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(2) Convert the twenty 135-D body origins into joint angles.

    Any joint the origins cannot determine stays at the bundle default pose.  The returned
    residual is the per-body distance between the solved pose and the requested origins, in
    metres, so a caller can decide whether the fit is good enough to plot.
    """
    rotation = np.eye(3) if root_rotation is None else np.asarray(root_rotation, dtype=np.float64)
    return model.solve_body_positions(body_positions, root_position, rotation, seed=seed)


# ---------------------------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------------------------

def _label_font(size: int):
    from PIL import ImageFont

    candidates = []
    try:
        import matplotlib

        candidates.append(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")
    except Exception:  # pragma: no cover - matplotlib is optional here
        pass
    candidates += [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def compose_card(
    panels: Sequence[np.ndarray],
    titles: Sequence[str],
    header: Sequence[str],
    out_path: Path,
    footer: str = "",
) -> Path:
    """Lay panels side by side under a text header, and write the card as a PNG."""
    from PIL import Image, ImageDraw

    images = [Image.fromarray(panel) for panel in panels]
    font = _label_font(14)
    small = _label_font(12)
    # Measure before allocating: a long header must widen the card, never be clipped.
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    text_width = 0
    for line in list(header) + ([footer] if footer else []):
        text_width = max(text_width, int(probe.textlength(line, font=font)) + 16)
    panel_width = sum(image.width for image in images)
    width = max(panel_width, text_width)
    height = max(image.height for image in images)
    head = 18 * (len(header) + 1) + 8
    card = Image.new("RGB", (width, height + head + (20 if footer else 0)), (18, 18, 20))
    draw = ImageDraw.Draw(card)
    for index, line in enumerate(header):
        draw.text((8, 6 + index * 18), line, fill=(232, 232, 235), font=font)
    x = 0
    for image, title in zip(images, titles):
        card.paste(image, (x, head))
        if title:
            draw.rectangle((x, head, x + image.width, head + 18), fill=(0, 0, 0))
            draw.text((x + 6, head + 3), title, fill=(255, 224, 130), font=small)
        x += image.width
    if footer:
        draw.text((8, head + height + 3), footer, fill=(170, 200, 255), font=small)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    card.save(out_path)
    return out_path


def row_kind(index: int, executed_row: int | None = None) -> str:
    """Name a window row by its role.  The executed row wins, because its card carries the action."""
    if executed_row is not None and index == executed_row:
        return "executed"
    if index < CURRENT_ROW:
        return "past"
    if index == CURRENT_ROW:
        return "current"
    return "future"


def render_stick_figure(model: X2Model, joints, root_position, root_quaternion_wxyz, size=(6.4, 4.8)):
    """GL-free fallback: the twenty origins and the skeleton, drawn with matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.set_root(root_position, root_quaternion_wxyz)
    model.set_joints(joints)
    origins = model.body_positions()
    lookup = {name: origins[i] for i, name in enumerate(BODY_NAMES)}
    figure = plt.figure(figsize=size, dpi=100)
    axis = figure.add_subplot(111, projection="3d")
    for parent, child in BONES:
        p, c = lookup[parent], lookup[child]
        axis.plot([p[0], c[0]], [p[1], c[1]], [p[2], c[2]], color="#4da3ff", linewidth=2)
    axis.scatter(origins[:, 0], origins[:, 1], origins[:, 2], s=8, color="#ffd166")
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_zlabel("z [m]")
    centre = origins.mean(axis=0)
    radius = max(0.6, float(np.max(origins.max(axis=0) - origins.min(axis=0))) * 0.75)
    axis.set_xlim(centre[0] - radius, centre[0] + radius)
    axis.set_ylim(centre[1] - radius, centre[1] + radius)
    axis.set_zlim(centre[2] - radius, centre[2] + radius)
    axis.set_box_aspect((1, 1, 1))
    axis.view_init(elev=18, azim=-60)
    figure.tight_layout()
    figure.canvas.draw()
    width, height = figure.canvas.get_width_height()
    buffer = np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(figure)
    return buffer


# ---------------------------------------------------------------------------------------------
# (4) the controller trace
# ---------------------------------------------------------------------------------------------


@dataclass
class TraceRecord:
    """One `d5-window-*.bin` record, decoded and made addressable by this tool."""

    index: int
    control_tick: int
    status: str
    status_code: int
    selected_window_row: int
    chosen_row: int
    plan_source_tick: int
    flags: str
    rebase: np.ndarray
    state_clean: tuple[int, ...]
    latent_clean: tuple[int, ...]
    normalized_states: np.ndarray  # (41, 135) as the sampler wrote them (z-scored)
    states: np.ndarray  # (41, 135) denormalized hybrid rows, filled by attach_statistics()
    latents: np.ndarray  # (41, 32) as the sampler wrote them (z-scored)
    decoder_latent: np.ndarray  # (32,) raw latent handed to the decoder, or empty
    decoder_action: np.ndarray  # (31,) or empty
    t_wall: float | None

    @property
    def has_window(self) -> bool:
        return float(np.max(np.abs(self.normalized_states))) > 1e-9


def parse_window_trace(path: Path | str) -> tuple[dict, list[TraceRecord]]:
    """(4) Read the controller's per-cycle window trace and return `(header, records)`.

    The trace is the only debug artifact that carries the full 41 x 167 token window.  States are
    returned denormalized, because every consumer here works in physical units; use
    `record.states` with `model.state_mean`/`state_std` only if you want the z-scores back.
    Each record's `decoder_action` is the raw decoder output for the row the cycle executed.
    """
    reader = _import_window_trace_reader()
    path = Path(path)
    if not path.is_file():
        raise VisualizeError(f"trace file not found: {path}")
    records: list[TraceRecord] = []
    with path.open("rb") as handle:
        header = reader.read_header(handle)
        if header["state_dim"] != STATE_DIM or header["window_rows"] != WINDOW_ROWS:
            raise VisualizeError(
                f"{path}: header says {header['state_dim']} state channels and "
                f"{header['window_rows']} rows; this tool needs {STATE_DIM} and {WINDOW_ROWS}"
            )
        for index, chunk in reader.iter_records(handle, header["record_bytes"]):
            parsed = reader.parse_record(chunk, header)
            records.append(
                TraceRecord(
                    index=index,
                    control_tick=int(parsed["control_tick"]),
                    status=reader.status_name(parsed["step_status"]),
                    status_code=int(parsed["step_status"]),
                    selected_window_row=int(parsed["selected_window_row"]),
                    chosen_row=int(parsed["chosen_row"]),
                    plan_source_tick=int(parsed["plan_source_tick"]),
                    flags=reader.flag_names(parsed["flags"]),
                    rebase=np.array(parsed["rebase"], dtype=np.float64),
                    state_clean=tuple(parsed["state_clean"] or ()),
                    latent_clean=tuple(parsed["latent_clean"] or ()),
                    normalized_states=np.zeros((WINDOW_ROWS, STATE_DIM)),
                    states=np.zeros((WINDOW_ROWS, STATE_DIM)),
                    latents=np.zeros((WINDOW_ROWS, LATENT_DIM)),
                    decoder_latent=np.array(parsed["decoder_latent"], dtype=np.float64),
                    decoder_action=np.array(parsed["decoder_action"], dtype=np.float64),
                    t_wall=parsed["t_wall"],
                )
            )
            window = np.array(parsed["window"], dtype=np.float64).reshape(WINDOW_ROWS, TOKEN_DIM)
            records[-1].normalized_states = window[:, :STATE_DIM].copy()
            records[-1].latents = window[:, STATE_DIM:].copy()
    return header, records


def attach_statistics(records: list[TraceRecord], model: X2Model) -> None:
    """Denormalize each record's state block with the bundle statistics (in place)."""
    for record in records:
        record.states = denormalize_state_rows(
            record.normalized_states, model.state_mean, model.state_std
        )


def _row_ranges(mask: Sequence[int]) -> str:
    """Compress a 0/1 row mask into `0-8, 10, 12` so one line states which rows were fixed."""
    rows = [index for index, value in enumerate(mask) if value]
    if not rows:
        return "none"
    spans: list[str] = []
    first = last = rows[0]
    for row in rows[1:]:
        if row == last + 1:
            last = row
            continue
        spans.append(str(first) if first == last else f"{first}-{last}")
        first = last = row
    spans.append(str(first) if first == last else f"{first}-{last}")
    return ", ".join(spans)


def default_record_dir() -> Path:
    """Where the controller writes its window records: this tool's logs/hardware_runs."""
    return Path(__file__).resolve().parents[2] / "logs" / "hardware_runs"


def list_records(hint: Path | None) -> int:
    """List the window records (`d5-window-*.bin`), one line per controller process."""
    from datetime import datetime, timedelta, timezone

    reader = _import_window_trace_reader()
    directories: list[Path] = [default_record_dir()]
    if hint is not None:
        directories.insert(0, hint if hint.is_dir() else hint.parent)
    seen: set[Path] = set()
    rows: list[tuple[Path, list[str]]] = []
    for directory in directories:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("d5-window-*.bin")):
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            fields = ["?", "?", "?", "?"]
            try:
                with path.open("rb") as handle:
                    header = reader.read_header(handle)
                    ticks = [reader.parse_record(chunk, header)["control_tick"]
                             for _, chunk in reader.iter_records(handle, header["record_bytes"])]
                written = datetime.fromtimestamp(path.stat().st_mtime, timezone(timedelta(hours=8)))
                span = f"{ticks[0]}-{ticks[-1]}" if ticks else "none"
                fields = [f"{path.stat().st_size / 1024:.1f} KB",
                          str(len(ticks)),
                          span,
                          written.strftime("%Y-%m-%d %H:%M:%S")]
            except (OSError, ValueError, KeyError, IndexError) as error:
                fields = [f"unreadable: {error}", "-", "-", "-"]
            rows.append((path, fields))
    if not rows:
        print(f"no d5-window-*.bin in {', '.join(str(d) for d in directories)}")
        return 0
    rows.sort(key=lambda item: item[0].stat().st_mtime, reverse=True)
    print(f"{'record (one controller process)':52s} {'size':>10s} {'entries':>7s} "
          f"{'ticks':>13s}  written (+08)")
    for path, (size, entries, span, written) in rows:
        print(f"{path.name:52s} {size:>10s} {entries:>7s} {span:>13s}  {written}")
    print(f"\n{len(rows)} records in {', '.join(str(d) for d in directories)}")
    print("An entry is one controller cycle: the 41-row window plus the decoder's input and output.")
    return 0


def load_latent_stats(bundle_dir: str | Path | None) -> tuple[np.ndarray, np.ndarray] | None:
    """`(latent_mean, latent_std)` from the bundle, or None when it cannot be read."""
    if not bundle_dir:
        return None
    path = Path(bundle_dir) / "stats.json"
    try:
        blob = json.loads(path.read_text())
        mean = np.asarray(blob["latent_mean"], dtype=np.float64)
        std = np.asarray(blob["latent_std"], dtype=np.float64)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return (mean, std) if mean.size and mean.size == std.size else None


def decoder_latent_row(record: TraceRecord,
                       stats: tuple[np.ndarray, np.ndarray] | None) -> tuple[int, float] | None:
    """Which window row the decoder's latent came from.

    The window stores its latent half z-scored; the entry stores the raw latent the decoder was
    handed.  De-normalise the window and match, so the decode lead is measured, not assumed.
    """
    if stats is None or record.decoder_latent.size == 0:
        return None
    mean, std = stats
    if mean.size != record.latents.shape[1]:
        return None
    raw = record.latents * std + mean
    diffs = np.max(np.abs(raw - record.decoder_latent), axis=1)
    best = int(np.argmin(diffs))
    return best, float(diffs[best])


def print_entry_detail(record: TraceRecord,
                       stats: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    """One entry, field by field.  This is the `--list-entries --entry N` view.

    It reads the record alone, so it cannot say which rows will be drawn: the zero-token test runs on
    denormalized values and needs the bundle statistics.  Render the entry for that.
    """
    from datetime import datetime, timedelta, timezone

    rows = record.normalized_states.shape[0]
    print(f"entry {record.index}")
    print(f"  tick            {record.control_tick}")
    print(f"  status          {record.status} (code {record.status_code})")
    print(f"  executes        plan row {record.chosen_row}, window row {record.selected_window_row}")
    print(f"  plan source     tick {record.plan_source_tick}")
    print(f"  flags           {record.flags}")
    if record.has_window:
        print(f"  window          {rows} rows present (state and latent)")
    else:
        print("  window          none (the cycle had no accepted plan)")
    if record.has_window:
        # An empty-window record still carries mask bytes and a rebase frame from the writer, so
        # printing them would describe a window that was never built.
        if record.state_clean:
            print(f"  clean state     {_row_ranges(record.state_clean)}")
        if record.latent_clean:
            print(f"  clean latent    {_row_ranges(record.latent_clean)}")
        rebase = record.rebase
        print(f"  rebase          pos ({rebase[0]:+.4f}, {rebase[1]:+.4f}, {rebase[2]:+.4f}) m, "
              f"yaw {rebase[3]:+.4f} rad, vel ({rebase[4]:+.4f}, {rebase[5]:+.4f}, {rebase[6]:+.4f}) m/s")
    if record.decoder_action.size and float(np.max(np.abs(record.decoder_action))) > 0.0:
        action = record.decoder_action
        print(f"  decoder action  31 values, max|.| {float(np.max(np.abs(action))):.4f}, "
              f"mean|.| {float(np.mean(np.abs(action))):.4f}")
        match = decoder_latent_row(record, stats)
        if match is None:
            print("  decoder latent  row not resolved; pass --bundle-dir to match it against the window")
        else:
            row, residual = match
            selected = record.selected_window_row
            print(f"  decoder latent  window row {row} (plan row {row - CURRENT_ROW}), "
                  f"selected row {selected}: lead {row - selected:+d} "
                  f"(matched to {residual:.1e})")
    else:
        print("  decoder action  none (the cycle decoded no action)")
    if record.t_wall:
        stamp = datetime.fromtimestamp(record.t_wall, timezone(timedelta(hours=8)))
        print(f"  wall clock      {stamp.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} (+08)")


def _report_decode_lead(record: TraceRecord,
                        stats: tuple[np.ndarray, np.ndarray] | None) -> None:
    """One console line: which window row the decoder was fed, against the row the entry executed."""
    match = decoder_latent_row(record, stats)
    if match is None:
        return
    row, residual = match
    selected = record.selected_window_row
    print(f"decode   : fed window row {row} (plan row {row - CURRENT_ROW}); executed row {selected}; "
          f"lead {row - selected:+d} (matched to {residual:.1e})", flush=True)


def select_entry(entries: Sequence[TraceRecord], index: int | None, tick: int | None) -> TraceRecord:
    if not entries:
        raise VisualizeError("the record holds no complete entry")
    if tick is not None:
        matching = [r for r in entries if r.control_tick == tick]
        if not matching:
            available = ", ".join(str(r.control_tick) for r in records)
            raise VisualizeError(f"no entry at control tick {tick}; ticks in this record: {available}")
        return matching[0]
    if index is not None:
        if not 0 <= index < len(entries):
            raise VisualizeError(f"entry index {index} is outside 0..{len(entries) - 1}")
        return entries[index]
    for record in entries:
        if record.has_window:
            return record
    raise VisualizeError(
        "every entry in this record has an empty window (all cycles were waiting for a plan). "
        "Use --list-entries to see the entries, and pick one with a window."
    )


# ---------------------------------------------------------------------------------------------
# (3) the state window -> one PNG per row
# ---------------------------------------------------------------------------------------------


@dataclass
class RowResult:
    index: int
    kind: str
    state_clean: bool
    latent_clean: bool
    drawn: bool
    reason: str
    joints: np.ndarray | None = None
    root_position: np.ndarray | None = None
    residual_mm: float = float("nan")
    residual_mean_mm: float = float("nan")
    image: Path | None = None


def visualize_window(
    model: X2Model,
    states: np.ndarray,
    out_dir: Path | str,
    state_clean: Sequence[int] | None = None,
    latent_clean: Sequence[int] | None = None,
    rows: Iterable[int] | None = None,
    record_label: str = "",
    action_joints: np.ndarray | None = None,
    action_row: int | None = None,
    action_plan_row: int | None = None,
    action_note: str | None = None,
    decoded_action_raw: np.ndarray | None = None,
    width: int = 640,
    height: int = 480,
    azimuth: float = DEFAULT_AZIMUTH,
    elevation: float = DEFAULT_ELEVATION,
    floor_height: float | None = None,
    backend: str = "mujoco",
    sheet: bool = False,
    gif: bool = False,
) -> list[RowResult]:
    """(3) Turn an (N,135) denormalized state window into one labelled PNG per row.

    Rows are read outward from the current row (8, 9..40, then 7..0) so the IK seed always comes
    from a neighbouring row, which keeps the elbow and knee branches consistent.  A row the state
    cannot express (a zero-token history row) is reported instead of drawn.

    When `action_joints` is given it is rendered beside the state-derived pose for `action_row`,
    which is the only row for which a trace carries a decoded action.
    """
    from PIL import Image

    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != STATE_DIM:
        raise VisualizeError(f"expected an (N, {STATE_DIM}) window, got {states.shape}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    decoded = decode_state_rows(states, state_clean, latent_clean)
    if decoded[CURRENT_ROW].is_zero_row:
        raise VisualizeError(
            "row 8 (the current row) carries no state, so the window has no row frame. "
            "This is a zero-fill history window: pick a record whose window has content."
        )
    framed = to_row_frame(decoded, CURRENT_ROW)
    if floor_height is not None:
        model.set_floor_height(floor_height)

    selected = sorted(set(range(states.shape[0]) if rows is None else rows))
    if action_joints is not None and action_row is not None and action_row not in selected:
        print(f"note: the executed row {action_row}, the only row with the action panel, is outside "
              f"the selected rows {selected[0]}..{selected[-1]}; widen --rows to include it",
              flush=True)
    order = [i for i in [CURRENT_ROW] + list(range(CURRENT_ROW + 1, states.shape[0])) +
             list(range(CURRENT_ROW - 1, -1, -1)) if i in selected]

    # Solve in the agreed order first so the camera and the seeds share one pass.
    solutions: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    seed = model.q_default.copy()
    for index in order:
        row = framed[index]
        if row.is_zero_row:
            continue
        joints, residual = body_positions_to_joints(
            model, row.body_positions, row.root_position, row.root_rotation, seed=seed
        )
        solutions[index] = (joints, residual)
        seed = joints

    # One camera for every image: frame the state poses and the action pose together.
    points = []
    for index, (joints, _) in solutions.items():
        row = framed[index]
        model.set_root(row.root_position, matrix_to_quat_wxyz(row.root_rotation))
        model.set_joints(joints)
        points.append(model.body_positions())
    if action_joints is not None and action_row is not None and action_row in framed:
        row = framed[action_row]
        model.set_root(row.root_position, matrix_to_quat_wxyz(row.root_rotation))
        model.set_joints(action_joints)
        points.append(model.body_positions())
    camera = None
    if backend == "mujoco":
        camera = make_camera(model, np.vstack(points) if points else np.zeros((0, 3)),
                            azimuth, elevation)

    renderer = None
    if backend == "mujoco":
        renderer = model.mujoco.Renderer(model.model, height, width)
    results: list[RowResult] = []
    try:
        for index in selected:
            row = framed[index]
            kind = row_kind(index, action_row)
            if row.is_zero_row:
                results.append(
                    RowResult(index, kind, row.state_clean, row.latent_clean, False,
                              "zero-token row: no pose in the state")
                )
                continue
            joints, residual = solutions[index]
            root_position = row.root_position
            root_quaternion = matrix_to_quat_wxyz(row.root_rotation)

            def render(joints_local) -> np.ndarray:
                if backend == "mujoco":
                    model.set_root(root_position, root_quaternion)
                    model.set_joints(joints_local)
                    model.forward()
                    renderer.update_scene(model.data, camera)
                    return renderer.render()
                return render_stick_figure(model, joints_local, root_position, root_quaternion)

            header = [
                f"{record_label}  row {index:2d}/{states.shape[0] - 1}  ({kind}"
                f"{', clean' if row.state_clean else ', generated'}"
                f"{', latent clean' if row.latent_clean else ', latent generated'})",
                f"state IK residual: max {1000 * residual.max():.1f} mm, "
                f"mean {1000 * residual.mean():.1f} mm over {len(BODY_NAMES)} bodies",
                f"root: x {root_position[0]:+.3f}  y {root_position[1]:+.3f}  "
                f"z {root_position[2]:+.3f} m (row-8 frame)",
            ]
            if float(residual.max()) > 0.05:
                header[1] += "   LOW CONFIDENCE: the origins are not consistent with any joint pose"
            saturated = model.saturated_joints(joints)
            if saturated:
                header.append("at a joint limit, so not determined by the state: " + ", ".join(
                    f"{name} {np.degrees(joints[model.joint_names.index(name)]):+.1f} deg"
                    for name in saturated
                ))
            titles = ["pose from the 135-D state (least-squares IK)"]
            panels = [render(joints)]
            if action_joints is not None and action_row is not None and index != action_row:
                # Name the row that carries the action, so a reader of any card finds it.
                header.append(f"the decoded action of this cycle is drawn beside row {action_row}")
            if action_joints is not None and action_row is not None and index == action_row:
                titles.append("pose from the decoded action (contract command map)")
                panels.append(render(action_joints))
                header.append(action_note or (
                    f"this cycle decoded an action for plan row {action_plan_row} "
                    f"(window row {action_row}); the two panels should agree"
                ))
            card_path = out_dir / f"row_{index:02d}_{kind}.png"
            compose_card(panels, titles, header, card_path,
                         footer=painted_joint_note(model))
            results.append(
                RowResult(index, kind, row.state_clean, row.latent_clean, True, "",
                          joints=joints, root_position=root_position,
                          residual_mm=1000 * float(residual.max()),
                          residual_mean_mm=1000 * float(residual.mean()),
                          image=card_path)
            )
    finally:
        if renderer is not None:
            renderer.close()

    banner = record_label
    if action_joints is not None and action_row is not None:
        banner = f"{record_label} | decoded-action panel on row {action_row}"
    if sheet:
        _write_sheet(results, out_dir / "sheet.png", banner)
    if gif:
        _write_gif(results, out_dir / "window.gif", banner)
    return results


def _write_sheet(results: Sequence[RowResult], path: Path, label: str) -> Path | None:
    from PIL import Image, ImageDraw

    drawn = [r for r in results if r.drawn and r.image is not None]
    if not drawn:
        return None
    thumb_width = 240
    first = Image.open(drawn[0].image)
    scale = thumb_width / first.width
    thumb_height = int(first.height * scale)
    columns = 6
    rows = (len(drawn) + columns - 1) // columns
    pad = 6
    sheet = Image.new(
        "RGB",
        (columns * (thumb_width + pad) + pad, rows * (thumb_height + pad) + pad + 20),
        (18, 18, 20),
    )
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 3), f"{label} - {len(drawn)} rows (thumbnails)", fill=(232, 232, 235),
              font=_label_font(13))
    for position, result in enumerate(drawn):
        image = Image.open(result.image).resize((thumb_width, thumb_height))
        x = pad + (position % columns) * (thumb_width + pad)
        y = 20 + (position // columns) * (thumb_height + pad)
        sheet.paste(image, (x, y))
    sheet.save(path)
    return path


def _write_gif(results: Sequence[RowResult], path: Path, label: str, duration_ms: int = 160) -> Path | None:
    from PIL import Image

    drawn = [r for r in results if r.drawn and r.image is not None]
    if not drawn:
        return None
    frames = [Image.open(r.image).convert("RGB") for r in drawn]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)
    return path


def write_report(results: Sequence[RowResult], model: X2Model, path: Path) -> Path:
    """Per-row residuals plus the solved joint angles, as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["row", "kind", "state_clean", "latent_clean", "drawn", "reason",
             "ik_max_mm", "ik_mean_mm", "root_x", "root_y", "root_z", "image"]
            + [f"joint_{i:02d}_{name}" for i, name in enumerate(model.joint_names)]
        )
        for result in results:
            joints = [] if result.joints is None else list(result.joints)
            root = ["", "", ""] if result.root_position is None else list(result.root_position)
            writer.writerow(
                [result.index, result.kind, int(result.state_clean), int(result.latent_clean),
                 int(result.drawn), result.reason,
                 f"{result.residual_mm:.3f}", f"{result.residual_mean_mm:.3f}",
                 *root, str(result.image or "")]
                + [f"{value:.6f}" for value in joints]
            )
    return path


# ---------------------------------------------------------------------------------------------
# (5) command line
# ---------------------------------------------------------------------------------------------


def parse_row_selection(text: str | None, count: int) -> list[int] | None:
    if not text:
        return None
    indices: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            start, _, stop = part.partition(":")
            first = int(start) if start else 0
            last = int(stop) if stop else count
            indices.update(range(first, min(last, count)))
        else:
            indices.add(int(part))
    invalid = [i for i in indices if not 0 <= i < count]
    if invalid:
        raise VisualizeError(f"row indices outside 0..{count - 1}: {invalid}")
    return sorted(indices)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the X2 D5 135-D state window as robot poses.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage\n-----")[-1],
    )
    parser.add_argument("--record", "--trace", dest="record", metavar="PATH",
                        help="one record: the window binary a controller process wrote "
                             "(d5-window-<pid>-<us>.bin); --trace is the old name")
    parser.add_argument("--list-records", action="store_true", dest="list_records",
                        help="list the records found next to this tool and in --record's directory, then exit")
    parser.add_argument("--bundle-dir", help="policy bundle with descriptor.json and stats.json")
    parser.add_argument("--out", help="output directory for the PNGs")
    parser.add_argument("--model", help="X2 MJCF (default: mjlab asset_zoo x2_ultra.xml)")
    parser.add_argument("--entry", "--record-index", dest="entry", type=int, metavar="N",
                        help="entry inside the record (one per controller cycle), 0-based")
    parser.add_argument("--tick", type=int, help="select the entry whose control tick equals this value")
    parser.add_argument("--rows", help="window rows to draw, e.g. 8:25 or 0,8,9,40 (default all)")
    parser.add_argument("--list-entries", "--list", action="store_true", dest="list_entries",
                        help="list the entries inside --record and exit (no figure is drawn)")
    parser.add_argument("--limit", type=int, default=20, metavar="N",
                        help="entries to list before summarising the rest; 0 lists all (default 20)")
    parser.add_argument("--no-action-column", action="store_true",
                        help="do not draw the decoded action beside the state pose")
    parser.add_argument("--free-weak", action="store_true",
                        help="let the three sub-2-mm-lever joints (ankle pitch L/R, left wrist yaw) "
                             "float instead of staying at the default pose; the solver then tends "
                             "to park them on a joint limit")
    parser.add_argument("--pin-weak", action="store_true", help="accepted, now the default")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--azimuth", type=float, default=DEFAULT_AZIMUTH)
    parser.add_argument("--elevation", type=float, default=DEFAULT_ELEVATION)
    parser.add_argument("--backend", choices=("mujoco", "mpl"), default="mujoco")
    parser.add_argument("--sheet", action="store_true", help="also write a contact sheet")
    parser.add_argument("--gif", action="store_true", help="also write an animated GIF")
    parser.add_argument("--floor", action="store_true",
                        help="draw a ground plane at -rebase_z (an assumption about the terrain, "
                             "not a measurement)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """(5) The pipeline: trace -> records -> one record -> state window -> poses -> PNGs."""
    args = build_parser().parse_args(argv)
    try:
        if args.backend == "mujoco":
            os.environ.setdefault("MUJOCO_GL", "egl")
        if args.list_records:
            return list_records(Path(args.record) if args.record else None)

        if not args.record:
            raise VisualizeError(
                "--record PATH is required (the window binary of one controller process). "
                "Use --list-records to see the records this tool can find."
            )
        header, entries = parse_window_trace(args.record)

        if args.list_entries:
            if args.entry is not None or args.tick is not None:
                print_entry_detail(select_entry(entries, args.entry, args.tick),
                                   load_latent_stats(args.bundle_dir))
                return 0
            if args.limit < 0:
                raise VisualizeError("--limit must be 0 (all) or a positive count")
            shown = entries if args.limit == 0 else entries[:args.limit]
            print(f"{'idx':>3}  {'tick':>8}  {'status':18s} {'win_row':>7} {'plan_row':>8}  {'window':>6}  flags")
            for entry in shown:
                window = "yes" if entry.has_window else "empty"
                print(f"{entry.index:3d}  {entry.control_tick:8d}  {entry.status:18s} "
                      f"{entry.selected_window_row:7d} {entry.chosen_row:8d}  {window:>6}  "
                      f"{entry.flags}")
            with_window = sum(1 for entry in entries if entry.has_window)
            if len(shown) < len(entries):
                print(f"\nshowing entries {shown[0].index}-{shown[-1].index} of 0..{len(entries) - 1}"
                      f" (--limit 0 lists all, --entry N shows one entry's fields)")
            else:
                print()
            print(f"{len(entries)} entries, {with_window} with a window")
            ticks = [entry.control_tick for entry in entries]
            if ticks:
                span = max(ticks) - min(ticks) + 1
                print(f"covers ticks {min(ticks)}-{max(ticks)}: {span} ticks, {span / CONTROL_HZ:.2f} s "
                      f"at {CONTROL_HZ:.0f} Hz, {ticks[-1] - ticks[0] + 1 - len(ticks)} gaps")
            print("note: a record keeps its first `sim.diffusion.cycle_trace_records` entries "
                  "(default 512, 10.2 s at 50 Hz, 28.5 MB), and only the cycles this lane owned. "
                  "Records written before 2026-10-22 hold 10 entries, about 0.2 s.")
            return 0

        if not args.bundle_dir:
            raise VisualizeError("--bundle-dir is required (it holds descriptor.json and stats.json)")
        if not args.out:
            raise VisualizeError("--out is required")
        model_path = Path(args.model) if args.model else default_model_path()
        if model_path is None:
            raise VisualizeError("could not find the X2 model; pass --model PATH")

        model = X2Model.load(
            model_path, args.bundle_dir, pin_weak=not args.free_weak, floor=args.floor
        )
        attach_statistics(entries, model)
        record = select_entry(entries, args.entry, args.tick)
        if not record.has_window:
            raise VisualizeError(f"entry {record.index} (tick {record.control_tick}) has no window")

        label = (f"entry {record.index} | tick {record.control_tick} | {record.status} | "
                 f"executes plan row {record.chosen_row} (window row {record.selected_window_row}) | "
                 f"{record.flags}")
        floor_height = -float(record.rebase[2]) if args.floor else None

        action_joints = None
        action_row = None
        action_plan_row = None
        action_note = None
        if not args.no_action_column and np.any(record.decoder_action):
            action_joints = model.action_to_joints(record.decoder_action)
            match = decoder_latent_row(record, load_latent_stats(args.bundle_dir))
            if match is None:
                # Without the bundle statistics the decoded row cannot be matched, so the panel
                # stays beside the executed row and the note keeps that caveat.
                action_row = record.selected_window_row
                action_plan_row = record.chosen_row
            else:
                action_row = match[0]
                action_plan_row = match[0] - CURRENT_ROW
                lead = action_row - record.selected_window_row
                action_note = (
                    f"decoded from window row {action_row} (plan row {action_plan_row}); this cycle "
                    f"executed window row {record.selected_window_row}, so the decode lead is {lead:+d} "
                    f"and the two panels describe different rows"
                    if lead else
                    f"this cycle decoded an action for plan row {action_plan_row} "
                    f"(window row {action_row}); the two panels should agree"
                )

        _report_decode_lead(record, load_latent_stats(args.bundle_dir))

        results = visualize_window(
            model,
            record.states,
            args.out,
            state_clean=record.state_clean,
            latent_clean=record.latent_clean,
            rows=parse_row_selection(args.rows, record.states.shape[0]),
            record_label=label,
            action_joints=action_joints,
            action_row=action_row,
            action_plan_row=action_plan_row,
            action_note=action_note,
            width=args.width,
            height=args.height,
            azimuth=args.azimuth,
            elevation=args.elevation,
            floor_height=floor_height,
            backend=args.backend,
            sheet=args.sheet,
            gif=args.gif,
        )
        out_dir = Path(args.out)
        write_report(results, model, out_dir / "rows.csv")

        drawn = [r for r in results if r.drawn]
        skipped = [r for r in results if not r.drawn]
        print(f"{label}")
        print(f"bundle   : {Path(args.bundle_dir).name}  model: {model_path}")
        print(f"frames   : {len(drawn)} drawn, {len(skipped)} skipped -> {out_dir}")
        if drawn:
            worst = max(drawn, key=lambda r: r.residual_mm)
            mean = float(np.mean([r.residual_mm for r in drawn]))
            print(f"IK fit   : worst {worst.residual_mm:.1f} mm (row {worst.index}), "
                  f"mean of per-row maxima {mean:.1f} mm")
        if skipped:
            print("skipped  : " + ", ".join(f"row {r.index} ({r.reason})" for r in skipped))
        if args.sheet:
            print(f"sheet    : {out_dir / 'sheet.png'}")
        if args.gif:
            print(f"gif      : {out_dir / 'window.gif'}")
        print(f"report   : {out_dir / 'rows.csv'}")
        return 0
    except VisualizeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    if hasattr(signal, "SIGPIPE"):
        # Die quietly on a closed pipe (`... --list-entries | head`), like any other CLI.
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        # A closed pipe (`... --list-records | head`) is not an error. Point stdout at /dev/null so
        # the interpreter's exit flush cannot raise it again.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        raise SystemExit(0)
