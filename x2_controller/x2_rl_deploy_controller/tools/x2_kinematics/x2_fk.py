#!/usr/bin/env python3
"""Forward kinematics for the X2 from the generated table.  Numpy only.

    table = json.loads(Path("x2_body_table.json").read_text())
    kin = X2Kinematics(table)
    result = kin.forward(q, root_pos, root_quat_wxyz)
    result.body_positions[kin.tracked_indices]      # the tracked 20, contract order

This is the reference implementation for the C++ port in the controller.  It
reads the table only, so it needs neither MuJoCo nor the model files.

Conventions, all inherited from the table and MuJoCo:

* quaternions are `wxyz` and compose with the Hamilton product;
* a body frame is placed at `xpos[body] = xpos[parent] + R(xquat[parent]) @ pos[body]`
  and oriented as `xquat[body] = xquat[parent] * quat[body] * Q(axis, q_joint)`;
* every hinge anchor sits at its own body origin (MuJoCo `jnt_pos` is zero for
  every hinge in this model), so a joint rotation never moves its own body
  origin;
* the root body's free joint takes its pose from the caller, and the root body's
  own `pos`/`quat` entries are therefore unused.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions (or of arrays, last axis = 4)."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a wxyz quaternion."""
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        raise ValueError("degenerate quaternion")
    s = 2.0 / n
    return np.array([
        [1.0 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1.0 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1.0 - s * (x * x + y * y)],
    ])


def axis_angle_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    """wxyz quaternion for a rotation of `angle` about `axis` (unit or not)."""
    half = 0.5 * float(angle)
    n = float(np.linalg.norm(axis))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    s = np.sin(half) / n
    return np.array([np.cos(half), axis[0] * s, axis[1] * s, axis[2] * s])


@dataclass
class FkResult:
    body_positions: np.ndarray    # (nbody, 3) world frame
    body_quaternions: np.ndarray  # (nbody, 4) wxyz, world from body
    body_linear_velocities: np.ndarray | None = None  # (nbody, 3), None if not asked
    body_angular_velocities: np.ndarray | None = None


class X2Kinematics:
    def __init__(self, table: dict):
        self.body_names = [b["name"] for b in table["bodies"]]
        self.joint_names = [j["name"] for j in table["joints"]]
        self.nbody = len(self.body_names)
        self.njoint = len(self.joint_names)

        self.parent = np.array([b["parent"] for b in table["bodies"]], dtype=np.int64)
        self.pos = np.array([b["pos"] for b in table["bodies"]], dtype=float)
        self.quat = np.array([b["quat"] for b in table["bodies"]], dtype=float)
        # -1 for a body that carries no hinge.
        self.body_joint = np.array(
            [self.joint_names.index(b["joint"]) if b["joint"] else -1 for b in table["bodies"]],
            dtype=np.int64,
        )
        self.axis = np.array([j["axis"] for j in table["joints"]], dtype=float)

        self.root_index = self.body_names.index(table["root_body"])
        # MuJoCo reads the free body's pose from qpos, never from body_pos, and so does
        # forward() below.  The table's own offset for the root is therefore unused;
        # verify_x2_fk.py proves that by comparing against MuJoCo, whose model keeps it.
        # Record it so a reader is not surprised.
        self.root_table_pos = self.pos[self.root_index].copy()
        self.tracked_indices = np.array(
            [self.body_names.index(name) for name in table["tracked_bodies"]], dtype=np.int64)

        for b in range(self.nbody):
            if b == 0:
                # MuJoCo's body 0 is the world; it is its own parent and carries no offset.
                if self.parent[0] != 0:
                    raise ValueError("body 0 must be the world body")
                continue
            if self.parent[b] >= b:
                raise ValueError(f"body table is not in topological order at body {b}")
        if self.parent[self.root_index] != 0:
            raise ValueError(f"root body {table['root_body']} must hang from the world body")

    # ------------------------------------------------------------------ helpers
    def body_index(self, name: str) -> int:
        return self.body_names.index(name)

    def joint_index(self, name: str) -> int:
        return self.joint_names.index(name)

    def joint_vector(self, by_name: dict[str, float], *, default: float = 0.0) -> np.ndarray:
        """Build the joint vector from a mapping of measured joint names to values."""
        q = np.full(self.njoint, default, dtype=float)
        for index, name in enumerate(self.joint_names):
            if name in by_name:
                q[index] = by_name[name]
        return q

    # --------------------------------------------------------------- kinematics
    def forward(self, q: np.ndarray, root_pos: np.ndarray, root_quat_wxyz: np.ndarray,
                qd: np.ndarray | None = None, root_velocity: np.ndarray | None = None,
                root_omega: np.ndarray | None = None) -> FkResult:
        q = np.asarray(q, dtype=float)
        if q.shape != (self.njoint,):
            raise ValueError(f"joint vector must have shape ({self.njoint},), got {q.shape}")
        root_pos = np.asarray(root_pos, dtype=float)
        root_quat = np.asarray(root_quat_wxyz, dtype=float)
        if root_pos.shape != (3,) or root_quat.shape != (4,):
            raise ValueError("root pose must be a 3-vector and a 4-element quaternion")

        xpos = np.zeros((self.nbody, 3))
        xquat = np.zeros((self.nbody, 4))
        xquat[0] = np.array([1.0, 0.0, 0.0, 0.0])  # the world body
        for b in range(1, self.nbody):
            if b == self.root_index:
                xpos[b] = root_pos
                xquat[b] = root_quat
                continue
            p = self.parent[b]
            xpos[b] = xpos[p] + quat_to_mat(xquat[p]) @ self.pos[b]
            xquat[b] = quat_mul(xquat[p], self.quat[b])
            j = self.body_joint[b]
            if j >= 0:
                xquat[b] = quat_mul(xquat[b], axis_angle_quat(self.axis[j], q[j]))

        if qd is None:
            return FkResult(body_positions=xpos, body_quaternions=xquat)

        qd = np.asarray(qd, dtype=float)
        if qd.shape != (self.njoint,):
            raise ValueError(f"joint velocity must have shape ({self.njoint},), got {qd.shape}")
        if root_velocity is None:
            root_velocity = np.zeros(3)
        if root_omega is None:
            root_omega = np.zeros(3)
        root_velocity = np.asarray(root_velocity, dtype=float)
        root_omega = np.asarray(root_omega, dtype=float)

        # A hinge rotates its own body about that body's origin, so the origin's
        # linear velocity comes only from the parent's rotation and the chain.
        vel = np.zeros((self.nbody, 3))
        omega = np.zeros((self.nbody, 3))
        for b in range(1, self.nbody):
            if b == self.root_index:
                vel[b] = root_velocity
                omega[b] = root_omega
                continue
            p = self.parent[b]
            offset = quat_to_mat(xquat[p]) @ self.pos[b]
            vel[b] = vel[p] + np.cross(omega[p], offset)
            j = self.body_joint[b]
            if j < 0:
                omega[b] = omega[p]
            else:
                axis_world = quat_to_mat(quat_mul(xquat[p], self.quat[b])) @ self.axis[j]
                omega[b] = omega[p] + axis_world * qd[j]

        return FkResult(body_positions=xpos, body_quaternions=xquat,
                        body_linear_velocities=vel, body_angular_velocities=omega)
