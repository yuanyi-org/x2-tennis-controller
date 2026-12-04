#!/usr/bin/env python3
"""Bake each foot's sole plane, in that foot's own frame, into a C++ header.

The frame check compares a mocap transform against the sole plane, and the sole does not move
relative to the link it is bolted to.  The plane is therefore a constant of the model, not a
run-time fit, so it belongs in a generated header.

The model and the patch are the ones `tools/racket_model_chain.py` already bakes from: the same
scene file, and the same `sole_plane_local` selection, which keeps the mesh vertices within 4 mm
of the foot's OWN lowest local z.  Selecting by lowest WORLD z was the earlier bug: at a
different ankle angle the lowest patch is a different piece of mesh, and the plane then carries
the pose into the constant.  The four refuse-to-write gates below exist because a wrong constant
here compiles and produces a wrong frame verdict at run time.

    python3 x2_controller/x2_rl_deploy_controller/tools/x2_kinematics/generate_sole_plane.py

`--check` renders the same text and compares it with the header on disk instead of writing, so a
stale header fails a test rather than passing silently.  MuJoCo and numpy are needed either way.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
# x2_kinematics -> tools -> x2_rl_deploy_controller -> x2_controller -> repository root.
REPO_ROOT = HERE.parents[3]
RACKET_MODEL_CHAIN_PATH = REPO_ROOT / "tools" / "racket_model_chain.py"
HEADER_PATH = HERE.parents[1] / "include" / "x2_rl_deploy_controller" / "x2_sole_plane_generated.h"

# The two foot bodies, in the order the header lists them: sorted by name.
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")

# Refuse-to-write gates.  A fit far outside these values means the patch is not the flat sole.
MAX_TILT_DEG = 0.5  # each normal against its own body frame's +z axis
MAX_MUTUAL_DEG = 1.0  # the two feet's normals against each other
MIN_PATCH_VERTICES = 500
MIN_EXTENT_MM = 20.0
MAX_PLANE_SHIFT_MM = 0.1  # the emitted constants against the direct fit, at a patch vertex

UP = np.array([0.0, 0.0, 1.0])


class MissingRacketModelChainError(RuntimeError):
    """`tools/racket_model_chain.py` is absent: the file this bake's patch selection comes from."""


def _load_racket_model_chain():
    """Import `tools/racket_model_chain.py` by path, so its patch selection is the authority.

    A copy of the selection would drift from the file the racket bake uses; the whole point of
    this header is that it is the same plane, measured once.  The file is easy to leave out of a
    commit, so a missing one names itself and the remedy instead of dying inside importlib.
    """
    if not RACKET_MODEL_CHAIN_PATH.is_file():
        raise MissingRacketModelChainError(
            f"required dependency is missing: {RACKET_MODEL_CHAIN_PATH}; it must be committed "
            f"alongside {Path(__file__).resolve()}")
    spec = importlib.util.spec_from_file_location("racket_model_chain", RACKET_MODEL_CHAIN_PATH)
    if spec is None or spec.loader is None:
        raise MissingRacketModelChainError(
            f"cannot load {RACKET_MODEL_CHAIN_PATH}; it must be committed alongside "
            f"{Path(__file__).resolve()}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_RACKET = None


def racket_model_chain():
    """The racket bake module, imported on first use so a missing dependency is one clear message."""
    global _RACKET
    if _RACKET is None:
        _RACKET = _load_racket_model_chain()
    return _RACKET


class SolePlaneGateError(RuntimeError):
    """A refuse-to-write gate failed.  Nothing is written."""

    def __init__(self, problems: Sequence[str]):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


class FootPlane(NamedTuple):
    """One foot's sole measured in that foot body's own frame."""

    body_name: str
    normal: np.ndarray  # float32[3]; unit, upward, in the foot's own frame
    offset: np.float32  # metres; the plane is `normal . x = offset`, and it is negative
    extent_mm: np.ndarray  # float32[2]; patch bounding extent in the frame's x and y
    vertex_count: int
    patch: np.ndarray  # float64[N, 3]; the selected vertices, in the foot's own frame
    fit_normal: np.ndarray  # float64[3]; the direct least-squares normal, before rendering
    fit_offset: float  # float64; the direct least-squares offset, before rendering


def angle_deg(first, second) -> float:
    """Angle between two vectors in degrees.  A zero vector is a caller error."""
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(min(1.0, max(-1.0, cosine))))


def plane_shift_mm(foot: FootPlane) -> float:
    """The largest move, at a patch vertex, that the emitted constants make to the plane.

    A patch vertex sits up to half the selection band off its own plane, so the absolute
    residual against the plane is not the gate: the gate is the CHANGE that rounding the
    constants to the header's `float` makes to that residual.
    """
    emitted = foot.patch @ foot.normal.astype(float) - float(foot.offset)
    direct = foot.patch @ foot.fit_normal - foot.fit_offset
    return float(np.abs(emitted - direct).max() * 1e3)


def model_and_data(model=None, data=None):
    """The model `racket_model_chain` bakes from, at the pose that script loads it at."""
    racket = racket_model_chain()
    if model is None:
        model = mujoco.MjModel.from_xml_path(str(REPO_ROOT / racket.SCENE))
    if data is None:
        data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0
    data.qpos[0:3] = 0.0
    data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(model, data)
    return model, data


def measure_foot(model, data, body_name: str) -> FootPlane:
    """The sole patch of one foot, in that foot's own frame, and the plane through it.

    `racket_model_chain.sole_plane_local` decides the patch and the normal.  It drops the vertex
    set, which the extent and the round-trip gate need, so the set is rebuilt here from the same
    expression and checked against it: the same count and the same centroid.
    """
    racket = racket_model_chain()
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body < 0:
        raise ValueError(f"model has no body {body_name!r}")
    origin = np.asarray(data.xpos[body], dtype=float)
    rotation = np.asarray(data.xmat[body], dtype=float).reshape(3, 3)
    local = (racket.mesh_vertices(model, data, body_name) - origin) @ rotation
    patch = local[local[:, 2] < local[:, 2].min() + 0.004]

    normal, centre, count = racket.sole_plane_local(model, data, body_name)
    normal = np.asarray(normal, dtype=float)
    centre = np.asarray(centre, dtype=float)
    if len(patch) != count or not np.allclose(patch.mean(0), centre, atol=1e-12, rtol=0.0):
        raise ValueError(
            f"{body_name}: the rebuilt patch is not the one sole_plane_local selected "
            f"({len(patch)} vertices against {count})")

    offset = float(normal @ centre)
    extent_mm = (patch.max(0) - patch.min(0)) * 1e3
    return FootPlane(
        body_name=body_name,
        normal=normal.astype(np.float32),
        offset=np.float32(offset),
        extent_mm=extent_mm[0:2].astype(np.float32),
        vertex_count=int(count),
        patch=patch,
        fit_normal=normal,
        fit_offset=offset,
    )


def gate_violations(feet: Sequence[FootPlane]) -> list[str]:
    """Every refuse-to-write gate that `feet` fails, one line each.  Empty means pass."""
    problems: list[str] = []
    for foot in feet:
        tilt = angle_deg(foot.normal, UP)
        if tilt > MAX_TILT_DEG:
            problems.append(
                f"{foot.body_name}: the normal is {tilt:.4f} deg from +z, limit {MAX_TILT_DEG}")
        if foot.vertex_count < MIN_PATCH_VERTICES:
            problems.append(
                f"{foot.body_name}: the patch has {foot.vertex_count} vertices, "
                f"minimum {MIN_PATCH_VERTICES}")
        for axis, extent in zip(("x", "y"), foot.extent_mm):
            if float(extent) < MIN_EXTENT_MM:
                problems.append(
                    f"{foot.body_name}: the patch extent is {float(extent):.4f} mm in {axis}, "
                    f"minimum {MIN_EXTENT_MM}")
        shift = plane_shift_mm(foot)
        if shift > MAX_PLANE_SHIFT_MM:
            problems.append(
                f"{foot.body_name}: the emitted plane differs from the direct fit by "
                f"{shift:.6f} mm at a patch vertex, limit {MAX_PLANE_SHIFT_MM}")
    if len(feet) > 1:
        mutual = angle_deg(feet[0].normal, feet[1].normal)
        if mutual > MAX_MUTUAL_DEG:
            problems.append(
                f"the two feet's normals differ by {mutual:.4f} deg, limit {MAX_MUTUAL_DEG}")
    return problems


def validate_foot_planes(model=None, data=None) -> list[FootPlane]:
    """Fit both soles, run every refuse-to-write gate, and return them in sorted body order.

    The test suite re-runs this against the model: a header that no longer matches the model is
    a wrong frame check that still compiles, so the gate and the file must fail together.
    """
    model, data = model_and_data(model, data)
    feet = [measure_foot(model, data, name) for name in sorted(FEET)]
    problems = gate_violations(feet)
    if problems:
        raise SolePlaneGateError(problems)
    return feet


def print_measurements(feet: Sequence[FootPlane]) -> None:
    """Print every measured value the gates used, so a passing run leaves evidence."""
    for foot in feet:
        print(f"{foot.body_name}: {foot.vertex_count} patch vertices, "
              f"normal ({foot.normal[0]:.9f}, {foot.normal[1]:.9f}, {foot.normal[2]:.9f}), "
              f"offset {float(foot.offset) * 1e3:.6f} mm, "
              f"{angle_deg(foot.normal, UP):.6f} deg off +z, "
              f"extent {float(foot.extent_mm[0]):.3f} x {float(foot.extent_mm[1]):.3f} mm, "
              f"{plane_shift_mm(foot):.2e} mm from the direct fit")
    if len(feet) > 1:
        print(f"left/right mutually: {angle_deg(feet[0].normal, feet[1].normal):.6f} deg")


def _f(value) -> str:
    """A C++ float literal that denotes exactly one float32 value.

    Nine significant digits is float32's round-trip precision, so the literal parses back to
    the same bits the gates checked, and the text does not depend on the numpy version's repr
    style.  A literal with no `.` or exponent would not be a `float` in C++, so one is added.
    """
    text = f"{float(np.float32(value)):.9g}"
    return (text if ("." in text or "e" in text) else text + ".0") + "f"


def _vec(values) -> str:
    return "{" + ", ".join(_f(v) for v in values) + "}"


def render_header(feet: Sequence[FootPlane]) -> str:
    """Render the complete generated header text for `feet`.

    No timestamp and no absolute path is emitted, and the entries are in sorted body order, so
    the same model always renders the same bytes.
    """
    racket = racket_model_chain()
    lines: list[str] = []
    lines.append("// Generated by x2_controller/x2_rl_deploy_controller/tools/x2_kinematics/generate_sole_plane.py")
    lines.append("// from " + racket.SCENE + ".  Do not edit by hand: regenerate with")
    lines.append("//")
    lines.append("//   python3 x2_controller/x2_rl_deploy_controller/tools/x2_kinematics/generate_sole_plane.py --check")
    lines.append("//")
    lines.append("// Each foot's sole plane, in that foot body's own frame.  It is a constant: the sole")
    lines.append("// does not move relative to the link it is bolted to.  The patch is the mesh vertices")
    lines.append("// within 4 mm of that foot's own lowest local z, least-squares fitted.")
    lines.append("//")
    lines.append("//   offset     metres; the plane is { x : normal . x = offset }")
    lines.append("//   extent_mm  millimetres; the patch's bounding extent in the foot frame's x and y")
    lines.append("#pragma once")
    lines.append("")
    lines.append("namespace x2::kinematics::sole")
    lines.append("{")
    lines.append("")
    lines.append(f"inline constexpr int kSoleCount = {len(feet)};")
    lines.append("")
    lines.append("struct SolePlaneDef")
    lines.append("{")
    lines.append('  const char *body_name;   ///< "left_ankle_roll_link" / "right_ankle_roll_link"')
    lines.append("  float normal[3];         ///< unit UPWARD normal of the sole in the body's own frame (~ +z)")
    lines.append("  float offset;            ///< plane is { x : normal . x = offset } in the body frame; NEGATIVE")
    lines.append("  float extent_mm[2];      ///< patch bounding extent, diagnostic only")
    lines.append("  int vertex_count;        ///< patch vertex count")
    lines.append("};")
    lines.append("")
    lines.append("inline constexpr SolePlaneDef kSolePlanes[kSoleCount] = {")
    for foot in feet:
        lines.append(f'  {{"{foot.body_name}", {_vec(foot.normal)},')
        lines.append(f"   {_f(foot.offset)}, {_vec(foot.extent_mm)}, {foot.vertex_count}}},")
    lines.append("};")
    lines.append("")
    lines.append("}  // namespace x2::kinematics::sole")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="compare the rendered header with the file on disk; do not write it")
    arguments = parser.parse_args(list(argv) if argv is not None else None)

    try:
        feet = validate_foot_planes()
    except MissingRacketModelChainError as error:
        print(f"FAIL  {error}")
        print("FAIL  the header was not written")
        return 1
    except SolePlaneGateError as error:
        for problem in error.problems:
            print(f"REFUSING: {problem}")
        print("REFUSING: the header was not written")
        return 1

    print_measurements(feet)
    rendered = render_header(feet)

    if arguments.check:
        if not HEADER_PATH.exists():
            print(f"FAIL  {HEADER_PATH} is missing")
            return 1
        if HEADER_PATH.read_text() != rendered:
            print(f"FAIL  {HEADER_PATH} is stale; rerun without --check")
            return 1
        print(f"PASS  {HEADER_PATH} is current")
        return 0

    HEADER_PATH.write_text(rendered)
    print(f"wrote {HEADER_PATH}: {len(feet)} soles, {len(rendered.encode())} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
