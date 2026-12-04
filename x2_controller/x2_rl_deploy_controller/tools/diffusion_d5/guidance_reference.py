#!/usr/bin/env python3
"""Schema and validation for the optional D5 guidance-reference world-state table.

One reference table is a compact JSON document (`x2-d5-guidance-reference-v1`) that carries a
full world-state clip exported from one original tracking NPZ file.  It is the data the guided
diffusion path fixes at reference frames `f+16` and `f+30`; the existing VAE motion table
(`q`/`dq`/`anchor_quat_wxyz`) cannot supply it.  The schema mirrors `src/diffusion_guidance.cc`
and the descriptor declaration mirrors `src/diffusion_bundle.cc`.

A bundle can list any member of its frozen VAE cohort, not only the bootstrap member.  The
bootstrap member needs no extra field; every other member embeds its original exact
`member_contract_json` text so the loader can bind those bytes to that member's
`files.contract.json` digest in the unchanged source VAE descriptor.

Pure Python: no model, torch, ONNX or numpy import.  The exporter supplies the frames; this
module only assembles and validates the document and reads the member-contract binding.

Usage (as a module):
  from guidance_reference import binding_from_contract, build_document, validate_document
"""

from __future__ import annotations

import json
import math
import string
from dataclasses import dataclass

SCHEMA_VERSION = 1
FORMAT = "x2-d5-guidance-reference"
CONTROL_HZ = 50.0
BODY_COUNT = 20
MIN_FRAMES = 17
ROOT_BODY_NAME = "pelvis"

REQUIRED_KEYS = (
    "format",
    "schema_version",
    "member_id",
    "source_motion_sha256",
    "control_hz",
    "body_names",
    "frames",
)
OPTIONAL_KEYS = ("member_contract_json",)
FRAME_KEYS = (
    "root_position",
    "root_quaternion_wxyz",
    "root_linear_velocity",
    "root_angular_velocity",
    "body_positions",
    "body_linear_velocities",
)
# A display id is also the bundle-relative file base name (`references/<id>.json`).
DISPLAY_ID_CHARS = frozenset(string.ascii_letters + string.digits + "._-")
DISPLAY_ID_MAX = 64


class GuidanceReferenceError(ValueError):
    """The guidance-reference document or the member-contract binding is invalid."""


@dataclass(frozen=True)
class ContractBinding:
    """One member's guidance binding, read from its `contract.json`."""

    member_id: str
    model_id: str
    source_motion_sha256: str
    body_names: list[str]
    body_indices: list[int]


def _is_sha256_hex(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(character in "0123456789abcdefABCDEF" for character in value)


def validate_display_id(value: object) -> str:
    """Validate one display id, which bundle tooling writes as `references/<id>.json`."""
    if not isinstance(value, str) or not (1 <= len(value) <= DISPLAY_ID_MAX):
        raise GuidanceReferenceError(
            f"display id must be a non-empty string of at most {DISPLAY_ID_MAX} characters"
        )
    if value in (".", ".."):
        raise GuidanceReferenceError("display id must not be '.' or '..'")
    if any(character not in DISPLAY_ID_CHARS for character in value):
        raise GuidanceReferenceError("display id must use only letters, digits, '_', '-', '.'")
    return value


def _require_number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GuidanceReferenceError(f"{where} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise GuidanceReferenceError(f"{where} must be finite")
    return number


def _require_vector(value: object, where: str, size: int) -> list[float]:
    if not isinstance(value, list) or len(value) != size:
        raise GuidanceReferenceError(f"{where} must have exactly {size} entries")
    return [_require_number(entry, f"{where}[{index}]") for index, entry in enumerate(value)]


def _require_body_array(value: object, where: str) -> list[list[float]]:
    if not isinstance(value, list) or len(value) != BODY_COUNT:
        raise GuidanceReferenceError(f"{where} must have exactly {BODY_COUNT} entries")
    return [_require_vector(entry, f"{where}[{index}]", 3) for index, entry in enumerate(value)]


def binding_from_contract(contract: object) -> ContractBinding:
    """Read and validate the guidance binding of one member `contract.json`.

    Returns the member id, the shared VAE cohort/student model id, the source tracking-NPZ digest
    and the tracked-body order.  The binding is exactly what the C++ loader reads (`teacher_id`,
    `model_id`, `provenance.motion_sha256`, `provenance.sensor_anchor.tracked_bodies`).
    """
    if not isinstance(contract, dict):
        raise GuidanceReferenceError("member contract must be an object")
    member_id = contract.get("teacher_id")
    if not isinstance(member_id, str) or not member_id:
        raise GuidanceReferenceError("member contract teacher_id is missing")
    model_id = contract.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise GuidanceReferenceError("member contract model_id is missing")
    control = contract.get("control")
    if not isinstance(control, dict) or control.get("control_hz") != CONTROL_HZ:
        raise GuidanceReferenceError("member contract must declare the frozen 50 Hz control rate")
    provenance = contract.get("provenance")
    if not isinstance(provenance, dict):
        raise GuidanceReferenceError("member contract has no provenance block")
    digest = provenance.get("motion_sha256")
    if not _is_sha256_hex(digest):
        raise GuidanceReferenceError("provenance.motion_sha256 must be a 64-character hex digest")
    sensor = provenance.get("sensor_anchor")
    if not isinstance(sensor, dict):
        raise GuidanceReferenceError("member contract has no provenance.sensor_anchor block")
    names = sensor.get("tracked_bodies")
    if not isinstance(names, list) or len(names) != BODY_COUNT:
        raise GuidanceReferenceError(
            f"provenance.sensor_anchor.tracked_bodies must have exactly {BODY_COUNT} entries"
        )
    if not all(isinstance(name, str) and name for name in names):
        raise GuidanceReferenceError("tracked_bodies entries must be non-empty strings")
    if len(set(names)) != BODY_COUNT:
        raise GuidanceReferenceError("tracked_bodies entries must be unique")
    if names[0] != ROOT_BODY_NAME:
        raise GuidanceReferenceError(
            f"the first tracked body must be {ROOT_BODY_NAME!r}, got {names[0]!r}"
        )
    return ContractBinding(
        str(member_id), str(model_id), str(digest).lower(), list(names), list(_body_indices(sensor))
    )


def _body_indices(sensor: dict) -> list[int]:
    indices = sensor.get("tracked_body_indices")
    if not isinstance(indices, list) or len(indices) != BODY_COUNT:
        raise GuidanceReferenceError(
            f"provenance.sensor_anchor.tracked_body_indices must have exactly {BODY_COUNT} entries"
        )
    parsed: list[int] = []
    for index, value in enumerate(indices):
        if isinstance(value, bool) or not isinstance(value, int):
            raise GuidanceReferenceError(f"tracked_body_indices[{index}] must be an integer")
        parsed.append(value)
    if len(set(parsed)) != BODY_COUNT:
        raise GuidanceReferenceError("tracked_body_indices entries must be unique")
    if any(value < 0 for value in parsed):
        raise GuidanceReferenceError("tracked_body_indices entries must be non-negative")
    return parsed


def cohort_member_contract_sha(descriptor: object, member_id: str) -> str:
    """Return the `files.contract.json` digest of a v3 source-descriptor member.

    Only the unchanged source VAE descriptor supplies this identity; a v2 descriptor (no
    members list) or a member without a declared contract digest is rejected.
    """
    if not isinstance(descriptor, dict):
        raise GuidanceReferenceError("source VAE descriptor must be an object")
    if descriptor.get("version") != 3:
        raise GuidanceReferenceError("the source VAE descriptor is not a v3 cohort")
    members = descriptor.get("members")
    if not isinstance(members, list):
        raise GuidanceReferenceError("the source VAE descriptor has no members list")
    matches = [
        member for member in members
        if isinstance(member, dict) and member.get("teacher_id") == member_id
    ]
    if len(matches) != 1:
        raise GuidanceReferenceError(
            f"member {member_id!r} is not a unique member of the source VAE cohort"
        )
    files = matches[0].get("files")
    entry = files.get("contract.json") if isinstance(files, dict) else None
    digest = entry.get("sha256") if isinstance(entry, dict) else None
    if not _is_sha256_hex(digest):
        raise GuidanceReferenceError(f"member {member_id!r} contract.json sha256 is missing")
    return str(digest).lower()


def build_document(*, member_id: str, source_motion_sha256: str, body_names: list[str],
                   frames: list[dict], member_contract_json: str | None = None) -> dict:
    """Assemble the reference document from already extracted plain nested lists."""
    document = {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "member_id": member_id,
        "source_motion_sha256": source_motion_sha256,
        "control_hz": CONTROL_HZ,
        "body_names": list(body_names),
        "frames": list(frames),
    }
    if member_contract_json is not None:
        document["member_contract_json"] = member_contract_json
    return document


def validate_document(document: object, *, member_id: str, source_motion_sha256: str,
                      body_names: list[str]) -> None:
    """Validate one reference document against the member binding."""
    if not isinstance(document, dict):
        raise GuidanceReferenceError("guidance reference must be an object")
    missing = [key for key in REQUIRED_KEYS if key not in document]
    unknown = sorted(set(document) - set(REQUIRED_KEYS) - set(OPTIONAL_KEYS))
    if missing or unknown:
        raise GuidanceReferenceError(
            f"guidance reference keys must be {sorted(REQUIRED_KEYS)} (optional "
            f"{sorted(OPTIONAL_KEYS)}); missing {missing}, unknown {unknown}"
        )
    if document["format"] != FORMAT:
        raise GuidanceReferenceError(f"format must be {FORMAT!r}")
    if document["schema_version"] != SCHEMA_VERSION:
        raise GuidanceReferenceError(f"schema_version must be {SCHEMA_VERSION}")
    if document["member_id"] != member_id:
        raise GuidanceReferenceError("member_id is not the selected member")
    digest = document["source_motion_sha256"]
    if not _is_sha256_hex(digest):
        raise GuidanceReferenceError("source_motion_sha256 must be a 64-character hex digest")
    if str(digest).lower() != str(source_motion_sha256).lower():
        raise GuidanceReferenceError("source_motion_sha256 does not match the member contract")
    if document["control_hz"] != CONTROL_HZ:
        raise GuidanceReferenceError(f"control_hz must be {CONTROL_HZ}")
    names = document["body_names"]
    if not isinstance(names, list) or len(names) != BODY_COUNT:
        raise GuidanceReferenceError(f"body_names must have exactly {BODY_COUNT} entries")
    if list(names) != list(body_names):
        raise GuidanceReferenceError("body_names do not match the contract tracked-body order")
    _validate_member_contract(document.get("member_contract_json"), member_id,
                              source_motion_sha256)

    frames = document["frames"]
    if not isinstance(frames, list):
        raise GuidanceReferenceError("frames must be an array")
    if len(frames) < MIN_FRAMES:
        raise GuidanceReferenceError(
            f"guidance reference must have at least {MIN_FRAMES} frames, got {len(frames)}"
        )
    for index, frame in enumerate(frames):
        _validate_frame(frame, f"frames[{index}]")


def _validate_member_contract(embedded: object, member_id: str, source_motion_sha256: str) -> None:
    """Check the optional embedded member contract is self-consistent with the table."""
    if embedded is None:
        return
    if not isinstance(embedded, str) or not embedded:
        raise GuidanceReferenceError("member_contract_json must be a non-empty string")
    try:
        contract = json.loads(embedded)
    except (ValueError, json.JSONDecodeError) as exc:
        raise GuidanceReferenceError(f"member_contract_json is not valid JSON: {exc}") from exc
    if not isinstance(contract, dict):
        raise GuidanceReferenceError("member_contract_json must be a JSON object")
    if contract.get("teacher_id") != member_id:
        raise GuidanceReferenceError("member_contract_json teacher_id is not the reference member")
    if not isinstance(contract.get("model_id"), str) or not contract["model_id"]:
        raise GuidanceReferenceError("member_contract_json has no model_id")
    provenance = contract.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("motion_sha256") != source_motion_sha256:
        raise GuidanceReferenceError(
            "member_contract_json provenance.motion_sha256 is not the reference source digest"
        )


def _validate_frame(frame: object, where: str) -> None:
    if not isinstance(frame, dict) or set(frame) != set(FRAME_KEYS):
        raise GuidanceReferenceError(f"{where} keys must be {sorted(FRAME_KEYS)}")
    root_position = _require_vector(frame["root_position"], f"{where}.root_position", 3)
    quaternion = _require_vector(frame["root_quaternion_wxyz"], f"{where}.root_quaternion_wxyz", 4)
    root_velocity = _require_vector(frame["root_linear_velocity"], f"{where}.root_linear_velocity", 3)
    _require_vector(frame["root_angular_velocity"], f"{where}.root_angular_velocity", 3)
    body_positions = _require_body_array(frame["body_positions"], f"{where}.body_positions")
    body_velocities = _require_body_array(
        frame["body_linear_velocities"], f"{where}.body_linear_velocities"
    )
    if math.sqrt(sum(value * value for value in quaternion)) < 1.0e-6:
        raise GuidanceReferenceError(f"{where}.root_quaternion_wxyz is degenerate")
    if root_position != body_positions[0]:
        raise GuidanceReferenceError(
            f"{where}.root_position must equal body_positions[0] (the pelvis body)"
        )
    if root_velocity != body_velocities[0]:
        raise GuidanceReferenceError(
            f"{where}.root_linear_velocity must equal body_linear_velocities[0]"
        )


__all__ = [
    "BODY_COUNT",
    "CONTROL_HZ",
    "FORMAT",
    "MIN_FRAMES",
    "OPTIONAL_KEYS",
    "REQUIRED_KEYS",
    "SCHEMA_VERSION",
    "ContractBinding",
    "GuidanceReferenceError",
    "binding_from_contract",
    "build_document",
    "cohort_member_contract_sha",
    "validate_display_id",
    "validate_document",
]
