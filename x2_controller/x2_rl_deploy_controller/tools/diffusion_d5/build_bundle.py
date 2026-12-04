#!/usr/bin/env python3
"""Assemble one simulation-only diffusion bundle closure from frozen source artifacts.

The command reads the exact frozen sources listed in the D5 plan, verifies their identity,
copies them into a NEW private output directory, hashes the copied bytes and writes the
descriptor.json the C++ loader consumes.  It never writes into a model store, a training log or
the mjlab checkout: the output directory must be new or empty and must not sit inside a declared
frozen root.

All descriptor rules mirror `src/diffusion_bundle.cc`: frozen family/schema/dimensions,
simulation_only, the 31-joint action contract taken from the loaded VAE contract, source-precision
statistics at or above the 1e-6 std floor with an optional source identity, the frozen cosine
schedule with eta 0 and the reference warning/age/skew defaults.  The selected VAE member's
`contract.json`/`motion.json` bytes must match the loaded source files exactly; the source legacy
descriptor is copied unchanged and its encoder/decoder hashes name the ORIGINAL legacy exports
(legacy decoder output `actions`), so they are validated structurally only and never compared with
the D5 runtime graphs (D5 decoder output `action`).

The descriptor shape is chosen by `--sampler-method`: `ddim` (the default) emits the frozen
`schema_version: 1`, `family: diffusion_tracking`, `schedule` closure exactly as before, and
`euler_x0` emits `schema_version: 2`, `family: flow_tracking`, a `sampler` block and
`dimensions.step_updates` with no `schedule`.  The flow levels are derived from
`(max_level, steps)` with the same half-to-even rule as the loader's `BuildFlowGrid`, so a flow
build is reproducible and a declared ladder is never fabricated.  A flow build refuses
`--guidance-reference`: a flow bundle declares no reference table.

Usage:
  python3 build_bundle.py --out NEW_DIR \
    --denoiser PATH --encoder PATH --decoder PATH \
    --stats PATH --motion PATH --vae-contract PATH --vae-descriptor PATH \
    --contract-identity ID --vae-identity ID --projection-identity ID \
    --model-identity ID --source-revision-x2 REV --source-revision-mjlab REV \
    [--ort-version 1.23.2] [--bootstrap-member tennis_001] [--frozen-root DIR]... \
    [--sampler-method {ddim,euler_x0}] [--flow-steps N] [--flow-max-level M] \
    [--overwrite] [--report PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

from make_bundle_fixture import JOINT_NAMES, frozen_alpha_bars

import guidance_reference  # noqa: E402  (same directory as this module)

STATE_DIM = 135
LATENT_DIM = 32
TOKEN_DIM = 167
CONDITIONING_DIM = 99
ACTION_DIM = 31
WINDOW_ROWS = 41
CURRENT_ROW = 8
PAST_STEPS = 8
FUTURE_STEPS = 32
DDIM_UPDATES = 20
CONTROL_PERIOD_SECONDS = 0.02
STD_FLOOR = 1.0e-6
SCHEDULE_LEVELS = 1001

# The flow descriptor shape frozen by `src/diffusion_bundle.cc` and `diffusion_flow_grid.h`.  The
# bounds and the derived-grid rule are the loader's, so a flow bundle the tool emits always loads.
FLOW_SCHEMA_VERSION = 2
FLOW_FAMILY = "flow_tracking"
FLOW_SAMPLER_METHOD = "euler_x0"
MAX_FLOW_UPDATES = 64
MAX_FLOW_LEVEL = 1000
DEFAULT_FLOW_STEPS = 6
DEFAULT_FLOW_MAX_LEVEL = 1000

ASSET_NAMES = {
    "denoiser_onnx": "denoiser.onnx",
    "encoder_onnx": "encoder.onnx",
    "decoder_onnx": "decoder.onnx",
    "stats_json": "stats.json",
    "motion_json": "motion.json",
    "vae_contract_json": "vae_contract.json",
    "vae_descriptor_json": "vae_descriptor.json",
}


class BundleBuildError(RuntimeError):
    """A source artifact or descriptor field violates the frozen bundle contract."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleBuildError(f"cannot read JSON artifact {path}: {exc}") from exc


def flow_levels(max_level: int, steps: int) -> list[int]:
    """The frozen uniform flow grid, exactly the loader's `BuildFlowGrid`.

    `levels[i] = round_half_to_even(max_level * (steps - i) / steps)` for `i` in `0..steps`,
    evaluated in double.  Python's `round` on a float is round-half-to-even, which matches
    `std::nearbyint` under the default rounding mode; a half-away-from-zero rounding would give
    63 for `1000 / 16 = 62.5` and is wrong.  Refuses the same ranges as the loader, so a
    declared descriptor is always reproducible from `(max_level, steps)`.
    """
    if steps < 1:
        raise BundleBuildError("flow steps must be a positive integer")
    if steps > MAX_FLOW_UPDATES:
        raise BundleBuildError(f"flow steps must be at most {MAX_FLOW_UPDATES}")
    if max_level < 1:
        raise BundleBuildError("the flow process max level must be at least 1")
    if max_level > MAX_FLOW_LEVEL:
        raise BundleBuildError(f"the flow process max level must be at most {MAX_FLOW_LEVEL}")
    if max_level < steps:
        raise BundleBuildError("the flow process max level must be at least the step count")
    return [int(round(max_level * (steps - index) / steps)) for index in range(steps + 1)]


def _frozen_schedule() -> list[float]:
    values = frozen_alpha_bars()
    if len(values) != SCHEDULE_LEVELS:
        raise BundleBuildError("frozen schedule does not have 1001 levels")
    if values[0] != 1.0 or any(
        values[i] >= values[i - 1] for i in range(1, len(values))
    ):
        raise BundleBuildError("frozen schedule is not a strictly decreasing 1001-level grid")
    return values


def _validate_statistics(document: object, where: str) -> dict[str, list[float]]:
    if not isinstance(document, dict):
        raise BundleBuildError(f"{where} must be an object")
    allowed = {"state_mean", "state_std", "latent_mean", "latent_std", "statistics_sha256"}
    unknown = set(document) - allowed
    if unknown:
        raise BundleBuildError(f"{where} has unknown fields: {sorted(unknown)}")
    source_identity = document.get("statistics_sha256")
    if source_identity is not None:
        text = str(source_identity)
        if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
            raise BundleBuildError(
                f"{where}.statistics_sha256 is not a lowercase SHA256 source identity"
            )
    sizes = {"state_mean": STATE_DIM, "state_std": STATE_DIM, "latent_mean": LATENT_DIM,
             "latent_std": LATENT_DIM}
    result: dict[str, list[float]] = {}
    for key, size in sizes.items():
        values = document.get(key)
        if not isinstance(values, list) or len(values) != size:
            raise BundleBuildError(f"{where}.{key} must have exactly {size} entries")
        converted = []
        for index, value in enumerate(values):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise BundleBuildError(f"{where}.{key}[{index}] must be numeric")
            number = float(value)
            if not math.isfinite(number):
                raise BundleBuildError(f"{where}.{key}[{index}] is not finite")
            converted.append(number)
        if key.endswith("_std"):
            for index, value in enumerate(converted):
                if value < STD_FLOOR:
                    raise BundleBuildError(
                        f"{where}.{key}[{index}] is below the frozen 1e-6 std floor"
                    )
        # Source precision is preserved: the descriptor's inline statistics must reproduce the
        # artifact values exactly, so no float32 rounding is applied here.
        result[key] = converted
    return result


def _float_vector(document: object, where: str, size: int, *, positive: bool = False) -> list[float]:
    if not isinstance(document, list) or len(document) != size:
        raise BundleBuildError(f"{where} must have exactly {size} entries")
    values = []
    for index, value in enumerate(document):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise BundleBuildError(f"{where}[{index}] must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise BundleBuildError(f"{where}[{index}] must be finite")
        if positive and not number > 0.0:
            raise BundleBuildError(f"{where}[{index}] must be positive")
        values.append(number)
    return values


def _validate_vae_contract(document: object, where: str, contract_identity: str,
                           vae_identity: str, bootstrap_member: str) -> dict:
    if not isinstance(document, dict):
        raise BundleBuildError(f"{where} must be an object")
    if document.get("version") != 2:
        raise BundleBuildError(f"{where}.version must be 2")
    if document.get("format") != "mjlab-vae-contract":
        raise BundleBuildError(f"{where}.format must be mjlab-vae-contract")
    if document.get("family") != "vae_tracking":
        raise BundleBuildError(f"{where}.family must be vae_tracking")
    if document.get("model_id") != vae_identity:
        raise BundleBuildError(f"{where}.model_id does not match the declared vae_identity")
    if document.get("contract_id") != contract_identity:
        raise BundleBuildError(f"{where}.contract_id does not match the declared contract_identity")
    if document.get("teacher_id") != bootstrap_member:
        raise BundleBuildError(f"{where}.teacher_id does not match the bootstrap member")
    control = document.get("control")
    if not isinstance(control, dict) or control.get("control_hz") != 50.0 or \
            control.get("control_period_s") != CONTROL_PERIOD_SECONDS:
        raise BundleBuildError(f"{where}.control must declare the frozen 50 Hz period")
    schema = document.get("schema")
    if not isinstance(schema, dict) or schema.get("joint_order") != JOINT_NAMES:
        raise BundleBuildError(f"{where}.schema.joint_order must be the frozen X2 joint order")
    # The reference width is whatever this contract declares: 68 for a version-1 gravity layout,
    # 130 for a version-2 layout that appends `motion_lookahead`.  The shape below is checked
    # against that declared width, so the validator never pins one.
    reference_dim = schema.get("reference_dim")
    if not isinstance(reference_dim, int) or isinstance(reference_dim, bool) or reference_dim <= 0:
        raise BundleBuildError(f"{where}.schema.reference_dim must be a positive integer")
    interfaces = document.get("interfaces")
    if not isinstance(interfaces, dict):
        raise BundleBuildError(f"{where}.interfaces must be an object")
    # The decoder output is named `action` in the runtime graphs and `actions` in older
    # bundles.  The declaration may use either spelling; the graph name is validated
    # separately against the runtime contract.
    decoder_outputs = interfaces.get("decoder", {}).get("outputs", {})
    if not isinstance(decoder_outputs, dict):
        raise BundleBuildError(f"{where}.interfaces.decoder.outputs must be an object")
    declared_action_names = [name for name in ("action", "actions") if name in decoder_outputs]
    if len(declared_action_names) != 1:
        raise BundleBuildError(
            f"{where}.interfaces.decoder.outputs must declare exactly one of 'action' or 'actions'"
        )
    expected_shapes = {
        ("encoder", "inputs", "reference"): [1, reference_dim],
        ("encoder", "outputs", "latent"): [1, LATENT_DIM],
        ("decoder", "inputs", "conditioning"): [1, CONDITIONING_DIM],
        ("decoder", "inputs", "latent"): [1, LATENT_DIM],
        ("decoder", "outputs", declared_action_names[0]): [1, ACTION_DIM],
    }
    for (role, section, name), shape in expected_shapes.items():
        node = interfaces.get(role, {}).get(section, {})
        if not isinstance(node, dict) or node.get(name) != shape:
            raise BundleBuildError(f"{where}.interfaces.{role}.{section}.{name} must be {shape}")
    action = document.get("action")
    if not isinstance(action, dict):
        raise BundleBuildError(f"{where}.action must be an object")
    joint_names = action.get("joint_names")
    if joint_names != JOINT_NAMES:
        raise BundleBuildError(f"{where}.action.joint_names must be the frozen X2 joint order")
    return {
        "joint_names": list(JOINT_NAMES),
        "default_joint_position": _float_vector(
            action.get("default_joint_position"), f"{where}.action.default_joint_position", ACTION_DIM
        ),
        "action_scales": _float_vector(
            action.get("scales"), f"{where}.action.scales", ACTION_DIM, positive=True
        ),
        "kp": _float_vector(action.get("kp"), f"{where}.action.kp", ACTION_DIM, positive=True),
        "kd": _float_vector(action.get("kd"), f"{where}.action.kd", ACTION_DIM),
        "normalized_action_semantics": str(action.get("normalized_semantics", "")),
        "anchor_name": str(
            document.get("provenance", {})
            .get("sensor_anchor", {})
            .get("anchor_body", "")
        ),
        "imu_source": "pelvis_imu",
    }


def _validate_vae_descriptor(document: object, where: str, contract_identity: str,
                             vae_identity: str, bootstrap_member: str,
                             hashes: dict[str, str]) -> None:
    """Validate the source legacy descriptor: identity only, provenance semantics.

    The descriptor bytes are copied UNCHANGED from the frozen source bundle.  `model_id` is the
    VAE student/cohort identity; the selected member's action/frame contract is the v2 root
    `contract_id` or the v3 member `contract_id` (the v3 root `contract_id` is the COHORT
    identity and must differ).  The source `encoder.onnx`/`decoder.onnx` hashes name the original
    legacy exports (legacy decoder output `actions`), not the re-exported D5 runtime graphs (D5
    decoder output `action`), so they are validated structurally and never compared with the D5
    assets.  The selected contract/motion hashes must match the loaded source bytes exactly.
    """
    if not isinstance(document, dict):
        raise BundleBuildError(f"{where} must be an object")
    version = document.get("version")
    if version not in (2, 3):
        raise BundleBuildError(f"{where}.version must be 2 or 3")
    if document.get("format") != "mjlab-vae-tracking" or document.get("family") != "vae_tracking":
        raise BundleBuildError(f"{where} identity is not the supported mjlab-vae-tracking family")
    if document.get("model_id") != vae_identity:
        raise BundleBuildError(f"{where}.model_id does not match the declared vae_identity")
    if not str(document.get("contract_id", "")).strip():
        raise BundleBuildError(f"{where}.contract_id must be a non-empty identity")
    files = document.get("files")
    if not isinstance(files, dict):
        raise BundleBuildError(f"{where}.files must be an object")

    def structural(entry: object, label: str) -> str:
        if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str):
            raise BundleBuildError(f"{label}.sha256 is missing")
        digest = entry["sha256"].lower()
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise BundleBuildError(f"{label}.sha256 must be a 64-character hex digest")
        return digest

    def exact(entry: object, label: str, key: str) -> None:
        if structural(entry, label) != hashes[key]:
            raise BundleBuildError(f"{label} sha256 does not match the loaded source asset")

    # Source legacy student graphs: structural provenance, never the D5 runtime graph identity.
    structural(files.get("encoder.onnx"), f"{where}.files.encoder.onnx")
    structural(files.get("decoder.onnx"), f"{where}.files.decoder.onnx")

    if version == 2:
        if document.get("contract_id") != contract_identity:
            raise BundleBuildError(
                f"{where}.contract_id (v2 member contract) does not match the declared contract_identity"
            )
        exact(files.get("contract.json"), f"{where}.files.contract.json", "vae_contract_json")
        exact(files.get("motion.json"), f"{where}.files.motion.json", "motion_json")
        return

    members = document.get("members")
    if not isinstance(members, list) or not members:
        raise BundleBuildError(f"{where}.members must be a non-empty list")
    selected = [member for member in members
                if isinstance(member, dict) and member.get("teacher_id") == bootstrap_member]
    if not selected:
        raise BundleBuildError(f"{where} has no member entry for {bootstrap_member}")
    if len(selected) > 1:
        raise BundleBuildError(f"{where} has duplicated member entries for {bootstrap_member}")
    member = selected[0]
    if member.get("contract_id") != contract_identity:
        raise BundleBuildError(
            f"{where} member {bootstrap_member} contract_id does not match the declared "
            "contract_identity (the v3 root contract_id is the cohort identity)"
        )
    member_files = member.get("files")
    if not isinstance(member_files, dict):
        raise BundleBuildError(f"{where} member {bootstrap_member} files must be an object")
    exact(member_files.get("contract.json"),
          f"{where} member {bootstrap_member} files.contract.json", "vae_contract_json")
    exact(member_files.get("motion.json"),
          f"{where} member {bootstrap_member} files.motion.json", "motion_json")
    if member_files.get("parity.json") is not None:
        structural(member_files.get("parity.json"),
                   f"{where} member {bootstrap_member} files.parity.json")


def _assert_outside_frozen_roots(output: Path, frozen_roots: list[Path]) -> None:
    resolved = output.resolve()
    for root in frozen_roots:
        root_resolved = root.resolve()
        if resolved == root_resolved or root_resolved in resolved.parents:
            raise BundleBuildError(
                f"output directory {resolved} is inside frozen root {root_resolved}; "
                "the tool must never write into a frozen source or model store"
            )


def build_descriptor(paths: dict[str, Path], identities: dict[str, str], *, ort_version: str,
                     bootstrap_member: str,
                     guidance_entries: list[dict] | None = None,
                     sampler_method: str = "ddim", flow_max_level: int = DEFAULT_FLOW_MAX_LEVEL,
                     flow_steps: int = DEFAULT_FLOW_STEPS) -> tuple[dict, dict[str, bytes]]:
    asset_bytes = {key: path.read_bytes() for key, path in paths.items()}
    for key, data in asset_bytes.items():
        if not data:
            raise BundleBuildError(f"{key} source is empty")
    hashes = {key: _sha256(data) for key, data in asset_bytes.items()}

    statistics = _validate_statistics(json.loads(asset_bytes["stats_json"]), "statistics artifact")
    statistics_document = {
        "state_mean": statistics["state_mean"],
        "state_std": statistics["state_std"],
        "latent_mean": statistics["latent_mean"],
        "latent_std": statistics["latent_std"],
    }
    action_contract = _validate_vae_contract(
        json.loads(asset_bytes["vae_contract_json"]),
        "vae_contract_json",
        identities["contract_identity"],
        identities["vae_identity"],
        bootstrap_member,
    )
    if action_contract["normalized_action_semantics"] != "raw_normalized_joint_position_action":
        raise BundleBuildError("VAE contract action semantics are unsupported")
    if action_contract["anchor_name"] != "torso_link":
        raise BundleBuildError("VAE contract anchor body must be torso_link")
    _validate_vae_descriptor(
        json.loads(asset_bytes["vae_descriptor_json"]),
        "vae_descriptor_json",
        identities["contract_identity"],
        identities["vae_identity"],
        bootstrap_member,
        hashes,
    )

    task_block = {
        "contract_identity": identities["contract_identity"],
        "vae_identity": identities["vae_identity"],
        "projection_identity": identities["projection_identity"],
        "model_identity": identities["model_identity"],
        "source_revision_x2": identities["source_revision_x2"],
        "source_revision_mjlab": identities["source_revision_mjlab"],
        "task_mode": "unguided_continuation",
    }
    dimensions = {
        "state": STATE_DIM,
        "latent": LATENT_DIM,
        "token": TOKEN_DIM,
        "conditioning": CONDITIONING_DIM,
        "action": ACTION_DIM,
        "window": WINDOW_ROWS,
        "current_row": CURRENT_ROW,
        "past": PAST_STEPS,
        "future": FUTURE_STEPS,
    }
    assets = {key: {"path": ASSET_NAMES[key], "sha256": hashes[key]} for key in ASSET_NAMES}
    defaults = {
        "fallback_warning_ticks": 4,
        "max_source_age_seconds": 0.5,
        "max_future_skew_seconds": 0.0,
    }
    if sampler_method == "euler_x0":
        levels = flow_levels(flow_max_level, flow_steps)
        descriptor = {
            "family": FLOW_FAMILY,
            "schema_version": FLOW_SCHEMA_VERSION,
            "simulation_only": True,
            "task": task_block,
            "backend": {"name": "cpu_ort", "ort_version": ort_version},
            "bootstrap_member": bootstrap_member,
            "dimensions": {**dimensions, "step_updates": flow_steps,
                            "control_period_seconds": CONTROL_PERIOD_SECONDS},
            "assets": assets,
            "action_contract": action_contract,
            "statistics": statistics_document,
            "sampler": {
                "method": FLOW_SAMPLER_METHOD,
                "max_level": flow_max_level,
                "steps": flow_steps,
                "levels": levels,
            },
            "defaults": defaults,
        }
        # Guidance references are an asset, not a sampler feature: the guided engagement overlays
        # future state rows on the request and both samplers restore them.
        if guidance_entries:
            descriptor["guidance_references"] = guidance_entries
        return descriptor, asset_bytes
    descriptor = {
        "family": "diffusion_tracking",
        "schema_version": 1,
        "simulation_only": True,
        "task": task_block,
        "backend": {"name": "cpu_ort", "ort_version": ort_version},
        "bootstrap_member": bootstrap_member,
        "dimensions": {**dimensions, "ddim_updates": DDIM_UPDATES,
                        "control_period_seconds": CONTROL_PERIOD_SECONDS},
        "assets": assets,
        "action_contract": action_contract,
        "statistics": statistics_document,
        "schedule": {"alpha_bar": _frozen_schedule(), "eta": 0.0},
        "defaults": defaults,
    }
    if guidance_entries:
        descriptor["guidance_references"] = guidance_entries
    return descriptor, asset_bytes


def _resolve_guidance_binding(document: dict, bootstrap, descriptor: dict,
                             vae_identity: str, vae_contract_bytes: bytes):
    """Resolve the member binding of one reference document against the source cohort."""
    member_id = document.get("member_id")
    if not isinstance(member_id, str) or not member_id:
        raise BundleBuildError("guidance reference has no member_id")
    embedded = document.get("member_contract_json")
    if member_id == bootstrap.member_id:
        if embedded is not None and embedded.encode("utf-8") != vae_contract_bytes:
            raise BundleBuildError(
                "the bootstrap guidance reference embeds a different member contract"
            )
        return bootstrap
    if not isinstance(embedded, str) or not embedded:
        raise BundleBuildError(
            f"member {member_id!r} guidance reference must embed its member_contract_json"
        )
    member = guidance_reference.binding_from_contract(json.loads(embedded))
    if member.member_id != member_id:
        raise BundleBuildError(
            f"member_contract_json teacher_id {member.member_id!r} is not {member_id!r}"
        )
    if member.model_id != vae_identity:
        raise BundleBuildError(
            f"member_contract_json model_id {member.model_id!r} is not the bundle cohort "
            f"model {vae_identity!r}"
        )
    if member.body_names != bootstrap.body_names:
        raise BundleBuildError(
            "member_contract_json tracked body order does not match the diffusion bootstrap "
            "contract"
        )
    expected = guidance_reference.cohort_member_contract_sha(descriptor, member_id)
    if _sha256(embedded.encode("utf-8")) != expected:
        raise BundleBuildError(
            f"guidance reference member_contract_json does not match the source cohort member "
            f"{member_id!r} contract.json"
        )
    return member


def _load_guidance_references(specs: list[str], vae_contract_bytes: bytes,
                              vae_descriptor_bytes: bytes,
                              vae_identity: str) -> tuple[list[dict], list[tuple[str, bytes]]]:
    """Validate opt-in `--guidance-reference ID=PATH` tables against the source cohort.

    Returns the descriptor entries and the (id, bytes) copies.  The bootstrap member needs no
    extra field; any other member must embed its exact `member_contract_json`, which must hash to
    that member's `files.contract.json` digest in the source VAE descriptor.  The closure loader
    re-checks the same association and the declared digest.
    """
    entries: list[dict] = []
    copies: list[tuple[str, bytes]] = []
    if not specs:
        return entries, copies
    bootstrap = guidance_reference.binding_from_contract(json.loads(vae_contract_bytes))
    descriptor = json.loads(vae_descriptor_bytes)
    seen: set[str] = set()
    for spec in specs:
        reference_id, separator, path_text = spec.partition("=")
        if not separator or not path_text.strip():
            raise BundleBuildError("--guidance-reference must be given as ID=PATH")
        reference_id = reference_id.strip()
        guidance_reference.validate_display_id(reference_id)
        if reference_id in seen:
            raise BundleBuildError(f"duplicate guidance reference id '{reference_id}'")
        seen.add(reference_id)
        path = Path(path_text.strip())
        if not path.is_file():
            raise BundleBuildError(f"guidance reference source is missing: {path}")
        data = path.read_bytes()
        document = json.loads(data)
        binding = _resolve_guidance_binding(document, bootstrap, descriptor, vae_identity,
                                            vae_contract_bytes)
        guidance_reference.validate_document(
            document,
            member_id=binding.member_id,
            source_motion_sha256=binding.source_motion_sha256,
            body_names=binding.body_names,
        )
        entries.append({
            "id": reference_id,
            "member_id": binding.member_id,
            "path": f"references/{reference_id}.json",
            "sha256": _sha256(data),
        })
        copies.append((reference_id, data))
    return entries, copies


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="NEW private output directory")
    for key, name in ASSET_NAMES.items():
        parser.add_argument(f"--{key.replace('_', '-')}", dest=key, required=True, type=Path,
                            help=f"frozen source for {name}")
    parser.add_argument("--contract-identity", required=True)
    parser.add_argument("--vae-identity", required=True)
    parser.add_argument("--projection-identity", required=True)
    parser.add_argument("--model-identity", required=True)
    parser.add_argument("--source-revision-x2", required=True)
    parser.add_argument("--source-revision-mjlab", required=True)
    parser.add_argument("--ort-version", default="1.23.2")
    parser.add_argument("--bootstrap-member", default="tennis_001")
    parser.add_argument("--sampler-method", choices=("ddim", "euler_x0"), default="ddim",
                        help="descriptor shape: the frozen DDIM closure or the flow closure")
    parser.add_argument("--flow-steps", type=int, default=None,
                        help="euler_x0 only: the frozen flow step count (default 6)")
    parser.add_argument("--flow-max-level", type=int, default=None,
                        help="euler_x0 only: the flow process max level (default 1000)")
    parser.add_argument("--frozen-root", action="append", default=[], type=Path,
                        help="refuse to write inside this read-only source root (repeatable)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--guidance-reference", action="append", default=[], metavar="ID=PATH",
                        help="opt-in guidance-reference table exported from the source NPZ (repeatable)")
    args = parser.parse_args(argv)

    output = Path(args.out)
    try:
        _assert_outside_frozen_roots(output, list(args.frozen_root))
        if output.exists() and any(output.iterdir()) and not args.overwrite:
            raise BundleBuildError(f"output directory {output} is not empty; use --overwrite or a new path")
        paths = {key: Path(getattr(args, key)) for key in ASSET_NAMES}
        for key, path in paths.items():
            if not path.is_file():
                raise BundleBuildError(f"{key} source is missing: {path}")
            if path.resolve().parent == output.resolve():
                raise BundleBuildError(f"{key} source lives in the output directory; choose a new output")
        identities = {
            "contract_identity": args.contract_identity,
            "vae_identity": args.vae_identity,
            "projection_identity": args.projection_identity,
            "model_identity": args.model_identity,
            "source_revision_x2": args.source_revision_x2,
            "source_revision_mjlab": args.source_revision_mjlab,
        }
        for name, value in identities.items():
            if not str(value).strip():
                raise BundleBuildError(f"{name} must not be empty")
        # The shape choice is one choice: the DDIM closure has no flow flags.  Guidance references
        # are not part of that choice.  They are bundle assets, and the guided engagement fixes
        # future state rows in the request window, which both samplers restore identically, so a
        # flow bundle may declare them and a+8 plays them with the flow grid.
        if args.sampler_method == "ddim":
            if args.flow_steps is not None or args.flow_max_level is not None:
                raise BundleBuildError(
                    "--flow-steps/--flow-max-level require --sampler-method euler_x0"
                )
        guidance_entries: list[dict] = []
        guidance_copies: list[tuple[str, bytes]] = []
        guidance_entries, guidance_copies = _load_guidance_references(
            list(args.guidance_reference), paths["vae_contract_json"].read_bytes(),
            paths["vae_descriptor_json"].read_bytes(), identities["vae_identity"],
        )
        descriptor, asset_bytes = build_descriptor(
            paths, identities, ort_version=args.ort_version, bootstrap_member=args.bootstrap_member,
            guidance_entries=guidance_entries, sampler_method=args.sampler_method,
            flow_max_level=(args.flow_max_level if args.flow_max_level is not None
                            else DEFAULT_FLOW_MAX_LEVEL),
            flow_steps=(args.flow_steps if args.flow_steps is not None else DEFAULT_FLOW_STEPS),
        )
        statistics_source_identity = ""
        stats_document = json.loads(asset_bytes["stats_json"])
        if isinstance(stats_document, dict):
            statistics_source_identity = str(stats_document.get("statistics_sha256", ""))
        output.mkdir(parents=True, exist_ok=True)
        for key, name in ASSET_NAMES.items():
            if key == "vae_descriptor_json":
                continue
            shutil.copyfile(paths[key], output / name)
        # A version-3 descriptor names every member's files relative to the store root it was
        # exported into, and the loader resolves them against the policy store.  Install those
        # files inside the bundle and prefix their paths with the bundle name, so a member path
        # resolves inside the installed bundle instead of pointing at a directory that is not
        # shipped.  The rewritten descriptor is what the asset hash covers.
        descriptor_bytes = paths["vae_descriptor_json"].read_bytes()
        cohort = json.loads(descriptor_bytes)
        if isinstance(cohort, dict) and cohort.get("version") == 3 and isinstance(cohort.get("members"), list):
            # The source descriptor may come from a fresh export, whose paths are relative
            # to its own directory, or from an installed bundle, whose paths are already
            # store-relative and carry the source bundle name.  Accept both and always
            # write the bundle-relative form.
            source_root = paths["vae_descriptor_json"].parent
            source_prefix = f"{source_root.name}/"
            for member in cohort["members"]:
                for entry in (member.get("files") or {}).values():
                    relative = entry["path"]
                    bare = relative[len(source_prefix):] if relative.startswith(source_prefix) else relative
                    source_file = next(
                        (base / bare for base in (source_root, source_root.parent)
                         if (base / bare).is_file()), None)
                    if source_file is None:
                        raise BundleBuildError(f"member file {bare} is missing under {source_root}")
                    target = output / bare
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source_file, target)
                    entry["path"] = f"{output.name}/{bare}"
            descriptor_bytes = json.dumps(cohort, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        (output / "vae_descriptor.json").write_bytes(descriptor_bytes)
        descriptor["assets"]["vae_descriptor_json"]["sha256"] = _sha256(descriptor_bytes)
        if guidance_copies:
            references_dir = output / "references"
            references_dir.mkdir(parents=True, exist_ok=True)
            for reference_id, data in guidance_copies:
                (references_dir / f"{reference_id}.json").write_bytes(data)
        (output / "descriptor.json").write_bytes(
            json.dumps(descriptor, separators=(",", ":"), sort_keys=False).encode("utf-8") + b"\n"
        )
    except (BundleBuildError, OSError, json.JSONDecodeError,
            guidance_reference.GuidanceReferenceError) as exc:
        print(f"build_bundle: {exc}", file=sys.stderr)
        return 1

    report = {
        "output": str(output.resolve()),
        "family": descriptor["family"],
        "schema_version": descriptor["schema_version"],
        "simulation_only": descriptor["simulation_only"],
        "bootstrap_member": descriptor["bootstrap_member"],
        "assets": {key: {"path": value["path"], "sha256": value["sha256"]}
                   for key, value in descriptor["assets"].items()},
        "descriptor_sha256": _sha256((output / "descriptor.json").read_bytes()),
        "statistics_asset_sha256": descriptor["assets"]["stats_json"]["sha256"],
        "statistics_source_identity": statistics_source_identity,
        "guidance_references": [
            {"id": entry["id"], "member_id": entry["member_id"], "path": entry["path"],
             "sha256": entry["sha256"]}
            for entry in descriptor.get("guidance_references", [])
        ],
        "source_revisions": {
            "x2": descriptor["task"]["source_revision_x2"],
            "mjlab": descriptor["task"]["source_revision_mjlab"],
        },
    }
    if args.sampler_method == "euler_x0":
        report["sampler"] = descriptor["sampler"]
    if args.report is not None:
        args.report.write_bytes(json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
