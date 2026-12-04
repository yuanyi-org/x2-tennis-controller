#!/usr/bin/env python3
"""Generate the structural diffusion-bundle fixture used by the C++ closure tests.

The fixture is synthetic and structural only.  It never substitutes production numerics: the
asset bytes are recognizable placeholders, the statistics are simple finite values and the
motion table is trivial.  The descriptor, the reused VAE deployment contract, the legacy VAE
descriptor and every SHA-256 value are real and self-consistent, so the closure loader can be
tested end to end (accept, corruption rejection, identity mismatch) without a model store.

Usage:
  python3 make_bundle_fixture.py <output_dir>

The command writes:
  valid/                        fully consistent simulation-only closure
  mismatched_vae_identity/      consistent hashes, VAE descriptor declares a wrong encoder SHA
  vae_contract_identity_mismatch/  descriptor task.vae_identity differs from contract.json
  stats_artifact_mismatch/      stats.json disagrees with the descriptor statistics block
  flow_valid/                   valid schema-2 flow_tracking closure (sampler block, step_updates)
  flow_wrong_method/            sampler.method is not euler_x0
  flow_levels_not_derived/      declared levels differ from the BuildFlowGrid ladder
  flow_step_updates_mismatch/   dimensions.step_updates disagrees with sampler.steps
  flow_schema_with_schedule/    schema 2 carries a foreign DDIM schedule
  flow_schema_with_diffusion_family/  schema 2 declares family diffusion_tracking
  manifest.json                 case names and expected loader outcome
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
from pathlib import Path

import guidance_reference  # noqa: E402  (same directory as this module)

JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint",
    "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_pitch_joint",
    "waist_roll_joint", "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_yaw_joint",
    "left_wrist_pitch_joint", "left_wrist_roll_joint", "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_roll_joint",
    "head_yaw_joint", "head_pitch_joint",
]

CONTRACT_IDENTITY = "vae_contract_fixture"
VAE_IDENTITY = "vae_model_fixture"
SOURCE_REVISION_X2 = "eee71d8093b43898feb5f0417c1a932d3d765178"
SOURCE_REVISION_MJLAB = "f237f30c19704d9b7799cdf0752cfdb1a119ffe7"

# Frozen D5 tracked-body order (slot 0 is the pelvis that also supplies the root pose/twist).
TRACKED_BODIES = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link", "left_wrist_pitch_link",
    "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    "right_wrist_pitch_link", "right_wrist_roll_link", "head_yaw_link", "head_pitch_link",
]
# The fixture contract's recorded source-motion digest; the fixture reference binds to it.
SOURCE_MOTION_SHA = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90"
GUIDANCE_REFERENCE_ID = "serve_l"

_ASSET_NAMES = {
    "denoiser_onnx": "denoiser.onnx",
    "encoder_onnx": "encoder.onnx",
    "decoder_onnx": "decoder.onnx",
    "stats_json": "stats.json",
    "motion_json": "motion.json",
    "vae_contract_json": "vae_contract.json",
    "vae_descriptor_json": "vae_descriptor.json",
}


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def frozen_alpha_bars() -> list[float]:
    """The frozen bounded-cosine schedule, rounded to float32 exactly as the loader sees it."""
    training_k = 1000
    offset = 0.008
    beta_min = 1.0e-5
    beta_max = 0.999
    previous = None
    product = 1.0
    values = [1.0]
    for step in range(training_k + 1):
        raw = math.cos(
            ((step / float(training_k)) + offset) / (1.0 + offset) * math.pi / 2.0
        ) ** 2
        if step > 0:
            beta = min(max(1.0 - raw / previous, beta_min), beta_max)
            product *= 1.0 - beta
            values.append(product)
        previous = raw
    rounded = [_f32(value) for value in values]
    if rounded[0] != 1.0:
        raise SystemExit("fixture schedule: alpha_bar[0] is not exactly 1.0")
    if any(rounded[i] >= rounded[i - 1] for i in range(1, len(rounded))):
        raise SystemExit("fixture schedule: alpha_bar is not strictly decreasing in float32")
    return rounded


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _motion_table() -> dict:
    frames = 3
    return {
        "format": "mjlab-vae-motion",
        "version": 2,
        "frames": frames,
        "fps": 50.0,
        "joint_order": list(JOINT_NAMES),
        "q": [[0.01 * (frame + 1) * (joint + 1) for joint in range(31)] for frame in range(frames)],
        "dq": [[0.001 * (frame + 1) for _ in range(31)] for frame in range(frames)],
        "anchor_quat_wxyz": [[1.0, 0.0, 0.0, 0.0] for _ in range(frames)],
    }


def _field(name: str, dimension: int, frame: str) -> dict:
    return {
        "name": name,
        "dimension": dimension,
        "frame": {"name": frame, "verification": "declared_unverified"},
    }


def _vae_contract(model_id: str, contract_id: str, teacher_id: str = "tennis_001") -> dict:
    def normalizer(dimension: int) -> dict:
        return {
            "dimension": dimension,
            "count": 0,
            "eps": 1.0e-5,
            "frozen": True,
            "cold_start_identity": True,
            "variance_convention": "population_m2_div_count",
            "mean": [0.0] * dimension,
            "m2": [0.0] * dimension,
        }

    return {
        "version": 2,
        "format": "mjlab-vae-contract",
        "family": "vae_tracking",
        "model_id": model_id,
        "contract_id": contract_id,
        "teacher_id": teacher_id,
        "control": {
            "control_hz": 50.0,
            "control_period_s": 0.02,
            "reference_fps": 50.0,
            "endpoint": "hold_final_reference_continue_inference",
        },
        "model_settings": {
            "activation": "ELU",
            "beta": 0.01,
            "hidden_dims": [2048, 1024, 512],
            "latent_dim": 32,
        },
        "interfaces": {
            "encoder": {"inputs": {"reference": [1, 68]}, "outputs": {"latent": [1, 32]}},
            "decoder": {
                "inputs": {"conditioning": [1, 99], "latent": [1, 32]},
                "outputs": {"actions": [1, 31]},
            },
        },
        "schema": {
            "schema_version": 1,
            "reference_dim": 68,
            "conditioning_dim": 99,
            "latent_dim": 32,
            "action_dim": 31,
            "mode": "gravity",
            "decoder_reference_conditioned": False,
            "joint_order": list(JOINT_NAMES),
            "reference_fields": [
                _field("reference_q", 31, "reference"),
                _field("reference_dq", 31, "reference"),
                _field("anchor_orientation_error", 6, "anchor"),
            ],
            "conditioning_fields": [
                _field("projected_gravity", 3, "root"),
                _field("gyro", 3, "imu"),
                _field("relative_joint_q", 31, "joint"),
                _field("joint_dq", 31, "joint"),
                _field("previous_action", 31, "action"),
            ],
        },
        "action": {
            "joint_names": list(JOINT_NAMES),
            "default_joint_position": [0.0] * 31,
            "scales": [0.25] * 31,
            "kp": [100.0] * 31,
            "kd": [2.0] * 31,
            "normalized_semantics": "raw_normalized_joint_position_action",
            "offset": 0.0,
        },
        "provenance": {
            "deployment_measurement_requirement": "pelvis_imu_plus_waist_fk",
            "motion_sha256": SOURCE_MOTION_SHA,
            "sensor_anchor": {
                "anchor": {"frame": "torso_link", "source": "compiled_body_orientation"},
                "anchor_body": "torso_link",
                "anchor_body_index": 15,
                "root_frame": "robot/pelvis",
                "tracked_bodies": list(TRACKED_BODIES),
                "tracked_body_indices": list(range(len(TRACKED_BODIES))),
                "gravity": {"frame": "robot/pelvis", "source": "gravity_vec_w"},
                "gyro": {
                    "body_name": "robot/pelvis",
                    "frame": "robot/pelvis",
                    "sensor_name": "robot/imu_ang_vel",
                    "site_name": "robot/imu_0",
                    "source": "robot/imu_ang_vel",
                    "local_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                },
            },
        },
        "normalizers": {
            "conditioning": normalizer(99),
            "reference": normalizer(68),
        },
    }


def _legacy_source_graph_sha(role: str) -> str:
    """Digest of an ORIGINAL legacy export (legacy decoder output `actions`).

    The source legacy descriptor names these graphs; the D5 runtime graphs are different
    re-exports (D5 decoder output `action`) and must never be required to match them.
    """
    return _sha256(("legacy-source-export-" + role).encode("utf-8"))


def _vae_descriptor_v2(model_id: str, contract_id: str, encoder_sha: str, decoder_sha: str,
                       contract_sha: str, motion_sha: str) -> dict:
    return {
        "version": 2,
        "format": "mjlab-vae-tracking",
        "family": "vae_tracking",
        "policy_id": "diffusion_bundle_fixture",
        "model_id": model_id,
        "contract_id": contract_id,
        "files": {
            "encoder.onnx": {"path": "encoded/encoder.onnx", "sha256": encoder_sha},
            "decoder.onnx": {"path": "encoded/decoder.onnx", "sha256": decoder_sha},
            "contract.json": {"path": "contract.json", "sha256": contract_sha},
            "motion.json": {"path": "motion.json", "sha256": motion_sha},
        },
    }


def _vae_descriptor_v3(model_id: str, cohort_contract_id: str, teacher_id: str,
                       member_contract_id: str, legacy_encoder_sha: str, legacy_decoder_sha: str,
                       member_files: dict[str, str],
                       other_members: list[tuple[str, str]] | None = None) -> dict:
    members = [
        {
            "teacher_id": other_teacher,
            "contract_id": other_contract_id,
            "files": {
                "contract.json": {"path": f"mixed/{other_teacher}/contract.json",
                                  "sha256": _sha256(f"contract:{other_teacher}".encode())},
                "motion.json": {"path": f"mixed/{other_teacher}/motion.json",
                                "sha256": _sha256(f"motion:{other_teacher}".encode())},
                "parity.json": {"path": f"mixed/{other_teacher}/parity.json",
                                "sha256": _sha256(f"parity:{other_teacher}".encode())},
            },
        }
        for other_teacher, other_contract_id in (other_members or [])
    ]
    members.append(
        {
            "teacher_id": teacher_id,
            "contract_id": member_contract_id,
            "files": {
                "contract.json": {"path": f"mixed/{teacher_id}/contract.json",
                                  "sha256": member_files["contract"]},
                "motion.json": {"path": f"mixed/{teacher_id}/motion.json",
                                "sha256": member_files["motion"]},
                "parity.json": {"path": f"mixed/{teacher_id}/parity.json",
                                "sha256": _sha256(b"member-parity-fixture")},
            },
        }
    )
    return {
        "version": 3,
        "format": "mjlab-vae-tracking",
        "family": "vae_tracking",
        "policy_id": "diffusion_bundle_fixture",
        "model_id": model_id,
        "contract_id": cohort_contract_id,
        "files": {
            "encoder.onnx": {"path": "mixed/shared/encoder.onnx", "sha256": legacy_encoder_sha},
            "decoder.onnx": {"path": "mixed/shared/decoder.onnx", "sha256": legacy_decoder_sha},
        },
        "members": members,
    }


def _statistics_artifact() -> dict:
    return {
        "state_mean": [0.0] * 135,
        "state_std": [1.0] * 135,
        "latent_mean": [0.0] * 32,
        "latent_std": [1.0] * 32,
    }


def _guidance_frames(count: int = 17) -> list[dict]:
    """One tiny ASYMMETRIC world-state clip: varying translation, yaw and velocities.

    Frame 0 is intentionally non-identity so the alignment test can check a nonzero yaw/offset;
    body slot 0 is copied from the root exactly, so the frozen pelvis-alias rule holds.
    """
    frames: list[dict] = []
    for index in range(count):
        root = [0.10 + 0.03 * index, 0.02 * (index % 3) - 0.01 * index, 0.90 + 0.005 * index]
        yaw = 0.10 * index
        linear = [0.20 + 0.01 * index, -0.05 + 0.02 * index, 0.01 * (-1.0) ** index]
        angular = [0.01 * index, 0.02, -0.03 + 0.001 * index]
        body_positions = []
        body_velocities = []
        for body in range(len(TRACKED_BODIES)):
            if body == 0:
                body_positions.append(list(root))
                body_velocities.append(list(linear))
                continue
            offset = [0.05 + 0.01 * body, 0.03 * ((body % 5) - 2), 0.02 * body]
            body_positions.append([root[0] + offset[0], root[1] + offset[1], root[2] + offset[2]])
            body_velocities.append([linear[0] + 0.01 * body, linear[1] - 0.005 * body, linear[2]])
        frames.append({
            "root_position": root,
            "root_quaternion_wxyz": [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)],
            "root_linear_velocity": linear,
            "root_angular_velocity": angular,
            "body_positions": body_positions,
            "body_linear_velocities": body_velocities,
        })
    return frames


def _guidance_reference_bytes(member_id: str, count: int = 17,
                             member_contract_text: str | None = None) -> bytes:
    """Build the validated fixture reference table bound to `member_id` and SOURCE_MOTION_SHA.

    `member_contract_text` embeds the exact member contract for a non-bootstrap cohort member.
    """
    document = guidance_reference.build_document(
        member_id=member_id,
        source_motion_sha256=SOURCE_MOTION_SHA,
        body_names=list(TRACKED_BODIES),
        frames=_guidance_frames(count),
        member_contract_json=member_contract_text,
    )
    guidance_reference.validate_document(
        document,
        member_id=member_id,
        source_motion_sha256=SOURCE_MOTION_SHA,
        body_names=list(TRACKED_BODIES),
    )
    return _json_bytes(document)


def _descriptor(assets: dict[str, bytes], statistics: dict, model_id: str,
                bootstrap_member: str = "tennis_001",
                guidance_references: list[dict] | None = None) -> dict:
    document = {
        "family": "diffusion_tracking",
        "schema_version": 1,
        "simulation_only": True,
        "task": {
            "contract_identity": CONTRACT_IDENTITY,
            "vae_identity": model_id,
            "projection_identity": "d1-no-mixtures-fixture",
            "model_identity": "denoiser_fixture",
            "source_revision_x2": SOURCE_REVISION_X2,
            "source_revision_mjlab": SOURCE_REVISION_MJLAB,
            "task_mode": "unguided_continuation",
        },
        "backend": {"name": "cpu_ort", "ort_version": "1.23.2"},
        "bootstrap_member": bootstrap_member,
        "dimensions": {
            "state": 135,
            "latent": 32,
            "token": 167,
            "conditioning": 99,
            "action": 31,
            "window": 41,
            "current_row": 8,
            "past": 8,
            "future": 32,
            "ddim_updates": 20,
            "control_period_seconds": 0.02,
        },
        "assets": {
            key: {"path": _ASSET_NAMES[key], "sha256": _sha256(assets[_ASSET_NAMES[key]])}
            for key in _ASSET_NAMES
        },
        "action_contract": {
            "joint_names": list(JOINT_NAMES),
            "default_joint_position": [0.0] * 31,
            "action_scales": [0.25] * 31,
            "kp": [100.0] * 31,
            "kd": [2.0] * 31,
            "imu_source": "pelvis_imu",
            "anchor_name": "torso_link",
            "normalized_action_semantics": "raw_normalized_joint_position_action",
        },
        "statistics": statistics,
        "schedule": {"alpha_bar": frozen_alpha_bars(), "eta": 0.0},
        "defaults": {
            "fallback_warning_ticks": 4,
            "max_source_age_seconds": 0.5,
            "max_future_skew_seconds": 0.0,
        },
    }
    if guidance_references:
        document["guidance_references"] = guidance_references
    return document


def flow_levels(max_level: int, steps: int) -> list[int]:
    """The frozen uniform flow grid from `(max_level, steps)`.

    `levels[i] = round_half_to_even(max_level * (steps - i) / steps)` for `i` in `0..steps`,
    evaluated in double.  Python's `round` on a float is round-half-to-even, matching the C++
    `std::nearbyint`; a half-away-from-zero rounding would give 63 for `1000 / 16 = 62.5`.
    """
    return [int(round(max_level * (steps - index) / steps)) for index in range(steps + 1)]


def _flow_descriptor_factory(*, max_level: int = 1000, steps: int = 6,
                             levels: list[int] | None = None, method: str = "euler_x0",
                             step_updates: int | None = None, include_schedule: bool = False,
                             family: str = "flow_tracking", schema_version: int = 2):
    """Build a schema-2 flow descriptor; the default is a valid one.

    The overrides produce the flow refusal cases: an unknown method, a ladder that is not the
    derived grid, a `step_updates` that disagrees with `sampler.steps`, and a foreign
    `schedule`/`family` for the schema.  The valid case emits exactly the derived grid.
    """

    def builder(assets: dict[str, bytes], statistics: dict, model_id: str, *,
                bootstrap_member: str = "tennis_001",
                guidance_references: list[dict] | None = None) -> dict:
        declared_levels = list(levels) if levels is not None else flow_levels(max_level, steps)
        document = {
            "family": family,
            "schema_version": schema_version,
            "simulation_only": True,
            "task": {
                "contract_identity": CONTRACT_IDENTITY,
                "vae_identity": model_id,
                "projection_identity": "d1-no-mixtures-fixture",
                "model_identity": "denoiser_fixture",
                "source_revision_x2": SOURCE_REVISION_X2,
                "source_revision_mjlab": SOURCE_REVISION_MJLAB,
                "task_mode": "unguided_continuation",
            },
            "backend": {"name": "cpu_ort", "ort_version": "1.23.2"},
            "bootstrap_member": bootstrap_member,
            "dimensions": {
                "state": 135,
                "latent": 32,
                "token": 167,
                "conditioning": 99,
                "action": 31,
                "window": 41,
                "current_row": 8,
                "past": 8,
                "future": 32,
                "step_updates": steps if step_updates is None else step_updates,
                "control_period_seconds": 0.02,
            },
            "assets": {
                key: {"path": _ASSET_NAMES[key], "sha256": _sha256(assets[_ASSET_NAMES[key]])}
                for key in _ASSET_NAMES
            },
            "action_contract": {
                "joint_names": list(JOINT_NAMES),
                "default_joint_position": [0.0] * 31,
                "action_scales": [0.25] * 31,
                "kp": [100.0] * 31,
                "kd": [2.0] * 31,
                "imu_source": "pelvis_imu",
                "anchor_name": "torso_link",
                "normalized_action_semantics": "raw_normalized_joint_position_action",
            },
            "statistics": statistics,
            "sampler": {
                "method": method,
                "max_level": max_level,
                "steps": steps,
                "levels": declared_levels,
            },
            "defaults": {
                "fallback_warning_ticks": 4,
                "max_source_age_seconds": 0.5,
                "max_future_skew_seconds": 0.0,
            },
        }
        if include_schedule:
            document["schedule"] = {"alpha_bar": frozen_alpha_bars(), "eta": 0.0}
        if guidance_references:
            document["guidance_references"] = guidance_references
        return document

    return builder


def build_case(root: Path, *, model_id: str = VAE_IDENTITY,
               descriptor_vae_identity: str | None = None,
               statistics_override: dict | None = None,
               statistics_both: dict | None = None,
               statistics_source_identity: str | None = None,
               bootstrap_member: str = "tennis_001",
               guidance_reference: bool = False,
               vae_descriptor_factory=None,
               descriptor_builder=None) -> None:
    """Write one fixture case; `vae_descriptor_factory` builds the source legacy descriptor.

    `statistics_override` changes only the stats ARTIFACT (mismatch cases);
    `statistics_both` changes the artifact AND the descriptor block (floor cases).
    `guidance_reference` installs one valid `guidance_references` entry and its table asset.
    """
    statistics = _statistics_artifact()
    effective = statistics_both or statistics
    stats_artifact = dict(statistics_override or effective)
    if statistics_source_identity is not None:
        stats_artifact["statistics_sha256"] = statistics_source_identity
    asset_bytes = {
        "denoiser.onnx": b"DIFFUSION-DENOISER-FIXTURE-BYTES-0001",
        "encoder.onnx": b"DIFFUSION-BOOTSTRAP-ENCODER-FIXTURE-0001",
        "decoder.onnx": b"DIFFUSION-DEPLOYMENT-DECODER-FIXTURE-0001",
        "stats.json": _json_bytes(stats_artifact),
        "motion.json": _json_bytes(_motion_table()),
        "vae_contract.json": _json_bytes(_vae_contract(model_id, CONTRACT_IDENTITY, bootstrap_member)),
        "vae_descriptor.json": b"",
    }
    if vae_descriptor_factory is None:
        vae_descriptor_factory = _v2_factory()
    vae_descriptor = vae_descriptor_factory(
        model_id=model_id,
        contract_id=CONTRACT_IDENTITY,
        encoder_sha=_legacy_source_graph_sha("encoder"),
        decoder_sha=_legacy_source_graph_sha("decoder"),
        contract_sha=_sha256(asset_bytes["vae_contract.json"]),
        motion_sha=_sha256(asset_bytes["motion.json"]),
        runtime_encoder_sha=_sha256(asset_bytes["encoder.onnx"]),
        runtime_decoder_sha=_sha256(asset_bytes["decoder.onnx"]),
    )
    asset_bytes["vae_descriptor.json"] = _json_bytes(vae_descriptor)
    guidance_entries: list[dict] = []
    guidance_bytes = b""
    if guidance_reference:
        guidance_bytes = _guidance_reference_bytes(bootstrap_member)
        guidance_entries = [{
            "id": GUIDANCE_REFERENCE_ID,
            "member_id": bootstrap_member,
            "path": f"references/{GUIDANCE_REFERENCE_ID}.json",
            "sha256": _sha256(guidance_bytes),
        }]
    descriptor = (descriptor_builder or _descriptor)(
        asset_bytes, effective, descriptor_vae_identity or model_id,
        bootstrap_member=bootstrap_member,
        guidance_references=guidance_entries,
    )

    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    for name, data in asset_bytes.items():
        (root / name).write_bytes(data)
    if guidance_reference:
        references = root / "references"
        references.mkdir(parents=True, exist_ok=True)
        (references / f"{GUIDANCE_REFERENCE_ID}.json").write_bytes(guidance_bytes)
    (root / "descriptor.json").write_bytes(_json_bytes(descriptor))


def build_guidance_cohort_case(root: Path, *, second_member_id: str = "tennis_000",
                               list_second_member: bool = True,
                               second_contract_sha_override: str | None = None) -> None:
    """Write a v3 two-member cohort case with one reference per member.

    The bootstrap table carries no embedded contract (the old single-member form stays valid).
    The second table embeds its exact member contract, which must hash to the descriptor member
    `files.contract.json`.  `second_member_id` / `list_second_member` produce the foreign-member
    rejection; `second_contract_sha_override` produces the digest-mismatch rejection.
    """
    statistics = _statistics_artifact()
    bootstrap_contract = _vae_contract(VAE_IDENTITY, CONTRACT_IDENTITY, "tennis_001")
    second_contract = _vae_contract(VAE_IDENTITY, CONTRACT_IDENTITY, second_member_id)
    second_contract_bytes = _json_bytes(second_contract)
    asset_bytes = {
        "denoiser.onnx": b"DIFFUSION-DENOISER-FIXTURE-BYTES-0001",
        "encoder.onnx": b"DIFFUSION-BOOTSTRAP-ENCODER-FIXTURE-0001",
        "decoder.onnx": b"DIFFUSION-DEPLOYMENT-DECODER-FIXTURE-0001",
        "stats.json": _json_bytes(statistics),
        "motion.json": _json_bytes(_motion_table()),
        "vae_contract.json": _json_bytes(bootstrap_contract),
        "vae_descriptor.json": b"",
    }
    bootstrap_sha = _sha256(asset_bytes["vae_contract.json"])
    motion_sha = _sha256(asset_bytes["motion.json"])
    members = [{
        "teacher_id": "tennis_001",
        "contract_id": CONTRACT_IDENTITY,
        "files": {
            "contract.json": {"path": "mixed/tennis_001/contract.json", "sha256": bootstrap_sha},
            "motion.json": {"path": "mixed/tennis_001/motion.json", "sha256": motion_sha},
        },
    }]
    if list_second_member:
        members.append({
            "teacher_id": second_member_id,
            "contract_id": CONTRACT_IDENTITY,
            "files": {
                "contract.json": {"path": f"mixed/{second_member_id}/contract.json",
                                  "sha256": second_contract_sha_override or _sha256(second_contract_bytes)},
                "motion.json": {"path": f"mixed/{second_member_id}/motion.json",
                                "sha256": motion_sha},
            },
        })
    asset_bytes["vae_descriptor.json"] = _json_bytes({
        "version": 3,
        "format": "mjlab-vae-tracking",
        "family": "vae_tracking",
        "policy_id": "diffusion_bundle_fixture",
        "model_id": VAE_IDENTITY,
        "contract_id": _sha256(b"fixture-cohort-contract"),
        "files": {
            "encoder.onnx": {"path": "mixed/shared/encoder.onnx",
                             "sha256": _legacy_source_graph_sha("encoder")},
            "decoder.onnx": {"path": "mixed/shared/decoder.onnx",
                             "sha256": _legacy_source_graph_sha("decoder")},
        },
        "members": members,
    })

    bootstrap_table = _guidance_reference_bytes("tennis_001")
    second_table = _guidance_reference_bytes(second_member_id,
                                             member_contract_text=second_contract_bytes.decode("utf-8"))
    guidance_entries = [
        {"id": GUIDANCE_REFERENCE_ID, "member_id": "tennis_001",
         "path": f"references/{GUIDANCE_REFERENCE_ID}.json", "sha256": _sha256(bootstrap_table)},
        {"id": "serve_r", "member_id": second_member_id,
         "path": "references/serve_r.json", "sha256": _sha256(second_table)},
    ]
    descriptor = _descriptor(asset_bytes, statistics, VAE_IDENTITY, bootstrap_member="tennis_001",
                             guidance_references=guidance_entries)

    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    for name, data in asset_bytes.items():
        (root / name).write_bytes(data)
    references = root / "references"
    references.mkdir(parents=True, exist_ok=True)
    (references / f"{GUIDANCE_REFERENCE_ID}.json").write_bytes(bootstrap_table)
    (references / "serve_r.json").write_bytes(second_table)
    (root / "descriptor.json").write_bytes(_json_bytes(descriptor))


def _v2_factory(*, contract_id: str | None = None, model_id: str | None = None,
                encoder_sha: str | None = None, decoder_sha: str | None = None,
                contract_sha: str | None = None, motion_sha: str | None = None,
                runtime_graphs: bool = False):
    """Case-local v2 descriptor factory; every override defaults to the case input."""
    overrides = {"model_id": model_id, "contract_id": contract_id, "encoder_sha": encoder_sha,
                 "decoder_sha": decoder_sha, "contract_sha": contract_sha, "motion_sha": motion_sha}

    def factory(*, model_id: str, contract_id: str, encoder_sha: str, decoder_sha: str,
                contract_sha: str, motion_sha: str, runtime_encoder_sha: str,
                runtime_decoder_sha: str) -> dict:
        values = {"model_id": model_id, "contract_id": contract_id, "encoder_sha": encoder_sha,
                  "decoder_sha": decoder_sha, "contract_sha": contract_sha, "motion_sha": motion_sha}
        if runtime_graphs:
            values["encoder_sha"] = runtime_encoder_sha
            values["decoder_sha"] = runtime_decoder_sha
        for key, value in overrides.items():
            if value is not None:
                values[key] = value
        return _vae_descriptor_v2(values["model_id"], values["contract_id"], values["encoder_sha"],
                                  values["decoder_sha"], values["contract_sha"], values["motion_sha"])

    return factory


def _v3_factory(*, teacher_id: str = "tennis_001", member_contract_id: str | None = None,
                contract_sha: str | None = None, motion_sha: str | None = None,
                model_id: str | None = None, cohort_contract_id: str | None = None,
                other_teachers: list[str] | None = None, duplicate_member: bool = False,
                empty_members: bool = False, runtime_graphs: bool = False):
    """Case-local v3 descriptor factory; the root contract_id is the COHORT identity."""
    overrides = {"model_id": model_id, "cohort_contract_id": cohort_contract_id,
                 "member_contract_id": member_contract_id, "contract_sha": contract_sha,
                 "motion_sha": motion_sha}

    def factory(*, model_id: str, contract_id: str, encoder_sha: str, decoder_sha: str,
                contract_sha: str, motion_sha: str, runtime_encoder_sha: str,
                runtime_decoder_sha: str) -> dict:
        values = {"model_id": model_id, "cohort_contract_id": _sha256(b"fixture-cohort-contract"),
                  "member_contract_id": contract_id, "contract_sha": contract_sha,
                  "motion_sha": motion_sha}
        for key, value in overrides.items():
            if value is not None:
                values[key] = value
        names = other_teachers if other_teachers is not None else ["tennis_000", "tennis_002_ss"]
        other_members = [
            (name, _sha256(("fixture-cohort-member-" + name).encode("utf-8"))) for name in names
        ]
        document = _vae_descriptor_v3(
            values["model_id"],
            values["cohort_contract_id"],
            teacher_id,
            values["member_contract_id"],
            runtime_encoder_sha if runtime_graphs else encoder_sha,
            runtime_decoder_sha if runtime_graphs else decoder_sha,
            {"contract": values["contract_sha"], "motion": values["motion_sha"]},
            other_members=other_members,
        )
        if empty_members:
            document["members"] = []
        if duplicate_member:
            document["members"] = document["members"] + [dict(document["members"][-1])]
        return document

    return factory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", help="directory that receives the fixture cases")
    args = parser.parse_args(argv)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # --- v2 source descriptors: root contract_id IS the selected member contract ---
    build_case(output / "valid", guidance_reference=True)
    build_case(output / "v2_source_graph_hashes_equal_runtime",
               vae_descriptor_factory=_v2_factory(runtime_graphs=True))
    build_case(output / "v2_wrong_root_contract_id",
               vae_descriptor_factory=_v2_factory(contract_id="0" * 64))
    build_case(output / "v2_wrong_model_id",
               vae_descriptor_factory=_v2_factory(model_id="1" * 64))
    build_case(output / "v2_wrong_contract_hash",
               vae_descriptor_factory=_v2_factory(contract_sha="2" * 64))
    build_case(output / "v2_wrong_motion_hash",
               vae_descriptor_factory=_v2_factory(motion_sha="3" * 64))
    build_case(output / "v2_bad_source_graph_digest",
               vae_descriptor_factory=_v2_factory(encoder_sha="not-a-digest"))

    # --- v3 source descriptors: root contract_id is the COHORT identity ---
    build_case(output / "v3_valid", vae_descriptor_factory=_v3_factory())
    # A cohort member other than tennis_001 is legal: the declared bootstrap member must be the
    # unique member of the source descriptor that carries the loaded contract/motion hashes.
    build_case(output / "v3_other_member", bootstrap_member="tennis_000",
               vae_descriptor_factory=_v3_factory(teacher_id="tennis_000",
                                                 other_teachers=["tennis_001", "tennis_002_ss"]))
    build_case(output / "v3_source_graph_hashes_equal_runtime",
               vae_descriptor_factory=_v3_factory(runtime_graphs=True))
    build_case(output / "v3_wrong_member_contract_id",
               vae_descriptor_factory=_v3_factory(member_contract_id="4" * 64))
    build_case(output / "v3_wrong_member_contract_hash",
               vae_descriptor_factory=_v3_factory(contract_sha="5" * 64))
    build_case(output / "v3_wrong_member_motion_hash",
               vae_descriptor_factory=_v3_factory(motion_sha="6" * 64))
    build_case(output / "v3_wrong_member_teacher",
               vae_descriptor_factory=_v3_factory(teacher_id="tennis_009",
                                                 other_teachers=["tennis_000", "tennis_002_ss"]))
    build_case(output / "v3_duplicate_member",
               vae_descriptor_factory=_v3_factory(duplicate_member=True))
    build_case(output / "v3_empty_members",
               vae_descriptor_factory=_v3_factory(empty_members=True))
    build_case(output / "v3_wrong_model_id",
               vae_descriptor_factory=_v3_factory(model_id="7" * 64))
    build_case(output / "vae_contract_identity_mismatch",
               descriptor_vae_identity="vae_model_other",
               vae_descriptor_factory=_v3_factory())
    mismatch = _statistics_artifact()
    mismatch["state_mean"][0] = 1.0
    mismatch["state_std"][7] = 4.0
    build_case(output / "stats_artifact_mismatch", statistics_override=mismatch)
    # The optional `statistics_sha256` is the SOURCE statistics identity; the closure must accept
    # it and must not confuse it with the asset SHA-256 of the JSON bytes.
    # The 1e-6 standard-deviation floor is applied in DOUBLE: exactly 1e-6 passes, one source
    # double ulp below it is rejected.
    floor_exact = _statistics_artifact()
    floor_exact["state_std"][0] = 1.0e-6
    floor_exact["latent_std"][0] = 1.0e-6
    build_case(output / "stats_std_floor_exact", statistics_both=floor_exact)
    floor_below = _statistics_artifact()
    floor_below["state_std"][0] = math.nextafter(1.0e-6, 0.0)
    build_case(output / "stats_std_floor_ulp_below", statistics_both=floor_below)
    build_case(output / "stats_source_identity", statistics_source_identity="ab" * 32)

    # --- schema 2: the flow_tracking family, the `sampler` block and `step_updates` ---
    # The valid case derives its ladder from (max_level, steps) exactly as the C++ loader does; the
    # refusal cases each break one rule.  The manifest names the expected outcome for each.
    build_case(output / "flow_valid", descriptor_builder=_flow_descriptor_factory())
    build_case(output / "flow_wrong_method",
               descriptor_builder=_flow_descriptor_factory(method="ddim"))
    build_case(output / "flow_levels_not_derived",
               descriptor_builder=_flow_descriptor_factory(
                   levels=[1000, 833, 667, 501, 333, 167, 0]))
    build_case(output / "flow_step_updates_mismatch",
               descriptor_builder=_flow_descriptor_factory(step_updates=5))
    build_case(output / "flow_schema_with_schedule",
               descriptor_builder=_flow_descriptor_factory(include_schedule=True))
    build_case(output / "flow_schema_with_diffusion_family",
               descriptor_builder=_flow_descriptor_factory(family="diffusion_tracking"))

    # Two-member cohort guidance: a bootstrap reference (no embedded contract) and a second
    # member reference that embeds its exact member contract.
    build_guidance_cohort_case(output / "guidance_cohort")
    build_guidance_cohort_case(output / "guidance_foreign_member",
                               second_member_id="tennis_999", list_second_member=False)
    build_guidance_cohort_case(output / "guidance_member_contract_mismatch",
                               second_contract_sha_override="0" * 64)

    manifest = {
        "valid": {"expect": "accept"},
        "v2_source_graph_hashes_equal_runtime": {"expect": "accept"},
        "v2_wrong_root_contract_id": {"expect": "reject", "error_contains": "contract_identity"},
        "v2_wrong_model_id": {"expect": "reject", "error_contains": "vae_identity"},
        "v2_wrong_contract_hash": {"expect": "reject", "error_contains": "contract.json"},
        "v2_wrong_motion_hash": {"expect": "reject", "error_contains": "motion.json"},
        "v2_bad_source_graph_digest": {"expect": "reject", "error_contains": "64-character hex"},
        "v3_valid": {"expect": "accept"},
        "v3_source_graph_hashes_equal_runtime": {"expect": "accept"},
        "v3_wrong_member_contract_id": {"expect": "reject", "error_contains": "contract_identity"},
        "v3_wrong_member_contract_hash": {"expect": "reject", "error_contains": "contract.json"},
        "v3_wrong_member_motion_hash": {"expect": "reject", "error_contains": "motion.json"},
        "v3_wrong_member_teacher": {"expect": "reject", "error_contains": "bootstrap member"},
        "v3_duplicate_member": {"expect": "reject", "error_contains": "duplicated"},
        "v3_empty_members": {"expect": "reject", "error_contains": "members"},
        "v3_wrong_model_id": {"expect": "reject", "error_contains": "vae_identity"},
        "vae_contract_identity_mismatch": {"expect": "reject", "error_contains": "vae_identity"},
        "stats_artifact_mismatch": {"expect": "reject", "error_contains": "statistics artifact"},
        "stats_std_floor_exact": {"expect": "accept"},
        "stats_std_floor_ulp_below": {"expect": "reject", "error_contains": "std floor"},
        "stats_source_identity": {"expect": "accept"},
        "flow_valid": {"expect": "accept"},
        "flow_wrong_method": {"expect": "reject", "error_contains": "method"},
        "flow_levels_not_derived": {"expect": "reject", "error_contains": "derived"},
        "flow_step_updates_mismatch": {"expect": "reject", "error_contains": "step_updates"},
        "flow_schema_with_schedule": {"expect": "reject", "error_contains": "schedule"},
        "flow_schema_with_diffusion_family": {"expect": "reject", "error_contains": "family"},
        "guidance_cohort": {"expect": "accept"},
        "guidance_foreign_member": {"expect": "reject", "error_contains": "cohort"},
        "guidance_member_contract_mismatch": {"expect": "reject", "error_contains": "contract.json"},
    }
    (output / "manifest.json").write_bytes(_json_bytes(manifest) + b"\n")
    print(f"wrote bundle fixture cases to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())