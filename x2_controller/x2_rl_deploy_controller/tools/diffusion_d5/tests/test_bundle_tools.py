#!/usr/bin/env python3
"""Self-test for the diffusion_d5 bundle tooling.

The test generates the structural fixture, checks that every declared SHA-256 matches the bytes
on disk, checks the frozen schedule/statistics/dimension rules, checks that the corruption cases
really differ in the intended way, and rebuilds a closure with build_bundle.py.  It also checks
that build_bundle.py refuses to write inside a frozen root and refuses a mismatched identity.

Usage:
  python3 test_bundle_tools.py <work_dir>

`work_dir` must be a private scratch directory (for example
`<worktree>/evidence/bundle/scratch/tool_tests`); the test never uses a fixed shared /tmp path.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_bundle  # noqa: E402
import check_source_descriptor  # noqa: E402
import make_bundle_fixture  # noqa: E402

failures = 0
checks = 0


def check(condition: bool, message: str) -> None:
    global checks, failures
    checks += 1
    if not condition:
        failures += 1
        print(f"FAIL {message}", file=sys.stderr)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_descriptor_consistency(case_dir: Path) -> dict:
    descriptor = json.loads((case_dir / "descriptor.json").read_text(encoding="utf-8"))
    check(descriptor["family"] == "diffusion_tracking", f"{case_dir.name}: family")
    check(descriptor["schema_version"] == 1, f"{case_dir.name}: schema version")
    check(descriptor["simulation_only"] is True, f"{case_dir.name}: simulation_only")
    check(descriptor["bootstrap_member"] == "tennis_001", f"{case_dir.name}: bootstrap member")
    check(descriptor["task"]["task_mode"] == "unguided_continuation", f"{case_dir.name}: task mode")
    for key, entry in descriptor["assets"].items():
        path = case_dir / entry["path"]
        check(path.is_file(), f"{case_dir.name}: asset {key} exists")
        check(sha256(path) == entry["sha256"], f"{case_dir.name}: asset {key} sha256 matches bytes")
    alpha = descriptor["schedule"]["alpha_bar"]
    check(len(alpha) == 1001, f"{case_dir.name}: schedule length")
    check(alpha[0] == 1.0, f"{case_dir.name}: schedule clean level")
    check(
        all(alpha[i] < alpha[i - 1] for i in range(1, len(alpha))),
        f"{case_dir.name}: schedule strictly decreasing",
    )
    for key, size in (("state_mean", 135), ("state_std", 135), ("latent_mean", 32), ("latent_std", 32)):
        values = descriptor["statistics"][key]
        check(len(values) == size, f"{case_dir.name}: statistics {key} width")
        check(all(math.isfinite(value) for value in values), f"{case_dir.name}: statistics {key} finite")
        if key.endswith("_std"):
            check(all(value >= 1.0e-6 for value in values), f"{case_dir.name}: statistics {key} floor")
    dimensions = descriptor["dimensions"]
    check(dimensions["state"] == 135 and dimensions["latent"] == 32 and dimensions["token"] == 167,
          f"{case_dir.name}: dimensions state/latent/token")
    check(dimensions["conditioning"] == 99 and dimensions["action"] == 31, f"{case_dir.name}: dimensions cond/action")
    check(dimensions["window"] == 41 and dimensions["current_row"] == 8, f"{case_dir.name}: window")
    check(dimensions["ddim_updates"] == 20 and dimensions["control_period_seconds"] == 0.02,
          f"{case_dir.name}: ddim/period")
    check(len(descriptor["action_contract"]["joint_names"]) == 31, f"{case_dir.name}: joint width")
    for entry in descriptor.get("guidance_references", []):
        reference = case_dir / entry["path"]
        check(reference.is_file(), f"{case_dir.name}: guidance reference {entry['id']} exists")
        check(sha256(reference) == entry["sha256"],
              f"{case_dir.name}: guidance reference {entry['id']} sha256 matches bytes")
        check(isinstance(entry["member_id"], str) and entry["member_id"],
              f"{case_dir.name}: guidance reference {entry['id']} member binding")
    return descriptor


def check_flow_descriptor_consistency(case_dir: Path) -> dict:
    """Check one schema-2 flow fixture descriptor: the sampler block and the derived ladder."""
    descriptor = json.loads((case_dir / "descriptor.json").read_text(encoding="utf-8"))
    check(descriptor["family"] == "flow_tracking", f"{case_dir.name}: flow family")
    check(descriptor["schema_version"] == 2, f"{case_dir.name}: flow schema version")
    check(descriptor["simulation_only"] is True, f"{case_dir.name}: simulation_only")
    check(descriptor["task"]["task_mode"] == "unguided_continuation", f"{case_dir.name}: task mode")
    check("schedule" not in descriptor, f"{case_dir.name}: a flow bundle declares no schedule")
    check("ddim_updates" not in descriptor["dimensions"],
          f"{case_dir.name}: a flow bundle declares no ddim_updates")
    sampler = descriptor["sampler"]
    check(sampler["method"] == "euler_x0", f"{case_dir.name}: sampler method")
    check(sampler["max_level"] == 1000 and sampler["steps"] == 6, f"{case_dir.name}: sampler range")
    check(sampler["levels"] == build_bundle.flow_levels(sampler["max_level"], sampler["steps"]),
          f"{case_dir.name}: the declared levels are the derived grid")
    check(descriptor["dimensions"]["step_updates"] == sampler["steps"],
          f"{case_dir.name}: step_updates equals sampler.steps")
    for key, entry in descriptor["assets"].items():
        path = case_dir / entry["path"]
        check(path.is_file(), f"{case_dir.name}: asset {key} exists")
        check(sha256(path) == entry["sha256"], f"{case_dir.name}: asset {key} sha256 matches bytes")
    return descriptor


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: test_bundle_tools.py <work_dir>", file=sys.stderr)
        return 2
    work = Path(argv[1])
    fixtures = work / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    for stale in (work / "rebuild", work / "identity_guard"):
        if stale.exists():
            shutil.rmtree(stale)

    if make_bundle_fixture.main([str(fixtures)]) != 0:
        print("FAIL make_bundle_fixture returned non-zero", file=sys.stderr)
        return 1

    for case in ("valid", "v2_source_graph_hashes_equal_runtime", "v2_wrong_root_contract_id",
                 "v2_wrong_model_id", "v2_wrong_contract_hash", "v2_wrong_motion_hash",
                 "v2_bad_source_graph_digest", "v3_valid", "v3_source_graph_hashes_equal_runtime",
                 "v3_wrong_member_contract_id", "v3_wrong_member_contract_hash",
                 "v3_wrong_member_motion_hash", "v3_wrong_member_teacher", "v3_duplicate_member",
                 "v3_empty_members", "v3_wrong_model_id", "vae_contract_identity_mismatch",
                 "stats_artifact_mismatch", "stats_std_floor_exact", "stats_source_identity",
                 "guidance_cohort", "guidance_foreign_member",
                 "guidance_member_contract_mismatch"):
        check_descriptor_consistency(fixtures / case)

    # Schema 2 flow cases: the valid descriptor and the intended corruption of each refusal case.
    flow_valid = check_flow_descriptor_consistency(fixtures / "flow_valid")
    check(flow_valid["sampler"]["levels"] == [1000, 833, 667, 500, 333, 167, 0],
          "flow_valid: the six-step ladder is the half-to-even grid")
    check("guidance_references" not in flow_valid, "flow_valid: no guidance references")
    wrong_method = json.loads((fixtures / "flow_wrong_method" / "descriptor.json").read_text())
    check(wrong_method["sampler"]["method"] != "euler_x0",
          "flow_wrong_method: the method must be foreign")
    not_derived = json.loads((fixtures / "flow_levels_not_derived" / "descriptor.json").read_text())
    check(not_derived["sampler"]["levels"] != build_bundle.flow_levels(1000, 6),
          "flow_levels_not_derived: the declared ladder must differ from the derived grid")
    step_mismatch = json.loads((fixtures / "flow_step_updates_mismatch" / "descriptor.json").read_text())
    check(step_mismatch["dimensions"]["step_updates"] != step_mismatch["sampler"]["steps"],
          "flow_step_updates_mismatch: step_updates must disagree with sampler.steps")
    with_schedule = json.loads((fixtures / "flow_schema_with_schedule" / "descriptor.json").read_text())
    check(with_schedule["schema_version"] == 2 and "schedule" in with_schedule,
          "flow_schema_with_schedule: schema 2 must carry the foreign schedule")
    wrong_family = json.loads((fixtures / "flow_schema_with_diffusion_family" /
                               "descriptor.json").read_text())
    check(wrong_family["family"] == "diffusion_tracking" and wrong_family["schema_version"] == 2,
          "flow_schema_with_diffusion_family: the family must contradict the schema")

    # The std floor is a DOUBLE rule: exactly 1e-6 passes, one source-double ulp below rejects.
    floor_exact = json.loads((fixtures / "stats_std_floor_exact" / "stats.json").read_text())
    check(floor_exact["state_std"][0] == 1.0e-6,
          "stats_std_floor_exact: the artifact must carry exactly 1e-6")
    floor_below = json.loads((fixtures / "stats_std_floor_ulp_below" / "stats.json").read_text())
    check(math.nextafter(1.0e-6, 0.0) == floor_below["state_std"][0] < 1.0e-6,
          "stats_std_floor_ulp_below: one double ulp below 1e-6")

    valid = fixtures / "valid"
    valid_descriptor = json.loads((valid / "descriptor.json").read_text())
    valid_source = json.loads((valid / "vae_descriptor.json").read_text())
    check(len(valid_descriptor.get("guidance_references", [])) == 1,
          "valid: exactly one installed guidance reference")
    guidance_entry = valid_descriptor["guidance_references"][0]
    guidance_reference_document = json.loads((valid / guidance_entry["path"]).read_text())
    with open(valid / "vae_contract.json", encoding="utf-8") as handle:
        valid_contract = json.load(handle)
    check(guidance_reference_document["source_motion_sha256"]
          == valid_contract["provenance"]["motion_sha256"],
          "valid: the guidance reference binds the contract source motion digest")
    check(guidance_reference_document["body_names"]
          == valid_contract["provenance"]["sensor_anchor"]["tracked_bodies"],
          "valid: the guidance reference binds the contract tracked-body order")
    check(guidance_reference_document["member_id"] == valid_contract["teacher_id"],
          "valid: the guidance reference binds the member identity")
    check(len(guidance_reference_document["frames"]) >= 17,
          "valid: the guidance reference has at least 17 frames")
    # Source legacy exports (legacy decoder output `actions`) are provenance: they are NOT the D5
    # runtime graphs (D5 decoder output `action`) and must not be required to match them.
    check(valid_source["files"]["encoder.onnx"]["sha256"]
          != valid_descriptor["assets"]["encoder_onnx"]["sha256"],
          "valid: source legacy encoder hash must differ from the D5 runtime graph")
    check(valid_source["files"]["decoder.onnx"]["sha256"]
          != valid_descriptor["assets"]["decoder_onnx"]["sha256"],
          "valid: source legacy decoder hash must differ from the D5 runtime graph")
    check(valid_source["files"]["contract.json"]["sha256"]
          == valid_descriptor["assets"]["vae_contract_json"]["sha256"],
          "valid: the selected source contract hash must equal the loaded contract")
    check(valid_source["files"]["motion.json"]["sha256"]
          == valid_descriptor["assets"]["motion_json"]["sha256"],
          "valid: the selected source motion hash must equal the loaded motion")

    for name in ("v2_source_graph_hashes_equal_runtime", "v3_source_graph_hashes_equal_runtime"):
        case_dir = fixtures / name
        descriptor = json.loads((case_dir / "descriptor.json").read_text())
        source = json.loads((case_dir / "vae_descriptor.json").read_text())
        check(source["files"]["encoder.onnx"]["sha256"]
              == descriptor["assets"]["encoder_onnx"]["sha256"],
              f"{name}: equality with the runtime graph must also be accepted")
        check(source["files"]["decoder.onnx"]["sha256"]
              == descriptor["assets"]["decoder_onnx"]["sha256"],
              f"{name}: equality with the runtime graph must also be accepted")

    v3_dir = fixtures / "v3_valid"
    v3_descriptor = json.loads((v3_dir / "descriptor.json").read_text())
    v3_source = json.loads((v3_dir / "vae_descriptor.json").read_text())
    v3_member = [m for m in v3_source["members"] if m["teacher_id"] == "tennis_001"]
    check(len(v3_member) == 1, "v3_valid: exactly one selected member")
    check(v3_source["contract_id"] != v3_member[0]["contract_id"],
          "v3_valid: the root contract_id must be the cohort identity, not the member contract")
    check(v3_member[0]["contract_id"] == v3_descriptor["task"]["contract_identity"],
          "v3_valid: the selected member contract_id binds task.contract_identity")
    check(v3_member[0]["files"]["contract.json"]["sha256"]
          == v3_descriptor["assets"]["vae_contract_json"]["sha256"],
          "v3_valid: selected member contract hash equals the loaded contract")
    check(v3_member[0]["files"]["motion.json"]["sha256"]
          == v3_descriptor["assets"]["motion_json"]["sha256"],
          "v3_valid: selected member motion hash equals the loaded motion")

    # check_source_descriptor.py must accept a consistent source triple and build a closure that
    # copies the source descriptor unchanged.
    compat_out = work / "source_compat"
    if compat_out.exists():
        shutil.rmtree(compat_out)
    compat = check_source_descriptor.main([
        "--work-dir", str(work),
        "--source-descriptor", str(v3_dir / "vae_descriptor.json"),
        "--member-contract", str(v3_dir / "vae_contract.json"),
        "--member-motion", str(v3_dir / "motion.json"),
        "--vae-identity", "vae_model_fixture",
        "--contract-identity", "vae_contract_fixture",
        "--out-name", "source_compat",
    ])
    check(compat == 0, "check_source_descriptor must accept a consistent source descriptor triple")
    compat_descriptor = json.loads((compat_out / "descriptor.json").read_text())
    check(compat_descriptor["assets"]["vae_descriptor_json"]["sha256"]
          == build_bundle._sha256((v3_dir / "vae_descriptor.json").read_bytes()),
          "check_source_descriptor copies the source descriptor unchanged")
    check(compat_descriptor["task"]["contract_identity"] == "vae_contract_fixture",
          "check_source_descriptor binds the selected member contract identity")
    bad_compat = check_source_descriptor.main([
        "--work-dir", str(work),
        "--source-descriptor", str(v3_dir / "vae_descriptor.json"),
        "--member-contract", str(v3_dir / "vae_contract.json"),
        "--member-motion", str(v3_dir / "motion.json"),
        "--vae-identity", "vae_model_fixture",
        "--contract-identity", "8" * 64,
        "--out-name", "source_compat_bad",
    ])
    check(bad_compat == 1, "check_source_descriptor must reject a wrong member contract identity")

    identity_case = json.loads((fixtures / "vae_contract_identity_mismatch" / "descriptor.json").read_text())
    contract = json.loads((fixtures / "vae_contract_identity_mismatch" / "vae_contract.json").read_text())
    check(identity_case["task"]["vae_identity"] != contract["model_id"],
          "vae_contract_identity_mismatch: identities must differ")

    stats_case = json.loads((fixtures / "stats_artifact_mismatch" / "descriptor.json").read_text())
    stats_artifact = json.loads((fixtures / "stats_artifact_mismatch" / "stats.json").read_text())
    check(stats_case["statistics"]["state_mean"] != stats_artifact["state_mean"],
          "stats_artifact_mismatch: artifact must differ from the descriptor block")
    identity_artifact = json.loads((fixtures / "stats_source_identity" / "stats.json").read_text())
    check(identity_artifact.get("statistics_sha256") == "ab" * 32,
          "stats_source_identity: the source identity key must be present")
    check(set(identity_artifact) == {"state_mean", "state_std", "latent_mean", "latent_std",
                                     "statistics_sha256"},
          "stats_source_identity: artifact keys")
    check(stats_case["statistics"].get("statistics_sha256") is None,
          "descriptor statistics block must not carry the source identity key")

    rebuild = work / "rebuild"
    arguments = [
        "--out", str(rebuild),
        "--denoiser-onnx", str(valid / "denoiser.onnx"),
        "--encoder-onnx", str(valid / "encoder.onnx"),
        "--decoder-onnx", str(valid / "decoder.onnx"),
        "--stats-json", str(valid / "stats.json"),
        "--motion-json", str(valid / "motion.json"),
        "--vae-contract-json", str(valid / "vae_contract.json"),
        "--vae-descriptor-json", str(valid / "vae_descriptor.json"),
        "--contract-identity", "vae_contract_fixture",
        "--vae-identity", "vae_model_fixture",
        "--projection-identity", "d1-no-mixtures-fixture",
        "--model-identity", "denoiser_fixture",
        "--source-revision-x2", "eee71d8093b43898feb5f0417c1a932d3d765178",
        "--source-revision-mjlab", "f237f30c19704d9b7799cdf0752cfdb1a119ffe7",
        "--guidance-reference", f"serve_l={valid / 'references' / 'serve_l.json'}",
    ]
    check(build_bundle.main(arguments) == 0, "build_bundle must accept the fixture closure")
    rebuilt = json.loads((rebuild / "descriptor.json").read_text(encoding="utf-8"))
    for key, entry in rebuilt["assets"].items():
        check((rebuild / entry["path"]).read_bytes() == (valid / entry["path"]).read_bytes(),
              f"build_bundle: {key} bytes must be copied unchanged")
    source_descriptor = json.loads((valid / "descriptor.json").read_text(encoding="utf-8"))
    check(rebuilt["statistics"] == source_descriptor["statistics"],
          "build_bundle: statistics must come from the frozen artifact")
    check(rebuilt["action_contract"]["joint_names"] == source_descriptor["action_contract"]["joint_names"],
          "build_bundle: action contract must come from the frozen VAE contract")
    for field in ("kp", "kd", "action_scales", "default_joint_position"):
        check(rebuilt["action_contract"][field] == source_descriptor["action_contract"][field],
              f"build_bundle: {field} must come from the frozen VAE contract")
    rebuilt_guidance = rebuilt.get("guidance_references", [])
    check(len(rebuilt_guidance) == 1 and rebuilt_guidance[0]["id"] == "serve_l",
          "build_bundle: the guidance reference declaration must be copied")
    check((rebuild / rebuilt_guidance[0]["path"]).read_bytes()
          == (valid / rebuilt_guidance[0]["path"]).read_bytes(),
          "build_bundle: the guidance reference bytes must be copied unchanged")

    frozen_guard = [
        "--out", str(valid / "forbidden"),
        *arguments[2:],
        "--frozen-root", str(valid),
    ]
    check(build_bundle.main(frozen_guard) == 1, "build_bundle must refuse to write inside a frozen root")
    identity_guard = [
        "--out", str(work / "identity_guard"),
        *arguments[2:],
        "--vae-identity", "vae_model_other",
    ]
    check(build_bundle.main(identity_guard) == 1, "build_bundle must refuse a mismatched vae identity")

    # Byte compatibility: the DDIM descriptor bytes are frozen.  The sha below is the value the
    # tool produced BEFORE the flow support was added (recorded 2026-10-16 on this fixture); a
    # change here is a descriptor compatibility break, not a test update.
    check(sha256(rebuild / "descriptor.json")
          == "f7dc38ffff22230feecbf5702cce2eeb5645cc869190fb7a198d0de8c1a8b676",
          "build_bundle: the DDIM descriptor bytes must stay byte-compatible")

    # The flow build emits the schema-2 shape from the same frozen assets, and it may carry the
    # same guidance references: the guided engagement overlays future state rows on the request,
    # which both samplers restore, so the reference is not a sampler variant.
    flow_rebuild = work / "flow_rebuild"
    flow_arguments = [
        "--out", str(flow_rebuild),
        *arguments[2:],
        "--sampler-method", "euler_x0", "--flow-steps", "6", "--flow-max-level", "1000",
    ]
    check(build_bundle.main(flow_arguments) == 0, "build_bundle must accept a flow closure")
    flow_descriptor = json.loads((flow_rebuild / "descriptor.json").read_text(encoding="utf-8"))
    check(flow_descriptor["family"] == "flow_tracking" and flow_descriptor["schema_version"] == 2,
          "build_bundle: the flow descriptor family and schema")
    check("schedule" not in flow_descriptor,
          "build_bundle: a flow descriptor carries no schedule")
    flow_guidance = flow_descriptor.get("guidance_references", [])
    check(len(flow_guidance) == 1 and flow_guidance[0]["id"] == "serve_l",
          "build_bundle: a flow descriptor may carry guidance references")
    check((flow_rebuild / flow_guidance[0]["path"]).read_bytes()
          == (valid / flow_guidance[0]["path"]).read_bytes(),
          "build_bundle flow: the guidance reference bytes must be copied unchanged")
    # No declared reference means no key: the descriptor stays absent rather than empty.
    flow_plain = work / "flow_plain"
    plain_arguments = [
        "--out", str(flow_plain),
        *arguments[2:-2],
        "--sampler-method", "euler_x0", "--flow-steps", "6", "--flow-max-level", "1000",
    ]
    check(build_bundle.main(plain_arguments) == 0,
          "build_bundle must accept a flow closure with no references")
    plain_descriptor = json.loads((flow_plain / "descriptor.json").read_text(encoding="utf-8"))
    check("guidance_references" not in plain_descriptor,
          "build_bundle: a flow descriptor with no declared references carries no key")
    check(flow_descriptor["dimensions"]["step_updates"] == 6
          and "ddim_updates" not in flow_descriptor["dimensions"],
          "build_bundle: the flow cost is step_updates, never ddim_updates")
    check(flow_descriptor["sampler"] == {"method": "euler_x0", "max_level": 1000, "steps": 6,
                                         "levels": [1000, 833, 667, 500, 333, 167, 0]},
          "build_bundle: the flow sampler block is the derived six-step grid")
    for key, entry in flow_descriptor["assets"].items():
        check((flow_rebuild / entry["path"]).read_bytes() == (valid / entry["path"]).read_bytes(),
              f"build_bundle flow: {key} bytes must be copied unchanged")
    # A flow bundle may carry guidance references: the guided engagement overlays future state
    # rows on the request and both samplers restore them.  The build accepts the pair.
    flow_guard = work / "flow_guidance_guard"
    check(build_bundle.main([
        "--out", str(flow_guard),
        *arguments[2:-2],
        "--sampler-method", "euler_x0",
        "--guidance-reference", f"serve_l={valid / 'references' / 'serve_l.json'}",
    ]) == 0,
          "build_bundle must accept guidance references for a flow bundle")
    guarded = json.loads((flow_guard / "descriptor.json").read_text(encoding="utf-8"))
    check([entry["id"] for entry in guarded.get("guidance_references", [])] == ["serve_l"],
          "build_bundle: the flow descriptor declares the guidance reference")
    check(build_bundle.main(["--out", str(work / "ddim_flow_guard"), *arguments[2:-2],
                             "--flow-steps", "6"]) == 1,
          "build_bundle must refuse flow flags for the DDIM shape")
    if failures == 0:
        print(f"diffusion bundle tooling tests: all passed ({checks} checks)")
        return 0
    print(f"diffusion bundle tooling tests: {failures} of {checks} checks failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
