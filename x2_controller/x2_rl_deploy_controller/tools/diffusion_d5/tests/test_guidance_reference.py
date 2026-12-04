#!/usr/bin/env python3
"""Self-test for the guidance-reference exporter and the full-clip frame reader.

The test builds one asymmetric synthetic tracking NPZ plus a matching member contract, exports
one reference table with `export_guidance_reference.py`, validates it with the shared schema, and
checks that the binding/window rules really reject the intended corruptions.  It also checks the
refactored `world_motion.load_reference_frames` reader against the frozen nine-row entry point.

Usage:
  python3 test_guidance_reference.py <work_dir>

`work_dir` must be a private scratch directory; the test never uses a fixed shared /tmp path.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import build_bundle  # noqa: E402
import export_guidance_reference  # noqa: E402
import guidance_reference  # noqa: E402
import make_bundle_fixture  # noqa: E402
import world_motion  # noqa: E402

failures = 0
checks = 0


def check(condition: bool, message: str) -> None:
    global checks, failures
    checks += 1
    if not condition:
        failures += 1
        print(f"FAIL {message}", file=sys.stderr)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_motion(path: Path, frames: int = 40, bodies: int = 32) -> None:
    rng = np.random.default_rng(11)
    quat = np.zeros((frames, bodies, 4), dtype=np.float32)
    quat[..., 0] = 1.0
    np.savez(
        path,
        body_pos_w=rng.standard_normal((frames, bodies, 3)).astype(np.float32),
        body_quat_w=quat,
        body_lin_vel_w=rng.standard_normal((frames, bodies, 3)).astype(np.float32),
        body_ang_vel_w=rng.standard_normal((frames, bodies, 3)).astype(np.float32),
    )


def _contract(path: Path, digest: str, *, teacher_id: str = "tennis_001",
              model_id: str = "vae_model_fixture", control_hz: float = 50.0) -> None:
    document = {
        "teacher_id": teacher_id,
        "model_id": model_id,
        "control": {"control_hz": control_hz, "control_period_s": 0.02, "reference_fps": 50.0,
                    "endpoint": "hold_final_reference_continue_inference"},
        "provenance": {
            "motion_sha256": digest,
            "sensor_anchor": {
                "tracked_bodies": list(make_bundle_fixture.TRACKED_BODIES),
                "tracked_body_indices": list(range(len(make_bundle_fixture.TRACKED_BODIES))),
            },
        },
    }
    path.write_text(json.dumps(document), encoding="utf-8")


def check_frame_reader(work: Path) -> None:
    motion = work / "synthetic_motion.npz"
    _synthetic_motion(motion)
    indices = list(range(20))
    full = world_motion.load_reference_frames(motion, tracked_body_indices=indices,
                                              start_frame=0, frame_count=None)
    check(full["root_position"].shape == (40, 3), "full-clip root shape")
    check(full["body_positions"].shape == (40, 20, 3), "full-clip body shape")
    check(world_motion.root_body0_alias_ok(full), "full-clip root aliases body slot 0")
    sliced = world_motion.load_reference_frames(motion, tracked_body_indices=indices,
                                                start_frame=5, frame_count=24)
    check(sliced["root_position"].shape == (24, 3), "sliced clip shape")
    window = world_motion.load_reference_window(motion, tracked_body_indices=indices, start_frame=0)
    check(window["root_position"].shape == (9, 3), "nine-row window is unchanged")

    def expect_reject(name: str, call) -> None:
        global checks, failures
        checks += 1
        try:
            call()
        except world_motion.WorldMotionError:
            return
        failures += 1
        print(f"FAIL {name}: invalid reader call was accepted", file=sys.stderr)

    expect_reject("past the end",
                  lambda: world_motion.load_reference_frames(motion, tracked_body_indices=indices,
                                                             start_frame=35, frame_count=10))
    expect_reject("zero count",
                  lambda: world_motion.load_reference_frames(motion, tracked_body_indices=indices,
                                                             start_frame=0, frame_count=0))
    expect_reject("window with a non-nine row count",
                  lambda: world_motion.load_reference_window(motion, tracked_body_indices=indices,
                                                            start_frame=0, rows=10))


def check_binding(work: Path) -> None:
    contract = json.loads((work / "contract.json").read_text())
    binding = guidance_reference.binding_from_contract(contract)
    check(binding.member_id == "tennis_001", "binding member id")
    check(binding.model_id == "vae_model_fixture", "binding shared model id")
    check(binding.source_motion_sha256 == contract["provenance"]["motion_sha256"], "binding digest")
    check(binding.body_names == list(make_bundle_fixture.TRACKED_BODIES), "binding body order")
    check(binding.body_indices == list(range(20)), "binding body indices")

    def expect_reject(name: str, mutate) -> None:
        global checks, failures
        checks += 1
        candidate = json.loads(json.dumps(contract))
        mutate(candidate)
        try:
            guidance_reference.binding_from_contract(candidate)
        except guidance_reference.GuidanceReferenceError:
            return
        failures += 1
        print(f"FAIL {name}: invalid contract binding was accepted", file=sys.stderr)

    expect_reject("mislabeled root body",
                  lambda c: c["provenance"]["sensor_anchor"]["tracked_bodies"].__setitem__(0, "torso_link"))
    expect_reject("non-50-Hz contract",
                  lambda c: c["control"].__setitem__("control_hz", 40.0))
    expect_reject("missing model id", lambda c: c.pop("model_id"))
    expect_reject("missing source digest",
                  lambda c: c["provenance"].pop("motion_sha256"))

    def display_id_rejected(bad_id: str) -> bool:
        try:
            guidance_reference.validate_display_id(bad_id)
        except guidance_reference.GuidanceReferenceError:
            return True
        return False

    # The display id becomes `references/<id>.json`, so traversal and separators are refused.
    check(all(display_id_rejected(bad) for bad in ("..", "../escape", "a/b", "")),
          "validate_display_id rejects traversal and separators")
    check(guidance_reference.validate_display_id("serve_l") == "serve_l",
          "validate_display_id accepts a plain file-name id")


def check_export(work: Path) -> None:
    motion = work / "synthetic_motion.npz"
    contract = work / "contract.json"
    out = work / "reference.json"
    if out.exists():
        out.unlink()
    check(export_guidance_reference.main([
        "--motion", str(motion), "--member-contract", str(contract), "--out", str(out),
        "--frames", "24",
    ]) == 0, "export must accept a consistent motion/contract pair")
    document = json.loads(out.read_text(encoding="utf-8"))
    guidance_reference.validate_document(
        document, member_id="tennis_001",
        source_motion_sha256=guidance_reference.binding_from_contract(
            json.loads(contract.read_text())).source_motion_sha256,
        body_names=list(make_bundle_fixture.TRACKED_BODIES),
    )
    check(len(document["frames"]) == 24, "export honors --frames")
    check(document["frames"][0]["root_position"] == document["frames"][0]["body_positions"][0],
          "exported frame keeps the pelvis alias")
    # The exporter embeds the exact member contract bytes for the digest association.
    check(document["member_contract_json"].encode("utf-8") == contract.read_bytes(),
          "export embeds the exact member contract bytes")

    # A non-bootstrap cohort member exports the same way and carries its own member id.
    second_contract = work / "second_contract.json"
    _contract(second_contract, _sha256(motion), teacher_id="tennis_000")
    second_out = work / "second_reference.json"
    if second_out.exists():
        second_out.unlink()
    check(export_guidance_reference.main([
        "--motion", str(motion), "--member-contract", str(second_contract), "--out", str(second_out),
    ]) == 0, "export must accept a non-bootstrap cohort member")
    second_document = json.loads(second_out.read_text(encoding="utf-8"))
    check(second_document["member_id"] == "tennis_000", "non-bootstrap export keeps its member id")
    check(json.loads(second_document["member_contract_json"])["teacher_id"] == "tennis_000",
          "non-bootstrap export embeds its own member contract")

    check(export_guidance_reference.main([
        "--motion", str(motion), "--member-contract", str(contract), "--out", str(out),
    ]) == 1, "export must refuse to overwrite an existing table")
    check(export_guidance_reference.main([
        "--motion", str(motion), "--member-contract", str(contract), "--out", str(work / "short.json"),
        "--frames", "10",
    ]) == 1, "export must refuse a clip shorter than 17 frames")

    bad_contract = work / "bad_contract.json"
    _contract(bad_contract, "0" * 64)
    check(export_guidance_reference.main([
        "--motion", str(motion), "--member-contract", str(bad_contract),
        "--out", str(work / "bad.json"),
    ]) == 1, "export must reject a mismatched source motion digest")

    frozen = work / "frozen"
    frozen.mkdir(exist_ok=True)
    check(export_guidance_reference.main([
        "--motion", str(motion), "--member-contract", str(contract),
        "--out", str(frozen / "reference.json"), "--frozen-root", str(frozen),
    ]) == 1, "export must refuse to write inside a frozen root")


def check_build_bundle_guidance(work: Path) -> None:
    fixtures = work / "fixtures"
    if fixtures.exists():
        shutil.rmtree(fixtures)
    check(make_bundle_fixture.main([str(fixtures)]) == 0, "fixture generation for the guidance seam")

    def bundle_args(out: Path, source: Path) -> list[str]:
        return [
            "--out", str(out),
            "--denoiser-onnx", str(source / "denoiser.onnx"),
            "--encoder-onnx", str(source / "encoder.onnx"),
            "--decoder-onnx", str(source / "decoder.onnx"),
            "--stats-json", str(source / "stats.json"),
            "--motion-json", str(source / "motion.json"),
            "--vae-contract-json", str(source / "vae_contract.json"),
            "--vae-descriptor-json", str(source / "vae_descriptor.json"),
            "--contract-identity", "vae_contract_fixture",
            "--vae-identity", "vae_model_fixture",
            "--projection-identity", "d1-no-mixtures-fixture",
            "--model-identity", "denoiser_fixture",
            "--source-revision-x2", "eee71d8093b43898feb5f0417c1a932d3d765178",
            "--source-revision-mjlab", "f237f30c19704d9b7799cdf0752cfdb1a119ffe7",
        ]

    def fresh(name: str) -> Path:
        target = work / name
        if target.exists():
            shutil.rmtree(target)
        return target

    # The single-bootstrap form (no embedded contract) still builds.
    valid = fixtures / "valid"
    rebuild = fresh("rebuild_guidance")
    arguments = bundle_args(rebuild, valid) + [
        "--guidance-reference", f"serve_l={valid / 'references' / 'serve_l.json'}",
    ]
    check(build_bundle.main(arguments) == 0, "build_bundle must accept a bootstrap guidance reference")
    descriptor = json.loads((rebuild / "descriptor.json").read_text(encoding="utf-8"))
    entries = descriptor.get("guidance_references", [])
    check(len(entries) == 1 and entries[0]["id"] == "serve_l", "build_bundle declares the reference")
    check((rebuild / entries[0]["path"]).read_bytes()
          == (valid / entries[0]["path"]).read_bytes(), "build_bundle copies the table unchanged")
    check(entries[0]["sha256"] == _sha256(rebuild / entries[0]["path"]),
          "build_bundle hashes the copied table")

    # Without the opt-in flag no `guidance_references` key is emitted (old bundles are unchanged).
    plain = fresh("rebuild_plain")
    check(build_bundle.main(bundle_args(plain, valid)) == 0,
          "build_bundle must accept a bundle with no guidance references")
    check("guidance_references" not in json.loads((plain / "descriptor.json").read_text()),
          "a bundle with no references must not emit the optional key")

    # Two-member same-cohort bundle: the second member embeds its exact contract.
    cohort = fixtures / "guidance_cohort"
    cohort_out = fresh("rebuild_cohort")
    check(build_bundle.main(bundle_args(cohort_out, cohort) + [
        "--guidance-reference", f"serve_l={cohort / 'references' / 'serve_l.json'}",
        "--guidance-reference", f"serve_r={cohort / 'references' / 'serve_r.json'}",
    ]) == 0, "build_bundle must accept a two-member cohort reference set")
    cohort_entries = json.loads((cohort_out / "descriptor.json").read_text())["guidance_references"]
    check(len(cohort_entries) == 2 and cohort_entries[1]["member_id"] == "tennis_000",
          "build_bundle declares the second cohort member")

    # A member that is not in the source cohort is refused.
    foreign = fixtures / "guidance_foreign_member"
    check(build_bundle.main(bundle_args(fresh("rebuild_foreign"), foreign) + [
        "--guidance-reference", f"serve_r={foreign / 'references' / 'serve_r.json'}",
    ]) == 1, "build_bundle must refuse a foreign cohort member")

    # A digest mismatch between the embedded contract and the source descriptor is refused.
    mismatch = fixtures / "guidance_member_contract_mismatch"
    check(build_bundle.main(bundle_args(fresh("rebuild_mismatch"), mismatch) + [
        "--guidance-reference", f"serve_r={mismatch / 'references' / 'serve_r.json'}",
    ]) == 1, "build_bundle must refuse a member contract digest mismatch")

    # A path-traversal display id is refused before it is used as a file name.
    traversal = fresh("rebuild_traversal")
    check(build_bundle.main(bundle_args(traversal, valid) + [
        "--guidance-reference", f"../escape={valid / 'references' / 'serve_l.json'}",
    ]) == 1, "build_bundle must refuse a path-traversal display id")
    check(not (work / "escape.json").exists(), "a refused display id must not create a file")

    # A bootstrap reference that embeds a different member contract is refused.
    bad = work / "bad_reference.json"
    bad_document = json.loads((valid / "references" / "serve_l.json").read_text(encoding="utf-8"))
    bad_document["member_id"] = "other_member"
    bad.write_text(json.dumps(bad_document), encoding="utf-8")
    check(build_bundle.main(bundle_args(fresh("rebuild_bad_guidance"), valid) + [
        "--guidance-reference", f"serve_l={bad}",
    ]) == 1, "build_bundle must refuse a reference that does not bind to the member")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: test_guidance_reference.py <work_dir>", file=sys.stderr)
        return 2
    work = Path(argv[1])
    work.mkdir(parents=True, exist_ok=True)
    _synthetic_motion(work / "synthetic_motion.npz")
    _contract(work / "contract.json", _sha256(work / "synthetic_motion.npz"))
    check_frame_reader(work)
    check_binding(work)
    check_export(work)
    check_build_bundle_guidance(work)
    if failures == 0:
        print(f"guidance reference tooling tests: all passed ({checks} checks)")
        return 0
    print(f"guidance reference tooling tests: {failures} of {checks} checks failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
