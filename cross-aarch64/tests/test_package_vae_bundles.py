#!/usr/bin/env python3
"""No-Docker regression tests for version-2 VAE bundle packaging.

Covers descriptor discovery against legacy single-ONNX policies, the complete dependency
closure, and every fail-closed rejection package.sh relies on before Docker: duplicate
identity, incomplete and mixed bundles, unsupported or escaping paths, altered bytes and
destination collisions. The C++ loader remains the schema authority; this helper only has to
ship exactly the bytes that loader validated.

Usage: test_package_vae_bundles.py [real-fixture-store]
  With a fixture store argument (the handed-off export bundle directory) the same assertions
  run against the real five-file bundle, including its descriptor hashes.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "cross-aarch64/container/package_policy_assets.py"
MODEL_ID = "6229a13f0999b47c243ba13c2662cdba60a2c6c71240185541adb196cf01a8ab"
CONTRACT_ID = "0b32476506dc049c2624d448ae8c8e1f6726fdfdb810331ffa50434fef50c9e8"
OTHER_ID = "f" * 64


def run(*args, ok=True):
    result = subprocess.run(args, text=True, capture_output=True)
    if ok and result.returncode:
        raise AssertionError("failed %r\nstdout=%s\nstderr=%s" % (args, result.stdout, result.stderr))
    if not ok and result.returncode == 0:
        raise AssertionError("unexpected success %r\nstdout=%s" % (args, result.stdout))
    return result


def sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bundle_files(model_id=MODEL_ID, contract_id=CONTRACT_ID, encoder=b"synthetic-encoder"):
    return {
        "contract.json": json.dumps({"model_id": model_id, "contract_id": contract_id,
                                     "family": "vae_tracking", "version": 2}).encode(),
        "decoder.onnx": b"synthetic-decoder",
        "encoder.onnx": encoder,
        "motion.json": json.dumps({"frames": 2, "fps": 50}).encode(),
        "parity.json": json.dumps({"latent_max_abs_error": 0.0, "action_max_abs_error": 0.0,
                                   "fixture": {"model_id": model_id, "contract_id": contract_id,
                                               "dtype": "float32"}}).encode(),
    }


def write_bundle(store, name, descriptor_overrides=None, files=None, layout=None):
    """Write one synthetic v2 bundle and return its descriptor document."""
    contents = bundle_files() if files is None else dict(files)
    directory = store / name
    directory.mkdir(parents=True, exist_ok=True)
    for key, payload in contents.items():
        (directory / key).write_bytes(payload)
    document = {
        "version": 2,
        "format": "mjlab-vae-tracking",
        "family": "vae_tracking",
        "policy_id": name,
        "model_id": MODEL_ID,
        "contract_id": CONTRACT_ID,
        "files": {key: {"path": (layout or (name + "/" + key)), "sha256": sha256(directory / key)}
                  for key in contents},
    }
    if descriptor_overrides:
        document.update(descriptor_overrides)
    (store / (name + ".yaml")).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return document


def write_cohort_bundle(store, name, teachers=("tennis_000", "tennis_001")):
    """Write one complete v3 cohort bundle and return its descriptor document.

    The root `files` map names only the shared student graphs; each `members` entry is a full
    contract/motion/parity triple for one teacher. The per-member contract and parity fixture
    both identify the shared student and the member's own contract, which is what the helper
    binds them to.
    """
    directory = store / name
    (directory / "shared").mkdir(parents=True, exist_ok=True)
    shared = {"encoder.onnx": b"synthetic-cohort-encoder", "decoder.onnx": b"synthetic-cohort-decoder"}
    for key, payload in shared.items():
        (directory / "shared" / key).write_bytes(payload)
    members = []
    for index, teacher_id in enumerate(teachers):
        contract_id = ("%02x" % index) * 32
        member_dir = directory / teacher_id
        member_dir.mkdir(parents=True, exist_ok=True)
        files = {
            "contract.json": json.dumps({"model_id": MODEL_ID, "contract_id": contract_id}).encode(),
            "motion.json": json.dumps({"frames": 2, "fps": 50}).encode(),
            "parity.json": json.dumps({"fixture": {"model_id": MODEL_ID,
                                                     "contract_id": contract_id}}).encode(),
        }
        for key, payload in files.items():
            (member_dir / key).write_bytes(payload)
        members.append({
            "teacher_id": teacher_id,
            "contract_id": contract_id,
            "files": {key: {"path": "%s/%s/%s" % (name, teacher_id, key),
                             "sha256": sha256(member_dir / key)} for key in files},
        })
    document = {
        "version": 3,
        "format": "mjlab-vae-tracking",
        "family": "vae_tracking",
        "policy_id": name,
        "model_id": MODEL_ID,
        "contract_id": OTHER_ID,          # the cohort identity, not a member contract
        "files": {key: {"path": "%s/shared/%s" % (name, key),
                         "sha256": sha256(directory / "shared" / key)} for key in shared},
        "members": members,
    }
    (store / (name + ".yaml")).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return document


def write_flat_bundle(store, name):
    """Write a complete v2 bundle whose components sit at the policy-store top level."""
    contents = bundle_files()
    for key, payload in contents.items():
        (store / key).write_bytes(payload)
    document = {"version": 2, "format": "mjlab-vae-tracking", "family": "vae_tracking",
                "policy_id": name, "model_id": MODEL_ID, "contract_id": CONTRACT_ID,
                "files": {key: {"path": key, "sha256": sha256(store / key)} for key in contents}}
    (store / (name + ".yaml")).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def inspect(store, name, ok=True):
    return run(sys.executable, str(ASSETS), "inspect", "--store", str(store), "--name", name,
               "--hardware", ok=ok)


def copy(store, name, dest, ok=True):
    return run(sys.executable, str(ASSETS), "copy", "--store", str(store), "--name", name,
               "--dest", str(dest), "--hardware", ok=ok)


def assert_closure_copied(store, name, dest):
    """Every declared file must land at its declared relative path, byte for byte."""
    details = json.loads(inspect(store, name).stdout)
    assert details["family"] == "vae_tracking"
    assert details["artifact"] == name + ".yaml"
    assert details["descriptor_sha256"] == sha256(store / (name + ".yaml"))
    assert [entry["key"] for entry in details["bundle"]["files"]] == [
        "contract.json", "decoder.onnx", "encoder.onnx", "motion.json", "parity.json"]
    assert (dest / (name + ".yaml")).read_bytes() == (store / (name + ".yaml")).read_bytes()
    for entry in details["bundle"]["files"]:
        packaged = dest / entry["relative_path"]
        assert packaged.read_bytes() == (store / entry["relative_path"]).read_bytes(), entry["key"]
        assert sha256(packaged) == entry["sha256"], entry["key"]
        assert packaged.read_bytes() == Path(entry["source"]).read_bytes(), entry["key"]
    return details


def synthetic_cases(root):
    store = root / "store"
    store.mkdir()
    # A legacy v1 policy with its sidecar shares the store with the bundle: the v2 descriptor
    # must not change how the legacy selection resolves.
    (store / "gravity.onnx").write_bytes(b"legacy")
    (store / "gravity.yaml").write_text("schema_version: 1\nadapter: tracking\n", encoding="utf-8")
    write_bundle(store, "vae-synthetic")

    legacy = json.loads(inspect(store, "gravity").stdout)
    assert legacy["family"] == "tracking" and legacy["artifact"] == "gravity.onnx"
    dest = root / "release rl_model"
    copy(store, "gravity", dest)
    copy(store, "vae-synthetic", dest)
    assert (dest / "gravity.onnx").read_bytes() == b"legacy"
    assert not (dest / "gravity").exists()
    assert_closure_copied(store, "vae-synthetic", dest)

    # The packaged store must resolve to the identical closure: packaging is byte-preserving.
    def closure(details):
        return [(entry["key"], entry["relative_path"], entry["sha256"])
                for entry in details["bundle"]["files"]]

    packaged = json.loads(inspect(dest, "vae-synthetic").stdout)
    source = json.loads(inspect(store, "vae-synthetic").stdout)
    assert closure(packaged) == closure(source)
    assert packaged["descriptor_sha256"] == source["descriptor_sha256"]

    # A complete version-3 cohort bundle (one shared student plus one contract/motion/parity
    # triple per teacher) packages the SAME closure: the shared graphs and every member triple,
    # at the declared paths, byte for byte. The family resolution and the v2 closure above are
    # unchanged by the D5 branch in the helper.
    write_cohort_bundle(store, "vae-cohort")
    cohort = json.loads(inspect(store, "vae-cohort").stdout)
    assert cohort["family"] == "vae_tracking" and cohort["artifact"] == "vae-cohort.yaml"
    assert [entry["key"] for entry in cohort["bundle"]["files"]] == ["decoder.onnx", "encoder.onnx"]
    assert [(entry["teacher_id"], entry["key"]) for entry in cohort["bundle"]["members"]] == [
        ("tennis_000", "contract.json"), ("tennis_000", "motion.json"),
        ("tennis_000", "parity.json"), ("tennis_001", "contract.json"),
        ("tennis_001", "motion.json"), ("tennis_001", "parity.json")]
    copy(store, "vae-cohort", dest)
    assert (dest / "vae-cohort.yaml").read_bytes() == (store / "vae-cohort.yaml").read_bytes()
    for entry in cohort["bundle"]["files"] + cohort["bundle"]["members"]:
        assert (dest / entry["relative_path"]).read_bytes() == Path(entry["source"]).read_bytes(), entry["relative_path"]
        assert sha256(dest / entry["relative_path"]) == entry["sha256"], entry["relative_path"]
    packaged_cohort = json.loads(inspect(dest, "vae-cohort").stdout)
    assert [(entry["key"], entry["relative_path"], entry["sha256"])
            for entry in packaged_cohort["bundle"]["files"]] == \
           [(entry["key"], entry["relative_path"], entry["sha256"])
            for entry in cohort["bundle"]["files"]]
    assert [entry["teacher_id"] for entry in packaged_cohort["bundle"]["members"]] == \
           [entry["teacher_id"] for entry in cohort["bundle"]["members"]]
    assert [(entry["key"], entry["relative_path"], entry["sha256"])
            for entry in packaged_cohort["bundle"]["members"]] == \
           [(entry["key"], entry["relative_path"], entry["sha256"])
            for entry in cohort["bundle"]["members"]]

    # Duplicate identity: a v2 descriptor beside a same-name PPO ONNX is ambiguous in the C++
    # resolver and must never be packaged as one of the two.
    (store / "collide.onnx").write_bytes(b"ppo")
    write_bundle(store, "collide")
    result = inspect(store, "collide", ok=False)
    assert "duplicate policy identity" in result.stderr, result.stderr
    copy(store, "collide", root / "collide dest", ok=False)

    # Incomplete bundles: a missing descriptor entry, and an entry whose file is absent.
    document = write_bundle(store, "short")
    document["files"].pop("parity.json")
    (store / "short.yaml").write_text(json.dumps(document), encoding="utf-8")
    assert "incomplete VAE bundle" in inspect(store, "short", ok=False).stderr

    write_bundle(store, "absent")
    (store / "absent/parity.json").unlink()
    assert "cannot resolve VAE parity.json" in inspect(store, "absent", ok=False).stderr

    # Mixed bundles: components from two different exports must be rejected even though every
    # declared hash matches the bytes on disk.
    write_bundle(store, "mixed-contract", files=bundle_files(model_id=OTHER_ID))
    assert "different models/contracts" in inspect(store, "mixed-contract", ok=False).stderr
    write_bundle(store, "mixed-parity",
                 files={**bundle_files(), "parity.json": json.dumps(
                     {"fixture": {"model_id": MODEL_ID, "contract_id": OTHER_ID,
                                  "dtype": "float32"}}).encode()})
    assert "parity.json fixture identify different" in inspect(store, "mixed-parity", ok=False).stderr

    # Unsupported content: an extra file entry, an extra field inside an entry, and a
    # descriptor version this packaging lane does not ship.
    document = write_bundle(store, "extra-file")
    document["files"]["teacher.onnx"] = document["files"]["encoder.onnx"]
    (store / "extra-file.yaml").write_text(json.dumps(document), encoding="utf-8")
    assert "unsupported bundle file" in inspect(store, "extra-file", ok=False).stderr

    document = write_bundle(store, "extra-field")
    document["files"]["encoder.onnx"]["dtype"] = "float32"
    (store / "extra-field.yaml").write_text(json.dumps(document), encoding="utf-8")
    assert "unsupported field" in inspect(store, "extra-field", ok=False).stderr

    write_bundle(store, "v3", descriptor_overrides={"version": 3})
    # A version-3 descriptor names only the shared student graphs at the top level; the member
    # triples live under `members`. Overriding a v2 document to version 3 therefore names the
    # wrong root file set and is refused as an unsupported closure, not silently resolved.
    assert "unsupported bundle file" in inspect(store, "v3", ok=False).stderr

    # Escapes: a parent path, an absolute path, a symlink out of the store, and a flat path
    # that would expose a component graph as a top-level runnable policy.
    outside = root / "outside.onnx"
    outside.write_bytes(b"outside")
    write_bundle(store, "escape-parent", layout="../outside.onnx")
    assert "escapes the policy store" in inspect(store, "escape-parent", ok=False).stderr
    write_bundle(store, "escape-absolute", layout=str(outside))
    assert "must be relative to the policy store" in inspect(store, "escape-absolute", ok=False).stderr
    write_bundle(store, "escape-symlink")
    (store / "escape-symlink/parity.json").unlink()
    (store / "escape-symlink/parity.json").symlink_to(outside)
    document = json.loads((store / "escape-symlink.yaml").read_text())
    document["files"]["parity.json"]["sha256"] = sha256(outside)
    (store / "escape-symlink.yaml").write_text(json.dumps(document), encoding="utf-8")
    assert "escapes selected policy store" in inspect(store, "escape-symlink", ok=False).stderr
    write_flat_bundle(store, "flat")
    assert "subdirectory of the policy store" in inspect(store, "flat", ok=False).stderr

    # Altered bytes and a wrong selected identity are both refused.
    write_bundle(store, "altered")
    (store / "altered/encoder.onnx").write_bytes(b"substituted")
    assert "bytes do not match the hash declared" in inspect(store, "altered", ok=False).stderr
    write_bundle(store, "renamed", descriptor_overrides={"policy_id": "other-name"})
    assert "policy_id does not match the selected name" in inspect(store, "renamed", ok=False).stderr

    # Collisions: two declared destinations that resolve to one path, and a second copy into a
    # bundle that already carries the artifact.
    write_bundle(store, "collide-paths")
    document = json.loads((store / "collide-paths.yaml").read_text())
    document["files"]["motion.json"]["path"] = document["files"]["contract.json"]["path"]
    (store / "collide-paths.yaml").write_text(json.dumps(document), encoding="utf-8")
    assert "same destination twice" in inspect(store, "collide-paths", ok=False).stderr
    assert "destination collision for vae-synthetic.yaml" in copy(store, "vae-synthetic", dest, ok=False).stderr


def real_fixture_cases(fixture):
    """End-to-end packaging of the handed-off real bundle, outside the repository."""
    name = "vae-tennis_000"
    store = fixture.resolve(strict=True)
    assert (store / (name + ".yaml")).is_file(), store
    with tempfile.TemporaryDirectory(prefix="x2-vae-fixture-") as tmp:
        dest = Path(tmp) / "config/rl_model"
        pre = json.loads(inspect(store, name).stdout)
        assert pre["family"] == "vae_tracking"
        assert pre["bundle"]["model_id"] == MODEL_ID
        assert pre["bundle"]["contract_id"] == CONTRACT_ID
        copy(store, name, dest)
        post = json.loads(inspect(dest, name).stdout)
        assert [(entry["key"], entry["relative_path"], entry["sha256"])
                for entry in post["bundle"]["files"]] == [
            (entry["key"], entry["relative_path"], entry["sha256"])
            for entry in pre["bundle"]["files"]]
        assert post["bundle"]["model_id"] == pre["bundle"]["model_id"]
        assert post["bundle"]["contract_id"] == pre["bundle"]["contract_id"]
        assert post["descriptor_sha256"] == pre["descriptor_sha256"]
        assert_closure_copied(store, name, dest)
        # The packaged descriptor must stay discoverable beside legacy v1 policies in the
        # release store, and must not shadow them.
        shutil.copyfile(ROOT / "x2_controller/x2_rl_deploy_controller/config/rl_model/x2_qianghuo_dr.onnx",
                        dest / "x2_qianghuo_dr.onnx")
        assert json.loads(inspect(dest, "x2_qianghuo_dr").stdout)["family"] == "tracking"
        assert json.loads(inspect(dest, name).stdout)["family"] == "vae_tracking"
    print("package vae real-fixture packaging: all passed")


def main():
    with tempfile.TemporaryDirectory(prefix="x2-vae-package-") as tmp:
        synthetic_cases(Path(tmp))
    if len(sys.argv) > 1:
        real_fixture_cases(Path(sys.argv[1]))
    print("package vae bundle fixtures: all passed")


if __name__ == "__main__":
    main()
