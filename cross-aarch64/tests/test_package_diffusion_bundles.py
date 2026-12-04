#!/usr/bin/env python3
"""No-Docker regression tests for D5 diffusion-bundle packaging.

A D5 bundle is a DIRECTORY: `<store>/<name>/descriptor.json` plus the seven declared assets and
the optional ordered guidance-reference tables. This suite pins the packaging closure the C++
loader consumes (`LoadDiffusionBundleClosure`): every declared byte is shipped at the path the
loader resolves, byte for byte, and an incomplete, altered, aliasing or escaping closure is
refused before Docker. The C++ catalog/loader remains the schema authority; this helper only has
to ship exactly the bytes that loader validated.

Usage: test_package_diffusion_bundles.py [real-fixture-store]
  With a fixture store argument (a directory that already holds `<name>/descriptor.json` and its
  closure) the same assertions run against real assets instead of the synthetic placeholders.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "cross-aarch64/container/package_policy_assets.py"
ASSET_KEYS = ("denoiser_onnx", "encoder_onnx", "decoder_onnx", "stats_json",
              "motion_json", "vae_contract_json", "vae_descriptor_json")
ASSET_FILES = {
    "denoiser_onnx": "denoiser.onnx",
    "encoder_onnx": "encoder.onnx",
    "decoder_onnx": "decoder.onnx",
    "stats_json": "stats.json",
    "motion_json": "motion.json",
    "vae_contract_json": "vae_contract.json",
    "vae_descriptor_json": "vae_descriptor.json",
}


def run(*args, ok=True):
    result = subprocess.run(args, text=True, capture_output=True)
    if ok and result.returncode:
        raise AssertionError("failed %r\nstdout=%s\nstderr=%s" % (args, result.stdout, result.stderr))
    if not ok and result.returncode == 0:
        raise AssertionError("unexpected success %r\nstdout=%s" % (args, result.stdout))
    return result


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect(store, name, ok=True):
    return run(sys.executable, str(ASSETS), "inspect", "--store", str(store), "--name", name,
               "--hardware", ok=ok)


def copy(store, name, dest, ok=True):
    return run(sys.executable, str(ASSETS), "copy", "--store", str(store), "--name", name,
               "--dest", str(dest), "--hardware", ok=ok)


def bundle_payloads():
    """Synthetic but distinct byte blobs, one per declared asset key."""
    return {
        "denoiser_onnx": b"synthetic-denoiser-graph",
        "encoder_onnx": b"synthetic-bootstrap-encoder",
        "decoder_onnx": b"synthetic-deployment-decoder",
        "stats_json": json.dumps({"state_mean": [0.0], "state_std": [1.0]}).encode(),
        "motion_json": json.dumps({"frames": 2, "fps": 50}).encode(),
        "vae_contract_json": json.dumps({"model_id": "a" * 64, "contract_id": "b" * 64}).encode(),
        "vae_descriptor_json": json.dumps({"version": 2, "format": "mjlab-vae-tracking",
                                           "family": "vae_tracking"}).encode(),
    }


def write_bundle(store, name, *, payloads=None, asset_paths=None, references=None,
                 descriptor_overrides=None):
    """Write one synthetic D5 bundle directory and return its descriptor document."""
    payloads = dict(bundle_payloads()) if payloads is None else dict(payloads)
    asset_paths = dict(ASSET_FILES) if asset_paths is None else dict(asset_paths)
    directory = store / name
    directory.mkdir(parents=True, exist_ok=True)
    for key in asset_paths:
        target = directory / asset_paths[key]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payloads[key])
    document = {
        "family": "diffusion_tracking",
        "schema_version": 1,
        "simulation_only": True,
        "assets": {key: {"path": asset_paths[key], "sha256": sha256(directory / asset_paths[key])}
                   for key in asset_paths},
    }
    reference_entries = []
    for reference in references or []:
        target = directory / reference["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(reference["bytes"])
        reference_entries.append({
            "id": reference["id"],
            "member_id": reference.get("member_id", "tennis_001"),
            "path": reference["path"],
            "sha256": sha256(target),
        })
    if references is not None:
        document["guidance_references"] = reference_entries
    if descriptor_overrides:
        document.update(descriptor_overrides)
    (directory / "descriptor.json").write_bytes(json.dumps(document, indent=2).encode())
    return document


def rewrite_descriptor(store, name, document):
    """Replace a bundle's descriptor in place, as a mutated source store would arrive."""
    (store / name / "descriptor.json").write_bytes(json.dumps(document, indent=2).encode())


def closure(details):
    return ([(entry["key"], entry["relative_path"], entry["sha256"])
             for entry in details["bundle"]["assets"]],
            [(entry["id"], entry["member_id"], entry["relative_path"], entry["sha256"])
             for entry in details["bundle"]["references"]])


def assert_closure_copied(store, name, dest):
    """Every declared file must land at its declared path in the destination store, byte for byte."""
    details = json.loads(inspect(store, name).stdout)
    assert details["family"] == "diffusion_tracking"
    assert details["artifact"] == name + "/descriptor.json"
    assert details["descriptor_sha256"] == sha256(store / name / "descriptor.json")
    assert (dest / name / "descriptor.json").read_bytes() == \
        (store / name / "descriptor.json").read_bytes()
    assert [entry["key"] for entry in details["bundle"]["assets"]] == list(ASSET_KEYS)
    for entry in details["bundle"]["assets"]:
        packaged = dest / entry["relative_path"]
        assert packaged.read_bytes() == Path(entry["source"]).read_bytes(), entry["key"]
        assert sha256(packaged) == entry["sha256"], entry["key"]
    for entry in details["bundle"]["references"]:
        packaged = dest / entry["relative_path"]
        assert packaged.read_bytes() == Path(entry["source"]).read_bytes(), entry["id"]
        assert sha256(packaged) == entry["sha256"], entry["id"]
    return details


def companion_policies(store):
    """A legacy PPO policy and a v2 VAE bundle share the store with the D5 bundle.

    Selection for each family must stay exactly what the C++ catalog resolves: the D5 branch is
    additive and never shadows a `.onnx` or `.yaml` candidate that carries its own identity.
    """
    (store / "gravity.onnx").write_bytes(b"ppo-gravity")
    (store / "gravity.yaml").write_text("schema_version: 1\nadapter: tracking\n", encoding="utf-8")
    vae = store / "vae-twin"
    vae.mkdir(parents=True, exist_ok=True)
    files = {
        "contract.json": json.dumps({"model_id": "c" * 64, "contract_id": "d" * 64}).encode(),
        "decoder.onnx": b"vae-decoder",
        "encoder.onnx": b"vae-encoder",
        "motion.json": json.dumps({"frames": 2, "fps": 50}).encode(),
        "parity.json": json.dumps({"fixture": {"model_id": "c" * 64, "contract_id": "d" * 64}}).encode(),
    }
    for key, payload in files.items():
        (vae / key).write_bytes(payload)
    descriptor = {
        "version": 2, "format": "mjlab-vae-tracking", "family": "vae_tracking",
        "policy_id": "vae-twin", "model_id": "c" * 64, "contract_id": "d" * 64,
        "files": {key: {"path": "vae-twin/" + key, "sha256": sha256(vae / key)} for key in files},
    }
    (store / "vae-twin.yaml").write_text(json.dumps(descriptor, indent=2), encoding="utf-8")


def synthetic_cases(root):
    store = root / "store"
    store.mkdir()
    companion_policies(store)
    write_bundle(store, "d5-synthetic")

    # --- a well-formed bundle resolves, copies and re-resolves identically ----------------
    legacy = json.loads(inspect(store, "gravity").stdout)
    assert legacy["family"] == "tracking" and legacy["artifact"] == "gravity.onnx"
    twin = json.loads(inspect(store, "vae-twin").stdout)
    assert twin["family"] == "vae_tracking" and twin["artifact"] == "vae-twin.yaml"
    dest = root / "release rl_model"
    copy(store, "gravity", dest)
    copy(store, "vae-twin", dest)
    copy(store, "d5-synthetic", dest)
    details = assert_closure_copied(store, "d5-synthetic", dest)
    # The closure only: no stray file from the source directory may ride along.
    copied = sorted(path.relative_to(dest).as_posix() for path in dest.rglob("*") if path.is_file())
    assert copied == sorted(
        ["gravity.onnx", "gravity.yaml", "vae-twin.yaml"]
        + ["vae-twin/" + key for key in
           ("contract.json", "decoder.onnx", "encoder.onnx", "motion.json", "parity.json")]
        + ["d5-synthetic/descriptor.json"]
        + [entry["relative_path"] for entry in details["bundle"]["assets"]]), copied
    # Packaging is byte-preserving: the packaged store resolves to the identical closure.
    packaged = json.loads(inspect(dest, "d5-synthetic").stdout)
    assert closure(packaged) == closure(details)
    assert packaged["descriptor_sha256"] == details["descriptor_sha256"]
    # A second copy into the same store is a collision, never a silent overwrite.
    assert "destination collision" in copy(store, "d5-synthetic", dest, ok=False).stderr

    # --- guidance references are part of the closure --------------------------------------
    write_bundle(store, "d5-guided", references=[
        {"id": "serve_l", "member_id": "tennis_001", "path": "references/serve_l.json",
         "bytes": b'{"member_id": "tennis_001"}'},
        {"id": "serve_r", "member_id": "tennis_000", "path": "references/serve_r.json",
         "bytes": b'{"member_id": "tennis_000"}'},
    ])
    guided = json.loads(inspect(store, "d5-guided").stdout)
    assert [entry["id"] for entry in guided["bundle"]["references"]] == ["serve_l", "serve_r"]
    assert [entry["relative_path"] for entry in guided["bundle"]["references"]] == [
        "d5-guided/references/serve_l.json", "d5-guided/references/serve_r.json"]
    copy(store, "d5-guided", dest)
    for reference in guided["bundle"]["references"]:
        assert (dest / reference["relative_path"]).read_bytes() == \
            (store / "d5-guided" / reference["relative_path"].split("/", 1)[1]).read_bytes()

    # --- the frozen `simulation_only` field never authorizes anything on its own ----------
    # A vendor simulation-only sidecar is refused for --hardware; a D5 closure is not, because
    # the controller (not the descriptor) authorizes the launch from the config declaration.
    (store / "vendor.onnx").write_bytes(b"vendor")
    (store / "vendor.yaml").write_text(
        "schema_version: 1\nadapter: vendor_tracking\nsimulation_only: true\n"
        "vendor_config: vendor.motion.yaml\n", encoding="utf-8")
    assert "cannot be included in a hardware bundle" in inspect(store, "vendor", ok=False).stderr
    assert inspect(store, "d5-synthetic").returncode == 0

    # --- duplicate identity: a directory bundle beside a same-name PPO/VAE candidate -------
    (store / "d5-collide.onnx").write_bytes(b"ppo")
    write_bundle(store, "d5-collide")
    assert "duplicate policy identity" in inspect(store, "d5-collide", ok=False).stderr
    copy(store, "d5-collide", root / "collide dest", ok=False)
    (store / "d5-collide.onnx").unlink()
    (store / "d5-collide.yaml").write_text("version: 2\nformat: mjlab-vae-tracking\n"
                                           "family: vae_tracking\n", encoding="utf-8")
    assert "duplicate policy identity" in inspect(store, "d5-collide", ok=False).stderr

    # --- missing and altered assets --------------------------------------------------------
    write_bundle(store, "d5-absent")
    (store / "d5-absent/denoiser.onnx").unlink()
    assert "cannot resolve diffusion asset denoiser_onnx" in inspect(store, "d5-absent", ok=False).stderr
    write_bundle(store, "d5-altered")
    (store / "d5-altered/decoder.onnx").write_bytes(b"substituted")
    assert "bytes do not match the declared hash" in inspect(store, "d5-altered", ok=False).stderr
    write_bundle(store, "d5-ref-absent", references=[
        {"id": "serve_l", "path": "references/serve_l.json", "bytes": b"{}"}])
    (store / "d5-ref-absent/references/serve_l.json").unlink()
    assert "cannot resolve guidance reference serve_l" in \
        inspect(store, "d5-ref-absent", ok=False).stderr
    write_bundle(store, "d5-ref-altered", references=[
        {"id": "serve_l", "path": "references/serve_l.json", "bytes": b"{}"}])
    (store / "d5-ref-altered/references/serve_l.json").write_bytes(b"altered")
    assert "guidance reference serve_l bytes do not match" in \
        inspect(store, "d5-ref-altered", ok=False).stderr

    # --- path escapes, aliasing and duplicate sources --------------------------------------
    outside = root / "outside.onnx"
    outside.write_bytes(b"outside")
    write_bundle(store, "d5-escape-parent",
                 asset_paths={**ASSET_FILES, "denoiser_onnx": "../outside.onnx"})
    assert "escapes the bundle directory" in inspect(store, "d5-escape-parent", ok=False).stderr
    write_bundle(store, "d5-escape-absolute",
                 asset_paths={**ASSET_FILES, "denoiser_onnx": str(outside)})
    assert "must be relative to the bundle directory" in \
        inspect(store, "d5-escape-absolute", ok=False).stderr
    write_bundle(store, "d5-escape-symlink")
    (store / "d5-escape-symlink/motion.json").unlink()
    (store / "d5-escape-symlink/motion.json").symlink_to(outside)
    document = json.loads((store / "d5-escape-symlink/descriptor.json").read_text())
    document["assets"]["motion_json"]["sha256"] = sha256(outside)
    rewrite_descriptor(store, "d5-escape-symlink", document)
    assert "escapes selected policy store" in inspect(store, "d5-escape-symlink", ok=False).stderr
    write_bundle(store, "d5-alias-descriptor",
                 asset_paths={**ASSET_FILES, "stats_json": "descriptor.json"})
    assert "aliases the bundle descriptor" in inspect(store, "d5-alias-descriptor", ok=False).stderr
    write_bundle(store, "d5-duplicate-source",
                 asset_paths={**ASSET_FILES, "decoder_onnx": ASSET_FILES["encoder_onnx"]})
    assert "declares the same source twice" in \
        inspect(store, "d5-duplicate-source", ok=False).stderr
    write_bundle(store, "d5-ref-alias-descriptor", references=[
        {"id": "serve_l", "path": "descriptor.json", "bytes": b"{}"}])
    assert "aliases the bundle descriptor" in inspect(store, "d5-ref-alias-descriptor", ok=False).stderr

    # --- descriptor closure shape ----------------------------------------------------------
    write_bundle(store, "d5-extra-key",
                 descriptor_overrides={"assets": None})
    document = json.loads((store / "d5-extra-key/descriptor.json").read_text())
    document["assets"] = {key: {"path": ASSET_FILES[key],
                                "sha256": sha256(store / "d5-extra-key" / ASSET_FILES[key])}
                          for key in ASSET_KEYS}
    document["assets"]["teacher_onnx"] = document["assets"]["encoder_onnx"]
    rewrite_descriptor(store, "d5-extra-key", document)
    assert "unsupported asset" in inspect(store, "d5-extra-key", ok=False).stderr
    write_bundle(store, "d5-short")
    document = json.loads((store / "d5-short/descriptor.json").read_text())
    document["assets"].pop("stats_json")
    rewrite_descriptor(store, "d5-short", document)
    assert "incomplete diffusion closure" in inspect(store, "d5-short", ok=False).stderr
    write_bundle(store, "d5-extra-field")
    document = json.loads((store / "d5-extra-field/descriptor.json").read_text())
    document["assets"]["encoder_onnx"]["dtype"] = "float32"
    rewrite_descriptor(store, "d5-extra-field", document)
    assert "unsupported field" in inspect(store, "d5-extra-field", ok=False).stderr
    write_bundle(store, "d5-no-assets",
                 descriptor_overrides={"assets": "not-a-mapping"})
    assert "assets must be a mapping" in inspect(store, "d5-no-assets", ok=False).stderr
    write_bundle(store, "d5-ref-not-list",
                 descriptor_overrides={"guidance_references": "serve_l"})
    assert "guidance_references must be an array" in inspect(store, "d5-ref-not-list", ok=False).stderr
    write_bundle(store, "d5-ref-duplicate-id", references=[
        {"id": "serve_l", "path": "references/serve_l.json", "bytes": b"{}"},
        {"id": "serve_l", "path": "references/other.json", "bytes": b"{}"}])
    assert "id duplicates" in inspect(store, "d5-ref-duplicate-id", ok=False).stderr
    write_bundle(store, "d5-ref-duplicate-path", references=[
        {"id": "serve_l", "path": "references/serve_l.json", "bytes": b"{}"},
        {"id": "serve_r", "path": "references/serve_l.json", "bytes": b"{}"}])
    assert "path duplicates" in inspect(store, "d5-ref-duplicate-path", ok=False).stderr
    write_bundle(store, "d5-ref-bad-id", references=[
        {"id": "..", "path": "references/serve_l.json", "bytes": b"{}"}])
    assert "plain file-name id" in inspect(store, "d5-ref-bad-id", ok=False).stderr

    # --- a directory that is not a D5 bundle keeps the legacy resolution -------------------
    plain = store / "plain-dir"
    plain.mkdir()
    (plain / "notes.txt").write_text("not a bundle", encoding="utf-8")
    assert "cannot resolve selected model" in inspect(store, "plain-dir", ok=False).stderr
    (store / "plain-dir.onnx").write_bytes(b"ppo-plain")
    assert json.loads(inspect(store, "plain-dir").stdout)["family"] == "tracking"


def real_fixture_cases(fixture, name):
    """Byte-exact packaging of one real handed-off D5 bundle, outside the repository."""
    store = fixture.resolve(strict=True)
    assert (store / name / "descriptor.json").is_file(), store
    with tempfile.TemporaryDirectory(prefix="x2-d5-fixture-") as tmp:
        dest = Path(tmp) / "config/rl_model"
        pre = json.loads(inspect(store, name).stdout)
        assert pre["family"] == "diffusion_tracking"
        copy(store, name, dest)
        post = assert_closure_copied(store, name, dest)
        assert closure(post) == closure(pre)
        assert post["descriptor_sha256"] == pre["descriptor_sha256"]
    print("package diffusion real-fixture packaging: all passed")


def main():
    with tempfile.TemporaryDirectory(prefix="x2-d5-package-") as tmp:
        synthetic_cases(Path(tmp))
    if len(sys.argv) > 2:
        real_fixture_cases(Path(sys.argv[1]), sys.argv[2])
    print("package diffusion bundle fixtures: all passed")


if __name__ == "__main__":
    main()
