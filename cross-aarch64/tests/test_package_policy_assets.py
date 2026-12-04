#!/usr/bin/env python3
"""No-Docker regression tests for package source containment and manifest selection roles."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "cross-aarch64/container/package_policy_assets.py"
MANIFEST = ROOT / "cross-aarch64/container/make-manifest.py"
SELECTIONS = ROOT / "cross-aarch64/container/verify_manifest_policies.py"


def run(*args, ok=True):
    result = subprocess.run(args, text=True, capture_output=True)
    if ok and result.returncode:
        raise AssertionError("failed %r\nstdout=%s\nstderr=%s" % (args, result.stdout, result.stderr))
    if not ok and result.returncode == 0:
        raise AssertionError("unexpected success %r" % (args,))
    return result


def main():
    with tempfile.TemporaryDirectory(prefix="x2-package-fixture-") as tmp:
        root = Path(tmp)
        store = root / "store with spaces"
        store.mkdir()
        config = root / "hardware.yaml"
        config.write_text("policy_store:\n  directory: 'store with spaces'\n", encoding="utf-8")
        (store / "gravity.onnx").write_bytes(b"synthetic")
        (store / "gravity.yaml").write_text("schema_version: 1\nadapter: tracking\n", encoding="utf-8")
        outside = root / "outside.onnx"
        outside.write_bytes(b"outside")
        (store / "escape.onnx").symlink_to(outside)
        (store / "vendor.onnx").write_bytes(b"vendor")
        (store / "vendor.yaml").write_text(
            "schema_version: 1\nadapter: vendor_tracking\nsimulation_only: true\nvendor_config: vendor.motion.yaml\n",
            encoding="utf-8")

        resolved = run(sys.executable, str(ASSETS), "resolve-store", "--config", str(config),
                       "--default", str(root / "unused")).stdout.strip()
        assert resolved == str(store.resolve())
        details = json.loads(run(sys.executable, str(ASSETS), "inspect", "--store", resolved,
                                 "--name", "gravity", "--hardware").stdout)
        assert details["model"] == str((store / "gravity.onnx").resolve())
        dest = root / "bundle store"
        run(sys.executable, str(ASSETS), "copy", "--store", resolved, "--name", "gravity",
            "--dest", str(dest), "--hardware")
        assert (dest / "gravity.onnx").read_bytes() == b"synthetic"
        # Collision, escaping symlink, and vendor/simulation-only source all fail before a
        # package can reach Docker or copy a regularized escape into a bundle.
        run(sys.executable, str(ASSETS), "copy", "--store", resolved, "--name", "gravity",
            "--dest", str(dest), "--hardware", ok=False)
        run(sys.executable, str(ASSETS), "inspect", "--store", resolved, "--name", "escape",
            "--hardware", ok=False)
        run(sys.executable, str(ASSETS), "inspect", "--store", resolved, "--name", "vendor",
            "--hardware", ok=False)

        # In-store symlink selection: copying must preserve the SELECTED stem, not the
        # canonical target basename, or the shipped model becomes undiscoverable by name.
        (store / "canonical_v3.onnx").write_bytes(b"canonical-target")
        (store / "linked.onnx").symlink_to("canonical_v3.onnx")
        link_dest = root / "link bundle"
        run(sys.executable, str(ASSETS), "copy", "--store", resolved, "--name", "linked",
            "--dest", str(link_dest), "--hardware")
        assert (link_dest / "linked.onnx").read_bytes() == b"canonical-target"
        assert not (link_dest / "canonical_v3.onnx").exists()

        # Store selection must match the C++ resolver, not silently fall back to --default,
        # for flow-style mappings, quoted '#' characters, and a present-but-empty policy_store.
        alt = root / "alt store"
        alt.mkdir()
        (alt / "gravity.onnx").write_bytes(b"alt")
        hashed = root / "dir#1"
        hashed.mkdir()
        default_store = root / "defaulted"
        default_store.mkdir()

        flow = root / "flow.yaml"
        flow.write_text("policy_store: {directory: 'alt store'}\n", encoding="utf-8")
        assert run(sys.executable, str(ASSETS), "resolve-store", "--config", str(flow),
                   "--default", str(default_store)).stdout.strip() == str(alt.resolve())

        hashcfg = root / "hash.yaml"
        hashcfg.write_text('policy_store:\n  directory: "dir#1"\n', encoding="utf-8")
        assert run(sys.executable, str(ASSETS), "resolve-store", "--config", str(hashcfg),
                   "--default", str(default_store)).stdout.strip() == str(hashed.resolve())

        # policy_store present without directory falls through to the caller default,
        # exactly as the C++ resolver falls through to its sibling ../rl_model default.
        no_dir = root / "nodir.yaml"
        no_dir.write_text("policy_store:\n  something_else: 1\n", encoding="utf-8")
        assert run(sys.executable, str(ASSETS), "resolve-store", "--config", str(no_dir),
                   "--default", str(default_store)).stdout.strip() == str(default_store.resolve())

        # A non-mapping policy_store is an explicit error, not a silent default (matches C++).
        non_map = root / "nonmap.yaml"
        non_map.write_text("policy_store: hello\n", encoding="utf-8")
        run(sys.executable, str(ASSETS), "resolve-store", "--config", str(non_map),
            "--default", str(default_store), ok=False)

        manifest = root / "manifest.json"
        run(sys.executable, str(MANIFEST), "--release-id", "fixture", "--out", str(manifest),
            "--included-policy", "legacy-standing:standing=" + str(dest / "gravity.onnx"),
            "--included-policy", "named:standing=" + str(dest / "gravity.onnx"),
            "--included-policy", "named:legacy-tracking=" + str(dest / "gravity.onnx"))
        entries = json.loads(manifest.read_text())["included_policies"]
        assert [entry["role"] for entry in entries] == ["legacy-standing", "named", "named"]
        assert run(sys.executable, str(SELECTIONS), str(manifest)).stdout.splitlines() == [
            "standing", "legacy-tracking"
        ]
        malformed = root / "malformed.json"
        malformed.write_text("{not-json", encoding="utf-8")
        run(sys.executable, str(SELECTIONS), str(malformed), ok=False)
        missing_schema = root / "missing-schema.json"
        missing_schema.write_text("{}", encoding="utf-8")
        run(sys.executable, str(SELECTIONS), str(missing_schema), ok=False)
        legacy_generated = root / "legacy-generated.json"
        run(sys.executable, str(MANIFEST), "--release-id", "old", "--out", str(legacy_generated),
            "--included-policy", "gravity=" + str(dest / "gravity.onnx"))
        assert run(sys.executable, str(SELECTIONS), str(legacy_generated)).stdout.splitlines() == ["gravity"]
        legacy = root / "legacy.json"
        legacy.write_text(json.dumps({"included_policies": [
            {"name": "standing", "path": "config/rl_model/old.onnx"},
            {"name": "gravity", "path": "config/rl_model/gravity.onnx"}
        ]}), encoding="utf-8")
        assert run(sys.executable, str(SELECTIONS), str(legacy)).stdout.splitlines() == ["gravity"]
    print("package asset/manifest fixtures: all passed")


if __name__ == "__main__":
    main()
