#!/usr/bin/env python3
"""Resolve and copy explicit named policy assets for package.sh.

This helper deliberately owns only filesystem containment and the small deployment-sidecar
boundary. The C++ catalog/loader remains the authority for YAML schema and ONNX contracts.

The VAE and diffusion bundle closures used to live here. Those policy lanes were removed from
the controller, so this helper now packages a single-ONNX policy with its optional sidecar and
refuses anything else.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys

# The store-selection parse uses the same YAML engine the builder image already relies on
# (see validate-config.py). This is deliberately ONLY path selection: the C++ catalog/loader
# remains the sole authority for sidecar schema and ONNX contracts. Fail closed rather than
# silently selecting a different store than the C++ resolver would.

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
ROLE_VALUES = {"named", "legacy-standing", "legacy-tracking"}


def fail(message):
    print("package-policy-assets: " + message, file=sys.stderr)
    raise SystemExit(1)


def contained(root, candidate, label):
    try:
        resolved = Path(candidate).resolve(strict=True)
    except OSError as exc:
        fail("cannot resolve %s: %s" % (label, exc))
    if not resolved.is_file():
        fail("%s is not a regular file: %s" % (label, resolved))
    try:
        resolved.relative_to(root)
    except ValueError:
        fail("%s escapes selected policy store: %s" % (label, resolved))
    return resolved


def config_store_directory(config):
    """Return the config's declared policy_store.directory, or None when unset.

    Mirrors the C++ ResolvePolicyStoreDirectory contract exactly: policy_store must be a
    mapping (a non-mapping is an error, not a fallback), an absent directory falls through
    to the caller's default, and directory must be a scalar string. Flow-style mappings and
    quoted '#' characters are handled by the YAML parser, so an unsupported or ambiguous
    form cannot silently select a different store than the C++ resolver.
    """
    try:
        import yaml
    except ImportError:
        fail("pyyaml unavailable; cannot resolve policy store safely")
    try:
        document = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        fail("cannot parse config for policy store: %s" % exc)
    if not isinstance(document, dict):
        return None
    if "policy_store" not in document:
        return None
    store = document["policy_store"]
    if not isinstance(store, dict):
        fail("policy_store must be a mapping")
    if "directory" not in store:
        return None
    directory = store["directory"]
    if not isinstance(directory, str) or not directory:
        fail("policy_store.directory must be a non-empty string")
    return directory


def policy_store(config, override, default):
    if override:
        source = Path(override)
    else:
        directory = config_store_directory(config)
        if directory is not None:
            source = Path(directory)
            if not source.is_absolute():
                source = Path(config).resolve().parent / source
        else:
            source = Path(default)
    try:
        resolved = source.resolve(strict=True)
    except OSError as exc:
        fail("cannot resolve policy store: %s" % exc)
    if not resolved.is_dir():
        fail("policy store is not a directory: %s" % resolved)
    return resolved


def sidecar_adapter(sidecar):
    if sidecar is None:
        return "tracking"
    # The C++ loader is authoritative for full sidecar schema; this reads only the adapter kind
    # to enforce the hardware vendor-exclusion gate. Use the same YAML engine so flow-style and
    # quoted values cannot be misread into bypassing the simulation-only rejection.
    try:
        import yaml
    except ImportError:
        fail("pyyaml unavailable; cannot resolve sidecar adapter safely")
    try:
        document = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        fail("cannot parse sidecar %s: %s" % (sidecar, exc))
    if document is None:
        return ""
    if not isinstance(document, dict):
        fail("sidecar must be a mapping: %s" % sidecar)
    adapter = document.get("adapter")
    if adapter is None:
        return ""
    if not isinstance(adapter, str):
        fail("sidecar adapter must be a string: %s" % sidecar)
    return adapter.strip()


def inspect(store, name, hardware):
    if not NAME_RE.fullmatch(name) or name.endswith(".onnx"):
        fail("invalid policy name: %s" % name)
    model_candidate = store / (name + ".onnx")
    # The VAE and diffusion lanes were removed from the controller.  A store entry that still
    # points at one of their bundles has no `.onnx`; name the reason rather than reporting a
    # missing model, so an old --include-policy selection is obvious in the release log.
    if not model_candidate.exists() and ((store / (name + ".yaml")).exists()
                                         or (store / name / "descriptor.json").exists()):
        fail("policy '%s' is not a single-ONNX policy: the VAE and diffusion bundle lanes were "
             "removed from the controller" % name)
    model = contained(store, model_candidate, "selected model")
    sidecar_candidate = store / (name + ".yaml")
    sidecar = contained(store, sidecar_candidate, "selected sidecar") if sidecar_candidate.exists() else None
    adapter = sidecar_adapter(sidecar)
    if adapter == "vendor_tracking" and hardware:
        fail("vendor/simulation-only policy cannot be included in a hardware bundle: %s" % name)
    if adapter and adapter not in ("tracking", "vendor_tracking"):
        fail("unsupported sidecar adapter for %s: %s" % (name, adapter))
    return {"name": name, "family": adapter or "tracking", "artifact": name + ".onnx",
            "model": str(model), "descriptor_sha256": "",
            "sidecar": str(sidecar) if sidecar else "", "adapter": adapter or "tracking"}


def copy_assets(details, destination):
    """Copy the selected policy so the C++ resolver finds it under the same name.

    The descriptor stem is preserved rather than a canonical target basename: an in-store
    symlink resolves details["model"] to its canonical target, while the C++ resolver selects
    by the requested stem, so the bundle must carry <name>.onnx / <name>.yaml or the shipped
    model would be undiscoverable.
    """
    destination.mkdir(parents=True, exist_ok=True)
    copies = [(Path(details["model"]), details["name"] + ".onnx")]
    if details["sidecar"]:
        copies.append((Path(details["sidecar"]), details["name"] + ".yaml"))
    claimed = set()
    for source, relative in copies:
        relative_path = Path(relative)
        if relative in claimed:
            fail("destination collision inside the selected bundle: %s" % relative)
        claimed.add(relative)
        if relative_path.is_absolute() or any(part == ".." for part in relative_path.parts):
            fail("refusing to copy outside the destination: %s" % relative)
        target = destination / relative_path
        if target.exists() or target.is_symlink():
            fail("destination collision for %s" % (relative_path.as_posix(),))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    resolve = sub.add_parser("resolve-store")
    resolve.add_argument("--config", required=True)
    resolve.add_argument("--default", required=True)
    resolve.add_argument("--override", default="")
    inspect_cmd = sub.add_parser("inspect")
    inspect_cmd.add_argument("--store", required=True)
    inspect_cmd.add_argument("--name", required=True)
    inspect_cmd.add_argument("--hardware", action="store_true")
    copy = sub.add_parser("copy")
    copy.add_argument("--store", required=True)
    copy.add_argument("--name", required=True)
    copy.add_argument("--dest", required=True)
    copy.add_argument("--hardware", action="store_true")
    args = ap.parse_args()

    if args.command == "resolve-store":
        print(policy_store(args.config, args.override, args.default))
        return 0
    store = Path(args.store).resolve(strict=True)
    details = inspect(store, args.name, args.hardware)
    if args.command == "inspect":
        print(json.dumps(details, sort_keys=True))
        return 0
    copy_assets(details, Path(args.dest))
    print(json.dumps(details, sort_keys=True))
    return 0


if __name__ == "__main__":
    main()
