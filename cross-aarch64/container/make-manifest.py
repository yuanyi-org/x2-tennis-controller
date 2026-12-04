#!/usr/bin/env python3
"""make-manifest.py — generate the release bundle manifest.

Pure stdlib: parses no YAML, contacts no network, calls no ROS tooling.
Inputs arrive via environment or --key=value pairs; file hashes are computed
locally. Used by package.sh (runs on the host, or inside the builder for
container-side facts merged from build-facts.txt).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=os.environ.get("X2_REPO_DIR", None))
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def parse_env_int(name, default):
    v = os.environ.get(name, "")
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--policy-onnx", default="")
    ap.add_argument("--included-policy", action="append", default=[],
                    help="ROLE:NAME=PATH; roles are named, legacy-standing, legacy-tracking")
    ap.add_argument("--aimdk-msgs-dir", default="")
    ap.add_argument("--build-facts", default="")
    ap.add_argument("--model-json", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--hardware", action="store_true")
    ap.add_argument("--contract", default="tracking")
    args = ap.parse_args()

    manifest = {
        "release_id": args.release_id,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_arch": os.environ.get("TARGET_ARCH", "arm64"),
        "target_os": os.environ.get("TARGET_OS", "ubuntu"),
        "target_os_version": os.environ.get("TARGET_OS_VERSION", "22.04"),
        "ros_distro": os.environ.get("ROS_DISTRO", "humble"),
        "onnxruntime_version": os.environ.get("ONNXRUNTIME_VERSION", "1.23.2"),
        "onnxruntime_sha256": os.environ.get("ONNXRUNTIME_SHA256", ""),
        "image_name": os.environ.get("IMAGE_NAME", "x2-cross-aarch64"),
        "image_tag": os.environ.get("IMAGE_TAG", "x2-cross-aarch64:latest"),
        "base_image": os.environ.get("BASE_IMAGE", "ubuntu:22.04"),
        "base_image_digest": os.environ.get("BASE_IMAGE_DIGEST", ""),
        "smoke_only": bool(args.smoke),
        "hardware_ready": bool(args.hardware),
        "adapter_contract": args.contract,
        "simulator_only_paths": [],
    }

    # Repo provenance (dirty-tree awareness).
    repo = os.environ.get("X2_REPO_DIR", "")
    if repo:
        manifest["repo_dir"] = repo
        manifest["git_commit"] = git(["git", "-C", repo, "rev-parse", "HEAD"])
        manifest["git_branch"] = git(["git", "-C", repo, "rev-parse", "--abbrev-ref", "HEAD"])
        status = git(["git", "-C", repo, "status", "--porcelain"])
        manifest["git_clean"] = (status == "")
        if status:
            manifest["git_diff_sha256"] = hashlib.sha256(status.encode()).hexdigest()
            manifest["git_changed_paths"] = status.splitlines()

    # Hashes of the exact inputs that went into this bundle.
    if args.config and os.path.exists(args.config):
        manifest["config_sha256"] = sha256(args.config)
        manifest["config_path"] = args.config
    if args.policy_onnx and os.path.exists(args.policy_onnx):
        manifest["policy_sha256"] = sha256(args.policy_onnx)
        manifest["policy_path"] = args.policy_onnx
    included = []
    for item in args.included_policy:
        if "=" not in item:
            print("make-manifest: --included-policy must be ROLE:NAME=PATH", file=sys.stderr)
            return 2
        selection, path = item.split("=", 1)
        explicit_role = ":" in selection
        if explicit_role:
            role, name = selection.split(":", 1)
        else:
            # Compatibility for callers predating explicit roles. Omit the field so the
            # verifier can intentionally apply its documented old-manifest policy.
            role, name = None, selection
        if (role is not None and role not in ("named", "legacy-standing", "legacy-tracking")) or not name or not os.path.isfile(path):
            print("make-manifest: invalid included policy: %s" % item, file=sys.stderr)
            return 2
        entry = {"name": name,
                 "path": os.path.relpath(path, os.path.dirname(args.out)),
                 "sha256": sha256(path)}
        if role is not None:
            entry["role"] = role
        sidecar = os.path.splitext(path)[0] + ".yaml"
        # A version-2 VAE bundle is selected by its descriptor (<name>.yaml), which is then its
        # own stem plus .yaml. Recording a file as its own sidecar would be meaningless; the
        # descriptor already hashes the whole bundle closure.
        if os.path.isfile(sidecar) and os.path.realpath(sidecar) != os.path.realpath(path):
            entry["sidecar_path"] = os.path.relpath(sidecar, os.path.dirname(args.out))
            entry["sidecar_sha256"] = sha256(sidecar)
        included.append(entry)
    if included:
        manifest["included_policies"] = included
    if args.aimdk_msgs_dir and os.path.isdir(args.aimdk_msgs_dir):
        msgs = []
        for root, _dirs, files in os.walk(args.aimdk_msgs_dir):
            for fn in files:
                if fn.endswith(".msg") or fn.endswith(".srv"):
                    msgs.append(os.path.join(root, fn))
        msgs.sort()
        h = hashlib.sha256()
        for m in msgs:
            rel = os.path.relpath(m, args.aimdk_msgs_dir)
            with open(m, "rb") as f:
                h.update(rel.encode())
                h.update(f.read())
        manifest["aimdk_msgs_dir"] = args.aimdk_msgs_dir
        manifest["aimdk_msgs_count"] = len(msgs)
        manifest["aimdk_msgs_sha256"] = h.hexdigest()

    # Model metadata from the ONNX verifier (host-side json) if provided.
    if args.model_json and os.path.exists(args.model_json):
        try:
            with open(args.model_json) as f:
                manifest["model_check"] = json.load(f)
        except (OSError, json.JSONDecodeError):
            manifest["model_check"] = {"pass": False, "error": "unreadable model json"}

    # Container-side toolchain facts.
    if args.build_facts and os.path.exists(args.build_facts):
        facts = {}
        for line in open(args.build_facts):
            line = line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                facts[k] = v
        manifest["build_facts"] = facts

    with open(args.out, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    print("manifest written: %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
