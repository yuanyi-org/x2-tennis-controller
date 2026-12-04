#!/usr/bin/env python3
"""Attach per-member motion tables to a D5 diffusion bundle.

The history-injection start (`history_init: encode_reference`) encodes eight reference frames
through the bundle's own VAE encoder.  That needs, for the selected member, the motion table the
encoder was trained on: joint positions, joint velocities and the anchor quaternion per frame.

A version-3 VAE bundle already declares those tables.  Its `vae_descriptor.json` lists every member
with `files["motion.json"] = {path, sha256}`.  This tool copies each declared table into
`<bundle>/motions/<member_id>.json` and records `motion_path` + `motion_sha256` on the matching
`guidance_references[]` entry, so the bundle is self-contained and the controller can verify the
bytes it reads.

What it refuses, rather than repairs:
  * a source table whose sha256 differs from the declared digest;
  * a source table whose frame count differs from the bundle's own reference clip for that member;
  * a motion table that is not the 31-joint / 31-velocity / 4-quaternion mjlab-vae-motion schema;
  * a guidance reference whose member the VAE descriptor does not declare.

Usage:
  attach_member_motions.py BUNDLE_DIR [--source-root DIR] [--member ID ...] [--check]

  BUNDLE_DIR      a D5 bundle holding descriptor.json and vae_descriptor.json
  --source-root   directory the declared member paths are relative to
                  (default: BUNDLE_DIR, then BUNDLE_DIR/.., then the current directory)
  --check         verify and report only; write nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

JOINT_COUNT = 31
ANCHOR_QUATERNION = 4
EXPECTED_FORMAT = "mjlab-vae-motion"
REQUIRED_TABLE_KEYS = ("anchor_quat_wxyz", "dq", "format", "fps", "frames", "joint_order", "q", "version")


class AttachError(Exception):
    pass


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise AttachError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise AttachError(f"{path} is not valid JSON: {exc}") from exc


def resolve_source(declared: str, roots) -> Path | None:
    candidate = Path(declared)
    if candidate.is_absolute():
        return candidate if candidate.is_file() else None
    for root in roots:
        probe = root / candidate
        if probe.is_file():
            return probe
    return None


def check_table(table: object, member: str, frames_expected: int, path: Path) -> None:
    if not isinstance(table, dict):
        raise AttachError(f"{member}: {path} is not a JSON object")
    missing = [key for key in REQUIRED_TABLE_KEYS if key not in table]
    if missing:
        raise AttachError(f"{member}: motion table lacks {missing}")
    if table["format"] != EXPECTED_FORMAT:
        raise AttachError(f"{member}: format is {table['format']!r}, expected {EXPECTED_FORMAT!r}")
    frames = table["frames"]
    if not isinstance(frames, int):
        raise AttachError(f"{member}: frames is {type(frames).__name__}, expected an integer")
    if frames != frames_expected:
        raise AttachError(
            f"{member}: motion table has {frames} frames but the reference clip has "
            f"{frames_expected}; the encoder input would not align with the plan")
    for key, width in (("q", JOINT_COUNT), ("dq", JOINT_COUNT), ("anchor_quat_wxyz", ANCHOR_QUATERNION)):
        rows = table[key]
        if not isinstance(rows, list) or len(rows) != frames:
            raise AttachError(f"{member}: {key} holds {len(rows) if isinstance(rows, list) else '?'} rows, expected {frames}")
        widths = {len(row) for row in rows}
        if widths != {width}:
            raise AttachError(f"{member}: {key} rows have widths {sorted(widths)}, expected {width}")
    if len(table["joint_order"]) != JOINT_COUNT:
        raise AttachError(f"{member}: joint_order lists {len(table['joint_order'])} joints, expected {JOINT_COUNT}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path, help="D5 bundle directory")
    parser.add_argument("--source-root", type=Path, action="append", default=[],
                        help="root for the declared member paths (repeatable)")
    parser.add_argument("--member", action="append", default=[],
                        help="attach only this guidance reference id (repeatable; default all)")
    parser.add_argument("--check", action="store_true", help="verify and report only; write nothing")
    args = parser.parse_args(argv)

    bundle = args.bundle.resolve()
    descriptor_path = bundle / "descriptor.json"
    vae_descriptor_path = bundle / "vae_descriptor.json"
    if not descriptor_path.is_file() or not vae_descriptor_path.is_file():
        print(f"attach_member_motions: {bundle} is not a D5 bundle", file=sys.stderr)
        return 1

    roots = [root.resolve() for root in args.source_root] or [bundle, bundle.parent, Path.cwd()]

    descriptor = load_json(descriptor_path)
    references = descriptor.get("guidance_references")
    if not isinstance(references, list) or not references:
        raise AttachError("the descriptor declares no guidance references")
    members = {member["teacher_id"]: member for member in load_json(vae_descriptor_path).get("members", [])}

    selected = set(args.member)
    known = {reference["id"] for reference in references}
    unknown = sorted(selected - known)
    if unknown:
        raise AttachError(f"no such guidance reference: {', '.join(unknown)}")

    motions_dir = bundle / "motions"
    attached, already, unchanged = [], [], []
    for reference in references:
        member_id = reference["id"]
        if selected and member_id not in selected:
            continue
        if member_id not in members:
            raise AttachError(f"{member_id}: the VAE descriptor does not declare this member")
        declared = members[member_id]["files"].get("motion.json")
        if not declared:
            raise AttachError(f"{member_id}: the VAE descriptor declares no motion table")
        source = resolve_source(declared["path"], roots)
        if source is None:
            raise AttachError(
                f"{member_id}: declared motion table {declared['path']} not found under "
                + ", ".join(str(root) for root in roots))

        digest = sha256_file(source)
        if digest != declared["sha256"]:
            raise AttachError(
                f"{member_id}: {source} hashes to {digest[:16]}…, but the VAE descriptor declares "
                f"{declared['sha256'][:16]}…")

        clip_path = bundle / reference["path"]
        clip = load_json(clip_path)
        if not isinstance(clip, dict):
            raise AttachError(f"{member_id}: {clip_path} is not a JSON object")
        declared_frames = clip.get("frames")
        if isinstance(declared_frames, int):
            frames_expected = declared_frames
        elif isinstance(declared_frames, list):
            frames_expected = len(declared_frames)
        else:
            raise AttachError(f"{member_id}: {clip_path} declares no frame count or frame list")

        # Provenance: when the reference records the clip digest it was exported from, the member
        # contract must name the same clip, so the encoder input and the plan share one source.
        provenance = clip.get("source_motion_sha256")
        if provenance:
            contract_path = source.parent / "contract.json"
            if contract_path.is_file():
                contract = load_json(contract_path)
                contract_sha = (contract.get("provenance") or {}).get("motion_sha256") \
                    if isinstance(contract, dict) else None
                if contract_sha and contract_sha != provenance:
                    raise AttachError(
                        f"{member_id}: the reference was exported from clip {provenance[:16]}… but the "
                        f"member contract records {contract_sha[:16]}…")

        check_table(load_json(source), member_id, frames_expected, source)

        destination = motions_dir / f"{member_id}.json"
        reference["motion_path"] = f"motions/{member_id}.json"
        reference["motion_sha256"] = declared["sha256"]

        if destination.is_file() and sha256_file(destination) == declared["sha256"]:
            already.append(member_id)
            continue
        if args.check:
            attached.append(member_id)
            continue
        motions_dir.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_suffix(".json.tmp")
        tmp.write_bytes(source.read_bytes())
        os.chmod(tmp, 0o644)
        os.replace(tmp, destination)
        attached.append(member_id)

    if args.check:
        print(f"check: {len(attached)} table(s) would be attached, {len(already)} already present, "
              f"{len(unchanged)} untouched; nothing written")
        return 0

    if attached:
        descriptor_path.write_text(
            json.dumps(descriptor, separators=(",", ":"), sort_keys=False) + "\n", encoding="utf-8")
    print(f"attach_member_motions: {len(attached)} attached, {len(already)} already present, "
          f"{len(unchanged)} untouched in {bundle}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AttachError as exc:
        print(f"attach_member_motions: {exc}", file=sys.stderr)
        raise SystemExit(1)
