#!/usr/bin/env python3
"""Export one `x2-d5-guidance-reference-v1` world-state table from an original tracking NPZ.

The reference table carries the full world state the guided diffusion path fixes at reference
frames `f+16` and `f+30`.  The existing VAE motion table (`q`/`dq`/`anchor_quat_wxyz`) cannot
supply the root displacement or the body velocities, so the table is exported directly from the
ORIGINAL tracking NPZ through `world_motion.load_reference_frames` (the same body mapping and
pelvis-root consistency rules the numeric oracle uses).

Association is exact, never inferred from compatible dimensions:

* `--member-contract` must be the selected member's `contract.json`; its `teacher_id` is the
  reference `member_id`, its `provenance.sensor_anchor.tracked_bodies`/`tracked_body_indices` are
  the tracked-body order, and its `provenance.motion_sha256` must equal the SHA-256 of the NPZ;
* the member contract must declare the frozen 50 Hz control rate; the clip is read at that rate
  with no resampling;
* at least 17 frames are required (the minimum that can supply the near `f+16` keyframe).

The command never resamples, never invents root/body values and never overwrites an existing
output file unless `--overwrite` is given.

Usage:
  python3 export_guidance_reference.py \
    --motion NPZ --member-contract PATH/contract.json --out NEW_DIR/reference.json \
    [--start-frame 0] [--frames N] [--overwrite] [--frozen-root DIR]...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import guidance_reference  # noqa: E402
import world_motion  # noqa: E402


class GuidanceExportError(RuntimeError):
    """The source motion or the selected member contract violates the reference contract."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_outside_frozen_roots(output: Path, frozen_roots: list[Path]) -> None:
    resolved = output.resolve()
    for root in frozen_roots:
        root_resolved = root.resolve()
        if resolved == root_resolved or root_resolved in resolved.parents:
            raise GuidanceExportError(
                f"output {resolved} is inside frozen root {root_resolved}; "
                "the tool must never write into a frozen source or model store"
            )


def build_reference(motion_path: Path, member_contract: Path, *, start_frame: int,
                    frames: int | None) -> dict:
    """Read the source motion and build the validated reference document.

    The original exact member contract bytes are embedded as `member_contract_json` so the loader
    can bind a non-bootstrap cohort member to its source descriptor digest.
    """
    if start_frame < 0:
        raise GuidanceExportError("--start-frame must be non-negative")
    if frames is not None and frames <= 0:
        raise GuidanceExportError("--frames must be a positive integer when given")
    if not member_contract.is_file():
        raise GuidanceExportError(f"member contract is missing: {member_contract}")
    contract_bytes = member_contract.read_bytes()
    try:
        contract_text = contract_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GuidanceExportError(f"member contract is not UTF-8: {exc}") from exc
    binding = guidance_reference.binding_from_contract(json.loads(contract_text))
    if not motion_path.is_file():
        raise GuidanceExportError(f"source motion is missing: {motion_path}")
    actual = _sha256(motion_path)
    if actual != binding.source_motion_sha256:
        raise GuidanceExportError(
            "source motion sha256 does not match provenance.motion_sha256 "
            f"({actual} != {binding.source_motion_sha256})"
        )
    states = world_motion.load_reference_frames(
        motion_path,
        tracked_body_indices=binding.body_indices,
        start_frame=start_frame,
        frame_count=frames,
    )
    count = int(states["root_position"].shape[0])
    if count < guidance_reference.MIN_FRAMES:
        raise GuidanceExportError(
            f"reference must have at least {guidance_reference.MIN_FRAMES} frames, got {count}"
        )
    frame_documents = [
        {key: states[key][index].tolist() for key in world_motion.STATE_KEYS}
        for index in range(count)
    ]
    document = guidance_reference.build_document(
        member_id=binding.member_id,
        source_motion_sha256=binding.source_motion_sha256,
        body_names=binding.body_names,
        frames=frame_documents,
        member_contract_json=contract_text,
    )
    if document["member_contract_json"].encode("utf-8") != contract_bytes:
        raise GuidanceExportError("member contract bytes are not reproducible from the embedded text")
    guidance_reference.validate_document(
        document,
        member_id=binding.member_id,
        source_motion_sha256=binding.source_motion_sha256,
        body_names=binding.body_names,
    )
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--motion", required=True, type=Path, help="original tracking NPZ")
    parser.add_argument("--member-contract", required=True, type=Path,
                        help="selected member contract.json (binding authority)")
    parser.add_argument("--out", required=True, type=Path, help="NEW reference JSON path")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frames", type=int, default=None, help="frame count (default: to the end)")
    parser.add_argument("--frozen-root", action="append", default=[], type=Path,
                        help="refuse to write inside this read-only source root (repeatable)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    output = Path(args.out)
    try:
        _assert_outside_frozen_roots(output, list(args.frozen_root))
        if output.exists() and not args.overwrite:
            raise GuidanceExportError(f"output {output} exists; use --overwrite or a new path")
        document = build_reference(Path(args.motion), Path(args.member_contract),
                                   start_frame=args.start_frame, frames=args.frames)
        payload = json.dumps(document, separators=(",", ":"), sort_keys=False).encode("utf-8") + b"\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(payload)
    except (GuidanceExportError, world_motion.WorldMotionError,
            guidance_reference.GuidanceReferenceError, OSError) as exc:
        print(f"export_guidance_reference: {exc}", file=sys.stderr)
        return 1

    report = {
        "output": str(output.resolve()),
        "member_id": document["member_id"],
        "source_motion_sha256": document["source_motion_sha256"],
        "start_frame": int(args.start_frame),
        "frames": len(document["frames"]),
        "control_hz": document["control_hz"],
        "body_count": len(document["body_names"]),
        "sha256": _sha256(output),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
