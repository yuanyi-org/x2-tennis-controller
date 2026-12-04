#!/usr/bin/env python3
"""Compatibility probe for the FROZEN, unchanged source legacy VAE descriptor.

This tool proves the corrected source-descriptor seam against the real read-only frozen export
(for example `config/rl_model/mixed.yaml` plus `mixed/tennis_001/{contract.json,motion.json}`):

* the source descriptor bytes are copied UNCHANGED (provenance), never rewritten;
* the selected member is found by `teacher_id`; its `contract_id` must equal the declared
  D5 `contract_identity`; the v3 root `contract_id` is the COHORT identity and must differ;
* the selected member's `contract.json`/`motion.json` hashes must equal the loaded source bytes;
* the source `encoder.onnx`/`decoder.onnx` hashes name the ORIGINAL legacy exports (legacy
  decoder output `actions`) and are validated structurally only — they are never compared with,
  or required to equal, the D5 runtime graphs (D5 decoder output `action`).

It assembles a scratch closure under `--work-dir` using the same `build_bundle` rules, with
PLACEHOLDER runtime graph bytes (marker strings) and either a supplied statistics artifact or a
synthetic probe.  It is a descriptor/identity compatibility check, not a production bundle: the
D5 runtime graphs still have to be supplied and hashed by the real packaging run, and the parent
supplies the frozen-model parity evidence.

Usage:
  python3 check_source_descriptor.py \
    --work-dir <NEW_PRIVATE_DIR> \
    --source-descriptor /path/mixed.yaml \
    --member-contract /path/mixed/tennis_001/contract.json \
    --member-motion /path/mixed/tennis_001/motion.json \
    --vae-identity <root model_id> --contract-identity <member contract_id> \
    [--bootstrap-member tennis_001] [--stats-json PATH] [--descriptor-name descriptor.json]

The printed `loader_command` loads the produced closure with the compiled C++ closure suite
(`diffusion_bundle_tests <fixture_root> <scratch_dir> <closure_dir>`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_bundle  # noqa: E402

PLACEHOLDER_RUNTIME_BYTES = {
    "denoiser_onnx": b"PLACEHOLDER-D5-DENOISER-BYTES-NOT-A-PRODUCTION-GRAPH",
    "encoder_onnx": b"PLACEHOLDER-D5-BOOTSTRAP-ENCODER-BYTES-NOT-A-PRODUCTION-GRAPH",
    "decoder_onnx": b"PLACEHOLDER-D5-DECODER-BYTES-NOT-A-PRODUCTION-GRAPH",
}
FROZEN_BASE_REVISION_X2 = "eee71d8093b43898feb5f0417c1a932d3d765178"
FROZEN_REFERENCE_REVISION_MJLAB = "f237f30c19704d9b7799cdf0752cfdb1a119ffe7"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _synthetic_statistics() -> bytes:
    artifact = {
        "state_mean": [0.0] * 135,
        "state_std": [1.0] * 135,
        "latent_mean": [0.0] * 32,
        "latent_std": [1.0] * 32,
    }
    return (json.dumps(artifact, separators=(",", ":")) + "\n").encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--source-descriptor", required=True, type=Path,
                        help="frozen legacy VAE descriptor (copied unchanged)")
    parser.add_argument("--member-contract", required=True, type=Path)
    parser.add_argument("--member-motion", required=True, type=Path)
    parser.add_argument("--bootstrap-member", default="tennis_001")
    parser.add_argument("--vae-identity", required=True, help="VAE student/cohort model_id")
    parser.add_argument("--contract-identity", required=True,
                        help="selected member action/frame contract id")
    parser.add_argument("--projection-identity", default="source_descriptor_compat_projection")
    parser.add_argument("--model-identity", default="source_descriptor_compat")
    parser.add_argument("--source-revision-x2", default=FROZEN_BASE_REVISION_X2)
    parser.add_argument("--source-revision-mjlab", default=FROZEN_REFERENCE_REVISION_MJLAB)
    parser.add_argument("--stats-json", type=Path, default=None,
                        help="real statistics artifact; defaults to a synthetic probe")
    parser.add_argument("--out-name", default="source_descriptor_compat")
    parser.add_argument("--descriptor-name", default="descriptor.json")
    args = parser.parse_args(argv)

    for value in (args.source_descriptor, args.member_contract, args.member_motion):
        if not Path(value).is_file():
            print(f"check_source_descriptor: missing source {value}", file=sys.stderr)
            return 1
    closure = Path(args.work_dir) / args.out_name
    if closure.exists() and any(closure.iterdir()):
        print(f"check_source_descriptor: output directory {closure} is not empty", file=sys.stderr)
        return 1

    try:
        source_descriptor_bytes = Path(args.source_descriptor).read_bytes()
        member_contract_bytes = Path(args.member_contract).read_bytes()
        member_motion_bytes = Path(args.member_motion).read_bytes()
        stats_bytes = (Path(args.stats_json).read_bytes() if args.stats_json is not None
                       else _synthetic_statistics())
        closure.mkdir(parents=True, exist_ok=True)
        files = {
            "denoiser_onnx": PLACEHOLDER_RUNTIME_BYTES["denoiser_onnx"],
            "encoder_onnx": PLACEHOLDER_RUNTIME_BYTES["encoder_onnx"],
            "decoder_onnx": PLACEHOLDER_RUNTIME_BYTES["decoder_onnx"],
            "stats_json": stats_bytes,
            "motion_json": member_motion_bytes,
            "vae_contract_json": member_contract_bytes,
            "vae_descriptor_json": source_descriptor_bytes,
        }
        for key, name in build_bundle.ASSET_NAMES.items():
            (closure / name).write_bytes(files[key])
        descriptor, _asset_bytes = build_bundle.build_descriptor(
            {key: closure / name for key, name in build_bundle.ASSET_NAMES.items()},
            {
                "contract_identity": args.contract_identity,
                "vae_identity": args.vae_identity,
                "projection_identity": args.projection_identity,
                "model_identity": args.model_identity,
                "source_revision_x2": args.source_revision_x2,
                "source_revision_mjlab": args.source_revision_mjlab,
            },
            ort_version="1.23.2",
            bootstrap_member=args.bootstrap_member,
        )
        (closure / args.descriptor_name).write_bytes(
            (json.dumps(descriptor, separators=(",", ":")) + "\n").encode("utf-8")
        )
    except (build_bundle.BundleBuildError, OSError, json.JSONDecodeError) as exc:
        print(f"check_source_descriptor: {exc}", file=sys.stderr)
        return 1

    source = json.loads(source_descriptor_bytes)
    selected = [
        member for member in source.get("members", [])
        if member.get("teacher_id") == args.bootstrap_member
    ]
    descriptor = json.loads((closure / args.descriptor_name).read_text(encoding="utf-8"))
    report = {
        "closure": str(closure.resolve()),
        "loader_command": f"diffusion_bundle_tests <fixture_root> <scratch_dir> {closure.resolve()}",
        "source_descriptor": str(Path(args.source_descriptor).resolve()),
        "source_descriptor_sha256": _sha256(source_descriptor_bytes),
        "source_descriptor_version": source.get("version"),
        "source_root_contract_id": source.get("contract_id"),
        "source_model_id": source.get("model_id"),
        "source_legacy_graph_hashes": {
            "encoder.onnx": source.get("files", {}).get("encoder.onnx", {}).get("sha256"),
            "decoder.onnx": source.get("files", {}).get("decoder.onnx", {}).get("sha256"),
        },
        "selected_member_matches": len(selected),
        "selected_member_contract_id": selected[0].get("contract_id") if len(selected) == 1 else None,
        "member_contract_sha256": _sha256(member_contract_bytes),
        "member_motion_sha256": _sha256(member_motion_bytes),
        "runtime_graph_bytes": "placeholder marker bytes (compatibility probe, not the D5 graphs)",
        "statistics_artifact": ("supplied" if args.stats_json is not None else
                                "synthetic probe (not production statistics)"),
        "descriptor_asset_hashes": {
            key: value["sha256"] for key, value in descriptor["assets"].items()
        },
    }
    (closure / "compat_report.json").write_bytes(
        json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
