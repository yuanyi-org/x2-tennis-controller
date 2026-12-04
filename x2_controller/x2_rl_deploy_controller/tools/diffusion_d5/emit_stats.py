#!/usr/bin/env python3
"""Convert the frozen statistics-only projection bundle into the bounded stats artifact.

The bundle loader and the numerics parser read a small plain-JSON artifact with the four
statistics arrays (`state_mean`, `state_std`, `latent_mean`, `latent_std`) and an OPTIONAL
`statistics_sha256`.  That digest is the SOURCE statistics identity recorded by the training
pipeline; it is not a self-hash of this JSON.  The closure separately hashes the JSON bytes it
actually consumes, so the two identities stay distinct.

The source arrays are written with their original float64 precision: the artifact must not
silently round them to float32.  Means only have to be finite; standard deviations must be finite
and at least 1e-6.  Any persisted legacy projection matrix is checked for identity and never
applied.  The tool writes into a NEW private output directory and never modifies the model store.

Usage:
  python3 emit_stats.py --projection PATH/projection.npz --out NEW_DIR [--overwrite]

Reduced state layouts (D5 lane adapter):
  The D5 controller lane is compiled for the 135-channel hybrid state, so its stats artifact
  must be 135 values wide on both state arrays.  A model trained on a reduced state layout
  carries fewer channels, and the six channel positions the model does not own keep a filler.
  Declare the source layout with `--source-slices` (or `--source-report`, the export gate's
  REPORT.json) and the tool places every source channel at its lane position:

  python3 emit_stats.py --projection PATH/projection.npz --out NEW_DIR \
      --source-report PATH/REPORT.json

The filler is never read by the model.  Every channel the model owns keeps its own value.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

STATE_DIM = 135
LATENT_DIM = 32
STD_FLOOR = 1.0e-6
EXPECTED_KEYS = ("state_mean", "state_std", "latent_mean", "latent_std")

# The controller lane's own state layout (``diffusion_types.h``: kStateDim == 135).
LANE_STATE_FIELDS: tuple[tuple[str, int], ...] = (
    ("root_position", 3),
    ("root_rot6d", 6),
    ("root_linear_velocity", 3),
    ("root_angular_velocity", 3),
    ("body_positions", 60),
    ("body_linear_velocities", 60),
)
LANE_STATE_DIM = sum(width for _, width in LANE_STATE_FIELDS)
LANE_FILL_MEAN = 0.0
LANE_FILL_STD = 1.0


def _lane_spans() -> dict[str, tuple[int, int]]:
    spans: dict[str, tuple[int, int]] = {}
    start = 0
    for name, width in LANE_STATE_FIELDS:
        spans[name] = (start, start + width)
        start += width
    if start != LANE_STATE_DIM:
        raise StatsError("the lane state layout does not cover its own width")
    return spans


def parse_source_slices(text: str) -> dict[str, tuple[int, int]]:
    """Parse ``name:start:stop[,name:start:stop...]`` into an ordered field layout."""
    spans: dict[str, tuple[int, int]] = {}
    for item in str(text).split(","):
        parts = item.strip().split(":")
        if len(parts) != 3 or not parts[0]:
            raise StatsError(f"source slice {item!r} must be name:start:stop")
        name = parts[0].strip()
        try:
            start, stop = int(parts[1]), int(parts[2])
        except ValueError as exc:
            raise StatsError(f"source slice {item!r} has a non-integer bound") from exc
        if name in spans:
            raise StatsError(f"source slice {name!r} is declared twice")
        if start < 0 or stop <= start:
            raise StatsError(f"source slice {name!r} is not a positive range")
        spans[name] = (start, stop)
    if not spans:
        raise StatsError("the source layout is empty")
    return spans


def source_slices_from_report(path: Path) -> dict[str, tuple[int, int]]:
    """Read ``contract.state_field_slices`` from the D5 export gate's REPORT.json."""
    try:
        payload = json.loads(Path(path).read_text())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise StatsError(f"cannot read the export gate report: {exc}") from exc
    if not isinstance(payload, dict):
        raise StatsError("the export gate report must be a JSON object")
    declared = (payload.get("contract") or {}).get("state_field_slices")
    if not isinstance(declared, dict) or not declared:
        raise StatsError("the export gate report declares no contract.state_field_slices")
    text = ",".join(f"{name}:{int(span[0])}:{int(span[1])}" for name, span in declared.items())
    return parse_source_slices(text)


def check_source_layout(source: dict[str, tuple[int, int]], width: int) -> None:
    """Require the source fields to tile [0, width) exactly."""
    covered = 0
    cursor = 0
    for name, (start, stop) in sorted(source.items(), key=lambda item: item[1][0]):
        if start != cursor:
            raise StatsError(
                f"source layout is not contiguous at {name!r}: expected start {cursor}, got {start}"
            )
        cursor = stop
        covered += stop - start
    if cursor != width or covered != width:
        raise StatsError(f"source layout covers {cursor} channels but the arrays hold {width}")


def place_in_lane(
    state_mean: np.ndarray, state_std: np.ndarray, source: dict[str, tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Place reduced-layout state statistics at their lane positions."""
    check_source_layout(source, int(state_mean.size))
    lane = _lane_spans()
    lane_mean = np.full(LANE_STATE_DIM, LANE_FILL_MEAN, dtype=np.float64)
    lane_std = np.full(LANE_STATE_DIM, LANE_FILL_STD, dtype=np.float64)
    for name, (start, stop) in source.items():
        if name not in lane:
            raise StatsError(f"the controller lane has no {name!r} channel group")
        lane_start, lane_stop = lane[name]
        if (lane_stop - lane_start) != (stop - start):
            raise StatsError(
                f"state field {name!r} has width {stop - start} but the lane's {name!r} "
                f"width is {lane_stop - lane_start}"
            )
        lane_mean[lane_start:lane_stop] = state_mean[start:stop]
        lane_std[lane_start:lane_stop] = state_std[start:stop]
    dropped = [name for name in lane if name not in source]
    return lane_mean, lane_std, dropped


class StatsError(RuntimeError):
    """The frozen projection bundle does not provide the statistics-only arrays."""


def _identity_matrix(array: np.ndarray, name: str) -> None:
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise StatsError(f"legacy field {name} is not a square matrix")
    if not np.array_equal(array, np.eye(array.shape[0], dtype=array.dtype)):
        raise StatsError(
            f"legacy projection field {name} is not identity; the active contract is statistics-only"
        )


def _source_statistics_identity(data) -> str:
    """Return the recorded SOURCE statistics identity, or an empty string when absent."""

    if "metadata" not in data:
        return ""
    try:
        metadata = json.loads(str(np.asarray(data["metadata"]).item()))
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise StatsError(f"projection metadata is not valid JSON: {exc}") from exc
    if not isinstance(metadata, dict):
        raise StatsError("projection metadata must be an object")
    value = metadata.get("statistics_sha256", "")
    if value in ("", None):
        return ""
    text = str(value)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise StatsError("metadata statistics_sha256 is not a lowercase SHA256 digest")
    return text


def load_statistics(
    projection_path: Path, source_slices: dict[str, tuple[int, int]] | None = None
) -> tuple[dict[str, list[float]], str, dict[str, object]]:
    try:
        with np.load(projection_path, allow_pickle=False) as data:
            values = {
                key: np.asarray(data[key], dtype=np.float64).reshape(-1)
                for key in EXPECTED_KEYS
            }
            for name in ("matrix", "pseudoinverse"):
                if name in data:
                    _identity_matrix(np.asarray(data[name]), name)
            source_identity = _source_statistics_identity(data)
    except (OSError, KeyError, ValueError) as exc:
        raise StatsError(f"cannot read the statistics-only projection bundle: {exc}") from exc

    declared_state = int(values["state_mean"].size)
    lane_report: dict[str, object] = {
        "required": False,
        "source_state_dim": declared_state,
        "lane_state_dim": STATE_DIM,
        "dropped_lane_state_fields": [],
        "fill_mean": LANE_FILL_MEAN,
        "fill_std": LANE_FILL_STD,
        "lane_adapter": "gather_scatter_v1",
    }
    if source_slices is None:
        if declared_state != STATE_DIM:
            raise StatsError(
                f"state arrays hold {declared_state} channels but the controller lane needs "
                f"{STATE_DIM}; declare the source layout with --source-slices or --source-report"
            )
    else:
        lane_mean, lane_std, dropped = place_in_lane(
            values["state_mean"], values["state_std"], source_slices
        )
        values["state_mean"] = lane_mean
        values["state_std"] = lane_std
        lane_report = {
            "required": True,
            "source_state_dim": declared_state,
            "lane_state_dim": STATE_DIM,
            "source_slices": {name: [start, stop] for name, (start, stop) in source_slices.items()},
            "dropped_lane_state_fields": dropped,
            "dropped_lane_state_channels": [
                channel for name in dropped for channel in range(*_lane_spans()[name])
            ],
            "fill_mean": LANE_FILL_MEAN,
            "fill_std": LANE_FILL_STD,
            "lane_adapter": "gather_scatter_v1",
        }

    sizes = {"state_mean": STATE_DIM, "state_std": STATE_DIM,
             "latent_mean": LATENT_DIM, "latent_std": LATENT_DIM}
    result: dict[str, list[float]] = {}
    for key, size in sizes.items():
        if values[key].size != size:
            raise StatsError(f"{key} must have {size} values, got {values[key].size}")
        if not np.isfinite(values[key]).all():
            raise StatsError(f"{key} contains non-finite values")
        if key.endswith("_std") and not (values[key] >= STD_FLOOR).all():
            raise StatsError(f"{key} contains a standard deviation below the frozen 1e-6 floor")
        # Original float64 precision is preserved; every value is a finite Python float.
        result[key] = [float(value) for value in values[key]]
    return result, source_identity, lane_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--projection", required=True, type=Path,
                        help="frozen statistics-only projection.npz")
    parser.add_argument("--out", required=True, type=Path, help="NEW private output directory")
    parser.add_argument("--source-slices", default=None,
                        help="source state layout as name:start:stop[,name:start:stop...] "
                             "when the source is not the 135-channel lane layout")
    parser.add_argument("--source-report", default=None, type=Path,
                        help="read the source layout from the D5 export gate REPORT.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if args.source_slices is not None and args.source_report is not None:
        print("emit_stats: give either --source-slices or --source-report, not both",
              file=sys.stderr)
        return 1
    if not args.projection.is_file():
        print(f"emit_stats: projection bundle is missing: {args.projection}", file=sys.stderr)
        return 1
    output = Path(args.out)
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        print(f"emit_stats: output directory {output} is not empty", file=sys.stderr)
        return 1
    try:
        if args.source_report is not None:
            source_slices = source_slices_from_report(args.source_report)
        elif args.source_slices is not None:
            source_slices = parse_source_slices(args.source_slices)
        else:
            source_slices = None
        statistics, source_identity, lane_report = load_statistics(
            args.projection, source_slices
        )
        artifact: dict[str, object] = {
            "state_mean": statistics["state_mean"],
            "state_std": statistics["state_std"],
            "latent_mean": statistics["latent_mean"],
            "latent_std": statistics["latent_std"],
        }
        if source_identity:
            artifact["statistics_sha256"] = source_identity
        output.mkdir(parents=True, exist_ok=True)
        target = output / "stats.json"
        payload = json.dumps(artifact, separators=(",", ":")).encode("utf-8") + b"\n"
        target.write_bytes(payload)
    except (StatsError, OSError) as exc:
        print(f"emit_stats: {exc}", file=sys.stderr)
        return 1

    report = {
        "output": str(target.resolve()),
        "asset_sha256": hashlib.sha256(payload).hexdigest(),
        "statistics_sha256": source_identity,
        "statistics_sha256_semantics": "source statistics identity (not a self-hash of this JSON)",
        "projection_sha256": hashlib.sha256(args.projection.read_bytes()).hexdigest(),
        "state_dim": len(statistics["state_mean"]),
        "latent_dim": len(statistics["latent_mean"]),
        "std_floor": STD_FLOOR,
        "dtype": "float64_source_precision",
        "lane_adapter": lane_report,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
