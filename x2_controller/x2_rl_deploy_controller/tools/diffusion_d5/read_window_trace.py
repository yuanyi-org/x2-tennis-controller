#!/usr/bin/env python3
"""Read the D5 per-cycle window trace (`X2_DEBUG`, `cycle_trace_records`).

The controller writes one fixed-size, little-endian binary record per owned controller cycle
while `X2_DEBUG` is set.  This file is the single source of truth for the byte layout; the
writer in `src/diffusion_window_trace.cc` and the reader here must agree.

Header (64 bytes, little-endian):

    offset 0   uint32  magic            = 0x44355754 ("D5WT")
    offset 4   uint32  version          = 1
    offset 8   uint32  record_bytes     = 8 + 7*4 + (1 + 7 + 41*167 + 32 + 99 + 31)*4 = 28104
    offset 12  uint32  window_rows      = 41
    offset 16  uint32  state_dim        = 135
    offset 20  uint32  latent_dim       = 32
    offset 24  uint32  conditioning_dim = 99
    offset 28  uint32  action_dim       = 31
    offset 32            .. 63          zero padding

Each record is `record_bytes` long and repeats with no padding (little-endian):

    offset 0      int64   control_tick        control tick of the cycle
    offset 8      int32   step_sequence       1-based record index in the file
    offset 12     int32   step_status         DiffusionStatus enum (ACTION = 0, WAITING_FOR_PLAN = 1, ..)
    offset 16     int32   selected_window_row window row the scheduler executed, -1 when none
    offset 20     int32   chosen_row          plan-relative row it came from, -1 when none
    offset 24     int32   plan_source_tick    source tick of the accepted plan, 0 when none
    offset 28     int32   plan_frame0         guidance frame index of the accepted plan's row 0
    offset 32     int32   flags               bit 0 accepted plan, bit 1 chained, bit 2 frozen origin
    offset 36     float32 clamp_ratio         configured plan-chaining blend ratio
    offset 40     float32 rebase[7]           accepted plan's frame: pos x,y,z, yaw, vel x,y,z
    offset 68     float32 window[41][167]     row-major token window; per row, state [0..134]
                                              then latent [0..134 + 32]; this is the accepted
                                              plan's packed token window, in the frame above
    offset 27456  float32 decoder_latent[32]  raw latent handed to the decoder call
    offset 27584  float32 conditioning[99]    conditioning handed to the decoder call
    offset 27980  float32 decoder_action[31]  exactly what the decode callable returned
    end           28104

The decoder action is the raw return of the callable, before any downstream scaling or clamping.
On a cycle that did not reach a successful decode (for example `waiting_for_plan`), the status is
set and the window, rebase, decoder and action floats are zero.  The writer stops after a 512 MiB
byte ceiling, so the file may be shorter than `cycle_trace_records` would imply.

Usage:
    python3 read_window_trace.py PATH [--dump-index N | --dump-tick T]

`--dump-index N` dumps the 0-based record N; `--dump-tick T` dumps the record whose control tick
is T.  A dump prints the 41 window rows, each row as the 135-D state block and the 32-D latent.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

MAGIC = 0x44355754
VERSION = 2
# Version 1 files exist and stay readable: they end after `decoder_action`.
VERSIONS = (1, 2)
HEADER_BYTES = 64
REBASE_FIELDS = 7
SCALAR_INT32_FIELDS = 7
HAS_SEMANTICS_FLAG = 8

STATUS_NAMES = [
    "ACTION",
    "WAITING_FOR_PLAN",
    "BOOTSTRAP_REQUIRED",
    "AWAITING_EXECUTION_ACK",
    "PLAN_NOT_YET_VALID",
    "PLAN_EXHAUSTED",
    "SOURCE_TOO_OLD",
    "SOURCE_IN_FUTURE",
    "INVALID_PLAN",
    "PLANNER_FAILURE",
    "DECODE_FAILURE",
    "INVALID_INPUT",
    "RESET",
    "RELEASED",
    "SHUTDOWN",
]

FLAG_BITS = (("accepted_plan", 1), ("chained", 2), ("frozen_origin", 4), ("has_semantics", 8))


def record_bytes(window_rows: int, state_dim: int, latent_dim: int, conditioning_dim: int,
                 action_dim: int, version: int = VERSION) -> int:
    """Record length in bytes, derived from the header dimensions exactly as the writer does."""
    token_dim = state_dim + latent_dim
    base = (8
            + SCALAR_INT32_FIELDS * 4
            + (1 + REBASE_FIELDS + window_rows * token_dim + latent_dim + conditioning_dim
               + action_dim) * 4)
    if version >= 2:
        base += 8 + 2 * window_rows + window_rows * token_dim * 4
    return base


def read_header(handle):
    """Parse the 64-byte header and return a dict of its fields."""
    raw = handle.read(HEADER_BYTES)
    if len(raw) != HEADER_BYTES:
        raise ValueError(f"file is shorter than the {HEADER_BYTES}-byte header")
    magic, version, declared = struct.unpack_from("<III", raw, 0)
    window_rows, state_dim, latent_dim, conditioning_dim, action_dim = struct.unpack_from(
        "<IIIII", raw, 12)
    if magic != MAGIC:
        raise ValueError(f"bad magic 0x{magic:08x}, expected 0x{MAGIC:08x}")
    if version not in VERSIONS:
        raise ValueError(f"unsupported version {version}, expected one of {VERSIONS}")
    computed = record_bytes(window_rows, state_dim, latent_dim, conditioning_dim, action_dim,
                            version)
    if declared != computed:
        raise ValueError(
            f"header record_bytes {declared} disagrees with the dimensions ({computed})")
    return {
        "magic": magic,
        "version": version,
        "record_bytes": declared,
        "window_rows": window_rows,
        "state_dim": state_dim,
        "latent_dim": latent_dim,
        "conditioning_dim": conditioning_dim,
        "action_dim": action_dim,
        "token_dim": state_dim + latent_dim,
    }


def iter_records(handle, size):
    """Yield (index, bytes) for every whole record after the header."""
    index = 0
    while True:
        chunk = handle.read(size)
        if len(chunk) != size:
            return
        yield index, chunk
        index += 1


def parse_record(chunk, header):
    """Parse one record chunk into a dict of scalars and the window/latent slices."""
    state_dim = header["state_dim"]
    latent_dim = header["latent_dim"]
    token_dim = header["token_dim"]
    rows = header["window_rows"]

    control_tick, = struct.unpack_from("<q", chunk, 0)
    sequence, status, selected_row, chosen_row, plan_source_tick, plan_frame0, flags = (
        struct.unpack_from("<7i", chunk, 8))
    clamp_ratio, = struct.unpack_from("<f", chunk, 36)
    rebase = struct.unpack_from(f"<{REBASE_FIELDS}f", chunk, 40)

    window_offset = 68
    window = struct.unpack_from(f"<{rows * token_dim}f", chunk, window_offset)
    latent_offset = window_offset + rows * token_dim * 4
    decoder_latent = struct.unpack_from(f"<{latent_dim}f", chunk, latent_offset)
    conditioning_offset = latent_offset + latent_dim * 4
    decoder_conditioning = struct.unpack_from(
        f"<{header['conditioning_dim']}f", chunk, conditioning_offset)
    action_offset = conditioning_offset + header["conditioning_dim"] * 4
    decoder_action = struct.unpack_from(f"<{header['action_dim']}f", chunk, action_offset)

    # Version 2 adds, after the action block: the record's wall clock, one clean-mask byte per
    # row for the state half and one for the latent half, then the request's initial noise.
    t_wall = None
    state_clean = latent_clean = None
    initial_noise = None
    if header["version"] >= 2 and len(chunk) >= action_offset + header["action_dim"] * 4 + 8:
        tail = action_offset + header["action_dim"] * 4
        wall_bits, = struct.unpack_from("<Q", chunk, tail)
        t_wall = struct.unpack("<d", struct.pack("<Q", wall_bits))[0]
        mask_offset = tail + 8
        state_clean = struct.unpack_from(f"<{rows}B", chunk, mask_offset)
        latent_clean = struct.unpack_from(f"<{rows}B", chunk, mask_offset + rows)
        noise_offset = mask_offset + 2 * rows
        initial_noise = struct.unpack_from(f"<{rows * token_dim}f", chunk, noise_offset)

    max_window = max((abs(value) for value in window), default=0.0)
    max_action = max((abs(value) for value in decoder_action), default=0.0)
    return {
        "control_tick": control_tick,
        "step_sequence": sequence,
        "step_status": status,
        "selected_window_row": selected_row,
        "chosen_row": chosen_row,
        "plan_source_tick": plan_source_tick,
        "plan_frame0": plan_frame0,
        "flags": flags,
        "clamp_ratio": clamp_ratio,
        "rebase": rebase,
        "window": window,
        "decoder_latent": decoder_latent,
        "decoder_conditioning": decoder_conditioning,
        "decoder_action": decoder_action,
        "t_wall": t_wall,
        "state_clean": state_clean,
        "latent_clean": latent_clean,
        "initial_noise": initial_noise,
        "max_window": max_window,
        "max_action": max_action,
        "state_dim": state_dim,
        "latent_dim": latent_dim,
        "token_dim": token_dim,
        "rows": rows,
    }


def status_name(value):
    if 0 <= value < len(STATUS_NAMES):
        return STATUS_NAMES[value]
    return f"status_{value}"


def flag_names(flags):
    names = [name for name, bit in FLAG_BITS if flags & bit]
    return ",".join(names) if names else "-"


def print_header(header, path, file_bytes):
    print(f"file:            {path}")
    print(f"bytes:           {file_bytes} (header {HEADER_BYTES} + "
          f"{max(0, file_bytes - HEADER_BYTES)} record bytes)")
    print(f"magic:           0x{header['magic']:08x}")
    print(f"version:         {header['version']}")
    print(f"record_bytes:    {header['record_bytes']}")
    print(f"window_rows:     {header['window_rows']}")
    print(f"state_dim:       {header['state_dim']}")
    print(f"latent_dim:      {header['latent_dim']}")
    print(f"conditioning_dim:{header['conditioning_dim']}")
    print(f"action_dim:      {header['action_dim']}")


def print_summary(records):
    print()
    print(f"{'idx':>4} {'tick':>10} {'status':<20} {'sel':>4} {'chosen':>6} "
          f"{'src_tick':>10} {'f0':>6} {'flags':<24} {'max|win|':>10} {'max|act|':>10}")
    for index, record in records:
        print(f"{index:>4} {record['control_tick']:>10} "
              f"{status_name(record['step_status']):<20} "
              f"{record['selected_window_row']:>4} {record['chosen_row']:>6} "
              f"{record['plan_source_tick']:>10} {record['plan_frame0']:>6} "
              f"{flag_names(record['flags']):<24} {record['max_window']:>10.4f} "
              f"{record['max_action']:>10.4f}")
    print(f"records: {len(records)}")


def dump_record(index, record):
    print()
    print(f"record {index}: tick={record['control_tick']} "
          f"status={status_name(record['step_status'])} "
          f"selected_window_row={record['selected_window_row']} "
          f"chosen_row={record['chosen_row']} plan_source_tick={record['plan_source_tick']} "
          f"plan_frame0={record['plan_frame0']} flags={record['flags']} "
          f"({flag_names(record['flags'])}) clamp_ratio={record['clamp_ratio']}")
    rebase = record["rebase"]
    print(f"rebase frame: pos=({rebase[0]:.4f}, {rebase[1]:.4f}, {rebase[2]:.4f}) "
          f"yaw={rebase[3]:.4f} vel=({rebase[4]:.4f}, {rebase[5]:.4f}, {rebase[6]:.4f})")
    print(f"decoder latent: {_first_values(record['decoder_latent'], 8)}")
    print(f"decoder conditioning: {_first_values(record['decoder_conditioning'], 8)}")
    print(f"decoder action: {_first_values(record['decoder_action'], 8)}")
    print(f"window ({record['rows']} rows x {record['token_dim']} "
          f"= {record['state_dim']} state + {record['latent_dim']} latent):")
    token_dim = record["token_dim"]
    state_dim = record["state_dim"]
    for row in range(record["rows"]):
        base = row * token_dim
        state = record["window"][base:base + state_dim]
        latent = record["window"][base + state_dim:base + token_dim]
        print(f"  row {row:>2} state[0:4]={_first_values(state, 4)} "
              f"state[15:19]={_values(state, 15, 19)} latent[0:4]={_first_values(latent, 4)}")


def _first_values(values, count):
    return _values(values, 0, count)


def _values(values, start, stop):
    return "[" + ", ".join(f"{value:.4f}" for value in values[start:stop]) + "]"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="the d5-window-<pid>-<timestamp>.bin file")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dump-index", type=int, default=None,
                       help="dump the 0-based record at this index")
    group.add_argument("--dump-tick", type=int, default=None,
                       help="dump the record whose control tick equals this value")
    args = parser.parse_args(argv)

    if not args.path.is_file():
        print(f"error: {args.path} is not a file", file=sys.stderr)
        return 1

    try:
        with args.path.open("rb") as handle:
            header = read_header(handle)
            records = [(index, parse_record(chunk, header))
                       for index, chunk in iter_records(handle, header["record_bytes"])]
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print_header(header, args.path, args.path.stat().st_size)
    print_summary(records)

    if args.dump_index is not None:
        if not 0 <= args.dump_index < len(records):
            print(f"error: record index {args.dump_index} is out of range "
                  f"(0..{len(records) - 1})", file=sys.stderr)
            return 1
        dump_record(*records[args.dump_index])
    elif args.dump_tick is not None:
        matches = [item for item in records if item[1]["control_tick"] == args.dump_tick]
        if not matches:
            print(f"error: no record has control tick {args.dump_tick}", file=sys.stderr)
            return 1
        for index, record in matches:
            dump_record(index, record)

    return 0


if __name__ == "__main__":
    sys.exit(main())
