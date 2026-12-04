#!/usr/bin/env python3
"""Generate synthetic bootstrap-encoder graphs of a requested reference width.

The graphs are stand-ins, not VAE encoders: each one is a single zero-weight `MatMul` from
float32 `reference[1,width]` to float32 `latent[1,32]`.  It loads and runs, and it declares the
reference width the caller asks for, which is the only property these files exist to test: the
D5 loader binds the encoder graph's declared width to the loaded VAE contract's `reference_dim`,
so a test needs graphs at more than one width.  No weight is trained and no output is meaningful.

The ONNX bytes are written with the standard library only: a minimal ModelProto is encoded
directly (protobuf wire format), so the package needs no `onnx` module and the bytes are
reproducible from this file alone.

Usage:
  python3 make_encoder_fixture.py <output_dir> [--widths 68,130]

Writes <output_dir>/synthetic_encoder_<width>.onnx for every requested width.
"""

from __future__ import annotations

import argparse
from pathlib import Path

LATENT_DIM = 32
IR_VERSION = 8
OPSET_VERSION = 13
PRODUCER = "x2-d5-encoder-width-fixture"

# Protobuf wire types used below.
VARINT = 0
LEN = 2


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _int_field(field: int, value: int) -> bytes:
    return _key(field, VARINT) + _varint(value)


def _bytes_field(field: int, value: bytes) -> bytes:
    return _key(field, LEN) + _varint(len(value)) + value


def _string_field(field: int, value: str) -> bytes:
    return _bytes_field(field, value.encode())


def _dimension(value: int) -> bytes:
    """TensorShapeProto.Dimension with an explicit dim_value."""
    return _int_field(1, value)


def _shape(dims: list[int]) -> bytes:
    """TensorShapeProto: repeated Dimension dim = 1."""
    return b"".join(_bytes_field(1, _dimension(dim)) for dim in dims)


def _tensor_type(elem_type: int, dims: list[int]) -> bytes:
    """TypeProto.Tensor: elem_type = 1, shape = 2."""
    return _int_field(1, elem_type) + _bytes_field(2, _shape(dims))


def _value_info(name: str, dims: list[int]) -> bytes:
    """ValueInfoProto: name = 1, type = 2 (TypeProto.tensor_type = 1)."""
    return _string_field(1, name) + _bytes_field(2, _bytes_field(1, _tensor_type(1, dims)))


def _initializer(name: str, dims: list[int]) -> bytes:
    """TensorProto: dims = 1, data_type = 2, name = 8, raw_data = 9."""
    zeros = b"\x00" * 4 * _product(dims)
    return (b"".join(_int_field(1, dim) for dim in dims) + _int_field(2, 1) +
            _string_field(8, name) + _bytes_field(9, zeros))


def _product(values: list[int]) -> int:
    total = 1
    for value in values:
        total *= value
    return total


def _node(name: str, op_type: str, inputs: list[str], outputs: list[str]) -> bytes:
    """NodeProto: input = 1, output = 2, name = 3, op_type = 4."""
    encoded = b"".join(_string_field(1, name) for name in inputs)
    encoded += b"".join(_string_field(2, name) for name in outputs)
    encoded += _string_field(3, name)
    encoded += _string_field(4, op_type)
    return encoded


def _graph(reference_dim: int) -> bytes:
    """GraphProto: node = 1, name = 2, initializer = 5, input = 11, output = 12."""
    encoded = _bytes_field(1, _node("encoder", "MatMul", ["reference", "weight"], ["latent"]))
    encoded += _string_field(2, f"encoder_width_{reference_dim}")
    encoded += _bytes_field(5, _initializer("weight", [reference_dim, LATENT_DIM]))
    encoded += _bytes_field(11, _value_info("reference", [1, reference_dim]))
    encoded += _bytes_field(12, _value_info("latent", [1, LATENT_DIM]))
    return encoded


def encoder_model(reference_dim: int) -> bytes:
    """One complete ModelProto declaring `reference[1,reference_dim]` -> `latent[1,32]`."""
    if reference_dim <= 0:
        raise ValueError("reference width must be positive")
    model = _int_field(1, IR_VERSION)
    model += _string_field(2, PRODUCER)
    model += _bytes_field(7, _graph(reference_dim))
    # OperatorSetIdProto: domain omitted (the default domain), version = 2.
    model += _bytes_field(8, _int_field(2, OPSET_VERSION))
    return model


def _parse_widths(text: str) -> list[int]:
    widths = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        width = int(item)
        if width <= 0:
            raise ValueError(f"width must be positive: {item}")
        widths.append(width)
    if not widths:
        raise ValueError("at least one width is required")
    return widths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--widths", default="68,130", help="comma-separated reference widths")
    args = parser.parse_args(argv)
    try:
        widths = _parse_widths(args.widths)
    except ValueError as error:
        parser.error(str(error))
        return 2
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for width in widths:
        path = args.output_dir / f"synthetic_encoder_{width}.onnx"
        payload = encoder_model(width)
        path.write_bytes(payload)
        print(f"make_encoder_fixture: wrote {path} ({len(payload)} bytes, reference[1,{width}])")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
