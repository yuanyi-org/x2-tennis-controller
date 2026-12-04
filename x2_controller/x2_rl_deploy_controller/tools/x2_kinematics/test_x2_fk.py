#!/usr/bin/env python3
"""Pytest entry point for the X2 forward kinematics.

Runs without MuJoCo.  `verify_x2_fk.py --mjcf <path>` adds the comparison
against MuJoCo, which the generator already performs when it writes the table.
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from verify_x2_fk import (  # noqa: E402
    load_table,
    test_contract,
    test_cpp_fixture_shape,
    test_cpp_table_header_is_current,
    test_root_offset_is_not_applied,
    test_root_rotation_consistency,
    test_tracked_body_packing_shape,
    test_velocity_matches_finite_difference,
)

TABLE = HERE / "x2_body_table.json"


def _table() -> dict:
    return load_table(TABLE)


def test_contract_wrapper() -> None:
    test_contract(_table())


def test_root_offset_wrapper() -> None:
    test_root_offset_is_not_applied(_table())


def test_root_rotation_wrapper() -> None:
    test_root_rotation_consistency(_table())


def test_velocity_wrapper() -> None:
    test_velocity_matches_finite_difference(_table())


def test_tracked_shape_wrapper() -> None:
    test_tracked_body_packing_shape(_table())


def test_cpp_table_header_wrapper() -> None:
    test_cpp_table_header_is_current(_table())


def test_cpp_fixture_shape_wrapper() -> None:
    test_cpp_fixture_shape(_table())


if __name__ == "__main__":
    # Only this module's wrappers: the imported helpers each need the table.
    for name in sorted(globals()):
        if name.startswith("test_") and name.endswith("_wrapper"):
            globals()[name]()
            print(f"PASS  {name[:-8]}")
