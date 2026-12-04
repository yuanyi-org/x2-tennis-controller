#!/usr/bin/env python3
"""Shared layout for the `x2-d5-numeric-fixture-v1` file the C++ numerical harness consumes.

This module has no model, torch or ONNX dependency: it builds the deterministic world-state
probe and validates/nests the fixture document, so the fixture layout is exercised by a cheap
test as well as by the real oracle emitter.

The single source of truth for the layout is the parent schema note
(`orchestration/SCHEMA-NOTES.md`) and the numerics harness reader:
`input.state_mean[135] state_std[135] latent_mean[32] latent_std[32] alpha_bar[1001]
world_states[9] raw_latents[8][32] conditioning[99] initial_noise[41][167]
selected_plan_row action_scale[31] action_offset[31]`;
`expected.hybrid_states[9][135] normalized_tokens[41][167] clean_mask{state_clean[41]
latent_clean[41]} step_ids[20][41][2] x0_hat[20][41][167] samples[20][41][167]
raw_latent_plan[33][32] selected_action[31] physical_target[31]`.
`samples[j]` is the PRE-JUMP denoiser input of jump `j`.  All numerical arrays are plain nested
lists, never `{shape, values}` wrappers.
"""

from __future__ import annotations

import math

FIXTURE_SCHEMA_VERSION = "x2-d5-numeric-fixture-v1"

# The flow (Euler x0) fixture: the same window and inputs as v1, but `input.sampler` declares the
# grid and `expected` carries one entry per update plus the final window.  The v1 layout is
# unchanged: a DDIM fixture and a flow fixture never share a schema string.
FIXTURE_SCHEMA_VERSION_V2 = "x2-d5-numeric-fixture-v2"
FLOW_SAMPLER_METHOD = "euler_x0"
FLOW_MAX_UPDATES = 64
FLOW_MAX_LEVEL = 1000

WORLD_STATE_ROWS = 9
BODY_COUNT = 20
STATE_DIM = 135
LATENT_DIM = 32
CONDITIONING_DIM = 99
PAST_STEPS = 8
CURRENT_ROW = 8
WINDOW_ROWS = 41
TOKEN_DIM = 167
PLAN_ROWS = 33
ACTION_DIM = 31
DDIM_UPDATES = 20
SCHEDULE_LEVELS = 1001
RAW_LATENT_ROWS = 8

TOP_LEVEL_KEYS = ("schema_version", "input", "expected")

WORLD_STATE_ENTRY_SHAPES = {
    "root_position": (3,),
    "root_quaternion_wxyz": (4,),
    "root_linear_velocity": (3,),
    "root_angular_velocity": (3,),
    "body_positions": (BODY_COUNT, 3),
    "body_linear_velocities": (BODY_COUNT, 3),
}

INPUT_ARRAY_SHAPES = {
    "state_mean": (STATE_DIM,),
    "state_std": (STATE_DIM,),
    "latent_mean": (LATENT_DIM,),
    "latent_std": (LATENT_DIM,),
    "alpha_bar": (SCHEDULE_LEVELS,),
    "raw_latents": (RAW_LATENT_ROWS, LATENT_DIM),
    "conditioning": (CONDITIONING_DIM,),
    "initial_noise": (WINDOW_ROWS, TOKEN_DIM),
    "action_scale": (ACTION_DIM,),
    "action_offset": (ACTION_DIM,),
}
INPUT_SCALAR_KEYS = ("selected_plan_row",)

EXPECTED_ARRAY_SHAPES = {
    "hybrid_states": (WORLD_STATE_ROWS, STATE_DIM),
    "normalized_tokens": (WINDOW_ROWS, TOKEN_DIM),
    "step_ids": (DDIM_UPDATES, WINDOW_ROWS, 2),
    "x0_hat": (DDIM_UPDATES, WINDOW_ROWS, TOKEN_DIM),
    "samples": (DDIM_UPDATES, WINDOW_ROWS, TOKEN_DIM),
    "raw_latent_plan": (PLAN_ROWS, LATENT_DIM),
    "selected_action": (ACTION_DIM,),
    "physical_target": (ACTION_DIM,),
}
EXPECTED_MASK_KEYS = ("state_clean", "latent_clean")

# The flow fixture drops `alpha_bar` (the Euler loop needs no diffusion schedule) and replaces the
# 20-jump expected arrays with `steps`-sized ones plus the final window.  The plan and action
# arrays are optional because they need a decoder, which the sampler comparison does not.
FLOW_INPUT_ARRAY_SHAPES = {
    key: shape for key, shape in INPUT_ARRAY_SHAPES.items() if key != "alpha_bar"
}
FLOW_EXPECTED_ARRAY_SHAPES = {
    "hybrid_states": (WORLD_STATE_ROWS, STATE_DIM),
    "normalized_tokens": (WINDOW_ROWS, TOKEN_DIM),
    "final_tokens": (WINDOW_ROWS, TOKEN_DIM),
}
FLOW_OPTIONAL_EXPECTED_SHAPES = {
    "raw_latent_plan": (PLAN_ROWS, LATENT_DIM),
    "selected_action": (ACTION_DIM,),
    "physical_target": (ACTION_DIM,),
}
FLOW_SAMPLER_KEYS = ("method", "max_level", "steps", "levels")


class FixtureSchemaError(ValueError):
    """The fixture document does not match the frozen x2-d5-numeric-fixture-v1 layout."""


def build_world_states(rows: int = WORLD_STATE_ROWS, bodies: int = BODY_COUNT) -> list[dict]:
    """Deterministic, nontrivial world-frame probe: 9 entries, each one measured state.

    The probe is not measured data and not a motion grid: it only exercises translation,
    rotation, per-body offsets and per-row velocities so the reference hybrid packing is
    nontrivial on every row.  Body slot 0 is the PELVIS: `root_position`/`root_linear_velocity`
    are the same numbers as `body_positions[0]`/`body_linear_velocities[0]`, so the six
    physically-zero hybrid channels stay zero.  The construction test asserts that relation.
    """
    if rows <= 0 or bodies <= 0:
        raise FixtureSchemaError("world-state probe requires positive rows and bodies")
    states: list[dict] = []
    offsets = [
        [
            0.10 * math.sin(index + 0.3),
            0.07 * math.cos(1.7 * index),
            0.05 + 0.03 * math.sin(0.4 * index),
        ]
        for index in range(bodies)
    ]
    for index in range(rows):
        position = [0.12 * index, 0.03 * math.sin(index), 0.92 + 0.01 * index]
        yaw = 0.05 * index
        pitch = 0.02 * math.sin(index)
        velocity = [0.18 + 0.02 * index, 0.05 * math.cos(index), 0.01 * math.sin(2.0 * index)]
        body_positions = []
        body_linear_velocities = []
        for body, offset in enumerate(offsets):
            if body == 0:
                # Pelvis: exactly the root numbers (D5 body slot 0 IS the root body).
                body_positions.append(list(position))
                body_linear_velocities.append(list(velocity))
                continue
            body_positions.append(
                [
                    position[0] + offset[0] + 0.01 * math.sin(index),
                    position[1] + offset[1] + 0.01 * math.sin(index),
                    position[2] + offset[2] + 0.01 * math.sin(index),
                ]
            )
            body_linear_velocities.append(
                [
                    velocity[0] + 0.02 * math.cos(index) * offset[0],
                    velocity[1] + 0.02 * math.cos(index) * offset[1],
                    velocity[2] + 0.02 * math.cos(index) * offset[2],
                ]
            )
        states.append(
            {
                "root_position": list(position),
                "root_quaternion_wxyz": [
                    math.cos(yaw / 2.0) * math.cos(pitch / 2.0),
                    0.0,
                    math.sin(pitch / 2.0) * math.cos(yaw / 2.0),
                    math.sin(yaw / 2.0) * math.cos(pitch / 2.0),
                ],
                "root_linear_velocity": list(velocity),
                "root_angular_velocity": [
                    0.01 * index, 0.02 * math.sin(index), 0.05 + 0.005 * index
                ],
                "body_positions": body_positions,
                "body_linear_velocities": body_linear_velocities,
            }
        )
    return states


def build_raw_latents(rows: int = RAW_LATENT_ROWS) -> list[list[float]]:
    """Deterministic nontrivial raw latents for the eight fixed past rows."""
    return [
        [
            0.3 * math.sin(0.11 * (row * LATENT_DIM + column + 1.0))
            for column in range(LATENT_DIM)
        ]
        for row in range(rows)
    ]


def build_flow_grid(max_level: int, steps: int) -> list[int]:
    """The frozen uniform flow grid from `(max_level, steps)`, exactly the loader's
    `BuildFlowGrid`.

    `levels[i] = round_half_to_even(max_level * (steps - i) / steps)` for `i` in `0..steps`,
    evaluated in double.  Python's `round` on a float is round-half-to-even, matching the C++
    `std::nearbyint`; a half-away-from-zero rounding would give 63 for `1000 / 16 = 62.5`.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise FixtureSchemaError("flow steps must be a positive integer")
    if steps > FLOW_MAX_UPDATES:
        raise FixtureSchemaError(f"flow steps must be at most {FLOW_MAX_UPDATES}")
    if isinstance(max_level, bool) or not isinstance(max_level, int) or max_level < 1:
        raise FixtureSchemaError("the flow process max level must be at least 1")
    if max_level > FLOW_MAX_LEVEL:
        raise FixtureSchemaError(f"the flow process max level must be at most {FLOW_MAX_LEVEL}")
    if max_level < steps:
        raise FixtureSchemaError("the flow process max level must be at least the step count")
    return [int(round(max_level * (steps - index) / steps)) for index in range(steps + 1)]


def validate_flow_sampler(block: object, where: str = "input.sampler") -> None:
    """Validate one `sampler` block and its derived grid, exactly the loader's `ParseSampler`."""
    if not isinstance(block, dict) or set(block) != set(FLOW_SAMPLER_KEYS):
        raise FixtureSchemaError(f"{where} keys must be exactly {sorted(FLOW_SAMPLER_KEYS)}")
    if block["method"] != FLOW_SAMPLER_METHOD:
        raise FixtureSchemaError(
            f"{where}.method must be {FLOW_SAMPLER_METHOD!r}, got {block['method']!r}"
        )
    derived = build_flow_grid(block["max_level"], block["steps"])
    declared = block["levels"]
    if not isinstance(declared, list) or len(declared) != block["steps"] + 1:
        raise FixtureSchemaError(f"{where}.levels must have exactly {block['steps'] + 1} entries")
    for index, level in enumerate(declared):
        if isinstance(level, bool) or not isinstance(level, int):
            raise FixtureSchemaError(f"{where}.levels[{index}] must be an integer")
    if declared != derived:
        raise FixtureSchemaError(
            f"{where}.levels must equal the grid derived from max_level {block['max_level']} and "
            f"steps {block['steps']}"
        )


def nested_shape(value: object) -> tuple[int, ...]:
    """Return the nested-list shape of plain arrays; scalars return ()."""
    shape: list[int] = []
    node = value
    while isinstance(node, (list, tuple)):
        shape.append(len(node))
        if not node:
            break
        node = node[0]
    return tuple(shape)


def _check_array(value: object, shape: tuple[int, ...], where: str, *, integral: bool = False) -> None:
    observed = nested_shape(value)
    if observed != shape:
        raise FixtureSchemaError(f"{where} has shape {observed}, expected {shape}")
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, (list, tuple)):
            stack.extend(node)
            continue
        if isinstance(node, bool) or not isinstance(node, (int, float)):
            raise FixtureSchemaError(f"{where} contains a non-numeric entry")
        if integral and float(node) != math.floor(float(node)):
            raise FixtureSchemaError(f"{where} contains a non-integer entry")
        if not math.isfinite(float(node)):
            raise FixtureSchemaError(f"{where} contains a non-finite entry")


def validate_fixture(document: object) -> None:
    """Validate a complete fixture document against the frozen layout for its schema version."""
    if not isinstance(document, dict):
        raise FixtureSchemaError("fixture must be an object")
    if set(document) != set(TOP_LEVEL_KEYS):
        raise FixtureSchemaError(
            f"fixture top-level keys must be exactly {sorted(TOP_LEVEL_KEYS)}, got {sorted(document)}"
        )
    if document["schema_version"] == FIXTURE_SCHEMA_VERSION_V2:
        validate_flow_fixture(document)
        return
    if document["schema_version"] != FIXTURE_SCHEMA_VERSION:
        raise FixtureSchemaError(
            f"fixture schema_version must be {FIXTURE_SCHEMA_VERSION!r} or "
            f"{FIXTURE_SCHEMA_VERSION_V2!r}, got {document['schema_version']!r}"
        )
    input_block = document["input"]
    expected = document["expected"]
    if not isinstance(input_block, dict) or not isinstance(expected, dict):
        raise FixtureSchemaError("fixture input and expected must be objects")

    required_input = set(INPUT_ARRAY_SHAPES) | set(INPUT_SCALAR_KEYS) | {"world_states"}
    if set(input_block) != required_input:
        raise FixtureSchemaError(
            f"fixture input keys must be exactly {sorted(required_input)}, got {sorted(input_block)}"
        )
    for key, shape in INPUT_ARRAY_SHAPES.items():
        _check_array(input_block[key], shape, f"input.{key}")
    world_states = input_block["world_states"]
    if not isinstance(world_states, list) or len(world_states) != WORLD_STATE_ROWS:
        raise FixtureSchemaError(
            f"input.world_states must be a list of {WORLD_STATE_ROWS} measured states"
        )
    for index, entry in enumerate(world_states):
        if not isinstance(entry, dict) or set(entry) != set(WORLD_STATE_ENTRY_SHAPES):
            raise FixtureSchemaError(
                f"input.world_states[{index}] keys must be exactly "
                f"{sorted(WORLD_STATE_ENTRY_SHAPES)}"
            )
        for key, shape in WORLD_STATE_ENTRY_SHAPES.items():
            _check_array(entry[key], shape, f"input.world_states[{index}].{key}")
    row = input_block["selected_plan_row"]
    if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < PLAN_ROWS:
        raise FixtureSchemaError("input.selected_plan_row must be an integer in [0, 32]")

    required_expected = set(EXPECTED_ARRAY_SHAPES) | {"clean_mask"}
    if set(expected) != required_expected:
        raise FixtureSchemaError(
            f"fixture expected keys must be exactly {sorted(required_expected)}, got "
            f"{sorted(expected)}"
        )
    for key, shape in EXPECTED_ARRAY_SHAPES.items():
        _check_array(expected[key], shape, f"expected.{key}", integral=key == "step_ids")
    clean_mask = expected["clean_mask"]
    if not isinstance(clean_mask, dict) or set(clean_mask) != set(EXPECTED_MASK_KEYS):
        raise FixtureSchemaError(
            f"expected.clean_mask keys must be exactly {sorted(EXPECTED_MASK_KEYS)}"
        )
    for key in EXPECTED_MASK_KEYS:
        _check_array(clean_mask[key], (WINDOW_ROWS,), f"expected.clean_mask.{key}", integral=True)
        if any(int(value) not in (0, 1) for value in clean_mask[key]):
            raise FixtureSchemaError(f"expected.clean_mask.{key} must contain only 0/1")


def validate_flow_fixture(document: object) -> None:
    """Validate a `x2-d5-numeric-fixture-v2` flow document against its frozen layout."""
    input_block = document["input"]
    expected = document["expected"]
    if not isinstance(input_block, dict) or not isinstance(expected, dict):
        raise FixtureSchemaError("fixture input and expected must be objects")
    required_input = set(FLOW_INPUT_ARRAY_SHAPES) | set(INPUT_SCALAR_KEYS) | {"world_states",
                                                                             "sampler"}
    if set(input_block) != required_input:
        raise FixtureSchemaError(
            f"fixture input keys must be exactly {sorted(required_input)}, got {sorted(input_block)}"
        )
    for key, shape in FLOW_INPUT_ARRAY_SHAPES.items():
        _check_array(input_block[key], shape, f"input.{key}")
    world_states = input_block["world_states"]
    if not isinstance(world_states, list) or len(world_states) != WORLD_STATE_ROWS:
        raise FixtureSchemaError(
            f"input.world_states must be a list of {WORLD_STATE_ROWS} measured states"
        )
    for index, entry in enumerate(world_states):
        if not isinstance(entry, dict) or set(entry) != set(WORLD_STATE_ENTRY_SHAPES):
            raise FixtureSchemaError(
                f"input.world_states[{index}] keys must be exactly "
                f"{sorted(WORLD_STATE_ENTRY_SHAPES)}"
            )
        for key, shape in WORLD_STATE_ENTRY_SHAPES.items():
            _check_array(entry[key], shape, f"input.world_states[{index}].{key}")
    row = input_block["selected_plan_row"]
    if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < PLAN_ROWS:
        raise FixtureSchemaError("input.selected_plan_row must be an integer in [0, 32]")
    validate_flow_sampler(input_block["sampler"])
    steps = input_block["sampler"]["steps"]
    per_step = {
        "step_ids": (steps, WINDOW_ROWS, 2),
        "samples": (steps, WINDOW_ROWS, TOKEN_DIM),
        "x0_hat": (steps, WINDOW_ROWS, TOKEN_DIM),
    }
    required_expected = set(FLOW_EXPECTED_ARRAY_SHAPES) | set(per_step) | {"clean_mask"}
    allowed_expected = required_expected | set(FLOW_OPTIONAL_EXPECTED_SHAPES)
    if not required_expected <= set(expected) or not set(expected) <= allowed_expected:
        raise FixtureSchemaError(
            f"fixture expected keys must be {sorted(required_expected)} with optional "
            f"{sorted(FLOW_OPTIONAL_EXPECTED_SHAPES)}, got {sorted(expected)}"
        )
    for key, shape in {**FLOW_EXPECTED_ARRAY_SHAPES, **per_step}.items():
        _check_array(expected[key], shape, f"expected.{key}", integral=key == "step_ids")
    for key, shape in FLOW_OPTIONAL_EXPECTED_SHAPES.items():
        if key in expected:
            _check_array(expected[key], shape, f"expected.{key}")
    clean_mask = expected["clean_mask"]
    if not isinstance(clean_mask, dict) or set(clean_mask) != set(EXPECTED_MASK_KEYS):
        raise FixtureSchemaError(
            f"expected.clean_mask keys must be exactly {sorted(EXPECTED_MASK_KEYS)}"
        )
    for key in EXPECTED_MASK_KEYS:
        _check_array(clean_mask[key], (WINDOW_ROWS,), f"expected.clean_mask.{key}", integral=True)
        if any(int(value) not in (0, 1) for value in clean_mask[key]):
            raise FixtureSchemaError(f"expected.clean_mask.{key} must contain only 0/1")


def assemble_fixture(input_block: dict, expected: dict) -> dict:
    """Nest and validate one `x2-d5-numeric-fixture-v1` document."""
    document = {
        "schema_version": FIXTURE_SCHEMA_VERSION,
        "input": input_block,
        "expected": expected,
    }
    validate_fixture(document)
    return document


def assemble_flow_fixture(input_block: dict, expected: dict, sampler: dict) -> dict:
    """Nest and validate one `x2-d5-numeric-fixture-v2` flow document."""
    document = {
        "schema_version": FIXTURE_SCHEMA_VERSION_V2,
        "input": {**input_block, "sampler": sampler},
        "expected": expected,
    }
    validate_fixture(document)
    return document
