#!/usr/bin/env python3
"""Execute the shared fixture layout and the source-statistics seam.

Part 1 (always) EXECUTES the pure-Python world-state probe and the fixture construction, then
checks the `x2-d5-numeric-fixture-v1` schema against an independently written key/shape list.
It is not a syntax check: the document is built, validated and rejected on targeted corruptions.

Part 2 (needs numpy) EXECUTES `emit_stats.py` on a synthetic statistics-only `projection.npz`
and checks that the artifact preserves the original float64 precision, carries the SOURCE
`statistics_sha256` identity (not a self-hash), rejects a below-floor standard deviation, and is
accepted by `build_bundle.py` with an inline descriptor statistics block that matches exactly.

Usage:
  python3 test_fixture_schema.py <work_dir>

`work_dir` must be a private scratch directory; no fixed shared /tmp path is used.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import build_bundle  # noqa: E402
import emit_oracle_fixture  # noqa: E402
import emit_stats  # noqa: E402
import fixture_schema  # noqa: E402
import make_bundle_fixture  # noqa: E402
import world_motion  # noqa: E402

failures = 0
checks = 0

# Independently written copy of the frozen layout (parent schema note / numerics harness).
EXPECTED_INPUT_ARRAYS = {
    "state_mean": (135,), "state_std": (135,), "latent_mean": (32,), "latent_std": (32,),
    "alpha_bar": (1001,), "raw_latents": (8, 32), "conditioning": (99,),
    "initial_noise": (41, 167), "action_scale": (31,), "action_offset": (31,),
}
EXPECTED_WORLD_STATE_ENTRIES = {
    "root_position": (3,), "root_quaternion_wxyz": (4,), "root_linear_velocity": (3,),
    "root_angular_velocity": (3,), "body_positions": (20, 3),
    "body_linear_velocities": (20, 3),
}
EXPECTED_EXPECTED_ARRAYS = {
    "hybrid_states": (9, 135), "normalized_tokens": (41, 167), "step_ids": (20, 41, 2),
    "x0_hat": (20, 41, 167), "samples": (20, 41, 167), "raw_latent_plan": (33, 32),
    "selected_action": (31,), "physical_target": (31,),
}
# The flow fixture drops `alpha_bar` and replaces it with the declared `sampler` block.
EXPECTED_FLOW_INPUT_ARRAYS = {
    key: shape for key, shape in EXPECTED_INPUT_ARRAYS.items() if key != "alpha_bar"
}


def check(condition: bool, message: str) -> None:
    global checks, failures
    checks += 1
    if not condition:
        failures += 1
        print(f"FAIL {message}", file=sys.stderr)


def _zeros(shape: tuple[int, ...]) -> list:
    if len(shape) == 1:
        return [0.0] * shape[0]
    return [_zeros(shape[1:]) for _ in range(shape[0])]


def _synthetic_fixture() -> dict:
    world_states = [
        {key: _zeros(shape) for key, shape in EXPECTED_WORLD_STATE_ENTRIES.items()}
        for _ in range(9)
    ]
    input_block: dict = {key: _zeros(shape) for key, shape in EXPECTED_INPUT_ARRAYS.items()}
    input_block["world_states"] = world_states
    input_block["selected_plan_row"] = 0
    expected = {key: _zeros(shape) for key, shape in EXPECTED_EXPECTED_ARRAYS.items()}
    expected["clean_mask"] = {"state_clean": [1] * 41, "latent_clean": [1] * 41}
    return {"input": input_block, "expected": expected}


def check_world_state_and_fixture_construction() -> None:
    states = fixture_schema.build_world_states()
    check(isinstance(states, list) and len(states) == 9,
          "world states are a list of 9 measured states")
    for index, entry in enumerate(states):
        check(set(entry) == set(EXPECTED_WORLD_STATE_ENTRIES), f"world state {index} keys")
        for key, shape in EXPECTED_WORLD_STATE_ENTRIES.items():
            check(fixture_schema.nested_shape(entry[key]) == shape,
                  f"world state {index} {key} shape")
    positions = [entry["root_position"] for entry in states]
    check(positions[1] != positions[0] and positions[-1] != positions[0],
          "world-state rows must be nontrivial (not a repeated row)")
    check(states[0]["body_positions"][0] != states[0]["body_positions"][1],
          "body offsets must differ per body link")
    # D5 body slot 0 IS the root body: the six physically-zero hybrid channels depend on it.
    for index, entry in enumerate(states):
        check(entry["root_position"] == entry["body_positions"][0],
              f"world state {index}: root_position must alias body_positions[0]")
        check(entry["root_linear_velocity"] == entry["body_linear_velocities"][0],
              f"world state {index}: root_linear_velocity must alias body_linear_velocities[0]")
    check(states[0]["body_positions"][0] != states[0]["body_positions"][1],
          "pelvis must differ from another body link")
    latents = fixture_schema.build_raw_latents()
    check(fixture_schema.nested_shape(latents) == (8, 32), "raw latent shape")
    check(latents[0] != latents[1], "raw latent rows must be nontrivial")

    blocks = _synthetic_fixture()
    document = fixture_schema.assemble_fixture(blocks["input"], blocks["expected"])
    check(list(document) == ["schema_version", "input", "expected"], "fixture top-level key order")
    check(document["schema_version"] == "x2-d5-numeric-fixture-v1", "fixture schema version")
    check(isinstance(document["input"]["initial_noise"][0], list),
          "arrays are plain nested lists, not shape/value wrappers")
    fixture_schema.validate_fixture(document)

    def expect_reject(name: str, mutate) -> None:
        global checks, failures
        checks += 1
        candidate = json.loads(json.dumps(document))
        mutate(candidate)
        try:
            fixture_schema.validate_fixture(candidate)
        except fixture_schema.FixtureSchemaError:
            return
        failures += 1
        print(f"FAIL {name}: corrupted fixture was accepted", file=sys.stderr)

    expect_reject("missing input key", lambda d: d["input"].pop("conditioning"))
    expect_reject("extra top-level key", lambda d: d.update({"provenance": {}}))
    expect_reject("wrong schema version", lambda d: d.update({"schema_version": "v0"}))
    expect_reject("wrong world-state shape",
                  lambda d: d["input"]["world_states"][0].__setitem__("body_positions", [[0.0]]))
    expect_reject("wrong token width",
                  lambda d: d["expected"].__setitem__("x0_hat", [[[0.0] * 166] * 41] * 20))
    expect_reject("non-finite sample",
                  lambda d: d["expected"]["samples"][0][0].__setitem__(0, float("nan")))
    expect_reject("non-integer step ids",
                  lambda d: d["expected"]["step_ids"][0][0].__setitem__(0, 0.5))
    expect_reject("bad mask value",
                  lambda d: d["expected"]["clean_mask"]["state_clean"].__setitem__(0, 2))
    expect_reject("selected plan row out of range",
                  lambda d: d["input"].__setitem__("selected_plan_row", 33))
    expect_reject("action offset width",
                  lambda d: d["input"].__setitem__("action_offset", [0.0] * 30))
    check(all(math.isfinite(value) for value in document["input"]["action_scale"]),
          "action_scale is finite")


def check_stats_artifact_precision(work: Path) -> None:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - the host provides numpy
        print("SKIP stats artifact execution: numpy is unavailable", file=sys.stderr)
        return

    precise = 0.12345678901234567
    source_identity = "0123456789abcdef" * 4
    projection = work / "projection.npz"
    np.savez(
        projection,
        state_mean=np.array([precise] + [0.0] * 134, dtype=np.float64),
        state_std=np.array([1.5] * 135, dtype=np.float64),
        latent_mean=np.array([-precise] + [0.0] * 31, dtype=np.float64),
        latent_std=np.array([0.75] * 32, dtype=np.float64),
        matrix=np.eye(135, dtype=np.float64),
        pseudoinverse=np.eye(135, dtype=np.float64),
        metadata=np.array(json.dumps({"statistics_sha256": source_identity})),
    )
    stats_dir = work / "stats"
    if stats_dir.exists():
        shutil.rmtree(stats_dir)
    check(emit_stats.main(["--projection", str(projection), "--out", str(stats_dir)]) == 0,
          "emit_stats must accept a statistics-only projection bundle")
    artifact = json.loads((stats_dir / "stats.json").read_text(encoding="utf-8"))
    check(set(artifact) == {"state_mean", "state_std", "latent_mean", "latent_std", "statistics_sha256"},
          "stats artifact keys")
    check(artifact["state_mean"][0] == precise,
          "emit_stats must preserve the original float64 precision")
    check(artifact["latent_mean"][0] == -precise, "emit_stats must preserve negative means")
    check(artifact["statistics_sha256"] == source_identity,
          "statistics_sha256 is the SOURCE identity, copied unchanged")
    check(artifact["statistics_sha256"] != build_bundle._sha256((stats_dir / "stats.json").read_bytes()),
          "the source identity must stay separate from the asset hash of the JSON bytes")

    below_floor = work / "projection_below_floor.npz"
    np.savez(
        below_floor,
        state_mean=np.zeros(135, dtype=np.float64),
        state_std=np.array([0.0] + [1.0] * 134, dtype=np.float64),
        latent_mean=np.zeros(32, dtype=np.float64),
        latent_std=np.ones(32, dtype=np.float64),
        metadata=np.array("{}"),
    )
    check(emit_stats.main(["--projection", str(below_floor), "--out", str(work / "stats_bad")]) == 1,
          "emit_stats must reject a standard deviation below the frozen floor")

    fixtures = work / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    check(make_bundle_fixture.main([str(fixtures)]) == 0, "fixture generation for the stats seam")
    valid = fixtures / "valid"
    rebuild = work / "rebuild_stats_identity"
    if rebuild.exists():
        shutil.rmtree(rebuild)
    arguments = [
        "--out", str(rebuild),
        "--denoiser-onnx", str(valid / "denoiser.onnx"),
        "--encoder-onnx", str(valid / "encoder.onnx"),
        "--decoder-onnx", str(valid / "decoder.onnx"),
        "--stats-json", str(stats_dir / "stats.json"),
        "--motion-json", str(valid / "motion.json"),
        "--vae-contract-json", str(valid / "vae_contract.json"),
        "--vae-descriptor-json", str(valid / "vae_descriptor.json"),
        "--contract-identity", "vae_contract_fixture",
        "--vae-identity", "vae_model_fixture",
        "--projection-identity", "d1-no-mixtures-fixture",
        "--model-identity", "denoiser_fixture",
        "--source-revision-x2", "eee71d8093b43898feb5f0417c1a932d3d765178",
        "--source-revision-mjlab", "f237f30c19704d9b7799cdf0752cfdb1a119ffe7",
    ]
    check(build_bundle.main(arguments) == 0, "build_bundle must accept the source statistics artifact")
    descriptor = json.loads((rebuild / "descriptor.json").read_text(encoding="utf-8"))
    block = descriptor["statistics"]
    check(set(block) == {"state_mean", "state_std", "latent_mean", "latent_std"},
          "descriptor statistics block keeps exactly the four arrays")
    for key in ("state_mean", "state_std", "latent_mean", "latent_std"):
        check(block[key] == artifact[key],
              f"descriptor statistics {key} must match the artifact exactly")
    check(descriptor["assets"]["stats_json"]["sha256"]
          == build_bundle._sha256((stats_dir / "stats.json").read_bytes()),
          "the descriptor declares the asset hash of the artifact bytes")


def check_world_motion_extraction(work: Path) -> None:
    """Model-free checks of the frozen reference-window extraction and root/body0 invariants."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - the host provides numpy
        print("SKIP world-motion extraction: numpy is unavailable", file=sys.stderr)
        return

    # Synthetic reference motion with the frozen tracked-body mapping (pelvis == body 0).
    synthetic = work / "synthetic_motion.npz"
    rng = np.random.default_rng(7)
    frames, bodies = 60, 32
    positions = rng.standard_normal((frames, bodies, 3)).astype(np.float32)
    lin = rng.standard_normal((frames, bodies, 3)).astype(np.float32)
    ang = rng.standard_normal((frames, bodies, 3)).astype(np.float32)
    quat = np.zeros((frames, bodies, 4), dtype=np.float32)
    quat[..., 0] = 1.0
    np.savez(synthetic, body_pos_w=positions, body_quat_w=quat, body_lin_vel_w=lin,
             body_ang_vel_w=ang)
    indices = [0, 2, 4, 6, 8, 10, 12, 15, 17, 19, 20, 21, 22, 24, 26, 27, 28, 29, 30, 31]
    window = world_motion.load_reference_window(synthetic, tracked_body_indices=indices,
                                               start_frame=45)
    check(window["body_positions"].shape == (9, 20, 3), "synthetic window body shape")
    check(window["root_position"].dtype == np.float32, "stored root input is float32")
    check(world_motion.root_body0_alias_ok(window), "synthetic window root aliases body 0")
    check(np.array_equal(window["root_position"], positions[45:54, 0, :]),
          "root position comes from the pelvis body of the reference motion")
    check(np.array_equal(window["root_angular_velocity"], ang[45:54, 0, :]),
          "root angular velocity comes from the pelvis body")
    check(np.array_equal(window["body_positions"][:, 3, :], positions[45:54, 6, :]),
          "tracked slot 3 maps to reference body index 6")

    def expect_world_motion_reject(name: str, call) -> None:
        global checks, failures
        checks += 1
        try:
            call()
        except world_motion.WorldMotionError:
            return
        failures += 1
        print(f"FAIL {name}: invalid reference motion was accepted", file=sys.stderr)

    expect_world_motion_reject(
        "window past the end",
        lambda: world_motion.load_reference_window(synthetic, tracked_body_indices=indices,
                                                   start_frame=55))
    expect_world_motion_reject(
        "duplicate tracked indices",
        lambda: world_motion.load_reference_window(synthetic, tracked_body_indices=[0] * 20,
                                                   start_frame=0))
    expect_world_motion_reject(
        "root body is not the first tracked body",
        lambda: world_motion.resolve_tracked_body_indices(
            {"provenance": {"sensor_anchor": {"tracked_bodies": ["head_pitch_link"] * 20,
                                              "tracked_body_indices": list(range(20))}}}))

    # Real frozen reference motion (read-only) when the parent store is available.
    real = Path("/home/agiuser/projects/mjlab/data/tennis/"
                "single_001_zhanghongyu_agibot_x2_tracking.npz")
    contract_path = work.parents[2] / "real-assets" / "bundle" / "vae_contract.json" \
        if len(work.parents) > 2 else Path("missing")
    if real.is_file() and contract_path.is_file():
        contract = json.loads(contract_path.read_text())
        tracked, root_name = world_motion.resolve_tracked_body_indices(contract)
        check(root_name == "pelvis", "frozen contract root body is the pelvis")
        check(tracked[0] == 0, "frozen contract pelvis is reference body index 0")
        real_window = world_motion.load_reference_window(real, tracked_body_indices=tracked,
                                                        start_frame=45)
        check(world_motion.root_body0_alias_ok(real_window),
              "real frozen window root aliases body slot 0")
        check(world_motion.sha256_file(real) == contract["provenance"]["motion_sha256"],
              "real reference motion sha256 matches provenance.motion_sha256")
        check(real_window["root_position"].shape == (9, 3), "real window root shape")
        check(real_window["body_positions"].shape == (9, 20, 3), "real window body shape")
    else:
        print("SKIP real frozen motion window: store not available", file=sys.stderr)


def check_flow_fixture_schema() -> None:
    """The v2 flow schema, the derived grid and the flow refusals (no torch, no ONNX)."""
    check(fixture_schema.build_flow_grid(1000, 1) == [1000, 0], "one-step flow grid")
    check(fixture_schema.build_flow_grid(1000, 6) == [1000, 833, 667, 500, 333, 167, 0],
          "six-step flow grid")
    sixteen = fixture_schema.build_flow_grid(1000, 16)
    check(sixteen[0] == 1000 and sixteen[-1] == 0 and len(sixteen) == 17,
          "sixteen-step flow grid endpoints")
    # Half-to-even: 1000 / 16 = 62.5 must round to 62, never to 63.
    check(sixteen[-2] == 62, "half-to-even: 1000/16 must round to 62")
    check(all(sixteen[i] > sixteen[i + 1] for i in range(len(sixteen) - 1)),
          "flow grid must be strictly descending")

    def expect_grid_reject(name: str, max_level: int, steps: int) -> None:
        global checks, failures
        checks += 1
        try:
            fixture_schema.build_flow_grid(max_level, steps)
        except fixture_schema.FixtureSchemaError:
            return
        failures += 1
        print(f"FAIL {name}: an invalid flow grid was accepted", file=sys.stderr)

    expect_grid_reject("zero steps", 1000, 0)
    expect_grid_reject("too many steps", 1000, 65)
    expect_grid_reject("zero max level", 0, 1)
    expect_grid_reject("max level above 1000", 1001, 1)
    expect_grid_reject("max level below the step count", 4, 5)

    input_block, expected, sampler = _synthetic_flow_fixture()
    document = fixture_schema.assemble_flow_fixture(input_block, expected, sampler)
    check(document["schema_version"] == "x2-d5-numeric-fixture-v2", "flow fixture schema version")
    check(document["input"]["sampler"] == sampler, "the sampler block is nested in input")
    fixture_schema.validate_fixture(document)

    def expect_reject(name: str, mutate) -> None:
        global checks, failures
        checks += 1
        candidate = json.loads(json.dumps(document))
        mutate(candidate)
        try:
            fixture_schema.validate_fixture(candidate)
        except fixture_schema.FixtureSchemaError:
            return
        failures += 1
        print(f"FAIL {name}: corrupted flow fixture was accepted", file=sys.stderr)

    expect_reject("flow sampler method",
                  lambda d: d["input"]["sampler"].__setitem__("method", "ddim"))
    expect_reject("flow ladder not derived",
                  lambda d: d["input"]["sampler"]["levels"].__setitem__(3, 501))
    expect_reject("flow ladder length",
                  lambda d: d["input"]["sampler"].__setitem__("levels", [1000, 0]))
    expect_reject("flow step_updates is a sampler field only",
                  lambda d: d["input"]["sampler"].__setitem__("step_updates", 6))
    expect_reject("flow per-update shape",
                  lambda d: d["expected"].__setitem__("samples", [[[0.0] * 167] * 41] * 5))
    expect_reject("flow missing final_tokens",
                  lambda d: d["expected"].pop("final_tokens"))
    expect_reject("flow rejects the DDIM schedule input",
                  lambda d: d["input"].__setitem__("alpha_bar", [1.0] * 1001))
    expect_reject("flow unknown expected key",
                  lambda d: d["expected"].__setitem__("ddim_updates", 20))
    check(math.isfinite(document["input"]["sampler"]["levels"][0]),
          "the flow sampler levels are finite integers")


def check_oracle_emitter_flow_cli(work: Path) -> None:
    """The flow oracle CLI refuses a contradictory source before it imports torch."""
    missing = str(work / "missing_source.onnx")
    base = ["--repo-root", str(work), "--contract", missing,
            "--normalization-bundle", missing, "--vae-checkpoint", missing,
            "--vae-manifest", missing, "--vae-contract", missing,
            "--out", str(work / "oracle_out")]
    check(emit_oracle_fixture.main([*base, "--sampler", "euler_x0"]) == 1,
          "the flow oracle requires --flow-denoiser-onnx")
    check(emit_oracle_fixture.main([*base, "--sampler", "euler_x0",
                                    "--flow-denoiser-onnx", missing,
                                    "--diffusion-checkpoint", missing]) == 1,
          "the flow oracle refuses --diffusion-checkpoint")
    check(emit_oracle_fixture.main([*base, "--sampler", "ddim"]) == 1,
          "the DDIM oracle requires --diffusion-checkpoint")
    check(emit_oracle_fixture.main([*base, "--sampler", "ddim",
                                    "--flow-denoiser-onnx", missing,
                                    "--diffusion-checkpoint", missing]) == 1,
          "the DDIM oracle refuses --flow-denoiser-onnx")


def _synthetic_flow_fixture(steps: int = 6, max_level: int = 1000):
    """A valid v2 flow fixture with declared zeros; only the layout is exercised here."""
    world_states = [
        {key: _zeros(shape) for key, shape in EXPECTED_WORLD_STATE_ENTRIES.items()}
        for _ in range(9)
    ]
    input_block: dict = {
        key: _zeros(shape) for key, shape in EXPECTED_FLOW_INPUT_ARRAYS.items()
    }
    input_block["world_states"] = world_states
    input_block["selected_plan_row"] = 0
    sampler = {
        "method": "euler_x0",
        "max_level": max_level,
        "steps": steps,
        "levels": fixture_schema.build_flow_grid(max_level, steps),
    }
    expected = {
        "hybrid_states": _zeros((9, 135)),
        "normalized_tokens": _zeros((41, 167)),
        "final_tokens": _zeros((41, 167)),
        "step_ids": _zeros((steps, 41, 2)),
        "samples": _zeros((steps, 41, 167)),
        "x0_hat": _zeros((steps, 41, 167)),
        "clean_mask": {"state_clean": [1] * 41, "latent_clean": [1] * 41},
    }
    return input_block, expected, sampler


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: test_fixture_schema.py <work_dir>", file=sys.stderr)
        return 2
    work = Path(argv[1])
    work.mkdir(parents=True, exist_ok=True)
    check_world_state_and_fixture_construction()
    check_flow_fixture_schema()
    check_oracle_emitter_flow_cli(work)
    check_stats_artifact_precision(work)
    check_world_motion_extraction(work)
    if failures == 0:
        print(f"shared fixture schema tests: all passed ({checks} checks)")
        return 0
    print(f"shared fixture schema tests: {failures} of {checks} checks failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
