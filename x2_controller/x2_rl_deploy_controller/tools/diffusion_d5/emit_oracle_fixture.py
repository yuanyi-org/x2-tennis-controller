#!/usr/bin/env python3
"""Emit the single source-bound Python oracle fixture for the C++ D5 numerical harness.

The emitted file is exactly `x2-d5-numeric-fixture-v1`: top-level `schema_version`, `input` and
`expected`, with plain nested arrays (see `fixture_schema.py` for the frozen key/shape list).

The values are computed with the real frozen mjlab APIs used by the accepted D5 parity gate
(`scripts/experiments/diffusion_d5_parity/validate.py:_run`):

* `replay_integration.load_active_contract`, `load_normalizer_bundle`, `load_denoiser`,
  `load_vae_decoder` load the frozen contract, statistics, denoiser and VAE member;
* `state.WorldState` + `state.world_to_hybrid` produce the reference hybrid packing;
* the frozen online normalization produces the 41x167 normalized window and the clean mask;
* the twenty jumps use the production `sampler.ddim_jump` plus `noising.apply_clean_mask`, with
  the caller-supplied explicit 41x167 initial noise (no seed-only comparison);
* the selected action decodes `raw_latent_plan[selected_plan_row]` with the recorded
  conditioning through the frozen VAE decoder, and the physical target is
  `action_offset + action_scale * selected_action` with the frozen deployment action contract;
* with `--world-motion` the nine world states come from ONE frozen reference-motion window
  (`--world-start-frame`, nine rows) and are pelvis-consistent: the root pose/twist is the same
  pelvis body as D5 body slot 0, and the 20 tracked bodies come from the frozen contract
  `provenance.sensor_anchor`.  The stored arrays are canonicalised to float32 FIRST; the frozen
  float64 `world_to_hybrid`/normalization and the native PyTorch 20-jump DDIM then run on exactly
  those stored values.  The npz bytes are bound to `provenance.motion_sha256`.

Comparisons must use these recorded tensors.  The C++ harness owns the comparison and the
tolerance (`atol = rtol = 1e-5`); this tool never loosens or re-fits the oracle.  The reference
poses are KINEMATIC numeric test inputs, not measured or executed history.

Run from the mjlab repository root with the mjlab CPU environment (torch + ONNX Runtime, CPU):

  export CUDA_VISIBLE_DEVICES=''
  export PYTHONDONTWRITEBYTECODE=1
  export UV_PROJECT_ENVIRONMENT=/home/agiuser/projects/mjlab/.venv
  uv run --no-sync python <this file> \
    --repo-root /home/agiuser/projects/mjlab \
    --contract docs/plans/beyondmimic_diffusion_d1_no_mixtures_contract.yaml \
    --normalization-bundle logs/diffusion/d1-bulk-no-mixtures/offline/projection.npz \
    --diffusion-checkpoint logs/diffusion/d2-no-mixtures-bulk/checkpoint-best.pt \
    --vae-checkpoint logs/distillation/mixed-10k/checkpoint-final.pt \
    --vae-manifest configs/distillation/x2_tennis_mixed.yaml \
    --vae-member tennis_001 --vae-contract <exported contract.json> \
    --world-motion /home/agiuser/projects/mjlab/data/tennis/single_001_zhanghongyu_agibot_x2_tracking.npz \
    --world-start-frame 45 \
    --out NEW_PRIVATE_DIR

The command loads torch and ONNX Runtime on CPU and can take more than two minutes.

Flow (Euler x0) mode (`--sampler euler_x0 --flow-denoiser-onnx DENOISER.onnx`) reuses the SAME
frozen contract, normalization bundle and VAE decoder as the DDIM path.  Only the denoiser source
and the update rule change: the exported flow graph runs through ONNX Runtime, and the window is
descended with the frozen Euler x0 loop of brief section 6 (two float32 divisions by the same
scale, no `destination == 0` special case, the clean mask restored after the initial fill and
after every update).  The emitted document is `x2-d5-numeric-fixture-v2`: it declares the grid in
`input.sampler` and the per-update `step_ids`/`samples`/`x0_hat`, the final `final_tokens`, and the
same plan/action arrays.  Example:

  uv run --no-sync python <this file> --repo-root /home/agiuser/projects/mjlab \
    --contract docs/plans/beyondmimic_diffusion_d1_no_mixtures_contract.yaml \
    --normalization-bundle logs/diffusion/d1-bulk-no-mixtures/offline/projection.npz \
    --sampler euler_x0 \
    --flow-denoiser-onnx logs/diagnostics/flow-onnx-latency-20261015-a/denoiser.onnx \
    --flow-steps 6 \
    --vae-checkpoint logs/distillation/mixed-10k/checkpoint-final.pt \
    --vae-manifest configs/distillation/x2_tennis_mixed.yaml \
    --vae-member tennis_001 --vae-contract <exported contract.json> \
    --out NEW_PRIVATE_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import world_motion  # noqa: E402
from fixture_schema import (  # noqa: E402
    ACTION_DIM,
    CONDITIONING_DIM,
    CURRENT_ROW,
    LATENT_DIM,
    STATE_DIM,
    TOKEN_DIM,
    WINDOW_ROWS,
    WORLD_STATE_ENTRY_SHAPES,
    FixtureSchemaError,
    assemble_fixture,
    assemble_flow_fixture,
    build_flow_grid,
    build_raw_latents,
    build_world_states,
)


class OracleError(RuntimeError):
    """The oracle fixture could not be built from the frozen artifacts."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _deployment_action_contract(path: Path) -> dict:
    """Read the frozen exported deployment contract: action scale/offset and motion provenance."""
    document = json.loads(path.read_text(encoding="utf-8"))
    action = document.get("action")
    if not isinstance(action, dict):
        raise OracleError("deployment contract has no action block")
    for key in ("joint_names", "default_joint_position", "scales"):
        if key not in action:
            raise OracleError(f"deployment contract action block has no {key}")
    if len(action["joint_names"]) != ACTION_DIM:
        raise OracleError("deployment contract joint order must have 31 entries")
    if len(action["default_joint_position"]) != ACTION_DIM or len(action["scales"]) != ACTION_DIM:
        raise OracleError("deployment contract default position and scales must have 31 entries")
    provenance = document.get("provenance")
    if not isinstance(provenance, dict):
        raise OracleError("deployment contract has no provenance block")
    motion_sha256 = provenance.get("motion_sha256")
    if not isinstance(motion_sha256, str) or len(motion_sha256) != 64:
        raise OracleError("deployment contract provenance.motion_sha256 is missing")
    return {
        "joint_names": list(action["joint_names"]),
        "action_scale": [float(value) for value in action["scales"]],
        "action_offset": [float(value) for value in action["default_joint_position"]],
        "normalized_action_semantics": str(action.get("normalized_semantics", "")),
        "motion_sha256": motion_sha256,
        "tracked_body_indices": world_motion.resolve_tracked_body_indices(document)[0],
        "root_body_name": world_motion.resolve_tracked_body_indices(document)[1],
    }


def _step_ids(torch, mask, source: int):
    """Step ids for one source level: 0 on fixed slices, the source level elsewhere.

    Mirrors the production `sampler.sample_trajectory` step-id construction and the accepted
    parity oracle (`validate.py:_step_ids`).
    """
    fixed_state = mask[..., :STATE_DIM].all(dim=-1)
    fixed_latent = mask[..., STATE_DIM:].all(dim=-1)
    result = torch.full((*mask.shape[:2], 2), int(source), dtype=torch.long)
    result[..., 0] = torch.where(fixed_state, torch.zeros_like(result[..., 0]), result[..., 0])
    result[..., 1] = torch.where(fixed_latent, torch.zeros_like(result[..., 1]), result[..., 1])
    return result


def _build_conditioning(numpy, root_angular_velocity) -> object:
    """Current 99-value conditioning: gravity, gyro, relative joint q/dq and previous action."""
    gravity = numpy.asarray([0.0, 0.0, -1.0], dtype=numpy.float64)
    gyro = numpy.asarray(root_angular_velocity[CURRENT_ROW], dtype=numpy.float64)
    relative_joint_q = 0.05 * numpy.sin(numpy.arange(ACTION_DIM, dtype=numpy.float64) * 0.3)
    joint_dq = 0.02 * numpy.cos(numpy.arange(ACTION_DIM, dtype=numpy.float64) * 0.7)
    previous_action = 0.01 * numpy.sin(numpy.arange(ACTION_DIM, dtype=numpy.float64) * 1.1)
    value = numpy.concatenate([gravity, gyro, relative_joint_q, joint_dq, previous_action])
    if value.size != CONDITIONING_DIM:
        raise OracleError(f"conditioning width is {value.size}, expected {CONDITIONING_DIM}")
    return numpy.asarray(value, dtype=numpy.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--normalization-bundle", required=True, type=Path)
    parser.add_argument("--diffusion-checkpoint", type=Path, default=None,
                        help="frozen diffusion checkpoint (--sampler ddim only)")
    parser.add_argument("--sampler", choices=("ddim", "euler_x0"), default="ddim",
                        help="sampling rule: the frozen 20-jump DDIM loop or the Euler x0 loop")
    parser.add_argument("--flow-denoiser-onnx", type=Path, default=None,
                        help="exported flow denoiser ONNX (--sampler euler_x0 only)")
    parser.add_argument("--flow-steps", type=int, default=6,
                        help="euler_x0 only: the frozen flow step count (default 6)")
    parser.add_argument("--flow-max-level", type=int, default=1000,
                        help="euler_x0 only: the flow process max level (default 1000)")
    parser.add_argument("--vae-checkpoint", required=True, type=Path)
    parser.add_argument("--vae-manifest", required=True, type=Path)
    parser.add_argument("--vae-member", default="tennis_001")
    parser.add_argument("--vae-contract", required=True, type=Path,
                        help="frozen exported deployment contract.json (action scale/offset)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--noise-seed", type=int, default=20261008)
    parser.add_argument("--selected-plan-row", type=int, default=0)
    parser.add_argument("--world-motion", type=Path, default=None,
                        help="frozen mjlab tracking npz; the window comes from here when given")
    parser.add_argument("--world-start-frame", type=int, default=45,
                        help="first frame of the 9-row reference window (default 45)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    # Each sampler has its own denoiser source: the DDIM path loads the diffusion checkpoint, the
    # flow path loads the exported ONNX graph.  A missing or foreign source is refused before any
    # frozen artifact is read, so a run never silently substitutes one rule for the other.
    if args.sampler == "ddim":
        if args.diffusion_checkpoint is None:
            print("emit_oracle_fixture: --sampler ddim requires --diffusion-checkpoint", file=sys.stderr)
            return 1
        if args.flow_denoiser_onnx is not None:
            print("emit_oracle_fixture: --flow-denoiser-onnx requires --sampler euler_x0",
                  file=sys.stderr)
            return 1
    else:
        if args.flow_denoiser_onnx is None:
            print("emit_oracle_fixture: --sampler euler_x0 requires --flow-denoiser-onnx",
                  file=sys.stderr)
            return 1
        if args.diffusion_checkpoint is not None:
            print("emit_oracle_fixture: --diffusion-checkpoint requires --sampler ddim",
                  file=sys.stderr)
            return 1
    required_sources = [args.contract, args.normalization_bundle, args.vae_checkpoint,
                        args.vae_manifest, args.vae_contract]
    if args.sampler == "ddim":
        required_sources.append(args.diffusion_checkpoint)
    else:
        required_sources.append(args.flow_denoiser_onnx)
    for value in required_sources:
        if not Path(value).is_file():
            print(f"emit_oracle_fixture: missing source {value}", file=sys.stderr)
            return 1
    if not 0 <= args.selected_plan_row < 33:
        print("emit_oracle_fixture: --selected-plan-row must be in [0, 32]", file=sys.stderr)
        return 1
    output = Path(args.out)
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        print(f"emit_oracle_fixture: output directory {output} is not empty", file=sys.stderr)
        return 1
    source_root = repo_root / "src"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

    import numpy as np
    import torch
    from mjlab.tasks.tracking.diffusion.noising import apply_clean_mask, clean_mask
    from mjlab.tasks.tracking.diffusion.replay_integration import (
        load_active_contract,
        load_denoiser,
        load_normalizer_bundle,
        load_vae_decoder,
    )
    from mjlab.tasks.tracking.diffusion.sampler import ddim_jump
    from mjlab.tasks.tracking.diffusion.state import WorldState, world_to_hybrid

    try:
        torch.set_grad_enabled(False)
        contract = load_active_contract(args.contract)
        normalizer = load_normalizer_bundle(args.normalization_bundle, contract=contract)
        loaded = None
        flow_session = None
        if args.sampler == "ddim":
            loaded = load_denoiser(
                args.diffusion_checkpoint,
                contract=contract,
                normalizer=normalizer,
                checkpoint_sha256=None,
                verify_projection_hashes=True,
                verify_contract_identity=False,
            )
        else:
            # The exported flow graph runs through ONNX Runtime, the same provider the C++
            # harness uses.  No torch checkpoint is loaded for the flow denoiser.
            import onnxruntime as ort
            flow_session = ort.InferenceSession(
                str(args.flow_denoiser_onnx), providers=["CPUExecutionProvider"]
            )
        vae = load_vae_decoder(
            args.vae_checkpoint,
            manifest_path=args.vae_manifest,
            repo_root=repo_root,
            member=args.vae_member,
            contract=contract,
            vae_checkpoint_sha256=contract.vae_sha256,
            device="cpu",
        )
        action_contract = _deployment_action_contract(args.vae_contract)
        if tuple(action_contract["joint_names"]) != tuple(vae.joint_order):
            raise OracleError("deployment contract joint order does not match the frozen VAE member")

        # Inputs are emitted at float32 precision (the C++ value type), and the reference
        # expected values are computed from those same float32 inputs.
        probe = build_world_states()
        world_state_values = {
            key: np.asarray([entry[key] for entry in probe], dtype=np.float32)
            for key in WORLD_STATE_ENTRY_SHAPES
        }
        world_window: dict = {
            "source": "synthetic_probe",
            "note": "no --world-motion supplied; the synthetic pelvis-consistent probe was used",
        }
        if args.world_motion is not None:
            motion_sha256 = world_motion.sha256_file(args.world_motion)
            if motion_sha256 != action_contract["motion_sha256"]:
                raise OracleError(
                    "reference motion sha256 does not match provenance.motion_sha256 "
                    f"({motion_sha256} != {action_contract['motion_sha256']})"
                )
            world_state_values = world_motion.load_reference_window(
                args.world_motion,
                tracked_body_indices=action_contract["tracked_body_indices"],
                start_frame=args.world_start_frame,
            )
            if not world_motion.root_body0_alias_ok(world_state_values):
                raise OracleError("reference window root does not alias D5 body slot 0")
            world_window = {
                "source": "frozen_reference_motion",
                "path": str(Path(args.world_motion).resolve()),
                "sha256": motion_sha256,
                "provenance_motion_sha256": action_contract["motion_sha256"],
                "start_frame": int(args.world_start_frame),
                "frames": [int(args.world_start_frame), int(args.world_start_frame) + CURRENT_ROW],
                "root_body_name": action_contract["root_body_name"],
                "root_body_index": int(action_contract["tracked_body_indices"][0]),
                "tracked_body_indices": list(action_contract["tracked_body_indices"]),
                "root_body0_alias_exact": True,
                "note": "reference poses are kinematic numeric test inputs, not measured history",
            }
        world_states_block = [
            {
                key: world_state_values[key][row].tolist()
                for key in WORLD_STATE_ENTRY_SHAPES
            }
            for row in range(world_state_values["root_position"].shape[0])
        ]
        raw_latents = np.asarray(build_raw_latents(), dtype=np.float32)
        alpha_bar = None if loaded is None else np.asarray(loaded.schedule.alpha_bars, dtype=np.float32)

        world_states = WorldState(
            root_position=world_state_values["root_position"],
            root_quaternion_wxyz=world_state_values["root_quaternion_wxyz"],
            root_linear_velocity=world_state_values["root_linear_velocity"],
            root_angular_velocity=world_state_values["root_angular_velocity"],
            body_positions=world_state_values["body_positions"],
            body_linear_velocities=world_state_values["body_linear_velocities"],
        )
        hybrid, _context = world_to_hybrid(world_states, center_index=CURRENT_ROW)
        hybrid = np.asarray(hybrid, dtype=np.float64)
        normalized_state = np.asarray(normalizer.normalize_state(hybrid), dtype=np.float32)
        normalized_latents = np.asarray(normalizer.normalize_latent(raw_latents), dtype=np.float32)
        if hybrid.shape != (9, STATE_DIM) or normalized_latents.shape != (8, LATENT_DIM):
            raise OracleError("reference hybrid state or latent history has the wrong shape")

        conditioning = _build_conditioning(numpy=np, root_angular_velocity=world_state_values["root_angular_velocity"])

        mask = clean_mask(current_index=CURRENT_ROW, state_dimension=STATE_DIM,
                          token_dimension=TOKEN_DIM, device="cpu")
        mask_batched = mask.unsqueeze(0).expand(1, -1, -1).clone()
        clean_tokens = torch.zeros((1, WINDOW_ROWS, TOKEN_DIM), dtype=torch.float32)
        clean_tokens[0, : CURRENT_ROW + 1, :STATE_DIM] = torch.from_numpy(normalized_state)
        clean_tokens[0, :CURRENT_ROW, STATE_DIM:] = torch.from_numpy(normalized_latents)

        rng = np.random.default_rng(args.noise_seed)
        initial_noise = np.asarray(
            rng.standard_normal((WINDOW_ROWS, TOKEN_DIM)), dtype=np.float32
        )
        if not np.isfinite(initial_noise).all():
            raise OracleError("explicit initial noise is not finite")

        samples: list = []
        x0_hats: list = []
        step_ids: list = []
        flow_levels = None
        sample = apply_clean_mask(torch.from_numpy(initial_noise).unsqueeze(0), clean_tokens, mask_batched)
        if args.sampler == "ddim":
            for source, destination in zip(loaded.grid.source_ids, loaded.grid.destination_ids, strict=True):
                if int(source) == int(loaded.schedule.clean_index):
                    raise OracleError("the denoiser must never be called at clean index 0")
                ids = _step_ids(torch, mask_batched, int(source))
                x0_hat = loaded.model(sample, ids)
                if x0_hat.shape != sample.shape or not torch.isfinite(x0_hat).all().item():
                    raise OracleError(f"denoiser output is invalid at source level {source}")
                samples.append(sample)
                x0_hats.append(x0_hat)
                step_ids.append(ids)
                jumped = ddim_jump(sample, x0_hat, schedule=loaded.schedule,
                                   source=int(source), destination=int(destination))
                sample = apply_clean_mask(jumped, clean_tokens, mask_batched)
            if len(samples) != 20:
                raise OracleError(f"DDIM executed {len(samples)} updates, expected 20")
        else:
            flow_levels = build_flow_grid(args.flow_max_level, args.flow_steps)
            graph_inputs = flow_session.get_inputs()
            float_input = next((node for node in graph_inputs if node.type == "tensor(float)"), None)
            int_input = next((node for node in graph_inputs if "int64" in node.type), None)
            outputs = flow_session.get_outputs()
            if float_input is None or int_input is None or len(outputs) != 1:
                raise OracleError(
                    "the flow denoiser graph must carry one float input, one int64 input and one output"
                )

            def run_flow_denoiser(sample_tensor, ids_tensor):
                prediction = flow_session.run(
                    [outputs[0].name],
                    {float_input.name: sample_tensor.numpy().astype(np.float32),
                     int_input.name: ids_tensor.numpy().astype(np.int64)},
                )[0]
                return torch.from_numpy(np.asarray(prediction, dtype=np.float32))

            scale = float(args.flow_max_level)
            for update in range(len(flow_levels) - 1):
                source = flow_levels[update]
                destination = flow_levels[update + 1]
                if source <= 0:
                    raise OracleError("the denoiser must never be called at source level 0")
                if destination >= source:
                    raise OracleError(
                        "flow updates must descend: destination level must be below source level"
                    )
                ids = _step_ids(torch, mask_batched, int(source))
                x0_hat = run_flow_denoiser(sample, ids)
                if x0_hat.shape != sample.shape or not torch.isfinite(x0_hat).all().item():
                    raise OracleError(f"denoiser output is invalid at source level {source}")
                samples.append(sample)
                x0_hats.append(x0_hat)
                step_ids.append(ids)
                # Frozen source rule (mjlab `euler_x0_update`, brief section 6): two divisions by
                # the same scale, evaluated in float32 in the order below, and no
                # `destination == 0` special case.  At destination zero the ratio is exactly zero,
                # so the general expression already returns x0_hat.
                ratio = ((torch.tensor(float(destination), dtype=sample.dtype) / scale)
                         / (torch.tensor(float(source), dtype=sample.dtype) / scale))
                stepped = ratio * sample + (1.0 - ratio) * x0_hat
                sample = apply_clean_mask(stepped, clean_tokens, mask_batched)
            if len(samples) != args.flow_steps:
                raise OracleError(
                    f"the flow sampler executed {len(samples)} updates, expected {args.flow_steps}"
                )
        if not torch.equal(sample[mask_batched], clean_tokens[mask_batched]):
            raise OracleError("fixed entries were not restored to the clean tokens")

        plan = np.asarray(
            normalizer.denormalize_latent(sample[0, CURRENT_ROW:, STATE_DIM:].numpy()),
            dtype=np.float32,
        )
        if plan.shape != (33, LATENT_DIM):
            raise OracleError(f"plan latent shape is {plan.shape}, expected (33, 32)")
        with torch.no_grad():
            action = vae.model.decode(
                torch.from_numpy(plan[args.selected_plan_row].reshape(1, LATENT_DIM)),
                torch.from_numpy(conditioning.reshape(1, CONDITIONING_DIM)),
            )
        if action.shape != (1, ACTION_DIM):
            raise OracleError(f"decoder action shape is {tuple(action.shape)}, expected (1, 31)")
        action_values = action.detach().to(torch.float64).numpy()[0]
        target = np.asarray(action_contract["action_offset"], dtype=np.float64) + \
            np.asarray(action_contract["action_scale"], dtype=np.float64) * action_values
    except OracleError as exc:
        print(f"emit_oracle_fixture: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - report frozen loading or inference failure explicitly
        print(f"emit_oracle_fixture: frozen loading or inference failed: {exc}", file=sys.stderr)
        return 1

    try:
        # `alpha_bar` sits between `latent_std` and `world_states` for the DDIM path, exactly as
        # before the flow lane, and is absent from the flow path (the Euler loop needs no schedule).
        # Keep that position: `oracle_fixture.json` is serialised in insertion order, so the key
        # order is part of the recorded `oracle_fixture_sha256`.
        input_block = {
            "state_mean": [float(value) for value in np.asarray(normalizer.state_stats.mean)],
            "state_std": [float(value) for value in np.asarray(normalizer.state_stats.std)],
            "latent_mean": [float(value) for value in np.asarray(normalizer.latent_stats.mean)],
            "latent_std": [float(value) for value in np.asarray(normalizer.latent_stats.std)],
            **({"alpha_bar": [float(value) for value in alpha_bar]}
               if args.sampler == "ddim" else {}),
            "world_states": world_states_block,
            "raw_latents": raw_latents.tolist(),
            "conditioning": conditioning.tolist(),
            "initial_noise": initial_noise.tolist(),
            "selected_plan_row": int(args.selected_plan_row),
            "action_scale": list(action_contract["action_scale"]),
            "action_offset": list(action_contract["action_offset"]),
        }
        expected_block = {
            "hybrid_states": hybrid.tolist(),
            "normalized_tokens": clean_tokens[0].numpy().tolist(),
            "clean_mask": {
                "state_clean": [
                    int(value) for value in mask[:, :STATE_DIM].all(dim=-1).to(torch.int64).tolist()
                ],
                "latent_clean": [
                    int(value) for value in mask[:, STATE_DIM:].all(dim=-1).to(torch.int64).tolist()
                ],
            },
            "step_ids": [ids[0].numpy().tolist() for ids in step_ids],
            "x0_hat": [value[0].numpy().tolist() for value in x0_hats],
            "samples": [value[0].numpy().tolist() for value in samples],
            "raw_latent_plan": plan.tolist(),
            "selected_action": [float(value) for value in action_values],
            "physical_target": [float(value) for value in target],
        }
        if args.sampler == "ddim":
            document = assemble_fixture(input_block=input_block, expected=expected_block)
        else:
            expected_block["final_tokens"] = sample[0].numpy().tolist()
            document = assemble_flow_fixture(
                input_block=input_block, expected=expected_block,
                sampler={"method": "euler_x0", "max_level": args.flow_max_level,
                         "steps": args.flow_steps, "levels": flow_levels},
            )
    except FixtureSchemaError as exc:
        print(f"emit_oracle_fixture: assembled fixture does not match the schema: {exc}", file=sys.stderr)
        return 1

    # Insertion order and the exact separator options are part of the recorded digest: keep
    # `json.dumps(document, separators=(",", ":"))` as it was before the flow lane (no
    # `sort_keys`), so the DDIM bytes and `oracle_fixture_sha256` are unchanged for identical
    # inputs.  The flow path uses the same serialisation.
    payload = json.dumps(document, separators=(",", ":")).encode("utf-8")
    report = {
        "output": str((output / "oracle_fixture.json").resolve()),
        "schema_version": document["schema_version"],
        "oracle_fixture_sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "sampler_method": args.sampler,
        "updates": len(samples),
        "selected_plan_row": int(args.selected_plan_row),
        "noise_seed": args.noise_seed,
        "noise_generation": "explicit numpy default_rng standard_normal, recorded in input.initial_noise",
        "comparison": {"atol": 1.0e-5, "rtol": 1.0e-5, "shared_seed_is_not_used": True},
        "world_window": world_window,
        "source": {
            "contract_sha256": _sha256(args.contract),
            "contract_identity": contract.identity_hash(),
            "normalization_bundle_sha256": _sha256(args.normalization_bundle),
            "statistics_sha256": getattr(normalizer, "statistics_sha256", ""),
            "vae_checkpoint_sha256": _sha256(args.vae_checkpoint),
            "vae_manifest_sha256": _sha256(args.vae_manifest),
            "vae_member": args.vae_member,
            "deployment_contract_sha256": _sha256(args.vae_contract),
        },
    }
    if args.sampler == "euler_x0":
        report["sampler"] = {"method": "euler_x0", "max_level": args.flow_max_level,
                             "steps": args.flow_steps, "levels": flow_levels}
        report["source"]["flow_denoiser_onnx_sha256"] = _sha256(args.flow_denoiser_onnx)
    else:
        report["ddim_updates"] = len(samples)
        report["source"]["checkpoint_contract_identity"] = loaded.contract_identity
        report["source"]["diffusion_checkpoint_sha256"] = _sha256(args.diffusion_checkpoint)
    try:
        output.mkdir(parents=True, exist_ok=True)
        (output / "oracle_fixture.json").write_bytes(payload)
        (output / "oracle_report.json").write_bytes(
            json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        )
    except OSError as exc:
        print(f"emit_oracle_fixture: cannot write {output}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
