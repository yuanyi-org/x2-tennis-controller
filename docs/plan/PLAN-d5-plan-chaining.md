# Plan: D5 plan chaining with a frozen root frame

Status: T1 (config keys), T2 (frozen frame) and T3 (chaining) implemented 2026-10-15 (+08),
uncommitted and green. A simulator trial and the seam measurement are NOT run.
Repo: `x2_docker`, branch `fxy/test/diffusion-gap`. Product package:
`x2_controller/x2_rl_deploy_controller`.

## Goal

Make the conditioning of successive diffusion plans one continuous trajectory instead of a
fresh window built from measurements, so the seam between plans stops injecting a step into the
generated plan and into the decoded action.

## Why the frozen frame is part of the scheme

`HybridStatePacker::NormalizeWorldStateRow` (`src/diffusion_numerics.cc:624`) expresses every
window row against ONE frame, the `rebase` frame, which `Pack` computes from row 8 (the current
row) on every request:

    rebase = {position, linear_velocity, yaw of measured_states[kCurrentRow]}

Consequence: the origin moves with the robot, so the same physical row carries a different root
block in every plan. Copying plan `i` rows into plan `i+1` while the origin moves would inject an
offset equal to the robot's displacement since the previous plan, that is, it would create the
discontinuity the scheme removes. A frozen frame makes the copy exact.

Which parts of the row depend on the frame:

| Part of the 135-D row | Dims | Frame |
|---|---|---|
| root position | 0..2 | rebase |
| root relative rotation (Rot6D) | 3..8 | rebase |
| root linear velocity | 9..11 | rebase (minus rebase linear velocity) |
| root angular velocity | 12..14 | rebase yaw, no subtraction |
| joint positions / velocities | 15..76 | body frame, frame-free |
| 20 body blocks | 77..135 | each row's own root and yaw, frame-free |

So only the root block (15 dims) moves when the frame moves.

## Settled design

- New history mode: `history_init: plan_chain`, a value of the existing
  `sim.diffusion.history_init` / `hardware.diffusion.history_init` key. It sets TWO flags,
  `plan_chaining` and `zero_fill_history`. Reason: at the first request of an engagement no
  previous plan exists, so the chaining cannot seed rows 0..7 and they are absent. The zero-fill
  start is then the same defined history the hardware default already uses, and it needs no command
  ownership before the first planned action, so the four hardware fail-closed gates pass unchanged
  and no gate is relaxed.
- New key `clamp_ratio`, floating point, default `0.9`, valid range `[0, 1)`. A value outside
  the range is refused. `1.0` is refused: with a stalled phase match a blend of 1 is a fixed
  point (the same conditioning produces the same plan, which matches the same row again).
- New key `plan_frame_origin`, one of `frozen` or `per_plan`.  Selectable independently of
  `plan_chain`: an absent key freezes the frame only with `plan_chain` (the behaviour before the
  key existed), an explicit `frozen` freezes it whether or not chaining is on, and `per_plan`
  never freezes.
- New key `cycle_trace_records`, integer, default `10` at the time of this plan. It makes the
  existing `X2_DEBUG` cycle trace long enough to measure a whole run. The default became `512` on
  2026-10-22 (10.2 s at 50 Hz, 28.5 MB per record); see the operator notes.
- When chaining, a request seeds rows 0..7 from the previous accepted plan rows `[r-8 .. r-1]`
  verbatim, state and latent, and row 8 state as

      row8 = clamp_ratio * plan[r] + (1 - clamp_ratio) * measured

  The row 8 latent stays unknown, so the sampler generates it.
- `r` is the row of the accepted plan that the scheduler executed at the previous control tick.
  Guided engagement: the phase-matched row. Unguided: the tick-derived row.
- `plan_frame_origin: frozen` uses one rebase frame for the whole engagement, taken from the
  first request's current row. `per_plan` keeps the origin at row 8 as today and transforms the
  copied rows into it: a translation plus a yaw rotation of the root block only.
- The frozen frame must be used by every packing site: the request window, the guidance target
  rows and the world context, which all receive the frame `Pack` reports. The decode conditioning
  needs no frame: it is the body-frame 99-D observation (projected gravity, gyro, 31 joint
  positions, 31 joint velocities, previous action) built in `vae_tracking_adapter.cc:323`, so it
  carries no rebase frame. The VAE latents are therefore frame-free and a copied latent stays
  valid. The safety supervisor, the freshness gates and the world-state provider keep the real
  measured root.
- A reset or a new engagement starts a new frozen frame.
- Edge cases as implemented: the first request of an engagement chains nothing and carries the
  zero-fill history; the chaining block is SKIPPED when the executed row is inside the history
  region (`r < 8`), so those cycles keep the zero-fill history and report `chained=false`; a source
  row outside the stored window is left as the packer wrote it, which in this mode is the zero-fill
  token, not a measurement; a chained row stays clean in the mask and is marked PRESENT, not
  synthetic, so the zero-fill token path leaves it alone.
- The cycle trace reports the chaining fields: `chained`, `chain_row` (the executed WINDOW row;
  `chosen_row` stays plan-relative), `clamp_ratio` and `plan_frame_origin`.
- The first window is zero-fill and each replan shifts the copied range by the elapsed ticks, so the
  zero rows leave the window after about four replans.

## Code sites

- Row packing and the 135-D convention: `src/diffusion_numerics.cc:506` (`Pack`),
  `:624` (`NormalizeWorldStateRow`). `HybridRebaseFrame` is at
  `include/.../diffusion_numerics.h:109`; the `Pack` signature is at `:159`.
- Accepted plan storage: `src/diffusion_runtime.cc:1842` (`has_accepted`), `:2585`
  (`raw_latents`), `:2607` (per-row states), `:2613` (`accepted = plan`), `:2431`, `:3123`,
  `:3230` (resets).
- Selection: `SelectRow` and the consumption path around `:2667`..`:2756`; the decode call is
  `:3926`, the request build is `:2851`.
- Runtime configuration: `include/.../diffusion_runtime.h` (`DiffusionRuntimeConfig`),
  `include/.../hardware_config.h`, `src/hardware_config.cc`, `src/hardware_runtime.cc` (two
  wiring sites, hardware and simulation blocks),
  `include/.../diffusion_controller_lane.h` and `src/diffusion_controller_lane.cc` (`Start`).

## Tasks

Serial. Each task is one subagent, scoped to its own files, and must not commit or deploy.

- **T1 config.** Four keys plus the `plan_chain` value, validation, the `hardware.diffusion`
  unknown-key whitelist, both blocks, the lane and runtime wiring, new cases in the existing
  config test file, and the new arm config `x2_sim_diffusion_plan_chain.yaml`.
- **T2 frozen frame.** The packer override, the capture at the first request of an engagement,
  the reset path, and every packing site including the decode conditioning, with new cases.
- **T3 chaining.** The executed-row capture, the seed of rows 0..7 and row 8, the `per_plan`
  transform, the trace fields, and new cases.

T2 and T3 both touch `src/diffusion_runtime.cc`, so they run in this order.

## Acceptance

- A1: the four keys parse in both blocks; bad values are refused with a clear message;
  `--check-config` passes on the new arm config.
- A2: one frame per engagement; the body blocks do not change when the frame is frozen; the
  current row's root block equals the displacement from the frozen origin; a reset clears it.
- A3: the eight chained rows equal the previous plan rows exactly; the blend matches at
  `clamp_ratio` 0 and 0.9; the mask keeps chained rows clean; the first request chains nothing.
- A4 (parent): build clean, all three test binaries exit 0, a simulator trial runs with the new
  arm, and the seam metric is computed over a full run.
- Not measured: hardware behaviour, and whether the seam improves. Those are measurements, not
  claims.

## Risks

- R1 out of distribution: with a frozen origin, row 8's root block holds the displacement since
  the engagement start, a value that channel never held in training. Scope: 3 position dims and 3
  velocity dims of 135, and the action is 31 joint targets, which are translation-invariant.
  Mitigation: the `per_plan` variant, and measurement.
- R2 stall: `clamp_ratio` below 1 keeps the measurement in the blend.
- R3 frame coupling: RESOLVED by inspection during T2 (2026-10-15). The decode conditioning is
  frame-free, so a copied latent cannot be read in a frame other than the one it was generated in.
- R4 alignment: the guidance alignment must be consistent with the frozen origin.
- R5 precedence: the guidance block runs after the chaining stage, so `current_state_source:
  reference` overwrites the row-8 blend. The arm config keeps the measured current row, so the
  blend applies. The interaction is unspecified, not measured.
- R6 validation coverage: `plan_frame_origin: frozen` is the exercised path. `per_plan` is exercised
  only through the test stub's reported yaw, not through the real packer.

## Out of scope

The reference-timeline discontinuity (plan coverage 0..40, then 48..88, then 73..113, with the
executed clip frame jumping 29 and 40 frames in single ticks), the per-tick phase-jump bound, the
aarch64 package, and any hardware deployment.

## Verification commands

    cd /home/agiuser/projects/x2_docker && ./build_controller.sh sim
    docker exec x2-humble bash -lc 'cd /home/dev/ws/build/x2_rl_deploy_controller && \
      ./x2_diffusion_runtime_tests \
      /home/dev/ws/build/x2_rl_deploy_controller/x2_diffusion_planner_fixture /tmp/x2chain.s'
    docker exec x2-humble bash -lc 'cd /home/dev/ws/build/x2_rl_deploy_controller && \
      ./x2_diffusion_numerics_tests'
    docker exec x2-humble bash -lc 'cd /home/dev/ws/build/x2_rl_deploy_controller && \
      ./x2_hardware_logic_tests'

The runtime test fixture path must be absolute. A relative path yields 7 spawn failures.
