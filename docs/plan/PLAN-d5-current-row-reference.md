# Plan — reference-sourced current row for the D5 denoising request

Status: plan, not implemented.  Branch `fxy/test/diffusion-gap`.

## Goal

Make the D5 lane's executed command follow the reference motion instead of the robot's own
measured pose.

The executed row is the plan's row 0, which is the window's current row (window row 8).  Today that
row carries the measured robot state, so the robot is commanded toward the pose it already holds.
That is the standing behaviour.

This plan feeds the reference motion's state into the current row on **every control frame**, not
only at the engagement.

## What stays as it is

- **The past rows (window rows 0..7).**  The shift register does not change.  The rows are seeded
  from the encoder/reference and are displaced one by one by real receipts.  After about eight
  control frames the past rows hold measured states.
- **The VAE decoder path.**  The 68-dim reference and the 99-dim conditioning come from
  `VaeTrackingAdapter::BuildRequest(sensor, ...)` and are built from the real sensor snapshot.  The
  decoder `Run(latent, conditioning, action)` and the owner `Step(snapshot.state, ...)` keep that
  conditioning.  The real robot state still reaches the decoder.
- **The phase search.**  `SelectRow` compares the *measured* state against the plan.  It must keep
  using the measured state, or the search would follow the reference and stop noticing reality.
- **The conditioning, sampler, schedule, model, gains, standing fallback, and timeouts.**

## Seams to change

| file | seam | change |
|---|---|---|
| `include/x2_rl_deploy_controller/hardware_config.h` | sim + hardware diffusion blocks | add `current_state_source: measured\|reference`, default `measured` |
| `src/hardware_config.cc` | both diffusion parsers, key whitelist | parse and validate the key; whitelist it |
| `src/hardware_runtime.cc` | the two `lane_config` sites (`:1258`, `:1291`) | propagate the flag |
| `include/x2_rl_deploy_controller/diffusion_runtime.h` | owner step/request signatures | carry an optional current-row override |
| `src/diffusion_runtime.cc` | `BuildRequest` `:2771`, guidance branch `:2812+` | use the override for `measured[kCurrentRow]` when present |
| `src/diffusion_controller_lane.cc` | `Step`/`PrepareStep` call sites, near `SeedReferenceHistory` `:701` | build the override from `impl.selected_reference` and pass it |
| `src/hardware_runtime.cc` | manifest assembly `:693` | add `diffusion_current_state_source` and `diffusion_current_state_frame` |

Two functions are named `BuildRequest`: the adapter's (unchanged) and the runtime's (changed).

## Frame selection

The current row must carry the reference state at the frame the executed row corresponds to.

Recommended rule: `reference_frame = accepted.source_frame + executed_row + 1`, offset by a new
config value `current_state_lead_rows` (default 0).  With `row = 0` this is the frame after the
matched one, so the command is the next reference pose.

Alternative rule, to record but not to prefer: advance with `control_tick − source_tick`.  It
ignores the executed row, so it drifts when the phase search jumps.

The lane computes the frame.  That keeps one authority, because the lane already owns
`impl.selected_reference` and `impl.selected_alignment`, and it already applies that transform in
`SeedReferenceHistory`.  Reuse the same transform; do not write a second one.

## Evidence

- Debug line, `X2_DEBUG=1`: `current row from reference frame N (option=reference)`.
- Manifest: `diffusion_current_state_source`, `diffusion_current_state_frame`.
- The planner dump already writes all 41 rows and `state_clean`, so the change is visible in the
  dump without new tooling.

## Tests

Add cases to **existing** test files; do not add a new test file.

- `tests/diffusion_runtime_tests.cc`: with the option on, the current row's state tokens equal the
  packed reference frame's state; the past rows, the latents, and the mask are unchanged; with the
  option off the request is byte-identical to today's.
- `tests/diffusion_runtime_tests.cc`: the phase search still matches on the measured state when the
  option is on.

## Validation sequence

1. `./build_controller.sh sim` and the host logic suite.
2. Headless sim, `history_state_source: reference`, `current_state_source: reference`, one-record
   dump.  Checks:
   - the record's current row equals the chosen reference frame (compare in the plan frame);
   - the past rows still become measured rows as receipts arrive;
   - `reference_frame` advance rate.  Expect a jump from 0.63 frames/s toward the reference clip's
     own rate.  This is the decisive observable.
   - `[phase] row=` stays 0; its **content** is what changes.
   - plan smoothness: adjacent-row cosine similarity must not collapse against today's median 0.905.
3. The 41-panel grid render, for a visual judgement of the future rows.
4. Hardware: not authorized by this plan.  The operator owns activation.

## Risks and limits

- **Internal inconsistency.**  The past rows become real while the current row is reference.  The
  denoiser sees a step between row 7 and row 8.  Measure plan smoothness; if it degrades, the
  available fallback is `history_init: encode_reference` for the past rows as well.
- **The robot is now driven toward the reference whatever its actual pose.**  This is the intent,
  and it is also the exposure.  Nothing pulls the reference and the robot together.
- **Divergence raises the phase search's job.**  The matched frame can jump.  Keep
  `phase_search_back_rows` as the guard, and keep the tilt latch, the 500 ms plan source-age limit,
  and the 100 ms action timeout.
- **Physical behaviour is not validated by this plan.**  Software validation only.

## Open questions

- Does the executed-row target read the plan row's state, or only its latent?  Confirm before
  relying on the current-row state to move the robot.
- Is the current row's latent left as the encoder's value?  If yes, state and latent disagree about
  the current row, and the sampler may average the two.
