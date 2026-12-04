# Plan: D5 history injection from the reference motion

Status: **proposed 2026-10-14 (+08), not implemented.**

## 1. Goal

The denoiser is heavily conditioned on the 8 past history rows. When a reference motion opens with a
waiting pose longer than the generated horizon (33 rows = 0.66 s), the model keeps generating waiting
rows and the closed-loop phase search locks around that pose. Seed the 8 past rows from the reference
motion itself at engagement, so the model starts from "the motion is already under way".

## 2. Frozen decisions (operator, 2026-10-14)

| item | decision |
|---|---|
| entry point | guided engagement only (`a+8`), with a selected reference motion |
| independence | the mode must not depend on any other feature: not on the estimator or measured-state source, not on phase selection, not on the standing fallback |
| injected frames | `F .. F+7`; the current row (`current_index = 8`) is `F+8` |
| row content | rows 0..7 pair the encoder latents with a 135-dim state whose source is a **config choice**: `measured` (trial A, default) repeats the measured state of the engagement; `reference` (trial B) takes the clip's world states for `F..F+7`. Row 8 carries the measured state with its latent generated, and is also the rebase origin. |
| clean mask | the injected rows stay **clean** (lowest noise level); the frozen mask shape is unchanged |
| lifetime | real command receipts displace the injected rows, all 8 within 0.16 s |
| alignment | the pivot moves from reference frame zero to frame `F` |
| failure | refuse the engagement and keep standing ownership |
| config surface | one new `history_init` value beside `zero_fill` and `noise_k1000` |

## 3. Structure and numerics: nothing new is designed

### 3.1 The window layout is mjlab's

`src/mjlab/tasks/tracking/diffusion/contract.py:134-136` freezes `past_steps = 8`,
`current_index = 8`, `future_steps = 32`, with `window_steps = past_steps + 1 + future_steps` and
`current_index == past_steps` asserted at construction. A window is `[t-8 .. t] + (t+1 .. t+32)`, so
the eight past rows are `[t-8 .. t-1]`. The operator's `F .. F+7` with the current row at `F+8` is
exactly this, with `current_index = F+8`.

Each row is a 135-dim physical state plus 32 latent channels, and the past latent rows carry the
**frozen VAE encoder's latent for that same frame** (`diffusion/storage.py:289`). Noise levels are
per row: history dropout sets `k_state` and `k_latent` to 1000 for the first `current_index` rows
(`diffusion/noising.py:211-224`, asserted in `tests/test_tracking_diffusion_trainer.py:43-44`). The
controller's clean mask is the inference-side encoding of that rule, so "stay clean" is the
training-faithful choice.

One deliberate difference from training, already in the running lane: at inference the current row
and the 99-dim conditioning are **measured**; training has only the demonstration.

### 3.2 The encoder input and the anchor error already exist

`VaeTrackingAdapter::BuildRequest` (`src/vae_tracking_adapter.cc:312-340`) already builds the whole
68-dim reference for one frame, including the measured anchor
(`ComputeMeasuredAnchorOrientation`) and the 6-wide error term:

```cpp
const Eigen::Matrix3f anchor_error =
    (measured_anchor.normalized().conjugate() * frame.anchor.normalized()).toRotationMatrix();
request->reference.insert(..., {anchor_error(0,0), anchor_error(0,1), anchor_error(1,0),
                                anchor_error(1,1), anchor_error(2,0), anchor_error(2,1)});
```

This is exercised by the running `a+6` VAE lane and backed by per-member `parity.json` fixtures, so
the rotation sense, the multiplication order and the field order are settled. That order is
deliberately *not* the D5 root rot6d order (`diffusion_numerics.h:16-17`), so **the injection must call
this builder rather than pack the 68 floats itself.**

`MotionReference` (`vae_tracking_adapter.h:15-27`) already holds per-frame `{q, dq, anchor}` and
supports `FrameAt(index)` and `SetEntryAlignment(robot_anchor)`; the VAE lane uses both. The only
thing missing is a caller that asks for frames `F..F+7` instead of "the current frame".

### 3.3 Where the per-member tables live, and what supplies the state rows

The D5 bundle's `vae_descriptor.json` is already **version 3 with eight members**, each declaring
`contract.json`, `motion.json` and `parity.json` under the paired VAE policy
`vae-x2-tennis-teachers-vendor-gains-dr-waist-kd4-v1/vgkNNN/...`. Those tables exist in that policy's
source directory (`vgk-8t-8192-nocov-nc`), one per member.

Verified locally on 2026-10-14: for all eight members the member motion frame count equals the
guidance clip frame count (453, 340, 320, 382, 354, 362, 331, 312) and the member contract's
`provenance.motion_sha256` equals the clip's `source_motion_sha256`. Same take, same frame indexing.
Each member table carries `q`, `dq` and `anchor_quat_wxyz`.

Division of labour depends on the state-source choice in item 6: the **member motion table** always
supplies `q`, `dq` and the anchor for the injected frames, and the **clip** supplies the member id and
the guidance keyframes. Under `history_state_source: reference` the clip additionally supplies the
135-dim history state rows (`frames[]`, with velocities); under `measured` it does not.

Two constraints follow. The declared paths resolve against the **policy store**, not inside
`vgk8-baseline`, so the paired VAE policy must be installed wherever the D5 lane runs, and a missing
table must be a refusal rather than an empty history. And the D5 bundle's `encoder.onnx` is not
byte-identical to the paired bundle's shared encoder (`ab0fcff6...` against `cfa6473e...`);
`diffusion_bundle.h` documents these as separate re-exports of the same source VAE, so compare
identity by `model_id`/`vae_identity`, never by bytes.

## 4. Work items

1. **Member motion resolution.** Parse the version 3 member list, resolve the selected member's
   `motion.json`, and load it with the existing `MotionReference` loader. Assert and refuse on
   mismatch: frames equal the clip's frame count, the contract's `provenance.motion_sha256` equals the
   clip's `source_motion_sha256`, `fps` agrees with the clip's `control_hz` at 50 Hz, and the joint
   order matches the D5 contract.
2. **Per-index reference build.** Add one entry to the adapter that builds the 68 floats for an
   explicit frame index using the existing body of `BuildRequest`. No new math and no new packing.
   The measured anchor is computed **once** at engagement, so the eight inputs differ only by the
   reference frame's own `q`, `dq` and anchor, and the error term is real and varies per frame.
3. **Eight encoder calls.** Call `BootstrapEncoderModel::Encode` for frames `F..F+7` with the same
   measured anchor, producing eight raw latents. The encoder session is already loaded in the owner
   process.
4. **Runtime seeding.** `DiffusionOwnerRuntime` gains
   `SeedHistoryFromReference(const WorldStateHistory& states, const RawLatentHistory& latents,
   std::string* error)`, which writes rows 0..7, sets `history_ready()` true and keeps
   `reference_commanding` false, exactly like the zero-fill start, and adds an evidence counter
   `injected_history_rows` separate from `absent_history_rows()`.
5. **Alignment at F.** `ComputeEngagementAlignment` pivots on frame zero today; add the pivot frame
   and use `F`. Keep `height_frame` semantics unchanged. Also parameterise the reference's entry yaw
   alignment: `MotionReference::SetEntryAlignment` derives a **yaw-only** rotation from
   `frames_[0].anchor` (`vae_tracking_adapter.cc:288-291`), so with the pivot at `F` it must use frame
   `F`'s yaw. Pitch and roll stay unaligned, so the anchor error remains real.
6. **Row content.** Rows 0..7 pair the eight encoder latents with 135-dim states whose source is
   selectable, so the two candidates can be compared without a code change:
   * `measured` (trial A, default): the measured engagement state, so the eight state rows are
     identical and the history's state channels say "standing still here" while the latent channels
     say "a motion is under way". The rebase is then a no-op and the clip is not needed for history
     at all.
   * `reference` (trial B): the clip's world states for `F..F+7` via `AlignReferenceFrame`, eight
     distinct rows that put the motion in the state channels too.

   Trial B is what training shows; trial A is the cheaper first experiment and tests whether the
   latent half of the history is the part that actually conditions the denoiser. The offline check in
   section 5 decides between them on evidence.
7. **Config and gate.** `history_init` gains the new value under both `sim.diffusion` and
   `hardware.diffusion`; unknown values stay refused. Add one sibling key for the state source,
   `history_state_source: measured | reference`, defaulting to `measured`. No other key, flag or
   feature is required for this mode. The guided engagement gate in
   `hardware_runtime.cc` currently accepts only `zero_fill`; add the new value and keep refusing
   `reference_pairs`. No other key, flag or feature is required for this mode.
8. **Console prompt.** In the existing `a+8` picker path, after the member is chosen, ask for the start
   frame: integer index, empty line takes the default, `-` cancels. Same thread as today's picker.
9. **Refusal policy.** Refuse and keep standing ownership, with one exact reason, when: the encoder
   fails, the member table is missing or mismatched, `F+7` exceeds the clip, or the alignment at `F`
   is invalid.
10. **Evidence.** Record `history_init`, the start frame, the pivot frame, `injected_history_rows`,
    the encoder identity, and how many injected rows remained when the first plan was accepted. Label
    the rows as injected, never as measured.
11. **Docs.** `README.md`, `REAL_ROBOT_DEPLOYMENT.md`, an `orchestration/` record, and the `NOW.md`
    entry.

## 5. Verification

No new test binaries; cases go into existing files.

| level | check | file |
|---|---|---|
| unit | the per-index build returns the same 68 floats as the existing current-frame build for the same frame index | `tests/diffusion_numerics_tests.cc` |
| unit | seeding makes history ready; the mask keeps the frozen shape; the first request's clean tokens carry rows 0..7; `Standby()` clears; `SetPolicyGeneration` does not carry; eight receipts displace all eight injected rows | `tests/diffusion_runtime_tests.cc` |
| unit | config parsing of the new value in both blocks; unknown values refused; the guided gate accepts it, still refuses `reference_pairs`, and no other flag changes behaviour | `tests/hardware_logic_tests.cc`, `tests/diffusion_integration_tests.cc` |
| offline | encode eight frames of one member, print the raw latents, then the first tick's decoded action; confirm the generated future rows move instead of holding the wait | script under `tools/diffusion_d5/` |
| offline | **A/B the two state sources**: run the same motion, start frame and seed with `history_state_source: measured` and `reference`, and compare the generated future rows (does the trajectory leave the waiting pose, and how far). This is the check that decides item 6. | same script |
| offline | **window parity against mjlab**: build the eight injected rows for one motion and frame index and compare state and latent channels against mjlab's own dataset window for the same motion and index | mjlab `diffusion/window_dataset.py` plus existing fixture tooling |
| sim | `./start_harness.sh`, sim lane with the new value, `a+8` with a start frame past the wait; confirm the manifest fields and that the executable row advances | operator runbook |
| hardware | only after the sim result, with the operator, standing fallback intact | operator |

Build gates: `./build_controller.sh sim --test`, `--check-config` on the new config, then the aarch64
cross build.

## 6. Cost and risk

* Eight encoder calls per engagement on the CPU, one time; measure and record.
* The injected rows are synthetic but clean, so the model treats them as measured. This is intended,
  and the evidence must say so.
* Alignment at `F` changes world placement for the injected prefix and the plan. Frame zero remains the
  default, so existing runs are unaffected.
* If a member's clip carries zero body velocities, the state rows under-condition the model; check
  numerically before wiring.
* The paired VAE policy becomes a runtime dependency of the D5 lane for this mode only.

## 7. Sequence

Member resolution and assertions (1) -> per-index build (2) -> encode (3) -> seeding (4) -> alignment
at F (5, 6) -> config and gate (7) -> prompt (8) -> refusal and evidence (9, 10) -> tests (5) ->
offline checks including the mjlab parity (5) -> sim end-to-end -> hardware with the operator ->
docs (11).

## 8. Out of scope

History depth, the existing `zero_fill` and `noise_k1000` semantics, the scheduler and lifetime
guards, the phase-search algorithm, the source-family runners and their one-step action history, and
the `a+7` unguided path, which keeps its current behaviour.

## 9. Open decisions for the operator

1. Per-run default start frame in the config, and its value: `0` keeps today's behaviour of starting
   inside the wait.
2. Whether to copy the eight member motion tables into the D5 bundle at package time instead of
   depending on the paired VAE policy being installed.
