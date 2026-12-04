# Plan: X2 diffusion guidance — reference keyframe inpainting

Date: 2026-10-11 (+08).
Status: implemented on 2026-10-11 (+08); focused software checks and one standing-to-guided-to-standing rehearsal pass.
Simulation installation authorized and completed on 2026-10-11 (+08); normal launcher preflight passes.
The isolated trial measured 46.426 accepted commands/s, below the configured 50 Hz target.
Evidence and limits: [implementation record](../../orchestration/2026-10-11/KEYFRAME-GUIDANCE-IMPLEMENTATION-20261011.md).
Source baseline: x2_docker `ca1b370` (changes remain uncommitted).
Scope: simulation-only implementation, focused validation, and the later explicitly authorized simulation installation. No hardware operation.
Live simulation requires the short trial budget described in section 9.

## 1. Goal and decisions

Start guided diffusion directly from the standing policy with `a+8`.
Do not require an unconditional `a+7` engagement.
Keep standing in control while the user selects a motion and diffusion prepares.
Transfer ownership only after the manager accepts a guided first action.

User decisions:

- Reuse the `a+6` reference-menu interaction: select an ID and press Enter.
- Start each selected reference at frame zero.
- Align reference horizontal position and heading once for the engagement.
- Preserve the reference ground height and subsequent displacement.
- Constrain reference frames `f+16` and `f+30` during denoising.
- Drop the `+30` constraint when that reference frame is out of range.
- Request standing when `f+16` is out of range.
- Make guidance easy to extend to velocity and position targets later.
- Keep tests focused. Do not add a general framework.

This follows BeyondMimic's sparse future-state conditioning principle.
Its reported example uses 0.2 s keyframe intervals, not this exact rolling schedule.
Source: [paper, motion inpainting and latent diffusion](https://arxiv.org/html/2508.08241v4).
The mjlab D4 implementation is the numerical reference, not new X2 validation evidence.

## 2. Operator behaviour

Keep the named-policy launcher: `./start_controller.sh --tracking-policy <name>`.
Keep `a+7` as the existing unconditional path.
Replace the old `a+8` activation acknowledgement with the guided-motion menu.

Initial supported sequence:

```text
standing -> a+8 menu -> select motion + Enter
         -> prepare guided diffusion while standing continues
         -> first guided action accepted -> guided diffusion
         -> reference f+16 out of range -> standing handover
```

- Require the standing policy to be the current manager owner.
- Refuse `a+8` during another handover, from another owner, or with a latched safety fault.
- Do not silently switch an active unconditional policy into guidance.
- Empty Enter cancels. Invalid IDs keep the menu open. Stop keys retain priority.
- Keep the selected mode explicit; opening the menu does not mutate the active task.
- A failed preparation leaves standing in control. It never falls back to unconditional diffusion.
- After an engagement, return to standing before selecting another motion.
- Preserve existing runner restart restrictions. Do not add automatic reload or recovery.

The menu lists verified reference assets for the selected diffusion bundle.
It does not start the VAE encoder or change the decoder, action contract, or gains.

## 3. Reference assets: required data change

`MotionReference::Frame` currently contains joint position, joint velocity, and anchor quaternion.
These fields cannot supply the complete 135-channel diffusion state.
Do not invent missing root displacement or body velocities from this table.

Add an optional, versioned `guidance_references` asset list to the diffusion bundle descriptor.
Each entry declares a display ID, member ID, relative asset path, and SHA-256 digest.
Old bundles without this list retain `a+7`; `a+8` explains that no guided references are installed.
Do not edit the source VAE descriptor or change its motion schema.

Use a compact JSON world-state table, loaded once before engagement.
Reuse the current JSON reader and bundle path/hash checks. Add no dependency.
Each reference declares:

- Schema version, member identity, source motion digest, and control rate.
- Exact tracked-body names and order from the selected model contract.
- Pelvis root position, wxyz quaternion, linear velocity, and angular velocity.
- Positions and linear velocities for the 20 tracked bodies.

Extend the existing bundle tooling with an opt-in export from the original motion NPZ files.
Reuse `tools/diffusion_d5/world_motion.py` for the body mapping and pelvis-root consistency rules.
Refactor its extraction helper minimally; preserve its existing nine-row oracle entry point.
Check association with the selected VAE member and source motion, not only compatible dimensions.

Initial restriction: references must be sampled at 50 Hz and contain at least 17 frames.
Refuse other rates. Do not add resampling in this feature.
Check shapes, finite values, valid quaternions, frame counts, body order, and root/body-zero consistency.
Use existing loader size/path bounds. No file reads in a control tick.
Export new candidate bundles; do not overwrite installed or frozen bundles during implementation.

## 4. Small guidance boundary

Add one ROS-free module: `diffusion_guidance.h` and `diffusion_guidance.cc`.
It owns reference validation, fixed alignment, target selection, and request conditioning.
Use plain value types and concrete functions. No plugins, registry, virtual hierarchy, or configuration language.

Keep three responsibilities separate:

1. **Guidance session:** selected immutable reference, alignment, and reference-clock origin.
2. **Request conditioning:** select targets for the request's source tick and fill clean state rows.
3. **Denoising:** consume that request's mask and clean values in the existing sampler.

Use a small mode enum with only `None` and `KeyframeInpainting` implemented now.
Keep loaded model identity separate from engagement guidance identity.
Guidance identity binds mode, reference digest, alignment, and the engagement boundary.
Per-request frame numbers and masks are request data, not a new policy generation on every tick.

The worker receives owned values, never reference pointers or controller callbacks.
Existing `clean_tokens` and `clean_mask` already carry the hard constraints.
Extend task-mode serialization and validation explicitly; do not weaken unknown-mode rejection.
Bind results to the originating request and guidance engagement through the existing request/generation checks.
Clear previous plans and pending work when a new engagement starts.
Late results from a previous engagement must not become commands.

Future velocity/position objectives can add task data beside this boundary and a denoising update.
Do not force partial objectives into a full-state hard mask.
Do not implement gradient guidance, unused objective types, or empty extension callbacks now.
ONNX gradient support is a separate future design question.

## 5. Startup, alignment, and clock

Install the selected guidance before warmup and preparation can issue planner requests.
Reuse zero-filled missing history. Do not run a reference VAE rollout.
All actionable preparation plans must already contain the selected keyframe constraints.
Warmup output remains discarded and exempt from the source-age check.
CUDA initialization stays at controller launch, before engagement.

Capture one coherent measured snapshot for the engagement alignment after the menu selection.
The robot remains under standing control during preparation.
Align the clip's frame-zero horizontal pelvis position and yaw to that snapshot.
Rotate orientations and velocities consistently; translate positions only.
Keep this alignment fixed throughout preparation and active execution.
This avoids moving targets whenever the robot deviates.

Preparation uses reference frame zero and does not advance the reference clock.
Set the active clock origin `t0` when the manager accepts the first guided action.
After that, `f = control_tick - t0`; do not count planner completions or evidence CSV rows.
Missed planner completions do not pause the reference.

Preparation requests retain their original source ticks, timestamps, and horizons.
Do not retag a held plan as fresh when ownership transfers.
Each preview binds its frame-zero targets to its own source tick.
After commitment, new requests use the active clock origin.
The first accepted preview can use a later valid plan row under the existing asynchronous rules.
This is not a guarantee that the physical robot is at reference frame zero at handover.

For active request source tick `s`, compute `f = s - t0` once.
Capture both targets in the same immutable request.
Convert them using that request's measured center position, yaw, and linear velocity.
Use each target row's own root yaw for its body-relative features.
Reuse the numerical packing equations and frozen statistics; do not duplicate a different state convention.
Add a single-row packing helper if necessary and reuse it for measured and target rows.

## 6. Inpainting rules

The current row is window row 8. Future offsets map as follows:

| Target | Reference index | Window row | Time ahead |
| --- | --- | --- | --- |
| Near | `f+16` | 24 | 0.32 s |
| Far | `f+30` | 38 | 0.60 s |

For each active target:

- Fill the complete normalized 135-state slice.
- Set its state clean bit and state noise ID to zero.
- Leave its 32-latent slice unknown at the current denoising level.
- Restore fixed state values before the first denoiser call and after every DDIM update.

Preserve measured history/current constraints. Never append reference states to measured history.
Decode generated latents with fresh measured 99-channel conditioning, as before.
Keep the same 20 DDIM updates, schedule, random-number sequence, and decoder.

The current sampler rejects every mask except `FrozenCleanMask()`.
Replace that check with a narrow validation rule:

- Required history/current bits cannot be cleared.
- Future latent bits cannot be set.
- Keyframe mode permits complete future-state rows to be fixed.
- Unguided mode still requires the exact original mask.

Use the validated request mask for step IDs and every clamp.
The sampler should not contain menu IDs or the hardcoded offsets 16 and 30.
The guidance module selects those offsets; the sampler handles complete state-row conditions.

## 7. Endpoint and cleanup

For `N` reference frames, valid indices are `0..N-1`:

| Condition | Action |
| --- | --- |
| `f+30 < N` | Use both constraints |
| `f+16 < N <= f+30` | Use only the near constraint |
| `f+16 >= N` | Request standing once |

Request standing at `f = N-16` through the existing manager handover path.
Reuse the automatic endpoint handover pattern, not a manual switch that requires near-stillness.
Do not delay the endpoint until a velocity gate passes.
Do not clamp an out-of-range reference index to the final frame.

Stop issuing new diffusion plans when the endpoint handover starts.
Do not issue an empty-guidance continuation if standing has not taken ownership yet.
The current owner may use only its already-valid guided plan during handover.
If that plan expires before handover succeeds, retain the existing safety behaviour.
After standing takes ownership, clear guidance state and release the lane through existing lifecycle handling.
Stop/reset also clears pending selection, reference clock, and alignment.
No new synchronous worker wait belongs in the successful endpoint tick.

The final 16 reference frames are intentionally not played through as current frames.
The request occurs approximately 0.32 s early; handover completion time is not guaranteed.
A smooth physical transition is not established by this endpoint rule.

## 8. Implementation order

1. **Assets and pure guidance logic.** Export/load full-state references. Add alignment, target selection, and packing.
2. **Runtime and sampler.** Add the guidance session, request conditioning, explicit task mode, and validated variable mask.
3. **Operator path.** Reuse the menu parser. Wire standing-only `a+8`, guided preparation, clock commitment, and standing endpoint.
4. **Focused validation and documentation.** Run only the checks below. Document launcher/menu behaviour and evidence limits.

Primary boundaries:

- `include/.../diffusion_guidance.h`, `src/diffusion_guidance.cc` — new small module.
- `diffusion_bundle.{h,cc}`, `tools/diffusion_d5/` — reference assets and export.
- `diffusion_types.h`, `diffusion_runtime.{h,cc}` — session/task/request plumbing and serialization.
- `diffusion_numerics.{h,cc}`, `diffusion_planner_worker.cc` — packing, mask validation, sampler use.
- `diffusion_controller_lane.{h,cc}`, `diffusion_lane_backend.cc` — guidance before preparation and lifecycle.
- `hardware_runtime.{h,cc}` — menu, standing admission, clock commitment, endpoint request.
- `diffusion_runner.{h,cc}` — only the small hooks needed for first-action commitment and endpoint integration.

Do not use this feature to reopen the closed runner refactor or add unrelated fault/restart work.

## 9. Minimal tests and acceptance

Use existing test binaries where practical. Add one small pure guidance suite only if needed.
Do not add a broad mutation campaign or duplicate the old acceptance suite.

Four focused test groups:

1. **Reference/frames:** one asymmetric translation/yaw/velocity fixture; correct body mapping and normalization;
   reject missing/full-state mismatch and non-50-Hz reference. Check `N-31`, `N-30`, `N-17`, and `N-16` boundaries.
2. **Sampler:** an instrumented denoiser sees fixed states at rows 24/38 and zero state IDs on every call;
   future latent IDs stay noisy. Check one-target mode and same-noise unguided parity. Reject an altered history mask.
3. **Lifecycle:** standing continues during menu/preparation; no unconditional candidate is published;
   frame zero stays frozen during preparation; active ticks advance the reference; endpoint requests standing once.
   Include cancellation/reset and one old-generation completion in the same focused scenario.
4. **Asset/worker bridge:** export and load one reference, pass its guided request through the real serialization path,
   and confirm worker acceptance. Reject a bad digest or unknown mode. Reuse existing fixture machinery.

Run the affected suites once, fail-fast, with bounded timeouts and preserved exit status.
After implementation is authorized, build the controller once and run one short monitored simulation rehearsal.
Use one selected reference and inspect start, two-to-one keyframe removal, and standing handover.
Choose the shortest suitable clip; agree the trial budget before launch.
No repeated trials or quality tuning are part of this plan.

Acceptance means correct conditioning, command ownership, endpoint behaviour, and cleanup.
It does not mean exact physical tracking, better stability, or improved policy quality.
No model retraining, gain changes, hardware operation, Git commit, or push is included.
Shared simulation installation was authorized separately after validation; see the implementation record.

## 10. Sources

- [Runner structure review](../../orchestration/2026-10-11/DIFFUSION-RUNNER-STRUCTURE-REVIEW-20261011.md).
- [Existing D5 controller plan](PLAN-diffusion-d5-controller.md), historical unguided scope.
- [mjlab D4 keyframe specification](../../../mjlab/docs/plans/beyondmimic_diffusion_d4_keyframes_pose_guidance.md).
- mjlab `src/mjlab/tasks/tracking/diffusion/inpainting.py` and `state.py`.
- X2 `tools/diffusion_d5/world_motion.py` and the existing numerical oracle fixtures.
