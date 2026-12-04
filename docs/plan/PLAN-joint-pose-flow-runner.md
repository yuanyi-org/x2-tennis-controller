# Joint-pose flow runner — implementation plan

Date: 2026-10-23 (+08).
Status: implementation plan only. No controller code written, no build, no simulation,
no hardware.
Base: `fxy/test/flow-runner` @ `77d44e4`, one unrelated modified config
(`config/hardware/x2_sim_diffusion_gpu_phase.yaml`), which this plan does not touch.
Upstream design: mjlab `docs/plans/x2_joint_pose_flow_closed_loop_handover.md` (design
analysis, controller not started). This plan replaces that document's section 5 ("the
loop that must be built") with a controller-side loop. Its sections 6 to 9 are superseded
where noted in "What this plan changes about the mjlab plan".

## 1. Goal

Run one closed loop inside the x2_docker controller:

1. Read the measured state from the HAL every 50 Hz tick.
2. Every K ticks, denoise one 41 x 68 joint-pose flow window from the last 8 measured rows.
   The model conditions on window rows 0 to 7 and generates rows 8 to 40; row 8 is the
   current row and is a model output, not a copy of the measurement.
3. Install the generated rows as the tracker reference.
4. Let the frozen reference-free tracker convert the reference into an action every tick.
5. Send that action through the existing command pipeline.

The denoiser never produces an action. The action comes from the tracker.

## 2. Decisions of record

| # | Decision | Consequence |
|---|---|---|
| 1 | The tracker is the reference-free multi-motion teacher export, 226-wide, `motion_lookahead_steps = 10`. Not a specialist. | Only a reference held outside the graph can be replaced. The specialists stay untouched. |
| 2 | K is configurable, default 16 ticks (320 ms). The reference holds the last installed row between regenerations. | Row 8 is the generation tick and rows 9 to 40 are 32 future ticks, so the last tick that still has `t + 10` installed is the generation tick plus 22. K must therefore stay at or below 22; the default 16 leaves 6 ticks (120 ms) for the regeneration to land. |
| 3 | 6 Euler steps. No runtime override. | Matches the project decision in `mjlab/scripts/experiments/flow_onnx_latency/README.md`. |
| 4 | Anchor orientation comes from torso FK: root orientation composed with the waist chain (`pelvis * Rz * Ry * Rx`). | Reuses `ComputeX2TorsoOrientation`. No root-only approximation. |
| 5 | Engagement history is 9 measured ticks collected during preparation: 8 rows become window rows 0 to 7, and the 9th supplies the centre heading frame. | About 180 ms of measured history before the first denoise. |
| 6 | Arm key is `a`+`7`, dispatched by the selected bundle family. | No new console key. `a`+`3` to `a`+`9` are taken. |
| 7 | Do not add a launch-mode guard for this family, and do not audit launch mode. | The descriptor has no `simulation_only` field and the loader gains no state-source or hardware check. The existing safety shell, freshness gates and operator procedure are the only limits. Acceptance work in this plan still runs in simulation only. |

## 3. What already exists and must not be rebuilt

| Need | Existing owner | Path |
|---|---|---|
| `[obs] -> [actions]` ONNX with no `time_step` input | `OrtPolicyEngine`, kind `kActionOnly` | `src/ort_policy_engine.cc:140` |
| Tracker metadata parse (joint names, gains, action scale, term order and scale) | `ParsePolicyMetadata` | `src/policy_adapter.cc` |
| Anchor contract resolve from `anchor_body_name` / `body_names` | `ResolveAnchorContract` | `src/anchor_contract.cc` |
| Measured anchor orientation from pelvis IMU plus waist FK | `ComputeMeasuredAnchorOrientation` | `include/.../anchor_contract.h:136,154` |
| Torso orientation from a root quat and `[yaw, pitch, roll]` | `ComputeX2TorsoOrientation` | `src/x2_kinematics.cc` |
| 20-body FK from 31 hinges (scoring only) | `ComputeTrackedBodyState` | `src/x2_body_kinematics.cc` |
| Action to joint command, gains, previous-action history | `SourceRunnerBase::BuildPolicyCandidate`, `JointCommandPipeline` | `src/source_runners.cc` |
| Runner lifecycle, receipt, standby, retire, preparation thread | `SourceRunnerBase` | `src/source_runners.h` |
| Family host seam, arm-key dispatch, registration table | `PolicyFamilyHost`, `RegisteredPolicyFamilyHosts` | `src/policy_family_registry.cc` |
| Per-tick measured context for every registered runner | `FeedManagerObservations` -> `BuildManagerObservation` -> `AdapterObsContext` | `src/hardware_observation.cc:60,239` |
| Euler x0 level grid | `FlowGrid`, `BuildFlowGrid` | `include/.../diffusion_flow_grid.h:74` |
| Euler x0 update formula (`ratio*sample + (1-ratio)*x0_hat`) | `RunEulerFlowSampler` | `src/diffusion_numerics.cc:898` |
| Reference table file format (`q`, `dq`, `anchor_quat_wxyz`, 50 Hz) | `MotionReference::Load` | `src/vae_tracking_adapter.cc:250` |
| Bundle closure pattern (hash, path containment, duplicate refusal) | `LoadDiffusionBundleClosure` | `src/diffusion_bundle.cc` |
| Asynchronous denoiser off the manager thread | `SpawnedPlannerExecutor` + sealed-memfd worker | `src/diffusion_planner_worker.cc` |
| 6-step latency evidence on the robot PC | measured, TensorRT, clock locked, 15.82 ms median, 25.5 ms p90 | `mjlab/scripts/experiments/flow_onnx_latency/README.md` |

The reference-free tracker needs no body positions, no world state and no state estimator.
Its seven actor terms sum to 226 = 62 + 62 + 6 + 3 + 31 + 31 + 31. The controller has no
terminations and no rewards, so the z-only position guards that need body heights do not
exist here.

## 4. What this plan changes about the mjlab plan

| mjlab plan section | Change here |
|---|---|
| 5, install generated rows into `command.motion` | Not needed. The reference is a controller-side frame table. There is no command object, no anchor cache and no metric accounting to mutate. |
| 6, regeneration period K | K is a bundle/config value, default 16; the hold-last-row rule is fixed. |
| 7, frame continuity | Each regeneration composes the generated root row with the measured world heading at that instant. The heading delta per regeneration is logged and bounded. |
| 9, build a reference by forward kinematics, root height by ground contact, root x/y at origin | Reduced to the anchor quaternion only. Root height and root x/y are not observable inputs anywhere in the tracker, so they are not computed. |
| 10, open questions | Answered by decisions 1 to 7, except the pass criterion, which stays open (section 9). |

## 5. Architecture

```
HAL (50 Hz)
  │
  ├─ AdapterObsContext: pelvis_quat_w, robot_anchor_quat_w, joint_pos, joint_vel, ang_vel, prev_action
  │
  ├─ history ring (9 rows, gap-checked)                 ← filled every tick, manager thread
  │
  ├─ regenerator thread (every K ticks, latest request wins)
  │     EncodeMeasuredWindow → 41x68 normalised window
  │     JointPoseDenoiserModel × 6 Euler steps → x0_hat[41,68]
  │     denormalise → q(31), dq(31)
  │     rot6d → quaternion, compose measured heading
  │     ComputeX2TorsoOrientation → anchor quat per row
  │     install rows 8..40 into GeneratedReference
  │
  └─ every tick, manager thread
        GeneratedReference::FrameAt(t), FrameAt(t+10)
        BuildJointPoseObservation → obs[226]
        tracker ONNX ([obs] -> [actions]) → raw action
        JointCommandPipeline → JointCommand candidate
```

Two reference sources behind one interface:

| Source | Use | Implementation |
|---|---|---|
| `generated` | the lane | denoiser thread above |
| `recorded` | the mandatory control arm (mjlab plan section 11) | `MotionReference` over a bundled `mjlab-vae-motion` v2 JSON |

Both answer `FrameAt(absolute_index)`. The control arm costs no second loop and no second
runner. It is the same code path with the generator disabled.

## 6. Bundle layout

`<policy_store>/<name>/descriptor.json` plus assets, as for the D5 families.

```
{
  "family": "joint_pose_tracking",
  "schema_version": 1,
  "task": { "denoiser_identity", "tracker_identity", "dataset_identity",
            "source_revision_x2", "source_revision_mjlab", "mode": "generated_reference" },
  "dimensions": { "channels": 68, "window": 41, "past": 8, "lookahead_steps": 10,
                  "joint": 31, "action": 31, "observation": 226,
                  "control_period_seconds": 0.02 },
  "channel_layout": { "root_rot6d": [0, 6], "joint_positions": [6, 37],
                      "joint_velocities": [37, 68] },
  "sampler": { "method": "euler_x0", "max_level": N, "steps": 6, "levels": [7 integers] },
  "regeneration": { "period_ticks": 16 },
  "assets": {
    "denoiser_onnx":          { "path", "sha256" },
    "reference_stats_json":   { "path", "sha256" },
    "tracker_onnx":           { "path", "sha256" },
    "recorded_reference_json":{ "path", "sha256" }        // optional, control arm
  },
  "defaults": { "max_source_age_seconds": 0.5, "history_gap_ticks": 2,
                "exhaustion_fallback_ticks": 20, "yaw_jump_warn_deg": 15.0 }
}
```

Deliberate omissions, each of which removes a second source of truth:

- No `action_contract` block. The tracker ONNX metadata already owns joint names, default
  positions, gains, action scale, term order and term scale.
- No `statistics` block for the 135-D world state. The lane has no state-vector statistics.
  `reference_stats_json` holds exactly `mean[68]` and `std[68]`, copied from the dataset's
  `projection.npz` by the export tool, because `stats.json` alone does not hold the values.
- No `simulation_only` field (decision 7).

Refusals the closure must implement, mirroring `diffusion_bundle.cc`: a declared hash that
does not match the bytes; a path that escapes the bundle; two assets that alias one file; a
`sampler` whose `levels` do not equal `BuildFlowGrid(max_level, steps)`; a sampler that is
not `euler_x0`; `steps != 6`; `period_ticks < 1`; `period_ticks + lookahead_steps > window - past - 1`
(that is, `period_ticks` above 22 for this contract);
a tracker ONNX whose declared `motion_lookahead_steps` does not equal `lookahead_steps`.

## 7. Tasks

Two phases. Phase 0 is J1 to J4: the reference-free tracker driven by a recorded clip. It
is a usable deliverable on its own and it is the control arm of the final comparison. Phase 1
is J5 to J9: the denoiser, the generated reference and the paired acceptance run. Phase 1
depends on Phase 0 and on the mjlab export tool (J8).

Each task is independently reviewable. The acceptance column is the gate. A task that
changes a shared file must leave that file's own tests unmodified and passing.

### J1 — family identity and registration (small)

Add `PolicyFamilyId::JOINT_POSE_TRACKING = 6` and the matching
`HardwareRuntime::ActivePolicy` value, owner name `joint_pose`, label
`joint_pose_tracking`. Every `switch (PolicyFamilyId)` and every `ActivePolicy` switch gains
its case; the `-Wswitch` warning is the checklist. Add the family to `ActiveMetadata`,
`ActiveIsMotionPolicy`, `ActiveGainMultiplier`, `SyncActivePolicyFromManager`,
`OwnerAcceptedRawAction` and `FeedManagerObservations`. The family deliberately does not join
the `cache_input` gate in `hardware_observation.cc:213`: its measured history ring is filled
inside its own `BuildObservation`, so neither the VAE cache nor the D5 observation cache is
needed.

Files: `policy_family_owner.h`, `policy_catalog.{h,cc}`, `hardware_runtime.{h,cc}`,
`hardware_observation.cc`, `policy_loader.cc` (family resolution).

Acceptance: `-Werror` clean with no `-Wswitch`; a joint-pose descriptor resolves to the new
family and reports `joint_pose_tracking`; every existing family's `--list-policies` output
is unchanged.

### J2 — bundle closure

New `joint_pose_bundle.{h,cc}`: descriptor parse, structural validation, asset load with
hash and containment checks, `FlowGrid` rebuild from `sampler`.

Files: new `include/.../joint_pose_bundle.h`, `src/joint_pose_bundle.cc`, `CMakeLists.txt`,
`policy_loader.cc` (one branch), `policy_loader.h` (a `LoadedPolicy::joint_pose` slot).

Acceptance: `x2_joint_pose_bundle_tests` accept and refuse cases above; a real bundle
(recorded arm only) loads and `--check-config` passes.

### J3 — reference-free tracker (Phase 0 core)

New `JointPoseReferenceAdapter : PolicyAdapter`. On `Validate()`: compile the plan from the
tracker metadata with `motion_lookahead = 2 * n`, resolve the anchor contract and the IMU
source, and `RejectTorsoImuGravity`. On `BuildObservation()`: assemble the 7 terms from the
supplied frame (`FrameAt(t)`, `FrameAt(t+10)`), `ctx.robot_anchor_quat_w`, `ctx.ang_vel`,
`ctx.joint_pos`, `ctx.joint_vel`, `ctx.prev_action`, applying each term scale.

New `joint_pose_observation.{h,cc}`: `CompileReferenceFreeTracking(metadata,
lookahead_steps, plan, error)` and `BuildJointPoseObservation(...)`.

Shared edit, one rule in two places, gated on the metadata key so every existing export
stays valid: `motion_lookahead` width is `2 * n` when `motion_lookahead_steps > 0`, else 0.

Files: new `joint_pose_observation.{h,cc}`; `observation_plan.cc:42`, `policy_adapter.cc:174`.

Acceptance: `x2_joint_pose_observation_tests` pass, including a parity fixture computed in
Python for one synthetic state; all existing loader, tracking and plan tests pass
unmodified; a 164-wide specialist export still loads.

### J4 — runner, host and Phase 0 acceptance

New `JointPoseRunner : SourceRunnerBase`, with a `ReferenceSource` interface and the
`recorded` implementation. `PrepareLane()` waits for 8 gap-free measured rows, installs the
recorded reference at index 0, runs the tracker once, and returns. `Produce()` assembles the
observation, runs the tracker engine, builds the candidate, and returns `NoCandidate` when
the reference index plus the lookahead passes the installed tail by more than
`exhaustion_fallback_ticks`. `Acknowledge(accepted=true)` advances the reference index by
one; `Acknowledge(accepted=false)` does not. `EndOwnership` clears the ring and the
reference; `Retire` stops the regenerator thread and chains to the base.

New `policy_family_joint_pose.cc`: `OnKey` answers `a`+`7` only when the selected bundle
family is `JOINT_POSE_TRACKING`; `RequestEngage` follows the flow family's refusal order;
`Adopt` refuses a bundle whose tracker declaration is missing.

Shared edit (about 10 lines, no behaviour change): `SourceRunnerBase` gains a protected
`virtual bool PrepareLane(std::string* error) { return true; }`, a
`bool preparation_cancelled() const`, and one call site in `PrepareLoop` after
`engine_->Prepare()`.

Files: new `joint_pose_runner.{h,cc}`, `policy_family_joint_pose.cc`; edit
`source_runners.{h,cc}`, `policy_family_registry.cc`, `hardware_console.cc` (feed line
only), `hardware_requests.cc`, `hardware_adoption.cc`, `CMakeLists.txt`.

Acceptance: `x2_joint_pose_runner_tests` pass; `x2_runner_tests`, `x2_flow_runner_tests`,
`x2_policy_manager_tests` and the other existing suites pass; `x2_policy_family_host_tests`
receives one authorised inventory update (registered size 4 to 5 with the joint-pose host
appended last, every other assertion byte-identical) because that file pins the exact
registration table; `--check-config` and `--list-policies` pass; one bounded sim2sim engagement
on the recorded arm reaches a stable stand and tracks, with the fall latch not firing.

Cross-lane requirement: `src/source_runners.cc:444` calls
`RecognizedTermSize(term, joint_count, command_names)`. A tracker that declares
`motion_lookahead_steps = 10` needs the fourth argument, or the `actions` term offset is short
by 62 and `RefreshObservationPreviousAction` skips its refresh. J4 owns that one-line fix.

### J5 — measured-window encoding

New `joint_pose_window.{h,cc}`: `EncodeMeasuredWindow(rows[9], stats, &window)`.
Rows 0 to 7 become window rows 0 to 7; row 8 supplies the centre heading and is not copied,
because window row 8 is a generated row. Rules, in
this order: rotate every row by `Rz(-yaw(row[8]))`; pack the root quaternion as
`m00, m10, m20, m01, m11, m21`; append `q[31]`, `dq[31]`; z-score with the bundled
`mean[68]`, `std[68]`. The centre row's heading must come out at zero within 1e-3.
`MeasuredHistory` therefore holds 9 rows and is complete after 9 gap-free pushes.

Shared edit for the measurement ring: none. The ring is filled inside
`JointPoseReferenceAdapter::BuildObservation` from the `AdapterObsContext` that
`FeedManagerObservations` already delivers every tick to every registered runner. A gap
larger than `history_gap_ticks` resets the ring.

Files: new `joint_pose_window.{h,cc}`.

Acceptance: `x2_joint_pose_window_tests` reproduce a fixture written by
`prepare.py::segment_windows` bit-for-bit within 1e-5; a synthetic turn produces exactly the
expected heading-local rows.

### J6 — denoiser graph and sampler

New `joint_pose_sampler.{h,cc}`: `JointPoseDenoiserModel` over
`noisy_tokens[1,41,68]` + `step_ids[1,41,2]` -> `x0_hat[1,41,68]`, created from verified
bundle bytes with the configured provider; `RunJointPoseEuler(denoiser, grid, clean_history,
initial_noise, &window)`. `clean_history` supplies window rows 0 to 7 only; rows 8 to 40 are
seeded from `initial_noise` and generated, which is what `joint_pose/runner.py::sample` does.
The update formula is the shared one; the level ladder comes from
`BuildFlowGrid`. History rows stay at level 0 and are reproduced unchanged.

Non-goal: do not change `RunEulerFlowSampler`, `TokenWindow`, `DenoiserModel` or
`diffusion_protocol.h`. If a later measurement shows the copy is a maintenance risk, extract
a width-parameterized core then, with `x2_diffusion_numerics_tests` as the control.

Files: new `joint_pose_sampler.{h,cc}`, `CMakeLists.txt`.

Acceptance: `x2_joint_pose_sampler_tests` match a fixture from
`joint_pose/runner.py::sample` with a fixed seed and the same 6-step grid, to 1e-4; a
non-descending grid is refused; history rows are bit-identical to their input.

### J7 — generated reference source and regeneration thread

New `joint_pose_reference.{h,cc}`: `GeneratedReference` holding absolute-index rows
(`q[31]`, `dq[31]`, `anchor_quat`) with atomic install, `FrameAt(index)` with tail clamp, an
installed-tail accessor, and the per-regeneration yaw delta. The generator converts one
denoised window: denormalise; `rot6d` -> matrix with Gram-Schmidt; compose the measured
world heading; map `waist_yaw_joint` / `waist_pitch_joint` / `waist_roll_joint` by name into
`ComputeX2TorsoOrientation` to obtain each row's anchor quaternion.

Extend `JointPoseRunner`: a regenerator thread with a one-slot latest-wins request, triggered
from `Produce()` every `period_ticks`; the thread never blocks the manager tick; a failed
regeneration is reported once and the existing reference keeps serving until the exhaustion
fallback.

Files: new `joint_pose_reference.{h,cc}`; edit `joint_pose_runner.{h,cc}`.

Acceptance: `x2_joint_pose_reference_tests` cover install, index, clamp and yaw composition;
the runner test covers one regeneration at K with a fake denoiser and a fake tracker;
`anchor_quat` for a real clip matches mjlab's `anchor_quat_wxyz` to 1e-4.

### J8 — mjlab export tool (prerequisite for a live generated run)

New `mjlab/scripts/export_x2_joint_pose_bundle.py`. Reuse
`scripts/experiments/diffusion_d5_parity/validate.py::DenoiserExport` and `_export_onnx` with
a 68-channel model. It writes `denoiser.onnx`, `reference_stats.json` from
`projection.npz`, `descriptor.json`, a `SHA256SUMS` file and an export report that records
the checkpoint digest, the dataset identity and the sampler grid.

Acceptance: the tool refuses a checkpoint whose channel count or window length differs; the
produced ONNX has the declared input and output names and shapes; the bundle loads in the
controller and `--check-config` passes.

### J9 — acceptance and evidence

| Gate | Requirement |
|---|---|
| Build | cold colcon build, `-Werror` clean |
| Unit | every new suite plus the shared suites listed in section 8 |
| Config | `--check-config` and `--list-policies` name the new family for a joint-pose bundle and keep the flow and diffusion families unchanged |
| Sim2sim | two arms, `recorded` and `generated`, same window budget, same seed policy, same engagement procedure; report the fall latch, the minimum pelvis z, the reference index reached, the yaw delta per regeneration and the tracking error |
| Cleanup | no owned process, simulator or controller left running; no GPU held |

The pass criterion stays open. mjlab's `completion` metric does not exist in the controller,
so the pair of arms and their difference is the result, not an absolute number
(mjlab plan section 11).

## 8. Regression set

Must pass unmodified after every task:

`x2_runner_tests`, `x2_flow_runner_tests`, `x2_diffusion_runner_tests`,
`x2_policy_manager_tests`, `x2_policy_family_host_tests`, `x2_loader_contract_tests`,
`x2_hardware_logic_tests`, `x2_command_path_tests`, `x2_diffusion_numerics_tests`,
`x2_runtime_wiring_tests`, `x2_diffusion_bundle_tests`, `x2_vae_runtime_tests`,
`x2_body_kinematics_tests`.

`diffusion_runner_tests.cc`, `flow_runner_tests.cc` and `flow_lane_backend.cc` must have an
empty diff. A change there means the new family disturbed a frozen lane.

## 9. Risks and controls

| Risk | Control |
|---|---|
| The 226-wide observation has never run in this controller; a term-order or scale error degrades silently | One Python-generated observation fixture, asserted value by value, before any simulation. |
| The generated root orientation channel is the pelvis, but the tracker's anchor term is the torso | The anchor quaternion is always built through `ComputeX2TorsoOrientation`, never reused from the root. Parity test against mjlab `anchor_quat_wxyz`. |
| A yaw composition error appears as a fall, not as a number | Log the yaw delta per regeneration; warn above `yaw_jump_warn_deg`; the delta is part of the J9 evidence. |
| The denoiser runs on the manager thread and breaks 50 Hz | The regenerator runs on its own thread. Assert in the runner test that `Produce()` returns without waiting for a pending denoise. |
| Reference exhaustion after a slow regeneration degrades silently | Bounded fallback: after `exhaustion_fallback_ticks`, return `NoCandidate` so the manager keeps the predecessor. Never hold a stale row forever. |
| The `a`+`7` byte is claimed by two families | Each host answers only for its own bundle family; the host test asserts both directions. |
| A shared edit changes an existing lane | Shared logic edits are confined to `source_runners.{h,cc}` (10 lines, no-op default), `observation_plan.cc` and `policy_adapter.cc` (gated on the metadata key). J1's family-wiring switches are mechanical and `-Wswitch`-checked. Everything else is new files. Each is covered by the regression set. |
| The chosen checkpoint is not a good model | Only `b512/lr1e-4/mask0.2` is described as stable to 400k in `mjlab/docs/reports/x2_joint_pose_flow_training_runs.md`. Record which checkpoint the bundle holds. A closed-loop result is not a model verdict until that arm is the exported one. |

## 10. Deliberate non-goals

- No change to `TrackingAdapter`, `VendorTrackingAdapter`, the specialists, the preview
  offset, the action conversion or the servo path.
- No change to `DiffusionControllerLane`, `PlanRunner`, the flow family, the D5 bundle
  schema or the planner worker protocol.
- No second follower of the joint-pose window; no VAE; no latent; no guidance.
- No world state, no root position, no body positions, no state estimator.
- No launch-mode guard and no launch-mode audit for this family (decision 7).
- No new console key and no change to the help text beyond naming the family.
- No hardware engagement in this plan's acceptance work.

## 11. Still open

1. The pass criterion for the sim2sim pair (which error terms, which window budget, how many
   engagements).
2. Whether the regenerator later moves into the sealed-memfd worker. The worker payload is
   fixed at 41 x 167, so that move needs a versioned width field. Not needed if the runner
   thread is measured to hold 50 Hz.
3. Whether the reference should interpolate between regenerations instead of holding the last
   row. Decision 2 fixes holding; interpolation stays unmeasured.
4. Which dataset split the acceptance clips come from. The recorded arm uses an existing
   `single_000`-`single_007` JSON; the generated arm re-grounds on measurement, so a
   held-out clip is the honest choice.

## 12. Delivered state (2026-10-23)

Implementation complete and verified by the parent, not only by the writing lanes.

| Gate | Result |
|---|---|
| `./build_controller.sh sim` | exit 0, no new warning |
| 17 suites, including the four new `joint_pose_*` | 100% pass |
| Real bundle from `mjlab/scripts/export_x2_joint_pose_bundle.py` (synthetic 400k-shaped checkpoint, real 226-wide teacher `policy.onnx`) | `--check-config` PASS, `obs 226 actions 31` |
| Recorded arm: same bundle plus a real `single_000` motion table | `--check-config` PASS, `obs 226 actions 31` |
| `joint_pose.execution_provider: cuda` | PASS |
| `joint_pose.execution_provider: bogus` | refused, `error: joint_pose.execution_provider is unknown ('bogus')` |

Corrections made during integration, each verified rather than accepted from a report:

1. `reference_stats.json` is exactly `{mean, std}`. The export tool wrote five keys and the
   closure's strict parser refused it.
2. `task.source_revision_x2` was missing from the export descriptor; the closure requires it.
   The tool now takes `--source-revision-x2`.
3. The window contract: rows 0 to 7 are conditioning and rows 8 to 40 are generated, so
   encoding needs 9 measured rows and `PrepareLane` waits for 9 gap-free ticks.
4. The denoiser execution provider is a controller-config value, not a bundle value, per
   `ort_provider_config.h`. It is read from a new optional `joint_pose` block, defaulting to
   CPU so every earlier configuration keeps its behaviour.

Not measured, and required before a real generated-arm run: the real denoiser's per-pass cost
on the target host with the chosen provider. Six CPU passes cannot fit the 120 ms that
`period_ticks = 16` leaves (about 9 GFLOP per plan), so the generated arm needs `cuda` or
`tensorrt` on any host that is not a full desktop CPU.
