# Plan: adapt the tested mjlab D5 controller to X2

Date: 2026-10-08 (+08).
Status: simulation-only software implemented and adopted on 2026-10-09 (+08).
The simulation lane now starts with a **zero-filled history** and holds the range while the lane
prepares (2026-10-09 (+08)).  Software validation passes.  Live vendor-simulation startup is
**tested** since 2026-10-11: the D5 lane takes ownership and runs on the GPU
([live measurement](../../orchestration/2026-10-11/G6-LIVE-MEASUREMENT-20261011.md)).  A fall during that run is a
model-quality outcome, not a controller defect.  Hardware work is not authorized.

## 1. Goal and scope

Port the tested D5 behavior to the shared C++ X2 controller.
Do not design a second diffusion algorithm.
Simulation and later hardware use the same controller core.
Only the measured-state provider may differ.

The first target is one unguided, reference-free continuation in vendor MuJoCo.
Use the frozen D5 artifact set and one bootstrap member, `tennis_001`.
Do not substitute a newer VAE because its tensor dimensions match.
Different VAE weights define a different latent space.

Keep the existing standing, PPO tracking, vendor tracking and `vae_tracking` behavior.
Keep joint order, action scales, defaults, gains, engagement blends and safety checks.
Do not add target clamps, filters, synthetic delay, gain overrides or automatic recovery.

The user authorizes implementation, builds and simulation-only validation.
Use `ds-oc/deepseek-flash:high` for focused component implementation.
Use `lz-fast/gpt-5.6-luna:max` for fresh, read-only independent review.
Keep writers isolated and give each writer one source boundary.
Vendor trials require the backend/startup gates and a prerecorded short trial budget.
No hardware estimator, robot operation, PC2 deployment, commit or push is authorized.
D6 hardware work is **closed** by decision (2026-10-11) as not required and not authorized.

### Planning assumption: good hardware root-motion estimates

User decision: 2026-10-08 (+08).
**ASSUMED, NOT VALIDATED:** a hardware state provider can supply sufficiently accurate pelvis position and linear velocity.
Use those estimates to construct the historical displacement and velocity differences required by the active model.
Assume consistent frames and timestamps across the estimated history and measured joints/IMU.
Keep the full 135-D state and 167-channel model. Do not remove or zero-fill the root-motion channels.

Estimator design, implementation and accuracy measurement are outside this controller-adaptation scope.
Their absence does not block D5 software or simulator work under this assumption.
D5 simulation uses ground truth. Hardware use must validate the assumed provider in a separately authorized D6 step.
No estimator accuracy bound or hardware-readiness evidence is established by this assumption.

## 2. Source of behavior and current evidence

The current mjlab implementation is the behavior reference:

| Behavior | Source under `../mjlab/src/mjlab/tasks/tracking/diffusion/` |
| --- | --- |
| Lifecycle and measured-input checks | `controller.py` |
| Dispatch and execution receipt | `controller_driver.py` |
| Current-tick decoding and history ownership | `async_latent_runtime.py` |
| Request replacement, trajectory reuse and expiry | `scheduler.py` |
| Immutable packets, task snapshots and latent plans | `latent_planning.py` |
| Persistent worker ownership and cleanup | `planner_executor.py` |
| Hybrid state frames | `state.py` |
| Frozen normalization and sampler | `projection.py`, `sampler.py`, `schedule.py` |

Reference acceptance tests are `../mjlab/tests/test_tracking_diffusion_controller_integration.py`
and the adjacent controller, runtime, scheduler and executor tests.

Observed source snapshots are mjlab `2c4ed08351da` and x2_docker `eee71d8093b4`.
Recheck both revisions before implementation. Other sessions can change them.
Backtick paths are relative to the x2_docker repository root, unless stated otherwise.

Existing evidence is not X2 controller acceptance:

- mjlab CPU lifecycle and execution bridge: accepted.
- Actual-model GPU owner loop: 240 ticks at 49.9984 Hz; owner-step p99 5.3948 ms.
- Planner completion p95/p99: 37.8172/39.7540 ms. This is not 50 Hz replanning.
- First production tick waited for a plan. Action coverage was 239/240.
- CPU PyTorch/ONNX parity: passed at `atol=rtol=1e-5`.
- X2 diffusion runtime and the live D5 handover: **tested in simulation** (2026-10-11), with GPU plan
  latency 15 ms against the 0.5 s limit ([live measurement](../../orchestration/2026-10-11/G6-LIVE-MEASUREMENT-20261011.md)).
  Target-device timing, vendor sim2sim comparison quality and hardware behaviour: not tested.

Use [D5 follow-up](../../../mjlab/docs/plans/beyondmimic_diffusion_d5_followup.md)
and the [active contract](../../../mjlab/docs/plans/beyondmimic_diffusion_d1_no_mixtures_contract.yaml).
The older [controller handoff](../../../mjlab/docs/plans/beyondmimic_diffusion_controller_handoff.md)
contains historical 231-channel notes. Do not use those notes as the active specification.

## 3. Frozen numerical contract

| Interface | Required value |
| --- | --- |
| Physical hybrid state | 135 values; frozen 20-body order |
| Raw VAE latent | 32 values |
| Diffusion token | 167 = 135 state + 32 latent |
| Window | 41 rows = 8 past + current + 32 future |
| Current row | 8 |
| Bootstrap VAE encoder | `reference[1,68] -> latent[1,32]`, deterministic mean |
| Decoder | raw `latent[1,32]` + raw `conditioning[1,99] -> action[1,31]` |
| Policy period | 0.020 s |
| Sampler | 20 DDIM updates, x0 prediction, eta 0, levels 1000 through 0 |
| Denoiser ONNX | float32 `noisy_tokens[1,41,167]`, int64 `step_ids[1,41,2]` -> `x0_hat` |

Normalize state and latent separately with the frozen statistics.
Apply no projection matrix or pseudoinverse.
Check any historical matrix fields for identity; do not apply them.
Denormalize the selected latent exactly once before decoding.
The decoder graph applies its learned conditioning normalizer internally.
Do not add another conditioning normalizer in C++.

Rows 0–7 fix both state and latent.
Row 8 fixes state only.
Rows 9–40 generate both blocks.
Fixed noise IDs are zero. Restore fixed values after every DDIM update.
Use the frozen schedule, with no denoiser call at destination level zero.
Rebase the complete measured prefix around each request's current root context.
Do not concatenate cached hybrid rows from different planning frames.

The D5 parity decoder output is named `action`.
The existing VAE deployment decoder output is named `actions`.
Read the selected graph signature; do not assume those exports are interchangeable.
Parity graphs use opset 18 and a dynamic batch axis. All other widths are fixed.
The current X2 loader requires exact shapes and different VAE metadata keys.
Add a dedicated diffusion validator for the declared batch axis and D5 metadata.
Check every runtime tensor as batch one. Do not relax legacy VAE validation.

Diffusion root Rot6D stores the first matrix column, then the second.
The VAE anchor-error Rot6D uses its existing, different field order.
Test both conventions independently. Do not share a wrongly ordered packing helper.

## 4. Preserve the D5 lifecycle and ownership rules

```text
LOADING -> BOOTSTRAPPING -> WARMING -> READY -> ACTIVE
                                             |
                                            FAULT
RELEASED and SHUTDOWN are terminal.
```

Port these rules without changing their meaning:

1. Bootstrap obtains the past rows of the first window in one of two declared modes.
   - `reference_pairs` (the original frozen rule): eight successful VAE state/latent pairs from
     this engagement.  Store the pre-action measured state and the raw latent actually decoded.
     Standing history, generated state, padded rows and rejected actions are not bootstrap data.
   - `zero_fill` (simulation lane, 2026-10-09 (+08)): the eight past rows are absent.  They hold
     no state and no latent, no reference roll-out runs, and no receipt is involved.  Each such
     row carries the exact raw-zero token `(0 - mean) / std`.  The current row is always the live
     measured state and `Pack` refuses a mask that marks it.
   Both modes give exactly eight history rows before warmup, and every later row is a real
   acknowledged pair.  `sim.diffusion.history_init` selects the mode; the default is
   `reference_pairs`.  See section 4b.
2. Warmup calls the owner decoder and one planner inference with valid bootstrap inputs.
   Validate and discard all warmup output. Do not publish it or append it to history.
   Copy the random-generator state. Warmup must not consume production randomness.
3. `READY` does not publish commands. Activation requires an explicit operator request.
   The first production observation must be captured after warmup ends.
4. One persistent planner process owns denoiser initialization and inference.
   One controller owner owns the decoder, scheduler and measured history.
5. Keep one in-flight request and one pending latest request.
   Replacing a pending request must not create another worker or an unbounded queue.
6. Select the trajectory row for the current execution tick.
   Decode it with fresh measured conditioning and the previous accepted raw action.
   Do not publish raw latents or predecoded future actions.
7. Validate identities, generation, source age, time direction and trajectory horizon.
   A scheduler reset invalidates old results but does not claim cancellation.
   A controller reset or policy switch closes the old runtime before a later explicit load.
   New engagement requires fresh bootstrap, warmup and activation.
8. Update history exactly once after a matching successful command receipt.
   Preserve the original pre-action state and selected raw latent until that receipt.
9. `max_fallback_ticks` emits one warning per plan. It is not an action cutoff.
   `valid_until_tick` and source-age checks remain hard guards.
10. Compare full immutable task content, not only a revision string.
    Preserve reset, switch, segment and source-frame boundaries.
11. Waiting, future, stale and exhausted plans emit no new diffusion action.
    Do not invent a zero action, standing action or indefinite latent hold.
12. Release, fault and shutdown suppress new dispatch before bounded worker cleanup.
    Report `closed=true` and `worker_alive=false` only after the exact worker exits and is reaped.
    Do not restart a failed worker automatically or clear a latched fault.

Keep three separate counters: execution tick, planner request ID and action execution ID.
Keep engagement generation and measurement `sample_id` separate from those counters.
The D5 `source_frame` identifies a measured-state frame, not the bootstrap motion index.
Start with the reference defaults: warning threshold 4 ticks, source/observation age limit 0.5 s,
and future clock skew 0 s. Declare these values in the bundle.
Each plan is valid from its source tick through source tick + 32, inclusive.
Do not confuse this trajectory horizon with the X2 action-age watchdog.

### 4b. Zero-fill history and the startup hold (simulation lane)

User decision: 2026-10-09 (+08).
The open-source reproduction does not build a history for the first diffusion frame.  It zero-fills
missing past rows and marks them observed (`_prepare_paper_diffusion_inputs`,
`_predict_diffusion_tokens`, revision `55b37260ce02573e70648111c534b735972a2af4`).
Its teacher roll-out only settles the robot; those states are then discarded.

Adopt that behaviour for the simulation lane, behind an explicit configuration key:

- `sim.diffusion.history_init: zero_fill` selects it.  `reference_pairs` stays the default and is
  unchanged.
- The measured-state provider, the window width, the clean mask, the 20 DDIM updates, the noise
  generator, the decoder and every guard are unchanged.  Only the eight past rows differ.
- Consequence: the lane needs neither a reference roll-out nor command ownership before its first
  planned action.  The reference encoder and motion are still loaded and verified, but never used.

Known cost, accepted by the user on 2026-10-09 (+08):
Training windows always contain real past rows, so a zero prefix is out of distribution.
The impact is **not measured**.  Retraining the model to match a zero prefix is the intended fix.

Because the lane now has nothing to publish from `a`+`7` until its first committed command, the
500 Hz loop must not damp during that window.  While no D5 command exists yet it publishes the D5
pipeline's nominal-pose target instead of damping, and refreshes the action timestamp.
That target is the same pose `JOINT_DEFAULT` holds, and the bundle's nominal pose is verified equal
to it at adoption.
The hold ends at the first committed D5 command, so any later stall damps and latches as before.
It is never honoured after a fault or a latch, and any stop, switch or reset clears it.
This is not a held stale action and it does not weaken the watchdog.

Rejected alternatives, for the record:
Shadowing the eight-pair bootstrap while another owner keeps the robot.  A pair is recorded only
from a real command commit, and the receipt carries the pre-action simulator state, so a shadow
bootstrap would record (held state, reference latent) pairs.  That is the synthetic history the
original contract forbids.

### X2 command receipt

The 500 Hz safety/command loop remains the final action authority.
The 50 Hz owner sends a copied finite 31-value action with its execution ID and provenance.
Keep the raw latent in the owner's pending history record, not the HAL command payload.
The command loop rechecks generation, freshness, safety and target conversion before acceptance.
Return one explicit success/rejection receipt to the owner.
A queue insertion or successful ONNX call is not that receipt.
Repeated 500 Hz publication does not add more history rows.

This receipt proves software command-path acceptance, not physical actuator execution.
Trace actual HAL publication separately. ROS publication is not a robot execution acknowledgement.
Any rejected dispatch leaves history unchanged and faults the D5 lifecycle.

### Startup bridge: damping or existing standing policy

The operator confirms two initial modes: existing damping or the independently trained PPO standing policy.
Use those modes during asset loading and preparation. Do not invent another hold controller.
Standing output is not VAE bootstrap history. It has no corresponding frozen-VAE decoder latent.

The proposed sequence is:

```text
existing damping or PPO standing
  -> operator-authorized VAE bootstrap
  -> eight receipt-backed measured-state/raw-latent pairs
  -> discarded D5 warmup and fresh production observation
  -> explicit diffusion activation and valid-plan handover
```

Do not insert a standing-policy switch inside the VAE prefix and call it continuous VAE history.
Damping-mode shadow inference also does not count as an executed VAE pair.
After diffusion handover, stop using the reference encoder for continuation.

The mjlab tests inject bootstrap actions and the caller's non-commanding warmup state.
They do not validate live X2 warmup timing or first-plan waiting.
The bridge must preserve the existing command watchdog and 500 Hz loop during those intervals.
Initial model prewarming under damping/standing cannot fabricate actual bootstrap pairs.
The final warmup/handover timing must preserve a valid executed prefix and current action ownership.

First implement this sequence in an offline command-receipt harness.
Then test the bounded live startup bridge without changing the core history rules.
If continuous startup needs changed warmup or history semantics, validate that change in mjlab first.
A missing viable warmup/handover sequence blocks the nominal sim2sim run.

## 5. X2 measured-state adapter

The existing `VaeSensorSnapshot` supplies joints, gyro, gravity and anchor orientation.
The underlying `SensorBoard` also has the full pelvis quaternion.
These inputs are sufficient for part of the diffusion state, but not the complete world trajectory.
Do not fill missing motion values with zeros or a reference pose.

### What can be computed from existing sensors

| Hybrid-state block | Width | Recovery from joints and pelvis IMU |
| --- | ---: | --- |
| Root orientation | 6 | Convert the measured quaternion to the required yaw-relative Rot6D |
| Root angular velocity | 3 | Rotate the measured body-frame gyro into the required frame |
| Body-relative positions | 60 | Full robot forward kinematics, then the contract's root-yaw transform |
| Body-relative linear velocities | 60 | Kinematic Jacobians, joint velocities and root angular velocity |
| Historical root displacement | 3 | Needs root translation over time; not determined by joints and orientation alone |
| Historical root velocity change | 3 | Needs a root-motion estimate; not directly measured by current inputs |

Forward kinematics computes body locations from the robot geometry and measured joint angles.
Jacobian velocity computation includes motion from joint velocities and root rotation.
The body-relative velocity subtracts root translation, so its translation term cancels.
The current C++ kinematics helper computes only torso orientation; full body kinematics is new adapter work.
Check body-link origins and velocities against the mjlab link-frame convention, not centers of mass.

The hybrid state does not need an absolute global position origin.
It subtracts current root position and current root velocity from each history row.
Those two blocks are therefore zero at the current row by definition.
They are not generally zero in the eight past rows.
Root displacement and velocity differences still need a consistent root-motion estimate.

For hardware, stance-foot constraints can estimate root motion if the supporting foot does not slip.
That is an estimator assumption, not exact recovery from the current message fields.
Flight, slip, contact changes and sensor timing need separate qualification.
Hardware odometry is not available in the documented controller setup.
Do not assume usable accelerometer data without a fresh sensor audit.

### Initial D5 simulator provider

For D5, add an opt-in vendor-simulator ground-truth provider.
It supplies one coherent snapshot of:

- pelvis position and wxyz orientation;
- pelvis world linear and angular velocity;
- world positions and linear velocities for the contract's 20 bodies;
- simulator step/time, monotonic capture time, trial/reset generation and model identity.

Resolve bodies by exact names, not cached numeric IDs from mjlab.
Check origin and velocity conventions against `WorldState` and `world_to_hybrid`.
MuJoCo spatial velocity may use a different point/frame convention; convert it explicitly.
Record alignment and age between this snapshot and the HAL decoder snapshot.
Reject stale, reset-crossing, missing or mismatched snapshots.

Recommended source: a read-only snapshot hook in the existing `shim/bandhook.c`.
The current 20 Hz state file has only harness data and pelvis position.
It is not a 50 Hz diffusion-state interface.
Use a bounded local snapshot channel. Do not parse growing trace files in the control loop.
The provider must not write physics or change harness release/reset behavior.

Use the same D5 controller core with this provider in simulation.
Hardware selection must refuse this simulator-only provider.
A real X2 state estimator is assumed available for planning, as recorded in section 1.
Its interface and accuracy remain unvalidated. Hardware qualification is a separate D6 gate.
The existing no-state-estimation VAE deployment does not satisfy that gate.

A [read-only reference audit](../../../mjlab/logs/diagnostics/diffusion-reference-estimation-20261008/REPORT.md)
checked `BeyondMimic-Reproduction` revision `55b37260ce02` on 2026-10-08 (+08).
It contains no local hardware estimator. Its Isaac paths consume simulation ground truth.
Its G1 decoder also uses root linear velocity; this is not the X2 99-D decoder contract.
The reference does not resolve the hardware gap or establish whether channel removal is better.

## 6. C++ integration boundaries

Add a distinct `diffusion_tracking` family, not an overloaded `vae_tracking` mode.
Names below are proposed, not existing APIs.

| Component | Proposed scope |
| --- | --- |
| `diffusion_contract` / bundle loader | Graph interfaces, frozen statistics, identities and deployment action/frame metadata |
| `diffusion_state_adapter` | World snapshot validation and Python-equivalent hybrid packing |
| `diffusion_sampler` | Frozen mask, schedule and 20 DDIM updates |
| `diffusion_scheduler` / `diffusion_runtime` | Tested scheduler, lifecycle, current-tick decoder and history |
| `diffusion_planner_executor` | Persistent child process, bounded messages and exact cleanup |
| `hardware_runtime.{h,cc}` | Opt-in family, operator requests, snapshots, command receipts and invalidation |
| Catalog, CLI and trace | Named policy resolution, preflight, lifecycle status and bounded evidence |
| Packaging | Complete bundle closure; existing policy formats remain unchanged |

Use the existing 50 Hz inference-owner thread where possible.
Run the denoiser in a separate persistent child, not in that thread or the 500 Hz loop.
Create its model session inside the child. Do not inherit live GPU sessions across fork.
Use bounded local inter-process communication, not a new network service.
Carry over bounded request/result storage; the reference limit is 8 MiB per message.
Keep planning waits, ONNX calls, serialization and process joins outside the 500 Hz loop.
Only the 50 Hz owner mutates D5 history. It drains command receipts before its next action.

The current VAE worker waits for each accepted reference step.
Its accepted-step helper runs before target conversion and publication.
`PublishGroupCommands` returns `void`; it does not provide the D5 receipt.
Add a D5-specific receipt after the command-path commit. Keep legacy VAE semantics unchanged.
Do not copy the VAE request cadence into the planner scheduler.
The D5 owner continues its 50 Hz ticks while a valid accepted trajectory remains available.
Use nonblocking command-loop mailboxes. Never wait for a planner result while holding sensor or pipeline locks.

Start correctness qualification with CPU ONNX Runtime (ORT), FP32.
Existing X2 loading configures CPU sessions; CUDA support is not established.
Measure the selected C++ backend before active sim2sim.
If CPU planning or decoding cannot meet the accepted guards, report the blocker.
A CUDA provider needs explicit dependency, packaging, parity and timing validation.
Do not reduce the rate, horizon, model or DDIM update count to hide a failure.

Reuse `--tracking-policy NAME`, catalog/preflight and existing activation gates.
Expose D5 `READY` and an explicit activation operation without weakening stop priority.
Do not overload the legacy `a+6` clip-end recovery behavior for reference-free continuation.
Freeze the key/CLI mapping in the startup bridge before implementation of runtime dispatch.
Keep `0`/`1`, input-loss, tilt, sensor and system-mode faults unchanged.
Runtime release does not restore harness tension or migrate the robot to `Ready`.
The existing command shell owns stop and relinquishment behavior.
`--check-config` stays publisher-free.
Observe-only, if exposed, cannot claim executed bootstrap history or command acceptance.

## 7. Versioned runtime bundle

Create a new descriptor schema for `diffusion_tracking`.
Do not change the meaning of existing VAE v2/v3 descriptors.
Package a self-contained closure with:

- Denoiser ONNX and its original checkpoint identity/provenance.
- Compatible VAE encoder for bootstrap, decoder, one motion table and action/frame contract.
- State/latent means and standard deviations in a bounded C++-readable format.
- Active diffusion contract, frozen noise schedule and sampler settings.
- Small Python-oracle fixtures, including explicit initial noise.
- Source revisions, backend/ORT version, file hashes and compatible legacy identity record.
- Numerical, timing, sim2sim and cleanup reports, plus residual risks.

Frozen source set:

- `../mjlab/logs/diffusion/d2-no-mixtures-bulk/checkpoint-best.pt`, SHA256 `252fb3a8ddd8da98f8cd3c8890328bec38aa5107767b13a576e5db8a43b956ae`.
- `../mjlab/logs/diffusion/d1-bulk-no-mixtures/offline/projection.npz`, SHA256 `e258cf27bdfd7e9e3d81762287f1afd992738e0c5f6c81222e8c1b2c065217fe`.
- `../mjlab/logs/distillation/mixed-10k/checkpoint-final.pt`, SHA256 `69891dffb59af31539388e40041efe30242a2028f2876b746d1f7c5ef44ac117`.
- `../mjlab/configs/distillation/x2_tennis_mixed.yaml`, SHA256 `587550f26345a278f14c350404be11843dca379d708c2a3c418f0aa8340f9b2d`.
- Parity evidence: `../mjlab/logs/diagnostics/diffusion-d5-parity-20261008-run8/REPORT.json`.

The parity export does not contain a bootstrap encoder or a complete deployment contract.
Extend offline packaging, not the production algorithm, to supply those assets.
Validate bootstrap encoder/decoder equivalence against the same frozen VAE.
Do not rename output tensors without re-exporting and rerunning parity.

Load and hash the bytes actually consumed. Reject missing, malformed or mixed assets.
Preserve path containment and duplicate-name rejection from the existing loader.
No hard-coded policy hash allowlist is needed in controller source.
The selected bundle's declared closure and structural/semantic checks define its identity.
A new artifact set requires new parity evidence.

## 8. Ordered implementation plan and essential gates

These phases define authorized simulation-only work. The source and software gates are accepted.
[Final software acceptance](../../logs/diagnostics/diffusion-d5-sim-20261008/FINAL-ACCEPTANCE.md)
records exact builds, tests, reviews and the unresolved live-startup blocker.
P3 vendor sim2sim and full D5 runtime-release qualification remain incomplete.
[Component qualification](../../logs/diagnostics/diffusion-d5-sim-20261008/COMPONENT-QUALIFICATION.md)
records passed numerical/source checks and pending integration/runtime evidence.
The [isolated lane board](../../../worktrees/x2_docker/d5-sim-20261008T212748+0800/orchestration/LANE-BOARD.md)
records exclusive component ownership, source revisions and handoffs.
Durable workflow: `#55`. Hardware work stays outside these phases.

| Phase | Deliverable | Required gate |
| --- | --- | --- |
| P0: freeze interfaces | Bundle schema, startup/activation sequence, state-provider packet, owner/receipt contract | Every frozen D5 rule maps to one X2 owner; startup and simulator-state interfaces are resolved or explicitly blocked; hardware estimation remains a declared assumption |
| P1: offline core | Bundle tooling, loader, state adapter, sampler, scheduler, spawned planner and decoder owner | One cross-language numerical fixture plus essential lifecycle checks pass |
| P2: controller bridge | Opt-in named family, bootstrap, warmup, activation, dispatch/receipt, stop/reset/release and compact trace | One real exported-model offline end-to-end path and scoped legacy regression checks pass |
| P3: vendor sim2sim | One bounded nominal VAE-to-diffusion handover and one deterministic stale/exhaustion case | Fresh-state decoding, action ownership, no invalid command, explicit stop/release and exact cleanup are recorded |
| P4: bundle closure | Versioned bundle with accepted evidence and residual-risk record | Frozen inputs unchanged; closure hashes and publisher-free packaged preflight pass |

A single writer owns shared runtime integration.
Independent pure-core components can use isolated worktrees after P0 freezes their interfaces.
The parent integrates only named handoffs and runs the final scoped checks.
No commit or push is implied by this plan.

### Keep validation small

1. **Numerical fixture:** Python and C++ use identical history, current state, conditioning and initial noise.
   Compare hybrid state, normalization, mask, 20 DDIM updates, raw latent, action and physical target.
   Use FP32 `atol=rtol=1e-5`. Compare fixed entries and IDs exactly.
   Sharing a seed is insufficient: C++ and PyTorch random generators need not match.
   Freeze the runtime random-generator algorithm, request-local state and advancement rule.
   Do not interpret Torch generator-state bytes as C++ generator state.
   Record initial noise for reproducible cross-language qualification.
2. **Lifecycle path:** eight accepted bootstrap pairs; discarded warmup; explicit activation; fresh observation;
   current-tick action; one matching receipt; history update; release and exact cleanup.
3. **Result-corruption boundaries:** rejected receipt, delayed old-generation result after reset,
   duplicate receipt, skipped tick, warning threshold and one hard horizon/age rejection.
   Drive completion order deterministically. Do not rely on worker timing for these assertions.
4. **Loader and legacy regression:** required shapes/finite values, mixed/missing assets and unsupported modes;
   affected standing/PPO/vendor/VAE loader and command tests remain unchanged.

Forward-only ONNX does not provide D4 input-vector-Jacobian-product guidance.
First-release task mode is explicitly unguided. Reject unsupported guided/task modes.
Do not silently ignore tasks or claim D4 deployment parity.
Keyframe and guidance deployment remain separate extensions, not essential D5 completion gates.

### Timing and sim2sim record

Use the real shared controller and vendor application, not a Python-only MuJoCo rollout.
Check the selected C++ backend with 20 updates before launching the nominal run.
Record 50 Hz owner cadence, decoder/action-path p99, command-loop jitter, action coverage,
planner completion/first-use latency, replacements, warnings and source ages.
The accepted owner action-step budget is 20 ms. New plans need not arrive every 20 ms.
Do not apply the old PPO/VAE result-age guard blindly to a latent trajectory.
Check the current decoded action's age separately from the plan's age and hard horizon.

Prerecord a short trial budget and stop conditions. A fall is evidence, not a reason to retune or retry automatically.
A fall before the interface gates execute leaves those gates incomplete.
Release the simulation harness once after a current-engagement command commit, never from warmup or `READY`.
Record the release write and the shim's applied release state. Abort the nominal trial if release fails.
After stop, capture the final simulator state and exact owned-process cleanup.
Use private simulator/shim paths and isolated build/test workspaces.
Do not replace or stop a running shared controller or simulator.
Long commands need monitored execution and bounded cleanup.

## 9. Completion and limitations

D5 X2 adaptation completes only after P0–P4 have their required evidence.
Software parity does not prove closed-loop stability or model quality.
The mjlab timing result does not transfer to C++ ORT or PC2.
Simulation ground truth does not qualify a hardware estimator.
Aarch64 functional packaging, if later requested, does not measure real PC2 timing.
The current aarch64 build excludes CUDA/TensorRT. A GPU backend needs a separate target/dependency decision.
No hardware configuration should enable the new family by default.

Next action: run one bounded vendor-simulation rehearsal of the zero-fill `a`+`7` -> `a`+`8` flow.
The CPU warmup and first-plan gap still exceed the 100 ms action watchdog, but they now occur while
the nominal-pose hold publishes, so the watched path no longer has an uncommanded window.
The hold keeps the unchanged 100 ms watchdog: it only changes what is published during the
engagement's own no-publish windows, and it ends at the first committed command.
That the flow stands up in the simulator is **tested** since 2026-10-11: the lane takes ownership and
the controller publishes D5 commands. A fall during such a run is a model-quality outcome, not a
controller defect.
First plan after activation is applied directly: the 0.5 s engagement blend is consumed by the hold.
If the first command is violent, re-arming `BeginEngagement` at the first commit is a separate,
reviewable change.
D6 hardware state estimation, communication, aarch64 packaging and robot trials are **closed** by
decision (2026-10-11) as not required and separately authorized.
