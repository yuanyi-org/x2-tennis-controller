# Plan: deploy the mjlab VAE tracker in the shared X2 controller

Status: **proposal for review; no implementation or robot operation authorized by this document**.

Investigation: 2026-09-27. Source snapshots: mjlab `e4daf4c15`, x2_docker `1caf43b`.
Background: the `VAE Training` session associated with `~/Documents/`, session ID
`01a0dc54-db7d-72c7-b5cd-31aa9ea5adf6`, including its latest playback/training discussion.

## 1. Recommendation and first-release scope

Add an explicit **`vae_tracking` policy family** to the existing C++ controller.
Use the same binary, observation sources, command pipeline, and safety state machine
in the vendor simulator and on PC2. Do not deploy a Python/PyTorch inference process.

Preserve the normal operator interface:

```bash
# Proposed commands once implemented; these do not work for VAE bundles yet.
./start_controller.sh --tracking-policy vae-tennis-000 --check-config
./start_controller.sh --tracking-policy vae-tennis-000
# Existing engagement: 2 -> JOINT_DEFAULT, then a+4 -> selected motion policy.
# a+3 remains standing; 0/1 remains irreversible latched damping.
```

The new mode is a distinct inference family, not a new top-level safety state or an
extra hardware/simulation controller. Its name and family must appear in status/logs.

First release:

- One approved X2 student checkpoint and its trained `tennis_000` reference clip.
- Deterministic `z = mu`; 50 Hz policy inference and 500 Hz command/safety processing.
- The saved **gravity** decoder schema. Reject unsupported schemas explicitly.
- Separate encoder and decoder ONNX files, plus an independently loaded motion table.
- Initial engagement, standing <-> selected VAE switching using existing gates,
  simulation harness integration, diagnostics, and publisher-free observe-only.
- Explicit end-of-clip hold behavior, described below.

Not prerequisites: multi-teacher M4, symmetry augmentation, new training, diffusion,
latent editing/streaming, multi-clip switching, sampled-latent execution, or a new GUI.
The saved anchor/combined schemas can be added later through the same named-feature
contract; they are not runtime toggles for a gravity-trained checkpoint.

## 2. What exists today

### mjlab

The session progressed through single-teacher DAgger training and `distill play`.
The user visually checked the 5000-iteration checkpoint from:

```
logs/distillation/m3-distill-8192-10k-20260927-005210/checkpoint-iter-005000.pt
```

That is a candidate, not an automatically selected or hardware-qualified model. The
session's checkpoint evaluation sweep is separate work; do not disturb it or assume
its outcome. The current two-teacher manifest does **not** mean a single-teacher
checkpoint was trained on both motions.

Relevant implemented code under `mjlab/src/mjlab/tasks/tracking/distillation/`:

- `checkpoint.py`: `load_inference_checkpoint`, restoring saved model/schema/normalizers.
- `model.py`: `ConditionalVAE.encode`, `decode`, and `mean_inference`.
- `observations.py`, `vae_config.py`: named features and versioned layouts.
- `adapter.py`: aligned cached teacher features plus root projected gravity.
- `playback.py`: reuse of the ordinary mjlab viewers.

There is no production VAE ONNX exporter in this directory, and the `distill` CLI
currently has no VAE export subcommand. Existing PPO exports are a different interface.

### x2_docker

Paths below are relative to `x2_controller/x2_rl_deploy_controller/` unless qualified.

- `policy_catalog.{h,cc}`: named policies currently resolve `<name>.onnx` with an
  optional version-1 sidecar; listing enumerates root-level ONNX files.
- `policy_loader.{h,cc}`: ROS-free validation, byte-backed ORT sessions, and one
  `PrepareControllerLaunch` path shared by preflight and runtime.
- `tracking_adapter.{h,cc}`: reference-dependent observation packing and entry yaw alignment.
- `hardware_runtime.{h,cc}`: standing / PPO tracking / vendor tracking lanes,
  asynchronous inference, generation-tagged results, switches, and simulation hooks.
- `joint_command_pipeline.{h,cc}`, `safety_supervisor.{h,cc}`: shared motor-command
  conversion, engagement blends, freshness checks, tilt watchdog, and damping latch.
- `inference_trace.{h,cc}`, `evidence_log.{h,cc}`: bounded diagnostics.

The existing PPO tracking ONNX accepts `obs,time_step` and returns actions and
embedded reference arrays. Its reference cache is updated from a previous inference.
The VAE must not accidentally inherit that cache/clock offset.

Also, current `--observe-only` stays on **standing**. Loading a VAE bundle alone
would not make the existing observe-only path validate VAE inference.

## 3. Freeze the inference and deployment contract

For the currently trained gravity model:

| Interface | Ordered fields | Width |
| --- | --- | ---: |
| Encoder input `reference` | reference q, reference dq, anchor orientation error | 31 + 31 + 6 = 68 |
| Encoder output `latent` | posterior mean, no sampling | 32 |
| Decoder input `conditioning` | root gravity, gyro, relative q, dq, previous raw action | 3 + 3 + 31 + 31 + 31 = 99 |
| Decoder inputs together | latent and conditioning, concatenated inside the graph | 131 |
| Decoder output `actions` | normalized joint-position action | 31 |

The encoder is required on **every policy step**. Its anchor error depends on the
measured robot, so a precomputed latent sequence is not equivalent. No teacher runs
on the robot, but the reference motion still does.

The deployment contract must carry more information than the checkpoint's tensor
schema. Today those frame fields can still say `declared_unverified`, and the saved
control metadata does not contain every resolved default/gain/frame detail.

Resolve and validate against the hash-matched teacher artifacts and robot asset:

- Exact schema version, feature names/order/widths, model settings, and joint order.
- Model identity tying encoder, decoder, and frozen normalizers together.
- Root, physical gyro site/body/local transform, anchor body, and measured-anchor source.
- Quaternion convention `wxyz`; Rot6D order `[m00,m01,m10,m11,m20,m21]`.
- Observation offsets/scales and supported history/clipping behavior.
- Exact action defaults, scale, nominal Kp/Kd, and normalized-action semantics.
- Control period 0.02 s, reference FPS 50, clip length, start frame, endpoint policy.
- Checkpoint, motion, teacher/config, resolved contract, and robot-asset provenance.

For this cohort the intended sensor mapping is pelvis gravity and pelvis gyro from
`/aima/hal/imu/torso/state`, with `torso_link` anchor reconstructed through waist FK.
Verify/export that mapping from the existing asset audit; do not infer it from topic
names or silently substitute the chest IMU. No odometry or linear velocity is needed.

Student features copied from the teacher's cached actor observation already reflect
its declared preprocessing. Preserve deterministic transforms exactly; do not add
training noise, synthetic delay, or randomization in the deployment controller.
The added gravity feature is the root-orientation measurement without extra training
noise/history. Learned student normalization belongs inside ONNX, once only.

Use full-precision resolved action/control values, checking them against the saved
teacher contract. Do not silently treat three-decimal PPO export metadata as exact.
Do not change trained outputs with a tanh, joint-target clipping, or a new slew filter.

## 4. Export and artifact layout

Add `mjlab/.../distillation/export.py` and a `distill export` CLI subcommand.
It should take a checkpoint, the existing manifest, teacher ID, and output directory.
It must restore saved settings instead of constructing the default model blindly.

Proposed policy store layout:

```
rl_model/
  vae-tennis-000.yaml                # versioned bundle descriptor; adapter: vae_tracking
  vae-tennis-000/
    encoder.onnx                    # float32 [1,68] -> [1,32]
    decoder.onnx                    # float32 [1,32], [1,99] -> [1,31]
    motion.json                     # frame-major q, dq, anchor quaternion
    contract.json                   # resolved semantic contract and provenance
```

Recommendations:

1. Use a version-2 descriptor for multi-file bundles; keep existing version-1 PPO
   sidecars unchanged. Hash every referenced file. Embed matching model/contract
   identities in both graphs; reject accidentally mixed encoder/decoder pairs.
2. Export only inference weights and frozen reference/conditioning normalizers.
   Keep the exact population-variance/epsilon and cold-start behavior. Export wrappers
   should be tensor-only rather than tracing Python `.item()` validation branches.
   Retain runtime shape/finite validation in C++.
3. Use fixed batch-one float32 standard ONNX operators, no external tensor-data files
   or custom operators. Test with the deployed ORT version (currently 1.23.2 on both
   build lanes), not only mjlab's Python ORT installation.
4. Export the motion table from the validated NPZ after resolving the correct body
   index. Store only q, dq, and the selected anchor quaternion needed by this tracker.
   Distinguish full robot body indexing from the teacher's tracked-body indexing.
5. For these short clips, bounded JSON loaded once through existing yaml-cpp is a
   simple implementation with no runtime NumPy/ZIP dependency. Preserve float32
   round-tripping, strictly validate arrays/counts/quaternions, and convert to flat
   immutable buffers at startup. Do not parse JSON in the control loop.
6. Load/check checkpoint provenance without constructing a trainer, optimizer, or
   replay buffer. The existing loader initially deserializes full checkpoints on CPU;
   do not claim that export avoids this transient memory cost. Run export as a bounded
   offline job. Production bundles must contain no training replay/optimizer payload.
7. Emit a parity report and a small representative numeric fixture with the export.

A fused tracker graph can be added later if measurement justifies it. Keeping two
interfaces now preserves the future `decode(z, conditioning)` boundary and makes
intermediate latent parity/debugging straightforward.

## 5. C++ integration

### A. Bundle catalog and loader

Extend `PolicyFamily`, resolved specs, `PreparedLaunch`, and loading/JSON reporting
for `VAE_TRACKING`. Prefer an explicit bundle payload over pretending one `Ort::Session`
represents the entire VAE.

- Discover named VAE descriptors without listing component graphs as runnable policies.
- Reject ambiguous duplicate root PPO/VAE identities; retain legacy resolution behavior.
- Resolve relative paths inside the policy store and reject traversal/symlink escapes.
- Read descriptor, contract, motion, and graphs once; hash/validate the same bytes used
  by runtime. Preserve the current preflight/run no-reopen property for all bundle files.
- Check graph names/types/shapes, exact supported schema, contract/model IDs, all
  action mappings, motion bounds/FPS, and the configured inference rate.
- Reject wrong robot/joint names, unsupported anchor/sensor layouts, unsupported
  schemas/history/lookahead, and silent time resampling. First release uses start
  frame 0 and one reference frame per accepted policy step.
- Probe both graphs with a valid representative fixture before ROS/publisher creation.
- `--list-policies`/`--check-config --json` must expose both graph contracts, all hashes,
  resolved frames/gains, clip length, latent convention, and endpoint behavior.

Audit all existing binary `tracking versus vendor` branches; a new enum must never
fall through to the vendor lane, observation dimensions, or packaging rules.

### B. Observation adapter and reference clock

Add small ROS-free `VaeTrackingAdapter` and `MotionReference` components.
Reuse checked joint mapping, gravity, waist FK, quaternion math, and target conversion.
Do not force VAE packing through a fake 164-wide PPO observation declaration.

At entry, capture one yaw-only alignment between the robot anchor and the selected
reference start pose. Preserve authored roll/pitch. On every step:

```
reference[k] + immutable measured sensor snapshot
  -> aligned anchor error and named raw features
  -> reference[68], conditioning[99]
  -> encoder -> mu[32] -> decoder -> action[31]
  -> existing target conversion / engagement blend / HAL publication
```

The anchor error uses `R_robot_anchor^-1 * R_aligned_reference_anchor`, not a
per-step heading cancellation. Test shared-yaw invariance and nonzero roll/pitch.

Use a typed immutable VAE inference request with policy identity, engagement generation,
policy-step token, reference frame, previous accepted action sequence, and source times.
Both neural stages must consume the **same request**, without re-reading sensors.

One owner advances the VAE clock exactly once after a new result is accepted by the
control path. A reference-frame hold still allows new policy steps/actions; frame ID
alone is not a unique inference token. Reject stale generations and duplicate step
results. Inference attempts, failed results, and the 500 Hz observation loop must not
advance the clip. No wall-clock catch-up frame skipping after a delayed inference.

Use the last accepted normalized raw action as the next previous-action input, zeroed
on entry/switch/reset. Do not feed hypothetical teacher actions or reverse-map blended
motor targets. Keep raw actions and published targets distinct in the trace.

### C. Runtime, transitions, and simulation hooks

Add `ActivePolicy::VAE_TRACKING` and an inference-worker branch. Keep both ORT calls
off the 500 Hz safety loop and avoid per-tick asset reads or expensive serialization.
Reuse existing latch, freshness, blend, system-mode, and input-loss behavior.

- `a+4` engages the selected VAE family; no new key is necessary.
- Standing <-> VAE switching retains the near-stillness gate and generation invalidation.
  No hot loading or PPO <-> VAE switching within one launch is needed initially.
- Check initial `JOINT_DEFAULT` preparation against the selected VAE's metadata. The
  current path uses standing metadata for that preparation; do not assume defaults
  match, nor silently replace standing-policy gains with VAE gains. Resolve mismatches
  explicitly before allowing engagement.
- Extend active metadata/gain selection, motion-policy predicates, status/help, and
  trace attribution. Metadata gains/action scaling must be applied exactly once.
- Extend harness release/settle to the VAE lane. Arm the start-frame hold before the
  first action; release only after a current-generation finite action is accepted.
  Simulation hooks remain inert for robot configs; preserve the existing failure path.
- Keep existing fault handling, no target slew limit, and no policy joint-target clamp.
  No automatic Develop_MC migration, RL activation, or damping-latch clearing.

### D. Make observe-only actually exercise the selected VAE

For `--observe-only ... --tracking-policy vae-tennis-000`, initialize the diagnostic
VAE session after its sensors are ready, using the same contract/packing/inference code.
Advance its diagnostic clip at policy rate, with explicitly hypothetical previous
raw actions and targets. Remain in `OBSERVE_ONLY`; do not invoke command engagement.

Prove that no command publishers are constructed, no harness-release file is written,
and no robot-mode operation occurs. Reject activation keys. This is an observation
and inference check, not evidence of closed-loop stability or actual executed actions.
Preserve ordinary standing observe-only behavior when no VAE is selected.

## 6. Endpoint behavior: explicit, not inherited from training resets

Recommended v1 semantics: **play once, then hold the final reference frame while
continuing closed-loop VAE inference**, matching the intent of ordinary `a+4` tracking.
Emit one endpoint event. Keep the authored final q/dq/orientation; do not silently zero
velocities, freeze the last action, reset the robot, or loop to frame zero.

This endpoint hold is a deployment behavior requiring its own simulation validation;
mjlab's training/playback resets and resampling do not establish that it is stable.
If the clip's endpoint cannot support a stable hold, block hardware rollout until an
explicitly validated handover policy is implemented or a suitable clip is selected.

`a+6` must explicitly refuse VAE auto-recovery in v1, without partially engaging the
VAE or silently executing ordinary tracking. Keep existing PPO recovery unchanged.
A later VAE-to-standing handover can reuse the standing shadow infrastructure, but
must use known clip length (not a neural clamp probe), validate shadow history/gains,
and separate any hardware handover configuration from simulator-only settings.

## 7. Diagnostics and release packaging

Extend the existing bounded optional inference trace with:

- Actual encoder input, decoder conditioning, mean latent, and raw action.
- Frame/step token, generation, source timestamps, and previous accepted action sequence.
- Raw and aligned reference anchor, measured pelvis/anchor orientations, sensor source.
- Encoder, decoder, and total inference duration; acceptance/rejection attribution.
- Bundle/model/contract/motion hashes and endpoint/settle events.

Preserve the distinction between an inference succeeding and its action being accepted
and published. Version new trace fields; keep legacy traces/tools usable. Routine
logs should remain compact, with full vectors only in the bounded diagnostic stream.

Update `cross-aarch64/container/package_policy_assets.py`, `cross-aarch64/package.sh`,
release manifests/checksums, and bundle-check tests to copy the complete dependency
set. Preserve selected names and relative paths, reject collisions/escapes/incomplete
bundles, and keep vendor-only assets excluded from hardware packages.

Run the same C++ preflight on the packaged aarch64 payload. Update README,
REAL_ROBOT_DEPLOYMENT.md, controller help, and mjlab's Upcoming changelog.

## 8. Implementation sequence and acceptance gates

These are ordered implementation milestones, not launched tasks/workflows.

| Stage | Deliverable | Gate before proceeding |
| --- | --- | --- |
| 1. Contract/export | Audited deployment contract, encoder/decoder/motion bundle, CLI | PyTorch/ONNX latent and action parity; exact artifact/frame/action provenance |
| 2. Pure C++ support | Bundle loader, motion lookup, named-feature adapter, offline parity harness | Positive and negative contract tests; full feature/action parity; no ROS needed |
| 3. Shared runtime | VAE inference lane, safe transitions, clock, observe-only, sim hooks, traces | Deterministic transition/race/fault tests; unchanged PPO/standing/vendor regressions |
| 4. Sim2sim | Bounded trials using the actual shared controller and vendor simulator | Correct startup/switch/settle, full clip and endpoint behavior, timing and trace audit |
| 5. Hardware preparation | Complete aarch64 release and PC2 CPU/observe-only checks | Packaged parity, measured latency margin, operator review; no automatic activation |
| 6. Hardware commissioning | Separately authorized operator-driven trial | User judges tracking and end-state evidence; no software-issued qualification token |

### Numeric and negative tests

- Saved PyTorch mean inference versus each Python ORT graph, then C++ ORT: identical
  inputs, representative recorded states and difficult orientations. Start with
  `atol=1e-5, rtol=1e-5`; investigate rather than silently widen failing tolerances.
- Compare named features, latent, raw action, and physical q targets separately.
  Exact array/order checks supplement floating-point tolerances.
- Compare reference extraction for every clip frame, especially first/last boundaries.
- Fail on swapped same-width fields, wrong joint permutation, wrong gyro/root/anchor,
  mixed models/normalizers, malformed quaternions, nonfinite values, wrong cadence,
  stale source generations, missing files, altered hashes, and unsupported schemas.
- Normalizers never update at inference; no teacher is needed in the deployed bundle.
- Test late inference after stop/switch, repeated results, repeated frame holds,
  first post-switch action, unsuccessful engagement, and clock advancement order.
- Verify reference and proprioception are same-request data, not cached from different
  steps. Exercise actual runtime boundaries rather than only isolated packing helpers.

### Simulation and timing tests

First establish PyTorch-vs-ONNX closed-loop behavior in mjlab under matched conditions.
Then test the actual x2 controller in vendor simulation, not only `distill play` or a
separate vendor-play bridge. Entry must use production `JOINT_DEFAULT`/blend behavior,
not a reference-pose teleport available only in the training environment.

Record full-clip tracking, falls, action/target variation, actuator saturation where
measurable, switches, and a post-endpoint observation window. Compare against the
corresponding PPO baseline and native VAE evaluation without claiming the simulators
must generate identical rollouts. Audit the final simulator state after commands stop,
not just the trace's last active-motion frame.

Benchmark warm and steady-state encoder+decoder at batch one on x86 and actual PC2
CPU, with representative DDS/logging load. Record p50/p95/p99/max, missed deadlines,
source ages and 500 Hz loop jitter. Require demonstrated margin within the trained
20 ms period; merely avoiding the 100 ms action watchdog is insufficient. QEMU proves
packaged functionality, not real PC2 latency. Do not solve latency by lowering policy
rate, quantizing, or changing precision without a separately validated design.

Use bounded monitored jobs for builds/rollouts, isolated test workspaces, and cleanup
of only exact owned processes. Do not disturb a running simulator/controller/training
job. Hardware remains manual: PC2 only, no competing native MC publisher, harness and
physical E-stop available, no modifications under `/agibot/software`.

## 9. Decisions to approve

Recommended defaults are sufficient to begin implementation planning in detail:

1. Reuse `--tracking-policy NAME` / `a+4`, backed by a distinct `vae_tracking` family.
2. Export separate encoder/decoder plus a preloaded motion table; no teacher dependency.
3. Start with one gravity-schema `tennis_000` checkpoint, chosen from evaluation evidence.
4. Play once then hold final reference; no VAE `a+6` recovery in the first release.
5. Treat export/parity, vendor sim2sim, and hardware commissioning as separate gates.

No current source, model, running process, or robot configuration was changed during
this planning investigation. Only this proposal was added to the repository.

---

## Implementation status (appended 2026-09-27, delegated lanes)

The proposal status above is historical. The user authorized implementing this plan; the
execution packet (`/home/agiuser/.pi/agent/vae-x2-20260927-01a0e10d/COMMON.md`) granted the
bounded source implementation only. **No robot operation is authorized, no hardware readiness is
claimed, and no checkpoint or artifact was installed as the selected hardware policy.**

Stage status against §8:

| Stage | State | Evidence / remaining gate |
| --- | --- | --- |
| 1. Contract/export | implemented, parent-gated | `mjlab/src/mjlab/tasks/tracking/distillation/export.py` + `distill export`; real five-file bundle (453 frames) with all-frame motion equality and descriptor hashes; handoff `.../aaf65f9a.../mjlab/export.md` |
| 2. Pure C++ support | implemented, parent-gated | `vae_tracking_adapter.{h,cc}`, `policy_catalog.{h,cc}`, `policy_loader.{h,cc}`, `tests/vae_loader_gate.cc`, `tests/vae_core_tests.cc`; ORT 1.23.2 loader gate + negative mutations; handoff `.../aaf65f9a.../x2/core.md` |
| 3. Shared runtime | implemented, unproven in a running controller | `hardware_runtime.{h,cc}`, `runtime_policy_logic.{h,cc}`, `inference_trace.{h,cc}`, `tests/vae_runtime_tests.cc`; all 22 translation units compile; compile+link, vendor-sim rehearsal and observe-only runs remain gates; handoff `.../b895497c.../x2/runtime.md` |
| 4. Sim2sim | not started | vendor-simulator rehearsal with the shared controller |
| 5. Hardware preparation | packaging implemented; aarch64 rerun pending | `cross-aarch64/container/package_policy_assets.py`, `cross-aarch64/package.sh`, `container/make-manifest.py`, `tests/test_package_vae_bundles.py`, `tests/test_package_vae_bundle_mock.sh`, `tests/vae_packaged_preflight.cc`, `tests/run_vae_packaged_preflight.sh`; aarch64 cross build + `verify.sh --bundle` and the PC2 CPU/observe-only check remain parent/operator gates |
| 6. Hardware commissioning | not authorized | separate operator decision with harness and independent stop |

Implemented behaviour (bounded by `--tracking-policy NAME` and `a+4`): version-2 descriptor with
`contract.json` / `encoder.onnx` / `decoder.onnx` / `motion.json` / `parity.json`; deterministic
`z = mu`; gravity decoder schema only; 50 Hz inference on the existing worker thread with the
500 Hz command/safety path unchanged; learned normalizers applied exactly once inside the graphs
(contract.json only records the frozen statistics) with no C++ normalization, no slew limit and no
joint clamp; final-reference hold with one endpoint event and
no wrap; publisher-free observe-only that exercises
the bundle; release packaging that copies the whole closure and refuses incomplete, mixed,
duplicated, escaping or altered bundles; and the `a+6` handover described below.

### `a+6` VAE handover (added 2026-09-27, operator-requested)

§6 deferred this follow-up and specified its constraints; the operator then asked for it directly
("use the same as PPO", and one implementation for simulator and hardware). Implemented as that
section requires:

- `recovery:` is a **top-level** block, deliberately not under `sim:`, and is read identically by
  `x2_sim_harness.yaml` and `x2_standing.yaml`, so the handover has a single code path with no
  environment-specific branch. Fields: `enabled` (auto-arm on every VAE engagement), `early_s`
  (default 0.16 s = 8 frames at 50 Hz, matching the PPO rehearsal's window) and `blend_s`
  (default 0.10 s). The legacy PPO `sim.recovery` block is untouched.
- The endpoint is the bundle's **KNOWN clip length** (`motion.frame_count()`), not the neural
  clamp probe §6 forbade for this lane: `VaeHandoverFrame(frame_count, fps, early_s)` is a pure,
  unit-tested function, so one bundle yields one handover frame everywhere.
- The shadow is the configured standing policy running through the existing shared shadow path
  (`ort_session_`), and its observation is built by the **standing** adapter (`VelocityAdapter`),
  never by the VAE adapter, so the 68-dim encoder schema cannot leak into it. The shadow
  inference was factored into `RunShadowInference()` and is now called from both the PPO and the
  VAE branch, so the two lanes cannot drift apart.
- `a+6` is refused (`REFUSE_AUTO_RECOVERY`) only when no handover can be honoured, and that
  refusal stays state-independent. With a known clip length and a standing policy present it
  engages on exactly the a+4 terms; the suite asserts this by comparing the verdict across all
  128 state combinations with and without the recovery request, so a+6 cannot weaken a refusal.
- Readiness requires both the clip clock reaching the handover frame and a shadow result produced
  for **this** engagement (`VaeHandoverDue`). A missing or stale shadow result refuses the
  handover and keeps the final-reference hold instead of seeding standing from an unrelated
  action history.
- Execution (`ExecuteVaeRecoveryHandover`) seeds `prev_action_` from the shadow, re-inits the
  pipeline on the standing metadata with the blend, invalidates all VAE request state and bumps
  the engagement generation, so any in-flight VAE result is rejected afterwards.

Not yet established here: the handover has not been rehearsed in the vendor simulator or run on
hardware, and `a+4`'s endpoint-hold stability is still unmeasured — which is precisely why the
handover is the safer endpoint. Both remain operator gates. The shadow extraction touches the PPO
handover's code layout; its behaviour is unchanged (the body was moved verbatim and the reported
shadow timing still uses the caller's `t0`), but the PPO lane has not been re-rehearsed in sim
since, so that rehearsal remains the operator's re-verification.

Not done deliberately: multi-teacher M4, symmetry augmentation, retraining, diffusion, latent
editing/streaming, multi-clip switching, sampled-latent execution, quantisation, and any change to
PPO/standing/vendor behaviour. Endpoint-hold stability is unmeasured, and the two-graph latency
budget (each policy step must fit the trained 20 ms period) has not been measured on x86 or PC2.

## Multi-teacher v3 bundles and the mjlab cohort exporter (2026-09-28)

`a6aeea5` (VAE lane + a+6) and `fba63e1` (multi-teacher v3 controller side) landed first.
The v3 format: one shared student (encoder/decoder stamped with the cohort model_id and a
cohort contract_id) plus an ordered members list, one `{contract, motion, parity}` triple per
teacher in manifest order; member contracts stay byte-shape v2 so the C++ deployment parser is
unchanged. The controller keeps a stateless rotation pointer (starts at member 0 each start;
a+6/a+4 engage `members[next]`; the pointer advances exactly once per completed engagement).

The mjlab-side exporter (this milestone) extends `distill export` for version-2/3 M4 cohort
checkpoints:

- `export_cohort_bundle(checkpoint, manifest, output_dir, repo_root=..., asset_audits=...)`
  in `src/mjlab/tasks/tracking/distillation/export.py`.
- `--asset-audits` is a JSON index mapping every manifest member's teacher id to that member's
  audit file, each produced by `make_export_audit` against a pinned single-teacher environment
  of that member (the same audited producer as v2; no new audit contract).
- Refusals: missing/extra audits, audits describing different compiled robots (asset digests,
  sensor/anchor provenance, audited gains), stored/manifest member-order disagreement,
  non-gravity schema, non-50Hz cadence, more than 256 members, checkpoint member digests
  not matching the live manifest (via `load_cohort_member_inference` + `require_member_matches`).
- Layout: `vae-<manifest-name>/shared/{encoder,decoder}.onnx`,
  `vae-<manifest-name>/<teacher_id>/{contract,motion,parity}.json`, descriptor
  `vae-<manifest-name>.yaml` (+ contained `bundle.json` copy with bundle-relative paths).
- Cohort contract_id binds the ordered member list (teacher ids + member contract ids) plus
  the shared semantics; it is the id stamped into both graphs and the descriptor's top-level
  `contract_id`. Member contracts keep their own contract ids (per-teacher provenance differs).

Verified end-to-end (2026-09-28):
- mjlab tests: `test_tracking_distillation_export.py` (11 tests incl. cohort fixture),
  full affected suites 144 passed.
- Real export smoke: three audited CPU environments (tennis_000/tennis_001/tennis_002_ss),
  export of `logs/distillation/mixed-10k/checkpoint-final.pt`, structural verification
  (member frames 453/340/320, q/dq byte-equal to the source npz).
- Install as `mixed` into a local store (`install_mixed_bundle.py`), then the C++ production
  loader gate in the pinned container: resolves, hash-verifies, loads with real ORT 1.23.2,
  three distinct members in manifest order, rotation wrap, valid LoadedPolicyJson.

Still open (deliberate): deployment-side runtime validation of the real `mixed` bundle in the
sim harness (a+6 cycling through three teachers), which is the same gate style as the v2
per-bundle sim run and was deferred until the real bundle existed.

Superseded in part (2026-09-29): the stateless member rotation described above was replaced by an
explicit operator `r<id>` member menu that runs on `a+4`/`a+6`; see
[PLAN-vae-member-menu.md](PLAN-vae-member-menu.md).
