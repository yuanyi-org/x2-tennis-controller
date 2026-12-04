# Plan: automatic per-policy tracking anchor selection

> **Note (2026-10-17):** the observation builder this plan refers to,
> `HardwareRuntime::AssembleObservation`, was deleted in commit `330fc0f`. It had no caller
> after synchronous manager inference took over. The live observation path is the policy-manager
> observation feed (`BuildManagerObservation` / `FeedManagerObservations`). Read the references
> below as the design record of 2026-09-24, not as a description of current code.
## Goal and operator interface

Launching a named mjlab tracking policy must automatically select the correct measured
anchor and reference anchor from the policy's ONNX metadata:

```bash
./start_controller.sh --tracking-policy pelvis-anchor
```

No `--anchor` flag, filename heuristic, per-policy C++ branch, or anchor override in YAML.
The same controller binary and selection logic must work in simulation and on hardware.
Existing torso-anchor policies retain their current behavior.

**Status:** implemented and offline-validated (2026-09-24). All delegated workers and
reviewers used `lingzhi/deepseek-v4-flash`; the parent completed final integration fixes
and verification. The x86 build, numerical/regression checks, AddressSanitizer run and
aarch64 package gates passed. Live simulator/controller operation and robot activation
remain operator-owned and were not performed. See completion evidence below.

## Findings from the current source and actual export

- mjlab's new task changes `commands["motion"].anchor_body_name` from `torso_link` to
  `pelvis`. Its tests explicitly establish that the actor layout, action configuration,
  and the rest of the parent task configuration are unchanged.
- `mjlab/src/mjlab/tasks/tracking/rl/runner.py` already attaches `anchor_body_name` and
  ordered `body_names` to the saved tracking ONNX. No new metadata format is necessary.
- The installed `config/rl_model/pelvis-anchor.onnx` already declares `pelvis`, has
  `obs [1,164]` and `time_step [1,1]`, and includes the existing observation contract.
  Its body list puts pelvis at index 0 and torso at index 7; these indexes are facts
  about this export, not constants to bake into the controller.
- `policy_loader.cc::ValidateTracking` currently rejects all anchors except `torso_link`.
- `TrackingAdapter` already selects the reference row by name and accepts an abstract
  `robot_anchor_quat_w` for its rotation calculation. Most of its math can stay intact.
- `hardware_runtime.cc` always calls `ReadTorsoOrientationLocked` for anchored tracking:
  during live observation assembly, fresh tracking entry, and standing-to-tracking switch.
  Relaxing the loader alone would silently feed the wrong measured orientation.
- `/aima/hal/imu/torso/state` is the existing pelvis IMU input despite its topic name.
  Both old and new policies use pelvis-frame angular velocity. Projected gravity, when
  present in another policy variant, is also pelvis-frame and independent of the anchor.
- Inference traces currently call both measured and reference anchors `*_torso_quat`.
  Those labels must not be reused for pelvis data.

Paths below are relative to `x2_docker/x2_controller/x2_rl_deploy_controller/` unless noted.

## Required frame contract

| Policy observation contract | Measured robot anchor | Reference anchor | Gyro / gravity |
|---|---|---|---|
| Anchor term + `anchor_body_name=pelvis` | Validated, normalized pelvis IMU quaternion | `body_quat_w` row resolved from `body_names` for pelvis | Pelvis, unchanged |
| Anchor term + `anchor_body_name=torso_link` | Existing pelvis IMU + measured waist yaw/pitch/roll FK | `body_quat_w` row resolved for torso_link | Pelvis, unchanged |
| No anchor term, e.g. gravity-only | Not required or computed | Not consumed as an anchor | Existing behavior |

At each engagement, capture the existing yaw-only alignment using the **selected** pair:

```text
A = yaw(robot_anchor_at_entry) * inverse(yaw(reference_anchor_at_start_frame))
R = rotation(inverse(robot_anchor_now) * A * reference_anchor_at_cached_frame)
motion_anchor_ori_b = [R00, R01, R10, R11, R20, R21]
```

Preserve authored reference roll/pitch, existing reference-cache timing and the current
motion-clock behavior. Do not add yaw alignment to gyro/gravity or transform them to torso.

## Implementation sequence

### 1. Resolve and validate a supported anchor contract at load time

Primary files: `src/policy_loader.cc`, `include/x2_rl_deploy_controller/policy_loader.h`,
`src/tracking_adapter.cc`, `include/x2_rl_deploy_controller/tracking_adapter.h`.

- Introduce one shared, validated anchor representation (none / pelvis / torso-link).
  Resolve it once from the checked ONNX metadata and carry it into the runtime/adapter.
  Keep the body name and resolved reference index alongside the selection.
- For anchor-observing policies, accept exactly `pelvis` and `torso_link`. Reject missing,
  empty or unsupported names, missing/ambiguous body entries, and incompatible reference
  tensor shapes before launch. Resolve the reference row by name, never by fixed index.
- Keep gravity-only policies free of an anchor requirement. Metadata about a tracked
  motion body must not force FK when the observation plan does not consume an anchor.
- Ensure direct adapter initialization cannot bypass the supported-anchor contract;
  update synthetic tests that currently use the invented body name `torso` as needed.
- Keep named-policy resolution, sidecar schema, gain/timing settings, ONNX byte/hash
  handling and the shared `PrepareControllerLaunch` preflight/runtime path unchanged.
- Do not silently default an invalid or absent required anchor to torso or pelvis.

**Done when:** loader tests accept valid exports for both frames and reject invalid
contracts. Preflight and runtime adopt the same resolved selection.

### 2. Use one selected-anchor reader throughout the runtime

Primary files: `src/hardware_runtime.cc`, its header, and `src/x2_kinematics.cc` / header.

- Replace the torso-only runtime entry point with a selected-anchor reader, e.g.
  `ReadTrackingAnchorOrientationLocked`, using the immutable loaded contract.
- Pelvis branch: require a received IMU, reject non-finite/degenerate quaternions,
  normalize, and return the measured pelvis orientation directly.
- Torso branch: preserve `ComputeX2TorsoOrientation` and its measured waist-joint checks.
  Keep source selection/math testable without ROS, rather than hiding all branching
  inside the runtime node.
- Use this same reader in all three current call sites:
  1. `AssembleObservation` during every tracking cycle.
  2. Fresh tracking engagement, including tracking-with-recovery entry.
  3. Standing-to-tracking switch/re-entry, when yaw alignment is recaptured.
- Use the same selected reference row for the initial probe and subsequent updates.
  Reject an invalid selected reference quaternion rather than normalizing zero or silently
  retaining an old anchor. Preserve existing fault-to-damping behavior.
- Retain joint and IMU freshness checks, engagement-generation isolation, locking,
  reference holding, blends and recovery behavior. Pelvis selection removes waist FK
  dependence for the anchor calculation, **not** the policy's need for waist joint state.
- Do not change subscriptions or sensor callbacks: sensor identity stays independent of
  which policy frame is selected. Do not change standing or vendor policy behavior.

**Done when:** nonzero waist rotations change the torso anchor but not the pelvis anchor,
and fresh entry, re-entry and live observation all obey the same selection.

### 3. Make preflight and evidence report the actual frame

Primary files: `src/policy_loader.cc`, `src/hardware_runtime.cc`,
`include/x2_rl_deploy_controller/inference_trace.h`, `src/inference_trace.cc`.

- Extend the existing checked-policy JSON and startup summary with resolved anchor name,
  reference index and orientation source (`pelvis_imu`, `pelvis_imu_plus_waist_fk`, or absent).
  Remove the diagnostic fallback that invents `torso_link` for a missing required anchor.
- Add frame-neutral measured/reference anchor quaternion fields and presence flags to
  inference traces, with explicit anchor name/source. Keep yaw-alignment provenance.
- For backward compatibility, retain old torso fields only as truthful torso-only aliases;
  their presence flags must be false for pelvis policies. Never label pelvis data as torso.
  Add trace serialization tests and update any affected consumers.
- Update `x2_docker/README.md`, relevant deployment/setup documentation and adapter
  comments. Also correct the mjlab config docstring that describes torso-only deployment;
  do not change the task or exporter behavior just to support this controller feature.

**Done when:** `--check-config`, startup logs, manifests and traces agree on the selected
frame, and a trace contains sufficient data to reconstruct the actual anchor observation.

### 4. Prove contract and numerical correctness before motion tests

Extend the existing tests rather than creating a separate controller implementation:

- `tests/generate_policy_loader_fixtures.py`, `tests/loader_contract_tests.cc`:
  valid pelvis/torso exports; missing/unknown/duplicate anchor cases; reordered `body_names`;
  correct JSON diagnostics; unchanged named-policy and legacy torso behavior.
- `tests/hardware_logic_tests.cc`: source selection with nonzero pelvis roll/pitch/yaw and
  mixed waist rotations; quaternion normalization/sign equivalence; invalid IMU/reference
  inputs; torso-only FK requirements; entry/live/re-entry consistency; gravity-only bypass.
- `tests/parity_harness.cc`, fixture generator and `tests/check_tracking_numeric_parity.py`:
  add pelvis coverage that starts with **raw pelvis + waist measurements**, not just an
  already-selected anchor quaternion. Compare observation assembly with mjlab's frame
  subtraction and 6D rotation convention. Include distinct pelvis/torso reference rows.
- Use an observation-sensitive actor to prove the resulting ONNX actions agree; repeat
  with the actual pelvis export at selected reference frames. A zero-output fixture alone
  cannot detect wrong input frames. Test action parity on identical observations separately
  from closed-loop robot behavior.
- Regression coverage: torso 164, pelvis 164, gravity-only 161, gravity-plus-anchor 167,
  existing velocity-scaled tracking, standing, recovery handover and permitted re-entry.
- Use existing build/test entry points, including `./build_controller.sh sim --test` inside
  the container; run fixture/parity checks explicitly where they are not automatic CTest
  cases. Extend tooling/release tests if their expected diagnostics change.

**Done when:** tests fail for the original torso-only wiring, then pass for both anchors,
without changing unrelated observation terms or the action pipeline.

### 5. Validate the actual named policy and package for deployment

- Read-only preflight first, using the already-installed real export:

  ```bash
  ./start_controller.sh --tracking-policy pelvis-anchor --check-config
  ```

  Expect anchor `pelvis`, direct pelvis-IMU source, the metadata-resolved row, 164
  observations and 31 actions. Recheck representative existing named policies.
- In an operator-authorized simulation session, launch normally with `--tracking-policy
  pelvis-anchor`, enable diagnostic traces in a copied config, and check initial engagement,
  several reference frames with waist motion, standing-to-tracking re-entry and recovery.
  Verify both selected quaternions and all six anchor observation elements from the trace.
- Distinguish correct input plumbing from policy quality: successful loading or a short
  upright rollout is not by itself evidence of numerical parity or hardware readiness.
- Build the aarch64 controller and include the policy and existing sidecar using the
  release packaging workflow (`--include-policy pelvis-anchor`). Recompute release
  manifests/checksums via packaging, not by hand. Run packaged `--check-config` too.
- Do not activate a release or command the real robot automatically. Hardware engagement
  stays operator-controlled after offline and sim validation.

## Detailed delegated execution plan

### Baseline, ownership and authority

- Main implementation checkout: `/home/agiuser/projects/x2_docker`, branch `main`,
  starting HEAD `872d52723a2d6e1a109bdfebc738ae081cf7f5e8`.
- Initial X2 change is this untracked plan only. Existing ignored ONNX/sidecar assets
  are inputs, not files to replace, regenerate or commit.
- `/home/agiuser/projects/mjlab` is a read-only reference for children. It already has
  unrelated changes in `env_cfgs.py` and an untracked `csv_state_recorder.py`; preserve
  both. The parent may later make the narrowly scoped stale-docstring correction after
  inspecting its current diff, but no task/exporter behavior change is authorized.
- Topology: **multi-seam**, with independently testable contract/math, runtime/evidence,
  and numeric-parity boundaries. Use serial exclusive checkout ownership, not parallel
  writers. This retains the installed ignored policy assets and existing container paths
  without requiring a commit/stash or inventing worktree bootstrap. At any moment only
  one child owns mutation rights; the parent does not edit during child execution.
- Every child uses fresh context and exact model `lingzhi/deepseek-v4-flash`. Children do
  not delegate. Reports are bound to runtime-managed output artifacts, not repo-root
  scratch files. No commits, staging, push, simulator/controller start/stop, release
  activation, remote robot commands, dependency upgrades or unrelated cleanup.
- An infrastructure failure stops the sequence and preserves the diff. The parent
  decides same-protocol recovery; no silent model/CLI fallback.

### Lane board (serial dependency order)

All mutation lanes use the exact X2 checkout above with `worktree:false`; each starts
only after the previous owner has returned its durable handoff. There are no concurrent
writers and no automatic Git merges.

| Lane | Exclusive implementation boundary | Required handoff / next gate |
|---|---|---|
| A — contract and math | Anchor type/resolver and quaternion helpers; loader and tracking adapter; loader fixtures/tests and focused pure-logic tests; necessary CMake source wiring | API signatures, changed files, targeted test commands/results, remaining runtime consumers |
| B — runtime and evidence | `hardware_runtime.{cc,h}`, inference trace schema/serializer/tests, adapter-context comments | All three anchor call sites wired, failed-reference handling, truthful trace fields, focused tests |
| C — parity and operator docs | Parity harness/generator/Python oracle; focused new test fixtures; X2 README/setup/deployment docs; narrowly necessary test-target wiring | Raw-sensor numerical tests, actual-model parity path, exact invocation, unchanged-frame regression evidence |
| D — integration only | Boundary/API/build/test glue only after A/B/C handoffs; no redesign or broad feature commission | Buildable combined candidate, executable validation commands, exact pass/fail/skipped inventory |
| E — fresh review | Read-only final X2 diff and test evidence | Source-cited P0/P1/P2 findings and explicit review verdict |
| Parent — acceptance | Report synthesis, accepted bounded fixes, final build/preflight/package evidence and user handoff | Final diff inspection; no false claim of live/hardware validation |

### Cross-lane interface contract

Lane A chooses the smallest concrete API satisfying these invariants and records its
exact names/signatures so B/C consume it rather than create competing resolvers:

1. One shared supported-anchor representation: none, pelvis, torso-link; one resolver
   validates required metadata and the unique body-name-to-reference-row mapping.
2. The loaded policy carries the resolved contract, and the adapter exposes the same
   immutable selection. Compatibility overloads may resolve through the shared helper,
   but must not bypass validation or silently accept invented names such as `torso`.
3. A ROS-free selected measured-orientation helper accepts pelvis quaternion and only
   needs waist angles for torso selection. Invalid inputs leave outputs/state unchanged
   and return a useful error. `none` does not manufacture a measured anchor.
4. A shared selected-reference reader validates row bounds, shape and quaternion before
   use. Entry/update APIs must expose failure so runtime can latch damping rather than
   proceed with an identity/default/stale reference. Preserve cache/clock state on failure.
5. Gyro/gravity and all non-anchor observation/action semantics remain untouched. Keep
   the existing yaw-only alignment formula and row-major 6D encoding.
6. Trace schema additions are frame-neutral and backward-compatible: explicit anchor
   name/source/index plus actual/reference quaternion and flags. Old torso aliases are
   populated only for torso; pelvis policies must leave their presence flags false.

### Required test matrix and failure evidence

- Loader: valid pelvis and torso; absent/empty/unsupported anchor; absent/duplicate body
  entries; reordered bodies; inconsistent output shape; invalid selected quaternion;
  anchor-free gravity policy; named and legacy compatibility; correct preflight JSON.
- Math: mixed pelvis yaw/roll/pitch plus mixed waist yaw/pitch/roll; quaternion sign and
  scale equivalence; zero/NaN/Inf rejection; pelvis anchor invariant to waist changes;
  torso anchor matches FK; pelvis anchor calculation does not require waist FK inputs.
- Lifecycle: fresh entry, later live frame, standing-to-tracking re-entry and recovery
  entry all use the same selection. Invalid reference updates cannot leave a valid stale
  anchor in use or advance the motion clock. Joint freshness requirements stay intact.
- Numeric oracle: raw pelvis and waist measurements produce different torso/pelvis
  anchors; reference rows are deliberately different. Compare full observations using
  mjlab math, then observation-sensitive ONNX actions. Observation atol `1e-5`, action
  atol `1e-5` / rtol `1e-4`; do not relax tolerances to mask a mismatch.
- Actual export: run the installed pelvis ONNX at several valid reference frames with
  frozen nonzero observations and compare C++/Python outputs. Preserve model bytes and
  hashes. A filename change or matching width is not proof of compatibility.
- Regressions: torso164, pelvis164, gravity161, gravity+anchor167, scaled164, standing,
  vendor behavior, recovery and named-policy wrapper/preflight semantics.
- Trace: round-trip frame-neutral fields, selected reference and yaw alignment;
  truthful legacy torso aliases; malformed reference does not appear as a valid trace.

### Validation environment and delivery order

- Host has `g++`, Eigen/yaml-cpp tooling, `uv` and Docker; `x2-humble` is running.
- Run `./build_controller.sh sim --test` **from the host X2 checkout**. The script runs
  pure-logic tests on the host and builds the controller inside the existing container.
  Do not call it from inside the container (older plan wording below is superseded).
- Pure-logic and trace tests can be compiled/run independently. Loader fixtures and
  numerical parity require explicit generation/run steps; the current parity harness
  is not registered with CTest. Keep generated fixtures/logs in unique temporary paths.
- Python numerical checks use `uv run --offline --project /home/agiuser/projects/mjlab
  --no-sync python ...`; do not install/upgrade packages or alter the mjlab environment.
- Only read-only controller modes (`--check-config`, `--list-policies`) are authorized
  for validation. Test the built controller with the real pelvis asset and representative
  torso/gravity assets; distinguish policy compatibility from command readiness.
- Parent runs long final builds through background monitors. If the aarch64 build
  environment is available, build/package with `--include-policy pelvis-anchor` and
  validate the packaged artifact without deploying or activating it. Report any genuine
  environment block explicitly rather than bypassing release gates.
- Fresh review follows integration. Parent classifies each concrete finding and sends
  bounded accepted repairs to retained component owners when useful; no blind review
  loop or optional cleanup. Re-run checks affected by any repair.

## Completion evidence (2026-09-24)

### Delivered behavior

- `--tracking-policy NAME` reads the ONNX anchor contract: pelvis uses normalized pelvis
  IMU orientation; torso_link uses the existing pelvis-plus-waist FK. No new launch flag.
- Initial engagement, live observations, reference updates and tracking re-entry use the
  same selected frame. Gyro/gravity and motor-command behavior are unchanged.
- Loader and direct adapter validation share the anchor validator. Malformed/ambiguous
  required metadata and invalid selected reference quaternions fail closed. Gravity-only
  contracts keep NONE selection and do not inspect unused anchor inputs.
- Frame-neutral traces include measured/reference anchor, source, row index and yaw
  alignment. Legacy torso aliases are populated only for torso policies.
- The checked-policy JSON's `frame_conventions.anchor_orientation` is now an object
  `{name, source, reference_index}` for anchored tracking, and remains `"absent"` when
  no anchor term is consumed. Machine consumers expecting the old torso string must
  use the object's `name` field; the repository's JSON regression test was updated.

### Verified on the final source

| Check | Result |
|---|---|
| Host hardware logic + x86 ROS/container build | PASS |
| CTest hardware logic, inference trace and loader groups | 3/3 PASS |
| Explicit generated loader fixtures, including zero reference and bad anchor contracts | PASS |
| Numerical observation/action parity | 12 cases PASS |
| Real pelvis ONNX full observation/action parity | Frames 0, 10, 50 PASS; max obs error about 2.1e-7 |
| Parser-negative checks | 7/7 PASS |
| Whole-checker missing-real-frame negative | Correctly exits nonzero |
| AddressSanitizer harness + independent parity oracle | PASS; leak detection disabled for prebuilt runtime |
| JSON round-trip and loader JSON contract | PASS |
| Named launch/package mocks and analyzer/package asset scripts | PASS |
| Real named x86 preflight | Pelvis, torso+gravity, gravity-only and legacy torso PASS |
| Python semantic lint (`ruff --select F`) | PASS |
| Full flake8 style suite | FAIL; baseline also failed, no claim all current findings pre-existed |
| aarch64 build and hardware/named-policy package gates | PASS |
| Packaged `SHA256SUMS` verification | 1,882 files PASS |

The first final-check attempt incorrectly invoked standalone tooling scripts through
pytest; rerunning their documented `main()` entrypoints passed. The host ASan launch
initially encountered `/etc/ld.so.preload` ordering; retrying with libasan first for the
single test process passed without changing the machine-wide audit configuration.

### Artifacts and remaining operator checks

- Release directory: `dist-aarch64/x2-policy-pelvis-anchor-20260924-205433/`.
- Archive: `dist-aarch64/x2-policy-pelvis-anchor-20260924-205433.tar.gz` (about 17 MB).
- Includes the unchanged `pelvis-anchor.onnx` and its existing sidecar, alongside the
  release's standing and legacy-tracking defaults.
- Pelvis model SHA256: `ea9441d342c8fffbc6ec69862240c200ec5f7e2ed6bd494df46dc95202dabfcf`.
- Detailed local logs and preflight JSON: `/tmp/x2-pelvis-anchor-01a0d2ef/final/`.
  Key logs: `x86-validation.log`, `final-package.log`, `release-checksums.log`,
  `style-lint.log`; reproducible command scripts are in the parent directory.
- Delegated review/fix reports are retained under the session's subagent artifacts;
  final source also received parent inspection and regression fixes after that review.
- Validation was performed before committing the source changes. No simulator/controller start/stop, robot operation,
  remote deployment or release activation was performed. No mjlab file was edited by
  this workflow; its unrelated concurrently changing files were not reset or restored.
- Remaining: operator-run closed-loop sim2sim and subsequent controlled hardware
  validation. Offline parity proves frame/data plumbing, not trained policy stability.

## Scope boundaries and acceptance

No retraining, new estimator, IMU-topic switch, gyro-frame change, DR at deployment,
policy-filename inference, new CLI mode, gain change, motion retiming or motor-safety
relaxation is needed. No export rewrite is expected for the inspected pelvis policy.

The feature is complete when selecting a policy **by name alone** selects both measured
and reference anchor correctly at startup and throughout tracking/re-entry; existing
policies remain compatible; unsupported contracts fail before control; and diagnostics
and numerical tests independently demonstrate the frame choice.
