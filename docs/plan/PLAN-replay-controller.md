# X2 recorded-command replay — lean implementation plan

## Implementation and smoke evidence — 2026-10-07 (+08)

The tool is implemented in `analysis/replay_controller/`.
Usage: [`../../analysis/replay_controller/README.md`](../../analysis/replay_controller/README.md).
Two focused `ds-oc/deepseek-flash:high` workers completed in parallel under workflow `78964656`.
The parent integrated their components and added the CLI, example episodes, and error outputs.
No production controller or vendor asset changed. No robot operation occurred.

Checks:

- The small loader check passes.
- Raw-bag loading in an isolated ROS container matches the prepared command/state arrays for all four groups.
- Capture time origins agree for this bag.
- Four headless episode replays complete with 31 joints, finite arrays, and no missing command steps.
- Output counts are 624, 633, 639, and 663 samples at nominal 100 Hz output.
- Corrected ghost rendering includes 35 valid mesh geometries. Offscreen and bounded GUI checks pass.
- A 100 ms command-delay/identity-orientation option check passes.

The parent fixed ghost mesh asset IDs, raw-bag time origin, capture-end defaults,
restart counters, and explicit reporting of missing initial state/gains.
The first monitor command failed before execution because its shell did not support `pipefail`.
An explicit Bash monitor then completed. One artificial GUI-close check timed out during shutdown.
A smaller actual-close-path check completed normally. No matching replay process remained after inspection.

Smoke artifacts: `/home/agiuser/data/20261007T062252Z_12-teacher/analysis/replay_smoke/`.
All four simulated bases reach the ground during full open-loop replay.
This is descriptive software output under assumed base conditions, not a model-fault conclusion.
Exact vendor-application parity and hardware causality remain unmeasured.

## Single-frame extension — 2026-10-07 (+08)

The user tried the original replay and reports that it works as expected.
The headless `--single-frame` extension is implemented in `single_frame.py`.
`--frame` selects a zero-based recorded state-message offset from the window start.
`--frame-group` selects the anchor clock (default leg); it is not a policy/reference frame.

The mode initializes recorded q/dq and pelvis orientation at the chosen state timestamp.
Angular velocity uses the recorded pelvis gyro when available; linear velocity remains assumed zero unless supplied.
It freezes one recorded command per group while PD feedback uses simulated q/dq.
It advances to the next strictly later anchor timestamp, with a fractional final physics step when needed.
It compares next q/dq and their changes, then prints and saves JSON/CSV without a GUI.
Source indices, sample ages, asynchronous state updates, and ignored later commands are logged.

A small synthetic check proves that later command changes cannot affect this transition.
It also checks endpoint timing and response-error arithmetic.
Two actual-capture transitions complete with 31 finite joint results:
`inc009_first --frame 100` (leg interval 1.939296722 ms), and
`inc010_repeat --frame-group head --frame 20` (head interval 3.083467484 ms).
The existing headless whole-window path still passes a short check.
Artifacts: `/home/agiuser/data/20261007T062252Z_12-teacher/analysis/single_frame_smoke/`.
This remains a diagnosis result under partial base/actuator state, not causal or hardware validation.

## Goal

Compare a recorded hardware response with a simulated response to the same commands.
This is an open-loop diagnosis tool. It does not decide policy quality or hardware readiness.

## Implementation scope

Add a standalone Python tool under `analysis/replay_controller/` in `x2_docker`.
Do not change the production controller, vendor assets, or existing simulator launchers.

Use the vendor MuJoCo scene and the installed host MuJoCo Python package.
Run one physical robot with software proportional–derivative (PD) control.
Render a second, recorded-pose robot as a display-only ghost in the same window.
The ghost has separate simulation data and cannot affect physics or contacts.
Side-by-side offsets affect display only. An overlay option permits direct visual comparison.

The first version calls MuJoCo directly. It does not publish live ROS commands.
ROS is needed only to decode a raw bag. Prepared analyzer output works without ROS.
This avoids changes to the prebuilt vendor application and live robot topics.
The software PD path emulates the documented vendor command semantics.
Do not call this exact vendor-application parity until separately measured.

### Inputs

- Finalized capture root or prepared `analysis/series.npz` plus `summary.json`.
- Start/end times in seconds from the first bag message.
- Optional episode name from a small JSON episode file.
- Optional model path, command delay, initial base height, and display speed.
- Initial base velocity is zero unless explicitly supplied.

Use recorded command position, velocity, effort, stiffness, and damping.
Map command and state columns by joint name.
Use bag receive timestamps by default. Preserve group-specific sample times.
Hold the latest command at each physics step. Hold measured joint samples for the ghost.
Keep missing inputs visible; do not create silent inferred command values.

### Simulation and initialization

Initialize joint position and velocity from measured states at the selected start.
Use the pelvis IMU orientation for the floating base when available.
The hardware `/aima/hal/imu/torso/state` topic describes the pelvis mount in this capture family.
The chest IMU describes the upper torso. Do not apply chest orientation as pelvis orientation.
Report the selected IMU source and the assumed frame alignment.
Do not infer global travel or base velocity from IMU integration.

Base XY starts at zero. Base height is an explicit assumption.
A geometric foot-to-floor estimate may serve as the default, but record its value and method.
The ghost has fixed assumed base position and recorded base orientation when available.
Its global path and contacts are not hardware ground truth.

At each physics step apply:

`tau = effort + stiffness * (q_target - q) + damping * (dq_target - dq)`

Respect the model motor limits and joint force limits.
Keep the vendor timestep and integration settings.
Command delay defaults to zero and is an explicit diagnostic option.
Advance simulated time independently of GUI wall time. Display speed does not change physics.

### GUI and output

- One window: physical robot and translucent recorded-pose ghost.
- Pause/resume, restart, and display speed; overlay or side-by-side display.
- Headless mode for a selected episode or short window.
- Save a compact time series with simulated and measured joint positions/velocities.
- Save per-joint error metrics and initialization assumptions in JSON/CSV.
- No pass/fail verdict, causal classifier, or automatic parameter fitting.

## Shared module contract

`data.py` provides:

- `JointSeries(names, t, position, velocity, effort, stiffness=None, damping=None)`.
  Times are float64 seconds from the first bag message.
- `ReplayData(commands, states, imu, duration, metadata)`.
  Group keys are `leg`, `waist`, `arm`, and `head` when present.
  IMU entries provide `t`, `q` in `[w,x,y,z]`, and `w` when present.
- `load_capture(path) -> ReplayData`.
  Accept a capture directory, prepared analysis directory, or `series.npz` path.
  A raw bag uses a lazy import of the existing analyzer inside a ROS environment.
- `sample_joint(series, t) -> dict`.
  Return held arrays for `position`, `velocity`, `effort`, `stiffness`, and `damping`.
  Omit unavailable optional fields. Before the first sample, return no sample.
- `sample_imu(imu_entry, t) -> dict` with held `q` and optional `w`.

The simulator worker can use a tiny synthetic implementation of this contract for its smoke check.
The parent integrates the actual loader after both component handoffs arrive.

## Work split

This is multi-seam work: bag data ingestion and simulation/display are separate contracts.

| Lane | Working directory | Exclusive source ownership | Check | Handoff |
|---|---|---|---|---|
| Data loader | `worktrees/x2_docker/replay-data` | `analysis/replay_controller/data.py`, `test_data.py` | One tiny sample-hold check and load the prepared capture | Files and concise component report |
| Simulation | `worktrees/x2_docker/replay-sim` | `analysis/replay_controller/sim.py` | Short headless synthetic or real-model run | Files and concise component report |
| Parent integration | `x2_docker` after both workers finish | CLI, README, example episode JSON; component seam fixes | Actual-bag bounded smoke and output inspection | Runnable tool and usage commands |

Both workers use `ds-oc/deepseek-flash:high` with fresh context.
Both isolated worktrees start at `bee02ca6306558cea5992a7e317cd2536bdc7a16`.
The primary checkout has unrelated changes. Leave them unchanged.
No automatic commits, remote jobs, robot operations, or production-controller launch.

## Initial data and model

Capture: `/home/agiuser/data/20261007T062252Z_12-teacher/`.
Prepared data: its `analysis/series.npz` and `analysis/summary.json`.
Episode source: its `controller-intervals.md`.

| Episode | Start (s) | End (s) |
|---|---:|---:|
| inc009_first | 2.701925671 | 8.926887828 |
| inc010_first | 24.388760864 | 30.706886621 |
| inc010_repeat | 115.360962302 | 121.731615334 |
| inc011 | 193.516437779 | 200.132101425 |

Default scene:
`/home/agiuser/projects/x2_references/aimdk-aarch64-artifacts/extra/x2_rl_deploy/x2_rl_deploy_mujoco/configuration/robot/lx2501_3_t2d5/model_info/scene.xml`.

## Validation budget and exclusions

Use only a small sample-hold check and bounded headless runs.
Inspect actual output joint coverage, timestamps, and finite values.
Test ghost drawing with an offscreen frame if the local display permits it.
Do not add broad test suites, deployment gates, hash manifests, or acceptance frameworks.

Defer automatic parameter sweeps, native DDS replay, full base-state estimation,
and automatic short-window batches. Manual start/end selection already permits short-window checks.
The first result measures response differences under stated assumptions, not their cause.
