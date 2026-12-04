# Estimator integration: remaining work

Date: 2026-10-12 (+08).
This brief supplements `PLAN-hardware-root-state-integration.md` and the status check of 2026-10-12.

## Authority

The operator authorizes a baseline commit, then subagent implementation of the remaining controller integration.
All implementation and review agents use `ds-oc/deepseek-flash:high`.
The operator performs the later robot test.
No child may commit, push, install a controller, deploy, contact the robot, or operate hardware.
Local builds and software tests are authorized.
No gain, model, filter tuning, or raw-UWB speed gate change is authorized by this brief.
A physical result remains unknown until the operator tests it.

## Contract

- The estimator supplies planar position, velocity, yaw, and readiness.
- The controller constructs the frozen 135-value `WorldState` with 20 tracked bodies.
- Forward kinematics runs in C++ with the generated X2 model table.
- Root and body velocities use the world frame.
- The topic named torso IMU supplies pelvis attitude and gyro in the existing runtime; verify actual frame use from source.
- Relative height comes from inertial propagation, not the UWB `position.z` value.
- No absolute height source exists. State this limit; do not use a reference pose as measurement.
- Sensor age must not exceed 100 ms. Receipt age alone is insufficient.
- Readiness must expire if diagnostics stop.
- Both `a+7` and `a+8` require a usable state when `require_ready` is true.
- Invalid state or estimator loss during engagement requests standing and suppresses further D5 dispatch.
- `a+8` starts from standing; existing guided clocks and endpoint handover remain unchanged.
- Hardware D5 requires an explicit hardware state declaration. Simulation state must never authorize hardware operation.
- Default hardware configs remain unchanged. Add an opt-in config for the new path.
- Keep simulation snapshot behavior and all frozen VAE/D5 contracts unchanged.
- The estimator stops 10 s after consumer loss. Use a 300 s initial consumer grace consistently.
- Large raw UWB displacements represent real motion in this capture. Do not reject them by speed.

## Implementation topology and ownership

Classification: multi-seam. Each component has a distinct testable contract.
All writers run serially in `/home/agiuser/projects/x2_docker`, branch `main`.
Serial ownership replaces concurrent worktree isolation because the operator selects the primary checkout.
No writer overlaps another writer or a source-changing parent action.
Each child returns a durable handoff before the next child begins.

| Lane | Exclusive component | Allowed files | Gate | Handoff |
| --- | --- | --- | --- | --- |
| Freshness | Provider and node input validity; launcher lifetime | `hardware_state_provider.{h,cc}`, provider tests, root-state config parser fields, node publication validity, launcher and mock tests, CMake dependency declarations | delayed/future sensor stamps, diagnostics expiry, lost inputs, launcher cleanup | managed freshness output |
| Kinematics | Pure C++ table walk | new FK header/source and generated header; `tools/x2_kinematics/`; new pure tests and target | C++ positions and velocities versus Python/MuJoCo fixtures; exact 20-body order; name mapping | managed kinematics output |
| Integration | Wire completed components into D5 | runtime and lane headers/sources, policy loader and main refusal, source config fields, opt-in config, focused integration tests, package wiring and handoff docs | admission, failure-to-standing, source identity, no hardware/sim cross-use, simulation regressions | managed integration output |
| Review | Independent inspection and focused tests | read-only source; managed review output only | current diff, claimed tests, frame/height limits, no substitutions | managed review output |

## Focused validation

Use the existing `x2-humble` container with host `~/projects` mounted at `/work`.
Use private build and install prefixes under `/tmp`.
The Stage A build is `/tmp/stage-a-build/x2_rl_deploy_controller`.
The validated model is `mjlab/src/mjlab/asset_zoo/robots/agibot_x2/xmls/x2_ultra.xml`.
The Python model environment is `/home/agiuser/projects/mjlab/.venv/bin/python3`.

Run inspection commands with a 30 s limit, reproducers with 60 s, and focused suites with 120 s.
Every external-child bash call must finish within approximately two minutes.
After a timeout, inspect diagnostics before another attempt.
Use monitored execution for long jobs; ask the parent to manage jobs if the child lacks that tool.
Preserve command exit codes and stop only exact owned processes.
External child shells have no controlling terminal. Do not experiment with job-control signal behavior.
The existing mocked launcher test supplies the bounded signal pattern.

## Delivery

The final handoff states implementation, test evidence, and operational status separately.
It lists exact changed files, commands, exit codes, limitations, and the operator's next actions.
No test result authorizes hardware operation or establishes physical tracking quality.
The parent reviews findings and performs final acceptance before any release or deployment request.
