# x2-controller

Standalone source repository for the X2 policy controller. It is the C++ / ROS 2
runtime that reads robot feedback, runs the ONNX policies, and produces per-joint PD
commands for the AgiBot X2.

This repository was split out of `x2_docker` so the controller can be built, tested and
packaged on its own, and later integrated into `x2-arbiter` as an external service.

## Provenance

| Field | Value |
|---|---|
| Source repository | `~/projects/x2_docker` |
| Source commit | `8fff7dc` (2026-11-25, "manual commit, tools, docs and commits") |
| Copy date | 2026-12-04 (+08) |
| Copy method | `git ls-files` list of the controller package, ARM64 build tree, docs and design documents; working tree content |

The source repository has no uncommitted changes in the copied paths. The copy is a
byte-for-byte copy of the tracked files. No code was modified during the split.

## Layout

```
x2_controller/x2_rl_deploy_controller/   ROS 2 package (the controller)
  src/                                   91 source files
  include/x2_rl_deploy_controller/       89 headers
  tests/                                 63 tests and gate scripts (+3 fixtures)
  tools/                                 kinematics table generators, D5 fixtures
  config/hardware/                       18 launch configurations (YAML)
  config/rl_model/                       2 committed ONNX files (see below)
  CMakeLists.txt, package.xml
shim/include/                            headers the controller compiles against
third_party/onnxruntime-api22/           vendored ORT API v22 headers (robot runtime 1.23.0)
cross-aarch64/                           ARM64 cross build and release packaging
build_controller.sh, deploy_controller.sh  build/deploy shortcuts
docs/                                    design, plan, operator and report documents
HARDWARE_CONTROLLER_DESIGN.md            agreed hardware-controller design
REAL_ROBOT_DEPLOYMENT.md                 robot audit and commissioning record
SIM_TORSO_IMU.md                         IMU source provenance for sim and hardware
```

The relative paths are deliberate. `CMakeLists.txt` resolves the shim as
`${CMAKE_CURRENT_SOURCE_DIR}/../../shim/include`, and `cross-aarch64/` resolves the
repository root from its own location. Keep the two-level layout
`x2_controller/<package>` unless those paths are changed at the same time.

## What is not here

These items stayed in `x2_docker` and are not needed to build or run the controller:

| Item | Reason |
|---|---|
| `sim_model/`, `sim.sh`, `start_harness.sh`, `release_harness.sh`, `start_controller.sh` | MuJoCo simulation harness and its launch path |
| `tools/` (Viser replay viewer, tennis shadow publisher) | offline visualisation tools |
| `analysis/` | native capture probes, replay and estimator studies |
| `orchestration/` | local work logs; git-ignored in the source repository |
| `x2_controller/build`, `install`, `log`, `logs` | build products and run logs |
| `dist-aarch64/`, `.cross-aarch64/`, `cross-aarch64/.cache/` | release and cross-build products |
| `config/rl_model/` models other than the two committed ones | artifacts, 2.3 GB in the source checkout |
| `shim/bandhook.c`, `shim/include/mujoco/` | simulator-side hook and MuJoCo headers |

The simulation harness is a consumer of the controller, not part of it. The arbiter
simulation supplies the HAL topics later.

## Build

### x86-64 development build

Prerequisites: ROS 2 Humble, `aimdk_msgs`, ONNX Runtime, `yaml-cpp`, Eigen 3, `onnxruntime`.

```bash
source /opt/ros/humble/setup.bash
source /path/to/aimdk_msgs/install/setup.bash      # vendor message package
colcon build --packages-select x2_rl_deploy_controller \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
```

### ARM64 robot release

```bash
./build_controller.sh robot --release-id my-release
./deploy_controller.sh --release x2-policy-my-release
```

`cross-aarch64/README.md` documents the full cross-build, verification and packaging
pipeline. The target robot does not compile; the release is built on this workstation.

## Known follow-ups after the split

These items are not resolved by the copy. They are the next work items.

1. `cross-aarch64/versions.env` holds absolute paths
   (`/home/agiuser/projects/x2_docker/...`, `~/projects/x2_references/...`). Change them to
   repository-relative values with environment overrides.
2. `CMakeLists.txt:425` passes `../../orchestration/g1a-baseline/canonical-command-stream.csv`
   to `x2_runner_tests`. That fixture was git-ignored in the source repository and is not
   in this copy. Supply it or make the test skip.
3. The two committed models are `x2_qianghuo_dr.onnx` and `x2_velocity_standing.onnx`.
   Configurations that name other models (`x2_velocity_recovery-n25.onnx`,
   `x2_tennis*.onnx`, VAE and diffusion bundles) fail `--check-config` until those
   artifacts are supplied in `config/rl_model/`.
4. `tests/loader_json_contract.sh` and several `tools/` scripts contain absolute paths to
   this workstation (`~/projects/mjlab`, `~/projects/deploy/third_party`). They are
   development gates, not build dependencies.
5. The controller still publishes `/aima/hal/...` directly. The arbiter integration adds a
   second entry point; it does not change this one.

## Controller facts

- Joint model: 31 named joints in four groups, dispatched as `arm`, `head`, `leg`, `waist`
  (14 / 2 / 12 / 3).
- Publish rate: 500 Hz. Policy rate: 50 Hz.
- Command fields: position, stiffness, damping. Velocity and feed-forward effort are 0.
- Policy targets are not clipped by joint limits; the design is recorded in
  `HARDWARE_CONTROLLER_DESIGN.md` section 5.1.
- Modes: `OBSERVE_ONLY`, `DAMPING`, `JOINT_DEFAULT_TRANSITION`, `JOINT_DEFAULT_HOLD`,
  `RL_BLEND`, `RL_ACTIVE`, `LATCHED_DAMPING`.
- The controller does not migrate the AimDK system state. It only reads
  `GetSystemState` as evidence.
