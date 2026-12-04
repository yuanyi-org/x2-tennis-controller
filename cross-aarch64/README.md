# cross-aarch64 — local arm64 build environment for the X2 policy controller

Builds `x2_rl_deploy_controller` as a native **aarch64** binary on the x86-64
workstation, without touching the shared robot. The strategy is a target-native arm64
Ubuntu 22.04 / ROS 2 Humble userspace running under QEMU user-mode emulation, so the
artifacts are compiled with the real aarch64 toolchain against the same ABI as PC2.

The existing x86 simulator image and `x2-dev.sh` are untouched.

## Workflow

Shortcut from the repository root: `./build_controller.sh robot [--release-id NAME] [--jobs N]
[--test]` runs steps 3 and 5 below (cross build + packaging), and `./deploy_controller.sh
[--release NAME] [--password PW] [--smoke]` runs step 7 against the resulting bundle with the
password-safe one-ssh-per-call pattern. The individual steps:

```bash
# 1. Verify every host/input precondition (docker, QEMU, sources, checksums)
./cross-aarch64/preflight.sh

# 2. Build the arm64 builder image (needs network: apt + onnxruntime download).
#    Sources ~/enable_clash_proxy.sh and forwards proxy vars into the build
#    (--network=host because the proxy listens on 127.0.0.1).
./cross-aarch64/build-image.sh

# 3. Cross-build the controller into .cross-aarch64/workspace (network none).
#    Mounts the controller + vendor aimdk_msgs sources read-only.
#    Parallelism: defaults to min(nproc/2, 16) make jobs (each emulated job costs host
#    memory); override with X2_BUILD_JOBS=N. Every run is a clean rebuild (the workspace
#    is wiped to keep the source-tree hash meaningful), so the parallel make is what
#    keeps the emulated build tolerable.
./cross-aarch64/build.sh            # clean build, parallel make
./cross-aarch64/build.sh --clean    # same (wipe is unconditional anyway)
X2_BUILD_JOBS=24 ./cross-aarch64/build.sh   # use more of a big host

# 4. Offline verification gates (arch, ELF, ldd closure, symbols, ONNX contract, config).
./cross-aarch64/verify.sh              # workspace, tracking/DR model
./cross-aarch64/verify.sh --hardware   # workspace, standing velocity release + Gate F

# 5. Assemble a versioned release bundle. A mode is required, and both fail closed:
#    --hardware  the standing release (standing ONNX + hardware YAML, config validated by
#                the controller's own loader); --smoke  the offline pipeline artifact.
#    --include-policy NAME adds a named policy: a version-1 <NAME>.onnx (+ optional .yaml
#    sidecar), a version-2/3 VAE bundle selected by <NAME>.yaml, or a D5 diffusion bundle
#    directory selected by <NAME>/descriptor.json. Each bundle's declared closure is copied as
#    one unit. A D5 selection is gated against the opt-in root-state config with
#    --launch-mode hardware.
./cross-aarch64/package.sh --hardware
./cross-aarch64/package.sh --hardware --include-policy mixed --policy-store <store>
./cross-aarch64/package.sh --smoke

# 6. Re-verify the extracted archive (Gates A-G from the bundle, not the workspace).
./cross-aarch64/verify.sh --bundle dist-aarch64/x2-policy-<id> --smoke

# 7. Inert staging / read-only remote verify (dry-run by default; never run here).
#    PC2 over Wi-Fi: agi@172.21.204.236 (the wired development link is unreachable from here).
./cross-aarch64/stage.sh --host agi@172.21.204.236 --release <id>       # DRY-RUN
./cross-aarch64/remote-verify.sh --host agi@172.21.204.236 --release <id>
```

## What is built and where

| Item | Location |
|---|---|
| builder image | `x2-cross-aarch64:latest` (arm64) |
| generated workspace (gitignored) | `.cross-aarch64/workspace/{src,build,install,log}` |
| onnxruntime download cache (gitignored) | `cross-aarch64/.cache/` |
| release bundles (gitignored) | `dist-aarch64/x2-policy-<release-id>[/.tar.gz]` |

Version pins live in `cross-aarch64/versions.env`; download checksums in
`cross-aarch64/checksums.txt`. The base image digest and ONNX Runtime sha256 are
locked. If either changes, update both files deliberately.

## Inputs (explicit paths, overridable)

```bash
X2_CONTROLLER_DIR  default x2_controller/x2_rl_deploy_controller
X2_AIMDK_MSGS_DIR  default ~/projects/x2_references/aimdk-aarch64-artifacts/src/aimdk_msgs
X2_POLICY_ONNX     default .../config/rl_model/x2_qianghuo_dr.onnx   (tracking/DR policy)
X2_WORK_DIR        default <repo>/.cross-aarch64/workspace
X2_DIST_DIR        default <repo>/dist-aarch64
X2_REPO_DIR        default <repo>
X2_PROXY_SCRIPT    default ~/enable_clash_proxy.sh
```

`versions.env` also pins the standing release inputs: `STANDING_POLICY_ONNX`
(`x2_velocity_standing.onnx`, contract `velocity`) and `STANDING_CONFIG`
(`config/hardware/x2_standing.yaml`).

No script uses `/home/agi/aimdk`, the simulator container, or a "most recently
modified" heuristic.

## Why arm64-under-QEMU instead of a sysroot cross compiler

ROS builds mix host Python/interface generators, generated message libraries, CMake
exports with absolute paths, and ament hooks. Emulating the target userspace keeps
every tool on one architecture and matches PC2's ABI exactly, at the cost of slower
compilation. A conventional sysroot cross toolchain is a possible future
optimization if QEMU build time becomes a problem.

## Vendor `aimdk_msgs`

The full SDK snapshot at
`~/projects/x2_references/aimdk-aarch64-artifacts/src/aimdk_msgs` is used. Its
`prebuilt_aarch64` package contains vendor-generated aarch64 ROSIDL typesupport and an
ament index, and all 84 message/srv definition hashes match the local interface
sources (verified 2026-09-15). The cross build consumes that prebuilt; nothing is
written back into `x2_references`.

## Verification gates implemented

The adapter contract is derived from the model itself: a graph with a `time_step` input is
the **tracking** contract (obs `[1,164]` + time_step, body reference tables), otherwise the
**velocity** contract (obs `[1,102]` only, `actions[1,31]`). `--hardware` and hardware
bundles require `velocity`.

- **A** container architecture (`uname -m`/`dpkg --print-architecture`)
- **C** ELF architecture of the controller and every bundled `.so`
- **D** `ldd` closure in the arm64 userspace with ROS Humble + bundled onnxruntime —
  no `not found`, no MuJoCo/X11/CUDA/shim deps
- **E** max required GLIBC/GLIBCXX symbol versions (recorded for PC2 comparison)
- **F1** structural config validation, fail-closed on `/work/x2_docker` paths unless
  `--smoke`, and for the hardware schema it resolves `policy.path` against the config's
  own directory — so a bundle whose model path is broken fails here
- **F2** the **controller's own loader**, run under QEMU as
  `x2_rl_deploy_controller --check-config <config>` (handled before `rclcpp::init`, so it
  needs no DDS and no robot). This is the authoritative config gate; F1 is only structural
  so the runtime rules are not duplicated
- **G** C++ ONNX Runtime smoke test, contract-shaped: tracking steps through motion time
  steps and requires the body tables; velocity runs several synthetic observation vectors.
  For the velocity contract it is followed by `check-adapter-metadata.py`, which enforces
  what the runtime reads from the model metadata (8 required keys, 31 unique joints in
  `robot_model.h` order, per-joint list lengths and finiteness, non-negative gains, the
  exact observation layout, `observation_terms_scale` all 1.0, `command_names=['twist']`,
  and the derived obs size 102 against the graph)
- **F2 named selections** and **G named selections**: for every `--include-policy` name the
  packaged controller re-checks that name from the *bundled* store. For a version-2 VAE bundle
  this loads the descriptor, hashes all five closure files, probes both graphs and compares
  them against the packaged parity fixture, so a bundle that does not resolve from the release
  layout fails packaging. For a D5 diffusion bundle it loads
  `config/rl_model/<name>/descriptor.json` and hashes the seven declared assets and every
  guidance reference; the check runs against the opt-in `ROOT_STATE_CONFIG`
  (`config/hardware/x2_standing_root_state.yaml`) with `--launch-mode hardware`, because only
  that measured-state declaration authorizes the launch. `verify.sh --bundle` repeats both
  from the extracted archive.
- **I** extracted-archive re-verification (`verify.sh --bundle`)

## Release bundle layouts

`package.sh` requires an explicit mode, and both modes fail closed (a rejected bundle is
deleted, never left looking like a release).

**`--hardware`** (standing release):

```
config/hardware/x2_standing.yaml     # copied next to the model it references
config/rl_model/<model>.onnx         # so policy.path "../rl_model/..." resolves unmodified
config/rl_model/<name>.onnx          # a --include-policy named version-1 policy (+ .yaml)
config/rl_model/<name>.yaml          # a --include-policy version-2/3 VAE bundle descriptor
config/rl_model/<name>/              #   ... and the files that descriptor names
config/rl_model/<name>/descriptor.json  # a --include-policy D5 diffusion bundle descriptor
config/rl_model/<name>/*.onnx|*.json    #   ... its seven declared assets
config/rl_model/<name>/references/*.json #  ... its optional guidance references
install/                             # colcon merge-install prefix
third_party/onnxruntime/             # aarch64 lib + licenses
bin/env.sh  bin/launch.sh            # operator entry point (forwards one explicit mode)
RELEASE_README.md  manifest.json  SHA256SUMS  VERIFY.txt
```

For a version-2 VAE bundle the descriptor (`<name>.yaml`) is the selection artifact recorded
in the manifest, and the five files it names (`contract.json`, `encoder.onnx`, `decoder.onnx`,
`motion.json`, `parity.json`) are copied at their declared store-relative paths. The helper
refuses, before any Docker work, a bundle with a duplicate identity (a same-name `.onnx`), an
incomplete or mixed closure (missing file, components or fixtures from another model, a
declared hash that does not match the bytes), an unsupported or extra descriptor entry, a
path that escapes the store or lands at the store top level (a component graph there would be
listed as a runnable policy), and a destination collision. Version-1 named policies and the
vendor/simulation-only exclusion are unchanged.

A D5 diffusion bundle is a directory, not a sidecar: the selection artifact recorded in the
manifest is `config/rl_model/<name>/descriptor.json`, and the copy is exactly the declared
closure — the seven `assets` (denoiser/encoder/decoder graphs, statistics, motion, the reused
VAE contract and the source VAE descriptor) plus every entry of the optional
`guidance_references` list. Each declared path is resolved against the bundle directory, so an
asset that escapes it, aliases the descriptor, collides with another destination or does not
match its declared SHA-256 is refused before Docker. Installing the closure enables nothing on
its own: the operator still has to select the name, and a D5 selection is refused unless the
opt-in root-state config ships beside the hardware config. The bundle's frozen
`simulation_only: true` field is a closure-format invariant; it neither authorizes nor blocks a
hardware launch, which only the configuration declaration decides.

Before writing the archive it runs Gate F (both parts) and the adapter metadata check
against the *bundled* layout, and refuses to package if any of them fails. Gate F2 also
reports whether command mode is allowed for the shipped config, and the packaging note
repeats that line, so the artifact records its own gate result. Two things to know about
that flag:

- With the measured native profile wired (`damping.source` and `joint_default.gain_source`
  both `native_profile`), the profile is a measurement, so
  `command.acknowledge_unmeasured_profiles: false` is fine and command mode is allowed.
- If a block is switched back to a constant source, the loader requires the acknowledgement
  to be true before command mode will start.

**`--smoke`**: `models/` + a smoke `config/` that may reference simulator paths; never for
the robot.

## Known limitations

- **Authentication for the remote steps.** `stage.sh`/`remote-verify.sh` shell out to plain
  `ssh`/`scp`, so use a key or agent. Wrapping the whole script in
  `sshpass -p <pw> ./stage.sh ...` does NOT work: sshpass feeds only the first prompt in its
  own process group, so the transfer succeeds and every following `ssh` hangs on the password.
  With a password-only account, run the steps as separate one-shot invocations instead
  (`sshpass -p <pw> scp ...`, then `sshpass -p <pw> ssh ...`), which re-authenticates each time.
- Emulated build/ONNX timing is **not** representative of Jetson performance. Real
  inference latency requires the PC2 observe-only step.
- The gates prove the binary, the config, the model contract and the dependency closure.
  They do not prove runtime behaviour on the robot: that is the observe-only stage, then
  the harnessed command stage, both operator-driven.
- A packaged VAE bundle is proven to *load and parity-check* by the gates; its closed-loop
  behaviour (transitions, clocks, endpoint hold, latency) is not. That evidence comes from the
  vendor-simulator rehearsal and the PC2 observe-only step, and PC2 timing specifically requires
  the PC2 observe-only step.
- The `--include-policy` closure rules live in `container/package_policy_assets.py` and are
  regression-tested by `tests/test_package_vae_bundles.py` and
  `tests/test_package_vae_bundle_mock.sh` (mocked Docker, no container). The D5 diffusion
  closure rules are regression-tested by `tests/test_package_diffusion_bundles.py` and
  `tests/test_package_diffusion_bundle_mock.sh` (mocked Docker, no container), which also pin
  that a legacy PPO selection keeps the unchanged default-config gate. The packaged-bundle C++
  preflight is `x2_controller/x2_rl_deploy_controller/tests/run_vae_packaged_preflight.sh`.
- Stage/remote-verify are inert by default; this repository never contacts the robot
  unless you explicitly run them with `--execute --dry-run=false` / real host args.

## PC2 runtime note (measured 2026-09-15)

PC2 has **only Fast DDS** installed (`librmw_fastrtps_cpp.so`); `librmw_cyclonedds_cpp.so`
is absent, and the native HAL topics are Fast DDS. The simulator lane exports
`RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, which cannot work on PC2 — so neither `env.sh`
nor the release launcher sets it, and `bin/launch.sh` refuses that value when the
CycloneDDS rmw library is genuinely missing instead of failing obscurely at startup.
ABI check: PC2 is Ubuntu 22.04.5 aarch64 with glibc 2.35 / GLIBCXX 3.4.30, above the
bundle's required GLIBC 2.34 / GLIBCXX 3.4.29; `nav_msgs`, `sensor_msgs`, `yaml-cpp 0.7`,
`spdlog` and `fmt` are all present there.

## Controller build-metadata changes included here

- `CMakeLists.txt`: explicit C++17, `find_package(nav_msgs)`,
  `ament_target_dependencies(... nav_msgs)`, install config YAMLs under
  `share/${PROJECT_NAME}/config` (ONNX models excluded).
- `package.xml`: declared `sensor_msgs` and `nav_msgs` depends.
