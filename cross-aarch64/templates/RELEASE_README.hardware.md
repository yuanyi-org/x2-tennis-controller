# X2 standing-policy controller — aarch64 release `<release-id>`

Hardware release for the X2 **standing-commissioning** test (harnessed, operator-monitored).
Built and verified offline on the workstation; see the repository docs
(`HARDWARE_CONTROLLER_DESIGN.md`,
`REAL_ROBOT_DEPLOYMENT.md`) before using it.

## What is in here

- `install/` — colcon merge-install prefix (`aimdk_msgs` + `x2_rl_deploy_controller`)
- `config/hardware/x2_standing_root_state.yaml` — the hardware config this release runs by
  default (declares `hardware.root_state` and `hardware.diffusion`)
- `config/hardware/x2_standing.yaml` — the pre-D5 stand config; no estimator, no D5 lane
- `config/hardware/<profile>.yaml` — the measured native joint profile it references
  (`profile.path` is relative, so the config and its profile travel together)
- `config/rl_model/<model>.onnx` — the standing velocity policy that config references
  (`policy.path` is relative, so the pair travels together)
- `config/rl_model/<tracking-model>.onnx` — legacy local tracking default; its effective
  gain is the `1.0` declared in `tracking_policy.gain_multiplier`
- explicit `--include-policy NAME` assets and exact optional `<NAME>.yaml` sidecars only;
  the manifest lists every included model/sidecar hash. A version-2/3 VAE bundle is shipped as
  its descriptor `config/rl_model/<NAME>.yaml` plus the files it names under
  `config/rl_model/<NAME>/`; the manifest records the descriptor, and the descriptor pins every
  closure file hash. A D5 diffusion bundle is shipped as `config/rl_model/<NAME>/descriptor.json`
  plus the seven assets it declares and any `references/<id>.json` guidance tables; the manifest
  records the descriptor and `VERIFY.txt` pins every asset and reference hash. Installing a
  bundle enables nothing: the operator still has to select `<NAME>`.
- `third_party/onnxruntime/` — ONNX Runtime aarch64 lib + licenses
- `bin/env.sh` — set the bundle's runtime environment (sources the bundle's ROS prefix)
- `bin/launch.sh` — operator entry point; accepts `--list-policies`, `--check-config`,
  `--observe-only`, or `--hardware`, plus `--config NAME.yaml` (selected from this bundle's
  `config/hardware/`, so no path is needed) and `--tracking-policy NAME`. List/check are offline
  and never query/migrate robot state.
- `manifest.json` — provenance for this exact bundle, including the model facts and the
  verification results
- `SHA256SUMS` — checksums of every shipped file

## Before any command-mode use

This release is *controller plumbing validation*, not policy-quality validation. Check all
of these, in this order:

1. `sha256sum -c SHA256SUMS`, `bin/launch.sh --list-policies`, and
   `bin/launch.sh --check-config --tracking-policy NAME` — listing/checking use only the
   bundled root and create no ROS/DDS or robot-service activity. Check proves the ONNX/config
   contract, not physical behavior.
2. Read the `provenance` notes in the config, and check the `command mode:` line that
   `bin/launch.sh --check-config` prints. With the measured native profile wired, the damping
   and `JOINT_DEFAULT` values come from a real capture of this robot and command mode is
   allowed. If a block is switched back to a constant source, the loader requires
   `command.acknowledge_unmeasured_profiles: true` before command mode will start.
3. An `--observe-only --tracking-policy NAME` run on PC2 first: it constructs no publishers
   and cannot command the robot. For a legacy single-graph policy its non-commanding lifecycle
   remains the standing path; it is not a live tracking dry-run. For a version-2 VAE bundle it
   *does* exercise the bundle (encoder + decoder, hypothetical previous-action history, its own
   diagnostic clip) while staying in observe-only — that proves inference plumbing and tensor
   shapes, not closed-loop stability, and every activation key stays refused.
4. The independent stop verified working, and the harness rigged, before any
   command-producing mode. The vendor-documented immediate stop is the handheld remote
   controller entering **zero-torque mode** (short-press `L1 + R1 + Create`; damping is
   `L2 + R2 + Create`). That path routes through the native motion control, which is disabled in
   the developer state this release needs, so it is *unproven* while this controller is the only
   publisher on the HAL joint topics. Verify it during the initial damping phase (before pressing
   `2`), with the harness on: press the remote stop and confirm the robot stops responding to our
   commands. If it does not preempt us, the stop that is independent by construction is removing
   power, plus a person on the harness.
5. `--hardware` requires the robot to be in the developer motion-control state; the
   controller never migrates states itself.

## D5 diffusion bundle (only when one is included)

A `--include-policy` D5 bundle adds an experiment that runs on the hardware lane. Do not start
it like the other named policies:

- Its measured state comes from the root-state estimator, not a simulator snapshot. The default
  config `x2_standing_root_state.yaml` already declares `hardware.root_state` and
  `hardware.diffusion`, so a D5 selection needs no environment variable. The older
  `x2_standing.yaml` declares neither, and the controller refuses a D5 selection under it; for a
  pre-D5 stand select it by name instead: `bin/launch.sh --observe-only --config x2_standing.yaml`
  (or `--hardware --config x2_standing.yaml`). A
  config that declares `hardware.root_state` also starts the root-state estimator, unless
  `X2_SKIP_ROOT_STATE_ESTIMATOR=1` is set.
- That config is the hardware declaration. The descriptor's own
  `simulation_only: true` field is a frozen closure-format invariant: it neither authorizes nor
  blocks a hardware launch, and no simulator state can authorize one.
- Offline preflight, before any ROS run. `bin/launch.sh --check-config --tracking-policy NAME`
  validates the selected config, the closure AND the launch-mode agreement: the launcher passes
  `--launch-mode hardware` itself, and the configuration declares `launch_mode: hardware`. Exit 0
  means the declaration
  and the launch mode agree; a simulation-only declaration is refused (exit 4).
- On the robot, `--observe-only` first and confirm the `root_state` evidence line reports
  finite values, `ready=1`, `sensor_age_ms` below 100 and an advancing `sample_seq`. Only then
  `--hardware`. The launcher starts the estimator as a child when the selected config declares
  `hardware.root_state`.
- The D5 closure is a closure-format record only. This release does not establish physical
  tracking quality, and neither the gate result nor the release enables hardware operation by
  itself.

## Runtime notes for PC2

- **The Orin clock lock is applied by the launcher**, because neither setting survives a reboot.
  A `--hardware` or `--observe-only` run first executes, before the controller or the worker
  starts (so the worker's TensorRT engine build also runs locked):

  ```bash
  sudo nvpmodel -m 0      # MAXN_SUPER
  sudo jetson_clocks
  ```

  Measured on this robot 2026-10-13: one 20-step plan through the deployed worker fell from
  **93.5 ms to 50.6 ms**, because the GPU then ran its passes at 1170 MHz instead of about
  306 MHz. Both commands need root: the launcher uses passwordless sudo when it is configured,
  and otherwise lets sudo prompt on the operator's terminal. A launch with no terminal warns and
  continues **unlocked**, and so does a failed command — the lock is never a launch
  precondition. `X2_SKIP_ORIN_BOOST=1` skips it. The launcher reports what it achieved:
  `launch.sh: orin boost: gpu 1173000000-1173000000 Hz, cpu policy0 min 1984000 Hz, governor performance`.
  Offline modes (`--check-config`, `--list-policies`) never change clocks.
- Run with the **default RMW (Fast DDS)**. PC2 has only Fast DDS installed and the native
  HAL topics are Fast DDS; `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` is a simulator-lane
  setting and `bin/launch.sh` refuses it when that library is absent.
- **aimdk_msgs typesupport comes from the robot, not the bundle.** The bundle's copies were
  built against the build host's ROS Humble (libfastcdr.so.1, Fast DDS 2.6) while PC2's ROS
  Humble links libfastcdr.so.2 (Fast DDS 2.14), so loading the bundle's copies fails with
  `Could not load library libaimdk_msgs__rosidl_typesupport_fastrtps_cpp.so`. `bin/env.sh`
  therefore puts the robot's vendor-built prebuilt
  (`/home/agi/aimdk/src/aimdk_msgs/prebuilt_aarch64/lib`, override with
  `X2_VENDOR_AIMDK_PREBUILT`) ahead of the bundle's copies and says which one it used.
- Deploy under `/home/agi/xyfff/x2_policy_deploy/releases/<release-id>/` (PC2 is shared, so
  our releases stay under `~/xyfff/`). Never deploy into the vendor trees (`/agibot/software`,
  `~/aimdk`).
- Evidence lands in `logs/hardware_runs/` **relative to the working directory**, so start the
  launcher from the release directory (`cd` there first) or the files appear somewhere else.
- The controller only publishes on its own channels until a command mode is explicitly
  entered by the operator.

## Operator keys (command mode)

```
h   help                     s   status (mode, walk progress, watchdogs)
2   JOINT_DEFAULT           0 or 1   latched damping (stop)
a then 3   standing policy (only after JOINT_DEFAULT reports complete)
a then 4   selected named tracking policy (or legacy local tracking with no named selection)
```

A named policy is an explicit packaging/launch selection:

```bash
bin/launch.sh --list-policies
bin/launch.sh --check-config --tracking-policy gravity
bin/launch.sh --observe-only --tracking-policy gravity
bin/launch.sh --hardware --tracking-policy gravity
```

`a+4` engages that one selected experiment after JOINT_DEFAULT. Named sidecars are the authority
for optional gain/timing declarations; absent sidecars use the explicit named default gain `1.0`.
For a version-2 VAE bundle the bundle contract is the authority instead: it must agree with the
pose the pre-RL preparation holds or the controller refuses engagement, and its `Kp/Kd` are
applied once through the existing pipeline. `a+4` plays the clip once and then holds the authored
final reference frame while inference continues (exactly one `vae_endpoint` evidence event, no
wrap). `a+6` (auto-recovery) is refused for a VAE bundle without engaging anything — use the
standing policy when recovery is wanted.
Vendor (`29/151`) policies are simulation-only, cannot be packaged in a hardware release, and
are never enabled by a sidecar flag. In named mode `a+5` remains unavailable; it is a legacy
simulation-only shortcut only.

The legacy local tracking policy has no named selection and uses the `1.0` declared in its
tracking YAML. Do not treat the check/list result or observe-only output as policy-performance
approval.

## Verifying after extraction

```bash
sha256sum -c SHA256SUMS
source bin/env.sh
bin/launch.sh --check-config
```
