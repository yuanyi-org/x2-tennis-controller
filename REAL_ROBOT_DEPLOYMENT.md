# Real-Robot Policy Deployment Reference

> **Status:** investigation and deployment plan only. No packages were installed, no files were
> copied to the robot, no system mode was changed, no native process was stopped, and no joint
> command was published during this audit.
>
> **Audit date:** 2026-09-15
>
> **Robot inspected:** X2 development computer (PC2), reachable for SSH at
> `agi@172.21.204.236` over the current Wi-Fi connection. The password is intentionally not
> recorded here.

This document records the observed real-robot environment, the relevant AimDK requirements,
the gaps between the simulator controller and the hardware, and a staged deployment plan for
our mjlab motion-tracking policy.

## 1. Executive conclusion

The policy should run **locally on the robot's development computer (PC2)** and publish ROS 2
joint commands to the hardware abstraction layer after the robot is explicitly migrated to
`Develop_MC` mode.

The current `x2_rl_deploy_controller` is not safe or functional on the real robot unchanged:

1. The real robot does not publish `/aima/hal/odom/state`, but the controller hard-requires that
   topic before entering RL and uses it to construct the torso pose.
2. The controller publishes `PASSIVE_DEFAULT` immediately on startup. It has no true
   observe-only mode, so it must not be launched while the native motion controller owns the
   command topics.
3. There is no sensor-freshness watchdog, non-finite-output gate, inference-failure fallback,
   tilt gate, or short initial policy-duration limit.
4. The shutdown path writes a damping command after stopping the publisher thread, so the
   intended final damping command is not actually guaranteed to reach the robot.
5. The robot has no ONNX Runtime installation and the current YAML paths point into the
   simulator container (`/work/x2_docker/...`).

The current 164-observation No-State-Estimation (NSE) policy makes the missing odometry
solvable: its actor does not consume `base_lin_vel` or `motion_anchor_pos_b`. The real torso IMU
provides a valid orientation and body angular velocity, so the controller can construct the
remaining orientation observation using the IMU instead of odometry.

Before entering `Develop_MC`, implement and validate a hardware-safe controller variant in
observe-only mode. Initial command-producing tests should be performed under an overhead
fall-arrest harness, with a physical E-stop operator, a directly connected PS5 controller, and
automatic 0.5-second return to damping.

## 2. Official AimDK guidance

Relevant official documentation:

- [AimDK X2 documentation](https://x2-aimdk.agibot.com/zh-cn/latest/)
- [Quick-start, networking, and build environment](https://x2-aimdk.agibot.com/zh-cn/latest/quick_start/prerequisites.html)
- [Developer modes](https://x2-aimdk.agibot.com/zh-cn/latest/Interface/system_state/index.html)
- [Control module](https://x2-aimdk.agibot.com/zh-cn/latest/Interface/control_mod/index.html)
- [Joint control](https://x2-aimdk.agibot.com/zh-cn/latest/Interface/control_mod/joint_control.html)
- [MC input-source arbitration](https://x2-aimdk.agibot.com/zh-cn/latest/Interface/control_mod/MC_control.html)
- [Python examples](https://x2-aimdk.agibot.com/zh-cn/latest/example/Python.html)

The relevant requirements are:

- Use Ubuntu 22.04, ROS 2 Humble, and C++17.
- Run secondary-development programs on the **development computer (PC2)**.
- **Never deploy secondary-development programs to motion-control computer PC1**
  (`10.0.1.40`).
- PC2's wired development link is **not reachable from this workstation**; reach PC2 over its
  Wi-Fi address `172.21.204.236` for all SSH/scp. Never treat the wired side as our deploy host.
- Wi-Fi is suitable for SSH/debugging only. AimDK recommends wired Ethernet for cross-machine
  ROS communication.
- **Address policy for our tooling:** all commands in this repository target
  `agi@172.21.204.236` (PC2 over Wi-Fi). `10.0.1.40` is PC1 (never touch); the wired
  development link is unreachable from the workstation on the current network.
- `Develop_MC` stops the native motion-control software and permits direct publication to the
  EtherCAT joint-command interface.
- Return the system to `Ready` or reboot after development-mode testing.
- Mode changes must only be made while the robot is in a safe physical state.
- Joint commands must respect mechanical limits, transition smoothly, and include monitoring
  and error handling.

The bundled RL deployment README at
`/home/agi/aimdk/extra/x2_rl_deploy/README.md` adds an important warning:

> The example has only been validated in simulation. Controlling a real X2 requires parameter
> adaptation.

## 3. Observed robot environment

All observations below were gathered read-only over SSH.

| Item | Observed value |
|---|---|
| Hostname/user | `agi`, user `agi` |
| Architecture | `aarch64` |
| Kernel | Linux 5.15.148-tegra, PREEMPT |
| Operating system | Ubuntu 22.04.5 LTS |
| Compute module | Jetson Orin NX |
| Memory | 15 GiB total, about 10 GiB available during audit |
| Storage | About 383 GiB free |
| ROS | ROS 2 Humble |
| Default RMW | Fast DDS; no `RMW_IMPLEMENTATION` override in the login environment |
| Docker | Installed, no running container observed |
| AimDK path | `/home/agi/aimdk` |
| AimDK version file | `aimdk v0.0.0-g5806a6c` |
| Firmware identifier | `dev-lx2501_3_t3d5-soc1-v1.1.0.95` |
| PC2 wired address | exists on `develop0`, but **our workstation has no route to it** — use Wi-Fi |
| Current Wi-Fi address | `172.21.204.236/24` on `wifi0` — **the address our tooling uses** |
| PC1 connection | `10.0.200.41/24` on `ssh0@develop0`; PC1 itself is `10.0.1.40` |

### 3.1 Storage persistence

The AimDK README says `$HOME` is normally preserved across firmware updates, but directories
whose names start with `$HOME/aimdk` are system-managed and may be cleared. Factory reset can
also remove user data.

Do not put our persistent deployment under `/home/agi/aimdk*`. PC2 is shared with other users
(`~/zhangyi`, `~/zjx`, ...), so our artifacts live under the user's own `~/xyfff/`; use:

```text
/home/agi/xyfff/x2_policy_deploy/
├── src/x2_rl_deploy_controller/
├── vendor/onnxruntime-linux-aarch64-1.23.2/
├── config/
├── build/
├── install/
└── log/
```

Back this directory up to the workstation before firmware changes.

### 3.2 Hardware/software identifier mismatch to resolve

The robot reports a `t3d5` firmware identifier, while the bundled simulator and much of the
current simulator investigation use an `lx2501_3_t2d5` asset/configuration name. Do not assume
these suffixes are cosmetic. Before commanding the robot, capture and compare:

- actual joint names and group order;
- hardware joint limits;
- firmware-enforced effort and stiffness limits;
- head and wrist hardware variants;
- torso IMU mounting/calibration;
- any t2d5/t3d5 mass or transmission differences.

The policy and generated config expect 31 joints. Topic existence alone does not prove that the
real hardware's exact order and limits match the simulator.

### 3.3 Deployed controller bundles

Three machines carry the same clean aarch64 controller bundle. They are separate robots, not three
addresses for one robot, so evidence from one does not describe the other.

| machine | address | role | bundle directory |
|---|---|---|---|
| PC2 | `agi@172.21.204.236` | standing and tennis controller trials | `~/xyfff/x2-policy-20261028-150307-68a0f67-dirty-caf17c38/` |
| PC2 | `agi@172.21.204.147` | tennis controller trials; also runs the ESS stereo estimator | `~/xyfff/x2-policy-20261028-150307-68a0f67-dirty-caf17c38/` (clean copy) and `~/xyfff/x2-policy-20261028-231029-2676039-dirty-caf17c38/` (head-pose substitution, the only bundle that has it) |
| PC2 | `agi@172.21.204.132` | tennis controller trials; runs the tennis stereo estimator and a vendor reference controller | `~/xyfff/x2-policy-20261028-150307-68a0f67-dirty-caf17c38/` |

`.132` was deployed 2026-10-29 20:1x (+08): 1898 files transferred (186,716,726 bytes), 1897
`SHA256SUMS` entries verified with zero failures, controller binary `0e28a85c1c710263…` 5 568 632 B
and tennis ONNX `dfe26b58396164ae…` 894 459 B, both identical to the copies above, and
`--check-config` returned `config check: PASS`, `command readiness: allowed`, `launch mode
hardware: eligible` for `x2_tennis_hardware.yaml` and `x2_tennis.yaml` with obs 105 / actions 31.
`.132` keeps its own `~/xyfff/{ESS,tools,x2_policy_deploy}` directories, which are not part of the
controller deployment and were not touched. A gate result is software validation only; no launch,
no mode change and no command was made by the deployment.

**`.132` head channels measured healthy, unlike `.147`:** `head_yaw_joint` 13 distinct positions
over 1940 messages in 6 s (−0.2385…−0.2374) and `head_pitch_joint` 10 distinct (+0.5115…+0.5124),
both `error_code = 0`. The trained default pose is yaw `0.27599528646882693`, pitch
`0.061799387799999994`, so the parked head is off-default by −0.51 and +0.45 rad. The controller
commands the `head` group (`command_composition.cc:5`), so the policy drives the head to its own
target shortly after engagement; the offset is an initial-observation issue, not a defect.

Both first two copies hold 1897 files. Both passed `sha256sum -c SHA256SUMS` with zero failures, and both
passed the bundle's own `bin/launch.sh --check-config` natively with `config check: PASS`,
`command readiness: allowed` and `launch mode hardware: eligible` for `x2_tennis_hardware.yaml`
and `x2_tennis.yaml`. Each copy loads `config/rl_model/x2_velocity_tennis.onnx` (sha256
`dfe26b58…`, 894 459 B, obs 105, actions 31, gain multiplier 1) with the `velocity` adapter.

On `.147` the bundle sits next to `ESS/`, `calib/`, `tennis_runs/` and the ESS archives. Those
directories are not part of the controller deployment; do not delete or overwrite them.
A gate result is software validation only. No launch, no mode change and no command was made
by the deployment.

## 4. Current real-robot ROS topology

The robot's native software stack is running. Relevant processes include the system manager,
hardware sensor services, diagnostics, and the native motion controller on PC1.

### 4.1 State topics

Observed topics include:

```text
/aima/hal/joint/arm/state
/aima/hal/joint/leg/state
/aima/hal/joint/waist/state
/aima/hal/joint/head/state
/aima/hal/imu/torso/state
/aima/hal/imu/chest/state
```

The torso IMU rate was approximately 489 Hz, consistent with the documented 500 Hz. **The topic
names are misleading and must not be used to identify the body:** the AimDK HAL documentation
calls `/aima/hal/imu/torso/state` the 胯部 (hip) IMU and `/aima/hal/imu/chest/state` the 胸部
(chest) IMU, i.e. "torso" is the **pelvis** and "chest" is the **upper torso**. Both messages
report `frame_id: base_link`, which distinguishes nothing. Measured identification (waist sweep,
`mjlab/logs/diagnostics/x2_real_imu_20260917/REPORT.md`): a +99.25° waist rotation moves the
torso-topic yaw by −100.31° and the chest-topic yaw by +0.015°.

Joint-state topics are published by `hal_ethercat`. The leg state topic had subscribers from the
native motion controller (`mc_ros2_node`) and diagnostic/recording software.

### 4.2 Command topics and ownership

Observed command topics include:

```text
/aima/hal/joint/arm/command
/aima/hal/joint/leg/command
/aima/hal/joint/waist/command
/aima/hal/joint/head/command
```

Each had one publisher during normal `Ready` operation: the native motion controller
`mc_ros2_node` on PC1. The HAL and diagnostic/recording process subscribe to them.

The custom controller must not publish concurrently with native MC. The expected handoff is:

1. Robot is physically secured.
2. Migrate the system to `Develop_MC`.
3. Verify the native publisher disappeared.
4. Start the custom controller in damping mode.
5. Verify exactly one publisher exists: our controller.

### 4.3 System-mode services

The following services are live:

```text
/aimdk_5Fmsgs/srv/GetSystemState
/aimdk_5Fmsgs/srv/MigrateSystemState
/aimdk_5Fmsgs/srv/GetMcAction
/aimdk_5Fmsgs/srv/GetAllJointState
```

The bundled migration example is:

```bash
source /opt/ros/humble/setup.bash
source ~/aimdk/install/setup.bash
ros2 run py_examples migrate_system_state Develop_MC
```

To restore native control:

```bash
ros2 run py_examples migrate_system_state Ready
```

Do not invoke either transition remotely without someone physically beside the secured robot.

## 5. Real sensor findings

### 5.1 Odometry is absent

The simulator publishes:

```text
/aima/hal/odom/state
```

The real robot does not advertise that topic.

These alternative topics were advertised but produced no sample during an eight-second audit
in normal `Ready` operation:

```text
/aima/mc/leg_odometry
/agivslam/localization/odometry
```

They may only publish in specific native modes, but the custom controller must not depend on
that possibility. In particular, `Develop_MC` stops native MC, so `/aima/mc/leg_odometry` may
become less available, not more.

### 5.2 Which IMU a policy reads is metadata-decided

The controller subscribes to **both** IMU topics. Which one backs the IMU-derived observation terms
(`base_ang_vel`) and, for a torso anchor, the measured anchor orientation is selected from the
export's ONNX metadata — never from a launch flag, a filename, or a per-policy YAML override:

| anchor (`anchor_body_name`) | `base_ang_vel` sensor provenance | measured anchor | topics read |
|---|---|---|---|
| `pelvis` | site `imu_0` on `pelvis` (or none) | pelvis IMU directly | `/imu/torso/state` |
| `torso_link` | site `imu_0` on `pelvis` (or none) | pelvis IMU + measured waist FK | `/imu/torso/state`, waist joint state |
| `torso_link` | site `imu_1` on `torso_link` | **the measured torso IMU** | `/imu/chest/state` (waist joints never read) |

Rejected at load time rather than approximated: a torso IMU with a pelvis anchor; a torso-IMU policy
that also declares `projected_gravity` (trained in the pelvis/root frame); malformed, truncated or
self-contradicting sensor provenance. A policy that resolves to the torso IMU also makes
`/aima/hal/imu/chest/state` a *watched* sensor, so a stale chest topic latches; when no loaded
policy needs it, the topic is never watched and cannot latch.

**Before commanding RL in this mode on hardware, verify with a waist sweep that the chest topic
actually follows the torso on *this* robot and firmware**, and measure its rate/jitter/latency. The
mode assumes the chest topic is the torso orientation, which was verified on
`release-lx2501_3_t3d5-soc1-v1.1.4` but is not re-verified on every firmware. Note also that the
vendor simulator's chest semantics were measured differently (both topics reporting the pelvis); do
not carry simulator chest semantics onto the robot.

### 5.3 Torso IMU is usable for the NSE policy

A real `/aima/hal/imu/torso/state` sample contained:

```text
frame_id: base_link
orientation [w, x, y, z]:
  [0.852903, 0.006536, -0.521926, 0.010299]
angular_velocity [x, y, z] rad/s:
  [0.000854, 0.000740, -0.000379]
linear_acceleration [x, y, z] m/s^2:
  [8.730720, 0.006993, 4.468323]
orientation_covariance[0]: 0.0
```

The quaternion was normalized and its gravity direction was consistent with the measured
accelerometer direction at the robot's current tilt. This supports treating it as a body-to-world
orientation and using its angular velocity directly as `base_ang_vel`.

This must still be confirmed over controlled physical pitch, roll, and yaw motions before
commanding RL. In particular:

- verify quaternion order and frame convention;
- verify yaw drift over several minutes;
- verify waist motion does not contaminate the pelvis orientation unexpectedly;
- verify that in torso-IMU mode the chest topic follows the torso through a full waist sweep;
- verify axis signs against the simulator/training convention;
- verify timestamp monotonicity and maximum message age.

## 6. Why the NSE policy can run without odometry

Both current policies are 164-observation NSE policies. Their actor terms are:

```text
command_dof_pos       31
command_dof_vel       31
motion_anchor_ori_b    6
base_ang_vel            3
joint_pos              31
joint_vel              31
actions                31
                       ---
total                  164
```

The anchor frame is selected **automatically** from the policy's ONNX metadata
(`anchor_body_name`, `body_names`). A pelvis-anchor policy uses the pelvis IMU orientation
directly (no waist FK). A torso-anchor policy composes the pelvis IMU with waist FK. See
[SETUP.md](SETUP.md) §5c for the complete observation layout and selection mechanism.

They do not consume:

```text
motion_anchor_pos_b
base_lin_vel
```

Therefore hardware inference needs an anchor orientation (from the measured anchor, either
pelvis IMU directly or torso FK) but not world position or translational velocity. For the
NSE path:

- use the selected anchor orientation (pelvis IMU or torso FK) for the measured anchor;
- set the arbitrary world position to zero;
- align the reference yaw to the measured anchor yaw when RL begins;
- never compute or require an odometry derivative.

This is what the deployed controller does. `HardwareRuntime` needs no odometry at all: the
tracking adapter takes the selected anchor orientation (resolved at load time), derives
`motion_anchor_ori_b` from a yaw-only alignment of the reference anchor, and the joint terms come
from the HAL joint states. The 164-observation export is validated against that term set at load
time, so a policy that *does* need `motion_anchor_pos_b` or `base_lin_vel` is rejected rather
than silently fed zeros (design section 4).

The vendor simulator controller this section originally described (it required
`state.has_odom` through `readyForRl()`/`readBasePose()`) was deleted in Stage S5 of the
sim2sim unification; it is recoverable from the `last-vendor-sim-controller` tag.

## 7. Build environment and dependencies

### 7.1 Already installed

The robot has:

- GCC/G++ 11.4;
- CMake 3.28;
- `colcon`;
- Ninja;
- `libgflags-dev`;
- `libyaml-cpp-dev`;
- `libeigen3-dev`;
- ROS 2 Humble;
- grid-map packages.

### 7.2 Missing or not ready

- ONNX Runtime C++ headers/library are absent.
- `ros-humble-joy` is absent.
- `aimdk_msgs` is present in source/prebuilt form but no AimDK workspace was built or sourced
  during login (`ros2 pkg prefix aimdk_msgs` failed after sourcing only ROS Humble).
- `ros-humble-rmw-cyclonedds-cpp` is not installed. The real robot already communicates using
  Fast DDS; Cyclone DDS is not a prerequisite unless testing proves otherwise.

### 7.3 ONNX Runtime

The official RL example pins ONNX Runtime 1.23.2. The correct architecture archive is:

```text
https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/
onnxruntime-linux-aarch64-1.23.2.tgz
```

The archive was verified to exist and contains:

```text
include/onnxruntime_cxx_api.h
lib/libonnxruntime.so
lib/cmake/onnxruntime/onnxruntimeConfig.cmake
```

It can be installed user-locally; no `/usr/local` mutation is necessary.

## 8. Current controller safety blockers

### 8.1 Immediate command publication

The node starts in `PASSIVE_DEFAULT` and starts its control and publisher threads in the
constructor. It therefore creates command publishers and begins publishing zero stiffness and
zero damping without an explicit arm command.

A hardware preflight cannot safely launch this binary in `Ready`. Add an observe-only mode that:

- does not create joint-command publishers;
- does not start the command publication thread;
- cannot transition into command-producing states;
- still loads ONNX, receives sensors, builds observations, and benchmarks inference.

### 8.2 Sensor freshness

State currently records only whether sensors have ever arrived. There is no receive timestamp or
message-age check. Add monotonic timestamps for all required joint groups and torso IMU.

Recommended initial policy:

- reject RL entry unless every required joint and the torso IMU are fresh;
- switch immediately to damping if any required stream becomes older than a configurable
  threshold (start with 20–50 ms after measuring normal jitter);
- require several consecutive fresh samples before re-arming;
- log the exact stale stream and measured age.

### 8.3 Inference and finite-value failures

Current inference exceptions are logged but do not guarantee damping; stale previous actions can
remain in use. Hardware behavior must be:

- reject any non-finite observation;
- reject any non-finite output;
- reject an output with the wrong shape;
- reject ONNX exceptions or inference overruns;
- atomically transition to damping and latch a fault requiring explicit re-arm.

### 8.4 Shutdown behavior

The signal handler sets `g_running=false`, which causes `publishLoop()` to exit. `main()` later
calls `DampingDefault()` and sleeps 200 ms, but the publisher thread is no longer present to send
that damping command.

Fix shutdown ordering so damping is actively published for a bounded interval before publishers
and the ROS context are stopped. Also account for abrupt process death: process-local cleanup
cannot protect against `SIGKILL`, power loss, or a crash. Confirm HAL's command timeout/failsafe
behavior before relying on the custom controller.

### 8.5 Tilt, limit, and duration gates

Add configurable hardware gates:

- maximum roll and pitch for RL entry;
- maximum joint-position error from the first reference pose;
- per-joint command and velocity bounds;
- action-delta or target-velocity bounds;
- inference deadline;
- maximum policy-active duration;
- automatic damping when the duration expires;
- explicit fault latch and re-arm.

The first test duration should be 0.5 seconds, followed by 1, 2, and 4 seconds only after clean
logs and physical behavior.

### 8.6 Simulator-only harness controls

Set `release_harness.enabled: false` in the hardware config. Do not attempt to write
`/tmp/x2_hook_ctrl` on the robot.

The current one-second reference hold is coupled to simulator harness release. If a startup hold
is useful on hardware, make it a separate hardware-neutral option such as `startup_hold_s`.

### 8.7 Default and RL gains

The generated training gains are approximately:

- hip, knee, waist yaw: `kp=170.785`, `kd=10.872`;
- ankle and most arms: `kp=19.547`, `kd=1.244`;
- waist pitch/roll: `kp=48.312`, `kd=3.076`;
- wrist pitch/roll: `kp=3.194`, `kd=0.203`.

The vendor example uses substantially different hardware gains, including hip `120/5`, knee
`150/5`, ankle `40/2`, shoulder `50/3`, and wrist `20/2`.

Do not assume either set is correct for the real t3d5 hardware. The RL policy was trained with
its generated gains, but the AimDK README explicitly says hardware parameters require adaptation.
Use the policy's exported training gains undiminished (multiplier `1.0`). A `0.7x` derate was tried
during standing commissioning and retired: the tracking model diverged on the robot at `0.7`,
while `1.0` stays inside the trained PD randomization. Confirm the real firmware accepts these
fields and values before the first motion test.

Gain adaptation is still an open hardware-validation item, not a settled recommendation.

## 9. Required hardware-safe controller changes

Implement locally before copying anything to the robot:

1. **NSE IMU pose fallback**
   - Use torso IMU orientation when odometry is absent.
   - Permit this only if the active actor does not require position or linear velocity.
2. **True observe-only mode**
   - No command publishers and no command thread.
   - Sensor/observation/inference diagnostics only.
3. **Safe startup state**
   - In command mode, start in damping—not passive—and require explicit arming.
4. **Sensor timestamp/freshness watchdog**
   - Track every required joint group and torso IMU.
5. **Inference watchdog**
   - Check shape, finiteness, execution time, and exceptions.
6. **Tilt, joint, action, and target-rate gates**.
7. **Pelvis tilt watchdog**: `tilt=..` on the status line is the live angle between body z
   and world z; in RL modes, >60° sustained 500 ms latches `tilt_exceeded`
   (`safety.tilt_limit_deg` / `safety.tilt_sustain_ms`; JD/OBSERVE exempt, stale tilt
   samples reset the timer).
8. **Automatic policy timeout**
   - Start at 0.5 seconds and return to damping.
9. **Reliable damping shutdown sequence**.
10. **Fault latch and explicit re-arm**.
11. **Hardware YAML**
    - PC2-local relative/absolute paths;
    - DR policy only initially;
    - no alt policy;
    - no simulator harness release;
    - configurable gain multiplier;
    - short policy duration;
    - conservative thresholds.
12. **Separate deploy/build/preflight scripts**
    - Never reuse simulator scripts that start MuJoCo or manipulate the hook shim.

## 10. Proposed deployment architecture

```text
Workstation
  └─ SSH/scp over Wi-Fi to 172.21.204.236
       └─ PC2 (Jetson Orin NX); reached over Wi-Fi only
            ├─ x2_rl_deploy_controller (aarch64, ONNX Runtime CPU)
            ├─ subscribes HAL joint state + torso IMU
            └─ publishes HAL joint commands only in Develop_MC
                 └─ PC1 / HAL EtherCAT owns real joints
```

Run inference on PC2, not the workstation. This avoids Wi-Fi latency and makes command timing
independent of the SSH connection.

## 11. Proposed build procedure

These commands are a plan for after the controller safety patch. They were not executed during
the audit.

### 11.1 Build AimDK messages/examples

```bash
ssh agi@172.21.204.236    # PC2 over Wi-Fi (the wired link is unreachable from here)
cd ~/aimdk
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
```

Verify:

```bash
ros2 pkg prefix aimdk_msgs
ros2 pkg prefix py_examples
```

### 11.2 Install ONNX Runtime under the user account

```bash
mkdir -p ~/x2_policy_deploy/vendor
cd ~/x2_policy_deploy/vendor

curl -fLO \
  https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-linux-aarch64-1.23.2.tgz

tar -xzf onnxruntime-linux-aarch64-1.23.2.tgz
```

### 11.3 Copy the hardware-safe controller

From the workstation:

```bash
rsync -a --delete \
  x2_controller/x2_rl_deploy_controller/ \
  agi@172.21.204.236:~/xyfff/x2_policy_deploy/src/x2_rl_deploy_controller/
```

Do not use `--delete` against any system-managed AimDK directory.

### 11.4 Build the controller

On PC2:

```bash
cd ~/x2_policy_deploy
source /opt/ros/humble/setup.bash
source ~/aimdk/install/setup.bash

ORT="$HOME/x2_policy_deploy/vendor/onnxruntime-linux-aarch64-1.23.2"
export CMAKE_PREFIX_PATH="$ORT:${CMAKE_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="$ORT/lib:${LD_LIBRARY_PATH:-}"

colcon build --symlink-install \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
```

Verify dynamic linkage:

```bash
ldd install/x2_rl_deploy_controller/lib/x2_rl_deploy_controller/x2_rl_deploy_controller \
  | grep 'not found'
```

No output is expected.

## 12. Observe-only preflight

Keep the robot in `Ready`. Run only the hardware-safe observe-only mode.

The preflight must prove:

- no `/aima/hal/joint/*/command` publisher is created by our node;
- all expected joint groups and all 31 expected policy joints are present;
- real joint names map uniquely to the policy order;
- joint positions and velocities are finite and plausible;
- torso quaternion is finite, normalized, and fresh;
- controlled physical pitch/roll/yaw produces the expected observation signs;
- all 102 actor observations (the velocity layout of the standing policy) are finite and inside
  expected distributions;
- ONNX output shape is 31 and all outputs are finite;
- inference latency is comfortably below the 20 ms policy interval;
- no output or target is published;
- the t3d5 hardware limits and firmware clamps are recorded.

Save a real-sensor trace for offline comparison against mjlab and the vendor simulator before
command testing.

## 13. Command-producing commissioning sequence

This sequence requires the owner physically present. Do not execute it unattended or purely over
SSH.

### Physical prerequisites

- Robot attached to an overhead fall-arrest harness with appropriate slack.
- Clear exclusion zone around the robot.
- Physical E-stop tested and held by a second person.
- Robot battery and diagnostics healthy.
- Feet on a known, level, non-slip surface.
- Directly connected PS5 controller available as a deadman/damping command.
- Network path from the workstation to PC2 (we use Wi-Fi; the wired development link is not
  reachable from this workstation).
- Observe-only preflight passed.

### Software prerequisites

- The session rehearsed in the simulator first: `README.md` runs the *same binary* against
  `config/hardware/x2_sim_harness.yaml` on the harnessed robot, so the operator procedure,
  the arm-window engagement, the blend and the stop path are drilled before the robot moves.

Install `joy_node` if it is the selected deadman path:

```bash
sudo apt install ros-humble-joy
```

Confirm `/joy` messages and button mapping before entering `Develop_MC`. Circle must command
and continuously confirm damping. Do not use an SSH keyboard over Wi-Fi as the sole emergency
control.

### Handoff and staged test

1. Start a persistent terminal/session on PC2 with the required ROS and ONNX Runtime environment.
2. Confirm the robot reports normal `Ready` state.
3. Confirm the custom controller is not running and native MC is the only joint-command
   publisher.
4. Migrate to `Develop_MC`. `bin/launch.sh --hardware` does this automatically: it
   queries `GetSystemState`, migrates via the vendor tool when the robot is not in
   `Develop_MC`, and refuses to start until the state is `Develop_MC` with `IN_READY`
   (escape hatch: `X2_SKIP_MODE_CHECK=1`). Manual equivalent, still required for any
   controller started without the launcher:

   ```bash
   source /opt/ros/humble/setup.bash
   source ~/aimdk/install/setup.bash
   ros2 run py_examples migrate_system_state Develop_MC
   ```

   Why the gate exists: every robot reboot returns to `Business`, and a `--hardware`
   run in `Business` leaves the native motion controller publishing joint commands —
   two position loops then fight the joints (2026-09-16 incident: violent high-frequency
   oscillation at constant targets, 30-64 N.m effort swings; evidence runs
   `20260916T045220Z` vs `20260916T075041Z`).
5. The launcher waits until the migration reports `Develop_MC` and status `IN_READY`.
6. Verify the native MC publisher disappeared:

   ```bash
   ros2 topic info /aima/hal/joint/leg/command
   ```

7. Start the custom controller in **DAMPING**, with RL disarmed.
8. Verify every joint-command topic has exactly one publisher: our controller.
9. Confirm fresh sensor streams and no watchdog faults.
10. Enter `JOINT_DEFAULT`; verify smooth interpolation and compare measured target error.
11. Return to damping and inspect all joints.
12. Arm the DR policy for **0.5 seconds**; automatic timeout must return to damping.
13. Inspect logs, target bounds, sensor ages, inference latency, tilt, and physical behavior.
14. Repeat only after a clean test, increasing to 1, 2, and 4 seconds.
15. Do not run the complete 45.72-second clip until earlier stages are repeatedly clean.
15b. Optionally switch the ACTIVE policy mid-RL (`a`+`3` <-> `a`+`4`, near-stillness gated,
    0.1 s switch blend): release the harness under the standing policy, then switch to
    tracking; see HARDWARE_CONTROLLER_DESIGN.md section 8.4. A switch is refused while the
    robot is moving (gyro > 0.1 rad/s or leg-joint velocity > 0.3 rad/s) and the active
    policy keeps running.
16. End in damping and stop the custom controller using its verified damping shutdown.
17. Restore native control:

   ```bash
   ros2 run py_examples migrate_system_state Ready
   ```

18. Verify the native MC publisher returned and the robot is fully out of developer mode.

If anything is ambiguous, reboot the robot rather than leave it in an uncertain ownership state.

## 14. Policy-specific risk

The domain-randomized NSE policy is the preferred hardware candidate, but it fell approximately
8.9 seconds into the vendor simulator in its first trial. The non-DR NSE policy fell at about 6.7
seconds. Single trials are noisy, but neither result supports immediate unsupported hardware use.

The older 170-observation SE policy completed three matched-simulator trials, but it requires
position/linear-velocity information that is not currently available through the expected HAL
odometry topic. Using the NSE policy avoids inventing an unvalidated real-robot state estimator.

Domain randomization covered parameter variation such as inertia, armature, effort limits, joint
friction/damping, foot size, PD gains, command delay, and observation delay. It did not prove
robustness to every real hardware difference, especially actuator/control-loop implementation,
firmware clamps, contact properties, mechanical backlash, estimator conventions, and t2d5/t3d5
variant differences.

## 15. Open questions requiring hardware evidence

Before the first RL command, resolve:

1. Exact real joint names and ordering for all four groups.
2. Real t3d5 joint position, velocity, effort, stiffness, and damping limits.
3. Whether the torso IMU orientation remains available and valid in `Develop_MC`.
4. IMU orientation convention and drift under controlled motions.
5. HAL command timeout/failsafe behavior if our process stops or PC2 fails.
6. Whether `JointCommand.effort = 0` plus position/stiffness/damping has the intended semantics.
7. Whether all policy joints, especially head pitch and wrist joints, are actually controllable on
   this hardware variant.
8. Whether firmware clamps the generated policy gains or action targets.
9. Actual end-to-end command and state latency/jitter on PC2.
10. Whether `Develop_MC` leaves all required HAL state publishers active.
11. Which system diagnostics or fault topics should trigger immediate damping.
12. Whether a hardware-provided secured-action or E-stop service should be integrated in addition
    to local damping.

## 16. Current recommendation

Do not deploy the current simulator controller binary directly. Implement the hardware-safe
variant first, then perform the complete observe-only preflight in `Ready`. The first mode change
and first command-producing test should happen only with the user physically present, the robot
secured, a working physical E-stop, and a direct PS5 damping control.

## 17. Measurements taken with `analysis/native_capture/` (2026-09-15)

A 33 s read-only capture of the robot at rest, recorded and analyzed with [`analysis/native_capture/`](analysis/native_capture/):

| Measurement | Value | Why it matters |
|---|---|---|
| Joint command rate | 500.0 Hz (header stamps) | matches our 500 Hz design assumption |
| Joint state rate | 500.0 Hz (header stamps) | not the documented 1000 Hz; plan and timeout accordingly |
| Head command / state | 100.0 Hz / 333.3 Hz | head is slower than the limbs |
| Torso IMU rate | ~505 Hz | as expected |
| `JointState.name` | populated, all groups (leg 12, waist 3, arm 14, head 2) | the controller can map joints by name instead of fixed index |
| Torso/chest quaternion | norm 1.0000, orientation field valid | usable for `projected_gravity` |
| Quaternion gravity vs accelerometer | 0.05° mean, 0.10° p95 | validates deriving `projected_gravity` from the quaternion, including the frame convention |
| Native commands | `PASSIVE_DEFAULT`, **all fields zero on all 31 joints** | the native controller was commanding zero torque: the robot was limp at capture time |
| Tilt from upright | ~70° (torso), ~66° (chest) | consistent with the robot being limp and supported, not standing |
| Joint error codes | none nonzero | no active fault reported |
| Largest gap | one ~337 ms stall on every firmware topic, all within 0.10 s | a recording-side startup stall, not a firmware stall |

Two consequences for the plan. First, the sensor watchdog has far more margin than assumed: at
500 Hz a 500 ms timeout covers about 250 samples for balance-critical joints (upper-body groups    
like arm are configurable as non-critical and never latch). Second, the hardware profile must be captured
while the robot is actually in a commanded standing mode — a capture taken in `PASSIVE_DEFAULT`
yields a zeroed damping/standing profile, which is what the tools correctly reported as an empty
profile. The robot must be upright and supported by the harness for that capture.

### 17.1 Native standing and damping profiles (later the same day)

Both profiles were then captured, after the native motion control became reachable again:

| Capture | Mode | Result |
|---|---|---|
| `20260915T130441Z_native_standing` (33.9 s) | `STAND_DEFAULT` throughout | 31-joint held pose plus measured gains: Kp 100 (hip), 150 (knee), 40 (ankle pitch), 30 (ankle roll), 40 (waist), 20-50 (arm), 3.4/10 (head); Kd 1-8. Static: per-joint position std ≤ 0.001 rad |
| `20260915T133239Z_native_damping` (62.4 s) | `DAMPING_DEFAULT` throughout | 31-joint damping profile, Kp = 0 everywhere, commanded position/velocity exactly 0: the native damping law is pure velocity damping `tau = -Kd*qdot`. Kd 9.0 (hip pitch), 8.0 (hip roll/yaw, knee), 7.5 (ankle pitch), 3.0 (ankle roll), 5.0 (waist), 4.0-5.0 (shoulders), 3.0 (elbow, wrist yaw), 1.0 (wrist pitch/roll), 0.01/0.5 (head) |

Measured facts that change earlier assumptions:

- The damping profile is **not** uniform. The placeholder of `damping: 5.0` on every joint is wrong
  on 30 of 31 joints (legs 3-9, arms 1-5, head 0.01-0.5).
- Damping Kd differs from standing Kd per joint, by 0.09x to 5.00x, so one gain table cannot serve
  both modes.
- At `STAND_DEFAULT` the native controller commanded `ankle_pitch -0.018` while the joint measured
  `-0.33`: about 0.31 rad of static deflection at Kp 40 (roughly 12 Nm through the ankle). Gains
  therefore set droop, not posture; the equilibrium comes from the commanded targets.
- Both captures ran with no joint error codes and no gap over 100 ms on any firmware topic. Each
  shows a recurring ~53-60 ms burst around +3.4 s — housekeeping, present in both.
- **Firmware changed between the two captures**: the standing capture ran on
  `dev-lx2501_3_t3d5-soc1-v1.1.0.95` (aimdk `g5806a6c`); by the damping capture the robot was on
  `release-lx2501_3_t3d5-soc1-v1.1.4` (aimdk `g14fe2e8`) after a reboot at 21:27. Those two
  profiles are therefore not single-provenance.
- **Superseded by a single-provenance chain capture** (`20260915T141139Z_native_joint_stand`,
  245 s, 711 MB, on `release-lx2501_3_t3d5-soc1-v1.1.4`, bag SHA-256 `c72cb1a0…`): the robot's
  native controller was walked through damping, `JOINT_DEFAULT` and `STAND_DEFAULT` in one run,
  giving all 31 joints for each mode from one firmware build. That is the profile the runtime now
  loads (`config/hardware/x2_native_profile.yaml`, generated by
  `analysis/native_capture/emit_hardware_profile.py`), which resolves the provenance mismatch above.
- PC2 check re-run from this session: only Fast DDS is installed (`librmw_cyclonedds_cpp.so`
  absent), PC2 is Ubuntu 22.04.5 aarch64 with glibc 2.35 / GLIBCXX 3.4.30, and `nav_msgs`,
  `sensor_msgs`, `yaml-cpp 0.7`, `spdlog`, `fmt` are all present — consistent with sections 5 and 8.



### 17.2 Observe-only on PC2 (2026-09-15, release `x2-policy-20260915-230309`)

First run of the cross-built controller on the real robot, observe-only (no command publisher
exists; the runtime asserts this at startup). 90 s, robot in native `DAMPING_DEFAULT`.

| Measurement | Value | Reading |
|---|---|---|
| Inference latency | 0.22 ms mean, 0.27 ms p95, 2.29 ms max | ~90x margin under the 20 ms policy interval; the Jetson is not the constraint. 0 overruns in 2500 samples |
| Worst sensor age (critical) | 2 ms mean, 4 ms p99, 11 ms max | ~45x margin under the 500 ms watchdog; arm is non-critical |
| Sample cadence | 20.00 ms mean, 22.1 ms max gap | the 50 Hz inference/loop path is stable |
| Observation width | 102, all finite | velocity layout as exported |
| Projected gravity norm | 1.0000 .. 1.0000 | IMU quaternion convention validated on real hardware |
| Quaternion norm | 1.0000 | |

**Two deployment facts learned the hard way, both now handled:**

- **PC2's ROS Humble links `libfastcdr.so.2` (Fast DDS 2.14) while the build host's links
  `libfastcdr.so.1`.** The aimdk_msgs typesupport libraries compiled into the bundle therefore
  cannot load on PC2 (`Could not load library
  libaimdk_msgs__rosidl_typesupport_fastrtps_cpp.so: libfastcdr.so.1: cannot open shared object
  file` -> subscription creation fails). The robot's own vendor prebuilt
  (`/home/agi/aimdk/src/aimdk_msgs/prebuilt_aarch64/lib`) is built for exactly this ROS, so
  `bin/env.sh` puts it ahead of the bundle's copies. The build host and PC2 being on different
  Humble patch levels is the root cause; refreshing the builder image would remove the need for
  this, at the cost of rebuilding it.
- **Evidence is written to `evidence.dir` relative to the working directory**, and the samples
  file only exists if at least one cycle produced a sample. Start the launcher from the release
  directory. Command runs now record evidence too (one sample per policy interval, ~50 s window
  in the 2500-sample ring); before this they recorded nothing at all.
- **The robot's system state is now recorded per run** (`system_state` / `system_status` in the
  manifest, `system_state` event in the JSONL). 2026-09-16: four `--hardware` runs executed in
  `Business` because a robot reboot silently returns to `Business` — the native MC kept
  publishing joint commands and two position loops fought the joints (violent high-frequency
  oscillation at constant targets, 30-64 N.m effort swings; evidence `20260916T045220Z` vs
  the clean `20260916T075041Z` after migrating). `bin/launch.sh --hardware` now gates on
  `Develop_MC` + `IN_READY` and auto-migrates via the vendor tool
  (`X2_SKIP_MODE_CHECK=1` escapes); the controller logs a loud ERROR and a
  `system_state_warning` event when command mode starts outside `Develop_MC`. The controller
  itself never calls `MigrateSystemState` (design section 10.2) — migration stays in the
  launcher/operator's hands.

**What the policy would command from the current pose** (recorded, not published):

- Against the native `STAND_DEFAULT` pose the two agree closely where it matters: legs differ by
  at most 0.24 rad (median over all 31 joints 0.08 rad).
- The disagreements are nearly all in the arms, and they are posture, not instability: the vendor
  controller holds the arms in a carrying pose (`elbow -1.20`, `shoulder_roll 0.00`) while the
  policy's exported default has near-neutral arms (`elbow 0.00`, `shoulder_roll +0.945` on the
  left, `-0.686` on the right) - up to 1.20 rad apart.
- Engaging RL directly from the limp/damping pose would ask for up to 1.10 rad of shoulder
  movement. The design does not do that: `JOINT_DEFAULT` walks to the policy's own default pose
  first, at the measured native gains, over >= 3 s, so RL engagement starts near-nominal.

Evidence and the generated report for this run: `logs/hardware_runs/` (gitignored), summarized by
`analysis/tools/analyze_hardware_run.py`.


## 18. VAE tracking bundles (`vae_tracking`) — export, packaging, preflight, gates

Status: the export, C++ core, runtime and packaging lanes implemented this seam and the offline
validations listed in 18.5 passed. Everything marked **GATE** below has *not* been run. No
hardware-readiness, stability or policy-quality claim is made anywhere in this section, and no
robot operation is authorized by it.

### 18.1 What a bundle is

One named selection, selected exactly like any other tracking policy
(`--tracking-policy NAME`), backed by a version-2 descriptor:

```
config/rl_model/<NAME>.yaml      # v2 descriptor: policy_id, model_id, contract_id, five files with path+sha256
config/rl_model/<NAME>/
  contract.json                  # resolved deployment contract and provenance
  encoder.onnx                   # float32 reference[1,68]  -> latent[1,32]   (posterior mean, no sampling)
  decoder.onnx                   # float32 latent[1,32] + conditioning[1,99] -> actions[1,31]
  motion.json                    # frame-major q, dq, anchor quaternion; 50 fps; 453 frames for tennis_000
  parity.json                    # deterministic fixture: reference68/conditioning99 -> latent32/action31
```

Frozen semantics: the saved **gravity** decoder schema only; learned normalizers live inside the
two graphs exactly once (no C++ normalization, no filter, no clamp, no gain tuning); encoder runs
on every policy step from the measured anchor; 50 Hz inference in the existing worker thread and
an unchanged 500 Hz command/safety path; `a+4`/`a+6` open an operator member menu that prints
`r<id>: <teacher_id> (<s> s)` and engages the picked member (`rid` is a per-bundle ordinal over
`{3..9}`, not stable across bundles; the menu opens only when the lane is idle, empty Enter
cancels, an unknown id reprints, no timeout, `0`/`1` still stop), `a+3` stays standing, mid-RL
switching keeps the near-stillness gate; `a+6` engages on the same terms and arms the handover to the
standing policy at `last_frame - round(recovery.early_s * fps)`, derived from the bundle's KNOWN
clip length rather than a probe, with `recovery.blend_s` blending targets and gains. The
`recovery:` block is deliberately outside `sim:` so the simulator and the robot read the same one
and the handover has a single code path. The handover is refused (the lane keeps its
final-reference hold) when the shadow standing policy has produced no result for the engagement.
Without a handover the clip plays once and then **holds the authored final reference frame while
VAE inference continues** (one `vae_endpoint` evidence event, no wrap to frame 0, no frozen
action). Endpoint-hold stability is still NOT established by this work: mjlab training/playback
resets do not validate it, so a+6 remains the safer endpoint on hardware until it is measured.

### 18.2 Export (offline, mjlab checkout)

```bash
cd ~/projects/mjlab
# --asset-audit is required: the tensor schema is not physical frame evidence
uv run --no-sync distill export \
  --checkpoint logs/distillation/<run>/checkpoint-iter-XXXXXX.pt \
  --asset-audit <compiled-model audit json> \
  --manifest configs/distillation/x2_tennis.yaml \
  --teacher-id tennis_000 \
  --output-dir ~/projects/x2_docker/x2_controller/x2_rl_deploy_controller/config/rl_model
```

The verified single-teacher export for this work is the external fixture
`/home/agiuser/.pi/agent/vae-x2-20260927-01a0e10d/export-final-TKV3sz/bundle` (descriptor
`vae-tennis_000.yaml`, `model_id 6229a13f…`, `contract_id 0b324765…`, measured max latent error
9.54e-7 and max action error 1.91e-6 against the source checkpoint). It is an external fixture,
NOT installed in the repository policy store: pass it with `--policy-dir` (or copy its contents
into a store) to use it, since the descriptor and the `<NAME>/` directory are one closure. The
repository store carries several v3 cohort bundles, including `mixed` and `mixed-phase-balanced`
(the same three-teacher cohort, phase-balanced replay sampling).

### 18.3 Package a release

```bash
# whole robot lane: cross build + gates + package
./build_controller.sh robot --include-policy mixed

# packaging only (needs an existing cross-build workspace)
./cross-aarch64/package.sh --hardware --include-policy mixed --policy-store <store>
./cross-aarch64/verify.sh --bundle dist-aarch64/x2-policy-<release-id>
```

The packaging helper copies the descriptor plus the five files it names at their contained
relative paths, records the descriptor in `manifest.json`, records every closure hash in
`VERIFY.txt`, and fails closed on a duplicate identity (a same-name `.onnx`), an incomplete or
mixed closure, an unsupported/extra descriptor entry, a path that escapes the policy store or
lands at the store top level, altered bytes and destination collisions. Version-1 named policies
and the vendor/simulation-only exclusion are unchanged. `verify.sh --bundle` re-runs the
controller's own `--check-config` for the name from the extracted bundle, which hashes all five
closure files and re-probes both graphs against the packaged parity fixture.

### 18.4 Preflight and simulation commands

```bash
# offline, no ROS/DDS, no robot access
./start_controller.sh --config x2_sim_harness.yaml --list-policies       # vae_tracking appears with the rest
./start_controller.sh --config x2_sim_harness.yaml --check-config --tracking-policy mixed  # load + contract probe
# the release bundle equivalent is: bin/launch.sh --check-config --tracking-policy NAME

# publisher-free VAE diagnostic run (observe-only) — no command publishers, no harness file, keys refused
ros2 run x2_rl_deploy_controller x2_rl_deploy_controller --observe-only \
  <config> --tracking-policy mixed

# vendor-simulator rehearsal of the same binary (harnessed, slow, operator-watched)
./start_harness.sh
./start_controller.sh --config x2_sim_harness.yaml --tracking-policy mixed     # then 2, then a+4/a+6, pick r<id>
```

**GATE** — none of the following has been run and none may be inferred from the checks that did:

1. Compile + link of the controller package with the VAE lanes
   (`tests/run_vae_packaged_preflight.sh` from the export fixture; see 18.5) and the aarch64
   cross build plus `verify.sh --bundle` for a release containing a VAE bundle.
2. Vendor-simulator rehearsal: startup, `a+4` engagement, the release/settle window, mid-clip
   alignment, exactly one `vae_endpoint` event, the post-endpoint window and the stop path.
3. PC2 `--observe-only` run: that the diagnostic session produces encoder/decoder traffic and
   targets with zero publishers (`ros2 node info`), no harness file and no RL mode transition.
4. Timing: warm and steady-state encoder+decoder latency at 50 Hz on x86 and on PC2 CPU with the
   500 Hz loop loaded, p50/p95/p99/max, missed deadlines and loop jitter. The trained 20 ms
   period is the budget; merely avoiding the 100 ms action watchdog is not enough. QEMU proves
   packaged functionality, not PC2 latency, and lowering the policy rate, quantizing or changing
   precision is not an approved answer.
5. Endpoint-hold stability in simulation and on hardware.
6. Hardware command authorisation itself, which stays a separate, explicitly granted operator
   decision with the harness and an independent stop in place.

### 18.5 What actually ran (and what it proves)

| Evidence | Result |
| --- | --- |
| Python export gate on the real checkpoint (all 453 reference frames, five descriptor hashes) | passed (parent monitor) |
| C++ loader/core gate on the real five-file bundle under ORT 1.23.2: descriptor/contract/identity, both graph signatures, composed parity, and the negative mutations | passed (parent monitors) |
| Compile of every controller translation unit (`-Wall -Wextra -Wpedantic`) | passed, 22/22 |
| ROS-free logic/boundary suites (`x2_vae_runtime_tests`, `x2_vae_core_tests`, `x2_inference_trace_tests`, `x2_hardware_logic_tests`) | passed |
| Packaging closure fixtures (`cross-aarch64/tests/test_package_vae_bundles.py`, with and without the real fixture store) | passed |
| `package.sh` end-to-end with mocked Docker/tar for a VAE release (`cross-aarch64/tests/test_package_vae_bundle_mock.sh`), including the re-resolve, manifest, SHA256SUMS/VERIFY checks, failed-gate cleanup and pre-Docker ambiguity rejection | passed |
| CLI wrapper forwarding for a VAE name (`analysis/tests/tooling/test_named_policy_wrappers.sh`) | passed |
| Packaged-bundle C++ preflight logic (catalog discovery, fixture↔packaged equivalence, no-reopen, hash-change and duplicate-identity rejection) | passed on the host with ONNX Runtime 1.22.0; **the container rerun on the pinned 1.23.2 is a GATE** |

Nothing above is evidence about closed-loop behaviour, actuator response, tracking quality or
safety on the robot.
