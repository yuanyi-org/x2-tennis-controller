# X2 Hardware Controller Design Agreement

> **Status:** agreed design for the initial real-robot controller. This document does not mean the
> controller is hardware-ready yet.
>
> **Agreed:** 2026-09-15
>
> **Companion references:**
>
> - [`REAL_ROBOT_DEPLOYMENT.md`](REAL_ROBOT_DEPLOYMENT.md): robot audit and commissioning context.
> - [`cross-aarch64/README.md`](cross-aarch64/README.md): local ARM64 cross-build environment.

## 1. Purpose

The first hardware policy will be a simple X2 velocity-tracking policy commanded to stand still.
It exists to validate the deployment path—not to evaluate the motion-tracking policy:

```text
real sensors
  → observation assembly
  → ONNX inference
  → action ordering/scaling
  → desired joint positions and PD fields
  → ROS 2 JointCommandArray
  → HAL/EtherCAT
  → real joints
```

The robot will stand on its own feet. A physical overhead harness remains attached as fall arrest
but should not continuously carry meaningful robot weight.

If the standing test behaves as expected, the user declares that the deployment pipeline passed.
The native recordings and standing/system-identification results will then be used to configure a
later real policy.

The harness reduces the consequence of a whole-body fall. It does not protect actuators, joints,
people, or equipment from incorrect commands.

## 2. Operator-driven workflow

Commissioning remains manual:

1. Manually record native commands and state while running native damping, standing, and selected
   native movements.
2. Manually launch a one-time observe-only test of the standing policy.
3. Inspect logs and hypothetical targets; the user decides whether it passes.
4. Manually migrate the robot into `Develop_MC`.
5. Manually launch/engage the custom controller in damping.
6. Manually request `JOINT_DEFAULT`.
7. Visually verify posture.
8. Manually engage the standing policy.
9. Observe behavior and decide whether the standing test passes.
10. Use an explicit normal end-session procedure or an emergency stop as appropriate.

There is no machine-issued PASS token, formal certification gate, fixed qualification duration,
automatic takeover workflow, automatic declaration of success, or automatic progression to another
policy.

Automation is limited to control-cycle integrity checks and immediate fault handling that a human
cannot reliably perform at 50–500 Hz.

## 3. First policy and adapter

The current X2 velocity-policy export format is:

```text
input:   obs      [1, 102]
output:  actions  [1, 31]
```

The actor observation layout is:

| term | dimension | hardware source |
|---|---:|---|
| `base_ang_vel` | 3 | torso IMU angular velocity |
| `projected_gravity` | 3 | torso IMU orientation quaternion |
| `joint_pos` | 31 | HAL position minus exported default position |
| `joint_vel` | 31 | HAL-reported velocity directly |
| `actions` | 31 | previous accepted raw ONNX action |
| `command` | 3 | fixed `[0, 0, 0]` for the standing test |
| **total** | **102** | |

The standing policy uses a plain `obs → actions` ONNX model. It has no `time_step`, embedded motion
reference, phase, anchor, or odometry requirement.

The controller will have explicit policy adapters:

- `velocity`: plain observation-to-action inference;
- `motion_tracking`: existing embedded-motion behavior for future use.

The first hardware release packages and enables only `velocity`. The common shell owns sensor
handling, safety, state transitions, target processing, logging, and command publication.

At startup, the selected adapter must validate the ONNX input/output names and dimensions. A model
signature mismatch is an integrity fault.

## 4. Observation construction

### 4.1 Torso IMU

Use `/aima/hal/imu/torso/state`:

- use its angular velocity directly as `base_ang_vel`;
- derive `projected_gravity` from its orientation quaternion;
- do not use odometry;
- do not use normalized linear acceleration as the policy input.

During observe-only validation, compare quaternion-derived gravity with normalized accelerometer
direction while stationary and during slow manual tilt. Add a fixed sensor-to-policy transform only
if measured evidence proves it necessary.

Do not zero the startup tilt. The policy should observe the real body tilt.

### 4.2 Joint state

Use HAL-reported joint position and velocity directly. Do not initially derive velocity from
position or add an untrained low-pass filter.

Each body-group subscription carries explicit group identity: arm, leg, waist, or head.

If every `JointState.name` is populated:

- require unique names;
- require the configured expected set/order;
- reject duplicates or mismatch.

If every name is empty:

- require the exact expected array length;
- map strictly by the documented group order.

Do not accept mixed populated/empty names or partial arrays by guessing.

Record joint `error_code` values and changes, but do not interpret them or enter damping solely
because a code is nonzero. Their semantics are undocumented and the native system may already react
to them.

### 4.3 Command observation

For the initial standing test, hard-code:

```text
lin_vel_x = 0
lin_vel_y = 0
ang_vel_z = 0
```

Ignore joystick axes. PS5/keyboard inputs control modes only.

### 4.4 Previous action

At RL entry, initialize the previous-action observation to zero.

After each successful inference, feed the next observation the accepted finite **raw ONNX action**.
Do not reverse-convert processed or blended targets into policy actions.
Reset action history whenever RL ends.

The ONNX actor's observation normalizer remains baked into the model. Deployment must not add an
additional normalizer or vendor observation scales.

## 5. Policy-to-motor dataflow

For joint `i`:

```text
raw action a_i
  → finite/shape check
  → broad numerical corruption guard
  → q_raw_i = q_default_i + a_i × action_scale_i
  → optional engagement blend
  → JointCommand (no target slew limiting)
```

The exported default positions and action scales remain unchanged when gains change.

The initial standing-policy command is:

```text
position  = final desired position
velocity  = 0
effort    = 0
stiffness = 1.0 × exported training Kp
damping   = 1.0 × exported training Kd
```

Every lane uses its exported training gains undiminished. A 0.7 multiplier was a provisional
standing derate, and it is retired: the tracking model diverged on the robot at 0.7, while 1.0
stays inside that policy's trained PD randomization. No lane inherits a derate, and
`gain_multiplier` defaults to 1.0 in code, so an omitted key cannot reintroduce one.

The controller publishes body-group `JointCommandArray` messages at 500 Hz.

### 5.1 Joint limits

Assume the current configured joint limits are correct for the initial test. Limit reconciliation
and real limit identification are a separate system-identification workstream.

RL policy targets are not clipped by kinematic joint limits: they are intermediate
variables shaping PD torque, not literal joint-position plans. The separate `JOINT_DEFAULT`
hold target still uses the configured joint bounds.

### 5.2 No target slew-rate limiting

Target slew limiting has been removed from the shared simulation/hardware controller.
After the existing engagement blend, finite policy targets pass directly to publication;
there is no per-cycle rate cap, head-specific cap, replacement filter, or sim-only bypass.
This preserves the policy's rapid PD target changes during takeoff and landing.

Legacy `slew_rates` YAML blocks are ignored with a warning and cannot reactivate a limiter.
The `JOINT_DEFAULT` minimum-jerk transition retains its configured duration without a
rate-based extension or a second limiter.

### 5.3 Engagement blend

When entering the standing policy:

1. reset previous action to zero;
2. start/enable the inference worker;
3. require one fresh finite action;
4. snapshot current measured positions;
5. blend measured positions to live policy targets over 0.5 seconds;
6. blend native standing gains to the standing policy's provisional gains over the same interval.

A stop or integrity fault bypasses the blend and enters latched damping immediately.

## 6. Native rosbag recording and command profiles

Before custom command mode, manually record native operation with rosbag2.

Record raw topics for:

- arm, leg, waist, and head joint commands;
- arm, leg, waist, and head joint states;
- torso and chest IMUs;
- MC and system modes;
- available body-pose/odometry topics;
- relevant diagnostics;
- operator event markers for damping, standing, and movement periods.

The command messages expose:

```text
position
velocity
effort
stiffness
damping
```

The recording reveals values commanded by native MC, not necessarily effective motor-side gains.
HAL/firmware may clamp, rescale, filter, or replace them.

Use the native recording to produce one hardware configuration for this robot:

- native damping command profile;
- native standing stiffness/damping for `JOINT_DEFAULT`;
- observed command rates, names/order, and field behavior;
- later system-identified gains and limits;
- source rosbag/calibration provenance.

There is only one robot in scope; no robot-ID profile-selection abstraction is needed.

Native profile capture is a hard prerequisite for custom command mode. If it is unavailable,
observe-only testing may continue, but the controller must not guess damping or standing values and
enter `Develop_MC` command operation.

## 7. Controller rates and threading

Use three logical rates:

- policy inference: 50 Hz, matching the 20 ms training step;
- safety/control processing: 500 Hz;
- joint-command publication: 500 Hz.

Measured on the real robot (see [`analysis/native_capture/`](analysis/native_capture/) and its report): joint
commands and joint states both arrive at **500 Hz** according to their header stamps — the vendor
documentation's 1000 Hz for the limb groups is not what this firmware does — head command 100 Hz,
head state 333 Hz, torso IMU ~505 Hz. So the 2 ms control period matches the robot's own command
cadence, and the 500 ms sensor timeout has roughly 250 samples of margin for balance-critical sensors.
Upper-body groups (arm) are configurable as non-critical and their staleness is reported but does
not latch (design §10).

Policy inference runs in a dedicated worker so an ONNX Runtime stall cannot block the safety loop.
Each result includes a sequence number, monotonic timestamp, shape, and validity state.

The 500 Hz loop consumes only a fresh valid result for the current RL activation generation. Late
results created before a stop or mode transition are discarded.

Use normal Linux scheduling initially. Do not require `SCHED_FIFO`, elevated capabilities, or
real-time priorities. Record loop periods and jitter. A single loop scheduling gap over 100 ms
enters irreversible latched damping when execution resumes; shorter overruns are logged.

## 8. Runtime modes and state machine

Conceptual states:

```text
OBSERVE_ONLY
STANDBY
DAMPING
JOINT_DEFAULT_TRANSITION
JOINT_DEFAULT_HOLD
RL_BLEND
RL_ACTIVE
LATCHED_DAMPING
RELINQUISHED
```

### 8.1 Observe-only

Observe-only:

- loads the selected model and config;
- subscribes to real sensors;
- constructs exact observations;
- runs inference;
- computes hypothetical targets;
- records/logs all evidence;
- creates no joint-command publishers;
- cannot transition into command-producing states.

It is a manually run, one-time validation for a controller/model/config/interface revision. The user
reviews the evidence and declares whether it passes. There is no machine PASS token or automatic
launch gate.

Rerun observe-only when the controller, model, observation construction, mapping, action semantics,
hardware control config, firmware, or interface behavior materially changes.

Ordinary launches of an unchanged release perform only lightweight startup integrity checks.

### 8.2 Command startup

System migration remains a manual operator action. The controller never automatically enters
`Develop_MC` or starts RL.

After manual handoff and one-time verification that native MC relinquished command ownership, the
custom controller starts command publication in **damping**, never passive, `JOINT_DEFAULT`, or RL.

`PASSIVE_DEFAULT` is not exposed during the feet-loaded hardware test. Cross/keyboard `0` maps to
latched damping rather than zero torque.

### 8.3 `JOINT_DEFAULT`

`JOINT_DEFAULT`:

- starts from measured joint positions;
- moves to the policy's exported default pose with a smooth minimum-jerk trajectory;
- uses the configured transition duration (three seconds by default), without rate-based extension;
- uses native standing gains from the rosbag-derived profile;
- holds the final target after trajectory completion.

RL activation is accepted only after the planned trajectory completes. There is no automatic
measured pose-error, velocity, or stillness threshold. The operator visually verifies that the
robot has the expected posture before starting RL.

### 8.4 Mid-RL policy switch (`a`+`3` <-> `a`+`4`)

Once a policy is `RL_ACTIVE`, the same arm-modifier keys switch between the standing and the
tracking policy (added 2026-09-16 for the harness workflow: release the harness under the
standing policy, then switch to tracking without re-walking `JOINT_DEFAULT`). The switch:

- is refused while `RL_BLEND` is still running (wait for the blend to finish);
- is gated on near-stillness, measured under the sensor lock: torso IMU gyro norm <=
  `safety.switch_ang_vel_max` (default 0.1 rad/s) AND max leg-joint velocity (hip/knee/ankle)
  0.3 rad/s <= `safety.switch_joint_vel_max`. There is no live body linear-velocity source in
  `Develop_MC` (`/aima/mc/locomotion/velocity` stays silent while standing), and a translating
  robot must be stepping, which the leg joints cannot hide — so joint velocity is the honest
  "not moving" proxy. A refused switch changes nothing: the active policy keeps running and
  the refusal (with the measured values) is logged + recorded as a `policy_switch_refused`
  evidence event;
- re-inits the pipeline on the incoming policy's metadata (joint order, default pose, action
  scale, gains) under the pipeline mutex, re-probes the tracking reference at `start_frame`
  when switching to tracking, and re-anchors the motion yaw to the robot's CURRENT heading;
- blends from the currently measured pose and last published gains over
  `safety.switch_blend_s` (default 0.1 s — NOT the 0.5 s initial engagement blend: the gate
  bounds the pose/target delta, so a long blend only fights the incoming policy);
- keeps the mode in `RL_BLEND` -> `RL_ACTIVE` (no exit to `JOINT_DEFAULT_HOLD`): the existing
  inference-mismatch filter (`has_reference`) bridges the 1-2 stale inferences from the
  outgoing policy with damping, exactly like a fresh engagement;
- emits a `policy_switch` evidence event with the measured gate values.

### 8.5 Normal session end

Normal completion is explicit and manual:

1. request damping;
2. verify damping behavior;
3. begin relinquishment;
4. restore `Ready`;
5. stop custom command publication/controller;
6. finalize the rosbag.

The software emergency stop is reserved for aborts and deliberate stop-path validation.

## 9. Operator inputs

Hardware supports two mutually exclusive startup modes:

```text
--control-input ps5
--control-input keyboard
```

The source cannot change while the process is running.

### 9.1 PS5 mode

Equivalent actions:

| action | PS5 input |
|---|---|
| irreversible latched damping | Circle or Cross |
| `JOINT_DEFAULT` | Triangle |
| enter standing policy | L1 + Square |

Square alone does not enter RL. Joystick axes do not provide velocity commands in the initial
standing release.

Run `joy_node` with periodic events. If `/joy` is absent for 1000 ms during command operation,
enter irreversible latched damping. Reconnection does not clear the latch.

### 9.2 Keyboard mode

Keyboard exposes one-to-one equivalent actions. The implementation must print the exact mapping at
startup/help. The intended mapping is:

| action | keyboard input |
|---|---|
| irreversible latched damping | `0` or `1` |
| `JOINT_DEFAULT` | `2` |
| arm modifier | `a` |
| enter standing policy | `a`, then `3` within a short bounded interval |
| status/help | `h` |

Keyboard control remains attached to a foreground terminal. Terminal EOF, hangup, or keyboard-thread
failure enters irreversible latched damping. Ordinary inactivity does not.

If PS5 is lost, that process latches damping. Switching to keyboard requires the full recovery path:
`Ready`, controller restart in keyboard mode, and a fresh manual takeover.

## 10. Latched damping and faults

Latched damping uses the native damping command profile captured before commissioning.

These conditions enter irreversible latched damping:

- Circle/Cross or keyboard software stop;
- PS5 message loss for 1000 ms in PS5 mode;
- terminal loss in keyboard mode;
- any balance-critical joint group or torso/chest IMU stale for `safety.sensor_timeout_ms`
  (default 500 ms) during command operation; upper-body sensor groups listed in
  `safety.non_critical_sensor_groups` (arm) are report-only and never latch;
- pelvis tilt (angle between body z-axis and world z from the pelvis IMU —
  `/aima/hal/imu/torso/state`, which is the **pelvis-mount** IMU on both hardware and
  sim despite its name) above `safety.tilt_limit_deg` (60°) sustained for
  `safety.tilt_sustain_ms` (500 ms) **in RL modes only** — JOINT_DEFAULT and
  OBSERVE_ONLY are exempt because rigging and manual placement legitimately tilt the
  robot; stale tilt samples reset the fall timer (a dead IMU is the sensor watchdog's
  job). The chest topic is never used here: on hardware it is the upper-torso mount
  (legitimately tilts during arm motions), and in sim it is unusable
  (SIM_TORSO_IMU.md §2);
- no fresh valid policy action for 100 ms during RL;
- non-finite observation, action, reference, or target;
- observation/action/model shape mismatch;
- ONNX Runtime exception or invalid inference result;
- 500 Hz loop scheduling gap over 100 ms;
- robot system leaving `Develop_MC`.

These conditions are logged but are not, by themselves, damping faults:

- joint-limit saturation;
- nonzero undocumented joint `error_code`;
- shorter scheduler overruns;
- recorder/logging failure.

There is no mandatory policy-active duration timeout. The pelvis tilt/fall watchdog latches
only in RL modes (see above); the user still operates the software stop, physical E-stop, and
harness.

### 10.1 No in-process recovery

Once latched:

- stop accepting policy actions;
- ignore activation buttons;
- remain in damping;
- preserve the fault reason and evidence;
- provide no button/key sequence to clear or re-arm.

Recovery always requires:

```text
return to Ready
→ stop/restart controller
→ fresh manual takeover
```

### 10.2 System-mode change

If the robot leaves `Develop_MC`, treat it like the software stop:

- latch damping immediately;
- stop inference;
- log the system transition and recent joint error codes;
- publish damping only during the allowed relinquish interval;
- cease custom command publication once `Develop_MC` has ended;
- do not force the robot back into `Develop_MC`.

The booked test period provides exclusive operator ownership, so continuous ROS-graph polling for
competing command publishers is not required. Verify ownership once during handoff.

### 10.3 Process death

An independent supervisor handles the one automatic mode operation:

- if the controller exits unexpectedly, make a best-effort request to restore `Ready`;
- record controller exit and restoration result;
- never restart the controller or RL automatically.

Normal mode migration remains manual.

## 11. Logging and rosbag evidence

Each test uses a manually initiated rosbag. Custom-control bags should include the same native
command/state/IMU/mode topics plus controller diagnostics.

The controller maintains a five-second in-memory ring buffer at policy rate and flushes it on a
fault. Record at least:

- wall and monotonic timestamps;
- state and transitions;
- stop/fault reason;
- age of required sensors and latest action;
- joint position, velocity, effort, and error code;
- torso quaternion and angular velocity;
- complete policy observation;
- raw policy output;
- raw mapped targets, engagement-blended targets and published targets;
- published position/velocity/effort/stiffness/damping;
- inference duration and sequence;
- saturation counters;
- input events;
- model/config/controller identifiers.

Errors must be printed immediately with enough detail to identify the term/joint/index and value.
Logging failure is an evidence problem, not by itself a reason to stop motion.

Do not add a formal software-stop response-time criterion. The controller changes its command state
to damping immediately in the next safety-loop opportunity and may report observed timing.

## 12. Manual success judgment

The software reports evidence; the user decides success.

Useful distinction:

- **Control pipeline works:** observations update, inference is finite/fresh, actions map to intended
  joints, command fields reach HAL, and measured response has the expected direction.
- **Standing works:** under zero command, with feet supporting the robot and harness slack, behavior
  is stable and matches the user's expectation.

No fixed run duration or numeric automatic standing verdict is required.

A failed standing test does not automatically prove deployment is wrong; it may indicate provisional
gains or policy dynamics need adjustment. A wrong mapping, sign, shape, command field, or observation
requires fixing deployment before tuning the policy.

## 13. Deferred work

These are deliberately separate:

- real joint-limit reconciliation;
- effective stiffness/damping system identification;
- HAL/drive PD semantics and command timeout measurement;
- normal motion-policy gain selection;
- nonzero velocity commands;
- motion-tracking hardware adapter commissioning (adapter + placeholder deployment implemented
  2026-09-16: `tracking_adapter.{h,cc}`, `a`+`4` engagement, yaw-aligned motion clock; Stage I
  calibration and motion-end policy remain);
- automatic fall **prediction** (the fact-based tilt watchdog above detects a fallen robot, not a
  fall in progress);
- certified safety or E-stop functionality;
- multi-robot hardware profiles;
- real-time scheduling.

## 14. Simulation wrapper (one controller for sim and deploy)

The simulator runs this same binary through the same `--hardware` path: there is no second
controller to drift out of sync with the deployed one. The simulator's config,
`config/hardware/x2_sim_harness.yaml`, uses the robot schema and adds one optional block that
arms the only two behaviors only a simulator can use:

```yaml
sim:
  release_harness: true          # one-shot release on the first accepted RL inference
  ctrl_file: "/tmp/x2_hook_ctrl" # bandhook shim channel
  settle_s: 1.0                  # pin the motion reference at start_frame for this long
```

- **Release**: written once per process, atomically (temp file + `rename`), and only after the
  tracking reference has been probed and yaw-aligned — the same rule section 8.6 documents. The
  robot config carries no `sim:` block, so both hooks are no-ops there.
- **Settle hold**: after the release the motion clock is pinned on `start_frame` for `settle_s`
  while the reference tables keep refreshing, so the clip does not advance while the released
  robot drops out of the bands. The window is timed by the control loop, not by inference count.
- The robot path is untouched: same manifest fields, same gates, no behavior change.

The merge is validated by these gates: S1
(`--check-config` on both configs), S2 (unit tests + x86 and aarch64 builds), S3 (offline
observation parity against the vendor controller — `analysis/tools/hal_static_stream.py` +
`analysis/tools/compare_obs_parity.py`; reference, state, gyro and orientation terms bit-exact), S4 (the
harness rehearsal in `README.md`). Stage S5 then deleted the vendor controller
(`MotionControlNode` + `predictor/`), which stays recoverable from the
`last-vendor-sim-controller` tag; a bare invocation of the binary now refuses and names both
configs.

## 15. Non-negotiable boundaries

- Run custom policy inference/control on PC2, never PC1.
- Do not modify `/agibot/software`.
- Do not publish custom commands concurrently with native MC.
- Do not call the PS5 button a certified physical E-stop; it is a software stop.
- Keep the physical harness and physical E-stop available.
- Do not automatically enter RL or `Develop_MC`.
- Do not clear a damping latch without controller restart and a fresh session.
