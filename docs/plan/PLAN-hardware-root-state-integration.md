# Plan: hardware root state into the controller (2026-10-11)

Goal: on a real-robot launch, the controller takes root **position and velocity**
from the new estimator node, the launcher owns that node's lifetime, and the D5
diffusion lane can use the state on hardware.

Status: software implementation accepted by the parent on 2026-10-12 13:29 (+08).
Stages A–C exist in the current checkout. Sensor-age and readiness-expiry gaps are closed.
The controller constructs the complete 135-value state with C++ body kinematics.
Hardware guidance uses the measured relative-height origin; simulation alignment remains unchanged.
Validation: 19/19 focused x86 suites, standalone replay and watchdog, aarch64 build, and six arm64 launch checks pass.
D5 package support exists and passes helper/mock tests. No full release or deployment occurs.
Physical behavior, relative-height drift, and integrated hardware guidance remain unmeasured.
A rare preparation failure-latch race remains a documented P2 limitation.
See `../../orchestration/2026-10-12/ROOT-STATE-INTEGRATION-ACCEPTANCE-20261012.md` for scope and evidence.
Earlier source diagrams below describe the original seam; the implementation record owns current details.
No raw-UWB speed gate or filter tuning change. `uwb_fusion` remains out of scope.

## 1. What the integration has to satisfy

| Requirement | Source |
| --- | --- |
| The controller subscribes to the estimator's topic for position and velocity | operator request |
| The launcher starts the estimator before the controller | operator request |
| Ctrl+C stops the controller **and** the estimator, with no orphan | operator request |
| The D5 lane keeps its frozen 135-state contract and does not invent values | existing D5 contract |
| Nothing is enabled on hardware without an explicit declaration | existing refusal at `policy_loader.cc:386` |

## 2. The seam, as it exists today

The D5 lane reads a measured world state and hands it to the owner runtime:

```cpp
// src/diffusion_controller_lane.cc
x2::d5::SimWorldSnapshot snapshot;
impl.reader.ReadLatest(&snapshot);                       // sim: snapshot file channel
...
impl.owner.Step(snapshot.state, ToConditioning(...), identity);   // line 924
impl.owner.Warmup(snapshot.state, ...);                  // line 860
impl.owner.PrepareStep(snapshot.state, ...);             // line 923
```

`SimWorldSnapshot` carries one `WorldState` plus `sample_id`, `capture_time_us`,
`source_frame`, `trial_generation` and `model_identity`
(`diffusion_sim_provider.h:38-55`). `WorldState` is root position, root
quaternion, root linear velocity, root angular velocity, 20 body origins and 20
body velocities (`diffusion_types.h:108-120`). The runtime keeps the measured
history as 9 rows, row 8 being the current row
(`diffusion_types.h:35-38,121`).

So the seam to replace is **one call**: `ReadLatest(&snapshot)`. Everything
downstream — the packing, the history ring, the guidance alignment, the receipts
— is unchanged if the hardware provider returns the same struct with honest
provenance.

Two facts make this cheaper than it looks:

- `nav_msgs` is already a declared dependency of the controller package and of
  both build lanes, and it is not used anywhere yet. So adding an
  `nav_msgs::msg::Odometry` subscription needs no build or cross-lane change.
- The controller already subscribes to both IMUs and to the four joint-state
  arrays (`hardware_runtime.h:745-750`), so the IMU and joint data the assembly
  needs are already inside the process.

## 3. Design

### 3.1 Split the work in two layers

**Layer 1, process lifetime: the launcher.** A release's `bin/launch.sh` is rendered
by `package.sh:250` from `cross-aarch64/templates/launch.hardware.sh` (the inert
`templates/launch.sh` is only for build/smoke bundles). It currently ends with
`exec "$BIN" ...` at line 105 (`--observe-only`) and line 112 (`--hardware`).
`exec` replaces the shell, so the launcher cannot trap a signal. Change it to:

1. For `--observe-only` and `--hardware` only: start the estimator as a child
   (`python3 bin/root_state_kf_node.py ... > logdir/estimator.log 2>&1 &`),
   record its pid, and wait up to a bounded time for its output topic to have a
   publisher. If it never appears, print the reason and continue, because the
   controller's own gate is what refuses an unusable state.
2. Run the controller as a child, in the same process group, and `wait` for it.
3. `trap INT TERM EXIT`: send SIGINT to the estimator, wait up to 3 s, then
   SIGKILL, then exit with the controller's status.

`--check-config` and `--list-policies` must start no estimator at all.
`--check-config` and `--list-policies` keep `exec`. SIGKILL of the launcher
cannot be trapped and would leave the child; the estimator's own consumer
watchdog covers that case, and `X2_SKIP_ROOT_STATE_ESTIMATOR=1` allows a launch
without the node.

**Layer 2, data: a hardware state provider in the controller.** New files
`include/x2_rl_deploy_controller/hardware_state_provider.h` and
`src/hardware_state_provider.cc`, with this interface:

```cpp
struct HardwareStateReadConfig {
  std::string root_state_topic;          // /x2_root_state/odometry
  MonotonicTimeUs max_age_us;            // reject a state older than this
  bool require_estimator_ready;          // use the estimator's diagnostics flag
};

class HardwareStateProvider {
  bool ReadLatest(WorldState* state, ObservationIdentity* identity,
                  std::string* reason) const;
};
```

`ReadLatest` returns false with a reason, and never substitutes zeros, a
reference pose, or a stale value. It reuses the discipline the sim reader
already applies: age limit, monotonic identity, no future skew, finiteness.

The assembly per control tick:

| State field | Source |
| --- | --- |
| root position `x`, `y` | estimator topic |
| root position `z` | propagated from the torso IMU; no absolute source exists |
| root orientation | yaw from the estimator, roll and pitch from the torso IMU attitude |
| root linear velocity | estimator topic |
| root angular velocity | torso IMU gyro |
| 20 body origins | forward kinematics from the measured joint states |
| 20 body velocities | the same forward kinematics plus the measured joint velocities |

The body rows need forward kinematics, which the controller does not have today:
`x2_kinematics.cc` computes only the torso orientation from the pelvis IMU and
the waist angles. The plan therefore adds a generated kinematic table for the 20
tracked bodies, produced once from the X2 model
(`mjlab/src/mjlab/asset_zoo/robots/agibot_x2/xmls/x2_ultra.xml`) into a header or
a small data file shipped in the source tree, with the generation script kept in
the repo. FK then walks the pelvis-to-body chain with the measured joint angles.

Why FK in C++ and not in the Python node:

- The D5 token contract is defined over `WorldState`; building it in place avoids
  a second serialisation of the same contract and a second place to get it wrong.
- The controller already holds the joint and IMU data, so the Python node stays
  what it is: position and velocity only, as requested.
- No new message type and no new transport are needed.

### 3.2 Configuration and the hardware gate

Add to the hardware configs a declared provider, mirroring the existing
`sim:` block (`config/hardware/x2_sim_diffusion.yaml:75-90`):

```yaml
hardware:
  root_state:
    topic: /x2_root_state/odometry
    diagnostics_topic: /x2_root_state/diagnostics
    max_age_ms: 100
    require_ready: true
```

`policy_loader.cc:386-391` and `:507-510` currently refuse the diffusion family
unless `sim.diffusion.snapshot_path` is set. Change the test from "is there a
simulation snapshot" to "is there a declared state source", so a hardware launch
with `hardware.root_state` is accepted and a launch with neither is refused with
the same clear error. The simulation path keeps working unchanged. The
declaration gate itself is Stage C; a declared block must not by itself enable
anything on hardware.

`HardwareRootState` must not invent the `position.z` height: the estimator
publishes `position.z = 0` by contract (`root_state_kf_node.py:216`), and the
provider propagates its own relative height state instead.

### 3.2.1 The odometry contract (already published by the node)

| Field | Meaning |
| --- | --- |
| `pose.pose.position.x`, `.y` | root position, estimator frame, metres |
| `pose.pose.position.z` | always 0.0; not a height |
| `pose.pose.orientation` | yaw only, from the estimator's yaw plus the frame offset |
| `twist.twist.linear.x`, `.y` | root velocity, m/s |
| `twist.twist.angular.z` | yaw rate, rad/s |
| `pose.covariance`, `twist.covariance` | filled; unestimated channels carry 1e6 |
| `header.stamp` | the newest IMU sample, not the node's publish time |
| diagnostics JSON | `ready`, `psi_deg`, `psi_sigma_deg`, `sigma_v`, `consumers`, counts |

### 3.3.1 A new prerequisite: the estimator can jump

**Status correction, 2026-10-12 (+08):** the operator confirms actual robot motion
in the raw UWB displacements. The text below records the earlier proposal, not an
approved rejection rule. Large differences between 1 Hz raw measurements do not
establish an outlier. Direct update traces must establish the cause of discontinuous
filter corrections. No speed gate or filter change exists. See the status record above.

Level 2 measured that the estimator's output contains isolated metre-scale steps
between two consecutive samples: 7.29 m in the offline filter, 2.42 m in the
deployed node, three steps above 0.5 m in one 103 s capture, all inside the motion
phase. The cause is the escape branch reopening the normalised-innovation gate; an
accepted update with NIS up to 342 then moves the state. See
`orchestration/2026-10-11/LEVEL2-ROOT-STATE-PACKAGING-20261011.md`.

A 2.4 m step is about 27 times the largest 0.02 s position difference in the
training data, so it cannot enter a history token unnoticed. The 100 ms staleness
limit does not help, because the sample is fresh.

The provider therefore needs one more named rejection: a sample whose implied
speed exceeds a bound. Options to bound the event, and their open decision, are in
section 6 of the Level 2 record. Whichever option is chosen, Stage B must add the
check and Stage C must decide the engagement behaviour when it fires.

### 3.4 Safety behaviour

| Event | Behaviour |
| --- | --- |
| Estimator topic absent at launch | the diffusion lane refuses to engage; the standing/legacy paths still run |
| Estimator state older than `max_age_ms` (100 ms) during a D5 engagement | leave the D5 lane and return to standing, and log the reason |
| Estimator process dies during an engagement | the same path as staleness; the launcher also reports the child's exit |
| `require_ready` set and the estimator reports `ready: false` | neither the guided `a+8` path nor the unguided `a+7` path engages |
| Non-finite or duplicate state | rejected, with a reason, exactly as the sim reader does |

## 4. Stages

**Stage A — lifetime plus subscription (the operator's ask).**
Launcher child management and traps; the provider subscribes and validates; the
controller exposes the root pose and velocity to the runtime and to the evidence
log. No D5 engagement yet. Deliverable: a hardware launch where the state is
visible, timestamped, and logged at 50 Hz, and Ctrl+C leaves nothing running.

**Stage B — the measured-state assembly.**
The generated kinematic table and the validated numpy reference already exist
(`tools/x2_kinematics/`, validated against MuJoCo to 1e-15). Stage B adds the C++
port of the table walk, the 20 body rows, the identity/provenance, the
`ObservationIdentity` mapping from the estimator stamp, and the implied-speed
rejection from section 3.3.1. Deliverable: the provider produces a complete
`WorldState` per tick, verified against the model.

**Stage C — enablement.**
The declared-source gate, the engagement and staleness gates, and the fallback to
standing. Deliverable: the D5 lane may run on hardware behind an explicit
declaration. This stage touches safety behaviour and needs its own authorization.

## 5. Tests

| Test | Where | What it proves |
| --- | --- | --- |
| FK against MuJoCo | workstation, `mjlab` model | the 20 body origins match the model for many joint configurations, target agreement 1e-3 m |
| Provider unit test | C++, no ROS | assembly, age rejection, monotonic identity, finiteness, no substitution |
| Launcher trap test | host or container | the estimator starts as a child, Ctrl+C stops both, no orphan, `--check-config` starts neither |
| Replay test | container | the controller runs against a replayed capture with the estimator, as the node test already does |
| Robot rehearsal | robot, authorized | `--observe-only` with the estimator, state logged, no command issued |

## 6. Risks

| Risk | Mitigation |
| --- | --- |
| The 20 body rows are derived, not measured, so a model error reaches the tokens | validate FK against MuJoCo, and keep the model file under version control with its generation script |
| Using the estimate as if it were ground truth | keep the provenance fields honest, and let the provider refuse rather than fill |
| Height has no absolute source | propagate only relative height over the 0.16 s history horizon; state the limitation |
| A Python node in the loop weakens the controller's liveness guarantees | bounded age, refuse-and-fall-back behaviour, and the launcher reports the child's exit |
| SIGKILL of the launcher leaves the estimator | the node stops 10 s after its consumer disappears (implemented and tested, section 8) |
| The estimator is not reproducible under real-time replay in the fast-motion window | measured, section 8; the D5 decision to use it must not assume repeatability there |

## 7. Decisions (2026-10-11, operator)

1. Forward kinematics live in C++, with a table generated from the X2 model.
2. Roll and pitch come from the torso IMU attitude; height is relative and comes
   from the IMU. The estimator keeps its planar task.
3. The staleness limit is 100 ms.
4. On staleness or a dead estimator during an engagement, the controller returns
   to standing.
5. `require_ready` gates both the guided `a+8` path and the unguided `a+7` path.
6. The estimator node stops 10 s after it loses its consumer.

## 8. Estimator changes already made and tested (2026-10-11)

The consumer watchdog is implemented in
`analysis/root_state_estimator/root_state_kf_node.py` and tested in the container
by `run_watchdog_test.sh` (9 of 9 checks pass):

| Limit | Value | Why |
| --- | --- |
| `--no-subscriber-timeout` | 10 s | the operator's rule, applied after a consumer has been seen and then lost |
| `--no-subscriber-grace` | 300 s | before any consumer exists, the controller is still loading its models; a 10 s limit here would kill the node during a normal start |

The diagnostics JSON now carries `consumers`. A limit of 0 disables the
watchdog.

One measurement is worth recording, because it bounds how the D5 lane may use
the state. Replaying the same capture through the node gives a run-to-run spread
in the fast-motion window (20-34 s) against the offline filter: 0.63 m, 0.70 m
and 2.02 m of maximum position difference in three runs, with identical message
counts, identical `psi` and identical bias. The node is timing-sensitive there,
and that window's gate is not reproducible. The changes above do not touch the
filter; the spread exists in the archived baseline too.
