# X2 joint steps on `.162`: the recorder delay and the measured response shapes

Independent offline review, 2026-11-21 (+08). Run `20261121T063049Z`. **Follow-up, 2026-11-23 (+08):** §7 gives new suspended-robot measurements from an independent bag recorder. The November 21 delay estimate stays withdrawn.

**Withdraw the 110–120 ms value as hardware dead time.** The recorder timed the state callback, not the measurement. A local test reproduced 98 ms of delay at the limb topics and 148 ms at the head topic, with no actuator. A change in reader depth alone removed most of that delay. The old files do not identify command-to-motion latency on the robot. Do not subtract 100 ms to obtain a corrected value. Do not put this delay into the simulator.

**Follow-up, 2026-11-24 (+08):** the all-joint sweep is reported separately in
[`REPORT-joint-latency-162-20261124.md`](REPORT-joint-latency-162-20261124.md). It reproduces the
knee and waist-yaw numbers in §7 and adds the other 29 joints.

A separate correction concerns shape. **Neither knee showed a sustained late oscillation of the size seen in tennis. The hip rolls did overshoot and reverse.** The earlier all-joint monotonicity claim was wrong.

## 1. Test condition

The operator stepped one position target at a time. Each joint used local proportional-derivative (PD) control. No tennis policy commanded the steps. The other joints held the carry pose. This was not a test of the loaded tennis loop.

| Item | Evidence |
|---|---|
| Robot and recorder | `.162`, AimDK `v0.0.0-g14fe2e8`; [`tools/joint_step_test.py`](../../tools/joint_step_test.py), SHA-256 `158d6f6112222e63713128880bd703826118050e13470eb22898fa915a437e6e` |
| Configuration | `x2_tennis_mocap_hardware_162_jointlock_spaced.yaml`; `--rate-hz 500`, `--load-bearing-deg 0` |
| Coverage | 31 joints, 305 outward steps. Nominal ladder: ±0.5, ±1, ±3, ±5, ±10°; 3 s out, 3 s back. Not every joint used every amplitude. |
| Boundary condition | Carry pose, no ball. The flag assumes no load from the floor. The recorder did not measure foot contact. |
| Gains | Use `commands.csv`, `phase=to`, for the tested joint. Examples: knee 150/5; hip roll 100/4; hip pitch 120/5. `meta.json:step_gains` contains gains from the last command, not a record of the step gains. |

## 2. What the clocks measure

`publish()` stamps a command before it builds and sends all four group messages. `steps.csv:t_to` in the `.162` run comes **after** those publish calls. Neither event records arrival at the motor. The step planner changes its target without a programmed ramp in the `to` phase.

`on_state()` reads the node clock at callback entry. It writes this as `t_mono` and subtracts the run origin for `t_rel`. Despite the name, `t_mono` is not a separate steady clock. Rows before the origin have `t_rel=0`. The recorder omitted `header.stamp`, `header.meas_stamp`, `header.sequence`, and middleware receipt time. A late callback therefore looks like late joint motion.

## 3. What the shape data support

The table uses position travel from the pre-step median. Settled travel is the median from 2.60 to 2.91 s after the planner event. Overshoot is excess peak travel divided by settled travel, not by commanded travel.

| `.162` joint | Target change | Settled travel | Peak travel | Overshoot |
|---|---:|---:|---:|---:|
| Right knee | +10° | 9.657° | 9.668° | 0.11% |
| Left knee | +10° | 9.558° | 9.580° | 0.23% |
| Right hip pitch | +10° | 8.569° | 9.536° | 11.28% |
| Right hip roll | +10° | 8.306° | 10.712° | **28.97%** |

![Two sampled step responses, each aligned at its own half-travel point](x2_step_162_shape_review.png)

The right hip roll reversed to −0.256 rad/s after its peak. Across the 12 leg joints, 21 of 72 steps at ±3°, ±5° or ±10° exceeded 5% overshoot. The left hip roll reached 29.65% at −10°. These observations disprove “every joint settles monotonically.” A single transient does not identify a mode frequency or damping ratio.

Across all 20 knee steps, the largest peak-to-peak position range in the 1.9–2.9 s window was **0.0110°**. A sustained 5.9 Hz knee oscillation with 4.8° amplitude, as reported in tennis, would be visible in those windows. This does not exclude a mode under floor load, during impact, in another posture, or with policy feedback.

A constant time shift preserves sampled shape and settled travel. Sample loss and variable delay need not preserve peaks, rise times, or short reversals. The nominal per-joint sample interval here was 10 ms. The report does not exclude motion between samples.

## 4. Why the apparent dead time belongs to the instrument

### 4.1 A source-rate check independent of the step recorder

The control is from the **same robot, an earlier run**, `20261121T033229Z`. File: `~/data/robot162_runs/20261121T033229Z/events_20261121T033229Z.jsonl`, SHA-256 `78afa2b73b6ca75533b550c1e22ef42f1c994ff3ef22eebab75aeab04fb9af7e`.

Select `event == "receive_diagnostics"`. Read the `arm[...]`, `head[...]`, `leg[...]` and `waist[...]` blocks in `detail`. `cb` counts callback entries; `done` counts completed updates. One startup snapshot has `stamp=no-sample`. The other 242 have `stamp=ok`. Rates below use the first and last valid `cb` counters and **240.274824 s** between snapshot `now_us` values.

| Group | `cb`, first → last | Callbacks/s | `sdelta_us`, p50/p95/max (µs) | `age_us`, p50/p95/max (µs) |
|---|---:|---:|---:|---:|
| Arm | 251 → 120496 | 500.448 | 2000 / 2064 / 2080 | 1362 / 2256 / 2690 |
| Head | 169 → 80418 | 333.988 | 3000 / 3065 / 3082 | 1699 / 3142 / 3684 |
| Leg | 251 → 120497 | 500.452 | 2000 / 2064 / 2080 | 1279 / 2190 / 2316 |
| Waist | 251 → 120496 | 500.448 | 2000 / 2064 / 2080 | 1335 / 2223 / 2468 |

Percentiles use empirical nearest rank. `sdelta_us` is the difference between the last two valid source stamps. **Spacing is not age.**
`age_us` is the source-clock time at the snapshot minus the latest committed `header.stamp`. Only five snapshots fall between tennis engagement and operator stop. Their largest joint `age_us` was 2622 µs. The diagnostics sample at about 1 Hz. They do not give maxima over all messages or ages at every policy observation. The header does not establish the time of encoder capture.

The separate `samples_20261121T033229Z.csv:sensor_age_us` measures time since a controller callback, with millisecond resolution. Of 2500 rows, 2498 were valid: p50/p95/max 2/3/4 ms. This field alone cannot establish transport latency. `action_age_us` measures time since creation of the latest accepted inference result (p50/p95 about 10/19 ms). It is not a command-to-motion interval. Do not add it as a fixed delay. See [`receive_diagnostics.cc`](../../x2_controller/x2_rl_deploy_controller/src/receive_diagnostics.cc), [`hardware_io.cc`](../../x2_controller/x2_rl_deploy_controller/src/hardware_io.cc), and [`hardware_evidence.cc`](../../x2_controller/x2_rl_deploy_controller/src/hardware_evidence.cc).

### 4.2 Four callbacks in five command cycles

Each subscription uses `KEEP_LAST`, depth 50, `BEST_EFFORT`. The main loop calls `spin_once(timeout_sec=0.0)` **once**, after it publishes four groups. The second such call in the file is in the shutdown tail. One call can dispatch at most one callback. In Humble, a ready-set scan can yield the four subscriptions in turn. With zero timeout, the call that resumes the exhausted scan can return without a state callback.

| Step run | Rows per group | Span to last `t_rel` | Callback rate per group | State callbacks / command cycles |
|---|---:|---:|---:|---:|
| `.162` `20261121T063049Z` | 227749 each | 2294.238 s | 99.270 Hz | 910996 / 1138739 = **0.800004** |
| `.234` `20261109T073458Z` | 256853 each | 2574.496 s | 99.768 Hz | 1027412 / 1284260 = **0.800003** |

On `.162`, all 910995 adjacent callback pairs follow arm → head → leg → waist → arm. The median gap from waist to arm is 4.387 ms; the other three are 1.620–2.053 ms. This is a service schedule, not four simultaneous measurements. `meta.json:cmd_msgs` counts **cycles**, not individual group publications. State rows accumulate in memory; CSV serialization occurs after shutdown, not in the 500 Hz loop.

A count of 99.3 Hz alone cannot distinguish a 100 Hz publisher from a slow reader. The controller counters, different head rate and exact callback order favor a slow reader. If the earlier source rates persisted, the step recorder missed about **80%** of limb/waist samples and **70%** of head samples. The run did not log sequence gaps or queue occupancy. A full history throughout the run is an inference, not an observation.

### 4.3 A depth-only control, with no plant

For a full history of 50 regular samples, the oldest spans **49** source intervals to the newest. Its age also includes the phase since the newest arrival. That predicts about **98–100 ms at 500 Hz**, or **147–150 ms at 333⅓ Hz**, before other work. Depth is a capacity. An empty reader does not incur this delay.

A fresh ROS 2 Humble container ran with `--network none` and private IPC. A separate process sent timestamp tokens on four private topics. The reader used one zero-timeout `spin_once` per 2 ms tick. The messages carried no robot commands. The only configured difference between the trials was reader depth. The table uses send-to-callback age on one monotonic clock; it omits the first 100 tokens per group.

| Group | Source period | Median age, depth 50 | Median age, depth 1 |
|---|---:|---:|---:|
| Arm | 2 ms | 98.19 ms | 2.11 ms |
| Head | 3 ms | 148.12 ms | 1.98 ms |
| Leg | 2 ms | 98.11 ms | 1.97 ms |
| Waist | 2 ms | 98.10 ms | 1.95 ms |

Cyclone DDS delivered **99.7–100.2 callbacks/s per group at both depths**. Lower depth removed the backlog, not the sampling limit. This demonstrates the mechanism in software. The two historical step runs lack the stamps needed to assign an exact delay to each component.

The earlier `.162` analysis reported a 117 ms median threshold crossing in a subset of steps. Its all-joint first-order fits used a different endpoint, a 10 ms fit grid and selected amplitudes of at least 3°. The head fits gave 170–180 ms; the head 10% crossings were 188–192 ms. The extra head lag matches the direction predicted for a slower topic. The ratio is **not** proof, and the residual is not a measurement of head servo delay. All ten large head steps had a pre-step position range above the 0.014° detection threshold. Do not describe these fits as first motion on every joint at every amplitude.

### 4.4 Cross-check against `.234` using actual planner events

The `.234` [shape study](REPORT-sim-vs-robot-servo.md) aligned each step on its own 50% crossing. Its rebuilt `steps.csv:t_to` instead uses the first `to` row in a nominal 20 Hz command log. It falls **0.5–51.3 ms late** versus the planner event (median 26.7 ms). On `.162`, the original post-publish `t_to` falls 0.749–2.784 ms after the event (median 0.857 ms).

For a like-for-like comparison, use `events.csv` in both runs. Match each outward amplitude event to its joint and step index. Use the median of the 300 ms before the event as baseline. Require three consecutive post-event samples over 0.014° in the commanded direction. Take the first of the three. Exclude baselines with range ≥0.014° and travel below 40% of the command.

| Both knees, ±3°, ±5°, ±10° | Accepted | Planner event → recorded crossing, p10 / median / p90 |
|---|---:|---:|
| `.162` | 12/12 | 111.00 / **116.11** / 119.09 ms |
| `.234` | 12/12 | 109.16 / **116.98** / 119.00 ms |

The **recorder signature repeats**, both in throughput and apparent onset. This is not a second independent measurement of actuator latency. Alignment at 50% protects the old shape comparison against a constant offset. It does not recover delay or restore lost samples.

## 5. Simulator comparison: shape only

The vendor MuJoCo reference used the same nominal gains and carry pose. `sim_step.py` resets the base pose and velocity after each integration step. This approximates a fixed base; it is not a matched crane or contact model. The reported 2–5 ms simulation threshold crossings have no matched hardware crossing in this November 21 run. The newer measurements in §7 use different amplitudes and thresholds.

| Positive step | Rise to 90% from own detected onset, hardware / sim | Overshoot relative to own settled travel, hardware / sim | Hardware travel |
|---|---:|---:|---:|
| Right knee +10° | 80 / 73 ms | 0.1 / 2.8% | 9.66° |
| Left knee +10° | 80 / 73 ms | 0.2 / 2.4% | 9.56° |
| Right hip pitch +10° | 130 / 148 ms | 11.3 / 24.3% | 8.57° |
| Right hip pitch +3° | 170 / 148 ms | 2.1 / 21.5% | 2.56° |

These are the original `table.py` shape comparisons. The simulation overshot more in these windows. The hardware travel deficit at the right hip pitch was 1.43° at +10°. Neither result identifies critical damping across the robot. The earlier static-effort comparison depends on the HAL scale, sign and support condition. It cannot locate a command edge or identify motor latency.

## 6. Consequence for the 5.9 Hz tennis oscillation: **withdrawn**

The old argument put the recorder interval into `f = 1/(2 T_d)`. That interval is not the loop delay. The formula gives the phase contribution of a pure delay, not an oscillation criterion for the full loop.
**This test explains neither the tennis oscillation nor the effect of a change in `kd`.**

## 7. Test status and new suspended-robot evidence

1. **Software control — complete.** The depth-only test in §4.3 isolates reader delay without robot access.
2. **Optional recorder diagnostic, not a prerequisite for the bag result below.** This would test the old reader on the same messages. It remains untested on hardware and requires operator approval. Use a separate listener with no command publisher or state migration. The current tool exits before it subscribes unless the operator supplies `--publish`. Do not use that flag for a passive check. Run the old four-subscription service pattern beside a continuously serviced, shallow reader on the same host. Log callback-entry monotonic and ROS times, topic, `header.stamp`, `header.meas_stamp`, and `header.sequence`. Check nonzero values, monotonicity, gaps and clock alignment. `stamp` and `meas_stamp` are distinct fields; neither is automatically an encoder timestamp. Compare callback times for the **same messages** on the two readers. This cancels a fixed publisher clock offset. Expect roughly 100 ms extra at the limbs and 150 ms at the head only on the slow reader. If both readers see old headers, investigate the upstream path instead. A rate-only listener is insufficient.
3. **Motion question answered for suspended steps. Do not repeat the proposed test for this purpose.** In [run `step_delay_20261123T214538`](../../../../data/robot162_step_delay_20261123/REPORT.md), `.162` received position steps without the tennis policy. The independent bag recorder captured leg and waist state at 500 Hz and command at 393 Hz.

I recomputed these medians from `cmd_{leg,waist}.csv` and `state_{leg,waist}.csv`. Time starts at the changed command header stamp. It ends at the first of three consecutive state samples beyond the signed threshold. The knee medians use two outward and two return edges per amplitude. For waist yaw, keep only edges with a pre-step position range below 0.02°. The half-step threshold is half of the **commanded** displacement, not half of the final measured travel.

| Step magnitude | Right knee: 0.05° / half step | Waist yaw: 0.2° / half step | Accepted edges: knee / yaw |
|---|---:|---:|---:|
| 3° | 13.2 / 47.3 ms | 54.8 / 218.8 ms | 4 / 3 |
| 5° | 11.7 / 45.9 ms | 35.9 / 188.9 ms | 4 / 2 |
| 8° | 10.3 / 43.8 ms | 23.7 / 156.7 ms | 4 / 2 |

The absolute thresholds differ by joint. Do not divide those crossing times to estimate a speed ratio. With all four waist edges, the half-step medians were 233.2, 181.8 and 156.7 ms.

The leg and waist state measurement stamps were zero. A 2 ms publication interval does not bound encoder capture age. Median receipt minus header time was 0.25 ms for leg state and 0.67 ms for leg commands. These are recorder timing checks, not motor timings. Right-knee pre-step ranges were at most 0.011°. Some waist return baselines spanned 0.110°, above the smallest threshold. Report **observed crossings**, not the exact instant of first motion.

The commanded gains were 150/5 at the knees and 40/4 at waist yaw. The test did not vary gains within a joint. It did not separate gain effects from load, inertia or friction. Neither the first crossing nor the half-step time measures pure transport delay. In particular, the knee half-step time does **not** establish 95° of phase lag at 5.9 Hz. The frequency response under tennis load remains unknown. The all-joint follow-up, with the gain set verified on every edge, is in [`REPORT-joint-latency-162-20261124.md`](REPORT-joint-latency-162-20261124.md).

Before future use, service the reader separately from the command loop or give it a strict time budget. An unbounded drain can starve publication. Protect shared state between threads. Use a small keep-last depth for latest-state reads. Log source age and dropped sequences as well as callback age: the current `measured_pose()` freshness test can accept old data as fresh. Log actual per-group edge times and gains. The recorder uses **commanded** displacement for `overshoot_pct`. The shape table uses **settled** displacement. For right hip roll +10°, the two definitions give 7.12% and 28.97%. The old scripts also search for an unsigned threshold crossing inside the baseline; that can select pre-step noise. The 0.014° threshold is not a universal encoder quantum: the +10° knee traces contain 0.01098° increments.

## 8. Reproduction and status

- Raw steps: `~/data/robot162_joint_step/20261121T063049Z/` and `~/data/robot234_all/20261109T073458Z/`. No raw files changed.
- Original analysis: `~/data/robot162_joint_step/analysis/{table,sim_step,delay_all_joints}.py`. The previous timing figures are withdrawn.
- Review directory: `~/data/robot162_joint_step/analysis/recorder_review/`. `controller_diag.py` and `step_clock_audit.py` reproduce §§3–4. Their `.txt` outputs and per-step `*_review.csv` files are adjacent. `plot_shape.py` produces the shape figure.
- Run `qos_control.py` with the local image `x2-humble:latest`, `--network none --ipc private`, `ROS_DOMAIN_ID=91`, and `ROS_LOCALHOST_ONLY=1`. Source `/opt/ros/humble/setup.bash` inside the container. Full output: `qos_control.txt`.
- Offline review only. No robot connection, motion, controller change, recorder deployment, model change or gain change.
