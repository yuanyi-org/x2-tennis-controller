# X2 joint latency on `.162`: all 31 joints, 3 degrees, suspended

2026-11-24 (+08). Runs `step_delay_20261123T214538` (3 joints) and `jointstep_20261123T223713`
(all joints). Offline analysis only: no robot command, no controller change, no gain change in
this session.

**Waist pitch (8.8 ms) and waist roll (9.7 ms) are the two fastest joints. Waist yaw is 31.7 ms,
3.5 times slower, and the only clear outlier. The knees are 13.2–13.8 ms. The racket (right) arm
spans 7.9–16.8 ms by joint.** Every value is a publish-to-observed-crossing time on a suspended
robot with the policy absent. These numbers do **not** measure transport delay, firmware dead
time, or phase under load.

## 1. What one number means

| Item | Definition |
|---|---|
| Start | `header.stamp` of the command message that carries the new target: the **publish** stamp of the step tool |
| End | `header.stamp` of the first state message whose position leaves the pre-step baseline by the level, with **three-sample persistence** |
| Baseline | median position over the 300 ms before the edge |
| `0.05` / `0.2` | departure level in degrees from that baseline |
| `t50` | the same rule at half the **commanded** jump, in this run 1.5 deg |
| Statistic | median of the two edges of that joint: one +3 deg, one −3 deg |

The two endpoints are **different publisher nodes**. `meas_stamp` is zero on every state message
in both bags, so the end is a state *publish* stamp, not the instant the encoder was read. Read
§7 before using any of these values as a delay.

## 2. Test condition

| Item | Value |
|---|---|
| Robot | `.162` |
| Runs | `step_delay_20261123T214538` (21:45, 3 joints, 3/5/8 deg twice each) and `jointstep_20261123T223713` (22:37, 31 joints, 3 deg once each way) |
| This table | the second run: 324.8 s, 1 117 463 messages, 627 MB |
| Stimulus | instantaneous `JointCommandArray` position target on `/aima/hal/joint/<group>/command`, no interpolation |
| Sequence | ramp to the carry pose at 3.42 s; one joint at a time from 25.3 to 312.0 s, +3 deg then −3 deg 2.0 s later, about 9.4 s per joint; release at 317.4 s |
| Rates | state 499–500 Hz at the limb topics, 333 Hz at the head; command 405 Hz; command publish to receipt p50 0.5–1.1 ms |
| Boundary condition | robot **suspended**, carry pose, no ball, no floor contact, no tennis controller running |
| Gains | sent in the command message, not taken from the policy (§3) |

The handover expected two amplitudes (3 and 5 deg). The bag holds **one**: every sweep edge is
exactly ±3.000 deg. The table is a 3 deg table.

## 3. Gains in force at every edge

The tool alternates the commanded gain set between a test set around each joint's step and a
different hold set between tests. Every sweep edge was checked against the message that carries it:
all 31 joints have one constant set during their two edges. That set is:

| Group | kp / kd |
|---|---|
| hip pitch | 120 / 5 |
| hip roll, hip yaw | 100 / 4 |
| knee | 150 / 5 |
| ankle pitch, ankle roll | 40 / 2 |
| waist yaw | 40 / 4 |
| waist pitch, waist roll | 200 / 4 |
| shoulder pitch/roll/yaw, elbow | 50 / 3 |
| wrist yaw/pitch/roll | 20 / 2 |
| head yaw | 3.4 / 0.114 |
| head pitch | 0.8 / 0.051 |

**Racket-arm caveat.** The step tool sends **kd 3.0** to the four right-arm joints. The flown
`lowcarry20-r11-s17` ONNX declares the measured damping 4.74 / 4.78 / 4.38 / 3.90 for right
shoulder pitch, roll, yaw and elbow, and the controller applies those. So the arm row here is the
kd-3.0 arm, not the arm the robot flies.

## 4. Result, all 31 joints (ms)

| joint | 0.05 | 0.2 | +3: 0.05 / 0.2 | −3: 0.05 / 0.2 | flag |
| --- | ---: | ---: | --- | --- | --- |
| `left_hip_pitch_joint` | 14.3 | 24.3 | 15.2 / 25.2 | 13.4 / 23.4 |  |
| `left_hip_roll_joint` | 19.6 | 34.7 | 17.6 / 31.6 | 21.7 / 37.8 | dirty |
| `left_hip_yaw_joint` | 17.3 | 21.3 | 17.1 / 21.0 | 17.5 / 21.5 |  |
| `left_knee_joint` | 13.2 | 18.2 | 11.8 / 15.8 | 14.6 / 20.6 |  |
| `left_ankle_pitch_joint` | 20.7 | 24.7 | 21.0 / 23.0 | 20.4 / 26.4 |  |
| `left_ankle_roll_joint` | 17.7 | 20.7 | 17.1 / 19.1 | 18.3 / 22.3 |  |
| `right_hip_pitch_joint` | 15.4 | 26.4 | 15.3 / 25.3 | 15.4 / 27.5 |  |
| `right_hip_roll_joint` | 21.7 | 34.7 | 19.7 / 33.7 | 23.7 / 35.7 |  |
| `right_hip_yaw_joint` | 16.9 | 19.9 | 16.8 / 18.8 | 16.9 / 20.9 |  |
| `right_knee_joint` | 13.8 | 18.9 | 13.6 / 17.7 | 14.1 / 20.1 |  |
| `right_ankle_pitch_joint` | 15.4 | 20.5 | 16.5 / 20.6 | 14.4 / 20.4 |  |
| `right_ankle_roll_joint` | 14.2 | 17.2 | 11.1 / 13.1 | 17.3 / 21.3 |  |
| `waist_yaw_joint` | **31.7** | **55.8** | 30.4 / 54.5 | 33.1 / 57.1 | dirty |
| `waist_pitch_joint` | **8.8** | **12.8** | 8.2 / 12.1 | 9.4 / 13.4 |  |
| `waist_roll_joint` | 9.7 | 19.7 | 9.0 / 19.0 | 10.4 / 20.4 |  |
| `left_shoulder_pitch_joint` | 15.1 | 27.1 | 13.6 / 27.7 | 16.5 / 26.5 |  |
| `left_shoulder_roll_joint` | 21.3 | 37.4 | 20.5 / 36.5 | 22.2 / 38.2 |  |
| `left_shoulder_yaw_joint` | 12.6 | 16.6 | 12.4 / 14.4 | 12.8 / 18.9 |  |
| `left_elbow_joint` | 13.8 | 17.9 | 11.8 / 15.8 | 15.9 / 19.9 |  |
| `left_wrist_yaw_joint` | 28.6 | 40.6 | 14.1 / 18.2 | 43.0 / 63.1 |  |
| `left_wrist_pitch_joint` | 21.2 | 25.2 | 21.7 / 25.7 | 20.7 / 24.7 | dirty |
| `left_wrist_roll_joint` | 13.4 | 17.4 | 10.3 / 12.3 | 16.5 / 22.5 | dirty |
| `right_shoulder_pitch_joint` | 16.8 | 29.8 | 17.8 / 29.8 | 15.8 / 29.8 |  |
| `right_shoulder_roll_joint` | 16.2 | 29.2 | 15.9 / 27.9 | 16.5 / 30.5 |  |
| `right_shoulder_yaw_joint` | 10.8 | 16.8 | 10.3 / 16.2 | 11.4 / 17.3 |  |
| `right_elbow_joint` | 10.6 | 16.6 | 11.0 / 16.9 | 10.3 / 16.2 |  |
| `right_wrist_yaw_joint` | 16.4 | 34.4 | 13.4 / 27.4 | 19.4 / 41.4 | dirty |
| `right_wrist_pitch_joint` | 7.9 | 21.9 | 7.8 / 9.9 | 8.0 / 34.0 | dirty |
| `right_wrist_roll_joint` | 9.1 | 12.2 | 9.6 / 11.6 | 8.7 / 12.8 | dirty |
| `head_yaw_joint` | 18.5 | 24.5 | 17.0 / 19.9 | 19.9 / 29.0 | dirty |
| `head_pitch_joint` | 22.6 | 36.1 | 24.1 / 39.1 | 21.1 / 33.1 | dirty |

Group medians, clean joints only: leg 15.4 / 20.7, waist 9.2 / 16.2, arm 15.1 / 27.1. The head
has no clean joint (20.6 / 30.3 over both).

## 5. Waist, knees and the racket arm

**Waist.** Pitch and roll are the two fastest joints in the body at 0.05 deg. Yaw is the outlier:
31.7 / 55.8, and its `t50` moves between 185 and 478 ms with direction. The earlier 3-joint run
gives 28.9 / 54.8 at 3 deg, so the 0.05 and 0.2 values reproduce and the `t50` value does not. Do
not quote waist-yaw `t50`.

**Knees.** Left 13.2 / 18.2, right 13.8 / 18.9. The pair agrees to 0.6 ms, which repeats the
earlier "within 1 ms" result. The knee is also the fastest leg joint.

**Racket arm.** Shoulder yaw 10.8, elbow 10.6, wrist roll 9.1, wrist pitch 7.9 at 0.05 deg;
shoulder pitch 16.8 and shoulder roll 16.2. At 0.2 deg the picture changes: shoulder pitch and
roll are near 30 ms, and wrist pitch is 9.9 up against 34.0 down. So the arm is not uniformly
fast, and its slowest clean joint is the shoulder.

**Amplitude matters.** At the knee, 8 deg crossed 0.05 deg at 10.3 ms and 3 deg at 13.2 ms. A
larger step crosses a fixed absolute threshold sooner. Do not compare a 3 deg time with an 8 deg
time as the same quantity.

## 6. Spread, exclusions, and one defect

- **62 edges used** of 104 detected. The 42 excluded edges belong to the multi-joint move to the
  carry pose and the move back. The first pass scored them as steps: 28 of 31 joints then had 3
  or 4 edges instead of 2, the median changed for 18 joints, by up to 27 % at 0.05 deg (left hip
  pitch 18.1 to 14.3) and 55 % at 0.2 deg (right wrist pitch 34.0 to 21.9), and the right wrist
  yaw used an 85 deg ramp edge. The analyser now drops an edge that shares its publish stamp with
  two or more other joints. Use `--keep-ramps` to reproduce the old behaviour.
- **Direction split** is the only spread estimate: 0.5–4 ms for most joints, 10–15 ms at ankle
  roll, wrist yaw and wrist pitch, 294 ms on waist-yaw `t50`.
- **Nine joints are flagged `dirty`** (pre-step baseline span > 0.02 deg): both hip rolls, waist
  yaw, all six wrists, both head joints. Their 0.05 deg column sits inside their own baseline
  motion, so quote the 0.2 deg value. The wrists oscillate at about 4 Hz with 0.2–0.3 deg
  amplitude before their own step.
- The earlier run's waist yaw was dirty for the same reason: 1.5 s of settle is shorter than its
  own settling time (pre-step span 0.110 deg).

**Validation against the 3-joint run.** Right knee 13.2 / 18.2 / 47 before, 13.8 / 18.9 / 46.8
now. Left knee matches right within 0.6 ms. The two runs are one dataset, not two.

## 7. What these numbers cannot identify

**Transport delay: no.**

1. `meas_stamp` is zero, so the encoder capture instant is unknown, and the two endpoints are
   publish stamps of different nodes.
2. The crossing time contains the servo's own ramp to the threshold. At 3 deg the joint needs
   8–32 ms to travel 0.05 deg, so loop dynamics dominate any transport term.
3. Sampling 2.0 ms and command 2.5 ms put a ±2 ms floor on an 8–32 ms quantity.
4. A pure delay is direction-independent and amplitude-flat. These values are neither: knee
   11.8 up against 14.6 down, waist-yaw `t50` 185 against 478, and the knee is faster at 8 deg
   than at 3 deg.
5. The 0.05 deg level is inside the baseline motion for nine joints.

**Loaded-loop phase: no.**

- A step gives a rise time, not a frequency response. There is no sinusoid and no phase estimate.
- Nothing loaded was in the loop: no ball, no contact, no policy, no controller cycle. The
  commands came from the step tool, not from the policy, so the 50 Hz tick and the command
  pipeline were bypassed.
- These numbers therefore cannot explain the 5.9 Hz ring, and `t50` must not be converted into a
  phase lag.

What the table supports is narrower: a per-joint, unloaded, 3 deg rise time, publish-to-publish,
comparable across joints of this body and reproducible against the earlier 3-joint run.

## 8. Reproduction

- `tools/robot162/extract_joint_step_local.py <bag dir> <out dir>` reads the MCAP with `rosbags`
  and writes `{leg,waist,arm,head}_{state,cmd}.csv` plus `joints_*.json`. No ROS and no robot.
- `python tools/robot162/analyse_all_joints.py <extract dir> --directions` prints the table.
  `--keep-ramps` scores the pose ramp as well, for comparison with the old behaviour.
- Bags: `~/data/robot162_jointstep_all_20261123/jointstep_20261123T223713/bag` (local) and
  `~/xyfff/records/jointstep_20261123T223713/` (on `.162`). The 3-joint bag is
  `~/xyfff/records/step_delay_20261123T214538/`, analysed in
  `~/data/robot162_step_delay_20261123/`.
- Extraction and result: `~/data/robot162_jointstep_all_20261123/extract_local/`. The per-joint
  summary is `step3_all_joints.csv` (`joint, group, amp_deg, n_edges, l005_ms, l02_ms, t50_ms,
  dirty`), and `REPORT-all-joint-step-20261124.md` is the analysis note.
- CSV columns: `recv_ns, stamp_ns, meas_ns, seq, p0..pN`, positions in rad. `meas_ns` is zero
  throughout. `recv_ns` is the rosbag2 receipt time.

## 9. Limits

- Two edges per joint, one cell per joint. The direction split is not a confidence interval.
- One amplitude, 3 deg, one posture, robot suspended, no contact, no ball, no controller.
- Gains are the tool's test set. The right arm ran at kd 3.0, not the flown measured damping.
- The gains toggle between the test set and a hold set between joints. Only the test set matters
  here, and every edge was verified against it.
- No phase, no delay model, and no statement about the loaded tennis loop.
