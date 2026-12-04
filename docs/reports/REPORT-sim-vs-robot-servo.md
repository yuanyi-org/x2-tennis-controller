# Simulator servo against the measured robot servo, 24 joints

Date: 2026-11-09 (+08).
Run: `20261109T073458Z`, robot `agi@172.21.204.234`.
Data: `~/data/robot234_all/20261109T073458Z/` (570 MB `states.csv`, 2.8 MB `commands.csv`).

Status: **software comparison only.** No gain was changed. No configuration was changed. No
controller or policy artefact was touched. The simulator was not modified.

## 1. Question

The tennis policy runs at gains the training simulator could not produce. The simulator's servo has no
friction and no deadband. This report measures how far the two servos differ, joint by joint, and in
which direction.

Answer in three points:

1. The simulator is **under-damped on every joint of the lower body**. Its shape error is 9 % to 46 %
   on the same steps, against 2 % to 8 % for the measured model.
2. **One gain scale cannot reconcile the two.** The inertia implies a gain scale between 0.09 and
   2.89. The value changes from joint to joint.
3. The largest single model mismatch is at the **wrist**, where the simulator's per-group armature
   gives 0.0056 kg m2 and the measurement implies 0.0626 kg m2.

## 2. What was measured

| item | value |
|---|---|
| joints | 24: all legs, all waist, left arm, head. The seven right-arm joints were measured in the earlier run `20261109T033956Z` |
| pose | the carry pose (`joint_default.pose`, 31 joints) from `x2_tennis_hardware.yaml` of release `x2-policy-tennis-20261108-s11-carry-2780c88` |
| amplitudes | -0.5, +0.5, -1, +1, -3, +3, -5, +5, -10, +10 deg |
| hold | 3.0 s out and 3.0 s back, instant target change |
| gains in step mode | the vendor RL table: legs 100-150 / 4-5, waist 40-200 / 4, arm 50 / 3, wrist 20 / 2, head 3.4 / 0.114 and 1 / 0.8 |
| commanded rate | 500 Hz |
| run length | 2571.5 s (42 min 52 s) |
| messages | 1 027 412 state, 1 284 260 command |
| end | `ended: signal`, the operator stopped it after the last block |
| load-bearing flag | `--load-bearing-deg 0`, so the tool assumed an unloaded, hanging robot |

The tool does not record whether the feet were clear of the ground. **Contact state during the leg
steps is unknown.** Section 6 states the consequence.

## 3. Method

### 3.1 Identification of the robot servo

The controller commands a position target with stiffness `kp` and damping `kd`. To first order the
joint obeys

```text
J q'' = kp (u - q) - kd q' - tau
```

`alpha` is a possible gain scale inside the firmware. `alpha` and `J` appear only as `alpha / J`, so
the fit returns `J / alpha`. Two numbers describe the response shape: `omega_n` and `zeta`. The fit
minimises a normalised shape residual over all steps of the joint at once. Each step is
aligned on its own measured 50 % crossing, so no clock offset and no delay enters the shape.

`kd_eff = 2 zeta kp / omega_n`. If the model and the commanded gains are both right, `kd_eff` equals
`kd`. `alpha` cancels in the ratio `kd_eff / kd`, so that ratio is a clean excess-damping estimate.

The ridge is the set of `(zeta, omega_n)` pairs whose residual is within 15 % of the best. A joint is
reported as **narrow** when that set spans less than a factor 1.6 in both parameters. Eleven of the
24 joints are narrow. The other thirteen are reported as **wide**: their fitted pair is not a servo
parameter, and a simulator difference there is not a model error.

### 3.2 The simulator reference

The reference is the training model's servo, not a recording: `mjlab`'s X2 model, the joint-space
inertia `mj_fullM` at the same carry pose, the same `kp` and `kd`, and the same second-order step.
Only the plant differs between the two sides.

Two provenance points:

- `mj_fullM` already contains `dof_armature`. If you add it again, the inertia becomes too large.
- The armature that matters is the per-group value in `X2_ACTUATOR_GROUPS`, because `mjlab` passes
  `cfg.armature` to the actuator. The asset XML carries a 0.03 kg m2 placeholder on every joint.
  Both variants appear in `fit.json`.

### 3.3 Comparison metric

`sim RMS` and `run RMS` in section 4 are the normalised shape residuals of each model against the
**same measured steps**, restricted to `|amplitude| >= 3 deg`. The metric excludes the small steps,
because they sit inside stiction.

## 4. Results

`f_n` is the closed-loop natural frequency, not the bandwidth. `sim RMS` and `run RMS` are percentages.

| joint | class | sim f_n | sim zeta | run f_n | run zeta | sim J | run J/alpha | sim RMS | run RMS |
|---|---|---|---|---|---|---|---|---|---|
| left_hip_pitch | narrow | 1.52 | 0.20 | 2.58 | 0.70 | 1.3145 | 0.4554 | 26.1 | 3.7 |
| left_hip_roll | narrow | 1.40 | 0.18 | 1.79 | 0.46 | 1.2895 | 0.7904 | 23.8 | 7.4 |
| left_hip_yaw | wide | 5.93 | 0.74 | 6.52 | 1.07 | 0.0721 | 0.0596 | 4.2 | 2.3 |
| left_knee | narrow | 3.73 | 0.39 | 5.66 | 0.81 | 0.2732 | 0.1188 | 9.7 | 2.2 |
| left_ankle_pitch | wide | 7.54 | 1.18 | 9.92 | 1.62 | 0.0178 | 0.0103 | 2.1 | 1.8 |
| left_ankle_roll | wide | 9.53 | 1.50 | 5.93 | 1.07 | 0.0111 | 0.0288 | 2.5 | 2.2 |
| right_hip_pitch | narrow | 1.52 | 0.20 | 2.07 | 0.53 | 1.3130 | 0.7061 | 23.7 | 4.8 |
| right_hip_roll | narrow | 1.40 | 0.18 | 1.79 | 0.46 | 1.2880 | 0.7904 | 22.7 | 5.8 |
| right_hip_yaw | wide | 5.93 | 0.75 | 7.05 | 1.23 | 0.0720 | 0.0510 | 6.3 | 4.1 |
| right_knee | narrow | 3.73 | 0.39 | 6.08 | 0.81 | 0.2729 | 0.1028 | 10.1 | 2.5 |
| right_ankle_pitch | wide | 7.53 | 1.18 | 7.22 | 1.23 | 0.0179 | 0.0194 | 2.5 | 2.3 |
| right_ankle_roll | wide | 9.53 | 1.50 | 6.87 | 1.41 | 0.0111 | 0.0215 | 3.8 | 2.8 |
| waist_yaw | narrow | 1.11 | 0.35 | 1.79 | 0.81 | 0.8292 | 0.3162 | 18.9 | 2.4 |
| waist_pitch | wide | 1.76 | 0.11 | 8.55 | 3.26 | 1.6403 | 0.0693 | 46.5 | 5.7 |
| waist_roll | narrow | 1.57 | 0.10 | 1.54 | 0.53 | 2.0513 | 2.1265 | 36.4 | 8.0 |
| left_shoulder_pitch | narrow | 2.15 | 0.40 | 2.34 | 0.70 | 0.2749 | 0.2304 | 11.2 | 3.2 |
| left_shoulder_roll | narrow | 2.18 | 0.41 | 2.58 | 0.61 | 0.2655 | 0.1898 | 9.1 | 2.7 |
| left_shoulder_yaw | wide | 9.32 | 1.76 | 6.87 | 1.62 | 0.0146 | 0.0268 | 4.0 | 3.1 |
| left_elbow | narrow | 4.48 | 0.84 | 3.63 | 0.93 | 0.0631 | 0.0960 | 4.1 | 2.0 |
| left_wrist_yaw | wide | 9.51 | 2.99 | 2.84 | 1.07 | 0.0056 | 0.0626 | 6.2 | 5.8 |
| left_wrist_pitch | wide | 9.29 | 2.92 | 5.38 | 1.87 | 0.0059 | 0.0175 | 2.9 | 2.7 |
| left_wrist_roll | wide | 9.54 | 3.00 | 6.24 | 2.14 | 0.0056 | 0.0130 | 2.7 | 2.5 |
| head_yaw | wide | 4.55 | 0.48 | 35.41 | 7.53 | 0.0042 | 0.0001 | 12.9 | 1.6 |
| head_pitch | wide | 2.30 | 0.46 | 29.04 | 8.66 | 0.0038 | 0.0000 | 15.9 | 3.1 |

Figure: `x2_sim_vs_robot_all_joints.png`. Step overlay example: `x2_step_knee_sim_overlay.png`.

## 5. Findings

### F1. The simulator is under-damped on the lower body

The simulator's damping ratio is 0.10 to 0.41 on the eleven narrow joints. The measured value is 0.46
to 0.81 on the same joints. The knee shows the clearest case: the simulated step overshoots by 30 % to
50 %, and the measured step does not overshoot at all.

Shape error against the same measured steps:

| joint group | simulator | measured model |
|---|---|---|
| hips, narrow | 22.7 % to 26.1 % | 3.7 % to 5.8 % |
| knees | 9.7 % to 10.1 % | 2.2 % to 2.5 % |
| waist_yaw, waist_roll | 18.9 %, 36.4 % | 2.4 %, 8.0 % |
| shoulder pitch and roll | 9.1 % to 11.2 % | 2.7 % to 3.2 % |
| ankles | 2.1 % to 3.8 % | 1.8 % to 2.8 % |

The ankles are the exception. The simulator describes them well.

### F2. One gain scale cannot reconcile the two servos

If a single firmware scale `alpha` explained the inertia difference, `alpha` would be the same on every
joint. It is not:

| joint | sim J | run J/alpha | alpha implied | kd_eff / kd |
|---|---|---|---|---|
| left_hip_pitch | 1.3145 | 0.4554 | 2.89 | 2.08 |
| left_knee | 0.2732 | 0.1188 | 2.30 | 1.36 |
| left_ankle_pitch | 0.0178 | 0.0103 | 1.73 | 1.04 |
| waist_yaw | 0.8292 | 0.3162 | 2.62 | 1.44 |
| waist_roll | 2.0513 | 2.1265 | 0.96 | 5.48 |
| left_shoulder_pitch | 0.2749 | 0.2304 | 1.19 | 1.59 |
| left_elbow | 0.0631 | 0.0960 | 0.66 | 1.36 |
| left_wrist_yaw | 0.0056 | 0.0626 | 0.09 | 1.19 |

The range is 0.09 to 2.89. Therefore the difference is in the plant model, in friction, or in both. It
is not one gain scale.

The comparison reproduces across sessions. The left shoulder pitch measures 2.34 Hz, zeta 0.70,
`J/alpha` 0.2304 and `kd_eff / kd` 1.59. The earlier run measured the **right** shoulder pitch at
2.34 Hz, 0.70, 0.2304 and 1.59. Both hip rolls measure 1.79 Hz, 0.46, 2.05.

### F3. The wrist armature is the largest single model mismatch

The simulator takes `J` from `mj_fullM` and replaces the XML's 0.03 kg m2 placeholder with the group
value. On the PFP-41 wrist the group armature is 8.09e-4 kg m2, so the simulated inertia is
**0.0056** kg m2. The measurement implies **0.0626** kg m2, which is 11 times larger.

Keep the 0.03 placeholder instead, and the simulated value becomes about 0.035 kg m2. That is 1.8
times the measured value.

The wrist ridges are wide, so this is **weak evidence**. It is still the only explanation that is not
an order of magnitude away. It points to a per-group armature that is too small at the wrist. It does
not exclude a different plant difference.

### F4. The retuned waist is where the two disagree most

`waist_pitch` and `waist_roll` run at `kp 200 / kd 4`. The simulator places them at zeta 0.11 and
0.10, which is deeply under-damped. The robot measures 3.26 and 0.53, with 5.5 and 6.1 times the
commanded damping.

`waist_yaw` at `kp 40 / kd 4` is consistent at 1.44. So a new waist retune must change `kd`, not
`kp`.

## 6. What this does not show

- **The two inertia columns are not the same quantity.** The simulator's `J` is a free-base reduced
  inertia. The robot was harnessed, and the run declared no load bearing. A difference in `J` is
  therefore not automatically a model error. The `f_n`, `zeta` and shape columns are the primary
  evidence.
- **The contact state of the legs is unknown.** If the feet were on the floor during the leg steps,
  the fitted leg inertia and damping include contact. The tool recorded `load_bearing_deg 0`, which
  states the assumption, not the physical fact.
- **The simulated servo has no friction and no deadband.** This predicts exactly the direction
  observed in F1. It does not measure the friction.
- **Thirteen joints are wide-ridge.** Their rows are not servo parameters.
- **`alpha` and `J` are not separable** from step data alone. F2 bounds a single scale; it does not
  measure one.
- **The head joints are not identified.** `kp` 3.4 and 1 produce a degenerate overdamped corner:
  29-35 Hz, zeta 7.5-8.7, `J/alpha` near zero. Do not read those rows as a fast servo.
- **No friction, no torque measurement.** The record contains `effort`, but its origin is unresolved.
- **One pose, one session.** No payload change, no repeated block for the same joint.

## 7. A defect found and fixed during this work

The first 24-joint fit produced shape errors of 370 % to 7720 % and identical values on eight joints.
The cause was in the analysis tool, not in the data.

`find_offset` searched a fixed 5 s to 10 s window for a clock offset between `commands.csv` and the
state rows. That is right for the earlier run, whose state rows carry only `t_mono` and whose offset is
7.425 s. This run's state rows also carry `t_rel`, stamped by the same process clock as
`commands.csv`. The offset is therefore zero, and 0 s lies outside the window. The best correlation
inside the window was **0.05**, so the fit used a window shifted by about 7 s for every joint. The
symptom was a reported travel of about -0.1 times the command, which reads as a dead joint.

The search over −2 s to +20 s peaks at +0.17 s with a correlation of 0.994. This is not a clock offset or an identified servo lag. The [2026-11-21 recorder review, §4.4](REPORT-joint-step-162-20261121.md) shows the callback delay signature in this run. Use zero clock offset for `t_rel`. Align each step on its own 50% crossing for shape only.

The fix passes `search=None` when the clock column is `t_rel`. The old search remains for `t_mono`
runs. `tools/plot_joint_steps.py` needed the same rule, because it recovered the offset again for its
panels.

The earlier run reproduces exactly after the change: 2.34 Hz, zeta 0.70, `J/alpha` 0.2304, shape
residual 0.0211. Two tests now guard the rule. One builds a synthetic `t_rel` run and requires offset
zero, the correct frequency, and a travel above 0.8 times the command. The other requires the old
5 s to 10 s window to return a correlation below 0.5 on the same fixture.

## 8. Reproduction

```bash
# 1. fit all 24 joints (about 9 min; the ridge integration dominates)
python3 tools/joint_step_fit.py ~/data/robot234_all/20261109T073458Z \
  --joints <the 24 joints of meta.json> --json ~/data/robot234_all/20261109T073458Z/fit.json

# 2. add or refresh the simulator block; seconds, no refit
python3 tools/joint_step_fit.py ~/data/robot234_all/20261109T073458Z --sim-only

# 3. per-step figures, with the simulator curve
python3 tools/plot_joint_steps.py ~/data/robot234_all/20261109T073458Z

# 4. the comparison figure and table
python3 ~/data/robot234_all/20261109T073458Z/sim_vs_robot.py
```

The simulator block needs the `mjlab` environment, because it imports `mujoco` and
`x2_constants`. The fit itself needs `numpy` only.

## 9. Artefacts

| path | content |
|---|---|
| `~/data/robot234_all/20261109T073458Z/fit.json` | 24 joints: shape fit, ridge, per-step windows, `sim` block, `sim_provenance` |
| `~/data/robot234_all/20261109T073458Z/fit_report.txt` | the printed fit report |
| `~/data/robot234_all/20261109T073458Z/steps/*.png` | 24 figures, one panel per step, simulator overlaid |
| `~/data/robot234_all/20261109T073458Z/sim_vs_robot_summary.png` | the three-panel comparison |
| `docs/reports/x2_sim_vs_robot_all_joints.png` | copy of the comparison figure |
| `docs/reports/x2_step_knee_sim_overlay.png` | copy of the knee step figure |
| `tools/joint_step_fit.py` | fit, ridge, clock rule, `--sim-only` |
| `tools/plot_joint_steps.py` | per-step figures with the simulator curve |

Run-tied evidence stays in `~/data/`, per the repository rule.

## 10. Next actions

1. Repeat the leg blocks with the feet **confirmed** clear of the ground, or state the contact state in
   the record. F1 and F2 depend on it.
2. Measure the friction deadband per joint, to separate F1's excess damping from a missing friction
   term.
3. Give the wrist a defined armature contract before the next training run, because the two variants
   differ by 6 times on that joint.
4. A gain sweep on the robot remains the highest-value hardware run. This report does not authorise
   it.
