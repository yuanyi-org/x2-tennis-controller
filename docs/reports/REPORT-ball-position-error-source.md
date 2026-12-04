# Ball position error: estimator or frame transformation?

Report date: 2026-11-08 (+08).
Run: `20261108T075430Z`, robot `.234`, release `x2-policy-tennis-20261108-s11-carry-2780c88`.
Commit of the controller under test: `2780c88`.

## 1. Scope

This report answers one question: when the tennis lane runs, the ball appears to move
even though it does not. Is the cause in the estimator, or in the frame
transformation that converts the estimate into the robot frame?

Test conditions make the question answerable. The operator **held the ball still in
the world** during both lanes:

| lane | export | layout | duration |
|---|---|---|---|
| `a` then `3` | `x2_velocity_standing_carry_vel.onnx` | 102 wide, 31 actions | 22.5 s |
| `a` then `t` | `x2_velocity_tennis.onnx` (S11) | 112 wide, 29 actions | 17.6 s |

The ball did not move. Therefore any measured ball motion is an error. The error can
come from three places only:

1. the estimator's output, in the camera frame;
2. the pelvis-to-camera kinematics (joint values, mount constants);
3. the pelvis pose itself, which our world reconstruction takes from the IMU attitude
   and a feet-anchoring assumption.

## 2. What we measured

The estimator publishes the ball in `ken_stereo_left_rectified_optical`. Each sample
was converted with the joints and the attitude of **its own capture instant**.
Artifacts: `~/data/robot234_runs/points_ess_new.csv` (raw samples),
`samples_20261108T075430Z.csv` (48 Hz log), scripts in section 7.

| measure | `a+3` last 5 s | `a+t` full window |
|---|---|---|
| estimator samples | 61 at **12.9 Hz** | 141 at **8.0 Hz** |
| world range x / y / z | **22 / 54 / 31 mm** | **112 / 63 / 43 mm** |
| world std x / y / z | 5.2 / 17.6 / 5.7 mm | 21.5 / 11.6 / 9.0 mm |
| camera-frame std x / y / **depth** | 17.6 / 5.8 / **5.2 mm** | 32.9 / 12.6 / **35.3 mm** |
| camera-frame depth range | 20.6 mm | **207.3 mm** |
| stand-off distance | 0.507 m (0.488-0.529) | 0.564 m (0.471-**0.636**) |
| step between samples (p50) | 4.9 mm | 20.1 mm |
| head rotation in window | 0.0 deg | 8.2 deg |
| pelvis tilt | 7.0 -> 8.4 -> 1.7 deg | 1.7 -> 3.7 -> 1.5 deg |

Two observations follow.

- The fore-aft range in `a+t` is **5 times** the still-ball figure. This is not the
  estimator's noise floor.
- The extra motion is in the **depth** channel. Depth std is 5 mm when the robot is
  still and 35 mm when it swings.
- **Correction (2026-11-08):** an earlier version of this report called the depth
  variation a 1.17 Hz oscillation, from the count of mean crossings. That count
  described noise, not periodicity. The spectrum (section 3b) puts **83 % of the
  fore-aft error variance above 1.4 Hz**. Only about 6 % sits in the racket's band,
  which is a sinusoid of about **12 mm amplitude**. The large range is per-sample
  scatter, not a smooth oscillation.

Geometry and contact, `a+t` window:

| measure | value |
|---|---|
| racket (plate centre) world range | 147 / 228 / 204 mm |
| racket speed (median) | 0.50 m/s |
| ball-to-plate distance | p50 350 mm, min **234 mm**, max 451 mm |
| frames with ball closer than 100 mm | **0 of 847** |
| corr(ball, plate) x / y / z | +0.26 / +0.15 / -0.05 |

The ball never came near the racket. The ball position did not follow the racket.

## 3. Tests on the transformation

Each test asks the same thing: can a correction of the transformation remove the
motion of a ball that did not move?

| hypothesis | test | result |
|---|---|---|
| Wrong camera mount constant | fit 6 parameters (mount xyz + rpy) | `a+t` x range 112.3 -> **108.4 mm**. Fitted offsets 0.40 m and 4.4 deg. Implausible. |
| Wrong joint mapping or sign | fit an extra rotation driven by one joint, separately for waist yaw, waist pitch, head yaw, head pitch | x range 112.3 -> 111.7-113.6 mm. Gain 5 mm at best. |
| Logged quaternion is the chest, not the pelvis | remove the waist from the attitude and rebuild | worse: 157 / 132 / 54 mm |
| Racket occludes the ball | angular separation from the camera | minimum **26.1 deg**; 0 of 141 samples within 10 deg; corr(depth residual, separation) = -0.07 |
| Estimator tracked the racket | corr(ball, plate) | +0.26 / +0.15 / -0.05 |

No geometric correction of the chain removes the motion. The transformation is
therefore not mis-calibrated in a constant way, and it is not fed the wrong joints.

The same chain does reproduce a still ball when the robot is still: 22 mm range,
5 mm std, over 61 samples at 12.9 Hz. That is a **repeatability** figure for one
configuration. It bounds the inconsistency between the transform and the motion the
robot made. It is **not** an accuracy figure for the mount: a constant error that the
transform and the truth share does not appear, and there is no independent ball
position and no independent camera position in these data.

## 3b. Is the error a linear function of the robot's own movement?

If the transformation were fed wrong kinematics, the error would be a smooth function of
the joints. Test: regress the error (world position minus its mean, for a ball that did
not move) on the kinematic signals. Honest metric is leave-one-out R^2 over 141 samples.

| signal | corr with error x | LOO R^2 x / y / z |
|---|---|---|
| head yaw | -0.09 | +0.02 / +0.08 / -0.03 |
| head pitch | -0.08 | (same model) |
| waist yaw | **-0.62** | **+0.34 / +0.01 / +0.23** (yaw+pitch+roll) |
| waist pitch | +0.01 | (same model) |
| waist roll | +0.20 | (same model) |
| camera position (3) | -0.14 .. +0.31 | +0.11 / +0.13 / +0.02 |
| racket position (3) | -0.36 .. -0.24 | +0.34 / -0.04 / +0.21 |
| head + waist + camera (8) | | +0.41 / +0.11 / +0.19 |
| **measured stand-off** | **+0.83** | (not a cause: this IS the measurement) |

Readings:

- **No head-swing relation.** Head yaw and pitch explain 2-8 % of the variance, and a lag
  sweep over +-200 ms does not improve it (best -0.11 at +130 ms).
- **A moderate waist relation, probably not causal.** Waist yaw correlates -0.62 with the
  fore-aft error, and the three waist joints reach LOO R^2 = 0.34. But the waist moves
  only 11.6 deg in this window, the best lag is 0 ms, and the racket position gives the
  same -0.62 at a 40 ms lag. The waist is most likely a proxy for the swing phase, which
  is also when the estimator degrades.
- **The dominant correlate is the measured stand-off**, that is the depth channel itself.

Variance split of the error over frequency:

| axis | 0-0.5 Hz | 0.5-0.9 | 0.9-1.4 (swing) | 1.4-4.0 | 4-30 Hz |
|---|---|---|---|---|---|
| x | 3.5 % | 7.2 % | **5.9 %** | 62.1 % | 21.3 % |
| y | 19.6 % | 10.7 % | 9.7 % | 34.3 % | 25.8 % |
| z | 19.6 % | 2.8 % | 11.1 % | 42.6 % | 23.9 % |

The swing-band component of the fore-aft error is a sinusoid of about 12 mm amplitude,
**151 deg out of phase** with the racket's fore-aft motion: roughly anti-phase with the
racket position, with a velocity part. It is a small part of the 112 mm range.

## 3c. What to add in simulation: the motion-dependent part

The question for training is not "how big is the error" but "which part of it must the
policy see". Split the error by channel, because only one of them follows the motion:

| channel | still (`a+3`, 61 samples) | swinging (`a+t`, 141 samples) | correlation with camera speed |
|---|---|---|---|
| **direction** (image plane) | std **0.67 deg** | std **1.57 deg** | **+0.73** (`+0.71` with view-axis rate, `+0.65` with the ball's image rate) |
| **depth** (stand-off) | std **9.2 mm** | std **23.4 mm** | **-0.09** |

At the measured distances that direction error is **about 6 mm** when the robot is still
and **12-25 mm** when it swings (2.80 deg in the samples above 0.10 m/s camera speed).
So the motion-dependent part is **lateral**, and it grows roughly linearly with camera
speed: of order **15-20 mm per 0.1 m/s** above a static floor of about 6 mm.

The depth error does not follow the camera speed in this data. A delay model
(`e = -delta * dD/dt`) fits `delta = +52 ms` with correlation `+0.15`, and the residual
std does not improve (23.4 -> 23.1 mm). Two confounds remain, and they are why the depth
elevation is not parameterised here: the ball sat farther away in the swinging window
(0.507 -> 0.564 m), and the arm was in the scene.

### Proposal for the simulation term

The trained noise is `BALL_POSITION_NOISE_M = (0.005, 0.005, 0.008)` per axis, applied in
the pelvis frame. This data supports one addition and one open question:

**Implemented in the sim rehearsal on 2026-11-08** (`tools/tennis_shadow`, flag
`--motion-noise-gain` and `--motion-depth-noise-gain`), then sized to the observed
magnitude:

1. **Image plane, scaled by camera speed**: `sigma = gain * speed`, linear through the
   origin so the static floor stays with the plate noise. The first fit used 0.12; a sim
   run with the ball welded showed only about half the robot's error, so both gains are
   now **0.24 m per (m/s)**, which is about 100 mm sigma at the peak camera speed of
   0.42 m/s. This overstates the measured 12-25 mm at that speed and is a deliberate
   magnitude match, not a fitted value.
2. **Depth, same form, separate gain.** The robot's >100 mm fore-aft error is depth in
   the camera frame, and the depth elevation is real (9.2 -> 23.4 mm). Its **driver** is
   still unknown, so this second term matches the magnitude only. It is a placeholder
   that must be replaced once item 1 of section 7 identifies the cause.

### The measurement that would make the model defensible

The two windows differ in ball position as well as in motion, so motion and geometry are
confounded. Fix the ball on a rigid stand and run four 30 s segments - robot still, and
camera speed near 0.05, 0.15 and 0.30 m/s - with the ball at the same image position.
Repeat at three distances (0.4 / 0.8 / 1.2 m). That gives `sigma_lat(v)` and
`sigma_depth(v)` with the position held constant, which is what a simulation term needs.

## 4. Where the depth change can come from

For a still ball, the camera-frame stand-off can change only if the camera moves.
Our kinematics say the camera does move:

| measure | value |
|---|---|
| camera path, world p-p | 97.7 / 81.8 / 10.0 mm |
| camera translation along the view axis | 96.1 mm p-p, 14.3 mm std |
| stand-off change predicted by that motion | 96.1 mm |
| stand-off change measured | **164.9 mm** |
| corr(stand-off, view-axis translation) | **-0.56** |

The sign is correct: the camera moves towards the ball and the stand-off shortens.
The magnitude is not: **69 mm of the measured 165 mm has no kinematic explanation**.

**Do not read 69 mm as a depth residual.** The subtraction compares a measured quantity
(stand-off) with a predicted one (camera translation). The prediction rests on the
feet-anchor assumption, which this record cannot test: the evidence holds no linear
acceleration, no linear velocity and no absolute position. The anchor error is bounded
by the ankle rotation times the contact offset. Ankle pitch was 9.3 / 9.6 deg and ankle
roll 4.2 / 5.3 deg in this window, so the bound is about 7-17 mm per foot, at most
**~20 mm**. The excess is therefore larger than the anchor's own bound. It is still a
model-dependent comparison, not a measurement of the estimator's error.

The assumption-free statements are these: the stand-off std is 28.7 mm where the
kinematics predict 14.3 mm; the correlation between the stand-off and the view-axis
translation is -0.56, with the correct sign; and the same estimator gave 5.2 mm where
the same ball was measured with the robot still.

The reconstructed world position is not constant either: 112 mm fore-aft remains
after the camera motion is removed. Part of that is the same unexplained 69 mm. Part
of it is the reconstruction's own weak point: the pelvis position comes from an
assumed planted-foot anchor. The controller never uses that assumption. It converts
into the **pelvis** frame with joints only.

## 5. Findings

1. **The evidence points to the estimator's depth output, ahead of the frame
   transformation.** A still ball shows 165 mm of stand-off change where the
   kinematics allow 96 mm, and no geometry correction we fitted explains it. The excess
   is mostly per-sample scatter, not a smooth joint-driven motion (section 3b). The tests
   below lower the likelihood of a transform cause; they do not exclude one.
2. **The estimator loses detections while the robot swings.** Accepted samples fall
   from 12.9 Hz to 8.0 Hz. The number of rejected frames is not in this evidence
   record; `diag.txt` holds it on the robot.
3. **The transformation chain repeats to 5 mm when the robot is still.** It cannot be
   repaired by re-fitting a constant (best gain 5 mm of 112). Repeatability is not
   accuracy, and a constant screen cannot see a varying error.
4. **The racket is never on the ball's line of sight in the samples that were
   accepted** (minimum 26 deg between the plate centre and the ball, as seen from the
   camera). That makes racket occlusion unlikely. It does not exclude occlusion: the
   test uses arm centre points, not silhouettes; it uses accepted left-camera samples,
   not the rejected frames and not the right eye. Motion blur, sub-pixel disparity bias
   and a shift of the detection region remain possible causes. This report does not
   separate them.
5. **The ball never reached the racket** in this run: closest approach 234 mm, zero
   frames under 100 mm. The lane swung under a stationary ball.

## 5b. What this evidence does not exclude

- **Arbitrary time-varying timing or kinematics.** A 6-parameter constant mount fit, a
  constant timestamp offset swept over +-120 ms, and an age-proportional delay were
  screened. A per-frame error, a drift, or a jitter that is not a function of the age
  would pass all three screens.
- **Absence of truth.** There is no independent ball position and no independent camera
  position. The ball was held by hand, so the still-ball reference includes hand tremor.
- **Occlusion and rejection.** The angular test uses arm centre points and only the
  samples the estimator accepted. Silhouettes, the right eye and the rejected frames are
  not examined.
- **Inside the estimator.** No disparity, confidence or covariance is logged for this
  run, so nothing here separates disparity noise from a detection-region change.

## 6. Consequence for the controller

The controller's ball input is `(x, y, z, age)` per sample in the pelvis frame, at
about 15 Hz nominally. The measured error is about 5 mm when the robot is still and
about 35 mm depth std (up to 207 mm p-p) when it swings. That is **5-10 times** the
depth noise this work previously attributed to the estimator
(`BALL_POSITION_NOISE_M = (0.005, 0.005, 0.008)`), and it is present exactly when the
policy is moving.

So the error is not removable by any frame conversion. It must be removed, or
tolerated, at the estimator.

## 7. Open items, in the order that closes the question

The order matters. Items 1 to 3 can each invalidate the attribution in section 5.
Do not change the policy or the training noise model before them.

1. **Rigid fixture.** Mount the ball on a stand, robot in DAMPING and then swinging.
   This removes the hand. It gives the pure estimator noise and the pure
   robot-motion term separately, and it is the only test that separates "the ball moved"
   from "the measurement moved".
2. **Raw stereo and estimator diagnostics.** Log disparity, confidence or covariance per
   published sample, and keep `diag.txt` for the same window. Without these, "bad depth"
   stays a hypothesis.
3. **Direct-stereo A/B on the same scene.** Convert the same samples with the left-eye
   extrinsics, with the right eye, and with the pair's nominal baseline, and compare the
   stand-off against a rigid fixture. That tests the extrinsic and the baseline directly
   instead of through a 6-parameter fit.
4. Arm parked away from the ball, three distances (0.4 / 0.8 / 1.2 m), robot still and
   swinging. Depth std against distance shows whether the error is disparity or scale.
5. Re-check the mount constant against the URDF: `kCameraMountXyzM[2] = 0.05` against
   URDF `0.032504` (17.5 mm). This is not the cause found here, but it is a known
   17.5 mm bias in every pelvis-frame conversion.
6. Only after items 1 to 3: decide whether the training noise model must grow to cover
   35 mm depth std at swing time, or whether the estimator must be improved first.

## 8. Reproduction

The analysis scripts live in `tools/ball_analysis/`:

```bash
# geometry windows: a+3 last 5 s against a+t
python3 tools/ball_analysis/ball_windows.py
# camera-frame decomposition and imaging axes
python3 tools/ball_analysis/ball_camframe.py
# depth against time, per 2.5 s bucket
python3 tools/ball_analysis/ball_depth_time.py
# transformation tests: mount fit, joint-driven rotation, chest-attitude variant
python3 tools/ball_analysis/fit_extrinsic.py ; python3 tools/ball_analysis/fit_chain.py
# racket-and-arm line of sight
python3 tools/ball_analysis/occlusion_test.py
# camera translation against measured stand-off
python3 tools/ball_analysis/camera_translation.py
# linear models of the error against the joints, and its spectrum
python3 tools/ball_analysis/ball_vs_motion.py ; python3 tools/ball_analysis/ball_spectrum_lag.py
# channel split (direction against depth) and the motion model
python3 tools/ball_analysis/motion_model.py
```

All scripts re-exec into `/home/agiuser/projects/mjlab/.venv/bin/python`. They read
`~/data/robot234_runs/{samples_20261108T075430Z.csv,points_ess_new.csv}` and the
`x2tennis_suspended` model through `tools/replay_run.py`.

Video with both lanes: `~/data/robot234_runs/plots/replay_20261108T075430Z_standing+tennis.mp4`.
