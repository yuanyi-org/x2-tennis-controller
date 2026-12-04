# Motion-capture body frame against the robot pelvis frame, from ten tape placements

> **Superseded for the body-to-pelvis transform** by the floor-plane fit of 2026-11-10 (session
> `floor6d_20261110T115206`, 8 hand-posed holds). That fit changes the rotation by 7.395 deg (yaw
> 7.325 deg, pitch 0.970 deg) and the translation by 47.9 mm, and the operator adopted it in `x2_tennis_mocap_hardware.yaml`. The value
> in service is therefore:
>
> ```text
> rpy (deg), R = Rz*Ry*Rx : [-9.463005, 4.868461, 104.660342]
> translation            : [0.038219, 0.001777, 0.023853] m
> label                  : fit_unvalidated (no held-out posture; translation 10-25 mm)
> ```
>
> This report stays as the record of the tape measurement. Do not use its yaw as a prior, and do not
> tune the new fit toward its 6.49 mm rms.

Run: `~/mocap_log/calib_20261109/p01 ... p10` on `.234`, 2026-11-09 18:2x (+08).
Tools: `tools/mocap_logger.py --tape` (recorded), `tools/mocap_calibrate.py` (fitted).
Local copies: `~/data/mocap_probe/mocap_log/calib_20261109/`, result
`~/data/mocap_probe/calib_20261109.json`.

## Method

The operator placed the ball at ten positions and tape-measured the distance from the left camera
lens to the ball centre. Each placement records the mocap rigid body `robot-234`, the mocap ball
`Tennis_10MK`, all 31 joint angles, the torso IMU and the tape value. The robot did not move
between placements, so each tape distance is a sphere centred on the ball with the camera on its
surface, and the camera position in the mocap volume is where the ten spheres meet. A common range
bias is fitted as a fourth parameter. The camera position in the pelvis frame comes from the
controller's own kinematic table (`x2_body_table_generated.h`, chain
`pelvis -> waist_yaw -> waist_pitch -> torso -> head_yaw -> head_pitch -> mount`), so the resulting
pelvis frame is the frame the tennis policy uses.

## Session quality

| quantity | value |
|---|---|
| placements | 10, all with both bodies tracked in 100 % of frames |
| robot body motion between placements | 0.9 / 0.6 / 0.1 mm, quaternion p-p <= 0.0013 |
| ball travel across placements | 912 / 688 / 266 mm |
| tape range | 0.550 - 1.057 m |
| camera in the pelvis frame across placements | p-p 0.11 / 0.16 / 0.05 mm |
| head / waist joint travel within a placement | 0.06 deg / 0.000 deg |

## Result

Convention-free, determined by the data alone: the camera position in the **rigid-body** frame

    [-0.026, -0.155, 0.579] m    (|0.600| m; 596 mm along gravity, 64 mm across it)

Trilateration, with the range bias held at the physically expected lens-to-optical-centre offset:

| quantity | value |
|---|---|
| camera in the mocap world | `[1.3509, 5.4157, 1.3077]` m |
| standard error of the camera | 5.2 / 6.2 / 8.8 mm (condition 14.2) |
| common range bias | **-16.2 mm** (a surface instead of a centre reading would be about +33 mm) |
| residual rms / max over the ten placements | **5.80 / 10.01 mm** |

The mounting rotation is measured in two degrees of freedom only: the marker body's vertical is
**10.62 deg** away from the pelvis vertical (gravity from the torso IMU, `|accel| 9.808 m/s2`,
pelvis level to 0.5 deg).

With the minimal-misalignment prior (the marker set is assumed mounted without extra yaw), and the
controller's own camera mount:

| quantity | value |
|---|---|
| mounting rotation, rpy | **-9.48, +4.81, -0.49 deg** (the last is the prior, not a measurement) |
| body origin in the pelvis frame | `[42.2, 109.9, 3.3]` mm, `|117.8|` mm |
| pelvis origin in the mocap world | `[1.2623, 5.4109, 0.7084]` m |

## What is not determined, and why more tape readings cannot fix it

The robot was static, so the ten placements determine exactly **one** 3-vector: the camera in the
body frame. The split of that vector into "marker offset" and "rotated camera vector" needs the
mounting rotation, and gravity fixes only two of its three degrees of freedom. The third, rotation
about the vertical, needs a **bearing** measurement -- a direction from the robot to something the
mocap also sees. Ten more tape distances add no bearing information: with the robot still, every
placement satisfies `c_i - p_body = R_body (t + R u)` for the same unknown vector.

Consequence, measured by sweeping that unseen yaw:

| unseen mounting yaw | pelvis position spread in the mocap world |
|---|---|
| +-10 deg | 2.2 / 30.8 / 0.0 mm |
| +-20 deg | 7.0 / 60.6 / 0.0 mm |
| +-30 deg | 14.3 / 88.7 / 0.0 mm |

The lever is small because the camera sits almost directly above the body origin. The **height** of
the pelvis is immune to this ambiguity (0.000 mm over the sweep); the horizontal position is not.

## Uncertainty budget, pelvis origin in the world

| source | size | note |
|---|---|---|
| camera trilateration | 5-9 mm | with the range bias held |
| range bias, if left free | up to 22 mm | trades against the camera's distance |
| camera mount candidate | 25-33 mm | three documented values exist; see below |
| unseen mounting yaw | 1.5 mm/deg | 10 deg gives ~15 mm, 30 deg gives ~44 mm |

Against the target of 10 mm and 1 deg: the **height is within target**; the **horizontal position is
not**, at 2-3 cm, and the largest single term is the camera mount ambiguity, not the tape.

Three camera mounts exist in the code and only one can be right: the controller's own
`(0.067995, 0.029784, 0.05)`, the vendor URDF `(0.066348, -0.002750, 0.05)` (the pair centre, not
the left camera) and the vendor training value `(0.05058, 0.03013, 0.032504)`. They move the answer
by 0.1, 32.5 and 24.7 mm respectively. The tape measured the left lens, so the first is the
consistent choice; the 25 mm spread is the residual risk.

## The second tape reference point

![the tape reference point](x2_tape_reference_point.png)

Left: the calibration pose with the sim racket connector hidden. Right: face-on along the wrist roll
axis, red = the tape reference point.

**Which face is the inner one is a measurement, not a naming choice.** At the calibration pose the
roll axis points back toward the body: `(wrist - torso) . axis = -220 mm`, and the `+34.93 mm` face
is 15 mm closer to the shoulder and 9 mm closer to the elbow than the `-35.43 mm` face. So:

| face | local point in `right_wrist_pitch_link` | position in the pelvis frame | looks like |
|---|---|---|---|
| **inner** (toward the torso) | `(+0.03493, 0, 0)` m | `[327.3, -351.6, 445.8]` mm | pocket with two bosses |
| **outer** (away from the torso) | `(-0.03543, 0, 0)` m | `[298.6, -415.8, 445.4]` mm | circle of twelve small holes |

The two faces are 70.4 mm apart. The second tape is taken to the **inner** face, which is the side
the operator can reach; `--tape2-ref flange_inner` (the default) selects it, `flange_outer` the other.
Both points are on the roll axis: y = z = 0 in the pitch link frame, and each face's geometric centre
sits within 0.6 mm of that axis.

## Result of the second session (two tapes, 2026-11-09 20:1x +08)

Run `~/mocap_log/calib_flange`, ten placements, second tape taken from the wrist end. Data are
clean: robot still to 0.1 mm per placement, arm static across the session (joint means within
0.24 deg), ball swept 421 / 405 / 230 mm.

**The mounting yaw is measured now: +97.9 deg.** The mounting rotation is not a small correction:
the Motive body frame comes from the marker constellation, so its axes are unrelated to the robot's.

| quantity | value |
|---|---|
| rotation body to pelvis, rpy | **-9.39, +3.90, +97.34 deg** |
| translation, body origin in the pelvis frame | **[9.1, -28.9, 1.3] mm** (|30| mm) |
| pelvis origin in the mocap world | **[1.2892, 5.5629, 0.7106] m** |
| second-tape residual | **6.49 mm rms, 13.66 mm max** |
| first-tape residual | 11.14 mm rms, 25.16 mm max |
| camera standard error | 16 / 17 / 31 mm |
| leave one out, body origin | 15.7 / 43.2 / 39.6 mm spread |

Independent support for the yaw: with it measured, the marker body's origin lands **30 mm** from the
pelvis origin, which is where markers bolted to the pelvis belong. Every yaw guessed in the first
session put it at 120-170 mm. The first session could not measure this, so its pelvis position was
wrong by roughly the yaw error times the 0.6 m camera lever; that result is superseded.

### The tape-2 reference is not a face the model names

Sliding the reference along the roll axis (the operator taped to the wrist end, where the real robot
carries a grey adapter bracket that the sim does not model):

| offset from the inner face | from the wrist's outer face | yaw | tape-2 residual |
|---|---|---|---|
| 0 mm (inner face) | 70.4 mm | +109.0 deg | 17.01 mm |
| -35 mm (roll joint centre) | 35.4 mm | +104.6 deg | 11.78 mm |
| -70.4 mm (outer face) | 0.0 mm | +100.2 deg | 7.38 mm |
| -80 mm | -9.6 mm | +99.0 deg | 6.73 mm |
| **-90 mm** | **-19.6 mm** | **+97.8 deg** | **6.49 mm** |
| -110 mm | -39.6 mm | +95.6 deg | 7.45 mm |

The minimum sits about **20 mm outboard of the wrist's own outer face**, i.e. on the adapter bracket.
The offset and the yaw are coupled: **10 mm of offset moves the yaw by 1.5 deg**, and 1 deg of yaw
moves the pelvis position by 2.8 mm. So an offset error of 20 mm is 3 deg of yaw and 8 mm of
position. The bracket's thickness is the one input that would remove this coupling.

### The mocap floor is not the robot's floor

At the calibration pose the model places the pelvis 0.671 m above the foot sole, while the mocap
returns **0.711 m** to the pelvis origin. The 39 mm difference is the blue mat the robot stands on:
the mocap's z = 0 plane is about 39 mm below that surface. Absolute heights carry this offset; the
ball-versus-robot geometry, which is what the tennis task uses, does not.

## What would close the remaining gaps

1. **Run the camera ball estimate** (`/x2/tennis/ball_camera`, ESS stack) during the same ten
   placements. The ball's *direction* in the camera frame is a bearing, which fixes the unseen
   mounting yaw, and the camera's own range cross-checks the mount and the tape. One session would
   turn the horizontal 2-3 cm into a few mm.
2. **State the robot's heading** in the mocap volume to about 1 deg instead. Cheaper, needs no
   software, but it is a manual statement rather than a measurement.

The second tape is now supported: record with `--tape2 <dist_m> --tape2-ref plate` (the logger stores
it in `meta.json`), and the fitter solves the mounting yaw from it, reporting both sets of residuals.
The yaw solver is tested against a synthetic session with a known 17 deg yaw, which it recovers
exactly, and against a deliberately degenerate geometry where the yaw is invisible and the tool
correctly cannot separate it.

## Reproduce

    python3 tools/mocap_calibrate.py <session dir> --bias -16.2 --json out.json
    python3 tools/mocap_calibrate.py --yaw-deg 10        # sensitivity to the unseen yaw
    pytest tools/tests/test_mocap_calibrate.py           # 11 tests, including the transpose and yaw-order traps

Feeding the mocap ball into an evaluation needs the **camera in the body frame** and the tilt, which
are measured, and the mounting yaw, which is not.
