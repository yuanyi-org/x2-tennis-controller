# Handover: fitting the mocap body frame to the robot pelvis frame

Written 2026-11-09 23:5x (+08). This document hands the pelvis calibration to a new session.
The session that wrote it continues the controller work.
Nothing here authorises robot motion, a config change, or a controller trial.

**Read the measurement plan first.** It is authoritative:
[`../plan/PLAN-mocap-pelvis-multipose-floor-fit.md`](../plan/PLAN-mocap-pelvis-multipose-floor-fit.md).
Where this handover and that plan disagree, the plan wins.

## 0. Update, 2026-11-10: a fit exists and the operator adopted it

A floor-plane fit over 8 hand-posed holds was delivered on 2026-11-10 by another session (robot
session `floor6d_20261110T115206`, record
`~/data/mocap_probe/floor6d_20261110T115206/floor6d_20261110T115206+0800/analysis/fit_unvalidated.json`).
The operator directed that it replace the tape transform, and it is now in
`config/hardware/x2_tennis_mocap_hardware.yaml`:

| quantity | value |
|---|---|
| rpy (deg), `R = Rz*Ry*Rx` | `[-9.463005, 4.868461, 104.660342]` |
| body origin in pelvis (m) | `[0.038219, 0.001777, 0.023853]` |
| change against the tape fit | rotation 7.395 deg (yaw 97.34 to 104.66), translation 47.9 mm |
| its own quality | normal rms 0.263 deg, plane offset rms 4.49 mm, rank 3, condition 5.19, rotation reproduced to 0.31 deg |
| its label | `fit_unvalidated`: no held-out posture, translation uncertain by 10-25 mm |

Consequences for this handover:

- The rotation is now better constrained than the tape fit, whose yaw carried about 3 deg from an
  unknown 20 mm bracket thickness. The translation is worse constrained. Both statements hold at once.
- Sections 2 and 5 describe the tape state. Read them as history. The value in service is the table
  above.
- The work in section 8 has not been done. It is now more urgent, not less: the adopted number needs
  exactly the held-out validation that Phase 0 to 4 describes. A defect there changes a value that a
  controller already reads.
- Do not re-collect what the 8 holds already cover. Add the held-out postures (plan section 6) to the
  existing record if the raw data is still on the robot.

## 1. Background: why this calibration exists

The tennis controller can take its ball estimate from OptiTrack instead of the head stereo.
The mocap gives the ball position in the capture world frame. The policy needs it in the **pelvis
frame**, because that is the frame the 112-wide tennis observation is built in.

So one constant rigid transform is needed, from the mocap rigid body `robot-234` (frame B) to the
pelvis (frame P):

```text
p_P = R * R_B^T * (p_world - p_body) + t
```

`R` and `t` are the unknowns. The transform is already measured and shipped, but its provenance has
weak links, and a plan run showed that an error of this kind is easy to mistake for bad policy
behaviour:

- In a rendered engagement the ball appeared about 12 cm below the modelled racket face.
  The suspicion was a wrong frame transform.
- Two of my own analyses reported the ball "up to 72 mm below the floor" and later
  "336 mm above the floor". Both were wrong. Both assumed the **pelvis z axis is vertical**.
  The pelvis was pitched 8.7 deg over its own feet and the ball was 2.3 m away, so that assumption
  alone creates about 0.3 m of error. The lesson is in section 6 and must not be repeated.
- A direct measurement with the ball resting on the floor, compared against the **sole plane from
  the encoders**, gave **+27.0 mm** at a 2.32 m lever arm. The transform's own rotation residual
  (0.7 deg) allows 36 mm at that lever, so the result is "consistent", not "verified".

The remaining weakness is not the vertical alignment. It is the **yaw** and the **horizontal
position**, which the original fit obtained from a second tape on the wrist roll flange, with an
assumed bracket offset of about 20 mm and a fitted axial offset of -90 mm.

The operator's decision for this work: **no more tape measurements**, and the robot **may move**.

## 2. What is already measured, and what to keep

Current transform, from ten tape placements (`~/data/mocap_probe/calib_flange.json`):

| quantity | value |
|---|---|
| rpy (deg), convention `R = Rz·Ry·Rx` | `[-9.389553319976487, 3.897787736418677, 97.335440038706]` |
| rotation matrix rows | `[-0.127382784255, -0.977111267724, -0.170373697393]` / `[0.989521493039, -0.136966852638, 0.045686935679]` / `[-0.067976768744, -0.162768706348, 0.984319819543]` |
| body origin in pelvis (m) | `[0.00911768465026596, -0.028910290889658248, 0.0013344558539989393]` |
| tape-2 residual | 6.49 mm rms, 13.66 mm max |
| tape-1 residual | 11.14 mm rms, 25.16 mm max |
| camera position sigma | 16 / 17 / 31 mm |
| leave-one-out body-origin spread | 15.7 / 43.2 / 39.6 mm |

Facts measured on the same session:

- The mocap `z = 0` plane sits about **39 mm below** the robot's standing surface. This is a
  single-posture estimate only; the plan forbids assuming that Motive `z = 0` is the floor.
- The ball radius used everywhere is **0.0335 m**.

Floor measurement from log `frametest2`, ball resting on the floor, 1232 frames, 1.4 mm spread:

| quantity | value |
|---|---|
| sole plane normal in P | `[-0.149, -0.030, 0.988]`, i.e. pelvis z is **8.7 deg** off the floor normal |
| left / right sole to that plane | +0.0 mm / -0.0 mm (within-foot spread 5.4 / 5.2 mm) |
| ball centre above the plane | +60.5 mm |
| ball surface above the plane | **+27.0 mm** |
| lever arm, ball to feet plane | 2.32 m |
| allowance from the 0.7 deg residual | 36 mm |

Do not discard the tape fit. Do not treat it as a prior either: the plan says the new fit must not
be constrained to it, and must not be tuned toward its 6.49 mm rms.

## 3. Available tools

| tool | what it does | notes |
|---|---|---|
| `tools/mocap_logger.py` | records mocap, joints, IMU and status on one receipt clock (`CLOCK_MONOTONIC_RAW`, ns) | subscriber only, publishes nothing. Deployed on `.234` at `~/xyfff/mocap_logger/mocap_logger.py` with its own README and `place.sh` |
| `tools/mocap_frame_check.py` | builds the sole plane from the encoders and reports the ball's distance to it | **known defect, see 6.1.** Do not use its sole selection for the fit |
| `tools/mocap_calibrate.py` | the tape-based fitter that produced the current transform | tape workflow, superseded for this work |
| `tools/mocap_latency.py` | mocap-versus-encoder delay: speed-envelope cross-correlation plus a regression check | 8 tests. Result: about 20 ms difference of path delays, broad peaks. Not needed for the fit, but section 6.4 uses its number |
| `sim_model/x2tennis/robot/x2tennis/model_info/scene.xml` | the controller's own kinematic model, with meshes | use this model, not a CAD copy |
| `~/data/mocap_probe/mocap_log/calib_flange/p01..p10` | ten placements with the ball **held** at 0.89-1.12 m | carry no floor information. Useful only as a replay comparison |
| `~/data/mocap_probe/frametest2` | one ball-on-floor sample, plus joints and IMU | the only floor data that exists today |
| `~/data/mocap_probe/frametest` | 1077 frames with the ball **untracked** (0/1077) | example of a failed record: an absent position is not a zero |

### Running the logger on `.234`

`rclpy` and `aimdk_msgs` need both workspaces, and `RMW_IMPLEMENTATION` must match the vendor:

```bash
source /opt/ros/humble/setup.bash
source ~/aimdk/install/setup.bash 2>/dev/null || source ~/ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd ~/xyfff/mocap_logger
python3 mocap_logger.py --probe --probe-s 6 --groups leg --depth 1 --no-ball   # preflight
python3 mocap_logger.py --duration 12 --groups leg --depth 1 --no-ball --out ~/mocap_log/<record>
```

- `/home/dev/ws/install/setup.bash` does **not** exist on this robot. The working path is `~/aimdk`.
- `--no-ball` disables only the camera ball-estimate subscription. The OptiTrack ball record is
  unaffected.
- The logger refuses nothing by itself: **a record into an existing directory overwrites its CSVs**.
  The wrapper must check the path first.
- Read depth 1-8. A deep queue adds depth/rate seconds to every receipt stamp.

Fetching a record (`rsync` fails on this robot):

```bash
sshpass -p 1 ssh agi@172.21.204.234 'tar cf - -C ~/mocap_log <record>' | tar xf -
```

## 4. Environment facts the next session needs

| item | value |
|---|---|
| robot | `agi@172.21.204.234`, password `1`, aarch64 |
| mocap stream | `/optitrack/frames`, `std_msgs/String` JSON, from `optitrack_robot_relay` |
| bodies | `robot-234` id 4, `Tennis_10MK` id 2 |
| rate | 180 Hz source, 88-125 Hz delivered, 63.7-65.9 % of frame ids arrive |
| per-body residual | `mean_error_m` about 1.2 mm on the body. A low residual is **not** a pose-accuracy bound |
| quaternion convention | mocap bodies are `x, y, z, w`. The torso IMU is `w, x, y, z`. Do not mix them |
| joints | `/aima/hal/joint/{leg,arm,head,waist}/state`, `aimdk_msgs/JointStateArray`, BEST_EFFORT + TRANSIENT_LOCAL |
| `joints.csv` layout | long format, one row per joint: `t_recv_ns,group,hdr_stamp_ns,meas_stamp_ns,seq,dom_state,joint,pos,vel,eff,err` |
| `meas_stamp` | always zero on the leg group. Use `hdr_stamp_ns` |
| leg rate | 444 Hz with `--groups leg` |
| pelvis IMU | `/aima/hal/imu/torso/state`. The topic name is historical; it carries the **pelvis**, documented in `hardware_sensor_types.h` |
| mocap-to-encoder delay | about 20 ms, with substantial uncertainty. The plan tests associations at -50/0/+50 ms |

## 5. The plan, condensed

Multi-posture is the point: one posture leaves yaw and the two in-plane translations free.
Different pelvis tilts give different floor normals in **both** frames, and three linearly
independent normals determine all six parameters. Two nonparallel normals fix the rotation; the
translation needs three.

### Phase 0 - offline software, no robot (do this first)

1. **Rebuild the sole-plane geometry.** Take the pad points once in each foot-local frame
   (area-balanced), then transform with FK per accepted interval. Require all 12 leg joints, never
   substitute zero for a missing joint, and use the interval's samples, not the last row.
2. Per-foot normals, left-vs-right difference, and all point-to-plane residuals. Not per-foot means.
3. Interval and quality checker with the plan's section 6 gates. Every rejection carries a reason.
4. Clock-association test at -50/0/+50 ms.
5. World-frame floor plane fit, written to `floor_plane.json`.
6. Six-parameter fit, written to `fit.json`, determinant `+1` asserted.
7. Observability and uncertainty: singular values, rank, condition number, rotation information
   eigenvalues, leave-one-hold-out, per-group fits, systematic perturbations, 2 m propagation.
   Written to `validation.json`.
8. The plan's offline tests: recover a known `R, t` from synthetic multi-posture data, and reject
   fixed-pose, pure-yaw and pitch-only sets, plus absent encoders, invalid tracking, zero
   quaternions, non-finite values, non-coplanar soles and a raised foot.

### Phase 1 - decisions only the operator can make

Control method and command owner for the pelvis tilts; safe pitch and roll limits; transition
speeds; the stop procedure; whether a combined pitch-and-roll posture is safe (this decides whether
validation runs at full or reduced scope); floor or mat; footwear and contact-pad condition; and the
ball-centre definition.

### Phase 2 - collection

| step | records | duration each |
|---|---|---|
| A. floor plane | 18 placements, 12 for the fit and 6 reserved, about 2 m x 2 m, ball unsupported, hand removed | 8 s |
| B. pilot | `pilot_n0`, `pitch_a`, `pitch_b`, `roll_a`, `roll_b` | 12 s, 2 s settle |
| C. repeats | two further visits to each accepted posture, giving 15 fit holds, order reversed on the second visit | 12 s |
| D. validation | 5 held-out holds, declared before the fit | 12 s |
| E. floor re-check | 6 distributed placements after returning to the initial posture | 8 s |

One directory per record. About eight minutes of raw data, plus transitions and placement.

**Pilot decision:** inspect contact, valid samples and **normal diversity** before the repeats.
More copies of one pose cannot supply a missing direction. If the safe tilt range is small, the plan's
own algebra gives `1 mm / sin(tilt)` of lateral error per 1 mm of plane error - about 11.5 mm at
5 deg - so the honest outcome may be `insufficient excitation` even with perfect data.

### Phase 3 and 4 - analysis, then a decision

Fit, validate on the held-out holds, and label the result with one of the plan's four outcomes.
No outcome changes the shipped config by itself. Adoption is a separate review.

## 6. Open defects and traps

1. **`tools/mocap_frame_check.py` selects sole points by lowest pelvis-frame z**, so the point set
   changes when the pelvis tilts. It is fine as a one-pose check and wrong as a fit input. The plan
   calls this out; fixing it is Phase 0 item 1.
2. **The pelvis z axis is not vertical.** Comparing a ball in the pelvis frame against a pelvis
   height produced a false 336 mm error at a 2.3 m lever. A ball on the floor is compared against the
   **sole plane** from the encoders, nothing else.
3. **`mocap_raw.csv` is written double-encoded**, so that file cannot be parsed back.
   `mocap.csv` is unaffected. Cosmetic, but do not plan on the raw stream.
4. **Receipt time is not acquisition time.** A 20 ms difference exists between the mocap and the
   encoder streams. Only stationary intervals are usable, and the -50/0/+50 ms test decides whether
   the static assumption holds.
5. **The ball body origin may not be the ball's geometric centre.** An offset of a few mm biases the
   height. Cheap test, no tape: rest the ball, rotate it in place through 180 deg, and watch whether
   the reported position moves. A centre offset traces a circle of that radius. If it is not
   measured, the height claim carries an explicit `unknown`.
6. **Floor and mat are different surfaces.** If the ball rolls onto the bare floor while the feet
   stand on a mat, the fit absorbs the mat thickness as a vertical error. Same surface, always.
7. **The robot model may not contain the real foot pads.** The plan forbids adding a sole thickness
   without a new observability analysis. Record the condition instead of correcting it.
8. **Yaw from the tape is still the only yaw evidence** until this fit succeeds. The current yaw
   depends on an assumed bracket offset of about 20 mm on the wrist. That is the weakest link in the
   shipped transform and the reason this work exists.

## 7. What not to do

- Do not move the robot without the operator choosing the control method and limits.
- Do not change `hardware.ball_observation.mocap` in any config as part of this work.
- Do not use the tape fit as a prior, a constraint, or a tuning target.
- Do not fit all samples of all postures as one body-frame point cloud. Each hold contributes one
  plane correspondence.
- Do not treat every mocap frame as an independent floor measurement. One point per placement.
- Do not reuse an output directory. The logger overwrites.
- Do not edit the controller or policy code from this workstream. The ball-source seam, the ring
  buffer and the engagement logic belong to the controller work and stay there.

## 8. Next actions, in order

1. Implement Phase 0 items 1-8 and run their offline tests. This needs no robot.
2. Add the ball-centre rotation test to the session plan if the operator approves.
3. Ask for the Phase 1 decisions.
4. Run the five-posture pilot only after 1 passes and 3 is answered.
5. Inspect the pilot for contact, validity and normal diversity. Then decide on the repeats.
6. Fit, validate, label the outcome, and write the report beside the records.

## 9. File map

| path | content |
|---|---|
| `docs/plan/PLAN-mocap-pelvis-multipose-floor-fit.md` | the authoritative measurement plan |
| `docs/reports/REPORT-mocap-pelvis-floor-fit.md` | the single-posture floor proposal, and its superseded limit |
| `docs/reports/REPORT-mocap-frame-calibration.md` | the tape fit that produced the current transform |
| `tools/mocap_logger.py` | recorder |
| `tools/mocap_frame_check.py` | one-pose floor check, sole plane from the encoders |
| `tools/mocap_calibrate.py` | tape fitter |
| `tools/mocap_latency.py` | latency estimator |
| `~/data/mocap_probe/calib_flange.json` | the current transform and its residuals |
| `~/data/mocap_probe/mocap_log/calib_flange/p01..p10` | ten held-ball placements |
| `~/data/mocap_probe/frametest2` | the only ball-on-floor record so far |
| `x2_controller/x2_rl_deploy_controller/config/hardware/x2_tennis_mocap_hardware.yaml` | where the transform is read from, untouched by this work |

## 10. Session boundary

The session that wrote this continues the tennis controller work, including the ball source, the
engagement logs and the policy side. It does not own this calibration, and it will not change the
transform. If this workstream produces a candidate, it lands here as a report and a JSON, and the
controller side picks it up only after an adoption review with the operator.
