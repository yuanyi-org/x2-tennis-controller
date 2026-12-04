# Measurement plan: pelvis calibration from one floor and several robot postures

Date: 2026-11-09 (+08).  
Status: **plan only; no measurement, fitter implementation, or robot operation authorized by this document.**

This plan extends the [single-posture floor proposal](../reports/REPORT-mocap-pelvis-floor-fit.md).
It targets all six degrees of freedom without tape measurements or camera estimates.
The operator confirms that the robot can move. Safe posture limits and the control method remain undecided.

## 1. Goal and limits

Estimate one constant rigid transform from the motion-capture body `robot-234` to the robot pelvis.
Use the same pelvis origin and axes as the controller model.

```text
q_B = R_WB.T @ (p_W - p_WB)
p_P = R @ q_B + t
```

- `W`: the OptiTrack world frame.
- `B`: the `robot-234` marker frame.
- `P`: the pelvis frame.
- `R_WB`, `p_WB`: the marker pose in the world frame.
- `R`: the unknown body-to-pelvis rotation.
- `t`: the unknown marker-body origin in pelvis coordinates.

**Success means an identifiable, repeatable six-parameter calibration under the stated physical assumptions.**
It does not prove absolute three-dimensional accuracy on the robot.
Keep the existing transform until a separate review approves a candidate.

### Why robot motion adds information

One stationary posture gives one floor-plane correspondence between `B` and `P`.
It leaves rotation about the floor normal and two translations within the floor plane undetermined.
Different pelvis tilts give different plane normals in both frames.
Those normals can constrain the other three parameters.

| Motion | Value for this measurement |
|---|---|
| Pelvis pitch and roll, with both soles flat | Required: changes the floor normal in the pelvis frame |
| Pelvis translation without a tilt change | Does not remove the three missing constraints |
| Pure heading change about the floor normal | Does not change the floor normal in the pelvis frame |
| Squat with unchanged pelvis tilt | Changes height, but does not supply the missing normal directions |
| Head, arm, or waist motion with a stationary pelvis | Does not supply the required pelvis excitation |
| Foot lift, rocking onto an edge, or slip | Invalidates the assumed floor reference; reject the interval |

Two nonparallel normal correspondences determine rotation in ideal data.
Translation needs **at least three linearly independent normals**.
A pitch-only sequence still leaves one translation undetermined.
Use both pitch and roll, with repeated visits.

## 2. Equipment and prerequisites

### Available inputs

| Input | Existing source |
|---|---|
| Marker-body and ball poses | `/optitrack/frames`; bodies `robot-234` and `Tennis_10MK` |
| Leg encoders | `/aima/hal/joint/leg/state`; all 12 leg joints |
| Optional diagnostic channels | Waist, arm, head, torso inertial measurement unit, and OptiTrack status |
| Recorder | [`tools/mocap_logger.py`](../../tools/mocap_logger.py); subscriber only |
| Robot geometry | `sim_model/x2tennis/robot/x2tennis/model_info/scene.xml` and its dependencies |
| Existing geometry helper | [`tools/mocap_frame_check.py`](../../tools/mocap_frame_check.py) |
| Comparison transform | `~/data/mocap_probe/calib_flange.json`; not a prior in this fit |

The nominal ball radius is **0.0335 m**.
This method does not need the robot stereo camera or its ball estimator.
`--no-ball` disables the camera-estimate subscription, not the OptiTrack ball record.

### Physical prerequisites

1. Use one rigid, flat surface for both feet and all ball placements.
2. Prefer a hard floor to a soft mat, if the operator approves that setup.
3. Do not mix bare-floor ball positions with feet on a mat.
4. Reject a mat that changes height under foot load. The ball does not reproduce that load.
5. Keep the marker mount rigid. Do not move markers or redefine the rigid body during the session.
6. Keep the OptiTrack world origin, scale, and calibration unchanged.
7. Verify the ball rigid-body origin against its geometric centre.
8. Record the ball-centre offset and its uncertainty, or label it **unknown**.
9. Confirm that markers do not support the ball above its spherical surface.
10. Keep people and the ball outside the robot motion envelope during posture changes.

An unknown ball-centre offset does not prevent an exploratory record.
It does prevent a defensible absolute height claim without an uncertainty bound.
Keep the same ball orientation across floor placements where possible.
That reduces orientation-dependent error; it does not remove a constant centre offset.

### Motion authority and safety

The operator selects a proven control method and safe pelvis postures before collection.
This plan supplies no joint targets, gains, or motion commands.
Do not use individual leg-joint steps as a substitute for a coordinated posture change.

- Use one command owner. The logger must remain subscriber-only.
- Keep existing watchdogs and the operator stop available.
- Use slow transitions and stationary holds. Do not collect through transitions.
- Keep both soles flat. Do not force a larger tilt to improve a numerical score.
- Stop on foot lift, slip, oscillation, tracking loss, a loose marker mount, or any safety fault.
- A safety catch must not unload the feet or alter contact during an accepted hold.

If the safe posture range gives insufficient information, report **not identifiable at useful precision**.
Do not increase motion without a new operator decision.

## 3. Software preparation before the physical session

The existing tools record data and check one pose. They do not implement this complete fit.
Prepare an offline quality checker before a full measurement session.
A short pilot can supply development data after the operator approves collection.

### Repair the sole-plane calculation

Forward kinematics computes body poses from measured joint angles and the robot model.
Use forward kinematics to transform fixed sole-pad points into `P` for every accepted interval.

The current helper selects mesh points near the lowest **pelvis-frame z** coordinate.
That selection can change when the pelvis tilts.
It also reports per-foot mean errors, which can hide errors across a sole.
Do not use those mean errors alone as proof of flat contact.

The new checker must:

1. Identify the physical sole pad in each foot-local frame once.
2. Use the same distributed pad points at every posture.
3. Use area-balanced points instead of raw mesh-density weights.
4. Verify the geometry against the actual foot contact surface.
5. Compute each sole normal, the normal difference, and all point-to-plane residuals.
6. Report each foot separately before the common plane calculation.
7. Require all 12 leg encoders. Never substitute zero for an absent joint.
8. Use samples from the accepted interval, not the last joint row in the file.

Kinematic coplanarity is a consistency check, not a contact sensor.
The operator must also confirm flat contact, preferably with a retained side/front video.

### Required offline tests

- Recover a known nonzero `R` and `t` from synthetic multi-posture plane data.
- Reject fixed-pose and pure-yaw data for a six-parameter fit.
- Reject pitch-only data for a full translation fit.
- Test plane sign, quaternion convention, and the ball-radius correction.
- Reject absent encoders, invalid tracking, zero quaternions, and non-finite values.
- Show that non-coplanar soles and a raised foot fail the contact checks.
- Inject noise and common plane-offset errors. Report their effect on the fitted parameters.
- Confirm that no previous yaw or translation enters as a hidden constraint.

## 4. Session layout and recording

Record each floor placement and each stationary posture in a separate directory.
This avoids a new event-marker tool and separates transitions from stationary holds.
Use a unique session root. Never reuse an output directory: the logger can overwrite its CSV files.

Example directory layout:

```text
<session>/
  session_notes.md
  manifest.csv
  floor_fit_01/ ... floor_fit_12/
  floor_check_01/ ... floor_check_06/
  pilot_n0/ pilot_pitch_a/ pilot_pitch_b/ pilot_roll_a/ pilot_roll_b/
  repeat2_*/ repeat3_*/
  validation_01/ ... validation_05/
  floor_end_01/ ... floor_end_06/
  analysis/
```

Each record includes the existing `mocap.csv`, `mocap_raw.csv`, `joints.csv`, `imu.csv`, `status.csv`, and `meta.json`.
With `--no-ball`, the camera `ball.csv` contains no samples.

In `session_notes.md`, record:

- Robot identity, marker body names, and marker-mount photographs.
- Floor or mat identity, footwear/contact-pad condition, and ball-centre definition.
- Motion operator, command owner, control mode, safe limits, and stop procedure.
- Source revision, dirty-source snapshot, and hashes of scripts, XML files, and referenced meshes.
- Any OptiTrack restart, foot movement, contact concern, or manual rejection.

Use these columns in `manifest.csv`:

```text
record_id,purpose,repeat_id,pose_label,ball_location_label,operator_contact_ok,notes
```

`purpose` is `floor_fit`, `floor_check`, `pose_fit`, `pose_check`, or `floor_end`.
Assign it before the fit. Position labels do not imply measured coordinates.
The analysis adds receipt-clock interval bounds and rejection reasons in a separate table.
Report human-readable times in UTC+8. Preserve raw timestamps and artifact names.

### Recorder commands

Run these examples on the robot after you load ROS and the vendor workspace.
First confirm the logger path and the current robot endpoint. This plan does not assume an SSH endpoint.

```bash
# Read-only preflight. Check actual tracked poses, not only message counts.
python3 tools/mocap_logger.py --probe --probe-s 6 \
  --groups leg --depth 1 --no-ball

# Set a NEW path and an unused record name before each invocation.
SESSION="$HOME/mocap_log/floor6d_$(TZ=Asia/Shanghai date +%Y%m%dT%H%M%S%z)"
RECORD=pilot_n0
OUT="$SESSION/$RECORD"
if [ -e "$OUT" ]; then
  printf 'Refuse existing output: %s\n' "$OUT"
else
  python3 tools/mocap_logger.py --duration 12 \
    --groups leg --depth 1 --no-ball --out "$OUT"
fi
```

Set `SESSION` once for the whole session. Change only `RECORD` for each later record.
For a floor placement, use `--duration 8` instead of `12`.
Start the record only after the operator confirms a stationary hold.
The logger completion does not change or stop the robot control mode.

## 5. Collection sequence

### A. Measure the floor in the OptiTrack world frame

Keep the robot in the initial safe posture.
Place the ball at **18 locations** across the shared surface.
Use 12 locations for the plane fit and reserve six for validation.

- Aim for a two-dimensional spread of approximately **2 m by 2 m**, where the surface and capture volume permit.
- Include locations around the feet. Stay outside the robot motion envelope.
- Do not collect all points along one line or only along a narrow strip.
- Preserve approximately the same ball orientation between placements.
- Let the ball rest unsupported. Remove the hand before each record.
- Record eight seconds per location. Retain at least four stationary seconds after the interval trim.

Compute one point per placement. Do not treat every video frame as an independent floor measurement.
Fit the plane in **world coordinates**, not in a body frame that later moves.
Subtract the ball radius along the fitted normal to obtain the surface plane.
Do not assume that Motive world `z = 0` is this surface.

Check the six reserved locations against the unchanged fitted plane.
If the floor has a step, curvature, or load-dependent deformation, stop this method.
Do not absorb that error into the robot transform.

### B. Five-posture feasibility pilot

Leave the ball at one visible reference location on the floor.
It monitors tracking and drift; a new ball sweep at every robot posture is unnecessary.

| Record | Operator-established pelvis posture | Purpose |
|---|---|---|
| `pilot_n0` | Initial safe pose | Baseline |
| `pilot_pitch_a` | Tilt in one pitch direction | First change of normal |
| `pilot_pitch_b` | Tilt in the opposite pitch direction | Opposite-direction check |
| `pilot_roll_a` | Tilt in one roll direction | Second independent change of normal |
| `pilot_roll_b` | Tilt in the opposite roll direction | Opposite-direction check |

Return through the initial safe pose between tilts when the control procedure requires it.
Wait at least two seconds after visible motion stops, then record a 12-second hold.
The analysis still discards the first and last two seconds.
Retain at least four seconds that meet all stationary and data-quality checks.

Measure the actual change of pelvis normal from the data.
A torso bend or a sideways body shift is not evidence of a pelvis tilt.
No numerical tilt target in this document authorizes robot motion.

**Pilot decision:** inspect contact, valid samples, and normal diversity before the repeat collection.
If the data fail, identify the reason first. More copies of the same pose cannot supply absent directions.

### C. Repeat the accepted posture set twice

Collect two further visits to each of the five accepted postures.
This gives **15 fit holds**: five from the pilot and ten from the repeats.
Reverse the order on the second visit to expose drift and approach-direction effects.
Keep transitions outside every accepted interval.

Do not change the floor model or exclude a posture because its fitted residual is inconvenient.
Use the predeclared quality rules. Preserve every rejected record and its reason.

### D. Independent posture checks

Reserve **five further holds** for validation before the fit:

- One new visit to the initial pose.
- Two intermediate tilts, one in each independent direction.
- Two combined pitch-and-roll postures, only if the operator already has a safe method for them.

If combined postures are unavailable, use additional safe held-out pitch and roll values.
State the smaller validation scope. Do not improvise an untested combined motion.
Never use validation holds to choose weights, tune thresholds, or refine the transform.

### E. Check the floor again

Return to the initial safe posture.
Repeat six spatially distributed floor locations with the same ball-orientation convention.
Use them to check plane offset and normal drift against the original plane.
A single stationary reference ball cannot detect every world-frame rotation.

The procedure collects about eight minutes of raw data with the stated minimum counts.
Allow additional time for safe transitions, placement, review, and any rejected records.
Do not turn that estimate into a deadline for the operator.

## 6. Initial quality gates

These are **proposed engineering thresholds**, not measured robot capabilities.
Freeze them before the full session. Document any later revision and its reason.

| Check | Initial gate |
|---|---|
| Accepted interval | At least 4 s and 200 distinct valid mocap frame IDs |
| Valid tracking | Both bodies valid in at least 90% of delivered frames within the interval |
| Encoder completeness | All 12 leg joints; no reported joint errors |
| Encoder association | A complete leg sample within 50 ms on the common receipt clock; reject larger gaps |
| Stationary robot | Body position range at most 3 mm per axis; orientation range at most 0.2 deg |
| Stationary joints | Position range at most 0.2 deg for each leg joint |
| Stationary ball | Position range at most 3 mm per axis within a floor-placement interval |
| Floor geometry | Two substantial in-plane spans; second/first singular-value ratio at least 0.25 |
| Floor fit | Root-mean-square residual at most 3 mm; each reserved point within 5 mm |
| Sole agreement | Left/right normal difference at most 0.25 deg; each selected pad point within 5 mm of the common plane |
| Surface repeat | End-check mean offset change at most 3 mm; normal change at most 0.1 deg |

Use orientation distance, not raw quaternion-component differences, for angular ranges.
Record marker residuals and delivery gaps separately from the validity percentage.
A low marker residual is not an absolute pose-accuracy bound.
The historical source-frame delivery fraction is about 64%; it is not the valid-tracking fraction above.

Receipt times are not simultaneous acquisition times.
The earlier latency study estimates a roughly 20 ms mocap-versus-encoder delay difference, with substantial uncertainty.
Use only stationary intervals and test associations shifted by **-50, 0, and +50 ms**.
If those shifts materially change the fit, the static-data assumption fails.
Do not reinterpret that test as a new latency calibration.

## 7. Fit definition

Use unit normals that point from the surface toward the robot.
Let the world floor plane be:

```text
n_W.T @ x_W = d_W
n_W.T @ p_ball_centre = d_W + 0.0335
```

Correct the ball rigid-body origin before this calculation when a verified centre offset is available.
For each stationary posture `i`, transform the world plane into the marker frame:

```text
n_Bi = R_WBi.T @ n_W
d_Bi = d_W - n_W.T @ p_WBi
```

The leg model gives the sole plane in pelvis coordinates:

```text
n_Pi.T @ x_P = d_Pi
```

The unknown transform must satisfy:

```text
R @ n_Bi = n_Pi
n_Pi.T @ t = d_Pi - d_Bi
```

1. Solve the normal correspondences for a proper rotation, with determinant `+1`.
2. Stack the rows `n_Pi.T` into a matrix `N`.
3. Solve `N @ t = d_P - d_B` by weighted least squares.
4. Evaluate normal-angle and plane-offset residuals separately.
5. Give each independent hold comparable weight. Do not let longer records dominate.
6. Keep floor-plane uncertainty common across all postures during uncertainty propagation.
7. Use multiple initial rotations if a later nonlinear refinement requires initialization.
8. Save both the initial closed-form solution and any refined solution.

Do not fit all floor and body samples as one stationary body-frame point cloud.
Do not constrain `R` or `t` to the old tape result.
Do not add joint-zero corrections, sole thickness, or a free floor offset without a new observability analysis.
Those additional parameters can absorb calibration errors.

## 8. Observability and uncertainty checks

Report all three singular values of `N`, its rank, and its condition number.
The condition number is the largest singular value divided by the smallest.
For this plan, use **rank 3 and condition number at most 30** as the pilot screen.
This screen is necessary for the proposed collection, but it does not guarantee accuracy.
Also report the rotation information matrix `sum(I - n_Pi @ n_Pi.T)` and the scaled six-parameter Jacobian rank.
Here, each `n_Pi` is a column vector. Require three positive rotation-information eigenvalues.
State the parameter scales used for any mixed rotation/translation condition number.

An ideal set of neutral, opposite pitch, and opposite roll normals at 5 deg gives a condition number near **18.1**.
This is an algebra example, not a safe angle prescription or a robot measurement.
With small tilts, a 1 mm plane error can produce roughly `1 mm / sin(tilt)` of lateral error.
At 5 deg, that scale is about **11.5 mm**.
Repeated samples reduce random noise, not a common sole or floor bias.

Required uncertainty checks:

- Resample whole holds and floor placements, not individual high-rate frames alone.
- Leave out each fit hold and repeat the fit.
- Fit each repeat group separately and compare the transforms.
- Report rotation uncertainty as a rotation angle, not only Euler-angle differences.
- Perturb the floor offset, ball-centre correction, sole thickness, and joint offsets within justified bounds.
- Separate random confidence intervals from these systematic sensitivity results.
- Label an unknown systematic bound **unknown**. Do not substitute a narrow bootstrap interval.

Proposed repeatability targets are a 95% translation-error radius of **10 mm** and rotation-error angle of **0.5 deg**.
These refer to the estimated transform under the model, not certified physical accuracy.
Report propagated three-dimensional point uncertainty at representative ball locations out to 2 m.
A 10 mm floor-distance residual alone does not establish 10 mm three-dimensional accuracy there.

## 9. Validation and decision

Freeze the candidate before opening the reserved posture results.

| Check | Proposed acceptance |
|---|---|
| Reserved posture normals | Every angular residual at most 0.25 deg |
| Reserved posture offsets | Median absolute error at most 5 mm; maximum at most 10 mm |
| Reserved floor-ball observations | Ball-surface distance to the predicted sole plane within 10 mm |
| Repeated-pose fits | Meet the repeatability targets in Section 8 |
| Identifiability | Pass the rank and conditioning checks without a tape prior |
| Assumptions | No unexplained surface drift, foot-contact failure, or marker-mount change |
| Absolute uncertainty | Report justified systematic bounds; otherwise retain an explicit limitation |

Replay the existing tape placements as an additional comparison when the raw data are available.
Report changes from the old tape-2 residual of **6.49 mm root mean square**.
Do not tune this floor fit to that number: the wrist reference has its own documented ambiguity.
This six-parameter experiment therefore uses different acceptance rules from the earlier three-parameter refinement.

Use one of these outcomes:

- **Reject data:** contact, tracking, surface, or stationarity checks fail.
- **Insufficient excitation:** the safe posture set does not constrain all parameters sufficiently.
- **Model-consistent candidate:** fit, validation, and repeatability pass, but physical systematic bounds remain incomplete.
- **Candidate for adoption review:** all checks pass with a stated uncertainty budget.

No outcome automatically changes `hardware.ball_observation.mocap`.
Deployment and any controller trial require separate operator approval.

## 10. Deliverables and next action

Retain raw data, source/model hashes, the manifest, accepted intervals, and every rejection reason.
Write the analysis beside the records:

- `floor_plane.json`: normal, offset, centre correction, radius, residuals, and uncertainty.
- `postures.csv`: actual normals, offsets, contact checks, sample counts, and split labels.
- `fit.json`: `rotation_body_to_pelvis_matrix`, `translation_body_origin_in_pelvis_m`, conventions, and uncertainty.
- `validation.json`: held-out results, singular values, repeat fits, and sensitivity results.
- A report with plane plots, normal coverage, residuals by posture, and the old/new transform comparison.

**Next action:** prepare and test the offline sole-plane and fit tools.
Then obtain approval for the five-posture pilot and its control method.
Do not start robot motion merely because the measurement document exists.

Language follows controlled-English rules. This document does not certify official ASD-STE100 word-list compliance.
