# Fitting `robot-234` to the pelvis frame with the floor as the only reference

Status: **not fitted**. This page fixes the goal, the inputs, the observable degrees of freedom and
the method. No sweep data exists yet; the 120 s sweep run was aborted.

**Scope: one fixed robot posture.** For a six-parameter fit with several pelvis tilts, see the
[multi-posture measurement plan](../plan/PLAN-mocap-pelvis-multipose-floor-fit.md).
That plan adds independent plane constraints; it does not use the tape transform as a prior.
The precision estimates below are prospective, not measured accuracy.

## Goal

Estimate the rigid transform from the motion-capture rigid body `robot-234` (body frame B) to the
robot pelvis frame P:

```
p_pelvis = R * R_B^T * (p_world - p_body) + t
```

`R_B` and `p_body` come from the capture stream, `R` (3 dof) and `t` (3 dof) are the unknowns.
The floor is the reference. No tape measurement is used.

## What we have

| input | value, and how it was measured |
|---|---|
| flat ground | one surface. The feet and the ball must rest on the **same** surface, otherwise its thickness shows up as an offset |
| motion capture | OptiTrack. `robot-234` id 4, `Tennis_10MK` id 2. 180 Hz source, 88-125 Hz delivered, 63.7-65.9 % of frame ids. `mean_error_m` about 1.2 mm on the body |
| robot kinematic model | `sim_model/x2tennis/robot/x2tennis/model_info/scene.xml`, the same model the controller uses. 31 joints, 33 bodies |
| robot joints | leg group 12 joints at 444 Hz, all 31 on request. Encoders give the feet plane through FK |
| ball | `Tennis_10MK` is the ball. Radius 33.5 mm |
| logger | `tools/mocap_logger.py`: mocap, joints, IMU and status on one `CLOCK_MONOTONIC_RAW` receipt stamp |
| flatness reference | `tools/mocap_frame_check.py` builds the sole plane from the encoders. It never assumes the robot is upright |

Existing fit, for comparison: yaw +97.89 deg, rpy `[-9.389553, 3.897788, 97.335440]` deg,
`t = [0.009118, -0.028910, 0.001334]` m. Residuals: tape-2 6.49 mm rms / 13.66 mm max, tape-1
11.14 mm rms / 25.16 mm max, camera sigma 16/17/31 mm, leave-one-out spread 15.7/43.2/39.6 mm.

## What the floor can and cannot determine

**Superseded for a multi-posture session** by
[`../plan/PLAN-mocap-pelvis-multipose-floor-fit.md`](../plan/PLAN-mocap-pelvis-multipose-floor-fit.md):
if the robot changes its pelvis pitch and roll while both soles stay flat, each posture gives a
different floor normal in both frames, and at least three linearly independent normals determine all
six parameters. The limit below applies only to the single-posture case in this document.

A ball resting on the floor gives points on **one plane**. Each point contributes one scalar
constraint, its distance to that plane. Therefore:

| degree of freedom | observable from floor-only data | why |
|---|---|---|
| roll, pitch of P relative to B | **yes**, to a few hundredths of a degree with a 2 m spread | the plane normal is fitted from many points |
| height of P above the floor | **yes**, millimetres | the plane offset is fitted |
| yaw of B about the vertical | **no** | any rotation about the plane normal keeps the points on the plane |
| horizontal position of B in P | **no** | any translation inside the plane keeps the points on the plane |

So the floor can improve 3 of the 6 dof, and it does so better than the wrist tape did: a 2 m
spread of dwell points gives a normal far tighter than the 0.7 deg the tape fit achieved. The yaw
must be taken from the existing tape-2 fit, and its uncertainty then multiplies the lever arm.

Plane-distance constraints at one fixed robot posture cannot identify all six parameters.
This limit does not apply to known point correspondences in both frames or to sufficiently varied robot postures.

## Method

1. The robot stands still with both feet flat. Confirm this from the sole residuals.
2. The operator moves the ball over the floor to at least 12 positions, spanning at least 2 m x 2 m
   around the robot, and holds each for about 1.5 s. One 120 s log covers the sweep.
3. Segment the ball track into dwells by ball speed. Each dwell gives one point. Moving samples are
   rejected, not averaged into the fit.
4. Map each point into the body frame: `q = R_B^T * (p_ball - p_body)`.
5. Fit a plane to the `q` by SVD. Report the residual, which is the floor flatness plus the capture
   noise. Reject a dwell that moves.
6. Compute the sole plane in P from the encoder reading by FK. Report each sole's residual to that
   plane. A non-coplanar pair of feet means the robot is not standing on both soles.
7. Solve the rotation that maps the fitted normal onto the sole normal. That solution has one free
   parameter, the rotation about the normal. Set it to the tape-2 yaw and report the sensitivity.
   Solve the normal component of `t`; the two in-plane components stay free.

## Current evidence, and one trap

- The ten tape placements held the ball at 0.89-1.12 m, so they carry **no** floor information.
- Log `frametest`: 1077 frames, ball tracked 0/1077. The ball body was in every frame but not
  solved. A ball out of the camera volume gives no data, and must not be read as a zero.
- Log `frametest2`: 1232 frames, ball on the floor, position spread 1.4 mm. This is the only floor
  sample so far, at one place.
- Floor test from `frametest2`: the sole plane is **8.7 deg** from the pelvis z axis, both soles
  coplanar to 0.0 mm (within-foot spread 5.4 and 5.2 mm), ball surface **+27.0 mm** above the plane,
  lever arm 2.32 m, transform allowance 36 mm. Verdict: agree, but unresolved at that distance.
- **Trap.** The pelvis z axis is not vertical. Comparing a ball in the pelvis frame against a pelvis
  height produced a false 336 mm error at a 2.3 m lever arm. A ball on the floor must be compared
  against the **sole plane**, never against a pelvis height.

## Acceptance

| gate | threshold |
|---|---|
| plane residual of the dwell points | 3 mm or less |
| sole coplanarity | 5 mm or less |
| ball-to-sole-plane distance after the fit, at 2 m or more | 10 mm or less |
| reproduction of the tape-2 point | no worse than the existing 6.49 mm rms |

Adopt the new transform only if it meets all four. Keep the tape fit otherwise.

## Risks

- The mat and the floor are different surfaces. If the ball rolls onto the bare floor while the feet
  stand on the mat, the fit absorbs the mat thickness as a vertical error.
- The ball body origin is the marker centroid, not the geometric centre. A 2 mm offset is possible.
- Capture dropouts: about 64 % of frame ids arrive, so a dwell needs a minimum sample count.
- Yaw and horizontal position remain from the tape fit. Their error stays proportional to the lever
  arm, so a long lever arm does not validate them.
- If the robot moves during the sweep, the sole plane must be recomputed per dwell from the joint
  stream. Keep the robot still to avoid this.

## Next steps

1. Run the sweep log: `mocap_logger.py --duration 120 --groups leg --depth 1`.
2. Fit with the steps above and write the result next to the tape fit.
3. Report the fitted roll, pitch and height, the free-yaw sensitivity, and the comparison with the
   existing transform.
4. Update the shipped config (`hardware.ball_observation.mocap`) only after the four gates pass.
