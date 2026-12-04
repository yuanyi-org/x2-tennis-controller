# Implementation plan: offline sole-plane and six-parameter fit tools

Date: 2026-11-10 (+08).
Status: **build 1 of the work in [`PLAN-mocap-pelvis-multipose-floor-fit.md`](PLAN-mocap-pelvis-multipose-floor-fit.md).**
No robot operation, no config change, no controller change. Offline code and tests only.

The parent plan is authoritative for the measurement physics. This document is authoritative for
the code: file names, function signatures, JSON keys, gate values, fixtures and test names.
Where the two disagree, raise the conflict; do not choose silently.

## 1. Scope of build 1

| Stage | Files | Content |
|---|---|---|
| A | `tools/mocap_sole_plane.py`, `tools/tests/test_mocap_sole_plane.py` | pad set, FK per interval, per-foot planes, interval and quality gates, clock-association test |
| B | `tools/mocap_pelvis_fit.py`, `tools/tests/test_mocap_pelvis_fit.py` | floor plane fit, six-parameter fit, observability, uncertainty, validation, outcome label, report |

**Not in build 1:** the collection harness, the `manifest.csv` helper, recording, the ball-centre
rotation test, any nonlinear refinement, any config or controller change.

**Edit boundary.** New files only. Do not modify `tools/mocap_logger.py`, `tools/mocap_frame_check.py`,
`tools/mocap_calibrate.py`, `tools/mocap_latency.py`, any file under `x2_controller/`, `sim_model/`,
or any existing document. Do not run `git commit`.

## 2. Inputs, as they exist on disk

One record is a directory with `mocap.csv`, `joints.csv`, `imu.csv`, `status.csv`, `meta.json`
(and `ball.csv`, empty with `--no-ball`).

`mocap.csv` header:
`t_recv_ns, frame_id, motive_s, recv_unix_ms, nbodies, robot_valid, robot_err, robot_x..z,
robot_qx..qw, ball_valid, ball_err, ball_x..z, ball_qx..qw`

- Quaternions are **x, y, z, w** in the mocap file. The torso IMU uses `w, x, y, z`. Never mix them.
- `robot_valid` / `ball_valid` are `"1"` or `"0"`. **A `"0"` row means the body was not solved; its
  position columns are not zero and must not be read.** Skip those rows; never substitute zero.
- `t_recv_ns` is `CLOCK_MONOTONIC_RAW` nanoseconds, common to every stream.

`joints.csv`: long format, one row per joint per message:
`t_recv_ns, group, hdr_stamp_ns, meas_stamp_ns, seq, dom_state, joint, pos, vel, eff, err`.
A *complete leg sample* is one `(t_recv_ns, seq)` group that contains all 12 leg joints.

The 12 leg joints, exactly these names:
`left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint,
left_ankle_pitch_joint, left_ankle_roll_joint` and the six `right_*` equivalents.

`meta.json` holds `argv`, `columns` and per-topic message counts. It is optional for the analysis.

Available records for development and regression:

| path | content |
|---|---|
| `~/data/mocap_probe/frametest2` | 1232 mocap frames, 12 s, ball on the floor, robot standing still |
| `~/data/mocap_probe/mocap_log/calib_flange/p01..p10` | ten tape placements, ball held at 0.89-1.12 m, robot still |
| `~/data/mocap_probe/frametest` | ball untracked in 1077 of 1077 frames; the failure fixture |

## 3. The sole-pad definition (frozen)

The controller model `sim_model/x2tennis/robot/x2tennis/model_info/scene.xml` gives each foot
(`left_ankle_roll_link`, `right_ankle_roll_link`) 13 geoms: one visual mesh and 12 sphere geoms.

| set | foot-local z | count | use |
|---|---|---|---|
| pad | `-0.068` | 10 | **the sole plane** |
| toe tip | `-0.066` | 1 | excluded, reported |
| upper | `-0.020` | 1 | excluded, reported |

The 10 pads are exactly coplanar in the foot frame, so a within-foot residual spread is **zero by
construction and must be reported as such, not as evidence of flat contact.** The meaningful contact
quantities are the left and right plane normals and their offsets.

Exact foot-local pad coordinates (x, y, z), metres:

```text
(-0.050,  0.050, -0.068)   (0.110,  0.050, -0.068)
(-0.065,  0.025, -0.068)   (0.110, -0.050, -0.068)
(-0.050, -0.050, -0.068)   (-0.020, -0.060, -0.068)
(-0.065, -0.025, -0.068)   (-0.020,  0.060, -0.068)
                           ( 0.070, -0.060, -0.068)
                           ( 0.070,  0.060, -0.068)
```

Derive this set from the model at run time (sphere geoms whose local `z` is within 1e-6 of `-0.068`)
and assert the count is 10 per foot. Do not hard-code an index order.

## 4. Stage A: `tools/mocap_sole_plane.py`

Importable as `mocap_sole_plane`. No CLI is required, but a `__main__` that pretty-prints one record
is useful for the human checks in section 9.

Required public functions. Signatures are the contract; add keywords with defaults if useful.

```python
BALL_RADIUS_M = 0.0335
LEG_JOINTS = (...the 12 names...)
PAD_LOCAL_Z = -0.068

def leg_samples(joints_csv) -> LegSamples
    # complete leg samples only, sorted by t_recv_ns; each dict has 't_recv_ns' plus 12 joint names.
    # A group with fewer than 12 joints is dropped, not zero-filled, and counted.
    # Return a list subclass, so the type is still a list of dicts:
    #   class LegSamples(list): n_groups: int   # (t_recv_ns, seq) groups seen
    #                           n_dropped: int  # groups missing at least one of the 12 joints

def load_mocap(mocap_csv) -> dict
    # arrays: t_recv_ns, frame_id, robot_valid, ball_valid, robot_pos (N,3), robot_quat_xyzw (N,4),
    # ball_pos (N,3). Invalid rows keep their index but their position is NaN, never zero.

def quat_xyzw_to_matrix(q) -> (3,3)

def accepted_interval(mocap, leg, trim_s=2.0, **gates) -> dict
    # returns {'ok': bool, 'reason': str, 't0_ns': int, 't1_ns': int, ...measured quantities}
    # applies every gate in section 6 that is checkable from one record.

def foot_planes(model, data, pose) -> dict
    # FK at the given 12-joint pose with the free joint set to the identity:
    #   qpos[0:3] = 0, qpos[3:7] = (1,0,0,0)   -> the pelvis body sits at the origin with R = I,
    #   so a pad point already expressed in the pelvis frame is its world position.
    # returns per foot: 'points_P' (10,3), 'normal_P' (3,), 'offset_P' (float),
    #                   'toe_points_P', 'upper_points_P' (reported, not used)
    # plus 'common': points of both feet (20,3), plane (normal_P, offset_P), and
    #      'left_right_normal_deg', 'left_right_offset_mm', 'pad_spread_mm'.
    # Plane convention: n . x = d, n is unit and points from the sole toward the pelvis
    # (assert n . (0 - centroid) > 0 after solving; flip if not).
    # Raise ValueError if any of the 12 joints is absent from the model.

def interval_planes(model, data, leg, t0_ns, t1_ns, n_sample=20) -> dict
    # sample n_sample leg poses evenly across the interval, take FK+plane for each, and return the
    # mean plane and the maximum normal-angle and offset variation across the samples.
    # This is the "use the interval, not the last row" rule.

def shifted_leg_samples(leg, shift_s) -> list[dict]
    # attach a per-sample time offset for the -50/0/+50 ms association test.
```

Rules that must hold:

1. Every gate failure returns a **short machine-readable reason** and the measured quantity.
   Reserve the strings: `no_interval`, `few_frames`, `tracking_low`, `encoder_gap`,
   `encoder_missing`, `not_stationary_body`, `not_stationary_joints`, `not_stationary_ball`,
   `contact_disagree`, `plane_unstable`, `non_finite`.
2. Any non-finite input value is a hard failure with reason `non_finite`. Do not silently drop the
   row and continue.
3. A zero quaternion (norm < 1e-6) is a hard failure.
4. Joint angles come from the interval. A missing joint is an error, never `0.0`.
5. No use of mesh vertices for the plane. The mesh is not the contact surface (it extends 87 mm below
   the pad plane in the standing pose).

## 5. Stage B: `tools/mocap_pelvis_fit.py`

Subcommands, one file, `argparse`, no third-party dependency beyond `numpy`, `mujoco` and
`matplotlib` (matplotlib only for `report`).

```bash
python3 tools/mocap_pelvis_fit.py floor   --session DIR [--shift-ms 0]
python3 tools/mocap_pelvis_fit.py postures --session DIR [--shift-ms 0]
python3 tools/mocap_pelvis_fit.py fit     --session DIR
python3 tools/mocap_pelvis_fit.py validate --session DIR
python3 tools/mocap_pelvis_fit.py report  --session DIR
python3 tools/mocap_pelvis_fit.py synthetic --out DIR
```

`--session DIR` holds `manifest.csv` (columns
`record_id,purpose,repeat_id,pose_label,ball_location_label,operator_contact_ok,notes`) and one
subdirectory per `record_id`. `purpose` is one of
`floor_fit, floor_check, pose_fit, pose_check, floor_end`. Refuse a record whose `purpose` is absent.

Outputs, written under `DIR/analysis/`:

### `floor_plane.json`

```json
{"normal_world": [3], "surface_offset_m": 0.0, "ball_centre_offset_m": [3],
 "ball_centre_offset_source": "unknown", "ball_radius_m": 0.0335,
 "placements": [{"record_id": "...", "point_world": [3], "spread_mm": [3], "residual_mm": 0.0}],
 "rms_residual_mm": 0.0, "max_residual_mm": 0.0,
 "spread_singular_values": [2], "spread_second_over_first": 0.0,
 "reserved": [{"record_id": "...", "residual_mm": 0.0}],
 "reserved_max_mm": 0.0,
 "floor_end": {"n": 6, "mean_offset_change_mm": 0.0, "normal_change_deg": 0.0},
 "n_placements": 12, "gates": {...}, "accepted": true, "reject_reason": ""}
```

`reserved` holds the `floor_check` placements only. `floor_end` is a **separate block with its own
gate**: mean offset change at most 3 mm and normal change at most 0.1 deg, measured against the
unchanged fitted plane. Do not merge the two: they answer different questions with different
thresholds.

A plane needs at least three placements. If there are fewer, refuse with `too_few_placements`. Never
fit a plane through one or two points by loosening the spread gate.

One point per placement: the per-axis median of the valid ball frames in the accepted interval.
Fit the plane in the **world** frame by SVD. Orient the normal toward the robot (positive `z` in the
capture frame). The surface offset is `d_surface = d_ball_centre - ball_radius`.

### `postures.csv`

One row per pose record: `record_id, purpose, repeat_id, pose_label, accepted, reject_reason,
t0_ns, t1_ns, n_frames, n_valid_robot, valid_fraction, n_leg_samples, max_encoder_gap_ms,
max_leg_sample_gap_ms, body_pos_range_mm_x/y/z, body_ang_range_deg, joint_range_deg_max,
ball_pos_range_mm, n_P_x/y/z, d_P_m, lr_normal_deg, lr_offset_mm, pad_spread_mm, normal_var_deg,
offset_var_mm`.

`max_encoder_gap_ms` is the gated association gap. `max_leg_sample_gap_ms` is the largest spacing
between consecutive complete leg samples: reported only, never a gate.

### `fit.json`

```json
{"rotation_body_to_pelvis_matrix": [9], "translation_body_origin_in_pelvis_m": [3],
 "det_rotation": 1.0, "quaternion_convention": "xyzw", "plane_convention": "n.x = d, n toward robot",
 "n_holds": 15, "normal_angles_deg": [...], "offset_residuals_mm": [...],
 "rms_normal_deg": 0.0, "rms_offset_mm": 0.0,
 "singular_values_N": [3], "rank_N": 3, "rank_tol": 1e-3, "condition_N": 0.0,
 "rotation_information_eigenvalues": [3],
 "uncertainty": {...}, "outcome": "insufficient_excitation", "notes": ""}
```

The two key names above must match the existing `~/data/mocap_probe/calib_flange.json`, which the
controller-side check reads. Do not rename them.

Fit order (parent plan section 7):

1. Per hold `i`: `n_Bi = R_WBi.T @ n_W`, `d_Bi = d_W - n_W.T @ p_WBi`.
2. Rotation by Wahba on the pairs `n_Bi -> n_Pi`, equal weight per hold, SVD, `det = +1`
   (flip the smallest singular vector if the determinant is negative).
3. Stack `N = [n_Pi.T]` and solve `N @ t = d_P - d_B` by least squares.
4. Report normal-angle residuals `degrees(arccos(clip(n_Pi . (R @ n_Bi))))` and offset residuals
   `n_Pi . t - (d_Pi - d_Bi)` separately.

Closed form only. Do **not** add a nonlinear refinement in build 1. State in `fit.json.notes` that
the closed-form normal solution is the maximum-likelihood estimate for isotropic normal noise and
that translation is then exact and linear given the rotation.

### `validation.json`

```json
{"held_out": {"normal_deg_max": 0.0, "offset_median_mm": 0.0, "offset_max_mm": 0.0,
              "floor_ball_max_mm": 0.0},
 "bootstrap": {"draws": 2000, "translation_95_radius_mm": 0.0, "rotation_95_deg": 0.0},
 "leave_one_out": {"translation_max_mm": 0.0, "rotation_max_deg": 0.0},
 "group_fits": {"pilot": {...}, "repeat2": {...}, "repeat3": {...}, "all": {...}},
 "sensitivity": [{"parameter": "floor_offset_mm", "delta": 3.0,
                  "translation_mm": 0.0, "rotation_deg": 0.0}],
 "propagation_2m": {"translation_mm": 0.0, "rotation_deg": 0.0, "radius_mm": 0.0},
 "gates": {...}, "failures": [], "outcome": "..."}
```

Predicted sole plane in the world from a candidate `(R, t)` at a posture with body pose
`(R_WB, p_WB)` and sole plane `(n_P, d_P)`:

```text
n_W = R_WB @ R.T @ n_P
d_W = d_P + n_W . p_WB - n_P . t
```

Bootstrap resamples **whole holds**, never individual frames. Perturbations to sweep: floor offset
±3 mm along `n_W`, ball radius ±2 mm, a common sole offset ±5 mm, and a joint bias of ±0.3 deg on the
two ankle pitch and two ankle roll joints. Label the random confidence interval separately from these
systematic sensitivities, and label an unbounded systematic `unknown`.

### Outcome labels

Exactly these four, in this precedence:

1. `reject_data` — any accepted-record gate fails, or the floor fit fails (including
   `too_few_placements`).
2. `insufficient_excitation` — `rank_N < 3` or `condition_N > 30` or a non-positive rotation-
   information eigenvalue.
3. `model_consistent_candidate` — fit and held-out validation pass, systematic bounds incomplete.
4. `candidate_for_adoption_review` — all checks pass with a stated uncertainty budget.

`rank_N` counts singular values above `rank_tol * s_max`, with `rank_tol = 1e-3` as a keyword
default recorded in `fit.json`. The rank tolerance must never decide the verdict alone: the outcome
fires on `rank_N < 3` **or** `condition_N > 30`, independently. A posture set that drifts by a few
hundredths of a degree is numerically full rank under the default numpy tolerance and is still one
posture in practice; the condition number is the honest statement about it.

## 6. Gates (frozen for build 1)

Parent-plan values, with the three revisions marked. Every gate is a keyword argument with the value
below as the default, so a documented revision never needs a code edit.

| check | value | source |
|---|---|---|
| accepted interval | ≥ **3.0 s** and ≥ 200 distinct `frame_id` values among rows with `robot_valid = 1` | **revised, see below** |
| valid tracking, both bodies | ≥ 90 % of delivered frames in the interval | parent plan |
| encoder completeness | all 12 leg joints, no dropped group | parent plan |
| encoder association | nearest complete leg sample within 50 ms | parent plan |
| encoder completeness | `max_dropped_groups = 0` | parent plan |
| encoder stream gap | **reported as `max_leg_sample_gap_ms`, not gated** | **see below** |
| stationary body position | range ≤ 3 mm per axis | parent plan |
| stationary body orientation | range ≤ 0.2 deg | parent plan |
| stationary joints | range ≤ 0.2 deg per leg joint | parent plan |
| stationary ball | range ≤ 3 mm per axis, **floor placements only**; reported for pose records | parent plan |
| floor geometry spread | second/first singular-value ratio ≥ 0.25 | parent plan |
| floor placements | ≥ 3, else `too_few_placements` | **new, see below** |
| floor fit | rms ≤ 3 mm, every reserved point ≤ 5 mm | parent plan |
| surface repeat, `floor_end` | mean offset change ≤ 3 mm, normal change ≤ 0.1 deg | parent plan |
| left/right sole normals | ≤ **1.0 deg** | **revised twice, see below** |
| sole plane offset, left vs right | ≤ **5 mm** | parent plan |
| hold-to-hold plane variation | ≤ **0.1 deg** and ≤ **1 mm**, peak-to-peak across the sampled interval | **new, see below** |
| identifiability | rank 3 and condition ≤ 30 | parent plan |
| held-out posture normals | every residual ≤ 0.25 deg | parent plan |
| held-out posture offsets | median ≤ 5 mm, max ≤ 10 mm | parent plan |
| held-out floor-ball distance | ≤ 10 mm | parent plan |
| repeatability targets | 95 % translation radius ≤ 10 mm, rotation ≤ 0.5 deg | parent plan |

**Revision 1, left/right normal gate 0.25 → 0.5 → 0.8 → 1.0 deg, 2026-11-10 (+08).** Measured on
24 real holds from one session in damping mode with a harness: `0.26` to `0.81 deg`, and the floor
survey's own standing posture, where the robot never changed pose, measures **`0.8078 deg` in eight
consecutive records**. Below about 1.0 deg the gate cannot separate a good hold from the robot's own
scatter, so it is now a gross-failure detector: the original three attempts at `0.909`, `0.954` and
`1.334 deg` are the only holds it would have questioned. The residual left/right term is carried as a
systematic in the uncertainty report, not absorbed. The original text follows:

**Revision 1a, left/right normal gate 0.25 → 0.5 deg.** The only real flat-footed record available
(`frametest2`) measures **0.302 deg** between the two pad planes. The pad set is rigid, so this number
is a model-versus-real-foot difference or a genuine uneven contact, and neither is resolved. Keeping
0.25 deg would reject every real record. The value is recorded per hold and reported, not hidden.

**Revision 2a, minimum interval 4.0 → 3.0 s, 2026-11-10 (+08).** An 8 s floor placement records
about **7.03 s** of mocap because the logger starts before the first frame arrives, so the plan's 2 s
trim at each end leaves **3.03 s**, below the original 4 s gate, while still holding about **280
frames**. The 200-frame gate and the stationarity gates already guarantee the sample count and the
quiet hold, so the duration gate is 3.0 s. Pose records are unaffected: 12 s records trim to about
7.0 s.

**Revision 3, ball stationarity scope.** The parent plan states the ball gate "within a
floor-placement interval". The ball is a drift monitor during posture holds, not a measurement input,
so the gate applies to `floor_fit`, `floor_check` and `floor_end` only. For pose records the range is
reported in `postures.csv` and does not reject the record. The valid-tracking gate still covers
pose records.

**Revision 4, within-hold plane variation.** The parent plan's stability gate covers the body and the
joints. Because the plane is derived from the joints, its own variation is the quantity that matters
and it must be measured, not assumed. `normal_var_deg` and `offset_var_mm` are **peak-to-peak**
(`max - min`) across the sampled poses, matching the `pad_spread_mm` convention. Peak-to-peak is the
strict reading of "variation across the interval" and is twice the maximum-deviation measure.

**Encoder stream gap is reported, not gated.** The association gate already bounds a stream hole:
at 444 Hz a 100 ms hole puts the nearest complete sample about 50 ms away and fails association. An
extra gate on consecutive-sample spacing would reject records the contract gate accepts, so
`max_leg_sample_gap_ms` stays a measurement in `postures.csv`.

**Plane instability has its own reason.** A hold that passes the body and joint gates but whose plane
moves more than the variation gate is rejected as `plane_unstable`, not `contact_disagree`. Stage B
maps that reason into `reject_data`.

## 7. Fixtures (measured by the parent before this build)

Computed from `frametest2` with the 12-joint median pose, base at the identity, pad-only plane:

| quantity | value |
|---|---|
| pelvis joint pose | left ankle pitch `-40.907 deg`, left ankle roll `+0.214 deg`, right ankle pitch `-45.378 deg`, right ankle roll `-1.247 deg` |
| left pad normal in P | `[-0.154453, -0.024568, 0.987695]` |
| right pad normal in P | `[-0.150255, -0.027713, 0.988259]` |
| left plane `d_P` | `-0.566489` m |
| right plane `d_P` | `-0.567946` m |
| left/right normal difference | `0.3023 deg` |
| left/right offset difference | `1.456 mm` |
| within-foot pad spread | `0.0 mm` peak-to-peak (rigid, by construction) |
| common 20-pad plane normal | `[-0.152877, -0.029572, 0.987803]` |
| common plane `d_P` | `-0.567281` m, `8.958 deg` from the pelvis z axis |
| common-plane pad spread | `0.877 mm` peak-to-peak; `0.251 mm` rms |
| zero pose, base at identity | pad plane normal `[0,0,1]`, `d_P = -0.66995 m`, left = right, spread `0.0` |
| frametest2 trimmed interval, 2 s trim each end | `765` mocap frames, `6.949 s`, `3449` complete leg samples |
| frametest2 trimmed ranges | body `0.048 / 0.127 / 0.042 mm`, orientation `0.0449 deg`, joints `0.011 deg`, ball `0.088 / 0.091 / 0.101 mm` |
| non-pad spheres in P | `-0.5412` and `-0.4975` m (left), `-0.5633` and `-0.5195` m (right) |
| ball in P, shipped transform | `[2.0713, -0.8355, -0.2320]` m, spread `0.58 / 1.41 / 1.07` mm |
| ball surface above the pad plane | `+12.66 mm` at a `2.268 m` lever |

The last row is why the pads matter: the mesh-band plane in the older one-pose check gives
`+27.0 mm` on the same record. The two planes differ by `1.635 deg`, and that is 14 mm at a 2.3 m
lever. Both pass the 36 mm allowance, but the margin differs by more than a factor of two.

A symmetric zero pose gives `0.0 deg` left/right, so the model itself is not asymmetric.

## 8. Required tests

`tools/tests/test_mocap_sole_plane.py`:

1. `test_pad_set_is_ten_per_foot_and_coplanar`
2. `test_zero_pose_plane_is_negative_pelvis_z` — normal `[0,0,1]` to 1e-6, offset
   `-0.66995 m` to 1e-4, left and right identical, within-foot spread `0.0`.
3. `test_measured_pose_matches_fixture` — the section 7 numbers, tolerances 1e-5 on the normals,
   1e-5 m on the offsets, 1e-3 deg on the difference.
4. `test_missing_joint_is_an_error` — 11 of 12 joints raises, never `0.0`.
5. `test_non_finite_value_rejected`
6. `test_zero_quaternion_rejected`
7. `test_invalid_ball_row_is_not_zero` — a `"0"` row must not contribute a point.
8. `test_interval_uses_samples_not_last_row` — a ramped joints file whose last row differs from the
   interval median; assert the plane follows the interval and differs from the last-row result.
9. `test_encoder_gap_rejected` — a 200 ms hole gives `encoder_gap`.
10. `test_shift_test_recovers_injected_delay` — build two synthetic streams, inject 50 ms, assert the
    `--shift-ms` test finds it and that a clean stream reports 0.
11. `test_contact_disagreement_rejected` — differ one ankle pitch by 2 deg, expect
    `contact_disagree` and the measured angle in the reason payload.
12. `test_frametest2_accepted` — accepted, `lr_normal_deg` ≈ 0.302, common normal matches 7,
    `normal_var_deg` and `offset_var_mm` are peak-to-peak and far inside 0.1 deg and 1 mm.
13. `test_calib_flange_planes_agree` — ten `p01..p10` **plane computations succeed** and their common
    normals agree to 0.1 deg across the ten records (same posture). These records are about 2 s long,
    so they cannot pass the 4 s interval gate; the test therefore calls `accepted_interval` with
    `min_duration_s=0.0` and says so in its docstring. "Accepted" in this test means the geometry is
    computable, not that the record is fit-eligible.
14. `test_frametest_untracked_ball_rejected` — `frametest` gives `tracking_low` or `no_interval`, not
    a fit from zero positions.

`tools/tests/test_mocap_pelvis_fit.py`:

1. `test_recovers_known_transform` — synthetic 15 holds, 5 distinct normals, noiseless; `R` and `t`
   recovered to 1e-8.
2. `test_hold_order_does_not_matter` — shuffled manifest gives the same `R` and `t` to 1e-12.
3. `test_determinant_is_positive` — a reflected normal set cannot produce `det = -1`.
4. `test_fixed_pose_is_insufficient_excitation`
5. `test_pure_yaw_is_rank_one`
6. `test_pitch_only_leaves_one_translation_free` — rank 2, label `insufficient_excitation`.
7. `test_floor_plane_radius_sign` — a ball centre `r` above the surface; a sign error changes the
   offset by `2r`, so the test fails loudly.
8. `test_floor_reserved_point_rejects` — perturb one reserved placement by 10 mm.
9. `test_quaternion_convention_is_xyzw` — a `w`-first array interpreted as `xyzw` changes `R` by a
   measurable angle; assert the xyzw path explicitly.
10. `test_offset_residual_matches_plane_equation` — `n_P . t - (d_P - d_B)` ≈ 0 and a sign flip of
    `n_B` breaks it.
11. `test_bootstrap_resamples_holds_not_frames`
12. `test_sensitivity_perturbations_are_reported` — every section 5 perturbation appears in
    `validation.json`.
13. `test_outcome_precedence` — each of the four labels is produced by its own fixture.
14. `test_json_schema_keys` — every key in sections 5 is present, including the two names the
    controller reads, `rank_tol`, and the `floor_end` block.
15. `test_real_records_are_rejected_as_insufficient_excitation` — two cohorts, both must decline.
    (a) The real records: a session of symlinks to `calib_flange/p01..p10` plus `frametest2` has one
    floor placement, so expect `outcome == "reject_data"` with `floor_plane.json.reject_reason ==
    "too_few_placements"`. **Do not override the spread gate to force a fit.** (b) A synthetic
    session with three or more floor placements and one posture must give
    `outcome == "insufficient_excitation"` with `rank_N == 1` at `rank_tol = 1e-3` and
    `condition_N > 30`. Pass `min_duration_s=0.0` in (a) and state it; the fixture cohort is 2 s per
    record. This is the most important pair of tests in build 1.
16. `test_floor_needs_three_placements` — one and two placements give `too_few_placements`, and the
    spread gate is never bypassed.
17. `test_floor_end_drift_rejected` — a 4 mm offset drift or a 0.2 deg normal change in `floor_end`
    fails the surface-repeat gate while `reserved` still passes.

Tests use pytest, `sys.path.insert(0, ...parents[1])`, and import the module by file name, matching
`tools/tests/test_mocap_calibrate.py`. No network. No robot. Fixtures that need MuJoCo load the
controller XML from `X2_REPO` or `~/projects/x2_docker`.

`pad_spread_mm` means the **peak-to-peak** residual of the pad points against the fitted plane. The
within-foot value is therefore zero and the common-plane value is `0.877 mm` on `frametest2`.

**Search scope.** This repository holds `build/`, `install/`, `third_party/` and `logs/` trees.
Never run a recursive search from the repository root. Scope every `grep` or `find` to `tools/`,
`docs/`, `sim_model/x2tennis/` or an explicit file list.

## 9. Human checks before handover

```bash
cd /home/agiuser/projects/x2_docker
python3 -m pytest tools/tests/test_mocap_sole_plane.py -x -q
python3 -m pytest tools/tests/test_mocap_pelvis_fit.py -x -q
python3 tools/mocap_sole_plane.py --log ~/data/mocap_probe/frametest2
python3 tools/mocap_pelvis_fit.py synthetic --out /tmp/mocap_fit_synthetic
```

The `synthetic` command must print the recovered versus the injected transform and the outcome label,
and must exit non-zero if recovery exceeds 1e-6.

## 10. Definition of done

1. Both test files pass with no skips that hide a missing record; a missing record is a skip with a
   reason naming the path.
2. The two module files exist, are importable, and contain no `TODO` and no placeholder.
3. Every JSON key in section 5 is produced on the synthetic session.
4. The real-record cohort returns `reject_data` with `too_few_placements`; the synthetic
   single-posture cohort returns `insufficient_excitation` with `rank_N = 1` at `rank_tol = 1e-3` and
   `condition_N > 30`.
5. Every gate value in section 6 is a keyword default, and `fit.json` records the gate values used.
6. A short `docs/reports/` note is **not** written in build 1. The parent writes it after acceptance.

The `candidate_for_adoption_review` label needs a measured ball-centre offset. In build 1 only the
Python API can supply it; the CLI has no flag for it. That is intentional: the offset test (defect
6.5 of the handover) does not exist yet, so a CLI flag would invite an unsupported number.

## 11. Open decisions for the operator

| id | decision | needed by |
|---|---|---|
| D1 | Are the 10 pad spheres the real contact surface? **Answered 2026-11-10 (+08): yes.** The operator measured the real foot: the sole plane is 68 mm below the ankle-roll joint axis and the pad footprint matches the model's 204 mm x 120 mm. No sole-thickness correction is added. | closed |
| D2 | Accept the 0.5 deg left/right normal gate revision? **Answered 2026-11-10 (+08): yes, 0.5 deg.** A pilot hold above 0.5 deg is still reported before any fit. | closed |
| D3 | Can a hand-held robot hold 3 mm and 0.2 deg for 8 s? **Answered 2026-11-10 (+08):** the operator has a safety harness and poses the robot by hand in damping mode. The harness must stay a catch, not a load path. | closed |
| D4 | Joint mode used while posing by hand. **Answered 2026-11-10 (+08): damping.** The sensitivity study uses a joint-bias perturbation of 0.3 deg, not 0.1 deg, because a damped robot sags under gravity. | closed |

The session procedure is [`../operator/RUN-MOCAP-PELVIS-SESSION.md`](../operator/RUN-MOCAP-PELVIS-SESSION.md).
