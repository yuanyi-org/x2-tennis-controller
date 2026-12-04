# Plan: a selectable ball source — OptiTrack motion capture or head stereo

Status: **approved, not implemented**. The operator answered the six open decisions on 2026-11-09
(+08); see section 7. Nothing in the controller is changed by this document yet.

Date: 2026-11-09 (+08). Measurement inputs are from the same day: the frame calibration
(`../reports/REPORT-mocap-frame-calibration.md`) and the mocap latency run `20261109T100134Z`.

## 1. What exists today

| piece | file | behaviour |
|---|---|---|
| provider | `src/ball_observation_provider.cc` | subscribes one `geometry_msgs/PointStamped`, keeps the newest valid sample forever, retains 3 samples with an age each, refuses an older stamp, treats a >1 s backwards jump as a publisher restart (new epoch, history dropped) |
| frame conversion | `src/tennis_frame.cc` | `camera_point_to_pelvis`, `camera_point_to_plate`: camera optical → `head_pitch_link` by the fixed `kCameraMount*`, then FK over the measured head and waist hinges |
| observation fill | `src/hardware_observation.cc` | `FillBallPosTerm` (`ball_pos`, 105-wide) and `FillBallHistoryTerm` (`ball_hist_pelvis`, 112-wide), joints taken at the sample's own capture stamp from the measured-joint ring |
| config | `src/hardware_config_ball.cc` | `hardware.ball_observation` = `topic`, `require_ready`, `log_joint_history`; unknown keys refused |
| engagement gate | `src/policy_family_tennis.cc` | refuses to engage until `HasValue()` |

The published stereo contract is documented in `ball_observation_provider.h` and must not be
weakened: **no age limit**, the newest estimate is reused indefinitely, an absent message is the
only "no estimate" signal.

## 2. Two measured facts that decide the design

**(a) The mocap stamp is in a foreign clock domain.** A captured frame carries
`motive_timestamp_s = 1989.54` (Motive's own uptime) and `received_at_unix_ms` on the upstream
relay host, which is 869-885 ms behind the robot clock and not stable to better than ~15 ms. The
existing age rule is `node ROS now - capture_stamp`; applied to a Motive uptime it produces a
number with no meaning. **The mocap source must therefore restamp at receipt** with
`CLOCK_MONOTONIC_RAW`, and place the capture instant by subtracting a configured offset. The
Motive stamp is still read and kept for ordering and dropout detection.

**(b) The mocap already answers in the pelvis frame.** The rigid body `robot-234` is bolted to the
pelvis, so the ball centre transforms by one measured rotation and one translation:

    p_pelvis = R_body_to_pelvis * R_body_to_world^T * (p_ball_world - p_body_world) + t

No camera mount, no head or waist hinge, no joint FK, and no use of the 25-33 mm camera-mount
ambiguity or the 0.6 m lever that dominates the stereo error. That independence is the reason to
add this source at all. Consequence: the conversion that the adapter performs must be **skipped**
for a mocap sample, so a sample has to declare which frame it is in.

The measured 39 mm floor offset does not enter: ball and body are in the same mocap world, so it
cancels. It matters only for absolute heights.

## 3. What the measured latency is, and where it goes

The measurement (run `20261109T100134Z`) is **-20.5 ms envelope / +18.6 ms regression**, stated in
the report as "the capture reaches the robot about 20 ms after the encoder stream". That is a
**difference of path delays**, not an absolute capture latency, and it is exactly the correction
this source needs: to pair the ball with the joints of the same physical instant, a mocap sample
must be treated as 20 ms older than its receipt.

    capture_stamp = receipt_stamp - capture_offset_s

with `capture_offset_s` read from config (default 0.020), documented in the config comment as a
differential correction with the run id that produced it. A re-measurement replaces the number; no
code change.

## 4. Design

### 4.1 One seam, two implementations

New `include/x2_rl_deploy_controller/ball_source.h`: an abstract `BallSource` with the four methods
the rest of the code already calls - `HasValue()`, `Latest()`, `History()`, `ResetHistory()` - plus
`stats()`. `BallObservationProvider` (stereo) and `MocapBallProvider` (mocap) implement it.
Call sites change type only:

* `hardware_runtime.h`: `std::unique_ptr<BallSource> ball_provider_`;
* `hardware_observation.cc`: `FillBallObservationTerm(..., const BallSource*, ...)`.

`BuildManagerObservation` is at its allowlisted size of 241 lines and **must not gain a line**, so
the seam keeps the call's arity unchanged. That is a hard constraint, not a preference.

### 4.2 One store, so both sources behave identically

New `ball_sample_store.{h,cc}`: extract the accepted-sample, epoch, history and age logic from
`BallObservationProvider::Impl` verbatim. Both providers then share the ordering, restart and
reuse rules instead of growing two versions of the hard-won part. The stereo behaviour must not
change: its existing tests are the guard.

### 4.3 A sample declares its frame

`BallObservation` gains `enum class BallFrame { kCameraOptical, kPelvisBody }`. `tennis_frame.h`
gains `ball_point_to_pelvis` and `ball_point_to_plate`, which return the point unchanged for
`kPelvisBody` and run the existing FK chain for `kCameraOptical`. `FillBallPosTerm` and
`FillBallHistoryTerm` change one line each (the call). A frame the term cannot honour is still a
refusal, never a silently wrong measurement.

### 4.4 The two new units

* `mocap_ball_adapter.{h,cc}` - **pure, ROS-free, no node**: `MocapBallConfig` (rotation, translation,
  ball/body names, `capture_offset_s`) and `MocapFrame` (decode one JSON payload; validate
  `schema_version`, both bodies present, `tracking_valid`, finite values) and
  `MocapPointToPelvis(...)`. JSON is parsed with **yaml-cpp**, already a dependency and already
  used for config; no new library, and JSON is a YAML subset. The captured frame
  `~/data/mocap_probe/frames_one.json` is the test fixture.
* `mocap_ball_provider.{h,cc}` - the `std_msgs/String` subscription (`std_msgs` is already a
  dependency), decode, then hand the point to the shared store. Reader depth 1, best effort: a
  queued frame is older than the one behind it, and the 180 Hz source thins to ~115 Hz.

### 4.5 Config

```yaml
hardware:
  ball_observation:
    source: mocap                 # mocap | stereo; default stereo = today's behaviour
    require_ready: true
    log_joint_history: false
    stereo:                       # refused unless source: stereo
      topic: /x2/tennis/ball_camera
    mocap:                        # refused unless source: mocap
      topic: /optitrack/frames
      robot_body: robot-234
      ball_body: Tennis_10MK
      capture_offset_s: 0.020
      rotation_body_to_pelvis_rpy_deg: [-9.389553, 3.897788, 97.335440]
      translation_body_origin_in_pelvis_m: [0.0091, -0.0289, 0.0013]
```

Rules, all refusing rather than ignoring:

* the sub-block that does not match `source` is an error, so a leftover block cannot look wired;
* a rotation that is not orthonormal within 1e-6, or whose determinant is negative, is an error: a
  wrong transform is a silent wrong measurement, the same principle the frame check already uses;
* the legacy flat `topic:` is accepted only with `source` absent or `stereo`, and refused under
  `mocap`; the shipped `x2_tennis_hardware.yaml` therefore keeps working unchanged;
* the rotation and the translation are **required** under `mocap`.  Neither has a code default: the
  values above are one robot at one marker mounting, and a wrong transform is a wrong measurement;
* `mean_error_m` is absent from the config on purpose (decision 2), and a key for it is refused;
* no age key, for the reason `ball_observation_provider.h` already gives.

### 4.6 Evidence

Manifest: `ball_observation_source`, `ball_observation_topic`, the rotation and translation actually
used, and `capture_offset_s`. Counters: frames received, accepted, dropped frame ids, invalid
tracking, decode failures. The delivered rate is 63.7-65.9 % of the source's frame ids, so a silent
loss must be visible rather than inferred.

## 5. Work order

1. This plan, and a row in `docs/README.md`.
2. `BallFrame` plus `ball_point_to_pelvis`/`ball_point_to_plate` in `tennis_frame`; tests, no ROS.
3. Extract `BallSampleStore` from the stereo provider; its 3 existing behaviours re-tested unchanged.
4. `MocapBallConfig` parsing and the adapter; tests against the captured frame fixture.
5. `MocapBallProvider`; tests for accept, dropout, invalid body, out-of-order, epoch, decode failure.
6. The config block and its parse tests, both sources and every refusal.
7. Wire the seam in `ConstructRuntime` plus the manifest fields; `./build_controller.sh sim --test`.
8. **End-to-end in sim with a replay publisher**: a tool replays the captured mocap frames on
   `/optitrack/frames` at the delivered rate while the sim runs with `source: mocap`, and the
   ball-in-pelvis value the controller logged is compared with the value the replay published. This
   is the only check that catches a transposed rotation or a sign error before the robot.
9. A release bundle for `.234`, with `stereo` still the default in the shipped hardware config.

## 6. Risks

| risk | control |
|---|---|
| Extracting the store changes the tested stereo path | behaviour must be identical; the existing provider tests are the gate and are not edited to pass |
| `BuildManagerObservation` at 241 allowlisted lines | the seam keeps the callee's arity; the gate is the check |
| `LoadHardwareConfigBase` at 924 allowlisted lines | all new parsing stays in `hardware_config_ball.cc` |
| yaml-cpp as a JSON parser | the real captured payload, a truncated one and a wrong-type one are all tests |
| QoS mismatch with the relay bridge | read the bridge's publisher QoS on the robot first; last time a RELIABLE subscriber matched nothing, and a best-effort subscription matches either |
| 35 % of frames never delivered | `frame_id` gap counting, reported not hidden |
| the measured transform belongs to one marker mounting | required in config, no code default, recorded in the manifest, and a test pins the rpy convention |

## 7. Decisions (answered by the operator, 2026-11-09 +08)

1. **Age gate: none.** The documented "reuse forever, no age limit" contract stands for both
   sources. Add counters and one warning line, no gate.
2. **`mean_error_m` is not used at all** - not read from the payload, not thresholded, not averaged.
   It is a rigid-body fit residual, so on a moving ball it measures the solver's fit, not the
   ball's position, and a threshold on it would couple this source to something that does not mean
   what it looks like. A frame is refused on `tracking_valid`, finite values, a present body and a
   non-increasing `frame_id` only.
3. **Ball body: `Tennis_10MK`.**
4. **Config only.** No runtime key; a run's evidence never mixes sources.
5. **The 105-wide `ball_pos` export is fed too**, through pelvis to plate forward kinematics.
6. **Latency: 0.020 s**, the measured differential. Replaced by a config edit after a better
   measurement, never by a code change.

### 7.1 The rotation convention is pinned

`tools/mocap_calibrate.py` writes its rotation as `(roll, pitch, yaw)` composed
`R = Rz(yaw) * Ry(pitch) * Rx(roll)`. The controller already composes the same way in
`x2::tennis::urdf_rpy_to_quaternion` (`about_z * about_y * about_x`), so the measured values are fed
straight in and no new convention is introduced. This is pinned by a test: the exact rpy below must
reconstruct the exact matrix below within 1e-5.

    rpy deg  (-9.389553319976487, 3.897787736418677, 97.335440038706)
    R        [-0.127382784255, -0.977111267724, -0.170373697393]
             [ 0.989521493039, -0.136966852638,  0.045686935679]
             [-0.067976768744, -0.162768706348,  0.984319819543]
    t (m)    (0.0091, -0.0289, 0.0013)

The shipped config carries 6 decimal places. Two decimal places would cost 8.4e-5 of matrix error,
about 0.08 mm at 1 m, which is negligible against the 6.5 mm tape residual but costs nothing to
avoid.
