# Root-state estimator: design notes (2026-10-11)

Scope: what the D5 controller actually consumes, and which estimator design the
evidence supports. Input to a design decision. No estimator implemented.

Evidence base: `orchestration/root-state-audit-20261011/`, and the same capture
`/home/agiuser/data/20261011T133324Z_uwb-record/` (103.084 s, recorded during a
VAE tracking run).

## 1. Foot contact: no measurement exists

The question was whether the robot reports which foot is on the ground. It does
not.

| Check | Result |
| --- | --- |
| Topics matching `foot`, `contact`, `force`, `wrench`, `touch`, `tactile`, `pressure`, `gait`, `support`, `stance`, `grf` | only `/aima/hal/sensor/touch_head` (`aimdk_msgs/msg/TouchState`, a head touch sensor) |
| Every `/aima/hal/sensor/*` topic | cameras, lidars, IMUs, `touch_head`, `uwb/status`, `module_info`. No foot or force topic |
| Message definitions containing `contact`, `support`, `stance`, `gait`, `foot` | none. The only files matched were `PmuState` and `TtsPriorityLevel` |
| `McCommonState` fields | header, input source, action info, state. No leg, support, or contact field |
| Other `Mc*` messages | none contains a support/contact/gait field |
| `GetSystemState` timeline in the capture (104 samples) | contains only `cur_state` (`Develop_MC`) and a status value. No gait or contact information |

So contact must be **estimated**, not measured. Every velocity derived from leg
contact inherits that estimate as an input, and its error is not bounded by any
measurement. Scepticism about leg-contact odometry as the primary velocity source
is justified.

One usable partial: `JointStateArray.joints[].effort` is populated with a real
value (`left_hip_pitch_joint`: state `19.12` Nm while the command carries
`effort: 0.0` with `stiffness: 120.0`, `damping: 5.0`). So a measured or
estimated joint torque exists at 500 Hz, and torque-based contact inference is
possible. It remains an estimate.

If contact is used, it should not be a hard binary classification. A soft
weighting, or a contact-aware measurement covariance, avoids the failure mode of
a wrong classification at the exact moment of a step transition.

## 2. Torso IMU: measured quality

Stationary segment (6501 samples, t < 13 s, robot standing).

| Measure | Value |
| --- | --- |
| Stream | 500.00 Hz, 51477 samples, no duplicate timestamps, 2 gaps > 10 ms (largest 12.3 ms) |
| Accelerometer mean | `(0.0775, -0.1167, 9.8071)` m/s^2 |
| Accelerometer noise | per-axis standard deviation 0.0070, 0.0068, 0.0080 m/s^2 |
| Robust noise (MAD x 1.4826) | 0.0071, 0.0068, 0.0077 m/s^2, so the noise is Gaussian without outliers |
| `\|mean a\|` | 9.8081 m/s^2 against `g = 9.8066` |
| Gravity removal residual | 0.0015 m/s^2, using the attitude from the IMU message |
| Gyro bias | -0.000024, +0.000005, -0.000014 rad/s (0.0016 deg/s norm) |
| Gyro noise | per-axis standard deviation 0.0020, 0.0020, 0.0022 rad/s (0.11 to 0.12 deg/s) |
| Impact content | `\|a\|` p99 15.48, max 39.07 m/s^2 (4 g) |

This is a high-quality unit. The bias is small and the noise is low.

### Open-loop double integration, for reference

Acceleration rotated to the world frame with the message attitude, gravity
removed, an oracle bias of 0.00144 m/s^2 removed, trapezoidal integration.

| Window | IMU horizontal displacement | UWB horizontal displacement | Error |
| --- | --- | --- | --- |
| 0 to 13.0 s (at rest) | 0.005 m | 0.053 m (UWB noise) | drift 5 mm in 13 s |
| 14.0 to 31.5 s | 1.170 m | 1.124 m | 4 percent in magnitude |
| 39.5 to 52.3 s | 0.872 m | 1.448 m | 40 percent |

Open-loop integration is not accurate enough on its own. It is accurate enough as
a propagation model between position updates. Bias sensitivity: a bias of
0.01 m/s^2 gives 0.01 m/s and 0.005 m after 1 s, and 0.5 m after 10 s.

### The attitude is the weak link

The capture gives two attitude sources, and they disagree.

| Comparison | Result |
| --- | --- |
| Message attitude against gravity, at rest | consistent to 0.0015 m/s^2 (0.009 deg) |
| Message-attitude yaw over the capture | +17.65 deg net |
| Gyro-integrated yaw over the capture | +27.31 deg net |
| Window 39.5 to 52.3 s | message attitude +11.40 deg, gyro +24.91 deg, UWB -35.28 deg |
| UWB yaw at rest | 10 to 24 deg change per sample while the gyro stays within +/-0.5 deg/s |

The message attitude is sound at rest. Its yaw disagrees with the gyro by about
10 deg over 103 s. The UWB yaw is noise-dominated. The gyro-derived angular
velocity is the most trustworthy rotation signal, provided the gyro axis mapping
is confirmed.

Deriving angular velocity from the message quaternion by differentiation does not
work: at 500 Hz it returns up to 67 rad/s because the attitude is a stepped or
smoothed estimate, not a smooth 500 Hz signal.

Tilt error is the dominant error term. A tilt error of `d` radians injects a
horizontal acceleration error of `g * d`. Over a 0.16 s window that becomes a
velocity error of `g * d * 0.16`. A tilt error of 0.5 deg gives 0.014 m/s; 1 deg
gives 0.027 m/s. Compare with the D5 root-velocity state statistics, whose
standard deviations are 0.303, 0.018 and 0.119 m/s.

## 3. What the D5 controller actually consumes

This changes the requirement, so it was checked in the packer source
(`src/diffusion_numerics.cc:620-634`).

```cpp
hybrid[a]    = R_z(-center_yaw) * (row.root_position        - center.root_position);
hybrid[9+a]  = R_z(-center_yaw) * (row.root_linear_velocity - center.root_linear_velocity);
hybrid[12+a] = R_z(-center_yaw) *  row.root_angular_velocity;
```

The centre row is the newest measured row. Consequences:

1. For the newest row, position and velocity are **exactly zero** by
   construction.
2. The 8 history rows carry only **differences from the newest row**. The model
   never receives an absolute root position or an absolute root linear velocity.
3. Root angular velocity is absolute, but only rotated.
4. The history spans 8 rows at 50 Hz, that is **0.16 s**.

Therefore the estimator requirement is **short-horizon accuracy and internal
consistency**, not absolute accuracy:

- Absolute position drift does not reach the model.
- Absolute yaw does not reach the model, because the same yaw rotates both the
  orientation channel and the position and velocity differences.
- What matters is the error in a position or velocity *difference* over 0.16 s,
  and the tilt error that corrupts it.

Combined with the measured IMU quality, this makes IMU-driven propagation
attractive: over 0.16 s the accelerometer bias contributes about 0.0002 m/s of
velocity error and 0.00002 m of position error, and the noise contributes about
0.001 m/s. The tilt term, at 1.57 m/s per radian of tilt error over 0.16 s,
dominates everything else.

## 4. Recommended design

A Kalman filter is the right structure, but the state choice follows from
section 3.

| Element | Recommendation |
| --- | --- |
| State | position (3), velocity (3), accelerometer bias (3), tilt error (2), gyro bias (3) |
| Propagation | gyro and accelerometer at 500 Hz, `a_world = R * f_body + g` |
| Measurement 1 | UWB `x`, `y` at 1 Hz, noise 0.05 m, with outlier gating and startup-burst rejection |
| Measurement 2 | roll and pitch from gravity, gated on low horizontal acceleration |
| Measurement 3 (optional, later) | yaw from the message attitude, very slow |
| Output | one smooth state at 50 Hz for the packer |
| Contact | not in version 1 |

Design points that the evidence supports:

- **Do not** use contact or leg odometry in version 1. The measurement does not
  exist, absolute velocity is not consumed, and the IMU covers the consumed
  horizon.
- **Do not** feed a 1 Hz staircase to the packer. The differences over 0.16 s are
  what the model reads, so the 50 Hz output must be smooth. This is the main
  argument against a raw finite difference of the UWB pose.
- Reject the first 11 UWB messages, or drop any sample older than the newest
  accepted header stamp.
- Low-pass or reject the accelerometer impacts before integration; the raw
  vertical channel reaches 39 m/s^2.
- Height has no absolute source, because the UWB message is planar. This is
  acceptable for version 1, because only relative height enters the tokens. It
  becomes a problem for any future absolute-position or terrain feature.
- Confirm the gyro axis mapping and the sign conventions before trusting the
  integrated yaw, using a commanded-turn test or the simulation twin.

## 5. Validation without ground truth

There is no hardware ground truth for root velocity. A finite difference of the
UWB pose cannot serve as one: it is dominated by the 5 cm position noise, and its
1 Hz samples cannot resolve a 0.16 s horizon.

Two levels are proposed.

**Level 1, offline on this capture.** Check internal consistency only. The
estimator must stay bounded at rest, its position innovations must pass a
normalised innovation squared gate, and its output must be smooth at 50 Hz. This
proves the filter is well formed. It does not measure accuracy.

**Level 2, simulation twin, where truth exists.** Replay the same motion in
simulation with MuJoCo ground truth, inject the measured IMU characteristics
(bias, noise, 500 Hz rate, impacts) and the UWB characteristics (1 Hz, 0.05 m
noise, startup burst, one long gap), then measure the true error.

The metric should be taken in the space the model consumes: for each of the 167
token channels, the RMS and maximum **normalised** error between the token built
from ground truth and the token built from the estimator. This gives the
tolerance directly, instead of guessing an absolute velocity tolerance. A policy
behaviour check follows: run the policy in simulation with estimator-derived
state and compare tracking against the ground-truth-state baseline.

## 6. Unknowns

- Tilt accuracy during dynamic motion is `not measured`. It is the dominant error
  term. Only the rest case is measured, at 0.009 deg.
- The gyro axis mapping and sign are `not verified` against the robot model.
- The allowed token error is `unknown` until the Level 2 test runs.
- Whether the effort field is a measurement or a model estimate is `unknown`.
- Contact detection quality is `not measured`, and no contact sensor exists to
  validate it against.
