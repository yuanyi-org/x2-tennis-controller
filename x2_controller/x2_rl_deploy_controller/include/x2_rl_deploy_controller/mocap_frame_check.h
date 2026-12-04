#pragma once

// Operator-triggered self-check of the configured motion-capture body -> pelvis transform.
//
// While the robot stands still, the configured transform predicts where the floor is in the
// capture world.  If that prediction disagrees with gravity, the calibration or the mounting has
// moved, and every ball position the policy reads is wrong by the same amount.  This unit measures
// that disagreement so the operator sees it in the run's log; it never changes a mode, a latch or
// a command.
//
// The measurement is NOT automatic.  It runs only when the operator presses 'c' in the a+3 standing
// lane, and it measures for `measure_duration_s` once, counting every control tick of that window as
// passed, failed or skipped.  No key means no measurement, so a standing run that never asks for it
// spends nothing on the check.
//
// The maths is the INVERSE of the calibration's forward relation.  For one foot:
//
//   R_f, p_f   the foot body's orientation and origin in the PELVIS frame (forward kinematics)
//   n_P        = R_f * sole.normal                    the sole plane normal in the pelvis frame
//   d_P        = n_P . p_f + sole.offset              its offset in the pelvis frame
//   n_W        = R_body * R^T * n_P                   predicted world floor normal
//   d_W        = d_P + n_W . c - n_P . t              predicted world floor offset
//
// with the live body pose `(R_body, c)` in the capture world and the configured body -> pelvis
// transform `(R, t)`.  The calibration's forward relation is `n_P = R * R_body^T * n_W` and
// `d_P = d_W - n_W . c + n_P . t`, so this unit checks exactly the transform the ball source uses.
// Nothing here assumes the pelvis is upright: the foot poses come from the measured hinges and the
// world attitude comes from the measured body orientation.
//
// This file is pure: no ROS, no node, no clock and no logging.  `CheckMocapFrame` is stateless;
// `MocapFrameCheckWindow` owns the only state - the open window's counts, measured on the caller's
// monotonic tick stamps, and the report of the window that closed last.
//
// The checker walks only the two leg chains and the two generated sole planes, never the 33-body
// forward kinematics, and it allocates nothing on its normal path.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/x2_body_kinematics.h"  // NamedJointValue

namespace x2::d5
{

struct RobotBodyPose;

/// The limits of the self-check.  Every field except the two transform arrays is a YAML key of
/// `hardware.ball_observation.mocap.frame_check`; the two transform arrays are the SAME already
/// parsed `hardware.ball_observation.mocap` values the ball source converts with, copied here at
/// startup so the checker and the source cannot use different transforms.
struct MocapFrameCheckConfig
{
  bool  enabled{true};
  /// A leg hinge at or below this speed keeps the robot "standing still"; any faster hinge means
  /// the pose is moving and is not measured.
  float rest_joint_speed_rad_s{0.1F};
  /// The worst foot's predicted floor normal may be at most this far from +Z.
  float max_normal_deg{1.0F};
  /// The worst foot's predicted world floor offset may differ from `expected_floor_offset_m` by at
  /// most this much, in millimetres.
  float max_offset_mm{10.0F};
  /// The two feet's sole normals in the pelvis frame may differ by at most this much; beyond it the
  /// pose is not measurable (one foot is not flat, or the model does not match the robot).
  float max_sole_spread_deg{2.0F};
  /// The capture world's floor plane offset: the mat's height above the mocap origin.
  float expected_floor_offset_m{0.01008F};
  /// How long one 'c' measurement runs.  Every control tick inside the window is counted once.
  float measure_duration_s{1.0F};
  /// A body pose older than this is not measurable; the tick is counted as skipped.
  int   max_pose_age_ms{100};

  /// The measured body -> pelvis transform, degrees and metres.  The rotation convention is the
  /// package's one rpy convention (`x2::tennis::urdf_rpy_to_quaternion`, R = Rz * Ry * Rx), the
  /// same one the mocap ball adapter composes.
  std::array<double, 3> rotation_body_to_pelvis_rpy_deg{};
  std::array<double, 3> translation_body_origin_in_pelvis_m{};
};

/// One tick's decision, plus the numbers the operator line quotes.
struct MocapFrameCheckResult
{
  bool  ran{false};
  bool  passed{false};
  float normal_deg{0.0F};      ///< worst foot, degrees from +Z
  float offset_mm{0.0F};       ///< worst foot, signed: predicted minus expected
  float sole_spread_deg{0.0F};
  /// Why it did not run, or the first gate that failed.  A geometric gate uses a short category;
  /// a missing or unusable hinge carries the forward-kinematics reason that names it, so only the
  /// failure path of the checker can allocate.
  std::string reason;
};

/// Check one body pose against the configured transform and the measured leg pose.
///
/// Refuses to run (`ran = false`) when the configuration is unusable (non-finite transform,
/// rotation not orthonormal to 1e-3 or determinant not +1 to 1e-3), when the body pose is absent or
/// non-finite, when a leg hinge is missing/repeated/non-finite, when a leg hinge moves faster than
/// `rest_joint_speed_rad_s`, or when the two sole normals disagree by more than
/// `max_sole_spread_deg`.  A refusal is not a failure: the caller must not count it.
///
/// Otherwise `passed` is the conjunction of the normal and offset gates on the WORST foot.  The
/// config's `enabled`, `measure_duration_s` and `max_pose_age_ms` are the window's and the wiring's;
/// this function reads only the rest speed and the four geometric limits.
MocapFrameCheckResult CheckMocapFrame(const std::vector<x2::kinematics::NamedJointValue> &joint_positions,
                                      const std::vector<x2::kinematics::NamedJointValue> &joint_velocities,
                                      const RobotBodyPose &body,
                                      const MocapFrameCheckConfig &config);

/// The caller-owned gates of one control tick.  The checker owns the leg pose; the wiring owns
/// whether this tick is allowed to count at all, because only it knows the active policy, the ball
/// source and the clock.
struct MocapFrameCheckTick
{
  bool enabled{false};
  bool standing_lane{false};
  /// False when the source has no pose, when the pose is old, or when its age cannot be measured.
  bool pose_available{false};
  int  pose_age_ms{0};
};

/// What one measurement window measured.  `ticks` is always `passed + failed + skipped`, so the
/// three counts can be read without a remainder, and `interrupted` says the window ended early
/// because the lane left the a+3 standing mode.
struct MocapFrameCheckReport
{
  bool  interrupted{false};
  int   ticks{0};
  int   passed{0};
  int   failed{0};
  int   skipped{0};        ///< ran == false: the pose was not measurable on that tick
  float elapsed_s{0.0F};
  float worst_normal_deg{0.0F};
  float worst_offset_mm{0.0F};        ///< signed, the worst foot's prediction minus expected
  float worst_sole_spread_deg{0.0F};
  std::string first_reason;           ///< the first failed tick's gate; empty when none failed
};

/// One requested measurement window.
///
/// `Start` opens the window; `Observe` is then called once per control tick with the runtime's
/// monotonic stamp in nanoseconds and that tick's checker result, and returns true on the tick that
/// closes the window - either because `measure_duration_s` elapsed or because the a+3 lane was left.
/// A tick whose pose is missing, old or unmeasurable is counted as skipped, never as passed: the
/// window reports how the fifty ticks of one second actually went.  Time comes from the caller's
/// stamps, never from a tick count, so a slow control loop reports its real elapsed time.
class MocapFrameCheckWindow
{
 public:
  MocapFrameCheckWindow() = default;
  explicit MocapFrameCheckWindow(const MocapFrameCheckConfig &config);

  /// Replace the configuration and close any open window.  Called once at startup.
  void Configure(const MocapFrameCheckConfig &config);

  /// Open a window.  Returns false when one is already open, so a repeated 'c' cannot restart the
  /// count halfway through and silently truncate it.
  bool Start(std::int64_t now_ns);

  bool running() const { return running_; }

  /// Count one control tick.  Returns true on the tick that closes the window; `LastReport()` then
  /// holds the counts.  Returns false when no window is open, so an idle tick costs one branch.
  bool Observe(std::int64_t now_ns, const MocapFrameCheckTick &tick,
               const MocapFrameCheckResult &result);

  const MocapFrameCheckReport &LastReport() const { return report_; }

 private:
  MocapFrameCheckConfig config_{};
  MocapFrameCheckReport report_{};
  bool                  running_{false};
  std::int64_t          start_ns_{0};
};

/// The runtime's per-process state of the check: the configured limits, the window, and the two
/// joint vectors the control tick fills.  It is a runtime convenience, not part of the maths, and it
/// lives here so the runtime header keeps its line budget; the vectors are sized once at startup,
/// so the 500 Hz path neither allocates nor copies a joint name.
struct MocapFrameCheckState
{
  MocapFrameCheckConfig                        config;
  MocapFrameCheckWindow                        window;
  std::vector<x2::kinematics::NamedJointValue> positions;
  std::vector<x2::kinematics::NamedJointValue> velocities;
  /// True once the first control tick has copied the parsed config and the model joint names.
  bool                                         configured{false};
};

}  // namespace x2::d5
