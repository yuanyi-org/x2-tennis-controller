#pragma once

// Pure value types for the joint-pose flow policy family: no ROS type, no ONNX Runtime type and
// no project dependency beyond Eigen.  Every other `joint_pose_*` unit includes this header, so
// the dimensions, the channel layout and the two row structs are stated exactly once.
//
// One window is 41 rows of 68 normalized channels: the heading-local root rotation as six matrix
// entries, then 31 joint positions, then 31 joint velocities.  Rows 0..7 are the clean measured
// history, row 8 is the generation row, rows 9..40 are the 32 generated future ticks.
//
// Authorities (never re-derive these):
//   mjlab scripts/experiments/joint_space_prepare/prepare.py::segment_windows  channel packing
//     and the heading-local frame (rotate every row by Rz(-yaw(centre row)));
//   mjlab src/mjlab/tasks/tracking/joint_pose/runner.py::sample  the bounded x0 Euler loop.
//
// The tracker this family drives is the reference-free multi-motion teacher export: a 226-wide
// observation = command 62 + motion_lookahead 62 + motion_anchor_ori_b 6 + base_ang_vel 3 +
// joint_pos 31 + joint_vel 31 + actions 31.  The denoiser never produces an action.

#include <array>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace x2::joint_pose
{
// ---------------------------------------------------------------------------
// Frozen dimensions
// ---------------------------------------------------------------------------

inline constexpr int kChannels = 68;    ///< root rotation 6 + q 31 + dq 31
inline constexpr int kWindowRows = 41;  ///< 8 past + current + 32 future
inline constexpr int kPastSteps = 8;    ///< clean measured history rows, 0..7
inline constexpr int kCurrentRow = 8;   ///< generation row
inline constexpr int kFutureSteps = 32; ///< future ticks after the generation row
inline constexpr int kGeneratedRows = 33;  ///< rows 8..40, the sampled block
inline constexpr int kJointCount = 31;
inline constexpr int kActionDim = 31;
inline constexpr int kLookaheadSteps = 10;    ///< tracker preview offset in ticks
inline constexpr int kObservationDim = 226;   ///< the tracker's actor observation width

inline constexpr double kControlPeriodSeconds = 0.02;  ///< 50 Hz

/// Longest regeneration period that still leaves one installed row at `t + kLookaheadSteps`.
/// Row 8 is the generation tick, so the last tick with a full lookahead is generation + 22.
inline constexpr int kMaxRegenerationTicks = kFutureSteps - kLookaheadSteps;  // 22

/// Frozen Euler step count.  There is no runtime override (project decision of record).
inline constexpr int kEulerSteps = 6;

/// Gap between two measured rows above which the history ring is discarded.  The bundle's
/// `defaults.history_gap_ticks` is the same value; this is the default a caller that declares
/// nothing receives.
inline constexpr int kHistoryGapTicks = 2;

// Channel layout, [begin, end) per block.  The six root channels are the first matrix column
// (`m00, m10, m20`) followed by the second (`m01, m11, m21`): the first-column-then-second
// convention of prepare.py `quat_to_6d`, NOT the VAE anchor-error field order.
inline constexpr int kRootRotationOffset = 0;
inline constexpr int kJointPositionOffset = 6;
inline constexpr int kJointVelocityOffset = kJointPositionOffset + kJointCount;  // 37

static_assert(kCurrentRow == kPastSteps, "the generation row follows the clean past rows");
static_assert(kGeneratedRows == kWindowRows - kPastSteps, "rows 8..40 are the sampled block");
static_assert(kFutureSteps == kGeneratedRows - 1, "the generation row precedes the future ticks");
static_assert(kJointVelocityOffset + kJointCount == kChannels, "the channel layout must fill 68");
static_assert(kMaxRegenerationTicks == kGeneratedRows - 1 - kLookaheadSteps,
              "the regeneration period bound follows from the generated span and the lookahead");

/// Measured rows one window encoding consumes: the 8 clean history rows plus the centre row.
///
/// The centre row supplies the heading only.  prepare.py rotates a window by `Rz(-yaw(centre))`
/// where `centre = quat[start + 8]`, and `runner.py::sample` takes exactly 8 clean rows for
/// window rows 0..7, so row 8 is generated and cannot carry the frame.  The frame therefore
/// needs the measured row at the generation tick, which is one row beyond the clean history.
inline constexpr int kMeasuredRows = kPastSteps + 1;

// ---------------------------------------------------------------------------
// Value types
// ---------------------------------------------------------------------------

/// Per-channel z-score of the 68-channel window, copied from the dataset's `projection.npz` by
/// the export tool.  `valid` is set only by a loader that checked every channel.
struct JointPoseStats
{
  std::array<float, kChannels> mean{};
  std::array<float, kChannels> std{};
  bool valid{false};
};

/// One normalized window row.
struct JointPoseRow
{
  std::array<float, kChannels> values{};
};

/// One normalized 41 x 68 window.
using JointPoseWindow = std::array<JointPoseRow, kWindowRows>;

/// One reference row as the tracker consumes it: absolute joint position, absolute joint
/// velocity and the body-to-world orientation of the tracking anchor (`torso_link`).
struct JointPoseFrame
{
  Eigen::VectorXf q{0, 1};
  Eigen::VectorXf dq{0, 1};
  Eigen::Quaternionf anchor{Eigen::Quaternionf::Identity()};
};

/// One measured control-tick sample: the pelvis (root) orientation in the world frame plus the
/// absolute joint state.
struct MeasuredRow
{
  Eigen::Quaternionf root_quat_w{Eigen::Quaternionf::Identity()};
  Eigen::VectorXf q{0, 1};
  Eigen::VectorXf dq{0, 1};
};

/// The three waist hinge indices inside the 31-joint order.  -1 means the name is absent, which
/// every consumer treats as a refusal: the torso anchor cannot be composed without all three.
struct WaistIndices
{
  int yaw{-1};
  int pitch{-1};
  int roll{-1};
};

/// Resolve the waist hinge indices by exact joint name.  A repeated name keeps its last index;
/// `ParsePolicyMetadata` already refuses duplicate joint names, so this never hides one.
inline WaistIndices FindWaistIndices(const std::vector<std::string> &joint_names)
{
  WaistIndices indices;
  for (int i = 0; i < static_cast<int>(joint_names.size()); ++i) {
    const std::string &name = joint_names[static_cast<std::size_t>(i)];
    if (name == "waist_yaw_joint") indices.yaw = i;
    else if (name == "waist_pitch_joint") indices.pitch = i;
    else if (name == "waist_roll_joint") indices.roll = i;
  }
  return indices;
}

}  // namespace x2::joint_pose
