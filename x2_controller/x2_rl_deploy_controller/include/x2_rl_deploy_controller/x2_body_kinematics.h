#pragma once

// Forward kinematics for the 20 tracked X2 bodies of the frozen D5 world state.
//
// The trained diffusion policy consumes the origins and world linear velocities of 20
// bodies (`diffusion_types.h`, `kBodyCount`).  On hardware those bodies are not
// measured.  They are reconstructed here from the measured hinge positions and
// velocities plus the root state the runtime supplies.
//
// This module is pure: ROS-free, ORT-free and MuJoCo-free.  The link geometry is the
// generated table `x2_body_table_generated.h`, rendered from `x2_body_table.json` by
// `tools/x2_kinematics/generate_cpp_body_table.py`; the reference implementation and its
// MuJoCo validation are in `tools/x2_kinematics/`.
//
// Frame contract (`tools/x2_kinematics/README.md`): the root and every body output are in
// the world frame.  The root angular velocity is the world-frame angular velocity, not the
// body-frame gyro: the caller rotates the measured gyro before it enters `RootState`.

#include <array>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace x2::kinematics
{

/// Number of tracked bodies in the D5 world state, in frozen contract order.
inline constexpr int kTrackedBodyCount = 20;

/// Number of measured hinge joints in the X2 model.
inline constexpr int kJointCount = 31;

/// One measured hinge keyed by its model joint name (for example `left_knee_joint`).
/// The name selects the hinge.  The HAL order, the metadata order and the ONNX metadata
/// order are all different from the model order and must not be used as an index.
struct NamedJointValue
{
  std::string name;
  float value{0.0F};
};

/// The world-frame root state.  `orientation_wxyz` is the world-from-root rotation; it is
/// normalized internally, so a yaw estimate composed with an IMU attitude is usable as is.
struct RootState
{
  Eigen::Vector3f position{0.0F, 0.0F, 0.0F};
  Eigen::Quaternionf orientation_wxyz{1.0F, 0.0F, 0.0F, 0.0F};
  Eigen::Vector3f linear_velocity{0.0F, 0.0F, 0.0F};   ///< world frame, m/s
  Eigen::Vector3f angular_velocity{0.0F, 0.0F, 0.0F};  ///< world frame, rad/s
};

/// Origins and world linear velocities of the 20 tracked bodies, in contract order:
/// index 0 is the pelvis (the root body), index 19 is the head pitch link.
struct TrackedBodyState
{
  std::array<Eigen::Vector3f, kTrackedBodyCount> positions{};          ///< world frame, m
  std::array<Eigen::Vector3f, kTrackedBodyCount> linear_velocities{};  ///< world frame, m/s
};

/// The 20 tracked body names in contract order, and the 31 hinge names in model order.
/// The index in these arrays is the index used by `TrackedBodyState`.
const std::array<const char *, kTrackedBodyCount> &TrackedBodyNames();
const std::array<const char *, kJointCount> &JointNames();

/// Compute the 20 tracked body origins and world linear velocities.
//
/// `joint_positions` and `joint_velocities` must each supply every one of the 31 model
/// hinges by name.  A name that is not a model joint is ignored, so a caller may pass a
/// superset of the HAL joints; a model joint that is absent, non-finite or repeated is
/// refused with a reason that names it.  Root values are refused the same way when they are
/// non-finite, and the root orientation is refused when it is degenerate.
///
/// On success `*out` holds the 20 tracked bodies in contract order.  On failure `*out` is
/// unchanged and `*error` carries the reason.  `error` may be null.
bool ComputeTrackedBodyState(const RootState &root,
                             const std::vector<NamedJointValue> &joint_positions,
                             const std::vector<NamedJointValue> &joint_velocities,
                             TrackedBodyState *out,
                             std::string *error);

}  // namespace x2::kinematics
