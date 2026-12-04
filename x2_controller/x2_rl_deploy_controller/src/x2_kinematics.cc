#include "x2_rl_deploy_controller/x2_kinematics.h"

#include <cmath>

bool ComputeX2TorsoOrientation(const Eigen::Quaternionf &pelvis_quat_w,
                               const Eigen::Vector3f &waist_ypr,
                               Eigen::Quaternionf *torso_quat_w,
                               std::string *error)
{
  const float norm = pelvis_quat_w.norm();
  if (!pelvis_quat_w.coeffs().allFinite() || !std::isfinite(norm) || norm < 1e-6F) {
    if (error) *error = "pelvis IMU quaternion is non-finite or degenerate";
    return false;
  }
  if (!waist_ypr.allFinite()) {
    if (error) *error = "measured waist yaw/pitch/roll contains a non-finite value";
    return false;
  }

  // These axes and their order follow the X2 MJCF waist chain. In particular,
  // waist yaw is relative to the pelvis, not a world-frame rotation.
  *torso_quat_w =
      (pelvis_quat_w.normalized() *
       Eigen::AngleAxisf(waist_ypr.x(), Eigen::Vector3f::UnitZ()) *
       Eigen::AngleAxisf(waist_ypr.y(), Eigen::Vector3f::UnitY()) *
       Eigen::AngleAxisf(waist_ypr.z(), Eigen::Vector3f::UnitX())).normalized();
  if (error) error->clear();
  return true;
}
