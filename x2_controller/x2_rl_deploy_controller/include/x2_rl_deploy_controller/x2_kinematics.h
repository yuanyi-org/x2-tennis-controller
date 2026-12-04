#pragma once

#include <string>

#include <Eigen/Geometry>

/// Reconstruct X2 torso_link's body-to-world orientation from the pelvis IMU
/// and absolute measured waist angles [yaw, pitch, roll] in radians.
/// The X2 chain is pelvis * Rz(yaw) * Ry(pitch) * Rx(roll).
/// Returns false for non-finite inputs or a degenerate pelvis quaternion;
/// leaves the output unchanged on failure. No joint offsets or limits apply.
bool ComputeX2TorsoOrientation(const Eigen::Quaternionf &pelvis_quat_w,
                               const Eigen::Vector3f &waist_ypr,
                               Eigen::Quaternionf *torso_quat_w,
                               std::string *error);
