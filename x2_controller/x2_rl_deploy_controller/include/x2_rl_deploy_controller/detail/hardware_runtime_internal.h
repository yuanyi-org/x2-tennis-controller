#pragma once

// Single owner for the file-local helpers of the HardwareRuntime partial-class split (plan R4).
//
// These names used to sit in the anonymous namespace of src/hardware_runtime.cc.  The class is
// now defined by several translation units, so each helper is defined here exactly once: the
// functions are inline, the constants are inline constexpr, and the two file-local helper classes
// define their members in the class body (implicitly inline).  Every hardware_*.cc file includes
// this header, so each name has one definition and the link stays single.
//
// The bodies are the ones hardware_runtime.cc had; this header only moved them.

#include "x2_rl_deploy_controller/joint_command_pipeline.h"
#include "x2_rl_deploy_controller/ort_value_guard.h"
#include "x2_rl_deploy_controller/policy_adapter.h"
#include "x2_rl_deploy_controller/policy_observation_adapter.h"
#include "x2_rl_deploy_controller/receive_diagnostics.h"

#include <onnxruntime_cxx_api.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace x2::detail
{
// The receive diagnostics live in their own namespace; this header names their stamp state.
using x2_rl_deploy_controller::SourceStampState;

inline constexpr int kMetadataJointCount = 31;

// One receive-diagnostics line per second.  Bounded by construction: a 1 Hz timer, never a
// per-message or per-callback log.
inline constexpr long long kReceiveDiagPeriodUs = 1000000;

/// Printable name of a header-stamp state for the receive-diagnostics line.
inline const char *SourceStampStateName(SourceStampState state)
{
  switch (state) {
    case SourceStampState::kNoSample: return "no-sample";
    case SourceStampState::kMissing:  return "missing";
    case SourceStampState::kOk:       return "ok";
    case SourceStampState::kFuture:   return "future";
    case SourceStampState::kUnknown:  return "unknown";
  }
  return "invalid";
}

/// Unit gravity projected into a frame given the body->world quaternion. The torso IMU
/// reports base_link orientation; the policy was trained with projected gravity from the
/// same convention (validated on hardware to 0.05 deg mean against the accelerometer).
inline Eigen::Vector3f ProjectedGravity(double qw, double qx, double qy, double qz)
{
  // Rotate world -Z into the body frame: R^T * (0, 0, -1) with R = quat(q).
  const Eigen::Quaternionf q(static_cast<float>(qw), static_cast<float>(qx), static_cast<float>(qy),
                             static_cast<float>(qz));
  if (!q.matrix().allFinite() || std::abs(q.norm() - 1.0F) > 0.05F) return Eigen::Vector3f::Zero();
  const Eigen::Vector3f g = q.conjugate() * Eigen::Vector3f(0.0F, 0.0F, -1.0F);
  return g;
}

/// Pelvis tilt in degrees: angle between the body z-axis and world z (rotation-
/// invariant around vertical, so any yaw of the robot reads the same). Feeds the
/// fall watchdog; zero on an invalid quaternion (MarkTilt is skipped instead).
inline double TiltFromQuat(double qw, double qx, double qy, double qz)
{
  const Eigen::Quaternionf q(static_cast<float>(qw), static_cast<float>(qx), static_cast<float>(qy),
                             static_cast<float>(qz));
  if (!q.matrix().allFinite() || std::abs(q.norm() - 1.0F) > 0.05F) return -1.0;
  // Body z-axis in world frame: R * ẑ. Tilt = acos(clamp(R₃₃, -1, 1)).
  const float r33 = q.toRotationMatrix()(2, 2);
  return std::acos(std::clamp(r33, -1.0F, 1.0F)) * (180.0 / 3.14159265358979323846);
}

inline long long SteadyUs()
{
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

class RuntimeObservationAdapter final : public PolicyObservationAdapter
{
 public:
  explicit RuntimeObservationAdapter(std::string name) : name_(std::move(name)) {}

  const std::string& name() const override { return name_; }

  bool BuildObservation(const ObservationAdapterInput& input, MonotonicTimeUs captured_us,
                        Generation generation, Observation* observation,
                        std::string* error) const override
  {
    if (observation == nullptr) {
      if (error != nullptr) *error = "runtime observation output is null";
      return false;
    }
    observation->tag.adaptor = name_;
    observation->tag.captured_us = captured_us;
    observation->tag.generation = generation;
    observation->joints = input.joints;
    observation->imus = input.imus;
    observation->values = input.values;
    if (error != nullptr) error->clear();
    return true;
  }

 private:
  std::string name_;
};

/// One measured sensor snapshot, shaped for the JOINT_DEFAULT runner's value vector.  It carries
/// the same board values the observation builder already copied; no graph reads it directly.
struct SensorSnapshot
{
  Eigen::Vector3f projected_gravity{Eigen::Vector3f::Zero()};
  Eigen::Vector3f gyro{Eigen::Vector3f::Zero()};
  Eigen::VectorXf joint_position{0, 1};
  Eigen::VectorXf joint_velocity{0, 1};
  Eigen::Quaternionf pelvis_quat_w{Eigen::Quaternionf::Identity()};
  Eigen::Quaternionf torso_quat_w{Eigen::Quaternionf::Identity()};
  Eigen::Vector3f waist_ypr{Eigen::Vector3f::Zero()};
};

inline std::vector<double> EncodeSensorSnapshot(const SensorSnapshot& sensor)
{
  std::vector<double> values;
  values.reserve(17 + static_cast<std::size_t>(sensor.joint_position.size()) * 2U);
  for (int i = 0; i < 3; ++i) values.push_back(sensor.projected_gravity(i));
  for (int i = 0; i < 3; ++i) values.push_back(sensor.gyro(i));
  for (Eigen::Index i = 0; i < sensor.joint_position.size(); ++i) values.push_back(sensor.joint_position(i));
  for (Eigen::Index i = 0; i < sensor.joint_velocity.size(); ++i) values.push_back(sensor.joint_velocity(i));
  values.push_back(sensor.pelvis_quat_w.w());
  values.push_back(sensor.pelvis_quat_w.x());
  values.push_back(sensor.pelvis_quat_w.y());
  values.push_back(sensor.pelvis_quat_w.z());
  values.push_back(sensor.torso_quat_w.w());
  values.push_back(sensor.torso_quat_w.x());
  values.push_back(sensor.torso_quat_w.y());
  values.push_back(sensor.torso_quat_w.z());
  for (int i = 0; i < 3; ++i) values.push_back(sensor.waist_ypr(i));
  return values;
}


}  // namespace x2::detail
