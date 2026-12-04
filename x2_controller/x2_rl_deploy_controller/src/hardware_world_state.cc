// Complete measured WorldState assembly for the hardware D5 lane.  See the header for the frame,
// height and refusal contract.
//
// This translation unit is ROS-free: the caller reads the estimator sample, the IMU sample and
// the hinge samples and passes them in.  The only external algorithm is the C++ forward
// kinematics component (`x2_body_kinematics`), which this module consumes and never replaces.

#include "x2_rl_deploy_controller/hardware_world_state.h"

#include <cmath>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "x2_rl_deploy_controller/detail/numeric_checks.h"
#include "x2_rl_deploy_controller/x2_body_kinematics.h"

namespace x2::d5
{
namespace
{

using x2::detail::AllFinite;

bool Fail(std::string* reason, const std::string& message, bool* failed, std::string* last)
{
  if (failed != nullptr) *failed = true;
  if (last != nullptr) *last = message;
  if (reason != nullptr) *reason = message;
  return false;
}

std::string Ms(std::int64_t nanoseconds)
{
  return std::to_string(nanoseconds / 1000000);
}

Eigen::Vector3f ToEigen(const Vector3& value)
{
  return Eigen::Vector3f(value[0], value[1], value[2]);
}

/// Roll and pitch of a measured attitude, in the ZYX convention the yaw is expressed in.
void RollPitchOf(const Eigen::Quaternionf& attitude, float* roll, float* pitch)
{
  const Eigen::Matrix3f rotation = attitude.toRotationMatrix();
  // Clamped so a gravity-aligned attitude cannot produce a NaN here; the values are measurements
  // from a normalized quaternion, so the clamp never changes a real reading.
  const float sin_pitch = std::max(-1.0F, std::min(1.0F, -rotation(2, 0)));
  *pitch = std::asin(sin_pitch);
  *roll = std::atan2(rotation(2, 1), rotation(2, 2));
}

}  // namespace

struct HardwareWorldStateAssembler::Impl
{
  HardwareWorldStateConfig config;
  bool   origin_established{false};
  std::int64_t last_imu_stamp_ns{0};
  double relative_height_m{0.0};
  double vertical_velocity_m_s{0.0};
  bool   failed{false};
  std::string last_reason;
};

HardwareWorldStateAssembler::HardwareWorldStateAssembler() : impl_(new Impl()) {}

HardwareWorldStateAssembler::~HardwareWorldStateAssembler() = default;

void HardwareWorldStateAssembler::Configure(const HardwareWorldStateConfig& config)
{
  impl_->config = config;
}

void HardwareWorldStateAssembler::Reset()
{
  Impl& impl = *impl_;
  impl.origin_established = false;
  impl.last_imu_stamp_ns = 0;
  impl.relative_height_m = 0.0;
  impl.vertical_velocity_m_s = 0.0;
}

bool HardwareWorldStateAssembler::relative_origin_established() const
{
  return impl_->origin_established;
}

double HardwareWorldStateAssembler::relative_height_m() const
{
  return impl_->relative_height_m;
}

bool HardwareWorldStateAssembler::failed() const
{
  return impl_->failed;
}

const std::string& HardwareWorldStateAssembler::last_reason() const
{
  return impl_->last_reason;
}

bool HardwareWorldStateAssembler::Assemble(const HardwareWorldStateInput& input,
                                           HardwareWorldStateSample* out, std::string* reason)
{
  Impl& impl = *impl_;
  const auto refuse = [&impl, reason](const std::string& text) {
    return Fail(reason, text, &impl.failed, &impl.last_reason);
  };
  impl.failed = false;
  impl.last_reason.clear();
  if (reason != nullptr) reason->clear();
  if (out == nullptr) return refuse("world-state output is null");

  // --- measured root state (already validated by the provider) -----------------------------
  const double root_fields[6] = {input.root.x, input.root.y, input.root.vx,
                                 input.root.vy, input.root.yaw_rad, input.root.yaw_rate_rad_s};
  if (!AllFinite(root_fields, 6)) return refuse("root state is not finite");
  if (input.root.sensor_stamp_ns == 0) {
    return refuse("root state carries no measured sensor stamp");
  }

  // --- measured pelvis IMU -----------------------------------------------------------------
  const double imu_fields[7] = {input.imu.orientation_wxyz[0], input.imu.orientation_wxyz[1],
                                input.imu.orientation_wxyz[2], input.imu.orientation_wxyz[3],
                                input.imu.angular_velocity[0], input.imu.angular_velocity[1],
                                input.imu.angular_velocity[2]};
  const double accel_fields[3] = {input.imu.linear_acceleration[0], input.imu.linear_acceleration[1],
                                  input.imu.linear_acceleration[2]};
  if (!AllFinite(imu_fields, 7) || !AllFinite(accel_fields, 3)) {
    return refuse("pelvis IMU sample is not finite");
  }
  const double quaternion_norm =
      input.imu.orientation_wxyz[0] * input.imu.orientation_wxyz[0] +
      input.imu.orientation_wxyz[1] * input.imu.orientation_wxyz[1] +
      input.imu.orientation_wxyz[2] * input.imu.orientation_wxyz[2] +
      input.imu.orientation_wxyz[3] * input.imu.orientation_wxyz[3];
  if (quaternion_norm < 1e-12) return refuse("pelvis IMU sample has no attitude (zero quaternion)");
  if (input.imu.stamp_ns == 0) return refuse("pelvis IMU sample has no message stamp");

  const std::int64_t imu_age_ns = input.ros_now_ns - input.imu.stamp_ns;
  if (impl.config.max_age_us > 0 && imu_age_ns > impl.config.max_age_us * 1000) {
    return refuse("pelvis IMU sensor age " + Ms(imu_age_ns) + " ms exceeds the " +
                  std::to_string(impl.config.max_age_us / 1000) + " ms limit");
  }
  if (imu_age_ns < -impl.config.max_future_skew_us * 1000) {
    return refuse("pelvis IMU stamp is " + Ms(-imu_age_ns) + " ms ahead of the controller clock");
  }
  const std::int64_t skew_ns = input.imu.stamp_ns - input.root.sensor_stamp_ns;
  const std::int64_t skew_abs_ns = skew_ns < 0 ? -skew_ns : skew_ns;
  if (impl.config.max_imu_skew_us > 0 && skew_abs_ns > impl.config.max_imu_skew_us * 1000) {
    return refuse("pelvis IMU stamp differs from the estimator sample by " + Ms(skew_abs_ns) +
                  " ms, limit " + std::to_string(impl.config.max_imu_skew_us / 1000) + " ms");
  }

  // --- measured hinges ---------------------------------------------------------------------
  if (input.joints.empty()) return refuse("no measured hinge samples were supplied");
  std::vector<x2::kinematics::NamedJointValue> joint_positions;
  std::vector<x2::kinematics::NamedJointValue> joint_velocities;
  joint_positions.reserve(input.joints.size());
  joint_velocities.reserve(input.joints.size());
  // A model hinge that the forward kinematics needs must carry a real, fresh stamp.  The FK
  // refuses a missing hinge by name; this refuses one whose measurement cannot be placed in time,
  // so no body row is ever built from a hinge of an unknown or stale instant.
  const std::array<const char*, x2::kinematics::kJointCount>& required_joint_names =
      x2::kinematics::JointNames();
  std::vector<const NamedJointMeasurement*> by_name;
  by_name.reserve(input.joints.size());
  for (const NamedJointMeasurement& joint : input.joints) {
    if (joint.name.empty()) return refuse("a measured hinge sample carries no joint name");
    if (!std::isfinite(joint.position) || !std::isfinite(joint.velocity)) {
      return refuse("measured hinge '" + joint.name + "' is not finite");
    }
    by_name.push_back(&joint);
    joint_positions.push_back(x2::kinematics::NamedJointValue{
        joint.name, static_cast<float>(joint.position)});
    joint_velocities.push_back(x2::kinematics::NamedJointValue{
        joint.name, static_cast<float>(joint.velocity)});
  }
  for (const char* required : required_joint_names) {
    const NamedJointMeasurement* found = nullptr;
    for (const NamedJointMeasurement* joint : by_name) {
      if (joint->name == required) {
        found = joint;
        break;
      }
    }
    if (found == nullptr) continue;  // the forward kinematics refuses it with its own reason
    if (!found->has_stamp || found->stamp_ns == 0) {
      return refuse("measured hinge '" + std::string(required) + "' carries no message stamp");
    }
    const std::int64_t hinge_sensor_age_ns = input.ros_now_ns - found->stamp_ns;
    if (hinge_sensor_age_ns < -impl.config.max_future_skew_us * 1000) {
      return refuse("measured hinge '" + std::string(required) + "' stamp is " +
                    Ms(-hinge_sensor_age_ns) + " ms ahead of the controller clock");
    }
    if (impl.config.max_age_us > 0 && hinge_sensor_age_ns > impl.config.max_age_us * 1000) {
      return refuse("measured hinge '" + std::string(required) + "' sensor age " +
                    Ms(hinge_sensor_age_ns) + " ms exceeds the " +
                    std::to_string(impl.config.max_age_us / 1000) + " ms limit");
    }
    // The receipt is a local event, so it is aged against the monotonic instant of THIS read, not
    // against the older root capture instant.
    if (impl.config.max_age_us > 0 && input.now_mono_us > 0 && found->received_mono_us > 0 &&
        input.now_mono_us - found->received_mono_us > impl.config.max_age_us) {
      return refuse("measured hinge '" + std::string(required) + "' receipt is " +
                    std::to_string((input.now_mono_us - found->received_mono_us) / 1000) +
                    " ms old, limit " + std::to_string(impl.config.max_age_us / 1000) + " ms");
    }
  }

  // --- relative-height propagation ---------------------------------------------------------
  // The measured attitude of the same IMU sample rotates the body acceleration into the world
  // frame; gravity is removed and the vertical channel is integrated once per new IMU sample.
  // A repeated IMU stamp adds no step, and a step longer than the configured bound is refused
  // rather than integrated across.
  const Eigen::Quaternionf imu_attitude(input.imu.orientation_wxyz[0], input.imu.orientation_wxyz[1],
                                        input.imu.orientation_wxyz[2], input.imu.orientation_wxyz[3]);
  const Eigen::Quaternionf imu_attitude_unit = imu_attitude.normalized();
  float roll = 0.0F;
  float pitch = 0.0F;
  RollPitchOf(imu_attitude_unit, &roll, &pitch);
  if (!std::isfinite(roll) || !std::isfinite(pitch)) {
    return refuse("pelvis IMU attitude produced a non-finite roll or pitch");
  }
  const Eigen::Quaternionf yaw_only(Eigen::AngleAxisf(static_cast<float>(input.root.yaw_rad),
                                                      Eigen::Vector3f::UnitZ()));
  const Eigen::Quaternionf tilt =
      Eigen::Quaternionf(Eigen::AngleAxisf(pitch, Eigen::Vector3f::UnitY())) *
      Eigen::Quaternionf(Eigen::AngleAxisf(roll, Eigen::Vector3f::UnitX()));
  const Eigen::Quaternionf root_orientation = (yaw_only * tilt).normalized();

  const Eigen::Vector3f body_acceleration = ToEigen(input.imu.linear_acceleration);
  const Eigen::Vector3f world_acceleration =
      root_orientation * body_acceleration + Eigen::Vector3f(0.0F, 0.0F, -static_cast<float>(impl.config.gravity_m_s2));

  if (!impl.origin_established) {
    // The explicit reset origin: height and vertical velocity are the caller's zero reference,
    // not a measurement and not a reference pose.
    impl.relative_height_m = 0.0;
    impl.vertical_velocity_m_s = 0.0;
    impl.last_imu_stamp_ns = input.imu.stamp_ns;
    impl.origin_established = true;
  } else if (input.imu.stamp_ns < impl.last_imu_stamp_ns) {
    return refuse("pelvis IMU stamp is older than the last assembled step");
  } else if (input.imu.stamp_ns > impl.last_imu_stamp_ns) {
    const std::int64_t step_ns = input.imu.stamp_ns - impl.last_imu_stamp_ns;
    if (impl.config.max_imu_step_us > 0 && step_ns > impl.config.max_imu_step_us * 1000) {
      return refuse("pelvis IMU step " + Ms(step_ns) + " ms exceeds the " +
                    std::to_string(impl.config.max_imu_step_us / 1000) + " ms propagation limit");
    }
    const double step_s = static_cast<double>(step_ns) * 1e-9;
    impl.vertical_velocity_m_s += static_cast<double>(world_acceleration.z()) * step_s;
    impl.relative_height_m += impl.vertical_velocity_m_s * step_s;
    impl.last_imu_stamp_ns = input.imu.stamp_ns;
  }

  // --- forward kinematics ------------------------------------------------------------------
  x2::kinematics::RootState root;
  root.position = Eigen::Vector3f(static_cast<float>(input.root.x), static_cast<float>(input.root.y),
                                  static_cast<float>(impl.relative_height_m));
  root.orientation_wxyz = root_orientation;
  root.linear_velocity = Eigen::Vector3f(static_cast<float>(input.root.vx),
                                         static_cast<float>(input.root.vy),
                                         static_cast<float>(impl.vertical_velocity_m_s));
  // The measured gyro is in the IMU body frame; the D5 contract needs the world-frame root
  // angular velocity, so it is rotated by the same root orientation used for the pose.
  root.angular_velocity =
      root_orientation * ToEigen(input.imu.angular_velocity);
  x2::kinematics::TrackedBodyState bodies;
  std::string kinematics_error;
  if (!x2::kinematics::ComputeTrackedBodyState(root, joint_positions, joint_velocities, &bodies,
                                               &kinematics_error)) {
    return refuse("forward kinematics refused the measured state: " + kinematics_error);
  }

  HardwareWorldStateSample sample;
  sample.state.root_position = {root.position.x(), root.position.y(), root.position.z()};
  sample.state.root_quaternion_wxyz = {root_orientation.w(), root_orientation.x(),
                                       root_orientation.y(), root_orientation.z()};
  sample.state.root_linear_velocity = {root.linear_velocity.x(), root.linear_velocity.y(),
                                       root.linear_velocity.z()};
  sample.state.root_angular_velocity = {root.angular_velocity.x(), root.angular_velocity.y(),
                                        root.angular_velocity.z()};
  for (int index = 0; index < x2::d5::kBodyCount; ++index) {
    const Eigen::Vector3f& position = bodies.positions[static_cast<std::size_t>(index)];
    const Eigen::Vector3f& velocity = bodies.linear_velocities[static_cast<std::size_t>(index)];
    if (!position.allFinite() || !velocity.allFinite()) {
      return refuse("forward kinematics produced a non-finite body row");
    }
    sample.state.body_positions[static_cast<std::size_t>(index)] = {position.x(), position.y(),
                                                                   position.z()};
    sample.state.body_linear_velocities[static_cast<std::size_t>(index)] = {
        velocity.x(), velocity.y(), velocity.z()};
  }
  const std::array<const char*, x2::kinematics::kTrackedBodyCount>& names =
      x2::kinematics::TrackedBodyNames();
  for (int index = 0; index < x2::d5::kBodyCount; ++index) {
    sample.body_names[static_cast<std::size_t>(index)] = names[static_cast<std::size_t>(index)];
  }
  sample.sample_id = input.root.sample_seq;
  sample.capture_time_us = input.capture_mono_us;
  sample.source_frame = kHardwareEstimatorSourceFrame;
  sample.relative_height_m = impl.relative_height_m;
  *out = sample;
  impl.failed = false;
  impl.last_reason.clear();
  return true;
}

}  // namespace x2::d5
