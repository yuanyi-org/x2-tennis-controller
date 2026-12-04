#pragma once

// Complete measured WorldState assembly for the hardware D5 lane.
//
// The D5 contract needs one coherent WorldState per control tick: root pose and twist plus the
// origins and world linear velocities of 20 tracked bodies.  On the robot only part of that is
// measured directly:
//
//   root x, y, vx, vy, yaw   the root-state estimator topic, already checked by
//                            HardwareStateProvider (freshness, provenance, readiness)
//   root roll, pitch         the measured pelvis IMU attitude (the HAL topic named "torso" is
//                            the PELVIS/root IMU in this runtime, not the chest)
//   root angular velocity    the same IMU gyro, rotated from the body frame into the world frame
//   root z (relative)        inertial propagation of the measured body acceleration; there is
//                            NO absolute height source on this robot
//   20 body origins/velocity forward kinematics over the 31 measured hinges (x2_body_kinematics)
//
// Nothing here estimates the planar root state and nothing substitutes a value.  A missing,
// stale, non-finite or incoherent input is refused with a named reason, and the caller must
// treat the world state as unavailable.
//
// Frame contract (see tools/x2_kinematics/README.md): every output position and velocity is in
// the WORLD frame of the estimator.  The root orientation is the estimator yaw composed with the
// IMU roll and pitch, and the IMU gyro is rotated by that same orientation before it is used as
// the world-frame root angular velocity.
//
// Relative height: `root_position.z` is the propagated height above the origin this assembler
// last established with Reset().  It is NOT an absolute height and it is NOT the estimator's
// `position.z`, which the node publishes as a constant zero by contract.  A fresh Reset() is the
// only way a new origin is created; no reference pose is ever read.

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_types.h"
#include "x2_rl_deploy_controller/hardware_state_provider.h"

namespace x2::d5
{

/// Stable hardware source-frame identity.  `ObservationIdentity::source_frame` must identify the
/// coordinate frame of one engagement and must not change inside it.  Every hardware assembly
/// runs in the estimator frame, so it is the one declared value.
inline constexpr SourceFrame kHardwareEstimatorSourceFrame = 1;

/// One measured hinge, keyed by its MODEL joint name (for example `left_knee_joint`).  The HAL
/// order, the metadata order and the ONNX metadata order are different orders and must not be
/// used as an index; forward kinematics resolves the hinge by name.
struct NamedJointMeasurement
{
  std::string name;
  double position{0.0};
  double velocity{0.0};
  MonotonicTimeUs received_mono_us{0};  ///< local monotonic receipt time of the message
  /// The message header stamp in the node ROS clock domain (the HAL and the estimator share it).
  /// `has_stamp` is false when the message carried no usable stamp; such a hinge is refused for a
  /// model joint rather than aged from a submitted default.
  std::int64_t stamp_ns{0};
  bool has_stamp{false};
};

/// One pelvis/root IMU sample.  The HAL topic is named "torso" and carries the pelvis IMU; it is
/// not the chest/`torso_link` mount.
struct RootImuMeasurement
{
  QuaternionWxyz orientation_wxyz{1.0F, 0.0F, 0.0F, 0.0F};  ///< measured attitude, body to world
  Vector3 angular_velocity{};      ///< body frame, rad/s (the IMU's own frame)
  Vector3 linear_acceleration{};   ///< body frame, m/s^2, specific force (includes gravity)
  std::int64_t stamp_ns{0};        ///< message header stamp, node ROS clock domain
};

/// One coherent measured input set.  The root state is the provider's validated sample; the IMU
/// and the hinges are the newest the caller received together with it.
struct HardwareWorldStateInput
{
  HardwareRootState root{};
  RootImuMeasurement imu{};
  std::vector<NamedJointMeasurement> joints;
  /// The node ROS clock at assembly (not the older root capture).  The IMU sensor age and every
  /// hinge sensor age are measured against it, because the IMU, hinge and estimator stamps share
  /// that clock domain.
  std::int64_t ros_now_ns{0};
  /// Local monotonic instant of THIS read.  Receipt ages are measured against it, because a
  /// receipt is a local event; using the older root capture would report a receipt as younger
  /// than it is.
  MonotonicTimeUs now_mono_us{0};
  /// The measured capture instant of the root sample, a stored property of that sample (the
  /// provider's `capture_mono_us`).  The D5 owner runtime checks the age of exactly this value
  /// against its own monotonic clock, and a held sample keeps the same value.
  MonotonicTimeUs capture_mono_us{0};
};

struct HardwareWorldStateConfig
{
  /// Freshness limit for the IMU attitude, gyro and acceleration, and for every required hinge.
  /// The measured sensor time is the message stamp, not the receipt time: the IMU stamp and a
  /// hinge stamp are aged against the node ROS clock, and a hinge receipt is aged against the
  /// local monotonic clock of THIS read.
  MonotonicTimeUs max_age_us{100000};
  /// How far the IMU stamp may differ from the estimator's own newest IMU sample (the odometry
  /// header stamp).  Both are in the node ROS clock domain, so the difference is measurable.  A
  /// pair further apart than this is not one coherent capture and is refused.
  MonotonicTimeUs max_imu_skew_us{100000};
  /// How far the IMU stamp may run ahead of the node ROS clock before it is a future sample.
  MonotonicTimeUs max_future_skew_us{0};
  /// Largest stamp step one propagation step may cover.  A longer step is a lost IMU stream, and
  /// integrating across it would invent motion; the sample is refused instead.
  MonotonicTimeUs max_imu_step_us{50000};
  /// Magnitude of gravity applied along -z of the world frame.
  double gravity_m_s2{9.80665};
};

/// One complete measured world state plus its provenance.  Every field is measured or derived
/// from a measurement; nothing is defaulted in on a refusal.
struct HardwareWorldStateSample
{
  WorldState state{};
  std::array<std::string, kBodyCount> body_names{};  ///< the frozen contract order
  /// The estimator's own monotonic sample counter.  It advances only when the estimator accepts
  /// a new IMU step, so it identifies a fresh measurement, not a read.
  SampleId sample_id{0};
  MonotonicTimeUs capture_time_us{0};
  SourceFrame source_frame{kHardwareEstimatorSourceFrame};
  double relative_height_m{0.0};
};

/// Assemble the complete measured WorldState from the estimator state, the pelvis IMU and the
/// measured hinges.  The class keeps the relative height origin and the propagated vertical
/// velocity; every other value is recomputed from the input on each call.
class HardwareWorldStateAssembler
{
 public:
  HardwareWorldStateAssembler();
  ~HardwareWorldStateAssembler();
  HardwareWorldStateAssembler(const HardwareWorldStateAssembler&) = delete;
  HardwareWorldStateAssembler& operator=(const HardwareWorldStateAssembler&) = delete;

  void Configure(const HardwareWorldStateConfig& config);

  /// Explicit relative-height reset: drop the propagated height and vertical velocity and start
  /// a fresh origin at the next assembly.  This is the only way an origin is created, and it is
  /// the caller's explicit decision (engagement admission, or a refused read).
  void Reset();
  bool relative_origin_established() const;

  /// True when `Assemble` last refused; `last_reason` is that refusal.
  bool failed() const;
  const std::string& last_reason() const;

  /// The relative height of the last accepted assembly, in metres above the current origin.  It is
  /// reported in the runtime's low-rate evidence so the height convention is observable from an
  /// observe-only run and no sensor assumption stays hidden.  It is meaningful only while
  /// `relative_origin_established()` is true.
  double relative_height_m() const;

  /// Assemble one coherent world state.  Returns false with a reason on any refusal and leaves
  /// `*out` unchanged; never fills a default, a stale value or a reference pose.
  bool Assemble(const HardwareWorldStateInput& input, HardwareWorldStateSample* out,
                std::string* reason);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace x2::d5
