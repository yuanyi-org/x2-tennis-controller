#pragma once

// The data the reader copies: one joint sample, one IMU stream, and the board that holds every
// stream.  These were nested in HardwareRuntime; they are value types with no dependency on the
// node, and moving them out keeps hardware_runtime.h inside the structure limit.

#include <cstdint>
#include <map>
#include <string>

namespace x2
{

struct JointSample
{
  double position{0.0};
  double velocity{0.0};
  double effort{0.0};
  uint16_t error_code{0};
  bool source_stamp_valid{false};
  long long stamp_us{0};  // raw message header stamp, microseconds; zero is preserved
  long long receive_mono_us{0};

};

/// One IMU stream's own storage.  The two IMUs never share a field, so a torso-IMU policy can
/// never be served pelvis values by a shared slot.
struct SensorImu
{
  double quat[4]{1.0, 0.0, 0.0, 0.0};
  double ang_vel[3]{0.0, 0.0, 0.0};
  double accel[3]{0.0, 0.0, 0.0};  // pelvis only; zero for the chest stream
  bool   has{false};
  bool   source_stamp_valid{false};
  long long stamp_us{0};         // raw message header stamp; zero is preserved
  long long receive_mono_us{0};
};

// The type readers copy: one struct with every stream in it, so a consumer never holds a
// stream lock while it computes.  It is a VALUE, not the live storage below.
struct SensorBoard
{
  std::map<std::string, JointSample> joints;  // by joint name
  // Pelvis/hip IMU: /aima/hal/imu/torso/state (the topic name is historical - it does
  // NOT carry the torso).  Both HAL IMU topics report frame_id "base_link", so the body
  // assignment comes from the measured contract (see docs), never from the header.
  double quat[4]{1.0, 0.0, 0.0, 0.0};         // pelvis orientation from /imu/torso (wxyz)
  double ang_vel[3]{0.0, 0.0, 0.0};           // pelvis-frame gyro from /imu/torso
  // Pelvis-frame specific force from /imu/torso, m/s^2, as the IMU reports it (gravity
  // included).  The hardware world-state assembly removes gravity and integrates the vertical
  // channel; nothing else in the runtime reads it, and it is never a substitute for the
  // estimator's planar velocity.
  double accel[3]{0.0, 0.0, 0.0};
  bool   has_imu{false};
  bool   imu_source_stamp_valid{false};
  long long imu_stamp_us{0};  // raw message header stamp; zero is preserved
  long long imu_receive_mono_us{0};

  // Torso/chest IMU: /aima/hal/imu/chest/state. A separate slot so a torso-IMU policy
  // can never be served pelvis values (or vice versa) by a shared field.
  double chest_quat[4]{1.0, 0.0, 0.0, 0.0};
  double chest_ang_vel[3]{0.0, 0.0, 0.0};
  bool   has_chest_imu{false};
  bool   chest_imu_source_stamp_valid{false};
  long long chest_imu_stamp_us{0};
  long long chest_imu_receive_mono_us{0};

};
}  // namespace x2
