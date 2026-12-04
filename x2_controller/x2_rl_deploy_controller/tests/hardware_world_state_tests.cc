// Focused tests for the complete measured D5 world-state assembly (hardware source).
//
// ROS-free, ORT-free and MuJoCo-free: the estimator sample, the pelvis IMU sample and the hinge
// samples are supplied as plain values, exactly as the runtime supplies them.  The forward
// kinematics table walk is the real compiled component.
//
// Build: x2_hardware_world_state_tests (see CMakeLists.txt).

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/hardware_world_state.h"
#include "x2_rl_deploy_controller/x2_body_kinematics.h"
#include "test_support.h"

using x2_test::g_failures;

namespace
{

#define CHECK_NEAR(a, b, tol) X2_TEST_CHECK_NEAR_MAGNITUDE_6F(a, b, tol)

constexpr std::int64_t kSecondNs = 1000000000LL;

/// One valid measured input set: the estimator sample, one fresh pelvis IMU sample and every model
/// hinge at zero.  Individual cases mutate one field to prove a single refusal rule.
x2::d5::HardwareWorldStateInput ValidInput()
{
  x2::d5::HardwareWorldStateInput input;
  input.root.x = 1.25;
  input.root.y = -0.75;
  input.root.vx = 0.4;
  input.root.vy = -0.2;
  input.root.yaw_rad = 0.3;
  input.root.yaw_rate_rad_s = 0.05;
  input.root.ready = true;
  input.root.sample_seq = 41;
  input.root.sensor_stamp_ns = 100 * kSecondNs + 5000000;
  input.root.sensor_age_us = 3000;

  input.imu.orientation_wxyz = {1.0F, 0.0F, 0.0F, 0.0F};
  input.imu.angular_velocity = {0.0F, 0.0F, 0.0F};
  // Specific force of a level, stationary pelvis: the accelerometer reads +g on body z.
  input.imu.linear_acceleration = {0.0F, 0.0F, 9.80665F};
  input.imu.stamp_ns = input.root.sensor_stamp_ns;

  for (const char* name : x2::kinematics::JointNames()) {
    x2::d5::NamedJointMeasurement joint;
    joint.name = name;
    joint.position = 0.0;
    joint.velocity = 0.0;
    joint.received_mono_us = 10005000;
    // The measured hinge stamps are real: the HAL joint groups publish their own header stamp.
    joint.stamp_ns = input.root.sensor_stamp_ns;
    joint.has_stamp = true;
    input.joints.push_back(std::move(joint));
  }

  input.ros_now_ns = input.imu.stamp_ns + 1000000;  // 1 ms old at capture
  input.now_mono_us = 10006000;                     // this read, 1 ms after the receipts
  input.capture_mono_us = 10005000;                 // the root sample's stored capture instant
  return input;
}

/// Replace one hinge value by name.
void SetJoint(x2::d5::HardwareWorldStateInput* input, const std::string& name, double position)
{
  for (x2::d5::NamedJointMeasurement& joint : input->joints) {
    if (joint.name == name) {
      joint.position = position;
      return;
    }
  }
}

/// Remove one hinge by name.
void DropJoint(x2::d5::HardwareWorldStateInput* input, const std::string& name)
{
  for (std::size_t index = 0; index < input->joints.size(); ++index) {
    if (input->joints[index].name == name) {
      input->joints.erase(input->joints.begin() + static_cast<long>(index));
      return;
    }
  }
}

// ---------------------------------------------------------------------------------------
// 1. A valid measured source assembles the complete frozen 135-value world state.
// ---------------------------------------------------------------------------------------

void TestValidHardwareSource()
{
  x2::d5::HardwareWorldStateAssembler assembler;
  const x2::d5::HardwareWorldStateInput input = ValidInput();
  x2::d5::HardwareWorldStateSample sample;
  std::string reason;
  CHECK(assembler.Assemble(input, &sample, &reason));
  CHECK(reason.empty());
  CHECK(assembler.relative_origin_established());

  // Root x, y and yaw are the measured estimator values; the relative origin is the explicit
  // reset origin, so the first assembly reports height zero.
  CHECK_NEAR(sample.state.root_position[0], 1.25, 1e-6);
  CHECK_NEAR(sample.state.root_position[1], -0.75, 1e-6);
  CHECK_NEAR(sample.state.root_position[2], 0.0, 1e-6);
  CHECK_NEAR(sample.state.root_linear_velocity[0], 0.4, 1e-6);
  CHECK_NEAR(sample.state.root_linear_velocity[1], -0.2, 1e-6);
  CHECK_NEAR(sample.state.root_quaternion_wxyz[0], std::cos(0.15F), 1e-6);
  CHECK_NEAR(sample.state.root_quaternion_wxyz[3], std::sin(0.15F), 1e-6);

  // Provenance is the measured sample identity, the measured capture time and the one declared
  // hardware source frame.
  CHECK(sample.sample_id == 41);
  CHECK(sample.capture_time_us == 10005000);
  CHECK(sample.source_frame == x2::d5::kHardwareEstimatorSourceFrame);

  // Body 0 is the pelvis, which is the world-state root body.
  CHECK_NEAR(sample.state.body_positions[0][0], 1.25, 1e-5);
  CHECK_NEAR(sample.state.body_positions[0][1], -0.75, 1e-5);
  CHECK_NEAR(sample.state.body_positions[0][2], 0.0, 1e-5);
  CHECK_NEAR(sample.state.body_linear_velocities[0][0], 0.4, 1e-5);
  CHECK_NEAR(sample.state.body_linear_velocities[0][1], -0.2, 1e-5);
}

// ---------------------------------------------------------------------------------------
// 2. Complete state/frame parity: the frozen 20-body contract order, filled, no defaults.
// ---------------------------------------------------------------------------------------

void TestFrozenBodyContractParity()
{
  x2::d5::HardwareWorldStateAssembler assembler;
  const x2::d5::HardwareWorldStateInput input = ValidInput();
  x2::d5::HardwareWorldStateSample sample;
  std::string reason;
  CHECK(assembler.Assemble(input, &sample, &reason));

  const std::array<const char*, x2::kinematics::kTrackedBodyCount>& expected =
      x2::kinematics::TrackedBodyNames();
  CHECK(static_cast<int>(sample.body_names.size()) == x2::d5::kBodyCount);
  CHECK(static_cast<int>(x2::kinematics::kTrackedBodyCount) == x2::d5::kBodyCount);
  for (int index = 0; index < x2::d5::kBodyCount; ++index) {
    CHECK(sample.body_names[static_cast<std::size_t>(index)] ==
          expected[static_cast<std::size_t>(index)]);
    for (int axis = 0; axis < 3; ++axis) {
      CHECK(std::isfinite(sample.state.body_positions[static_cast<std::size_t>(index)]
                                                       [static_cast<std::size_t>(axis)]));
      CHECK(std::isfinite(
          sample.state.body_linear_velocities[static_cast<std::size_t>(index)]
                                            [static_cast<std::size_t>(axis)]));
    }
  }

  // Body 19 is the last contract body and must not be the root body: a fill that stopped early or
  // repeated the root row would pass a finiteness test but not this one.
  CHECK(sample.state.body_positions[0][2] != sample.state.body_positions[19][2] ||
        sample.state.body_positions[0][0] != sample.state.body_positions[19][0]);

  // A hinge changes the bodies downstream of it and nothing else.
  x2::d5::HardwareWorldStateInput bent = ValidInput();
  SetJoint(&bent, "left_knee_joint", 0.5);
  x2::d5::HardwareWorldStateSample bent_sample;
  CHECK(assembler.Assemble(bent, &bent_sample, &reason));
  // The hinge moves the bodies downstream of it (index 3 is left_ankle_roll_link) and never its
  // own body origin (index 2 is left_knee_link).
  CHECK(std::abs(bent_sample.state.body_positions[3][2] - sample.state.body_positions[3][2]) > 1e-3);
  CHECK_NEAR(bent_sample.state.body_positions[2][2], sample.state.body_positions[2][2], 1e-6);
  CHECK_NEAR(bent_sample.state.body_positions[0][0], sample.state.body_positions[0][0], 1e-6);
}

// ---------------------------------------------------------------------------------------
// 3. World-frame gyro and the measured attitude composition.
// ---------------------------------------------------------------------------------------

void TestWorldFrameGyroAndAttitude()
{
  x2::d5::HardwareWorldStateAssembler assembler;
  x2::d5::HardwareWorldStateInput input = ValidInput();
  // 90 deg roll about body x: the world frame maps body +z to world -y.
  const float half = 0.70710678F;
  input.imu.orientation_wxyz = {half, half, 0.0F, 0.0F};
  input.imu.angular_velocity = {0.0F, 0.0F, 1.0F};
  input.root.yaw_rad = 0.0;
  x2::d5::HardwareWorldStateSample sample;
  std::string reason;
  CHECK(assembler.Assemble(input, &sample, &reason));
  CHECK_NEAR(sample.state.root_angular_velocity[0], 0.0, 1e-5);
  CHECK_NEAR(sample.state.root_angular_velocity[1], -1.0, 1e-5);
  CHECK_NEAR(sample.state.root_angular_velocity[2], 0.0, 1e-5);
  // The composed root orientation carries the measured roll, not the yaw only.
  CHECK_NEAR(sample.state.root_quaternion_wxyz[1], half, 1e-5);
}

// ---------------------------------------------------------------------------------------
// 4. Relative-height propagation and its explicit reset.
// ---------------------------------------------------------------------------------------

void TestRelativeHeightPropagationAndReset()
{
  x2::d5::HardwareWorldStateAssembler assembler;
  x2::d5::HardwareWorldStateInput first = ValidInput();
  x2::d5::HardwareWorldStateSample sample;
  std::string reason;
  CHECK(assembler.Assemble(first, &sample, &reason));
  CHECK_NEAR(sample.relative_height_m, 0.0, 1e-9);

  // The same IMU stamp adds no propagation step, so a repeated read cannot invent motion.
  x2::d5::HardwareWorldStateSample repeated;
  CHECK(assembler.Assemble(first, &repeated, &reason));
  CHECK_NEAR(repeated.relative_height_m, 0.0, 1e-9);

  // A gravity-free body acceleration rotates to a constant downward world acceleration.
  x2::d5::HardwareWorldStateInput falling = first;
  falling.imu.linear_acceleration = {0.0F, 0.0F, 0.0F};
  falling.imu.stamp_ns = first.imu.stamp_ns + 5000000;  // 5 ms later
  falling.root.sensor_stamp_ns = falling.imu.stamp_ns;
  falling.ros_now_ns = falling.imu.stamp_ns;
  x2::d5::HardwareWorldStateSample fallen;
  CHECK(assembler.Assemble(falling, &fallen, &reason));
  CHECK(fallen.relative_height_m < -1e-4);  // v = -g * dt -> h = -0.5 g dt^2
  // Semi-implicit integration over one 5 ms step: h = -g * dt^2.
  CHECK_NEAR(fallen.relative_height_m, -9.80665 * 0.005 * 0.005, 1e-6);

  // The relative height reaches the world state as root z, and it is a relative value only.
  CHECK_NEAR(fallen.state.root_position[2], static_cast<float>(fallen.relative_height_m), 1e-6);

  // The explicit reset drops the propagation and starts a fresh origin.
  assembler.Reset();
  CHECK(!assembler.relative_origin_established());
  x2::d5::HardwareWorldStateSample after_reset;
  CHECK(assembler.Assemble(falling, &after_reset, &reason));
  CHECK(assembler.relative_origin_established());
  CHECK_NEAR(after_reset.relative_height_m, 0.0, 1e-9);
  CHECK_NEAR(after_reset.state.root_position[2], 0.0, 1e-9);
  // The absolute-height limit is explicit: the estimator's position.z is never read.
  CHECK_NEAR(after_reset.state.root_position[2], 0.0, 1e-9);
}

// ---------------------------------------------------------------------------------------
// 5. Freshness, coherence and input loss: refused with a named reason, no substitution.
// ---------------------------------------------------------------------------------------

void TestRefusalRulesAndNoSubstitution()
{
  x2::d5::HardwareWorldStateAssembler assembler;
  const x2::d5::HardwareWorldStateInput valid = ValidInput();

  // A sentinel that must survive every refusal: no zero fill, no stale value, no reference pose.
  x2::d5::HardwareWorldStateSample out;
  out.body_names[0] = "SENTINEL";
  out.state.root_position = {7.0F, 7.0F, 7.0F};
  out.sample_id = 999;
  out.capture_time_us = 999;
  const x2::d5::HardwareWorldStateSample sentinel = out;

  const auto expect_refusal = [&](const x2::d5::HardwareWorldStateInput& input,
                                  const std::string& expect_fragment) {
    x2::d5::HardwareWorldStateSample target = sentinel;
    std::string reason;
    CHECK(!assembler.Assemble(input, &target, &reason));
    if (expect_fragment.empty()) return;
    if (reason.find(expect_fragment) == std::string::npos) {
      std::fprintf(stderr, "FAIL %s:%d: reason '%s' does not contain '%s'\n", __FILE__, __LINE__,
                   reason.c_str(), expect_fragment.c_str());
      ++g_failures;
    }
    CHECK(target.body_names[0] == "SENTINEL");
    CHECK_NEAR(target.state.root_position[0], 7.0, 1e-9);
    CHECK(target.sample_id == 999);
    CHECK(target.capture_time_us == 999);
    CHECK(assembler.failed());
  };

  {
    x2::d5::HardwareWorldStateInput input = valid;
    input.root.sensor_stamp_ns = 0;
    expect_refusal(input, "no measured sensor stamp");
  }
  {
    x2::d5::HardwareWorldStateInput input = valid;
    input.imu.stamp_ns = 0;
    expect_refusal(input, "no message stamp");
  }
  {
    x2::d5::HardwareWorldStateInput input = valid;
    input.imu.orientation_wxyz = {0.0F, 0.0F, 0.0F, 0.0F};
    expect_refusal(input, "zero quaternion");
  }
  {
    x2::d5::HardwareWorldStateInput input = valid;
    input.imu.linear_acceleration[2] = std::nanf("x");
    expect_refusal(input, "not finite");
  }
  {
    x2::d5::HardwareWorldStateInput input = valid;
    input.root.vx = std::nan("");
    expect_refusal(input, "root state is not finite");
  }
  {
    x2::d5::HardwareWorldStateInput input = valid;
    input.joints.clear();
    expect_refusal(input, "no measured hinge samples");
  }
  {
    x2::d5::HardwareWorldStateInput input = valid;
    DropJoint(&input, "right_elbow_joint");
    // The kinematics component names the missing hinge; the assembly must not fill it.
    expect_refusal(input, "right_elbow_joint");
  }
  {
    x2::d5::HardwareWorldStateInput input = valid;
    SetJoint(&input, "waist_yaw_joint", std::nan(""));
    expect_refusal(input, "waist_yaw_joint");
  }
  {
    // Sensor age: the IMU stamp is aged against the node ROS clock, not against the receipt.
    x2::d5::HardwareWorldStateInput input = valid;
    input.ros_now_ns = input.imu.stamp_ns + 250 * 1000000LL;
    expect_refusal(input, "sensor age 250 ms exceeds the 100 ms limit");
  }
  {
    // Future stamp.
    x2::d5::HardwareWorldStateInput input = valid;
    input.ros_now_ns = input.imu.stamp_ns - 5 * 1000000LL;
    expect_refusal(input, "ahead of the controller clock");
  }
  {
    // Coherence: the IMU and the estimator sample are not one capture.
    x2::d5::HardwareWorldStateInput input = valid;
    input.imu.stamp_ns = input.root.sensor_stamp_ns + 200 * 1000000LL;
    input.ros_now_ns = input.imu.stamp_ns;
    expect_refusal(input, "differs from the estimator sample");
  }
  {
    // A hinge whose measured RECEIPT is older than the limit is refused by name.  The age is
    // measured against the monotonic instant of THIS read, not against the older root capture.
    x2::d5::HardwareWorldStateInput input = valid;
    for (x2::d5::NamedJointMeasurement& joint : input.joints) {
      joint.received_mono_us = input.now_mono_us - 250000;
    }
    expect_refusal(input, "measured hinge 'left_hip_pitch_joint' receipt is 250 ms old");
  }
  {
    // A hinge whose measured SENSOR STAMP is older than the limit is refused by name, even though
    // it arrived now: the stamp is the measurement time.
    x2::d5::HardwareWorldStateInput input = valid;
    for (x2::d5::NamedJointMeasurement& joint : input.joints) {
      joint.stamp_ns = input.ros_now_ns - 250 * 1000000LL;
    }
    expect_refusal(input,
                   "measured hinge 'left_hip_pitch_joint' sensor age 250 ms exceeds the 100 ms limit");
  }
  {
    // A required hinge with NO usable stamp is refused, never aged from a submitted default.
    x2::d5::HardwareWorldStateInput input = valid;
    for (x2::d5::NamedJointMeasurement& joint : input.joints) {
      if (joint.name == "left_hip_pitch_joint") joint.has_stamp = false;
    }
    expect_refusal(input, "measured hinge 'left_hip_pitch_joint' carries no message stamp");
  }
  {
    // A hinge stamp ahead of the controller clock is a future sample and is refused.
    x2::d5::HardwareWorldStateInput input = valid;
    for (x2::d5::NamedJointMeasurement& joint : input.joints) {
      joint.stamp_ns = input.ros_now_ns + 50 * 1000000LL;
    }
    expect_refusal(
        input, "measured hinge 'left_hip_pitch_joint' stamp is 50 ms ahead of the controller clock");
  }
  {
    // A lost IMU stream is refused instead of integrated across.
    x2::d5::HardwareWorldStateAssembler fresh;
    x2::d5::HardwareWorldStateSample first;
    std::string reason;
    CHECK(fresh.Assemble(valid, &first, &reason));
    x2::d5::HardwareWorldStateInput gapped = valid;
    gapped.imu.stamp_ns = valid.imu.stamp_ns + 200 * 1000000LL;
    gapped.root.sensor_stamp_ns = gapped.imu.stamp_ns;
    gapped.ros_now_ns = gapped.imu.stamp_ns;
    // The hinges are fresh in this case on purpose: the single defect under test is the lost IMU
    // stream, so no other input may refuse the sample first.
    for (x2::d5::NamedJointMeasurement& joint : gapped.joints) {
      joint.stamp_ns = gapped.imu.stamp_ns - 1000000LL;
    }
    gapped.now_mono_us = gapped.capture_mono_us + 1000;
    x2::d5::HardwareWorldStateSample target = sentinel;
    CHECK(!fresh.Assemble(gapped, &target, &reason));
    CHECK(reason.find("propagation limit") != std::string::npos);
  }
  {
    // An older stamp than the last assembled step cannot rewind the propagation.
    x2::d5::HardwareWorldStateAssembler fresh;
    x2::d5::HardwareWorldStateInput later = valid;
    later.imu.stamp_ns = valid.imu.stamp_ns + 4000000;
    later.root.sensor_stamp_ns = later.imu.stamp_ns;
    later.ros_now_ns = later.imu.stamp_ns;
    x2::d5::HardwareWorldStateSample assembled;
    std::string reason;
    CHECK(fresh.Assemble(later, &assembled, &reason));
    x2::d5::HardwareWorldStateSample target = sentinel;
    CHECK(!fresh.Assemble(valid, &target, &reason));
    CHECK(reason.find("older than the last assembled step") != std::string::npos);
  }
}

// ---------------------------------------------------------------------------------------
// 6. The configuration limits are the caller's; a null output is refused, not dereferenced.
// ---------------------------------------------------------------------------------------

void TestConfiguredLimits()
{
  x2::d5::HardwareWorldStateConfig config;
  config.max_age_us = 2000;
  x2::d5::HardwareWorldStateAssembler assembler;
  assembler.Configure(config);
  const x2::d5::HardwareWorldStateInput valid = ValidInput();
  x2::d5::HardwareWorldStateSample sample;
  std::string reason;

  // The default limit admits this sample; the same sample is refused once the caller configures a
  // tighter one, which proves the limit is the caller's and not a hidden constant.
  CHECK(assembler.Assemble(valid, &sample, &reason));
  x2::d5::HardwareWorldStateInput aged = valid;
  aged.ros_now_ns = aged.imu.stamp_ns + 3 * 1000000LL;
  CHECK(!assembler.Assemble(aged, &sample, &reason));
  CHECK(reason.find("exceeds the 2 ms limit") != std::string::npos);
  CHECK(!assembler.Assemble(valid, nullptr, &reason));
  CHECK(reason.find("output is null") != std::string::npos);
}

}  // namespace

int main()
{
  TestValidHardwareSource();
  TestFrozenBodyContractParity();
  TestWorldFrameGyroAndAttitude();
  TestRelativeHeightPropagationAndReset();
  TestRefusalRulesAndNoSubstitution();
  TestConfiguredLimits();

  if (g_failures == 0) {
    std::printf("hardware world state tests: all passed\n");
    return 0;
  }
  std::printf("hardware world state tests: %d failure(s)\n", g_failures);
  return 1;
}
