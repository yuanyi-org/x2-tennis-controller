// ROS-free command-path composition tests and deterministic four-scenario harness.
//
// Build: x2_command_path_tests (see CMakeLists.txt).
// Harness output: x2_command_path_tests --trace /tmp/g1a-command-trace.csv

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/canonical_command_trace.h"
#include "x2_rl_deploy_controller/command_composition.h"
#include "x2_rl_deploy_controller/hardware_sensor_types.h"
#include "x2_rl_deploy_controller/joint_command_pipeline.h"
#include "x2_rl_deploy_controller/policy_adapter.h"
#include "x2_rl_deploy_controller/tracking_adapter.h"
#include "x2_rl_deploy_controller/vendor_tracking_adapter.h"
#include "x2_rl_deploy_controller/velocity_adapter.h"
#include "test_support.h"

using x2_test::g_failures;
/// The measured-sample type the torque projection reads; it is a namespace-scoped value type.
using JointSample = x2::JointSample;

namespace
{

#define CHECK_NEAR(actual, expected, tolerance) X2_TEST_CHECK_NEAR_WITH_TOLERANCE_17G(actual, expected, tolerance)

constexpr double kDtS = 0.05;
constexpr double kGainMultiplier = 1.25;

std::vector<std::string> FullJointNames()
{
  return {
      "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
      "left_wrist_roll_joint",     "left_wrist_pitch_joint",  "left_wrist_yaw_joint",     "right_shoulder_pitch_joint",
      "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",       "right_wrist_roll_joint",
      "right_wrist_pitch_joint",   "right_wrist_yaw_joint",    "head_pitch_joint",         "head_yaw_joint",
      "left_hip_pitch_joint",      "left_hip_roll_joint",      "left_hip_yaw_joint",       "left_knee_joint",
      "left_ankle_pitch_joint",    "left_ankle_roll_joint",    "right_hip_pitch_joint",    "right_hip_roll_joint",
      "right_hip_yaw_joint",       "right_knee_joint",         "right_ankle_pitch_joint",  "right_ankle_roll_joint",
      "waist_yaw_joint",            "waist_pitch_joint",        "waist_roll_joint"};
}

std::map<std::string, std::vector<std::string>> FullGroups(const std::vector<std::string> &names)
{
  CHECK(names.size() == 31);
  return {
      {"arm", std::vector<std::string>(names.begin(), names.begin() + 14)},
      {"head", std::vector<std::string>(names.begin() + 14, names.begin() + 16)},
      {"leg", std::vector<std::string>(names.begin() + 16, names.begin() + 28)},
      {"waist", std::vector<std::string>(names.begin() + 28, names.end())}};
}

PolicyMetadata MakeMetadata(const std::vector<std::string> &names, double offset)
{
  PolicyMetadata metadata;
  metadata.joint_names = names;
  for (size_t i = 0; i < names.size(); ++i) {
    metadata.default_joint_pos.push_back(offset + 0.01 * static_cast<double>(i + 1));
    metadata.joint_stiffness.push_back(10.0 + static_cast<double>(i));
    metadata.joint_damping.push_back(1.0 + 0.1 * static_cast<double>(i));
    metadata.action_scale.push_back(0.02 + 0.001 * static_cast<double>(i));
  }
  metadata.observation_names = {"base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command"};
  metadata.observation_terms_scale.assign(6, 1.0);
  metadata.command_names = {"twist"};
  metadata.observation_terms_history_length.assign(metadata.observation_names.size(), 0);
  metadata.observation_terms_flatten_history_dim.assign(metadata.observation_names.size(), true);
  metadata.has_supported_observation_contract = true;
  metadata.observation_contract_profile = MetadataCompatibilityProfile::LEGACY_X2_OBSERVATION_V1;
  return metadata;
}

PolicyMetadata MakeTrackingMetadata(const std::vector<std::string> &names, double offset)
{
  PolicyMetadata metadata = MakeMetadata(names, offset);
  metadata.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                                "joint_pos", "joint_vel", "actions"};
  metadata.observation_terms_scale.assign(7, 1.0);
  metadata.command_names = {"motion"};
  metadata.observation_terms_history_length.assign(7, 0);
  metadata.observation_terms_flatten_history_dim.assign(7, true);
  return metadata;
}

PolicyMetadata MakeVendorMetadata(const std::vector<std::string> &names)
{
  PolicyMetadata metadata = MakeMetadata(names, 0.3);
  metadata.observation_names = {"reference_joint_pos", "reference_joint_vel", "projected_gravity", "base_ang_vel",
                                "joint_pos", "joint_vel", "actions"};
  metadata.observation_terms_scale = {1.0, 1.0, 1.0, 0.25, 1.0, 0.05, 1.0};
  metadata.command_names.clear();
  metadata.observation_terms_history_length.assign(7, 0);
  metadata.observation_terms_flatten_history_dim.assign(7, true);
  return metadata;
}

Eigen::VectorXf FixedAction(int count, float offset)
{
  Eigen::VectorXf action(count);
  for (int i = 0; i < count; ++i) action(i) = offset + 0.01F * static_cast<float>(i + 1);
  return action;
}

Eigen::VectorXf FixedPreviousAction(int count)
{
  Eigen::VectorXf action(count);
  for (int i = 0; i < count; ++i) action(i) = -0.02F * static_cast<float>(i + 1);
  return action;
}

Eigen::VectorXd FixedMeasured(int count)
{
  Eigen::VectorXd measured(count);
  for (int i = 0; i < count; ++i) measured(i) = 0.15 + 0.003 * static_cast<double>(i);
  return measured;
}

void SeedLastPublished(const std::vector<std::string> &names,
                       std::map<std::string, double> *position,
                       std::map<std::string, double> *stiffness,
                       std::map<std::string, double> *damping)
{
  for (size_t i = 0; i < names.size(); ++i) {
    (*position)[names[i]] = 0.8 + 0.004 * static_cast<double>(i);
    (*stiffness)[names[i]] = 2.0 + 0.05 * static_cast<double>(i);
    (*damping)[names[i]] = 0.2 + 0.01 * static_cast<double>(i);
  }
}

void CommitComposition(const CommandComposition &composition,
                       std::map<std::string, double> *position,
                       std::map<std::string, double> *stiffness,
                       std::map<std::string, double> *damping)
{
  for (const ComposedGroupCommand &group : composition.groups) {
    for (const ComposedJointCommand &command : group.joints) {
      (*position)[command.name] = command.position;
      (*stiffness)[command.name] = command.stiffness;
      (*damping)[command.name] = command.damping;
    }
  }
}

bool Record(const CommandComposition &composition, CanonicalCommandTraceSink *sink)
{
  if (sink == nullptr) return true;
  std::string error;
  if (!sink->Record(composition, &error)) {
    std::fprintf(stderr, "trace record failed: %s\n", error.c_str());
    ++g_failures;
    return false;
  }
  return true;
}

const ComposedGroupCommand *FindGroup(const CommandComposition &composition, const std::string &name)
{
  for (const ComposedGroupCommand &group : composition.groups) {
    if (group.name == name) return &group;
  }
  return nullptr;
}

const ComposedJointCommand *FindJoint(const ComposedGroupCommand &group, const std::string &name)
{
  for (const ComposedJointCommand &joint : group.joints) {
    if (joint.name == name) return &joint;
  }
  return nullptr;
}

void TestCompositionRules()
{
  // Insert the groups in reverse order.  Composition must still use the fixed HAL order, and
  // each vector must retain its own metadata order.
  std::map<std::string, std::vector<std::string>> groups;
  groups["waist"] = {"waist_b", "waist_a"};
  groups["leg"] = {"leg_b", "leg_a"};
  groups["head"] = {"head_pitch_joint", "head_yaw_joint"};
  groups["arm"] = {"arm_b", "arm_a"};

  std::map<std::string, double> position{{"arm_b", 1.25}, {"head_pitch_joint", 0.5}};
  std::map<std::string, double> stiffness{{"head_pitch_joint", 7.0}};
  std::map<std::string, double> damping{{"head_pitch_joint", 0.7}};
  std::map<std::string, double> last_position{{"head_pitch_joint", 0.25}, {"head_yaw_joint", 0.75}};
  std::map<std::string, double> last_stiffness{{"head_pitch_joint", 3.0}, {"head_yaw_joint", 4.0}};
  std::map<std::string, double> last_damping{{"head_pitch_joint", 0.3}, {"head_yaw_joint", 0.4}};

  const CommandComposition composition = ComposeCommandGroups(
      groups, position, stiffness, damping, last_position, last_stiffness, last_damping);
  CHECK(composition.groups.size() == 4);
  const std::vector<std::string> expected_order = {"arm", "head", "leg", "waist"};
  for (size_t i = 0; i < expected_order.size(); ++i) CHECK(composition.groups[i].name == expected_order[i]);

  CHECK(composition.groups[0].joints.size() == 1);
  CHECK(composition.groups[0].joints[0].name == "arm_b");
  CHECK_NEAR(composition.groups[0].joints[0].position, 1.25, 0.0);
  // An owned joint with no gain map entry emits zero gains, not a fallback gain.
  CHECK_NEAR(composition.groups[0].joints[0].stiffness, 0.0, 0.0);
  CHECK_NEAR(composition.groups[0].joints[0].damping, 0.0, 0.0);
  CHECK_NEAR(composition.groups[0].joints[0].velocity, 0.0, 0.0);
  CHECK_NEAR(composition.groups[0].joints[0].effort, 0.0, 0.0);
  CHECK(composition.groups[0].joints[0].name != "arm_a");

  // The declared head joint wins over its old value.  The omitted head joint uses its last
  // published position and gains.  A joint with no previous position is absent.
  const ComposedGroupCommand *head = FindGroup(composition, "head");
  CHECK(head != nullptr);
  if (head != nullptr) {
    CHECK(head->joints.size() == 2);
    const ComposedJointCommand *pitch = FindJoint(*head, "head_pitch_joint");
    const ComposedJointCommand *yaw = FindJoint(*head, "head_yaw_joint");
    CHECK(pitch != nullptr);
    CHECK(yaw != nullptr);
    if (pitch != nullptr) {
      CHECK_NEAR(pitch->position, 0.5, 0.0);
      CHECK_NEAR(pitch->stiffness, 7.0, 0.0);
      CHECK_NEAR(pitch->damping, 0.7, 0.0);
    }
    if (yaw != nullptr) {
      CHECK_NEAR(yaw->position, 0.75, 0.0);
      CHECK_NEAR(yaw->stiffness, 4.0, 0.0);
      CHECK_NEAR(yaw->damping, 0.4, 0.0);
    }
  }
  CHECK(FindGroup(composition, "leg")->joints.empty());
  CHECK(FindGroup(composition, "waist")->joints.empty());
}

std::string ReadFile(const std::string &path)
{
  std::ifstream input(path, std::ios::in | std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
}

/// The torque the published command actually produces: position with kp, damping with kd and no
/// feedforward.  Every torque-limit case below is stated in this quantity, not in the target, so a
/// projection that is merely "smaller than before" fails the exactness check.
double PublishedTorque(double measured_position, double measured_velocity, double target,
                       double kp, double kd)
{
  return kp * (target - measured_position) - kd * measured_velocity;
}

JointSample Sample(double position, double velocity)
{
  JointSample sample;
  sample.position = position;
  sample.velocity = velocity;
  return sample;
}

void TestTorqueLimit()
{
  // Three joints with different ceilings: the knee (the 120 N.m class), the right shoulder yaw
  // (the 24 N.m joint a measured policy asked 141 N.m of) and the 0.6 N.m head pitch.
  const std::map<std::string, double> limits = {
      {"left_knee_joint", 120.0}, {"right_shoulder_yaw_joint", 24.0}, {"head_pitch_joint", 0.6}};

  {
    // Below the ceiling: the target is untouched, so a run inside the plant's own limit is
    // byte-identical to a build without the projection.
    std::map<std::string, double> position = {{"left_knee_joint", 0.30}};
    const std::map<std::string, double> stiffness = {{"left_knee_joint", 100.0}};
    const std::map<std::string, double> damping = {{"left_knee_joint", 4.0}};
    const std::map<std::string, JointSample> measured = {{"left_knee_joint", Sample(0.20, 0.5)}};
    ApplyTorqueLimit(limits, measured, &position, stiffness, damping);
    CHECK_NEAR(position.at("left_knee_joint"), 0.30, 0.0);
  }

  {
    // Above the ceiling: the projected target must reproduce the limit EXACTLY, including the
    // damping term that rides on the same velocity.
    const double q = 0.20;
    const double qd = 0.5;
    const double kp = 100.0;
    const double kd = 4.0;
    std::map<std::string, double> position = {{"left_knee_joint", 2.0}};
    const std::map<std::string, double> stiffness = {{"left_knee_joint", kp}};
    const std::map<std::string, double> damping = {{"left_knee_joint", kd}};
    const std::map<std::string, JointSample> measured = {{"left_knee_joint", Sample(q, qd)}};
    CHECK(PublishedTorque(q, qd, 2.0, kp, kd) > 120.0);

    ApplyTorqueLimit(limits, measured, &position, stiffness, damping);
    CHECK_NEAR(PublishedTorque(q, qd, position.at("left_knee_joint"), kp, kd), 120.0, 1e-12);
    // q + lim/kp would ignore `-kd*qd` and overshoot; the projection adds it back.
    CHECK_NEAR(position.at("left_knee_joint"), q + (120.0 + kd * qd) / kp, 1e-12);

    // Idempotent at the limit: a second application is a no-op, which is what lets a replay apply
    // the clamp to a target that was already clamped.
    const double once = position.at("left_knee_joint");
    ApplyTorqueLimit(limits, measured, &position, stiffness, damping);
    CHECK_NEAR(position.at("left_knee_joint"), once, 1e-12);
  }

  {
    // The negative direction is symmetric: the ceiling is +/- the limit, and the damping term is
    // added on the same side.
    const double q = 0.20;
    const double qd = 0.5;
    const double kp = 100.0;
    const double kd = 4.0;
    std::map<std::string, double> position = {{"left_knee_joint", -2.0}};
    const std::map<std::string, double> stiffness = {{"left_knee_joint", kp}};
    const std::map<std::string, double> damping = {{"left_knee_joint", kd}};
    const std::map<std::string, JointSample> measured = {{"left_knee_joint", Sample(q, qd)}};
    ApplyTorqueLimit(limits, measured, &position, stiffness, damping);
    CHECK_NEAR(PublishedTorque(q, qd, position.at("left_knee_joint"), kp, kd), -120.0, 1e-12);
    CHECK_NEAR(position.at("left_knee_joint"), q + (-120.0 + kd * qd) / kp, 1e-12);
  }

  {
    // Stiffness 0 is a joint with no position loop (a locked head joint, damping mode, the latch).
    // There is no torque to project, and dividing by kp would be a division by zero.
    std::map<std::string, double> position = {{"right_shoulder_yaw_joint", 3.0}};
    const std::map<std::string, double> stiffness = {{"right_shoulder_yaw_joint", 0.0}};
    const std::map<std::string, double> damping = {{"right_shoulder_yaw_joint", 2.0}};
    const std::map<std::string, JointSample> measured = {{"right_shoulder_yaw_joint", Sample(0.0, 1.0)}};
    ApplyTorqueLimit(limits, measured, &position, stiffness, damping);
    CHECK_NEAR(position.at("right_shoulder_yaw_joint"), 3.0, 0.0);

    // A negative stiffness is the same case, and a NaN stiffness must not reach the output either.
    std::map<std::string, double> negative = {{"right_shoulder_yaw_joint", 3.0}};
    const std::map<std::string, double> negative_stiffness = {{"right_shoulder_yaw_joint", -1.0}};
    ApplyTorqueLimit(limits, measured, &negative, negative_stiffness, damping);
    CHECK_NEAR(negative.at("right_shoulder_yaw_joint"), 3.0, 0.0);
    std::map<std::string, double> nan_position = {{"right_shoulder_yaw_joint", 3.0}};
    const std::map<std::string, double> nan_stiffness = {{"right_shoulder_yaw_joint", NAN}};
    ApplyTorqueLimit(limits, measured, &nan_position, nan_stiffness, damping);
    CHECK_NEAR(nan_position.at("right_shoulder_yaw_joint"), 3.0, 0.0);
  }

  {
    // A joint with no measured sample is skipped: without q and qd there is no torque estimate, and
    // a guessed angle would move the joint.
    std::map<std::string, double> position = {{"right_shoulder_yaw_joint", 3.0}};
    const std::map<std::string, double> stiffness = {{"right_shoulder_yaw_joint", 20.0}};
    const std::map<std::string, double> damping = {{"right_shoulder_yaw_joint", 2.0}};
    const std::map<std::string, JointSample> measured = {{"left_knee_joint", Sample(0.0, 0.0)}};
    ApplyTorqueLimit(limits, measured, &position, stiffness, damping);
    CHECK_NEAR(position.at("right_shoulder_yaw_joint"), 3.0, 0.0);
  }

  {
    // A ratio of 0 leaves only the damping term: the position target is solved so the published
    // torque is exactly zero while `p - q` still carries kd*qd/kp.  That is what the plant's own
    // effort_limit of 0 would do to a position actuator, and it proves the damping term moves with
    // the setpoint instead of being dropped.
    const double q = 0.1;
    const double qd = 0.3;
    const double kp = 20.0;
    const double kd = 2.0;
    std::map<std::string, double> position = {{"head_pitch_joint", 0.5}};
    const std::map<std::string, double> stiffness = {{"head_pitch_joint", kp}};
    const std::map<std::string, double> damping = {{"head_pitch_joint", kd}};
    const std::map<std::string, JointSample> measured = {{"head_pitch_joint", Sample(q, qd)}};
    const std::map<std::string, double> zero_limits = {{"head_pitch_joint", 0.0}};
    ApplyTorqueLimit(zero_limits, measured, &position, stiffness, damping);
    CHECK_NEAR(PublishedTorque(q, qd, position.at("head_pitch_joint"), kp, kd), 0.0, 1e-12);
    CHECK_NEAR(position.at("head_pitch_joint"), q + kd * qd / kp, 1e-12);
  }

  {
    // A joint with no limit entry is skipped, and an empty limit map leaves every map untouched -
    // that is the state of a caller that has no ceiling.
    std::map<std::string, double> position = {{"left_knee_joint", 2.0}, {"waist_yaw_joint", 2.0}};
    const std::map<std::string, double> stiffness = {{"left_knee_joint", 100.0}, {"waist_yaw_joint", 40.0}};
    const std::map<std::string, double> damping = {{"left_knee_joint", 4.0}, {"waist_yaw_joint", 8.0}};
    const std::map<std::string, JointSample> measured = {{"left_knee_joint", Sample(0.0, 0.0)},
                                                         {"waist_yaw_joint", Sample(0.0, 0.0)}};
    ApplyTorqueLimit({{"left_knee_joint", 120.0}}, measured, &position, stiffness, damping);
    CHECK_NEAR(position.at("left_knee_joint"), 1.2, 1e-12);   // 100 x 1.2 = 120 N.m
    CHECK_NEAR(position.at("waist_yaw_joint"), 2.0, 0.0);

    std::map<std::string, double> untouched = {{"left_knee_joint", 2.0}};
    ApplyTorqueLimit({}, measured, &untouched, stiffness, damping);
    CHECK_NEAR(untouched.at("left_knee_joint"), 2.0, 0.0);

    // A non-finite demand must never become a target.
    std::map<std::string, double> nan_target = {{"left_knee_joint", NAN}};
    ApplyTorqueLimit(limits, measured, &nan_target, stiffness, damping);
    CHECK(std::isnan(nan_target.at("left_knee_joint")));

    // A negative ceiling is a broken table entry, not a projection: it is skipped, so the target is
    // untouched rather than being clipped onto a limit that is not a magnitude.  Without the skip
    // the demand of 200 N.m would reach std::clamp with low > high.
    std::map<std::string, double> negative_limit = {{"left_knee_joint", 2.0}};
    ApplyTorqueLimit({{"left_knee_joint", -120.0}}, measured, &negative_limit, stiffness, damping);
    CHECK_NEAR(negative_limit.at("left_knee_joint"), 2.0, 0.0);
  }
}

void TestTraceFormat()
{
  const std::string path_a = "/tmp/x2_g1a_trace_format_a.csv";
  const std::string path_b = "/tmp/x2_g1a_trace_format_b.csv";
  std::remove(path_a.c_str());
  std::remove(path_b.c_str());

  CanonicalCommandTraceSink disabled;
  CHECK(!disabled.enabled());
  CommandComposition sample;
  ComposedGroupCommand arm;
  arm.name = "arm";
  ComposedJointCommand first;
  first.name = "joint_a";
  first.position = 1.2345678901234567;
  first.velocity = 0.0;
  first.effort = 0.0;
  first.stiffness = 12.345678901234567;
  first.damping = -0.00000012345678901234567;
  arm.joints.push_back(first);
  ComposedGroupCommand head;
  head.name = "head";
  ComposedJointCommand second;
  second.name = "joint_b";
  second.position = -9.25;
  second.velocity = 0.0;
  second.effort = 0.0;
  second.stiffness = 3.0;
  second.damping = 0.125;
  head.joints.push_back(second);
  sample.groups = {arm, head};

  CanonicalCommandTraceSink sink_a;
  std::string error;
  CHECK(sink_a.Configure(path_a, &error));
  CHECK(sink_a.enabled());
  CHECK(sink_a.Record(sample, &error));
  sink_a.Close();

  CanonicalCommandTraceSink sink_b;
  CHECK(sink_b.Configure(path_b, &error));
  CHECK(sink_b.Record(sample, &error));
  sink_b.Close();

  const std::string bytes_a = ReadFile(path_a);
  const std::string bytes_b = ReadFile(path_b);
  CHECK(bytes_a == bytes_b);
  const std::string expected =
      "group,joint,position,velocity,effort,stiffness,damping\n"
      "arm,joint_a,1.2345678901234567,0,0,12.345678901234567,-1.2345678901234566e-07\n"
      "head,joint_b,-9.25,0,0,3,0.125\n";
  CHECK(bytes_a == expected);
  if (bytes_a != expected) std::fprintf(stderr, "trace bytes: %s", bytes_a.c_str());
  CHECK(bytes_a.find("time") == std::string::npos);
  CHECK(bytes_a.find("0x") == std::string::npos);

  std::remove(path_a.c_str());
  std::remove(path_b.c_str());
}

bool BuildObservationFixtures(const PolicyMetadata &standing_metadata,
                              const PolicyMetadata &tracking_metadata,
                              const PolicyMetadata &vendor_metadata)
{
  std::string error;
  const int n = static_cast<int>(standing_metadata.joint_names.size());
  AdapterObsContext context;
  context.joint_pos = FixedMeasured(n).cast<float>();
  context.joint_vel = Eigen::VectorXf::Constant(n, 0.12F);
  context.prev_action = FixedPreviousAction(n);
  context.ang_vel = Eigen::Vector3f(0.1F, -0.2F, 0.3F);
  context.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);
  context.command = Eigen::Vector3f::Zero();

  VelocityAdapter velocity;
  velocity.Init(standing_metadata, "obs", "actions");
  Eigen::VectorXf velocity_obs;
  const bool velocity_ok = velocity.BuildObservation(context, &velocity_obs, &error);
  if (!velocity_ok) std::fprintf(stderr, "standing observation error: %s\n", error.c_str());
  CHECK(velocity_ok);
  CHECK(velocity_obs.size() == 102);

  const int tracking_n = static_cast<int>(tracking_metadata.joint_names.size());
  TrackingAdapter tracking;
  tracking.Init(tracking_metadata, "obs", "actions", "torso_link", {"pelvis", "torso_link", "head"});
  CHECK(tracking.BeginTracking(Eigen::Quaternionf::Identity(), Eigen::VectorXf::Zero(tracking_n),
                               Eigen::VectorXf::Zero(tracking_n), Eigen::Quaternionf::Identity(), 0.0, 1.0));
  AdapterObsContext tracking_context = context;
  tracking_context.joint_pos = FixedMeasured(tracking_n).cast<float>();
  tracking_context.joint_vel = Eigen::VectorXf::Constant(tracking_n, 0.12F);
  tracking_context.prev_action = FixedPreviousAction(tracking_n);
  tracking_context.robot_anchor_quat_w = Eigen::Quaternionf::Identity();
  Eigen::VectorXf tracking_obs;
  const bool tracking_ok = tracking.BuildObservation(tracking_context, &tracking_obs, &error);
  if (!tracking_ok) std::fprintf(stderr, "tracking observation error: %s\n", error.c_str());
  CHECK(tracking_ok);
  CHECK(tracking_obs.size() == 164);

  const int vendor_n = static_cast<int>(vendor_metadata.joint_names.size());
  VendorTrackingAdapter vendor;
  vendor.Init(vendor_metadata);
  vendor.BeginTracking(Eigen::VectorXf::Zero(vendor_n), Eigen::VectorXf::Zero(vendor_n), 1.0, 1.0);
  AdapterObsContext vendor_context = context;
  vendor_context.joint_pos = FixedMeasured(vendor_n).cast<float>();
  vendor_context.joint_vel = Eigen::VectorXf::Constant(vendor_n, 0.12F);
  vendor_context.prev_action = FixedPreviousAction(vendor_n);
  Eigen::VectorXf vendor_obs;
  const bool vendor_ok = vendor.BuildObservation(vendor_context, &vendor_obs, &error);
  if (!vendor_ok) std::fprintf(stderr, "vendor observation error: %s\n", error.c_str());
  CHECK(vendor_ok);
  CHECK(vendor_obs.size() == 151);
  return true;
}

bool RunPolicyScenario(const PolicyMetadata &metadata,
                       const std::map<std::string, std::vector<std::string>> &groups,
                       const Eigen::VectorXf &action,
                       CanonicalCommandTraceSink *sink,
                       AdapterTarget *expected_target,
                       double blend_s,
                       const std::map<std::string, double> &initial_position,
                       const std::map<std::string, double> &initial_stiffness,
                       const std::map<std::string, double> &initial_damping)
{
  JointCommandPipeline pipeline;
  JointCommandPipeline::Params params;
  params.blend_s = blend_s;
  pipeline.Init(metadata, params, nullptr);

  const Eigen::VectorXd measured = FixedMeasured(static_cast<int>(metadata.joint_names.size()));
  const Eigen::VectorXd from_stiffness = Eigen::VectorXd::Constant(measured.size(), 2.0);
  const Eigen::VectorXd from_damping = Eigen::VectorXd::Constant(measured.size(), 0.2);
  pipeline.BeginEngagement(measured, from_stiffness, from_damping);

  std::map<std::string, double> last_position = initial_position;
  std::map<std::string, double> last_stiffness = initial_stiffness;
  std::map<std::string, double> last_damping = initial_damping;
  std::map<std::string, double> position, stiffness, damping;
  for (int step = 0; step < 3; ++step) {
    std::string error;
    CHECK(pipeline.Step(action, measured, kDtS, kGainMultiplier, {}, &position, &stiffness, &damping, &error));
    const CommandComposition composition = ComposeCommandGroups(
        groups, position, stiffness, damping, last_position, last_stiffness, last_damping);
    if (step == 0) {
      const ComposedGroupCommand *arm = FindGroup(composition, "arm");
      CHECK(arm != nullptr);
      if (arm != nullptr && !arm->joints.empty()) {
        CHECK_NEAR(arm->joints.front().position, measured(0), 1e-12);
        CHECK_NEAR(arm->joints.front().stiffness, 2.0, 1e-12);
        CHECK_NEAR(arm->joints.front().damping, 0.2, 1e-12);
      }
    }
    CHECK(Record(composition, sink));
    CommitComposition(composition, &last_position, &last_stiffness, &last_damping);
  }

  // At the third fixed step t == 1.0 for the 0.1 s blend.  The pipeline must then expose the
  // unblended metadata target and gains, which the source adapter computes independently.
  CHECK(expected_target != nullptr);
  if (expected_target != nullptr) {
    for (size_t i = 0; i < metadata.joint_names.size(); ++i) {
      const std::string &name = metadata.joint_names[i];
      CHECK_NEAR(position.at(name), expected_target->position(static_cast<Eigen::Index>(i)), 1e-12);
      CHECK_NEAR(stiffness.at(name), expected_target->stiffness(static_cast<Eigen::Index>(i)), 1e-12);
      CHECK_NEAR(damping.at(name), expected_target->damping(static_cast<Eigen::Index>(i)), 1e-12);
    }
  }
  return g_failures == 0;
}

void RunJointDefaultScenario(const PolicyMetadata &metadata,
                             const std::map<std::string, std::vector<std::string>> &groups,
                             CanonicalCommandTraceSink *sink)
{
  JointCommandPipeline pipeline;
  JointCommandPipeline::Params params;
  params.jd_pose.resize(static_cast<Eigen::Index>(metadata.joint_names.size()));
  params.jd_stiffness.resize(static_cast<Eigen::Index>(metadata.joint_names.size()));
  params.jd_damping.resize(static_cast<Eigen::Index>(metadata.joint_names.size()));
  for (Eigen::Index i = 0; i < params.jd_pose.size(); ++i) {
    params.jd_pose(i) = 0.6 + 0.005 * static_cast<double>(i);
    params.jd_stiffness(i) = 30.0 + static_cast<double>(i);
    params.jd_damping(i) = 3.0 + 0.1 * static_cast<double>(i);
  }
  pipeline.Init(metadata, params, nullptr);

  std::map<std::string, double> last_position, last_stiffness, last_damping;
  SeedLastPublished(metadata.joint_names, &last_position, &last_stiffness, &last_damping);
  const Eigen::VectorXd measured = FixedMeasured(static_cast<int>(metadata.joint_names.size()));
  std::map<std::string, double> position, stiffness, damping;
  std::string error;
  while (!pipeline.joint_default_complete()) {
    CHECK(pipeline.JointDefaultStep(measured, kDtS, 0.15, kGainMultiplier, {}, &position, &stiffness, &damping, &error));
    const CommandComposition composition = ComposeCommandGroups(
        groups, position, stiffness, damping, last_position, last_stiffness, last_damping);
    CHECK(Record(composition, sink));
    CommitComposition(composition, &last_position, &last_stiffness, &last_damping);
  }
  CHECK(pipeline.joint_default_complete());
  const std::map<std::string, double> completed_position = position;
  const std::map<std::string, double> completed_stiffness = stiffness;
  const std::map<std::string, double> completed_damping = damping;

  // One more fixed-dt call is the JOINT_DEFAULT_HOLD path.  It must not restart the trajectory.
  CHECK(pipeline.JointDefaultStep(measured, kDtS, 0.15, kGainMultiplier, {}, &position, &stiffness, &damping, &error));
  CHECK(position == completed_position);
  CHECK(stiffness == completed_stiffness);
  CHECK(damping == completed_damping);
  const CommandComposition hold = ComposeCommandGroups(
      groups, position, stiffness, damping, last_position, last_stiffness, last_damping);
  CHECK(Record(hold, sink));
}

void RunHarness(CanonicalCommandTraceSink *sink)
{
  const std::vector<std::string> full_names = FullJointNames();
  const std::map<std::string, std::vector<std::string>> groups = FullGroups(full_names);
  const std::vector<std::string> vendor_names(full_names.begin(), full_names.begin() + 14);
  const std::vector<std::string> vendor_tail(full_names.begin() + 16, full_names.end());
  const std::vector<std::string> vendor_contract = [&] {
    std::vector<std::string> names = vendor_names;
    names.insert(names.end(), vendor_tail.begin(), vendor_tail.end());
    return names;
  }();
  CHECK(vendor_contract.size() == 29);
  CHECK(std::find(vendor_contract.begin(), vendor_contract.end(), "head_pitch_joint") == vendor_contract.end());
  CHECK(std::find(vendor_contract.begin(), vendor_contract.end(), "head_yaw_joint") == vendor_contract.end());

  const PolicyMetadata standing_metadata = MakeMetadata(full_names, 0.0);
  const PolicyMetadata tracking_metadata = MakeTrackingMetadata(full_names, 0.1);
  const PolicyMetadata vendor_metadata = MakeVendorMetadata(vendor_contract);

  CHECK(BuildObservationFixtures(standing_metadata, tracking_metadata, vendor_metadata));

  // Scenario 1: standing / velocity adapter, 31 actions.
  {
    VelocityAdapter adapter;
    adapter.Init(standing_metadata, "obs", "actions");
    const Eigen::VectorXf action = FixedAction(31, 0.05F);
    AdapterTarget target;
    std::string error;
    CHECK(adapter.BuildTarget(action, kGainMultiplier, &target, &error));
    std::map<std::string, double> previous_position, previous_stiffness, previous_damping;
    SeedLastPublished(full_names, &previous_position, &previous_stiffness, &previous_damping);
    RunPolicyScenario(standing_metadata, groups, action, sink, &target, 0.1,
                      previous_position, previous_stiffness, previous_damping);
  }

  // Scenario 2: PPO/tracking adapter, tracking metadata, 31 actions.
  {
    TrackingAdapter adapter;
    adapter.Init(tracking_metadata, "obs", "actions", "torso_link", {"pelvis", "torso_link", "head"});
    const Eigen::VectorXf action = FixedAction(31, -0.04F);
    AdapterTarget target;
    std::string error;
    CHECK(adapter.BuildTarget(action, kGainMultiplier, &target, &error));
    std::map<std::string, double> previous_position, previous_stiffness, previous_damping;
    SeedLastPublished(full_names, &previous_position, &previous_stiffness, &previous_damping);
    RunPolicyScenario(tracking_metadata, groups, action, sink, &target, 0.1,
                      previous_position, previous_stiffness, previous_damping);
  }

  // Scenario 3: vendor contract, 29 actions.  The two head joints are absent from the policy
  // maps but present in the full group layout, so composition must carry their fixed prior values.
  {
    VendorTrackingAdapter adapter;
    adapter.Init(vendor_metadata);
    const Eigen::VectorXf action = FixedAction(29, 0.02F);
    AdapterTarget target;
    std::string error;
    CHECK(adapter.BuildTarget(action, kGainMultiplier, &target, &error));
    std::map<std::string, double> previous_position, previous_stiffness, previous_damping;
    SeedLastPublished(full_names, &previous_position, &previous_stiffness, &previous_damping);
    RunPolicyScenario(vendor_metadata, groups, action, sink, &target, 0.1,
                      previous_position, previous_stiffness, previous_damping);
  }

  // Scenario 4: JOINT_DEFAULT transition through completion and one fixed-dt hold step.
  RunJointDefaultScenario(standing_metadata, groups, sink);
}

}  // namespace

int main(int argc, char **argv)
{
  std::string trace_path;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--trace" && i + 1 < argc) {
      trace_path = argv[++i];
    } else {
      std::fprintf(stderr, "usage: %s [--trace OUTPUT.csv]\n", argv[0]);
      return 2;
    }
  }

  TestCompositionRules();
  TestTraceFormat();
  TestTorqueLimit();

  CanonicalCommandTraceSink harness_trace;
  if (!trace_path.empty()) {
    std::string error;
    if (!harness_trace.Configure(trace_path, &error)) {
      std::fprintf(stderr, "cannot configure harness trace: %s\n", error.c_str());
      return 2;
    }
  }
  RunHarness(trace_path.empty() ? nullptr : &harness_trace);
  harness_trace.Close();

  if (g_failures != 0) {
    std::fprintf(stderr, "command path tests: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("command path tests: PASS\n");
  if (!trace_path.empty()) std::printf("canonical trace: %s\n", trace_path.c_str());
  return 0;
}
