// Joint-pose observation proof: the 226-wide reference-free tracking layout, the legacy 164-wide
// layout when the export declares no preview, the exact per-term contents, and the documented
// refusals.  The plan is the production `ObservationPlan`; this suite never subclasses it and
// never opens a graph.
//
// All failures are explicit: the process returns non-zero when any check failed.

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "x2_rl_deploy_controller/joint_pose_observation.h"
#include "x2_rl_deploy_controller/observation_plan.h"
#include "test_support.h"

using x2_test::failures;
using namespace x2::joint_pose;

namespace
{

#define CHECK_NEAR(actual, expected, tolerance) X2_TEST_CHECK_NEAR_WITH_TOLERANCE_17G(actual, expected, tolerance)

bool Contains(const std::string &haystack, const std::string &needle)
{
  return haystack.find(needle) != std::string::npos;
}

std::vector<std::string> JointNames()
{
  std::vector<std::string> names;
  for (int joint = 0; joint < kJointCount; ++joint) names.push_back("joint_" + std::to_string(joint));
  names[12] = "waist_yaw_joint";
  names[13] = "waist_pitch_joint";
  names[14] = "waist_roll_joint";
  return names;
}

PolicyMetadata TrackingMetadata()
{
  PolicyMetadata metadata;
  metadata.joint_names = JointNames();
  metadata.default_joint_pos.assign(kJointCount, 0.0);
  metadata.action_scale.assign(kJointCount, 0.1);
  metadata.joint_stiffness.assign(kJointCount, 10.0);
  metadata.joint_damping.assign(kJointCount, 1.0);
  metadata.observation_names = {"command",          "motion_lookahead", "motion_anchor_ori_b",
                                "base_ang_vel",     "joint_pos",        "joint_vel",
                                "actions"};
  metadata.observation_terms_scale.assign(7, 1.0);
  metadata.command_names = {"motion"};
  metadata.observation_terms_history_length.assign(7, 0);
  metadata.observation_terms_flatten_history_dim.assign(7, true);
  metadata.has_supported_observation_contract = true;
  metadata.motion_lookahead_steps = kLookaheadSteps;
  return metadata;
}

JointPoseFrame Frame(float position_offset, float velocity_offset, float angle)
{
  JointPoseFrame frame;
  frame.q = Eigen::VectorXf(kJointCount);
  frame.dq = Eigen::VectorXf(kJointCount);
  for (int joint = 0; joint < kJointCount; ++joint) {
    frame.q[joint] = position_offset + 0.01F * static_cast<float>(joint);
    frame.dq[joint] = velocity_offset + 0.005F * static_cast<float>(joint);
  }
  frame.anchor = Eigen::Quaternionf(Eigen::AngleAxisf(angle, Eigen::Vector3f(0.0F, 0.0F, 1.0F)));
  return frame;
}

void CompileLayouts()
{
  const PolicyMetadata metadata = TrackingMetadata();
  ObservationPlan plan;
  std::string error;
  CHECK(CompileReferenceFreeTracking(metadata, kLookaheadSteps, &plan, &error));
  CHECK(error.empty());
  CHECK(plan.total_width() == kObservationDim);
  CHECK(plan.total_width() == 226);

  const std::vector<ObservationTermKind> expected_order = {
      ObservationTermKind::COMMAND,         ObservationTermKind::MOTION_LOOKAHEAD,
      ObservationTermKind::MOTION_ANCHOR_ORI_B, ObservationTermKind::BASE_ANG_VEL,
      ObservationTermKind::JOINT_POS,       ObservationTermKind::JOINT_VEL,
      ObservationTermKind::ACTIONS};
  CHECK(plan.terms().size() == expected_order.size());
  int expected_offset = 0;
  const int expected_widths[7] = {62, 62, 6, 3, 31, 31, 31};
  for (std::size_t index = 0; index < expected_order.size(); ++index) {
    const ObservationTermSpec &term = plan.terms()[index];
    CHECK(term.kind == expected_order[index]);
    CHECK(term.offset == expected_offset);
    CHECK(term.width == expected_widths[index]);
    expected_offset += expected_widths[index];
  }
  CHECK(expected_offset == kObservationDim);
  CHECK(plan.OffsetOf(ObservationTermKind::COMMAND) == 0);
  CHECK(plan.OffsetOf(ObservationTermKind::MOTION_LOOKAHEAD) == 62);
  CHECK(plan.OffsetOf(ObservationTermKind::MOTION_ANCHOR_ORI_B) == 124);
  CHECK(plan.OffsetOf(ObservationTermKind::BASE_ANG_VEL) == 130);
  CHECK(plan.OffsetOf(ObservationTermKind::JOINT_POS) == 133);
  CHECK(plan.OffsetOf(ObservationTermKind::JOINT_VEL) == 164);
  CHECK(plan.OffsetOf(ObservationTermKind::ACTIONS) == 195);
  CHECK(plan.WidthOf(ObservationTermKind::MOTION_LOOKAHEAD) == 2 * kJointCount);
  CHECK(plan.requirements().reference_joint_state);
  CHECK(plan.requirements().reference_anchor_orientation);

  // The same terms with no declared preview keep the legacy 164-wide layout.  That layout is
  // compiled by `ObservationPlan::CompileTracking`; `CompileReferenceFreeTracking` documents a
  // positive lookahead as a precondition, so it refuses the zero offset instead of compiling it.
  PolicyMetadata legacy_metadata = metadata;
  legacy_metadata.motion_lookahead_steps = 0;
  ObservationPlan legacy;
  CHECK(ObservationPlan::CompileTracking(legacy_metadata, &legacy, &error));
  CHECK(legacy.total_width() == 164);
  CHECK(legacy.WidthOf(ObservationTermKind::MOTION_LOOKAHEAD) == 0);
  CHECK(legacy.OffsetOf(ObservationTermKind::COMMAND) == 0);
  CHECK(legacy.OffsetOf(ObservationTermKind::MOTION_LOOKAHEAD) == 62);
  CHECK(legacy.OffsetOf(ObservationTermKind::MOTION_ANCHOR_ORI_B) == 62);
  CHECK(legacy.OffsetOf(ObservationTermKind::BASE_ANG_VEL) == 68);
  CHECK(legacy.OffsetOf(ObservationTermKind::JOINT_POS) == 71);
  CHECK(legacy.OffsetOf(ObservationTermKind::JOINT_VEL) == 102);
  CHECK(legacy.OffsetOf(ObservationTermKind::ACTIONS) == 133);

  ObservationPlan refused;
  CHECK(!CompileReferenceFreeTracking(legacy_metadata, 0, &refused, &error));
  CHECK(Contains(error, "positive lookahead"));

  CHECK(!CompileReferenceFreeTracking(metadata, kLookaheadSteps - 1, &refused, &error));
  CHECK(Contains(error, "disagrees with the metadata declaration"));
  CHECK(!CompileReferenceFreeTracking(metadata, kLookaheadSteps, nullptr, &error));
  CHECK(!error.empty());
}

void ObservationContents()
{
  const PolicyMetadata metadata = TrackingMetadata();
  ObservationPlan plan;
  std::string error;
  CHECK(CompileReferenceFreeTracking(metadata, kLookaheadSteps, &plan, &error));

  Eigen::VectorXf default_joint_pos(kJointCount);
  for (int joint = 0; joint < kJointCount; ++joint) {
    default_joint_pos[joint] = 0.1F + 0.001F * static_cast<float>(joint);
  }
  const JointPoseFrame current = Frame(0.5F, -0.2F, 0.3F);
  const JointPoseFrame lookahead = Frame(1.0F, 0.3F, -0.4F);

  AdapterObsContext context;
  context.ang_vel = Eigen::Vector3f(0.1F, 0.2F, 0.3F);
  context.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);
  context.robot_anchor_quat_w =
      Eigen::Quaternionf(Eigen::AngleAxisf(0.2F, Eigen::Vector3f(0.3F, 0.4F, 0.5F).normalized()));
  context.joint_pos = Eigen::VectorXf(kJointCount);
  context.joint_vel = Eigen::VectorXf(kJointCount);
  context.prev_action = Eigen::VectorXf(kJointCount);
  for (int joint = 0; joint < kJointCount; ++joint) {
    context.joint_pos[joint] = default_joint_pos[joint] + 0.05F + 0.001F * static_cast<float>(joint);
    context.joint_vel[joint] = 0.02F * static_cast<float>(joint);
    context.prev_action[joint] = 0.003F * static_cast<float>(joint);
  }

  Eigen::VectorXf observation;
  CHECK(BuildJointPoseObservation(plan, default_joint_pos, current, lookahead, context, &observation,
                                  &error));
  CHECK(observation.size() == kObservationDim);

  const int command = plan.OffsetOf(ObservationTermKind::COMMAND);
  const int motion_lookahead = plan.OffsetOf(ObservationTermKind::MOTION_LOOKAHEAD);
  const int anchor_ori = plan.OffsetOf(ObservationTermKind::MOTION_ANCHOR_ORI_B);
  const int base_ang_vel = plan.OffsetOf(ObservationTermKind::BASE_ANG_VEL);
  const int joint_pos = plan.OffsetOf(ObservationTermKind::JOINT_POS);
  const int joint_vel = plan.OffsetOf(ObservationTermKind::JOINT_VEL);
  const int actions = plan.OffsetOf(ObservationTermKind::ACTIONS);
  for (int joint = 0; joint < kJointCount; ++joint) {
    CHECK_NEAR(observation[command + joint], current.q[joint], 1e-7);
    CHECK_NEAR(observation[command + kJointCount + joint], current.dq[joint], 1e-7);
    CHECK_NEAR(observation[motion_lookahead + joint], lookahead.q[joint], 1e-7);
    CHECK_NEAR(observation[motion_lookahead + kJointCount + joint], lookahead.dq[joint], 1e-7);
    CHECK_NEAR(observation[joint_pos + joint], context.joint_pos[joint] - default_joint_pos[joint], 1e-7);
    CHECK_NEAR(observation[joint_vel + joint], context.joint_vel[joint], 1e-7);
    CHECK_NEAR(observation[actions + joint], context.prev_action[joint], 1e-7);
  }
  const Eigen::Matrix3f anchor_error =
      (context.robot_anchor_quat_w.normalized().conjugate() * current.anchor.normalized()).toRotationMatrix();
  CHECK_NEAR(observation[anchor_ori + 0], anchor_error(0, 0), 1e-7);
  CHECK_NEAR(observation[anchor_ori + 1], anchor_error(0, 1), 1e-7);
  CHECK_NEAR(observation[anchor_ori + 2], anchor_error(1, 0), 1e-7);
  CHECK_NEAR(observation[anchor_ori + 3], anchor_error(1, 1), 1e-7);
  CHECK_NEAR(observation[anchor_ori + 4], anchor_error(2, 0), 1e-7);
  CHECK_NEAR(observation[anchor_ori + 5], anchor_error(2, 1), 1e-7);
  CHECK_NEAR(observation[base_ang_vel + 0], context.ang_vel[0], 1e-7);
  CHECK_NEAR(observation[base_ang_vel + 1], context.ang_vel[1], 1e-7);
  CHECK_NEAR(observation[base_ang_vel + 2], context.ang_vel[2], 1e-7);
}

void ObservationRefusals()
{
  const PolicyMetadata metadata = TrackingMetadata();
  ObservationPlan plan;
  std::string error;
  CHECK(CompileReferenceFreeTracking(metadata, kLookaheadSteps, &plan, &error));

  Eigen::VectorXf default_joint_pos = Eigen::VectorXf::Zero(kJointCount);
  const JointPoseFrame current = Frame(0.5F, -0.2F, 0.3F);
  const JointPoseFrame lookahead = Frame(1.0F, 0.3F, -0.4F);
  AdapterObsContext context;
  context.joint_pos = Eigen::VectorXf::Zero(kJointCount);
  context.joint_vel = Eigen::VectorXf::Zero(kJointCount);
  context.prev_action = Eigen::VectorXf::Zero(kJointCount);
  context.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);

  JointPoseFrame non_finite = current;
  non_finite.q[4] = std::numeric_limits<float>::quiet_NaN();
  Eigen::VectorXf sentinel = Eigen::VectorXf::Constant(kObservationDim, 9.0F);
  CHECK(!BuildJointPoseObservation(plan, default_joint_pos, non_finite, lookahead, context, &sentinel,
                                   &error));
  CHECK(Contains(error, "non-finite"));
  for (int index = 0; index < sentinel.size(); ++index) CHECK(sentinel[index] == 9.0F);

  // A plan that was never compiled is the missing-reference refusal.
  ObservationPlan uncompiled;
  CHECK(!BuildJointPoseObservation(uncompiled, default_joint_pos, current, lookahead, context, &sentinel,
                                   &error));
  CHECK(Contains(error, "not compiled"));

  // A frame with no reference values is refused by width.
  JointPoseFrame empty = current;
  empty.q = Eigen::VectorXf(0, 1);
  CHECK(!BuildJointPoseObservation(plan, default_joint_pos, empty, lookahead, context, &sentinel,
                                   &error));
  CHECK(Contains(error, "frame width"));
}

}  // namespace

int main()
{
  CompileLayouts();
  ObservationContents();
  ObservationRefusals();
  if (failures != 0) {
    std::fprintf(stderr, "joint pose observation tests: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("joint pose observation tests: PASS\n");
  return 0;
}
