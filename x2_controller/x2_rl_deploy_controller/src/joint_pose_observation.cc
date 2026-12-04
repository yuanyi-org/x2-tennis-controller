// The reference-free tracker's observation: plan compilation and per-tick assembly.
//
// Term contents follow the frozen tracking adapter's encoders, because the tracker is a tracking
// export trained with the same term definitions:
//   command            reference q[31] then dq[31] at the current tick
//   motion_lookahead   reference q[31] then dq[31] at current + lookahead_steps
//   motion_anchor_ori_b the first two columns of R(robot_anchor^-1 * reference_anchor), row major
//   projected_gravity  the measured pelvis-frame gravity
//   base_ang_vel       the measured body-frame angular velocity
//   joint_pos          measured joint position minus the metadata default
//   joint_vel          measured joint velocity
//   actions            the previous accepted raw action
// Each term is then multiplied by its exported scale, exactly once.

#include "x2_rl_deploy_controller/joint_pose_observation.h"

#include <cmath>
#include <string>
#include <utility>

namespace x2::joint_pose
{
namespace
{
bool Fail(std::string *error, const std::string &text)
{
  if (error) *error = text;
  return false;
}

bool ValidQuaternion(const Eigen::Quaternionf &quat)
{
  return quat.coeffs().allFinite() && std::isfinite(quat.norm()) && quat.norm() > 1e-6F;
}

bool ValidUnitGravity(const Eigen::Vector3f &gravity)
{
  return gravity.allFinite() && std::abs(gravity.norm() - 1.0F) <= 0.05F;
}
}  // namespace

bool CompileReferenceFreeTracking(const PolicyMetadata &metadata, int lookahead_steps, ObservationPlan *plan,
                                  std::string *error)
{
  if (plan == nullptr) return Fail(error, "reference-free tracking plan output is null");
  if (lookahead_steps < 1) return Fail(error, "reference-free tracking requires a positive lookahead step count");
  // The metadata declares the offset the graph was trained with.  A caller that disagrees would
  // feed a differently shaped observation than the graph expects, so the two must agree here.
  if (metadata.motion_lookahead_steps != lookahead_steps) {
    return Fail(error, "reference-free tracking lookahead " + std::to_string(lookahead_steps) +
                           " disagrees with the metadata declaration " +
                           std::to_string(metadata.motion_lookahead_steps));
  }
  // The width rule is driven by the metadata field, which the check above has just shown equals
  // the offset this family runs, so the plan compiler needs no second argument.
  ObservationPlan candidate;
  if (!ObservationPlan::CompileTracking(metadata, &candidate, error)) return false;

  const int joint_count = static_cast<int>(metadata.joint_names.size());
  const int lookahead_width = candidate.WidthOf(ObservationTermKind::MOTION_LOOKAHEAD);
  if (lookahead_width != 2 * joint_count) {
    return Fail(error, "reference-free tracking requires a motion_lookahead term of " +
                           std::to_string(2 * joint_count) + " values, got " +
                           std::to_string(lookahead_width));
  }
  if (candidate.total_width() != kObservationDim) {
    return Fail(error, "reference-free tracking observation is " + std::to_string(candidate.total_width()) +
                           " wide, expected " + std::to_string(kObservationDim));
  }
  if (!candidate.requirements().reference_joint_state) {
    return Fail(error, "reference-free tracking requires the command term to come from the reference source");
  }
  if (!candidate.requirements().reference_anchor_orientation) {
    return Fail(error, "reference-free tracking requires motion_anchor_ori_b to come from the reference source");
  }
  *plan = std::move(candidate);
  if (error) error->clear();
  return true;
}

bool BuildJointPoseObservation(const ObservationPlan &plan, const Eigen::VectorXf &default_joint_pos,
                               const JointPoseFrame &current, const JointPoseFrame &lookahead,
                               const AdapterObsContext &ctx, Eigen::VectorXf *obs, std::string *error)
{
  if (obs == nullptr) return Fail(error, "reference-free tracking observation output is null");
  if (plan.total_width() != kObservationDim) {
    return Fail(error, "reference-free tracking plan is not compiled");
  }
  const int joint_count = static_cast<int>(default_joint_pos.size());
  if (joint_count != kJointCount) {
    return Fail(error, "reference-free tracking default joint position has " + std::to_string(joint_count) +
                           " values, expected 31");
  }
  if (current.q.size() != kJointCount || current.dq.size() != kJointCount ||
      lookahead.q.size() != kJointCount || lookahead.dq.size() != kJointCount) {
    return Fail(error, "reference-free tracking frame width must be 31 positions and 31 velocities");
  }
  if (!current.q.allFinite() || !current.dq.allFinite() || !lookahead.q.allFinite() ||
      !lookahead.dq.allFinite()) {
    return Fail(error, "reference-free tracking frame contains a non-finite value");
  }
  if (!ValidQuaternion(ctx.robot_anchor_quat_w) || !ValidQuaternion(current.anchor)) {
    return Fail(error, "reference-free tracking anchor quaternion is non-finite or degenerate");
  }
  if (ctx.joint_pos.size() != kJointCount || ctx.joint_vel.size() != kJointCount ||
      ctx.prev_action.size() != kJointCount) {
    return Fail(error, "reference-free tracking context width must be 31 for joint position, velocity and action");
  }
  if (!ctx.joint_pos.allFinite() || !ctx.joint_vel.allFinite() || !ctx.prev_action.allFinite()) {
    return Fail(error, "reference-free tracking context contains a non-finite value");
  }
  const ObservationSensorRequirements &requirements = plan.requirements();
  if (requirements.base_ang_vel && !ctx.ang_vel.allFinite()) {
    return Fail(error, "reference-free tracking base_ang_vel contains a non-finite value");
  }
  if (requirements.projected_gravity && !ValidUnitGravity(ctx.projected_gravity)) {
    return Fail(error, "reference-free tracking projected_gravity is non-finite or not a unit vector");
  }
  if (!current.anchor.coeffs().allFinite() || !lookahead.anchor.coeffs().allFinite()) {
    return Fail(error, "reference-free tracking reference anchor contains a non-finite value");
  }

  Eigen::VectorXf assembled = Eigen::VectorXf::Zero(plan.total_width());
  const Eigen::Matrix3f anchor_error =
      (ctx.robot_anchor_quat_w.normalized().conjugate() * current.anchor.normalized()).toRotationMatrix();
  for (const ObservationTermSpec &term : plan.terms()) {
    if (term.width == 0) continue;
    auto segment = assembled.segment(term.offset, term.width);
    switch (term.kind) {
      case ObservationTermKind::COMMAND:
        segment.head(kJointCount) = current.q;
        segment.tail(kJointCount) = current.dq;
        break;
      case ObservationTermKind::MOTION_LOOKAHEAD:
        segment.head(kJointCount) = lookahead.q;
        segment.tail(kJointCount) = lookahead.dq;
        break;
      case ObservationTermKind::PROJECTED_GRAVITY:
        segment = ctx.projected_gravity;
        break;
      case ObservationTermKind::MOTION_ANCHOR_ORI_B:
        segment << anchor_error(0, 0), anchor_error(0, 1), anchor_error(1, 0), anchor_error(1, 1),
            anchor_error(2, 0), anchor_error(2, 1);
        break;
      case ObservationTermKind::BASE_ANG_VEL:
        segment = ctx.ang_vel;
        break;
      case ObservationTermKind::JOINT_POS:
        segment = ctx.joint_pos - default_joint_pos;
        break;
      case ObservationTermKind::JOINT_VEL:
        segment = ctx.joint_vel;
        break;
      case ObservationTermKind::ACTIONS:
        segment = ctx.prev_action;
        break;
    }
    segment *= term.scale;
  }
  if (!assembled.allFinite()) {
    return Fail(error, "reference-free tracking observation assembly contains a non-finite value");
  }
  *obs = std::move(assembled);
  if (error) error->clear();
  return true;
}

}  // namespace x2::joint_pose
