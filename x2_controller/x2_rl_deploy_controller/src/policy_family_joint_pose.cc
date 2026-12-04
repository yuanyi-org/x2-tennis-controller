// The joint_pose_tracking family's host rules.
//
// One implementation file per family.  The family has one policy graph - the reference-free
// tracker - and one manager runner.  This file owns only what the runtime must not spell itself:
// the family identity, the adoption gate, the ordered engagement refusals and the arm key it
// claims.  The runtime keeps every effect: session and runner installation, the manager ownership
// request, preparation, log lines and evidence events.
//
// No ROS: this file includes the ROS-free interface header only.
//
// The family is deliberately NOT simulation-gated.  Its descriptor states nothing about the state
// source, so this file adds no launch-mode, state-source or hardware-admission rule; the existing
// safety shell, sensor freshness gates and operator procedure remain the only limits.

#include "x2_rl_deploy_controller/policy_family_host.h"

namespace
{
/// The plan key, pressed after the 'a' arm modifier.  The key belongs to the plan interface; the
/// host whose family matches the selected bundle answers it, so the D5 plan family and this family
/// never both consume one byte.
constexpr char kUnguidedPlanArmKey = '7';

class JointPoseFamilyHost final : public PolicyFamilyHost
{
 public:
  PolicyFamilyIdentity EvidenceIdentity() const override
  {
    PolicyFamilyIdentity identity;
    identity.family = PolicyFamilyId::JOINT_POSE_TRACKING;
    identity.active_policy_name = "joint_pose_tracking";
    identity.manager_runner_id = PolicyFamilyOwnerName(PolicyFamilyId::JOINT_POSE_TRACKING);
    identity.request_event = "joint_pose_tracking_policy";
    return identity;
  }

  PolicyFamilyAdoptVerdict Adopt(const PolicyFamilyAdoptFacts &facts) const override
  {
    PolicyFamilyAdoptVerdict verdict;
    // The bundle closure itself is checked by AdoptJointPosePolicy before this host sees the
    // request.  The metadata pointer is the only loaded-descriptor fact this seam carries, so its
    // absence is the one refusal the host can state without inventing a second bundle check.
    if (facts.metadata == nullptr) {
      verdict.refusal = "joint pose tracking adoption requires the loaded joint-pose descriptor";
      return verdict;
    }
    verdict.accepted = true;
    return verdict;
  }

  PolicyFamilyEngageVerdict RequestEngage(const PolicyFamilyEngageFacts &facts) const override
  {
    PolicyFamilyEngageVerdict verdict;
    // The refusal order follows the shared plan-engine request path: an observe-only or latched
    // run first, then "this family was not loaded", then the mode, and last the JOINT_DEFAULT
    // gate.  An observe-only run reports observe-only even when it is also latched.
    if (facts.observe_only || facts.latched) {
      verdict.action = facts.observe_only ? PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY
                                          : PolicyFamilyEngageAction::REFUSE_LATCHED;
      verdict.detail = std::string("joint pose tracking request refused: ") +
                       (facts.observe_only ? "observe-only" : "safety latched");
      return verdict;
    }
    if (!facts.configured) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_CONFIGURED;
      verdict.detail = "joint pose tracking policy not configured (no joint-pose bundle selected)";
      return verdict;
    }
    if (facts.rl_active &&
        facts.active_policy == static_cast<int>(PolicyFamilyId::JOINT_POSE_TRACKING)) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_ALREADY_ACTIVE;
      verdict.detail = "joint pose tracking policy already engaged - ignoring";
      return verdict;
    }
    if (facts.blending) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD;
      verdict.detail =
          "joint pose tracking may only be engaged from JOINT_DEFAULT_HOLD; restart from a stable hold";
      return verdict;
    }
    if (!facts.rl_active && !facts.joint_default_complete) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_JOINT_DEFAULT_INCOMPLETE;
      verdict.detail = "joint pose tracking requested before JOINT_DEFAULT completed - ignoring";
      return verdict;
    }
    verdict.action = PolicyFamilyEngageAction::ENGAGE;
    return verdict;
  }

  PolicyFamilyKeyVerdict OnKey(const PolicyFamilyKeyFacts &facts) const override
  {
    PolicyFamilyKeyVerdict verdict;
    if (!facts.arm_satisfied) return verdict;
    // One arm key, one owner: a host answers only for the selected bundle's family.  A D5 bundle
    // therefore keeps its own a+7 path.
    if (facts.selected_bundle_family == nullptr ||
        *facts.selected_bundle_family != PolicyFamilyId::JOINT_POSE_TRACKING) {
      return verdict;
    }
    if (facts.key == kUnguidedPlanArmKey) {
      verdict.action = PolicyFamilyKeyAction::REQUEST_ENGAGE;
      return verdict;
    }
    return verdict;
  }
};
}  // namespace

/// The definition the registry declares.  One host object per family, created on first use.
const PolicyFamilyHost *JointPoseFamilyHostAccessor()
{
  static const JointPoseFamilyHost host;
  return &host;
}
