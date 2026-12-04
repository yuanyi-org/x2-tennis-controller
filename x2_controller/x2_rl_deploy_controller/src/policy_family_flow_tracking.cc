// The flow_tracking family's host rules (plan F3).
//
// One implementation file per family.  The flow family shares the D5 lane with
// DIFFUSION_TRACKING, so this file owns only what differs: the family identity, the adoption
// gate, the ordered engagement refusals, and the two arm-modified plan keys.  The runtime keeps
// every effect - session and lane installation, the manager ownership request, the runner
// preparation, the log lines and the evidence events.
//
// No ROS: this file includes the ROS-free interface header only.  It constructs no node and
// links no ROS library, so the flow runner suite exercises it directly.

#include "x2_rl_deploy_controller/policy_family_host.h"

namespace
{
/// The one unguided plan key, pressed after the 'a' arm modifier.  The key belongs to the plan
/// interface, not to a family: the host whose family matches the selected bundle answers it.
constexpr char kUnguidedPlanArmKey = '7';
/// The guided plan key is deliberately NOT claimed here.  A flow bundle may declare guidance
/// references, and the guided engagement is a request overlay the shared lane already serves, so
/// the byte falls through to the one guidance menu that lists this bundle's references.

class FlowTrackingFamilyHost final : public PolicyFamilyHost
{
 public:
  PolicyFamilyIdentity EvidenceIdentity() const override
  {
    PolicyFamilyIdentity identity;
    identity.family = PolicyFamilyId::FLOW_TRACKING;
    identity.active_policy_name = "flow_tracking";
    identity.manager_runner_id = PolicyFamilyOwnerName(PolicyFamilyId::FLOW_TRACKING);
    identity.request_event = "flow_tracking_policy";
    return identity;
  }

  PolicyFamilyAdoptVerdict Adopt(const PolicyFamilyAdoptFacts &facts) const override
  {
    PolicyFamilyAdoptVerdict verdict;
    // The D5 bundle closure is the flow contract and it is checked by AdoptFlowPolicy before this
    // host sees the request.  The metadata pointer is the only fact this seam carries, so its
    // absence is the one refusal the host can state without inventing a second bundle check.
    if (facts.metadata == nullptr) {
      verdict.refusal = "flow tracking adoption requires the loaded policy metadata";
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
      verdict.detail = std::string("flow tracking request refused: ") +
                       (facts.observe_only ? "observe-only" : "safety latched");
      return verdict;
    }
    if (!facts.configured) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_CONFIGURED;
      verdict.detail = "flow tracking policy not configured (no flow bundle selected)";
      return verdict;
    }
    if (facts.rl_active &&
        facts.active_policy == static_cast<int>(PolicyFamilyId::FLOW_TRACKING)) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_ALREADY_ACTIVE;
      verdict.detail = "flow tracking policy already engaged - ignoring";
      return verdict;
    }
    if (facts.blending) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD;
      verdict.detail =
          "flow tracking may only be engaged from JOINT_DEFAULT_HOLD; restart from a stable hold";
      return verdict;
    }
    if (!facts.rl_active && !facts.joint_default_complete) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_JOINT_DEFAULT_INCOMPLETE;
      verdict.detail = "flow tracking requested before JOINT_DEFAULT completed - ignoring";
      return verdict;
    }
    verdict.action = PolicyFamilyEngageAction::ENGAGE;
    return verdict;
  }

  PolicyFamilyKeyVerdict OnKey(const PolicyFamilyKeyFacts &facts) const override
  {
    PolicyFamilyKeyVerdict verdict;
    if (!facts.arm_satisfied) return verdict;
    // One arm key, one owner: a host answers only for the selected bundle's family.  A diffusion
    // bundle therefore keeps its existing hand-written a+7/a+8 path.
    if (facts.selected_bundle_family == nullptr ||
        *facts.selected_bundle_family != PolicyFamilyId::FLOW_TRACKING) {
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
const PolicyFamilyHost *FlowTrackingFamilyHostAccessor()
{
  static const FlowTrackingFamilyHost host;
  return &host;
}
