// The tracking family's host rules (plan R7).
//
// One implementation file per family.  This file owns every tracking decision the host used to
// spell out inline: the adoption contract (hardware_adoption.cc), the ordered engagement
// refusals (hardware_requests.cc), the arm-modified operator key (hardware_console.cc) and the
// evidence identity (hardware_runtime.h).  The runtime keeps the effects - the named-policy
// dispatch, the mid-RL switch and its near-stillness gate, the reference probe, adapter and
// runner begin, the manager ownership request, the recovery arm, the log lines and the evidence
// events.
//
// No ROS: this file includes the ROS-free interface header and the tracking adapter whose
// metadata contract it applies.  It constructs no node and links no ROS library, so
// tests/policy_family_host_tests.cc exercises it directly.

#include "x2_rl_deploy_controller/policy_family_host.h"

#include "x2_rl_deploy_controller/tracking_adapter.h"

namespace
{
/// The one tracking key, pressed after the 'a' arm modifier.  Unlike the vendor key this byte
/// keeps its meaning in a named run: it selects the PPO tracking policy, or opens the selected
/// bundle's member menu, so the family claims it with no named-experiment override.
constexpr char kTrackingArmKey = '4';

class TrackingFamilyHost final : public PolicyFamilyHost
{
 public:
  PolicyFamilyIdentity EvidenceIdentity() const override
  {
    PolicyFamilyIdentity identity;
    identity.family = PolicyFamilyId::TRACKING;
    identity.active_policy_name = "tracking";
    identity.manager_runner_id = PolicyFamilyOwnerName(PolicyFamilyId::TRACKING);
    identity.request_event = "tracking_policy";
    return identity;
  }

  PolicyFamilyAdoptVerdict Adopt(const PolicyFamilyAdoptFacts &facts) const override
  {
    PolicyFamilyAdoptVerdict verdict;
    if (facts.metadata == nullptr) {
      verdict.refusal = "tracking adoption requires the loaded policy metadata";
      return verdict;
    }
    // The adoption contract IS the adapter's metadata contract: the observation plan, the anchor
    // frame and the physical IMU source are all resolved from the export itself.  Running it
    // through the same adapter class the runtime installs keeps one definition of "a valid
    // tracking policy", so a policy accepted here is the policy the runtime's own Validate
    // accepts.  The facts carry the export's anchor selection because the contract resolves the
    // anchor body and the IMU source from it (tracking_adapter.cc, Validate).
    const std::string anchor_body_name = facts.anchor_body_name != nullptr ? facts.anchor_body_name : "";
    const std::vector<std::string> no_body_names;
    const std::vector<std::string> &body_names = facts.body_names != nullptr ? *facts.body_names : no_body_names;
    TrackingAdapter contract;
    contract.Init(*facts.metadata, "obs", "actions", anchor_body_name, body_names);
    verdict.accepted = contract.Validate(&verdict.refusal);
    return verdict;
  }

  PolicyFamilyEngageVerdict RequestEngage(const PolicyFamilyEngageFacts &facts) const override
  {
    PolicyFamilyEngageVerdict verdict;
    // The refusal order below is the runtime's historical order: observe-only, then the latch,
    // then "this family was not loaded", then the mode, and last the JOINT_DEFAULT gate.
    if (facts.observe_only) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY;
      verdict.detail = "observe-only cannot enter command-producing states";
      return verdict;
    }
    if (facts.latched) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_LATCHED;
      verdict.detail = std::string("latched (") + (facts.latch_reason != nullptr ? facts.latch_reason : "") +
                       ") - restart the controller for a fresh session";
      return verdict;
    }
    if (!facts.configured) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_CONFIGURED;
      verdict.detail = "tracking policy not configured (no tracking_policy block in the config)";
      return verdict;
    }
    if (facts.rl_active) {
      // A mid-RL request never reaches the JOINT_DEFAULT gate: the run is already past it, so
      // this block decides and returns.  The plan lane (diffusion or flow) refuses a+4 and names
      // the key that leaves it; the vendor lane is a restart-only baseline; any other owner is a
      // switch, which the runtime performs after this verdict.
      if (facts.active_policy == static_cast<int>(PolicyFamilyId::FLOW_TRACKING)) {
        verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD;
        verdict.detail =
            "a+4 is the PPO tracking policy and this run selected a flow bundle - press 'a' then '3' "
            "to leave the plan lane";
        return verdict;
      }
      if (facts.active_policy == static_cast<int>(PolicyFamilyId::DIFFUSION_TRACKING)) {
        verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD;
        verdict.detail =
            "a+4 is the PPO tracking policy and this run selected a diffusion bundle - press 'a' then '3' "
            "to leave the D5 lane";
        return verdict;
      }
      if (facts.active_policy == static_cast<int>(PolicyFamilyId::VENDOR_TRACKING)) {
        verdict.action = PolicyFamilyEngageAction::REFUSE_VENDOR_ACTIVE;
        verdict.detail = "leave vendor tracking by restarting from JOINT_DEFAULT; mid-RL switching is disabled";
        return verdict;
      }
      verdict.action = PolicyFamilyEngageAction::ENGAGE;
      return verdict;
    }
    if (facts.blending) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD;
      verdict.detail = "policy switch ignored during RL_BLEND - wait for the blend to finish";
      return verdict;
    }
    if (!facts.joint_default_complete) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_JOINT_DEFAULT_INCOMPLETE;
      verdict.detail = "tracking policy requested before JOINT_DEFAULT completed - ignoring";
      return verdict;
    }
    verdict.action = PolicyFamilyEngageAction::ENGAGE;
    return verdict;
  }

  PolicyFamilyKeyVerdict OnKey(const PolicyFamilyKeyFacts &facts) const override
  {
    PolicyFamilyKeyVerdict verdict;
    if (facts.key != kTrackingArmKey || !facts.arm_satisfied) return verdict;
    verdict.action = PolicyFamilyKeyAction::REQUEST_ENGAGE;
    return verdict;
  }
};
}  // namespace

/// The definition the registry declares.  One host object per family, created on first use.
const PolicyFamilyHost *TrackingFamilyHostAccessor()
{
  static const TrackingFamilyHost host;
  return &host;
}
