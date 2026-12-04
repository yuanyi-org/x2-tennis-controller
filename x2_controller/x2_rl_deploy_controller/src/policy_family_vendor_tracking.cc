// The vendor_tracking family's host rules (plan R7).
//
// One implementation file per family.  This file owns every vendor_tracking decision the host
// used to spell out inline: the adoption contract (hardware_adoption.cc), the ordered
// engagement refusals (hardware_requests.cc), the arm-modified operator key
// (hardware_console.cc) and the evidence identity (hardware_runtime.h).  The runtime keeps the
// effects - session and adapter installation, the near-stillness probe, the manager ownership
// request, the runner BeginReference, the log lines and the evidence events.
//
// No ROS: this file includes the ROS-free interface header and the vendor adapter whose
// metadata contract it applies.  It constructs no node and links no ROS library, so
// tests/policy_family_host_tests.cc exercises it directly.

#include "x2_rl_deploy_controller/policy_family_host.h"

#include "x2_rl_deploy_controller/vendor_tracking_adapter.h"

namespace
{
/// The one vendor key, pressed after the 'a' arm modifier.  A named experiment reserves this
/// byte for the legacy run and uses a+4 for its own bundle.
constexpr char kVendorArmKey = '5';

class VendorTrackingFamilyHost final : public PolicyFamilyHost
{
 public:
  PolicyFamilyIdentity EvidenceIdentity() const override
  {
    PolicyFamilyIdentity identity;
    identity.family = PolicyFamilyId::VENDOR_TRACKING;
    identity.active_policy_name = "vendor_tracking";
    identity.manager_runner_id = PolicyFamilyOwnerName(PolicyFamilyId::VENDOR_TRACKING);
    identity.request_event = "vendor_tracking_policy";
    return identity;
  }

  PolicyFamilyAdoptVerdict Adopt(const PolicyFamilyAdoptFacts &facts) const override
  {
    PolicyFamilyAdoptVerdict verdict;
    if (facts.metadata == nullptr) {
      verdict.refusal = "vendor tracking adoption requires the loaded policy metadata";
      return verdict;
    }
    // The adoption contract IS the adapter's metadata contract.  Running it through the same
    // adapter class the runtime installs keeps one definition of "a valid vendor policy", so a
    // policy accepted here is the policy the runtime's own Validate accepts.
    VendorTrackingAdapter contract;
    contract.Init(*facts.metadata);
    verdict.accepted = contract.Validate(&verdict.refusal);
    return verdict;
  }

  PolicyFamilyEngageVerdict RequestEngage(const PolicyFamilyEngageFacts &facts) const override
  {
    PolicyFamilyEngageVerdict verdict;
    // The refusal order below is the runtime's historical order: a latched or observe-only run
    // first, then "this family was not loaded", then the mode, and last the JOINT_DEFAULT gate.
    // An observe-only run reports observe-only even when it is also latched.
    if (facts.observe_only || facts.latched) {
      verdict.action =
          facts.observe_only ? PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY : PolicyFamilyEngageAction::REFUSE_LATCHED;
      verdict.detail = std::string("vendor tracking request refused: ") +
                       (facts.observe_only ? "observe-only" : "safety latched");
      return verdict;
    }
    if (!facts.configured) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_CONFIGURED;
      verdict.detail = "vendor tracking policy not configured (no vendor_tracking_policy block)";
      return verdict;
    }
    if (facts.rl_active || facts.blending) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD;
      verdict.detail = "vendor tracking may only be engaged from JOINT_DEFAULT_HOLD; restart from a stable hold";
      return verdict;
    }
    if (!facts.joint_default_complete) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_JOINT_DEFAULT_INCOMPLETE;
      verdict.detail = "vendor tracking requested before JOINT_DEFAULT completed - ignoring";
      return verdict;
    }
    verdict.action = PolicyFamilyEngageAction::ENGAGE;
    return verdict;
  }

  PolicyFamilyKeyVerdict OnKey(const PolicyFamilyKeyFacts &facts) const override
  {
    PolicyFamilyKeyVerdict verdict;
    if (facts.key != kVendorArmKey || !facts.arm_satisfied) return verdict;
    if (facts.named_policy_mode) {
      verdict.action = PolicyFamilyKeyAction::WARN_NAMED_EXPERIMENT_ONLY;
      verdict.detail = std::string("named experiment '") +
                       (facts.selected_policy_name != nullptr ? facts.selected_policy_name : "") +
                       "' uses a+4; a+5 is legacy-only";
      return verdict;
    }
    verdict.action = PolicyFamilyKeyAction::REQUEST_ENGAGE;
    return verdict;
  }
};
}  // namespace

/// The definition the registry declares.  One host object per family, created on first use.
const PolicyFamilyHost *VendorTrackingFamilyHostAccessor()
{
  static const VendorTrackingFamilyHost host;
  return &host;
}
