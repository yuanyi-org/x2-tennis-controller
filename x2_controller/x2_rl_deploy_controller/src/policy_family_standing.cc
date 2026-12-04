// The standing family's host rules (plan R7).
//
// One implementation file per family.  This file owns every standing decision the host used to
// spell out inline: the ordered engagement refusals (hardware_requests.cc), the arm-modified
// operator key (hardware_console.cc) and the evidence identity (hardware_runtime.h).  The
// runtime keeps the effects - the mid-RL switch and its near-stillness gate, the manager
// ownership request, the log lines and the evidence events.
//
// The STANDING family has TWO policy-manager owners and this file claims only the velocity hold
// POLICY.  The minimum-jerk JOINT_DEFAULT hold is not this family's host: its manager runner is
// policy_family_owner::kJointDefault, its evidence identity is "joint_default" and it runs no
// inference, so it keeps its own path in hardware_requests.cc (RequestJointDefault) untouched.
// `PolicyFamilyIdFromOwner` maps both owners to this family for family-level logic only; a site
// that means the hold names kJointDefault itself.
//
// Adoption is the one operation with no rule to move.  LoadStandingPolicy is the only admission
// for the standing policy and a launch cannot start without it, so AdoptStandingPolicy installs
// members and can never refuse.  The family still answers Adopt, with the uniform accept, so the
// seam has one shape and a later refusal has one place to live.
//
// No ROS: this file includes the ROS-free interface header only.  It constructs no node and
// links no ROS library, so tests/policy_family_host_tests.cc exercises it directly.

#include "x2_rl_deploy_controller/policy_family_host.h"

namespace
{
/// The one standing key, pressed after the 'a' arm modifier.
constexpr char kStandingArmKey = '3';

class StandingFamilyHost final : public PolicyFamilyHost
{
 public:
  PolicyFamilyIdentity EvidenceIdentity() const override
  {
    PolicyFamilyIdentity identity;
    identity.family = PolicyFamilyId::STANDING;
    // The velocity hold's label.  The JOINT_DEFAULT hold reports its own owner name instead
    // (evidence_log.cc, ManagerEvidenceIdentity) and never reaches this identity.
    identity.active_policy_name = "standing";
    identity.manager_runner_id = PolicyFamilyOwnerName(PolicyFamilyId::STANDING);
    identity.request_event = "standing_policy";
    return identity;
  }

  PolicyFamilyAdoptVerdict Adopt(const PolicyFamilyAdoptFacts &facts) const override
  {
    // There is no standing adoption refusal: the loader admitted this policy before the runtime
    // installed it (see this file's header).  Reporting the uniform accept keeps Adopt total
    // without inventing a rule the launch does not have.
    (void)facts;
    PolicyFamilyAdoptVerdict verdict;
    verdict.accepted = true;
    return verdict;
  }

  PolicyFamilyEngageVerdict RequestEngage(const PolicyFamilyEngageFacts &facts) const override
  {
    PolicyFamilyEngageVerdict verdict;
    // The refusal order below is the runtime's historical order: observe-only, then the latch,
    // then the mode, and last the JOINT_DEFAULT gate.  There is no "not configured" refusal: a
    // launch without a standing policy never starts, so `configured` is a fact this family does
    // not read.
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
    if (facts.rl_active) {
      // A mid-RL request never reaches the JOINT_DEFAULT gate: the run is already past it, so
      // this block decides and returns.  The vendor lane is a restart-only baseline; the
      // standing policy refusing itself is a no-op.  Any other owner is the switch, which the
      // runtime performs after this verdict.
      if (facts.active_policy == static_cast<int>(PolicyFamilyId::VENDOR_TRACKING)) {
        verdict.action = PolicyFamilyEngageAction::REFUSE_VENDOR_ACTIVE;
        verdict.detail = "leave vendor tracking by restarting from JOINT_DEFAULT; mid-RL switching is disabled";
        return verdict;
      }
      if (facts.active_policy == static_cast<int>(PolicyFamilyId::STANDING)) {
        verdict.action = PolicyFamilyEngageAction::REFUSE_ALREADY_ACTIVE;
        verdict.detail = "standing policy already active - ignoring";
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
      verdict.detail = "standing policy requested before JOINT_DEFAULT completed - ignoring";
      return verdict;
    }
    verdict.action = PolicyFamilyEngageAction::ENGAGE;
    return verdict;
  }

  PolicyFamilyKeyVerdict OnKey(const PolicyFamilyKeyFacts &facts) const override
  {
    PolicyFamilyKeyVerdict verdict;
    if (facts.key != kStandingArmKey || !facts.arm_satisfied) return verdict;
    verdict.action = PolicyFamilyKeyAction::REQUEST_ENGAGE;
    return verdict;
  }
};
}  // namespace

/// The definition the registry declares.  One host object per family, created on first use.
const PolicyFamilyHost *StandingFamilyHostAccessor()
{
  static const StandingFamilyHost host;
  return &host;
}
