// The tennis family's host rules.
//
// One implementation file per family.  The tennis family IS the velocity family with the tennis
// observation: the same runner class, the same adapter, the same six standing terms, plus one ball
// term as the LAST term, which is what makes a velocity export the tennis export.  Two layouts
// qualify: `ball_pos`, the ball centre in the plate frame (105 wide), and `ball_hist_pelvis`, three
// ball samples in the pelvis frame with an age each (112 wide).  This file owns only what the
// runtime must not spell itself: the family identity, the adoption gate that keeps a 102-wide
// export out of a tennis launch, the ordered engagement refusals - including the one gate this
// family adds, a first ball estimate - and the arm key it claims.  The runtime keeps every effect:
// registration, the manager ownership request, the mode, the log lines and the evidence events.
//
// THE BALL GATE HAS NO AGE LIMIT, DELIBERATELY.  `PolicyFamilyEngageFacts::ball_observation_ready`
// is `BallSource::HasValue()`: the source accepted at least one valid estimate, and after that it
// reuses the newest one indefinitely.  Perception runs at about 19 Hz against a 50 Hz policy and
// training models exactly that hold, so an age test here would refuse the normal case.  Read
// `ball_observation_provider.h` before adding one.
//
// No ROS: this file includes the ROS-free interface header and the adapter whose metadata contract
// it applies.  It constructs no node and links no ROS library, so
// tests/policy_family_host_tests.cc exercises it directly.

#include "x2_rl_deploy_controller/policy_family_host.h"

#include "x2_rl_deploy_controller/velocity_adapter.h"

namespace
{
/// The one tennis key, pressed after the 'a' arm modifier.  't' is not a mode key and no other
/// family claims it, so the byte reaches this host alone.
constexpr char kTennisArmKey = 't';

class TennisFamilyHost final : public PolicyFamilyHost
{
 public:
  PolicyFamilyIdentity EvidenceIdentity() const override
  {
    PolicyFamilyIdentity identity;
    identity.family = PolicyFamilyId::TENNIS;
    identity.active_policy_name = "tennis";
    identity.manager_runner_id = PolicyFamilyOwnerName(PolicyFamilyId::TENNIS);
    identity.request_event = "tennis_policy";
    return identity;
  }

  PolicyFamilyAdoptVerdict Adopt(const PolicyFamilyAdoptFacts &facts) const override
  {
    PolicyFamilyAdoptVerdict verdict;
    if (facts.metadata == nullptr) {
      verdict.refusal = "tennis adoption requires the loaded policy metadata";
      return verdict;
    }
    // The adoption contract IS the velocity adapter's metadata contract, run through the same
    // adapter class the runtime installs, so a policy accepted here is a policy the runtime can
    // serve.  That check admits all three velocity layouts, so the family adds the one requirement
    // that makes a policy the TENNIS policy: the export must end with a ball term, either `ball_pos`
    // (105 wide) or the `ball_hist_pelvis` history (112 wide).  Both are accepted because both are
    // the tennis observation; which one the export declares decides only the width.  A launch of the
    // 102-wide standing export declares neither and therefore stays STANDING.
    VelocityAdapter contract;
    contract.Init(*facts.metadata, "obs", "actions");
    if (!contract.Validate(&verdict.refusal)) return verdict;
    if (!VelocityObservationDeclaresBallTerm(*facts.metadata)) {
      verdict.refusal =
          "tennis policy requires a velocity layout whose last term is a ball term: ball_pos "
          "(105 wide) or ball_hist_pelvis (112 wide)";
      return verdict;
    }
    verdict.accepted = true;
    return verdict;
  }

  PolicyFamilyEngageVerdict RequestEngage(const PolicyFamilyEngageFacts &facts) const override
  {
    PolicyFamilyEngageVerdict verdict;
    // The refusal order follows the shared velocity request path - an observe-only or latched run
    // first, then "this family was not loaded", then the mode and the JOINT_DEFAULT gate - and it
    // puts this family's own ball gate after those, so an operator who presses a+t before the first
    // estimate is told about the ball and not about a mode the run is already past.  An
    // observe-only run reports observe-only even when it is also latched.
    if (facts.observe_only || facts.latched) {
      verdict.action = facts.observe_only ? PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY
                                          : PolicyFamilyEngageAction::REFUSE_LATCHED;
      verdict.detail = std::string("tennis request refused: ") +
                       (facts.observe_only ? "observe-only" : "safety latched");
      return verdict;
    }
    if (!facts.configured) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_CONFIGURED;
      verdict.detail = "tennis policy not configured (the loaded velocity export ends with no ball term)";
      return verdict;
    }
    if (facts.blending) {
      // A blend is half a second long and the operator presses 'a' then 't' straight after '3'.
      // Naming the blend is the instruction to wait, not to restart the run.
      verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD;
      verdict.detail =
          "tennis cannot be engaged during a 0.5 s blend - wait until the lane is active, "
          "then press 'a' then 't'";
      return verdict;
    }
    if (!facts.rl_active && !facts.joint_default_complete) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_JOINT_DEFAULT_INCOMPLETE;
      verdict.detail = "tennis requested before JOINT_DEFAULT completed - ignoring";
      return verdict;
    }
    if (!facts.ball_observation_ready) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_NO_BALL_OBSERVATION;
      // The operator's next action is to start the perception process, or to check that it
      // publishes at all.  The line names the SOURCE and not a topic: `source: mocap` subscribes to
      // a relay topic and to no camera topic, and this host cannot see the loaded config, so a
      // hardcoded topic would send a motion-capture operator to a topic no node reads.
      verdict.detail =
          "tennis policy refused: no ball estimate yet from the configured ball source - "
          "start the perception process or the motion-capture relay and wait for the first estimate";
      return verdict;
    }
    if (facts.rl_active && facts.active_policy == static_cast<int>(PolicyFamilyId::TENNIS)) {
      verdict.action = PolicyFamilyEngageAction::REFUSE_ALREADY_ACTIVE;
      verdict.detail = "tennis policy already engaged - ignoring";
      return verdict;
    }
    if (facts.rl_active) {
      // The standing lane is the one policy tennis may replace mid-run: 'a'+3 then 'a'+t keeps the
      // carry pose and only changes the export.  The near-stillness gate is the runtime's, sampled
      // once for every mid-RL switch, and `switch_gate_ok` reports its verdict.  Any other owner is
      // refused, and so is a standing request that arrives without a passed gate.
      if (facts.active_policy == static_cast<int>(PolicyFamilyId::STANDING) && facts.switch_gate_ok) {
        verdict.action = PolicyFamilyEngageAction::ENGAGE;
        return verdict;
      }
      verdict.action = PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD;
      verdict.detail =
          "tennis may only be engaged from JOINT_DEFAULT_HOLD or from the a+3 standing lane "
          "while the robot is near-still; restart from a stable hold";
      return verdict;
    }
    verdict.action = PolicyFamilyEngageAction::ENGAGE;
    return verdict;
  }

  PolicyFamilyKeyVerdict OnKey(const PolicyFamilyKeyFacts &facts) const override
  {
    PolicyFamilyKeyVerdict verdict;
    if (!facts.arm_satisfied) return verdict;
    // One arm key, one owner: a host answers only for the selected bundle's family.  The runtime
    // reports TENNIS for a velocity selection whose export ends with a ball term, so a standing run
    // keeps a+t silent and no other family can consume the byte.
    if (facts.selected_bundle_family == nullptr ||
        *facts.selected_bundle_family != PolicyFamilyId::TENNIS) {
      return verdict;
    }
    if (facts.key == kTennisArmKey) {
      verdict.action = PolicyFamilyKeyAction::REQUEST_ENGAGE;
      return verdict;
    }
    return verdict;
  }
};
}  // namespace

/// The definition the registry declares.  One host object per family, created on first use.
const PolicyFamilyHost *TennisFamilyHostAccessor()
{
  static const TennisFamilyHost host;
  return &host;
}
