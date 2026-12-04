// Policy-family host seam tests (plan R7: vendor_tracking, tracking, standing, the F3
// flow_tracking host, the joint-pose host and the tennis host are on the seam; vae_tracking and
// diffusion_tracking are not, and this file asserts that too).
//
// ROS-free by construction, which is R7's precondition.  This file includes only the ROS-free
// interface header, the adapters whose metadata contracts the families apply, and
// test_support.h.  It constructs no rclcpp node, calls no rclcpp::init, and its CMake target
// (x2_policy_family_host_tests) links no ROS library: the log line of a refusal and the
// evidence identity of the family are asserted here, not in a running controller.
//
// What the assertions pin, in the order the runtime evaluates it:
//   * the registration table names exactly the migrated families and leaves the others on the
//     runtime's hand-written path,
//   * each family's evidence identity is the one name the console and the evidence log use,
//   * the adoption contract accepts the SDK's 29-joint vendor metadata and the 31-joint tracking
//     metadata, and refuses a changed one, a missing metadata pointer and a per-joint vector
//     that is the wrong length,
//   * the engagement refusal order and every refusal sentence the operator sees, including the
//     latch sentence that names the safety supervisor's reason and the mid-RL refusals that
//     depend on which policy owns command output,
//   * the arm-modified keys, the vendor named-experiment override, the arm gate that precedes
//     it and the bytes a host does not claim,
//   * the catalog-family to host-id conversion maps by name, refuses the flow family, and does
//     not agree with the raw cast the two enumeration orders would allow,
//   * each family's policy-manager owner name is the string its registration used before the
//     constant existed, every registered runner id has its own constant, and the one
//     owner-name to family-id conversion maps every id and refuses a name no family owns,
//   * the tennis family's own gate: it accepts a velocity export whose last term is a ball term,
//     either `ball_pos` (105 wide) or `ball_hist_pelvis` (112 wide), and it refuses engagement
//     until one ball estimate has been accepted (no age or stamp condition).

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_family_host.h"
#include "x2_rl_deploy_controller/tracking_adapter.h"
#include "x2_rl_deploy_controller/vendor_tracking_adapter.h"

#include "test_support.h"

using x2_test::failures;

namespace
{
/// The SDK's kuailechongbai metadata: 29 joints, the 7-term observation layout and the frozen
/// per-term scales.  `joint_count` is a parameter so a test can hand the contract a policy that
/// is one joint short.
PolicyMetadata VendorSdkMetadata(int joint_count = 29)
{
  PolicyMetadata metadata;
  for (int i = 0; i < joint_count; ++i) metadata.joint_names.push_back("joint_" + std::to_string(i));
  metadata.default_joint_pos.assign(static_cast<std::size_t>(joint_count), 0.0);
  metadata.joint_stiffness.assign(static_cast<std::size_t>(joint_count), 30.0);
  metadata.joint_damping.assign(static_cast<std::size_t>(joint_count), 1.0);
  metadata.action_scale.assign(static_cast<std::size_t>(joint_count), 0.25);
  metadata.observation_names = {"reference_joint_pos", "reference_joint_vel", "projected_gravity", "base_ang_vel",
                                "joint_pos", "joint_vel", "actions"};
  metadata.observation_terms_scale = {1.0, 1.0, 1.0, 0.25, 1.0, 0.05, 1.0};
  metadata.command_names = {"motion"};
  return metadata;
}

/// The tracking export's metadata: 31 joints, the embedded-reference observation layout and a
/// torso anchor.  `joint_count` is a parameter so a test can hand the contract a policy that is
/// one joint short.
PolicyMetadata TrackingMetadata(int joint_count = 31)
{
  PolicyMetadata metadata;
  for (int i = 0; i < joint_count; ++i) metadata.joint_names.push_back("joint_" + std::to_string(i));
  metadata.default_joint_pos.assign(static_cast<std::size_t>(joint_count), 0.0);
  metadata.joint_stiffness.assign(static_cast<std::size_t>(joint_count), 30.0);
  metadata.joint_damping.assign(static_cast<std::size_t>(joint_count), 1.0);
  metadata.action_scale.assign(static_cast<std::size_t>(joint_count), 0.25);
  metadata.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel", "joint_pos",
                                "joint_vel", "actions"};
  metadata.observation_terms_scale.assign(7, 1.0);
  metadata.observation_terms_history_length.assign(7, 0);
  metadata.observation_terms_flatten_history_dim.assign(7, true);
  metadata.command_names = {"motion"};
  metadata.has_supported_observation_contract = true;
  return metadata;
}

/// The velocity export's metadata: the six standing terms in the adapter's own order, and the
/// tennis `ball_pos` term appended last when `with_ball` is true (105 wide instead of 102).
/// `joint_count` is a parameter so a test can hand the contract a policy of another width.
PolicyMetadata VelocityMetadata(bool with_ball, int joint_count = 31)
{
  PolicyMetadata metadata;
  for (int i = 0; i < joint_count; ++i) metadata.joint_names.push_back("joint_" + std::to_string(i));
  metadata.default_joint_pos.assign(static_cast<std::size_t>(joint_count), 0.0);
  metadata.joint_stiffness.assign(static_cast<std::size_t>(joint_count), 30.0);
  metadata.joint_damping.assign(static_cast<std::size_t>(joint_count), 1.0);
  metadata.action_scale.assign(static_cast<std::size_t>(joint_count), 0.25);
  metadata.observation_names = {"base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command"};
  if (with_ball) metadata.observation_names.push_back("ball_pos");
  metadata.observation_terms_scale.assign(metadata.observation_names.size(), 1.0);
  metadata.command_names = {"twist"};
  return metadata;
}

/// The 112-wide tennis history export's metadata: 31 joints, the 29 joints it drives named as
/// actions (the two trailing fixture joints stand in for the unactuated head joints), and the ball
/// history term appended last.
PolicyMetadata VelocityHistoryMetadata()
{
  PolicyMetadata metadata = VelocityMetadata(/*with_ball=*/false);
  for (int i = 0; i + 2 < 31; ++i) metadata.action_joint_names.push_back(metadata.joint_names[static_cast<std::size_t>(i)]);
  metadata.action_scale.assign(29, 0.25);
  metadata.observation_names.push_back("ball_hist_pelvis");
  metadata.observation_terms_scale.assign(metadata.observation_names.size(), 1.0);
  return metadata;
}

/// The facts of a launch that may engage: nothing wrong, all prerequisites met.
PolicyFamilyEngageFacts EngageableFacts()
{
  PolicyFamilyEngageFacts facts;
  facts.observe_only = false;
  facts.latched = false;
  facts.configured = true;
  facts.rl_active = false;
  facts.blending = false;
  facts.joint_default_complete = true;
  return facts;
}

const PolicyFamilyHost *VendorFamily()
{
  return FindPolicyFamilyHost(PolicyFamilyId::VENDOR_TRACKING);
}

const PolicyFamilyHost *TrackingFamily()
{
  return FindPolicyFamilyHost(PolicyFamilyId::TRACKING);
}

const PolicyFamilyHost *StandingFamily()
{
  return FindPolicyFamilyHost(PolicyFamilyId::STANDING);
}

const PolicyFamilyHost *FlowFamily()
{
  return FindPolicyFamilyHost(PolicyFamilyId::FLOW_TRACKING);
}

const PolicyFamilyHost *TennisFamily()
{
  return FindPolicyFamilyHost(PolicyFamilyId::TENNIS);
}
}  // namespace

void TestPolicyFamilyRegistration()
{
  // ------------------------------------------------------------ registration table ----
  // The migrated families are registered; the others are deliberately not, so a family cannot
  // change its runtime behaviour merely by being present in this table.
  const PolicyFamilyHost *vendor = VendorFamily();
  CHECK(vendor != nullptr);
  const PolicyFamilyHost *tracking = TrackingFamily();
  CHECK(tracking != nullptr);
  const PolicyFamilyHost *standing = StandingFamily();
  CHECK(standing != nullptr);
  const PolicyFamilyHost *flow = FlowFamily();
  CHECK(flow != nullptr);
  const PolicyFamilyHost *tennis = TennisFamily();
  CHECK(tennis != nullptr);
  CHECK(FindPolicyFamilyHost(PolicyFamilyId::VAE_TRACKING) == nullptr);
  CHECK(FindPolicyFamilyHost(PolicyFamilyId::DIFFUSION_TRACKING) == nullptr);

  // The keyboard iterates this list, so it must hold exactly the registered families and no
  // duplicate: a duplicated host would answer one byte twice.
  const std::vector<const PolicyFamilyHost *> &registered = RegisteredPolicyFamilyHosts();
  CHECK(registered.size() == 6U);
  if (registered.size() == 6U) {
    CHECK(registered[0] == vendor);
    CHECK(registered[1] == tracking);
    CHECK(registered[2] == standing);
    CHECK(registered[3] == flow);
    CHECK(registered[4] == FindPolicyFamilyHost(PolicyFamilyId::JOINT_POSE_TRACKING));
    CHECK(registered[5] == tennis);
  }

  // Family-identity uniqueness. `FindPolicyFamilyHost` matches on the host's own reported family,
  // so two hosts claiming one family would make the lookup return whichever is listed first: the
  // other host would never engage, and nothing would report an error. Assert the property the
  // lookup depends on - one host per family - and that the lookup then returns that exact host.
  for (std::size_t i = 0; i < registered.size(); ++i) {
    CHECK(registered[i] != nullptr);
    if (registered[i] == nullptr) continue;
    const PolicyFamilyIdentity identity = registered[i]->EvidenceIdentity();
    CHECK(identity.manager_runner_id != nullptr);
    CHECK(identity.manager_runner_id != nullptr && identity.manager_runner_id[0] != '\0');
    CHECK(identity.active_policy_name != nullptr && identity.active_policy_name[0] != '\0');
    CHECK(FindPolicyFamilyHost(identity.family) == registered[i]);
    for (std::size_t j = i + 1; j < registered.size(); ++j) {
      CHECK(registered[j] != nullptr);
      if (registered[j] == nullptr) continue;
      CHECK(registered[j]->EvidenceIdentity().family != identity.family);
    }
  }
}

void TestVendorTrackingEvidenceIdentity()
{
  // ------------------------------------------------------------ evidence identity ----
  const PolicyFamilyHost *vendor = VendorFamily();
  if (vendor == nullptr) {
    CHECK(false);
    return;
  }
  const PolicyFamilyIdentity identity = vendor->EvidenceIdentity();
  CHECK(identity.family == PolicyFamilyId::VENDOR_TRACKING);
  // The console's active-policy name and the evidence log's policy name.
  CHECK(std::string(identity.active_policy_name) == "vendor_tracking");
  // The policy manager's runner and adaptor id, used by the ownership request.
  CHECK(std::string(identity.manager_runner_id) == "vendor");
  // The evidence event detail written when the operator engages the family.
  CHECK(std::string(identity.request_event) == "vendor_tracking_policy");
}

void TestVendorTrackingAdoptionContract()
{
  // ------------------------------------------------------------ adoption contract ----
  const PolicyFamilyHost *vendor = VendorFamily();
  if (vendor == nullptr) {
    CHECK(false);
    return;
  }

  // The SDK contract is accepted, exactly as the runtime's own adapter accepts it.
  {
    const PolicyMetadata metadata = VendorSdkMetadata();
    VendorTrackingAdapter adapter;
    adapter.Init(metadata);
    std::string adapter_error;
    CHECK(adapter.Validate(&adapter_error));

    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = vendor->Adopt(facts);
    CHECK(verdict.accepted);
    CHECK(verdict.refusal.empty());
  }

  // A 28-joint policy is refused, and the verdict carries the reason the launch reports.
  {
    const PolicyMetadata metadata = VendorSdkMetadata(28);
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = vendor->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "vendor adapter requires 29 joints");
  }

  // Correct joint count with a changed observation layout is refused: the family never accepts
  // a policy whose observation terms differ from the SDK contract.
  {
    PolicyMetadata metadata = VendorSdkMetadata();
    metadata.observation_names = {"reference_joint_pos", "reference_joint_vel", "projected_gravity", "base_ang_vel",
                                  "joint_pos", "joint_vel"};
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = vendor->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "vendor adapter observation layout does not match the SDK contract");
  }

  // Correct layout with a changed observation scale is refused.
  {
    PolicyMetadata metadata = VendorSdkMetadata();
    metadata.observation_terms_scale = {1.0, 1.0, 1.0, 0.5, 1.0, 0.05, 1.0};
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = vendor->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "vendor adapter observation scales do not match the SDK contract");
  }

  // Correct joint count with a short per-joint vector is refused by the adapter's second length
  // guard, one vector at a time: 29 joint names do not make a usable policy on their own.
  {
    PolicyMetadata metadata = VendorSdkMetadata();
    metadata.default_joint_pos.pop_back();
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = vendor->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "vendor adapter metadata vector length is not 29");
  }
  {
    PolicyMetadata metadata = VendorSdkMetadata();
    metadata.joint_stiffness.pop_back();
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = vendor->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "vendor adapter metadata vector length is not 29");
  }
  {
    PolicyMetadata metadata = VendorSdkMetadata();
    metadata.joint_damping.pop_back();
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = vendor->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "vendor adapter metadata vector length is not 29");
  }
  {
    PolicyMetadata metadata = VendorSdkMetadata();
    metadata.action_scale.pop_back();
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = vendor->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "vendor adapter metadata vector length is not 29");
  }

  // Adoption with no metadata fails closed, with the sentence the launch reports.
  {
    PolicyFamilyAdoptFacts facts;
    const PolicyFamilyAdoptVerdict verdict = vendor->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(!verdict.refusal.empty());
    CHECK(verdict.refusal == "vendor tracking adoption requires the loaded policy metadata");
  }
}

void TestVendorTrackingEngagementRefusalOrder()
{
  // ------------------------------------------------------------ engagement refusals ----
  const PolicyFamilyHost *vendor = VendorFamily();
  if (vendor == nullptr) {
    CHECK(false);
    return;
  }

  // Nothing wrong: the host engages.
  {
    const PolicyFamilyEngageVerdict verdict = vendor->RequestEngage(EngageableFacts());
    CHECK(verdict.action == PolicyFamilyEngageAction::ENGAGE);
    CHECK(verdict.detail.empty());
  }

  // One refusal at a time, with the sentence the operator sees.
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.observe_only = true;
    const PolicyFamilyEngageVerdict verdict = vendor->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY);
    CHECK(verdict.detail == "vendor tracking request refused: observe-only");
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.latched = true;
    const PolicyFamilyEngageVerdict verdict = vendor->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_LATCHED);
    CHECK(verdict.detail == "vendor tracking request refused: safety latched");
  }
  {
    // Observe-only wins over the latch: the historical line named observe-only when both held.
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.observe_only = true;
    facts.latched = true;
    const PolicyFamilyEngageVerdict verdict = vendor->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY);
    CHECK(verdict.detail == "vendor tracking request refused: observe-only");
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.configured = false;
    const PolicyFamilyEngageVerdict verdict = vendor->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_NOT_CONFIGURED);
    CHECK(verdict.detail == "vendor tracking policy not configured (no vendor_tracking_policy block)");
  }
  {
    // The vendor family is hold-only: a mid-RL request never engages it.
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.rl_active = true;
    const PolicyFamilyEngageVerdict verdict = vendor->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    CHECK(verdict.detail == "vendor tracking may only be engaged from JOINT_DEFAULT_HOLD; restart from a stable hold");
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.blending = true;
    const PolicyFamilyEngageVerdict verdict = vendor->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    CHECK(verdict.detail == "vendor tracking may only be engaged from JOINT_DEFAULT_HOLD; restart from a stable hold");
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.joint_default_complete = false;
    const PolicyFamilyEngageVerdict verdict = vendor->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_JOINT_DEFAULT_INCOMPLETE);
    CHECK(verdict.detail == "vendor tracking requested before JOINT_DEFAULT completed - ignoring");
  }

  // The order itself.  Every condition starts refused, then each is cleared in turn; the verdict
  // must walk the refusals in the fixed order and reach ENGAGE only after the last one.
  {
    PolicyFamilyEngageFacts facts;
    facts.observe_only = true;
    facts.latched = true;
    facts.configured = false;
    facts.rl_active = true;
    facts.blending = true;
    facts.joint_default_complete = false;

    CHECK(vendor->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY);
    facts.observe_only = false;
    CHECK(vendor->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_LATCHED);
    facts.latched = false;
    CHECK(vendor->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_NOT_CONFIGURED);
    facts.configured = true;
    CHECK(vendor->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    facts.rl_active = false;
    CHECK(vendor->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    facts.blending = false;
    CHECK(vendor->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_JOINT_DEFAULT_INCOMPLETE);
    facts.joint_default_complete = true;
    CHECK(vendor->RequestEngage(facts).action == PolicyFamilyEngageAction::ENGAGE);
  }
}

void TestVendorTrackingArmKey()
{
  // ------------------------------------------------------------ operator key (a+5) ----
  const PolicyFamilyHost *vendor = VendorFamily();
  if (vendor == nullptr) {
    CHECK(false);
    return;
  }

  // A legacy run: a+5 engages the vendor family.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = '5';
    facts.arm_satisfied = true;
    const PolicyFamilyKeyVerdict verdict = vendor->OnKey(facts);
    CHECK(verdict.action == PolicyFamilyKeyAction::REQUEST_ENGAGE);
    CHECK(verdict.detail.empty());
  }

  // A named run reserves a+5 for the legacy path and warns instead of engaging.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = '5';
    facts.arm_satisfied = true;
    facts.named_policy_mode = true;
    facts.selected_policy_name = "tennis";
    const PolicyFamilyKeyVerdict verdict = vendor->OnKey(facts);
    CHECK(verdict.action == PolicyFamilyKeyAction::WARN_NAMED_EXPERIMENT_ONLY);
    CHECK(verdict.detail == "named experiment 'tennis' uses a+4; a+5 is legacy-only");
  }

  // The warning still renders with no selected name.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = '5';
    facts.arm_satisfied = true;
    facts.named_policy_mode = true;
    const PolicyFamilyKeyVerdict verdict = vendor->OnKey(facts);
    CHECK(verdict.action == PolicyFamilyKeyAction::WARN_NAMED_EXPERIMENT_ONLY);
    CHECK(verdict.detail == "named experiment '' uses a+4; a+5 is legacy-only");
  }

  // Outside the arm window the byte does nothing.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = '5';
    facts.arm_satisfied = false;
    CHECK(vendor->OnKey(facts).action == PolicyFamilyKeyAction::IGNORE);
  }

  // The arm gate precedes the named-experiment override.  A host that asked named_policy_mode
  // first would warn here; the byte is outside the arm window, so it must be ignored and the
  // warning line must not be rendered at all.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = '5';
    facts.arm_satisfied = false;
    facts.named_policy_mode = true;
    facts.selected_policy_name = "tennis";
    const PolicyFamilyKeyVerdict verdict = vendor->OnKey(facts);
    CHECK(verdict.action == PolicyFamilyKeyAction::IGNORE);
    CHECK(verdict.detail.empty());
  }

  // Every other armed byte belongs to another family or to the mode keys: the vendor host
  // claims exactly one.
  {
    for (const char key : {'0', '1', '2', '3', '4', '6', '7', '8', 'a', 'A', 'h', 's'}) {
      PolicyFamilyKeyFacts facts;
      facts.key = key;
      facts.arm_satisfied = true;
      const PolicyFamilyKeyVerdict verdict = vendor->OnKey(facts);
      CHECK(verdict.action == PolicyFamilyKeyAction::IGNORE);
      CHECK(verdict.detail.empty());
    }
  }
}

void TestTrackingEvidenceIdentity()
{
  // ------------------------------------------------------------ evidence identity ----
  const PolicyFamilyHost *tracking = TrackingFamily();
  if (tracking == nullptr) {
    CHECK(false);
    return;
  }
  const PolicyFamilyIdentity identity = tracking->EvidenceIdentity();
  CHECK(identity.family == PolicyFamilyId::TRACKING);
  // The console's active-policy name and the evidence log's policy name.
  CHECK(std::string(identity.active_policy_name) == "tracking");
  // The policy manager's runner and adaptor id, used by the ownership request.
  CHECK(std::string(identity.manager_runner_id) == "tracking");
  // The evidence event detail written when the operator engages the family.
  CHECK(std::string(identity.request_event) == "tracking_policy");
}

void TestTrackingAdoptionContract()
{
  // ------------------------------------------------------------ adoption contract ----
  const PolicyFamilyHost *tracking = TrackingFamily();
  if (tracking == nullptr) {
    CHECK(false);
    return;
  }

  // The 31-joint embedded-reference export is accepted, exactly as the runtime's own adapter
  // accepts it.
  {
    const PolicyMetadata metadata = TrackingMetadata();
    const std::string anchor_body_name = "torso_link";
    const std::vector<std::string> body_names = {"pelvis", "torso_link"};
    TrackingAdapter adapter;
    adapter.Init(metadata, "obs", "actions", anchor_body_name, body_names);
    std::string adapter_error;
    CHECK(adapter.Validate(&adapter_error));

    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    facts.anchor_body_name = anchor_body_name.c_str();
    facts.body_names = &body_names;
    const PolicyFamilyAdoptVerdict verdict = tracking->Adopt(facts);
    CHECK(verdict.accepted);
    CHECK(verdict.refusal.empty());
  }

  // A 30-joint policy is refused, and the verdict carries the reason the launch reports.
  {
    const PolicyMetadata metadata = TrackingMetadata(30);
    const std::string anchor_body_name = "torso_link";
    const std::vector<std::string> body_names = {"pelvis", "torso_link"};
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    facts.anchor_body_name = anchor_body_name.c_str();
    facts.body_names = &body_names;
    const PolicyFamilyAdoptVerdict verdict = tracking->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "tracking observation plan requires the X2 31-joint metadata contract (got 30)");
  }

  // Correct joint count with neither gravity term nor the motion anchor is refused: the family
  // never accepts a policy whose observation terms differ from the tracking contract.
  {
    PolicyMetadata metadata = TrackingMetadata();
    metadata.observation_names = {"command", "motion_lookahead", "base_ang_vel", "joint_pos", "joint_vel", "actions"};
    metadata.observation_terms_scale.assign(6, 1.0);
    metadata.observation_terms_history_length.assign(6, 0);
    metadata.observation_terms_flatten_history_dim.assign(6, true);
    const std::string anchor_body_name = "torso_link";
    const std::vector<std::string> body_names = {"pelvis", "torso_link"};
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    facts.anchor_body_name = anchor_body_name.c_str();
    facts.body_names = &body_names;
    const PolicyFamilyAdoptVerdict verdict = tracking->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "tracking observation requires projected_gravity or motion_anchor_ori_b");
  }

  // The anchor selection is part of the contract: the facts carry the export's anchor name and
  // body table, so an adoption that resolves no anchor is refused instead of installed.
  {
    const PolicyMetadata metadata = TrackingMetadata();
    const std::string anchor_body_name = "";
    const std::vector<std::string> body_names = {"pelvis", "torso_link"};
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    facts.anchor_body_name = anchor_body_name.c_str();
    facts.body_names = &body_names;
    const PolicyFamilyAdoptVerdict verdict = tracking->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "anchor_body_name is empty");
  }
  {
    const PolicyMetadata metadata = TrackingMetadata();
    const std::string anchor_body_name = "torso_link";
    const std::vector<std::string> body_names = {"pelvis"};
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    facts.anchor_body_name = anchor_body_name.c_str();
    facts.body_names = &body_names;
    const PolicyFamilyAdoptVerdict verdict = tracking->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "anchor_body_name 'torso_link' is absent from body_names");
  }
  {
    const PolicyMetadata metadata = TrackingMetadata();
    const std::string anchor_body_name = "torso_link";
    const std::vector<std::string> body_names = {};
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    facts.anchor_body_name = anchor_body_name.c_str();
    facts.body_names = &body_names;
    const PolicyFamilyAdoptVerdict verdict = tracking->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "body_names is empty");
  }

  // Adoption with no metadata fails closed, with the sentence the launch reports.
  {
    PolicyFamilyAdoptFacts facts;
    const PolicyFamilyAdoptVerdict verdict = tracking->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(!verdict.refusal.empty());
    CHECK(verdict.refusal == "tracking adoption requires the loaded policy metadata");
  }
}

void TestTrackingEngagementRefusalOrder()
{
  // ------------------------------------------------------------ engagement refusals ----
  const PolicyFamilyHost *tracking = TrackingFamily();
  if (tracking == nullptr) {
    CHECK(false);
    return;
  }

  // Nothing wrong: the host engages.  A JOINT_DEFAULT hold with no owner is the fresh path.
  {
    const PolicyFamilyEngageVerdict verdict = tracking->RequestEngage(EngageableFacts());
    CHECK(verdict.action == PolicyFamilyEngageAction::ENGAGE);
    CHECK(verdict.detail.empty());
  }

  // One refusal at a time, with the sentence the operator sees.
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.observe_only = true;
    const PolicyFamilyEngageVerdict verdict = tracking->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY);
    CHECK(verdict.detail == "observe-only cannot enter command-producing states");
  }
  {
    // The latch sentence names the safety supervisor's winning reason.
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.latched = true;
    facts.latch_reason = "sensor_watchdog";
    const PolicyFamilyEngageVerdict verdict = tracking->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_LATCHED);
    CHECK(verdict.detail == "latched (sensor_watchdog) - restart the controller for a fresh session");
  }
  {
    // No reason supplied: the sentence keeps its shape instead of rendering nothing.
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.latched = true;
    const PolicyFamilyEngageVerdict verdict = tracking->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_LATCHED);
    CHECK(verdict.detail == "latched () - restart the controller for a fresh session");
  }
  {
    // Observe-only wins over the latch: the observe-only line is the one the operator sees when
    // both hold.
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.observe_only = true;
    facts.latched = true;
    facts.latch_reason = "sensor_watchdog";
    const PolicyFamilyEngageVerdict verdict = tracking->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY);
    CHECK(verdict.detail == "observe-only cannot enter command-producing states");
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.configured = false;
    const PolicyFamilyEngageVerdict verdict = tracking->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_NOT_CONFIGURED);
    CHECK(verdict.detail == "tracking policy not configured (no tracking_policy block in the config)");
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.blending = true;
    const PolicyFamilyEngageVerdict verdict = tracking->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    CHECK(verdict.detail == "policy switch ignored during RL_BLEND - wait for the blend to finish");
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.joint_default_complete = false;
    const PolicyFamilyEngageVerdict verdict = tracking->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_JOINT_DEFAULT_INCOMPLETE);
    CHECK(verdict.detail == "tracking policy requested before JOINT_DEFAULT completed - ignoring");
  }

  // The mid-RL owner decides, and it decides before the blend and JOINT_DEFAULT facts: an
  // RL_ACTIVE run is past the hold, so a stale blend flag or an incomplete hold must not speak.
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.rl_active = true;
    facts.active_policy = static_cast<int>(PolicyFamilyId::VENDOR_TRACKING);
    facts.blending = true;
    facts.joint_default_complete = false;
    const PolicyFamilyEngageVerdict verdict = tracking->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_VENDOR_ACTIVE);
    CHECK(verdict.detail == "leave vendor tracking by restarting from JOINT_DEFAULT; mid-RL switching is disabled");
  }
  {
    // The D5 lane refuses a+4 and names the key that leaves it.  This is a not-from-hold
    // verdict: the operator path back is the standing policy, not a switch.
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.rl_active = true;
    facts.active_policy = static_cast<int>(PolicyFamilyId::DIFFUSION_TRACKING);
    facts.blending = true;
    facts.joint_default_complete = false;
    const PolicyFamilyEngageVerdict verdict = tracking->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    CHECK(verdict.detail ==
          "a+4 is the PPO tracking policy and this run selected a diffusion bundle - press 'a' then '3' to leave "
          "the D5 lane");
  }
  {
    // An RL_ACTIVE run whose owner is the standing policy is the supported switch, and an
    // RL_ACTIVE tracking run re-arms recovery: both are the runtime's effects, so the family
    // reports ENGAGE and stays out of them.
    for (const PolicyFamilyId owner : {PolicyFamilyId::STANDING, PolicyFamilyId::TRACKING}) {
      PolicyFamilyEngageFacts facts = EngageableFacts();
      facts.rl_active = true;
      facts.active_policy = static_cast<int>(owner);
      const PolicyFamilyEngageVerdict verdict = tracking->RequestEngage(facts);
      CHECK(verdict.action == PolicyFamilyEngageAction::ENGAGE);
      CHECK(verdict.detail.empty());
    }
  }

  // The order itself.  Every condition starts refused, then each is cleared in turn; the verdict
  // must walk the refusals in the fixed order and reach ENGAGE only after the last one.
  {
    PolicyFamilyEngageFacts facts;
    facts.observe_only = true;
    facts.latched = true;
    facts.latch_reason = "sensor_watchdog";
    facts.configured = false;
    facts.blending = true;
    facts.joint_default_complete = false;

    CHECK(tracking->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY);
    facts.observe_only = false;
    CHECK(tracking->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_LATCHED);
    facts.latched = false;
    CHECK(tracking->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_NOT_CONFIGURED);
    facts.configured = true;
    CHECK(tracking->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    facts.blending = false;
    CHECK(tracking->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_JOINT_DEFAULT_INCOMPLETE);
    facts.joint_default_complete = true;
    CHECK(tracking->RequestEngage(facts).action == PolicyFamilyEngageAction::ENGAGE);
  }
}

void TestTrackingArmKey()
{
  // ------------------------------------------------------------ operator key (a+4) ----
  const PolicyFamilyHost *tracking = TrackingFamily();
  if (tracking == nullptr) {
    CHECK(false);
    return;
  }

  // A legacy run: a+4 engages the tracking family.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = '4';
    facts.arm_satisfied = true;
    const PolicyFamilyKeyVerdict verdict = tracking->OnKey(facts);
    CHECK(verdict.action == PolicyFamilyKeyAction::REQUEST_ENGAGE);
    CHECK(verdict.detail.empty());
  }

  // Unlike the vendor byte, a+4 keeps its meaning in a named run: the runtime's dispatch then
  // selects the PPO tracking policy or opens the selected bundle's member menu.  The family
  // therefore reports the request and never the named-experiment warning.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = '4';
    facts.arm_satisfied = true;
    facts.named_policy_mode = true;
    facts.selected_policy_name = "tennis";
    const PolicyFamilyKeyVerdict verdict = tracking->OnKey(facts);
    CHECK(verdict.action == PolicyFamilyKeyAction::REQUEST_ENGAGE);
    CHECK(verdict.detail.empty());
  }

  // Outside the arm window the byte does nothing.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = '4';
    facts.arm_satisfied = false;
    CHECK(tracking->OnKey(facts).action == PolicyFamilyKeyAction::IGNORE);
  }
  {
    // The arm gate precedes every other question, so a named run outside the window is silent.
    PolicyFamilyKeyFacts facts;
    facts.key = '4';
    facts.arm_satisfied = false;
    facts.named_policy_mode = true;
    facts.selected_policy_name = "tennis";
    const PolicyFamilyKeyVerdict verdict = tracking->OnKey(facts);
    CHECK(verdict.action == PolicyFamilyKeyAction::IGNORE);
    CHECK(verdict.detail.empty());
  }

  // Every other armed byte belongs to another family or to the mode keys: the tracking host
  // claims exactly one.
  {
    for (const char key : {'0', '1', '2', '3', '5', '6', '7', '8', 'a', 'A', 'h', 's'}) {
      PolicyFamilyKeyFacts facts;
      facts.key = key;
      facts.arm_satisfied = true;
      const PolicyFamilyKeyVerdict verdict = tracking->OnKey(facts);
      CHECK(verdict.action == PolicyFamilyKeyAction::IGNORE);
      CHECK(verdict.detail.empty());
    }
  }
}

void TestStandingEvidenceIdentity()
{
  // ------------------------------------------------------------ evidence identity ----
  const PolicyFamilyHost *standing = StandingFamily();
  if (standing == nullptr) {
    CHECK(false);
    return;
  }
  const PolicyFamilyIdentity identity = standing->EvidenceIdentity();
  CHECK(identity.family == PolicyFamilyId::STANDING);
  // The console's active-policy name and the evidence log's policy name.  The JOINT_DEFAULT
  // hold reports its own identity ("joint_default") and never comes from here.
  CHECK(std::string(identity.active_policy_name) == "standing");
  CHECK(std::string(identity.active_policy_name) != std::string(policy_family_owner::kJointDefault));
  // The policy manager's runner and adaptor id of the velocity hold, not of the hold trajectory.
  CHECK(std::string(identity.manager_runner_id) == "standing");
  CHECK(std::string(identity.manager_runner_id) == std::string(policy_family_owner::kStandingPolicy));
  CHECK(std::string(identity.manager_runner_id) != std::string(policy_family_owner::kJointDefault));
  // The evidence event detail written when the operator engages the family.
  CHECK(std::string(identity.request_event) == "standing_policy");
}

void TestStandingAdoptionHasNoRefusal()
{
  // ------------------------------------------------- adoption: the loader is the admission ----
  // The standing policy has no separate adoption contract - LoadStandingPolicy is the only
  // admission and a launch cannot start without it - so the family reports the uniform accept
  // for every policy it is shown.  This case exists so the "no refusal" answer is recorded as a
  // decision instead of being an empty override nobody checked.
  const PolicyFamilyHost *standing = StandingFamily();
  if (standing == nullptr) {
    CHECK(false);
    return;
  }
  {
    PolicyMetadata metadata;
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = standing->Adopt(facts);
    CHECK(verdict.accepted);
    CHECK(verdict.refusal.empty());
  }
  {
    // Even with no metadata: this operation cannot refuse, so it must not appear to.
    PolicyFamilyAdoptFacts facts;
    const PolicyFamilyAdoptVerdict verdict = standing->Adopt(facts);
    CHECK(verdict.accepted);
    CHECK(verdict.refusal.empty());
  }
}

void TestStandingEngagementRefusalOrder()
{
  // ------------------------------------------------------------ engagement refusals ----
  const PolicyFamilyHost *standing = StandingFamily();
  if (standing == nullptr) {
    CHECK(false);
    return;
  }

  // Nothing wrong: the host engages.  A JOINT_DEFAULT hold with no owner is the fresh path.
  {
    const PolicyFamilyEngageVerdict verdict = standing->RequestEngage(EngageableFacts());
    CHECK(verdict.action == PolicyFamilyEngageAction::ENGAGE);
    CHECK(verdict.detail.empty());
  }

  // One refusal at a time, with the sentence the operator sees.
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.observe_only = true;
    const PolicyFamilyEngageVerdict verdict = standing->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY);
    CHECK(verdict.detail == "observe-only cannot enter command-producing states");
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.latched = true;
    facts.latch_reason = "terminal_lost";
    const PolicyFamilyEngageVerdict verdict = standing->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_LATCHED);
    CHECK(verdict.detail == "latched (terminal_lost) - restart the controller for a fresh session");
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.latched = true;
    const PolicyFamilyEngageVerdict verdict = standing->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_LATCHED);
    CHECK(verdict.detail == "latched () - restart the controller for a fresh session");
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.observe_only = true;
    facts.latched = true;
    facts.latch_reason = "terminal_lost";
    const PolicyFamilyEngageVerdict verdict = standing->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY);
    CHECK(verdict.detail == "observe-only cannot enter command-producing states");
  }
  {
    // The family has no "not configured" refusal: `configured` is never read, so a launch that
    // reported it false still reaches the mode and JOINT_DEFAULT rules.
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.configured = false;
    const PolicyFamilyEngageVerdict verdict = standing->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::ENGAGE);
    CHECK(verdict.detail.empty());
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.blending = true;
    const PolicyFamilyEngageVerdict verdict = standing->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    CHECK(verdict.detail == "policy switch ignored during RL_BLEND - wait for the blend to finish");
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.joint_default_complete = false;
    const PolicyFamilyEngageVerdict verdict = standing->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_JOINT_DEFAULT_INCOMPLETE);
    CHECK(verdict.detail == "standing policy requested before JOINT_DEFAULT completed - ignoring");
  }

  // The mid-RL owner decides, and it decides before the blend and JOINT_DEFAULT facts: an
  // RL_ACTIVE run is past the hold, so a stale blend flag or an incomplete hold must not speak.
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.rl_active = true;
    facts.active_policy = static_cast<int>(PolicyFamilyId::VENDOR_TRACKING);
    facts.blending = true;
    facts.joint_default_complete = false;
    const PolicyFamilyEngageVerdict verdict = standing->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_VENDOR_ACTIVE);
    CHECK(verdict.detail == "leave vendor tracking by restarting from JOINT_DEFAULT; mid-RL switching is disabled");
  }
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.rl_active = true;
    facts.active_policy = static_cast<int>(PolicyFamilyId::STANDING);
    facts.blending = true;
    facts.joint_default_complete = false;
    const PolicyFamilyEngageVerdict verdict = standing->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_ALREADY_ACTIVE);
    CHECK(verdict.detail == "standing policy already active - ignoring");
  }
  {
    // Any other owner is the mid-RL switch, which the runtime performs: the family reports
    // ENGAGE and stays out of the near-stillness gate and the switch itself.
    for (const PolicyFamilyId owner :
         {PolicyFamilyId::TRACKING, PolicyFamilyId::VAE_TRACKING, PolicyFamilyId::DIFFUSION_TRACKING}) {
      PolicyFamilyEngageFacts facts = EngageableFacts();
      facts.rl_active = true;
      facts.active_policy = static_cast<int>(owner);
      const PolicyFamilyEngageVerdict verdict = standing->RequestEngage(facts);
      CHECK(verdict.action == PolicyFamilyEngageAction::ENGAGE);
      CHECK(verdict.detail.empty());
    }
  }

  // The order itself.  Every condition starts refused, then each is cleared in turn; the verdict
  // must walk the refusals in the fixed order and reach ENGAGE only after the last one.
  {
    PolicyFamilyEngageFacts facts;
    facts.observe_only = true;
    facts.latched = true;
    facts.latch_reason = "terminal_lost";
    facts.blending = true;
    facts.joint_default_complete = false;

    CHECK(standing->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY);
    facts.observe_only = false;
    CHECK(standing->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_LATCHED);
    facts.latched = false;
    CHECK(standing->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    facts.blending = false;
    CHECK(standing->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_JOINT_DEFAULT_INCOMPLETE);
    facts.joint_default_complete = true;
    CHECK(standing->RequestEngage(facts).action == PolicyFamilyEngageAction::ENGAGE);
  }
}

void TestStandingArmKey()
{
  // ------------------------------------------------------------ operator key (a+3) ----
  const PolicyFamilyHost *standing = StandingFamily();
  if (standing == nullptr) {
    CHECK(false);
    return;
  }

  {
    PolicyFamilyKeyFacts facts;
    facts.key = '3';
    facts.arm_satisfied = true;
    const PolicyFamilyKeyVerdict verdict = standing->OnKey(facts);
    CHECK(verdict.action == PolicyFamilyKeyAction::REQUEST_ENGAGE);
    CHECK(verdict.detail.empty());
  }

  // a+3 keeps its meaning in a named run: the standing policy is not a named bundle.  The family
  // therefore reports the request and never the named-experiment warning.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = '3';
    facts.arm_satisfied = true;
    facts.named_policy_mode = true;
    facts.selected_policy_name = "tennis";
    const PolicyFamilyKeyVerdict verdict = standing->OnKey(facts);
    CHECK(verdict.action == PolicyFamilyKeyAction::REQUEST_ENGAGE);
    CHECK(verdict.detail.empty());
  }

  // Outside the arm window the byte does nothing, and the arm gate precedes every other
  // question: a named run outside the window is silent.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = '3';
    facts.arm_satisfied = false;
    CHECK(standing->OnKey(facts).action == PolicyFamilyKeyAction::IGNORE);
  }
  {
    PolicyFamilyKeyFacts facts;
    facts.key = '3';
    facts.arm_satisfied = false;
    facts.named_policy_mode = true;
    facts.selected_policy_name = "tennis";
    const PolicyFamilyKeyVerdict verdict = standing->OnKey(facts);
    CHECK(verdict.action == PolicyFamilyKeyAction::IGNORE);
    CHECK(verdict.detail.empty());
  }

  // Every other armed byte belongs to another family or to the mode keys: the standing host
  // claims exactly one.
  {
    for (const char key : {'0', '1', '2', '4', '5', '6', '7', '8', 'a', 'A', 'h', 's'}) {
      PolicyFamilyKeyFacts facts;
      facts.key = key;
      facts.arm_satisfied = true;
      const PolicyFamilyKeyVerdict verdict = standing->OnKey(facts);
      CHECK(verdict.action == PolicyFamilyKeyAction::IGNORE);
      CHECK(verdict.detail.empty());
    }
  }
}

void TestTennisEvidenceIdentity()
{
  // ------------------------------------------------------------ evidence identity ----
  const PolicyFamilyHost *tennis = TennisFamily();
  if (tennis == nullptr) {
    CHECK(false);
    return;
  }
  const PolicyFamilyIdentity identity = tennis->EvidenceIdentity();
  CHECK(identity.family == PolicyFamilyId::TENNIS);
  // The console's active-policy name and the evidence log's policy name.  The family runs the same
  // runner class and session as the standing policy, so reporting the standing name here would
  // write an evidence record that names a policy the robot is not running.
  CHECK(std::string(identity.active_policy_name) == "tennis");
  CHECK(std::string(identity.active_policy_name) != std::string(PolicyFamilyOwnerName(PolicyFamilyId::STANDING)));
  // The policy manager's runner and adaptor id, used by the ownership request.
  CHECK(std::string(identity.manager_runner_id) == "tennis");
  CHECK(std::string(identity.manager_runner_id) == std::string(policy_family_owner::kTennis));
  CHECK(std::string(identity.manager_runner_id) != std::string(policy_family_owner::kStandingPolicy));
  // The evidence event detail written when the operator engages the family.
  CHECK(std::string(identity.request_event) == "tennis_policy");
  CHECK(std::string(identity.request_event) != "standing_policy");
}

void TestTennisAdoptionContract()
{
  // ------------------------------------------------------------ adoption contract ----
  const PolicyFamilyHost *tennis = TennisFamily();
  if (tennis == nullptr) {
    CHECK(false);
    return;
  }

  // The 105-wide tennis export is accepted: the six standing terms, then `ball_pos` last.
  {
    const PolicyMetadata metadata = VelocityMetadata(/*with_ball=*/true);
    CHECK(VelocityObservationWidth(metadata) == 105);
    CHECK(VelocityObservationBallTerm(metadata) == VelocityBallTerm::POSITION);
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = tennis->Adopt(facts);
    CHECK(verdict.accepted);
    CHECK(verdict.refusal.empty());
  }

  // The 112-wide tennis history export is accepted the same way: it is the same family with the
  // other ball term last (three samples in the pelvis frame, 12 values, 29 action values).
  {
    const PolicyMetadata metadata = VelocityHistoryMetadata();
    CHECK(VelocityObservationWidth(metadata) == 112);
    CHECK(VelocityObservationBallTerm(metadata) == VelocityBallTerm::HISTORY);
    CHECK(!VelocityObservationDeclaresBall(metadata));
    CHECK(VelocityObservationDeclaresBallTerm(metadata));
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = tennis->Adopt(facts);
    CHECK(verdict.accepted);
    CHECK(verdict.refusal.empty());
  }

  // The 102-wide standing export is refused: it is a valid velocity policy but it reads no ball,
  // so engaging it as tennis would tell the operator a policy is running that is not.
  {
    const PolicyMetadata metadata = VelocityMetadata(/*with_ball=*/false);
    CHECK(VelocityObservationWidth(metadata) == 102);
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = tennis->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal ==
          "tennis policy requires a velocity layout whose last term is a ball term: ball_pos "
          "(105 wide) or ball_hist_pelvis (112 wide)");
  }

  // `ball_pos` anywhere but last is refused by the adapter contract the family applies, not
  // accepted because the term happens to be present.
  {
    PolicyMetadata metadata = VelocityMetadata(/*with_ball=*/false);
    metadata.observation_names = {"base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "ball_pos", "command"};
    CHECK(VelocityObservationWidth(metadata) == -1);
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = tennis->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal.find("velocity adapter") != std::string::npos);
  }

  // A seventh term that is not `ball_pos` is refused the same way.
  {
    PolicyMetadata metadata = VelocityMetadata(/*with_ball=*/false);
    metadata.observation_names.push_back("ball_velocity");
    metadata.observation_terms_scale.assign(metadata.observation_names.size(), 1.0);
    PolicyFamilyAdoptFacts facts;
    facts.metadata = &metadata;
    const PolicyFamilyAdoptVerdict verdict = tennis->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(!verdict.refusal.empty());
  }

  // Adoption with no metadata fails closed, with the sentence the launch reports.
  {
    PolicyFamilyAdoptFacts facts;
    const PolicyFamilyAdoptVerdict verdict = tennis->Adopt(facts);
    CHECK(!verdict.accepted);
    CHECK(verdict.refusal == "tennis adoption requires the loaded policy metadata");
  }
}

void TestTennisEngagementRefusalOrder()
{
  // ------------------------------------------------------------ engagement refusals ----
  const PolicyFamilyHost *tennis = TennisFamily();
  if (tennis == nullptr) {
    CHECK(false);
    return;
  }

  // The ball gate, which only this family has.  `EngageableFacts()` leaves
  // ball_observation_ready false, exactly as a launch before the first ball estimate reports, so
  // every engaging case below has to clear it explicitly.
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    const PolicyFamilyEngageVerdict verdict = tennis->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_NO_BALL_OBSERVATION);
    // The operator line names the input to fix, not a mode the run is already past - and it names
    // the SOURCE, not a topic: a motion-capture run subscribes to the relay topic and to no camera
    // topic, and this host cannot see the loaded config.
    CHECK(verdict.detail.find("no ball estimate") != std::string::npos);
    CHECK(verdict.detail.find("configured ball source") != std::string::npos);
  }

  // Readiness is the provider's own readiness flag and nothing else: an old estimate is still a
  // value, so one ready fact engages with no other ball state supplied at all.
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.ball_observation_ready = true;
    const PolicyFamilyEngageVerdict verdict = tennis->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::ENGAGE);
    CHECK(verdict.detail.empty());
  }

  // The latch sentence is the family's own, and it keeps the supervisor's reason.
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.latched = true;
    facts.latch_reason = "sensor_watchdog";
    const PolicyFamilyEngageVerdict verdict = tennis->RequestEngage(facts);
    CHECK(verdict.action == PolicyFamilyEngageAction::REFUSE_LATCHED);
    CHECK(verdict.detail == "tennis request refused: safety latched");
  }

  // The mid-RL refusals sit after the ball gate: the owning family is already active and any other
  // owner is refused as "not from hold", because this family switches no policy mid-run.
  {
    PolicyFamilyEngageFacts facts = EngageableFacts();
    facts.rl_active = true;
    facts.active_policy = static_cast<int>(PolicyFamilyId::TENNIS);
    CHECK(tennis->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_NO_BALL_OBSERVATION);
    facts.ball_observation_ready = true;
    const PolicyFamilyEngageVerdict active = tennis->RequestEngage(facts);
    CHECK(active.action == PolicyFamilyEngageAction::REFUSE_ALREADY_ACTIVE);
    CHECK(active.detail == "tennis policy already engaged - ignoring");
    facts.active_policy = static_cast<int>(PolicyFamilyId::TRACKING);
    const PolicyFamilyEngageVerdict other = tennis->RequestEngage(facts);
    CHECK(other.action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    CHECK(other.detail.find("JOINT_DEFAULT_HOLD") != std::string::npos);
    facts.active_policy = static_cast<int>(PolicyFamilyId::STANDING);
    CHECK(tennis->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    // ... unless the runtime reports that it ran its mid-RL near-stillness gate and the robot
    // passed it: then 'a'+3 then 'a'+t is a handover, not a refusal.
    facts.switch_gate_ok = true;
    const PolicyFamilyEngageVerdict handover = tennis->RequestEngage(facts);
    CHECK(handover.action == PolicyFamilyEngageAction::ENGAGE);
    CHECK(handover.detail.empty());
    // The gate is the standing lane's alone: another owner is still refused with the same text.
    facts.active_policy = static_cast<int>(PolicyFamilyId::TRACKING);
    const PolicyFamilyEngageVerdict other_gated = tennis->RequestEngage(facts);
    CHECK(other_gated.action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    CHECK(other_gated.detail.find("near-still") != std::string::npos);
  }

  // The order itself.  Every condition starts refused, then each is cleared in turn; the verdict
  // must walk the refusals in the fixed order, with the ball gate after the mode gates and before
  // the mid-RL refusals, and reach ENGAGE only after the last one.
  {
    PolicyFamilyEngageFacts facts;
    facts.observe_only = true;
    facts.latched = true;
    facts.latch_reason = "sensor_watchdog";
    facts.configured = false;
    facts.blending = true;
    facts.joint_default_complete = false;

    CHECK(tennis->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_OBSERVE_ONLY);
    facts.observe_only = false;
    CHECK(tennis->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_LATCHED);
    facts.latched = false;
    CHECK(tennis->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_NOT_CONFIGURED);
    facts.configured = true;
    CHECK(tennis->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_NOT_FROM_HOLD);
    facts.blending = false;
    CHECK(tennis->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_JOINT_DEFAULT_INCOMPLETE);
    facts.joint_default_complete = true;
    CHECK(tennis->RequestEngage(facts).action == PolicyFamilyEngageAction::REFUSE_NO_BALL_OBSERVATION);
    facts.ball_observation_ready = true;
    CHECK(tennis->RequestEngage(facts).action == PolicyFamilyEngageAction::ENGAGE);
  }
}

void TestTennisArmKey()
{
  // ------------------------------------------------------------ operator key (a+t) ----
  const PolicyFamilyHost *tennis = TennisFamily();
  if (tennis == nullptr) {
    CHECK(false);
    return;
  }
  const PolicyFamilyId tennis_family = PolicyFamilyId::TENNIS;
  const PolicyFamilyId standing_family = PolicyFamilyId::STANDING;

  // The byte engages only for a selection whose family is TENNIS, i.e. a velocity export that
  // declares a tennis ball term (either layout).  The same byte in a standing launch is silent: two
  // hosts answering one byte would dispatch two engagements.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = 't';
    facts.arm_satisfied = true;
    facts.selected_bundle_family = &tennis_family;
    const PolicyFamilyKeyVerdict verdict = tennis->OnKey(facts);
    CHECK(verdict.action == PolicyFamilyKeyAction::REQUEST_ENGAGE);
    CHECK(verdict.detail.empty());
  }
  {
    PolicyFamilyKeyFacts facts;
    facts.key = 't';
    facts.arm_satisfied = true;
    facts.selected_bundle_family = &standing_family;
    CHECK(tennis->OnKey(facts).action == PolicyFamilyKeyAction::IGNORE);
  }
  {
    // No resolved bundle family: the byte is not the operator's documented a+t request.
    PolicyFamilyKeyFacts facts;
    facts.key = 't';
    facts.arm_satisfied = true;
    CHECK(tennis->OnKey(facts).action == PolicyFamilyKeyAction::IGNORE);
  }

  // Outside the arm window the byte does nothing, whatever family is selected.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = 't';
    facts.arm_satisfied = false;
    facts.selected_bundle_family = &tennis_family;
    CHECK(tennis->OnKey(facts).action == PolicyFamilyKeyAction::IGNORE);
  }

  // A named run does not change the byte: the family reports the request and never the
  // named-experiment warning, because a+t is this family's own key in every mode.
  {
    PolicyFamilyKeyFacts facts;
    facts.key = 't';
    facts.arm_satisfied = true;
    facts.named_policy_mode = true;
    facts.selected_policy_name = "tennis";
    facts.selected_bundle_family = &tennis_family;
    CHECK(tennis->OnKey(facts).action == PolicyFamilyKeyAction::REQUEST_ENGAGE);
  }

  // Every other armed byte belongs to another family or to the mode keys: this host claims
  // exactly one, and 'T' is not it.
  {
    for (const char key : {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'a', 'A', 'h', 's'}) {
      PolicyFamilyKeyFacts facts;
      facts.key = key;
      facts.arm_satisfied = true;
      facts.selected_bundle_family = &tennis_family;
      const PolicyFamilyKeyVerdict verdict = tennis->OnKey(facts);
      CHECK(verdict.action == PolicyFamilyKeyAction::IGNORE);
      CHECK(verdict.detail.empty());
    }
  }
}

void TestPolicyFamilyOwnerNames()
{
  // ------------------------------------------------------- owner names (plan R7) ----
  // The policy manager keys a family's runner by this name and reports it as the owner, so the
  // constant and the string the registration used before the constant existed must stay
  // byte-identical.  The ids are the ones registered at the base commit plus the flow family:
  // the standing policy and joint_default (the STANDING family's TWO manager runners), tracking,
  // vae, diffusion and flow.  A constant that drifts here renames a registered runner while every
  // comparison keeps the old name, which no other test would see.
  //
  // The STANDING family has two manager owners and PolicyFamilyOwnerName maps the family to ONE
  // of them: the standing policy's id.  A STANDING registration that means the JOINT_DEFAULT hold
  // names kJointDefault itself, so the two ids must stay distinct and neither may take the other.
  CHECK(std::string(PolicyFamilyOwnerName(PolicyFamilyId::STANDING)) == "standing");
  CHECK(std::string(PolicyFamilyOwnerName(PolicyFamilyId::TRACKING)) == "tracking");
  CHECK(std::string(PolicyFamilyOwnerName(PolicyFamilyId::VENDOR_TRACKING)) == "vendor");
  CHECK(std::string(PolicyFamilyOwnerName(PolicyFamilyId::VAE_TRACKING)) == "vae");
  CHECK(std::string(PolicyFamilyOwnerName(PolicyFamilyId::DIFFUSION_TRACKING)) == "diffusion");
  CHECK(std::string(PolicyFamilyOwnerName(PolicyFamilyId::FLOW_TRACKING)) == "flow");
  CHECK(std::string(PolicyFamilyOwnerName(PolicyFamilyId::TENNIS)) == "tennis");

  // The six registered owner ids, by the constant each registration site names.
  CHECK(std::string(policy_family_owner::kJointDefault) == "joint_default");
  CHECK(std::string(policy_family_owner::kStandingPolicy) == "standing");
  CHECK(std::string(policy_family_owner::kTracking) == "tracking");
  CHECK(std::string(policy_family_owner::kVendorTracking) == "vendor");
  CHECK(std::string(policy_family_owner::kVaeTracking) == "vae");
  CHECK(std::string(policy_family_owner::kDiffusionTracking) == "diffusion");
  CHECK(std::string(policy_family_owner::kFlowTracking) == "flow");
  CHECK(std::string(policy_family_owner::kTennis) == "tennis");
  // The tennis runner is its own manager id: it shares the standing runner's class and session but
  // never its owner name, because the manager, the evidence and the console key on that name.
  CHECK(std::string(policy_family_owner::kTennis) != std::string(policy_family_owner::kStandingPolicy));
  CHECK(std::string(policy_family_owner::kJointDefault) != std::string(policy_family_owner::kStandingPolicy));
}

void TestPolicyFamilyIdFromOwnerMapsByName()
{
  // ------------------------------------------------- owner name -> family id (plan R7) ----
  // The one conversion from an owner name to a family id.  Every expectation is written by name,
  // so reordering an enumerator cannot move a family to another id.  The STANDING family's two
  // manager owners both name the family.
  CHECK(PolicyFamilyIdFromOwner("joint_default") == PolicyFamilyId::STANDING);
  CHECK(PolicyFamilyIdFromOwner("standing") == PolicyFamilyId::STANDING);
  CHECK(PolicyFamilyIdFromOwner("tracking") == PolicyFamilyId::TRACKING);
  CHECK(PolicyFamilyIdFromOwner("vendor") == PolicyFamilyId::VENDOR_TRACKING);
  CHECK(PolicyFamilyIdFromOwner("vae") == PolicyFamilyId::VAE_TRACKING);
  CHECK(PolicyFamilyIdFromOwner("diffusion") == PolicyFamilyId::DIFFUSION_TRACKING);
  CHECK(PolicyFamilyIdFromOwner("flow") == PolicyFamilyId::FLOW_TRACKING);
  CHECK(PolicyFamilyIdFromOwner("tennis") == PolicyFamilyId::TENNIS);

  // The two functions agree for every family: the name a family registers is the name the
  // conversion maps back to that family.
  for (const PolicyFamilyId family :
       {PolicyFamilyId::STANDING, PolicyFamilyId::TRACKING, PolicyFamilyId::VENDOR_TRACKING,
        PolicyFamilyId::VAE_TRACKING, PolicyFamilyId::DIFFUSION_TRACKING,
        PolicyFamilyId::FLOW_TRACKING, PolicyFamilyId::TENNIS}) {
    CHECK(PolicyFamilyIdFromOwner(PolicyFamilyOwnerName(family)) == family);
  }

  // Negative: a name no family owns yields nullopt, never a guess.  An empty owner, a case
  // variant, an evidence name from the other vocabulary and a name close to a registered id are
  // all unknown.
  CHECK(!PolicyFamilyIdFromOwner("").has_value());
  CHECK(!PolicyFamilyIdFromOwner("VENDOR").has_value());
  CHECK(!PolicyFamilyIdFromOwner("vendor_tracking").has_value());
  CHECK(!PolicyFamilyIdFromOwner("tennis_policy").has_value());
  CHECK(!PolicyFamilyIdFromOwner("standing_policy").has_value());
}

void TestCatalogFamilyMapsByName()
{
  // ------------------------------------------------------- catalog family -> host id ----
  // The catalog enumeration is not in the host-id order, so every expectation below is written
  // with the enumerator names.  VELOCITY is the host's STANDING family; VAE and VENDOR exist in
  // both enumerations in the opposite order and each must keep its own id.
  CHECK(PolicyFamilyIdFromCatalog(PolicyFamily::VELOCITY) == PolicyFamilyId::STANDING);
  CHECK(PolicyFamilyIdFromCatalog(PolicyFamily::TRACKING) == PolicyFamilyId::TRACKING);
  CHECK(PolicyFamilyIdFromCatalog(PolicyFamily::VAE_TRACKING) == PolicyFamilyId::VAE_TRACKING);
  CHECK(PolicyFamilyIdFromCatalog(PolicyFamily::VENDOR_TRACKING) == PolicyFamilyId::VENDOR_TRACKING);
  CHECK(PolicyFamilyIdFromCatalog(PolicyFamily::DIFFUSION_TRACKING) == PolicyFamilyId::DIFFUSION_TRACKING);
}

void TestCatalogFamilyRawCastWouldBeWrong()
{
  // The trap, pinned as a property rather than as prose: for the two families the enumerations
  // list in the opposite order, a raw cast lands on the other family while the named conversion
  // does not.  This is what makes the conversion load-bearing.  If a pin here fails, the two
  // orders changed: re-read the comment on PolicyFamilyIdFromCatalog before letting a cast in.
  for (const PolicyFamily family : {PolicyFamily::VAE_TRACKING, PolicyFamily::VENDOR_TRACKING}) {
    CHECK(static_cast<PolicyFamilyId>(static_cast<int>(family)) != PolicyFamilyIdFromCatalog(family));
  }
  // Named, so a swap of the two cases in the conversion cannot hide behind the loop above: a
  // cast would map each of these families onto the other one.
  CHECK(static_cast<PolicyFamilyId>(static_cast<int>(PolicyFamily::VAE_TRACKING)) ==
        PolicyFamilyId::VENDOR_TRACKING);
  CHECK(static_cast<PolicyFamilyId>(static_cast<int>(PolicyFamily::VENDOR_TRACKING)) ==
        PolicyFamilyId::VAE_TRACKING);
}

void TestCatalogFlowFamilyMapsToItsOwnId()
{
  // FLOW_TRACKING is a family identity of its own: the bundle family maps to the same-named host
  // id, never to the diffusion id that runs the shared D5 lane.
  CHECK(PolicyFamilyIdFromCatalog(PolicyFamily::FLOW_TRACKING) == PolicyFamilyId::FLOW_TRACKING);
}

int main()
{
  TestPolicyFamilyRegistration();
  TestVendorTrackingEvidenceIdentity();
  TestVendorTrackingAdoptionContract();
  TestVendorTrackingEngagementRefusalOrder();
  TestVendorTrackingArmKey();
  TestTrackingEvidenceIdentity();
  TestTrackingAdoptionContract();
  TestTrackingEngagementRefusalOrder();
  TestTrackingArmKey();
  TestStandingEvidenceIdentity();
  TestStandingAdoptionHasNoRefusal();
  TestStandingEngagementRefusalOrder();
  TestStandingArmKey();
  TestTennisEvidenceIdentity();
  TestTennisAdoptionContract();
  TestTennisEngagementRefusalOrder();
  TestTennisArmKey();
  TestPolicyFamilyOwnerNames();
  TestPolicyFamilyIdFromOwnerMapsByName();
  TestCatalogFamilyMapsByName();
  TestCatalogFamilyRawCastWouldBeWrong();
  TestCatalogFlowFamilyMapsToItsOwnId();
  if (failures == 0) std::cout << "policy family host tests: all passed\n";
  return failures ? 1 : 0;
}
