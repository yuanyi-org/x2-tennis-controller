#pragma once

#include <optional>
#include <string_view>

// ---------------------------------------------------------------------------------------
// The policy families' policy-manager owner names (plan R7).
//
// The manager keys a family's runner by this name and reports it back as
// `PolicyManager::owner()`, so the registration, the ownership requests and every comparison
// against an owner read this one definition instead of spelling the name again.  A family whose
// registration and comparison disagree drops out of the observation feed and mislabels its
// evidence, and nothing reports an error: the names must come from here.
//
// This header is separate from `policy_family_host.h` on purpose.  The host interface carries
// `PolicyMetadata` (policy_adapter.h, Eigen); the owner-name vocabulary needs nothing but the
// enumerator below.  A translation unit that only compares owner names - the evidence log, the
// simulation-harness release listener - must not gain an Eigen dependency to name a family.
//
// These are owner names, not evidence names: a family's evidence name is its
// `active_policy_name` and can differ from its owner name, so the two are separate strings.
// ---------------------------------------------------------------------------------------

/// The policy families the host can run.  The enumerators up to DIFFUSION_TRACKING are numbered
/// exactly like `HardwareRuntime::ActivePolicy` in hardware_runtime.h, so the runtime converts
/// them with one static_cast under the static_asserts in that header.  FLOW_TRACKING,
/// JOINT_POSE_TRACKING and TENNIS extend the sequence with their own ids and have matching
/// `ActivePolicy` values there.  This mirrors the numeric convention `runtime_policy_logic.h`
/// already uses for its `active_policy` argument, and it keeps this header free of the ROS header
/// that owns `ActivePolicy`.
enum class PolicyFamilyId
{
  STANDING = 0,
  TRACKING = 1,
  VENDOR_TRACKING = 2,
  VAE_TRACKING = 3,
  DIFFUSION_TRACKING = 4,
  FLOW_TRACKING = 5,
  /// The joint-pose family: the reference-free tracker, driven by a recorded or generated
  /// reference.  It shares no lane with the D5 families.
  JOINT_POSE_TRACKING = 6,
  /// The tennis family: the standing velocity policy plus the tennis `ball_pos` term, i.e. the
  /// 105-wide export, with its engagement gated on a first ball estimate.
  TENNIS = 7,
};

/// Each family's policy-manager runner and adaptor id, its owner name.  One definition per
/// family, and the only place a family's owner name is spelled.
namespace policy_family_owner
{
/// The STANDING family has TWO manager owners, one per runner.  `kStandingPolicy` is the
/// velocity hold policy engaged with a+3; `kJointDefault` is the minimum-jerk trajectory to the
/// default pose.  Both command the standing contract and both convert back to
/// `PolicyFamilyId::STANDING`, so a site that registers or requests one runner names that
/// runner's own constant and never the family.
inline constexpr char kJointDefault[] = "joint_default";
inline constexpr char kStandingPolicy[] = "standing";
inline constexpr char kTracking[] = "tracking";
inline constexpr char kVendorTracking[] = "vendor";
inline constexpr char kVaeTracking[] = "vae";
inline constexpr char kDiffusionTracking[] = "diffusion";
inline constexpr char kFlowTracking[] = "flow";
inline constexpr char kJointPoseTracking[] = "joint_pose";
inline constexpr char kTennis[] = "tennis";
}  // namespace policy_family_owner

/// The owner name of one family, or the empty string for an id no family owns.  Keyed on the
/// enumerator names with no `default:` label, so a family added without a case is a -Wswitch
/// warning and cannot silently take another family's name.  STANDING has two manager owners and
/// this reports the standing POLICY's id, so a STANDING registration that means the JOINT_DEFAULT
/// hold names `kJointDefault` itself.
inline const char *PolicyFamilyOwnerName(PolicyFamilyId family)
{
  switch (family) {
    case PolicyFamilyId::STANDING: return policy_family_owner::kStandingPolicy;
    case PolicyFamilyId::TRACKING: return policy_family_owner::kTracking;
    case PolicyFamilyId::VENDOR_TRACKING: return policy_family_owner::kVendorTracking;
    case PolicyFamilyId::VAE_TRACKING: return policy_family_owner::kVaeTracking;
    case PolicyFamilyId::DIFFUSION_TRACKING: return policy_family_owner::kDiffusionTracking;
    case PolicyFamilyId::FLOW_TRACKING: return policy_family_owner::kFlowTracking;
    case PolicyFamilyId::JOINT_POSE_TRACKING: return policy_family_owner::kJointPoseTracking;
    case PolicyFamilyId::TENNIS: return policy_family_owner::kTennis;
  }
  return "";
}

/// The evidence and console label of one family: the string an evidence record reports for it
/// and the string the console prints.  A label need not equal the owner name (`vendor` owns the
/// `vendor_tracking` label), so the two vocabularies are separate definitions.  The STANDING
/// label belongs to the velocity hold; the JOINT_DEFAULT hold reports its own owner name as its
/// evidence identity instead.
inline const char *PolicyFamilyLabel(PolicyFamilyId family)
{
  switch (family) {
    case PolicyFamilyId::STANDING: return "standing";
    case PolicyFamilyId::TRACKING: return "tracking";
    case PolicyFamilyId::VENDOR_TRACKING: return "vendor_tracking";
    case PolicyFamilyId::VAE_TRACKING: return "vae_tracking";
    case PolicyFamilyId::DIFFUSION_TRACKING: return "diffusion_tracking";
    case PolicyFamilyId::FLOW_TRACKING: return "flow_tracking";
    case PolicyFamilyId::JOINT_POSE_TRACKING: return "joint_pose_tracking";
    case PolicyFamilyId::TENNIS: return "tennis";
  }
  return "";
}

/// The family an owner name denotes, or nullopt for a name no family owns.  This is the one
/// conversion from the manager's owner string to a family id: a site that compares an owner
/// against a family asks this instead of spelling the name, so each name is defined once.
inline std::optional<PolicyFamilyId> PolicyFamilyIdFromOwner(std::string_view owner)
{
  // The STANDING family's two manager owners both denote the family; either id is the family.
  if (owner == policy_family_owner::kJointDefault) return PolicyFamilyId::STANDING;
  if (owner == policy_family_owner::kStandingPolicy) return PolicyFamilyId::STANDING;
  if (owner == policy_family_owner::kTracking) return PolicyFamilyId::TRACKING;
  if (owner == policy_family_owner::kVendorTracking) return PolicyFamilyId::VENDOR_TRACKING;
  if (owner == policy_family_owner::kVaeTracking) return PolicyFamilyId::VAE_TRACKING;
  if (owner == policy_family_owner::kDiffusionTracking) return PolicyFamilyId::DIFFUSION_TRACKING;
  if (owner == policy_family_owner::kFlowTracking) return PolicyFamilyId::FLOW_TRACKING;
  if (owner == policy_family_owner::kJointPoseTracking) return PolicyFamilyId::JOINT_POSE_TRACKING;
  if (owner == policy_family_owner::kTennis) return PolicyFamilyId::TENNIS;
  return std::nullopt;
}
