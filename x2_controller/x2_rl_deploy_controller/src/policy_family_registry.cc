// The one policy-family registration table (plan R7).
//
// HOW TO ADD THE NEXT FAMILY
//   1. Create src/policy_family_<name>.cc: a PolicyFamilyHost subclass with EvidenceIdentity,
//      Adopt, RequestEngage and OnKey, plus its accessor (see
//      src/policy_family_vendor_tracking.cc).  That file owns every rule of the family.
//   2. Declare the accessor below and add one entry to the kHosts table.
//   3. Replace the family's inline branch at each of the four sites with the host's verdict:
//      ActivePolicyName (hardware_runtime.h), Adopt*Policy (hardware_adoption.cc),
//      Request*Policy (hardware_requests.cc) and its arm key (hardware_console.cc - the key
//      needs no edit, the loop already asks every registered host), and the effects stay.
// A family that is not in the table keeps its hand-written path, so families migrate one at a
// time and an unmigrated family cannot change behaviour by being absent.

#include "x2_rl_deploy_controller/policy_family_host.h"

/// One accessor declaration per family whose implementation file is in this package.  The
/// definition is that file's own; there is no per-family header, so a new family adds no header.
const PolicyFamilyHost *VendorTrackingFamilyHostAccessor();
const PolicyFamilyHost *TrackingFamilyHostAccessor();
const PolicyFamilyHost *StandingFamilyHostAccessor();
const PolicyFamilyHost *FlowTrackingFamilyHostAccessor();
const PolicyFamilyHost *JointPoseFamilyHostAccessor();
const PolicyFamilyHost *TennisFamilyHostAccessor();

const PolicyFamilyHost *FindPolicyFamilyHost(PolicyFamilyId family)
{
  for (const PolicyFamilyHost *host : RegisteredPolicyFamilyHosts()) {
    if (host->EvidenceIdentity().family == family) return host;
  }
  return nullptr;
}

const std::vector<const PolicyFamilyHost *> &RegisteredPolicyFamilyHosts()
{
  // The registration table: one entry per family that has a host.  A family absent from it
  // keeps the runtime's hand-written path, which is the intended state for a family that has
  // not migrated yet.
  static const std::vector<const PolicyFamilyHost *> kHosts = {
      VendorTrackingFamilyHostAccessor(),
      TrackingFamilyHostAccessor(),
      StandingFamilyHostAccessor(),
      FlowTrackingFamilyHostAccessor(),
      JointPoseFamilyHostAccessor(),
      TennisFamilyHostAccessor(),
  };
  return kHosts;
}
