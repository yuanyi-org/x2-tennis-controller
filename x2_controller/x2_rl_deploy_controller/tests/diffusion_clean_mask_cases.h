#pragma once

// Shared parity cases for the request clean-mask rule.
//
// Production owns `x2::d5::ValidateRequestCleanMask` (src/diffusion_numerics.cc).  The planner
// fixture links no numerics source, so tests/diffusion_planner_fixture.cc carries a
// link-substituted test double with the same name.  A double that accepts a mask production
// refuses makes every spawned-worker case exercise a contract the controller does not have, so
// both implementations are driven with this one list: the numerics suite calls production
// directly, and the runtime suite sends each case to the spawned fixture worker.  The expected
// error text is part of the case, so a divergence in either direction fails one side.
//
// Every mask keeps the measured history.  The worker calls the rule with
// `allow_unknown_history=true` and the numerics suite uses the default, so a cleared history
// prefix would not be a comparable input here.

#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_types.h"

namespace x2_clean_mask_cases {

struct Case
{
  const char* name;
  x2::d5::DiffusionTaskMode mode;
  x2::d5::CleanMask mask;
  bool accepted;
  const char* error;  ///< exact expected refusal text; empty when accepted
};

/// The frozen measured mask, rebuilt here so this header needs neither the numerics unit nor the
/// fixture.
inline x2::d5::CleanMask FrozenMask()
{
  x2::d5::CleanMask mask;
  for (int row = 0; row <= x2::d5::kCurrentRow; ++row) mask.state_clean[row] = 1;
  for (int row = 0; row < x2::d5::kLatentHistoryRows; ++row) mask.latent_clean[row] = 1;
  return mask;
}

/// Every case here is encodable: the wire codec reads the mask bytes but does not apply this
/// rule, so each one reaches a spawned worker and a direct production call with the same input.
inline std::vector<Case> AllCases()
{
  const x2::d5::DiffusionTaskMode kUnguided = x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION;
  const x2::d5::DiffusionTaskMode kKeyframe = x2::d5::DiffusionTaskMode::KEYFRAME_INPAINTING;
  const x2::d5::DiffusionTaskMode kVelocity = x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE;
  const char* const kUnguidedMessage =
      "the unguided request clean mask must be the frozen clean mask";
  const char* const kVelocityMessage =
      "the velocity guidance request clean mask must be the frozen clean mask";
  const char* const kLatentMessage = "request clean mask fixes a generated future latent row";
  const char* const kCurrentRowMessage = "request clean mask clears a required measured state row";

  std::vector<Case> cases;
  cases.push_back({"velocity frozen", kVelocity, FrozenMask(), true, ""});
  cases.push_back({"unguided frozen", kUnguided, FrozenMask(), true, ""});

  x2::d5::CleanMask near = FrozenMask();
  near.state_clean[x2::d5::kCurrentRow + 1] = 1;
  cases.push_back({"velocity fixes first generated state row", kVelocity, near, false, kVelocityMessage});
  cases.push_back({"unguided fixes first generated state row", kUnguided, near, false, kUnguidedMessage});
  cases.push_back({"keyframe fixes a future state row", kKeyframe, near, true, ""});

  x2::d5::CleanMask far = FrozenMask();
  far.state_clean[x2::d5::kWindowRows - 1] = 1;
  cases.push_back({"velocity fixes last generated state row", kVelocity, far, false, kVelocityMessage});

  x2::d5::CleanMask fixed_latent = FrozenMask();
  fixed_latent.latent_clean[x2::d5::kCurrentRow + 1] = 1;
  cases.push_back({"velocity fixes a generated latent row", kVelocity, fixed_latent, false, kLatentMessage});

  x2::d5::CleanMask cleared_current = FrozenMask();
  cleared_current.state_clean[x2::d5::kCurrentRow] = 0;
  cases.push_back({"velocity clears the current state row", kVelocity, cleared_current, false,
                   kCurrentRowMessage});
  return cases;
}

}  // namespace x2_clean_mask_cases
