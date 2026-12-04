#pragma once

// D5 root-velocity reconstruction guidance: the pure, ORT-free and packer-free unit shared by
// both sampler families.
//
// The hybrid root linear-velocity channel is already `(v - v_center) * R_center^T`, exactly as
// the training pipeline packs it, so the cost is diagonal in that channel and its gradient has a
// closed form.  No denoiser derivative is taken: this is reconstruction guidance, not input-VJP.
//
// The frozen update sits between the sampler's x0 prediction and its jump:
//   g  = dG/du                      only rows [first_row, last_row], channels x and y
//   g  = 0                          outside that set and on every clean entry
//   g  = g * min(1, clip / ||g||)   L2 clip
//   x0 -= strength * sigma_squared * g
// `strength == 0` and `sigma_squared == 0` are exact no-ops: the window is not written, so the
// unguided sampler stays bit-identical.
//
// The unit owns no model, no packer and no controller state.  The caller supplies the cost
// section (goal, mean, std), the row range and the strength from `VelocityGuidanceSpec`.

#include <array>
#include <string>

#include "x2_rl_deploy_controller/diffusion_types.h"

namespace x2::d5 {

/// State channels of the planar root linear velocity inside the 135-D state block.  The hybrid
/// packer writes root linear velocity at 9..11, so x and y are 9 and 10; z is 11 and is never
/// guided.
inline constexpr int kVelocityGuidanceFirstChannel = 9;
inline constexpr int kVelocityGuidanceChannelCount = 2;

// The frozen gradient-clip default (`kVelocityGuidanceGradientClipNorm`) lives in
// diffusion_types.h next to the spec that carries it, so the default and the tuned value have
// one spelling.

/// Unit vector of one direction in the latched engagement frame (ROS REP-103: x forward, y left).
/// An unknown value is refused rather than defaulted, so a casted-in value cannot pick a
/// direction.  One definition is shared by the owner runtime, the console and the evidence
/// manifest, so the direction spelling cannot drift between them.
inline bool VelocityGuidanceDirectionUnitVector(VelocityGuidanceDirection direction, double unit[2])
{
  switch (direction) {
    case VelocityGuidanceDirection::FORWARD:
      unit[0] = 1.0;
      unit[1] = 0.0;
      return true;
    case VelocityGuidanceDirection::BACKWARD:
      unit[0] = -1.0;
      unit[1] = 0.0;
      return true;
    case VelocityGuidanceDirection::LEFT:
      unit[0] = 0.0;
      unit[1] = 1.0;
      return true;
    case VelocityGuidanceDirection::RIGHT:
      unit[0] = 0.0;
      unit[1] = -1.0;
      return true;
  }
  return false;
}

/// Structural validity of one request's velocity-guidance overlay, shared by the wire codec and
/// the planner worker so the two layers cannot drift.  The overlay is present on exactly the
/// velocity mode, its cost section must be finite with a positive std (the update divides by it),
/// its strength must be non-negative and finite, its gradient clip must be positive and finite,
/// and its rows must lie inside the generated part of the window.  The strength deliberately has
/// no upper bound: it is the knob an operator sweeps, and the update refuses a non-finite result
/// instead of a large input.  Both callers
/// validate the mode with `IsSupportedGuidanceMode` first; this rule only decides the overlay's
/// presence and content.
bool ValidateVelocityGuidanceSpec(DiffusionTaskMode mode, const VelocityGuidanceSpec& spec,
                                  std::string* error);

/// sigma^2 of the DDIM source level: `1 - alpha_bar[source]`, the factor mjlab's guidance uses.
/// An out-of-range level returns 0, so a caller that forgot to validate cannot index the
/// schedule or apply an unrequested update.
float DdimGuidanceSigmaSquared(const std::array<float, kScheduleLevels>& alpha_bars,
                               int source_level);

/// sigma^2 of the flow interpolation noise at `source_level`: `(source / max_level)^2`, the
/// square of the same ratio the Euler x0 step uses.  An out-of-range pair returns 0.
float FlowGuidanceSigmaSquared(int source_level, int max_level);

/// One update's gradient norm.  `raw` is before the clip and `applied` is after it, so evidence
/// can tell a clipping update from a free one.
struct VelocityGuidanceDiagnostics
{
  float gradient_norm_raw{0.0f};
  float gradient_norm_applied{0.0f};
};

/// Write the closed-form gradient of
///   G = 0.5 * sum_{row, c} (mean_c + std_c * u(row, c) - goal_c)^2
/// into `gradient`, one entry per token.  Every entry outside `[spec.first_row, spec.last_row]`
/// and channels 9 and 10 is exactly zero, and so is every entry whose row is state-clean in
/// `clean_mask`.  An inactive spec, a row range outside the generated rows, a non-positive std or
/// a non-finite guided token is refused and leaves `gradient` all zero.
bool ComputeVelocityGuidanceGradient(const TokenWindow& x0, const CleanMask& clean_mask,
                                     const VelocityGuidanceSpec& spec, TokenWindow* gradient,
                                     std::string* error);

/// Apply the frozen update to `x0` in place.  `sigma_squared` comes from the selector that
/// matches the running sampler.  Entries outside the guided set, the z channel, the latent
/// columns and clean entries are never written.  A null target, an inactive spec, a row range
/// outside the generated rows, a non-positive std, a negative or non-finite `sigma_squared`, or a
/// non-positive or non-finite `gradient_clip_norm` is refused.  `diagnostics` is optional.
bool ApplyVelocityGuidanceUpdate(TokenWindow* x0, const CleanMask& clean_mask,
                                 const VelocityGuidanceSpec& spec, float sigma_squared,
                                 float gradient_clip_norm, VelocityGuidanceDiagnostics* diagnostics,
                                 std::string* error);

/// The L2 norm the clip bound yields for the same gradient on one existing window, written
/// without touching a token.  This is the quantity `ApplyVelocityGuidanceUpdate` subtracts, so
/// the owner runtime can report the norm of an accepted plan without re-running the sampler; it
/// shares the update's clip arithmetic, so the two cannot drift.  Refusals are the gradient's.
bool MeasureVelocityGuidanceGradient(const TokenWindow& x0, const CleanMask& clean_mask,
                                     const VelocityGuidanceSpec& spec, float gradient_clip_norm,
                                     VelocityGuidanceDiagnostics* diagnostics, std::string* error);

}  // namespace x2::d5
