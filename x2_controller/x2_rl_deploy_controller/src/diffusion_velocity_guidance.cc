// D5 root-velocity reconstruction guidance: the closed-form cost gradient and the frozen
// clipped update shared by the DDIM and Euler x0 samplers.
//
// The hybrid root linear-velocity channels are `mean_c + std_c * u`, so the cost
// `0.5 * sum (v_c - goal_c)^2` has the exact token gradient `std_c^2 * (u - u_goal)`.  Only the
// two planar channels of the generated rows carry a gradient; everything else stays exactly
// zero, which is what keeps the update off the latents, the z channel and every fixed entry.
//
// Behaviour authority: mjlab tasks/tracking/diffusion/guidance.py for the sigma^2 factor.  This
// unit is NOT input-VJP: it does not differentiate through the denoiser, so `strength` is not
// numerically comparable to the D4a guidance strength.

#include "x2_rl_deploy_controller/diffusion_velocity_guidance.h"

#include <cmath>
#include <cstddef>

namespace x2::d5 {
namespace {

bool Fail(std::string* error, const char* text)
{
  if (error != nullptr) *error = text;
  return false;
}

/// Structural preconditions of one update.  The protocol checks the same shape on the wire; the
/// unit checks it again because a sampler can also be driven in-process by a test.
bool ValidateSpec(const VelocityGuidanceSpec& spec, std::string* error)
{
  if (!spec.active) return Fail(error, "velocity guidance spec is not active");
  if (!std::isfinite(spec.strength) || spec.strength < 0.0f)
    return Fail(error, "velocity guidance strength is not a non-negative finite value");
  for (int channel = 0; channel < kVelocityGuidanceChannelCount; ++channel) {
    if (!std::isfinite(spec.goal_ch[channel]) || !std::isfinite(spec.mean[channel]) ||
        !std::isfinite(spec.std[channel]) || !(spec.std[channel] > 0.0f))
      return Fail(error, "velocity guidance cost values are not finite with a positive std");
  }
  if (spec.first_row < kCurrentRow + 1 || spec.last_row > kWindowRows - 1 ||
      spec.first_row > spec.last_row)
    return Fail(error, "velocity guidance row range is outside the generated rows");
  return true;
}

/// Normalized goal token of one planar channel.  Evaluated in float so a token that was built
/// with the same expression yields an exactly zero gradient.
float GoalToken(const VelocityGuidanceSpec& spec, int channel)
{
  return (spec.goal_ch[channel] - spec.mean[channel]) / spec.std[channel];
}

/// L2 norm of the guided part of `gradient`, before and after the clip.  It returns the scale the
/// clip applies, so the update and the owner's plan measurement share one expression and cannot
/// drift.  `diagnostics` is optional.
double MeasureGradient(const TokenWindow& gradient, const VelocityGuidanceSpec& spec,
                       float gradient_clip_norm, VelocityGuidanceDiagnostics* diagnostics)
{
  double sum_squares = 0.0;
  for (int row = spec.first_row; row <= spec.last_row; ++row)
    for (int channel = 0; channel < kVelocityGuidanceChannelCount; ++channel) {
      const double value = gradient[static_cast<std::size_t>(row)]
                                   [static_cast<std::size_t>(kVelocityGuidanceFirstChannel + channel)];
      sum_squares += value * value;
    }
  const double raw_norm = std::sqrt(sum_squares);
  const double clip = static_cast<double>(gradient_clip_norm);
  const double scale = raw_norm > clip ? clip / raw_norm : 1.0;
  if (diagnostics != nullptr) {
    diagnostics->gradient_norm_raw = static_cast<float>(raw_norm);
    diagnostics->gradient_norm_applied = static_cast<float>(raw_norm * scale);
  }
  return scale;
}

}  // namespace

bool ValidateVelocityGuidanceSpec(DiffusionTaskMode mode, const VelocityGuidanceSpec& spec,
                                  std::string* error)
{
  const bool velocity_mode = mode == DiffusionTaskMode::VELOCITY_GUIDANCE;
  if (velocity_mode != spec.active) {
    if (error != nullptr)
      *error = velocity_mode
                   ? "a velocity planner request must carry an active velocity guidance spec"
                   : "a non-velocity planner request must not carry a velocity guidance spec";
    return false;
  }
  if (!velocity_mode) return true;
  for (int channel = 0; channel < kVelocityGuidanceChannelCount; ++channel) {
    if (!std::isfinite(spec.goal_ch[channel]) || !std::isfinite(spec.mean[channel]) ||
        !std::isfinite(spec.std[channel]) || !(spec.std[channel] > 0.0f)) {
      return Fail(error, "velocity guidance cost values must be finite with a positive std");
    }
  }
  if (!std::isfinite(spec.strength) || spec.strength < 0.0f)
    return Fail(error, "velocity guidance strength must be a non-negative finite value");
  if (!std::isfinite(spec.gradient_clip_norm) || !(spec.gradient_clip_norm > 0.0f))
    return Fail(error, "velocity guidance gradient clip norm must be a positive finite value");
  if (spec.first_row < kCurrentRow + 1 || spec.last_row > kWindowRows - 1 ||
      spec.first_row > spec.last_row)
    return Fail(error, "velocity guidance row range is outside the generated rows");
  return true;
}

float DdimGuidanceSigmaSquared(const std::array<float, kScheduleLevels>& alpha_bars,
                               int source_level)
{
  if (source_level < 0 || source_level >= kScheduleLevels) return 0.0f;
  return 1.0f - alpha_bars[static_cast<std::size_t>(source_level)];
}

float FlowGuidanceSigmaSquared(int source_level, int max_level)
{
  if (source_level <= 0 || max_level <= 0 || source_level > max_level) return 0.0f;
  const float ratio = static_cast<float>(source_level) / static_cast<float>(max_level);
  return ratio * ratio;
}

bool ComputeVelocityGuidanceGradient(const TokenWindow& x0, const CleanMask& clean_mask,
                                     const VelocityGuidanceSpec& spec, TokenWindow* gradient,
                                     std::string* error)
{
  if (gradient == nullptr) return Fail(error, "velocity guidance gradient output is null");
  *gradient = TokenWindow{};
  if (!ValidateSpec(spec, error)) return false;
  for (int row = spec.first_row; row <= spec.last_row; ++row) {
    if (clean_mask.state_clean[static_cast<std::size_t>(row)] != 0u) continue;
    for (int channel = 0; channel < kVelocityGuidanceChannelCount; ++channel) {
      const std::size_t token_channel =
          static_cast<std::size_t>(kVelocityGuidanceFirstChannel + channel);
      const float value = x0[static_cast<std::size_t>(row)][token_channel];
      if (!std::isfinite(value))
        return Fail(error, "velocity guidance reads a non-finite guided token");
      const float channel_std = spec.std[channel];
      (*gradient)[static_cast<std::size_t>(row)][token_channel] =
          channel_std * channel_std * (value - GoalToken(spec, channel));
    }
  }
  return true;
}

bool ApplyVelocityGuidanceUpdate(TokenWindow* x0, const CleanMask& clean_mask,
                                 const VelocityGuidanceSpec& spec, float sigma_squared,
                                 float gradient_clip_norm, VelocityGuidanceDiagnostics* diagnostics,
                                 std::string* error)
{
  if (x0 == nullptr) return Fail(error, "velocity guidance token output is null");
  if (!ValidateSpec(spec, error)) return false;
  if (!std::isfinite(sigma_squared) || sigma_squared < 0.0f)
    return Fail(error, "velocity guidance sigma squared is not a non-negative finite value");
  if (!std::isfinite(gradient_clip_norm) || !(gradient_clip_norm > 0.0f))
    return Fail(error, "velocity guidance gradient clip norm is not a positive finite value");
  if (diagnostics != nullptr) *diagnostics = VelocityGuidanceDiagnostics{};
  // Exact no-op: no gradient is built and no token is written, so the unguided sampler stays
  // bit-identical.  The same holds at sigma^2 == 0 (the DDIM/flow source level zero).
  if (spec.strength == 0.0f || sigma_squared == 0.0f) return true;

  TokenWindow gradient{};
  if (!ComputeVelocityGuidanceGradient(*x0, clean_mask, spec, &gradient, error)) return false;
  const double scale = MeasureGradient(gradient, spec, gradient_clip_norm, diagnostics);
  const float step = spec.strength * sigma_squared;
  for (int row = spec.first_row; row <= spec.last_row; ++row) {
    if (clean_mask.state_clean[static_cast<std::size_t>(row)] != 0u) continue;
    for (int channel = 0; channel < kVelocityGuidanceChannelCount; ++channel) {
      const std::size_t token_channel =
          static_cast<std::size_t>(kVelocityGuidanceFirstChannel + channel);
      const float clipped =
          static_cast<float>(static_cast<double>(gradient[static_cast<std::size_t>(row)][token_channel]) *
                             scale);
      float& token = (*x0)[static_cast<std::size_t>(row)][token_channel];
      const float updated = token - step * clipped;
      // The strength has no configured upper bound, so an operator can sweep it until it overflows.
      // Refuse that here instead of letting an infinity reach the plan states and the evidence.
      if (!std::isfinite(updated))
        return Fail(error, "velocity guidance update produced a non-finite token");
      token = updated;
    }
  }
  return true;
}

bool MeasureVelocityGuidanceGradient(const TokenWindow& x0, const CleanMask& clean_mask,
                                     const VelocityGuidanceSpec& spec, float gradient_clip_norm,
                                     VelocityGuidanceDiagnostics* diagnostics, std::string* error)
{
  if (diagnostics != nullptr) *diagnostics = VelocityGuidanceDiagnostics{};
  if (!std::isfinite(gradient_clip_norm) || !(gradient_clip_norm > 0.0f))
    return Fail(error, "velocity guidance gradient clip norm is not a positive finite value");
  TokenWindow gradient{};
  if (!ComputeVelocityGuidanceGradient(x0, clean_mask, spec, &gradient, error)) return false;
  (void)MeasureGradient(gradient, spec, gradient_clip_norm, diagnostics);
  return true;
}

}  // namespace x2::d5
