// Focused pure tests for the D5 root-velocity guidance unit.
//
// No model and no fixture: every case builds a synthetic token window, the frozen clean-mask
// shape and a velocity-guidance spec in memory.  The closed-form gradient is checked against
// central differences of an independently written cost, and the sparsity, clean-mask, clip and
// sigma^2 contracts are checked directly.
//
// usage: x2_diffusion_velocity_guidance_tests

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <string>

#include "test_support.h"
#include "x2_rl_deploy_controller/diffusion_velocity_guidance.h"

using x2_test::checks;
using x2_test::failures;

namespace {

#define CHECK_NEAR(a, b, tolerance) X2_TEST_CHECK_NEAR_WITH_TOLERANCE_17G(a, b, tolerance)

using x2::d5::CleanMask;
using x2::d5::TokenWindow;
using x2::d5::VelocityGuidanceDiagnostics;
using x2::d5::VelocityGuidanceSpec;

/// The frozen measured mask, built here instead of linking the numerics unit: rows 0..8 state
/// clean, rows 0..7 latent clean.  This keeps the test target packer-free.
CleanMask MeasuredMask()
{
  CleanMask mask;
  for (int row = 0; row <= x2::d5::kCurrentRow; ++row) mask.state_clean[row] = 1;
  for (int row = 0; row < x2::d5::kLatentHistoryRows; ++row) mask.latent_clean[row] = 1;
  return mask;
}

/// Distinct finite values, so a spurious write or a missed gradient entry cannot hide in zero.
TokenWindow SyntheticWindow()
{
  TokenWindow window{};
  for (int row = 0; row < x2::d5::kWindowRows; ++row)
    for (int col = 0; col < x2::d5::kTokenDim; ++col) {
      window[row][col] = 0.01f * static_cast<float>(row + 1) -
                         0.005f * static_cast<float>(col) +
                         0.02f * static_cast<float>((row * 7 + col) % 5);
    }
  return window;
}

VelocityGuidanceSpec SyntheticSpec()
{
  VelocityGuidanceSpec spec;
  spec.active = true;
  spec.goal_ch = {1.5f, -0.25f};
  spec.mean = {0.5f, -1.25f};
  spec.std = {0.75f, 1.5f};
  spec.strength = 0.5f;
  spec.first_row = x2::d5::kCurrentRow + 1;
  spec.last_row = x2::d5::kWindowRows - 1;
  return spec;
}

/// Independent cost oracle: `0.5 * sum (mean + std * u - goal)^2` over the guided rows and the
/// two planar channels.  It deliberately recomputes the goal in double, so it is not the unit's
/// own float expression.
double Cost(const TokenWindow& window, const VelocityGuidanceSpec& spec)
{
  double cost = 0.0;
  for (int row = spec.first_row; row <= spec.last_row; ++row)
    for (int channel = 0; channel < 2; ++channel) {
      const double u = static_cast<double>(window[row][x2::d5::kVelocityGuidanceFirstChannel + channel]);
      const double v = static_cast<double>(spec.mean[channel]) + static_cast<double>(spec.std[channel]) * u;
      const double error = v - static_cast<double>(spec.goal_ch[channel]);
      cost += 0.5 * error * error;
    }
  return cost;
}

bool SameWindow(const TokenWindow& a, const TokenWindow& b)
{
  for (int row = 0; row < x2::d5::kWindowRows; ++row)
    for (int col = 0; col < x2::d5::kTokenDim; ++col)
      if (a[row][col] != b[row][col]) return false;
  return true;
}

void ClosedFormGradientMatchesCentralDifferences()
{
  const VelocityGuidanceSpec spec = SyntheticSpec();
  const TokenWindow window = SyntheticWindow();
  const CleanMask mask = MeasuredMask();
  TokenWindow gradient{};
  std::string error;
  CHECK(x2::d5::ComputeVelocityGuidanceGradient(window, mask, spec, &gradient, &error));
  CHECK(error.empty());

  const double epsilon = 1.0e-2;
  int compared = 0;
  for (int row = spec.first_row; row <= spec.last_row; ++row)
    for (int channel = 0; channel < 2; ++channel) {
      const int col = x2::d5::kVelocityGuidanceFirstChannel + channel;
      TokenWindow plus = window;
      TokenWindow minus = window;
      plus[row][col] = static_cast<float>(static_cast<double>(plus[row][col]) + epsilon);
      minus[row][col] = static_cast<float>(static_cast<double>(minus[row][col]) - epsilon);
      const double numerical = (Cost(plus, spec) - Cost(minus, spec)) / (2.0 * epsilon);
      CHECK_NEAR(gradient[row][col], numerical, 1.0e-3);
      ++compared;
    }
  CHECK(compared == (spec.last_row - spec.first_row + 1) * 2);
}

void ZeroGradientWhenVelocityEqualsGoal()
{
  VelocityGuidanceSpec spec = SyntheticSpec();
  spec.goal_ch = {1.5f, -1.0f};
  spec.mean = {0.25f, -0.5f};
  spec.std = {1.25f, 0.75f};
  const CleanMask mask = MeasuredMask();
  TokenWindow window = SyntheticWindow();
  for (int row = spec.first_row; row <= spec.last_row; ++row) {
    for (int channel = 0; channel < 2; ++channel) {
      // The same float expression the unit uses for the normalized goal.
      window[row][x2::d5::kVelocityGuidanceFirstChannel + channel] =
          (spec.goal_ch[channel] - spec.mean[channel]) / spec.std[channel];
    }
  }
  TokenWindow gradient{};
  std::string error;
  CHECK(x2::d5::ComputeVelocityGuidanceGradient(window, mask, spec, &gradient, &error));
  for (int row = spec.first_row; row <= spec.last_row; ++row)
    for (int channel = 0; channel < 2; ++channel)
      CHECK(gradient[row][x2::d5::kVelocityGuidanceFirstChannel + channel] == 0.0f);

  const TokenWindow before = window;
  VelocityGuidanceDiagnostics diagnostics;
  CHECK(x2::d5::ApplyVelocityGuidanceUpdate(&window, mask, spec, 1.0f,
                                            x2::d5::kVelocityGuidanceGradientClipNorm,
                                            &diagnostics, &error));
  CHECK(diagnostics.gradient_norm_raw == 0.0f);
  CHECK(diagnostics.gradient_norm_applied == 0.0f);
  CHECK(SameWindow(window, before));
}

void SparsityAndCleanMask()
{
  VelocityGuidanceSpec spec = SyntheticSpec();
  spec.goal_ch = {3.0f, -2.0f};
  spec.mean = {0.0f, 0.0f};
  spec.std = {1.0f, 1.0f};
  spec.first_row = 12;
  spec.last_row = 20;
  CleanMask mask = MeasuredMask();
  mask.state_clean[12] = 1;
  mask.state_clean[15] = 1;
  const TokenWindow window = SyntheticWindow();

  TokenWindow gradient{};
  std::string error;
  CHECK(x2::d5::ComputeVelocityGuidanceGradient(window, mask, spec, &gradient, &error));
  for (int row = 0; row < x2::d5::kWindowRows; ++row)
    for (int col = 0; col < x2::d5::kTokenDim; ++col) {
      const bool in_range = row >= spec.first_row && row <= spec.last_row;
      const bool planar = col == x2::d5::kVelocityGuidanceFirstChannel ||
                          col == x2::d5::kVelocityGuidanceFirstChannel + 1;
      const bool guided = in_range && planar && mask.state_clean[row] == 0u;
      if (guided) {
        CHECK(gradient[row][col] != 0.0f);
      } else {
        CHECK(gradient[row][col] == 0.0f);
      }
    }

  // strength == 0 is a bit-identical no-op.
  VelocityGuidanceSpec no_op_spec = spec;
  no_op_spec.strength = 0.0f;
  TokenWindow no_op = window;
  CHECK(x2::d5::ApplyVelocityGuidanceUpdate(&no_op, mask, no_op_spec, 1.0f,
                                            x2::d5::kVelocityGuidanceGradientClipNorm, nullptr,
                                            &error));
  CHECK(SameWindow(no_op, window));

  TokenWindow updated = window;
  VelocityGuidanceDiagnostics diagnostics;
  CHECK(x2::d5::ApplyVelocityGuidanceUpdate(&updated, mask, spec, 1.0f,
                                            x2::d5::kVelocityGuidanceGradientClipNorm,
                                            &diagnostics, &error));
  CHECK(diagnostics.gradient_norm_raw > 0.0f);
  for (int row = 0; row < x2::d5::kWindowRows; ++row)
    for (int col = 0; col < x2::d5::kTokenDim; ++col) {
      const bool in_range = row >= spec.first_row && row <= spec.last_row;
      const bool planar = col == x2::d5::kVelocityGuidanceFirstChannel ||
                          col == x2::d5::kVelocityGuidanceFirstChannel + 1;
      const bool guided = in_range && planar && mask.state_clean[row] == 0u;
      if (!guided) CHECK(updated[row][col] == window[row][col]);
    }
  // The guided, non-clean entries moved.
  CHECK(updated[13][x2::d5::kVelocityGuidanceFirstChannel] != window[13][x2::d5::kVelocityGuidanceFirstChannel]);
  CHECK(updated[13][x2::d5::kVelocityGuidanceFirstChannel + 1] !=
        window[13][x2::d5::kVelocityGuidanceFirstChannel + 1]);
  // The z channel, the latent columns and the clean rows did not move.
  for (int row = spec.first_row; row <= spec.last_row; ++row)
    CHECK(updated[row][x2::d5::kVelocityGuidanceFirstChannel + 2] ==
          window[row][x2::d5::kVelocityGuidanceFirstChannel + 2]);
  for (int row = spec.first_row; row <= spec.last_row; ++row)
    for (int col = x2::d5::kStateDim; col < x2::d5::kTokenDim; ++col)
      CHECK(updated[row][col] == window[row][col]);
  for (int col = 0; col < x2::d5::kTokenDim; ++col) {
    CHECK(updated[12][col] == window[12][col]);
    CHECK(updated[15][col] == window[15][col]);
  }
}

void ClipBindsAndPreservesDirection()
{
  VelocityGuidanceSpec spec = SyntheticSpec();
  spec.goal_ch = {2.0f, -2.0f};
  spec.mean = {0.0f, 0.0f};
  spec.std = {0.5f, 2.0f};
  spec.strength = 1.0f;
  const CleanMask mask = MeasuredMask();
  TokenWindow window{};
  for (int row = spec.first_row; row <= spec.last_row; ++row) {
    window[row][x2::d5::kVelocityGuidanceFirstChannel] = 0.0f;
    window[row][x2::d5::kVelocityGuidanceFirstChannel + 1] = 0.0f;
  }
  TokenWindow gradient{};
  std::string error;
  CHECK(x2::d5::ComputeVelocityGuidanceGradient(window, mask, spec, &gradient, &error));
  double expected_norm = 0.0;
  for (int row = spec.first_row; row <= spec.last_row; ++row)
    for (int channel = 0; channel < 2; ++channel) {
      const double value = gradient[row][x2::d5::kVelocityGuidanceFirstChannel + channel];
      expected_norm += value * value;
    }
  expected_norm = std::sqrt(expected_norm);
  CHECK(expected_norm > 1.0);

  TokenWindow clipped = window;
  VelocityGuidanceDiagnostics clipped_diagnostics;
  CHECK(x2::d5::ApplyVelocityGuidanceUpdate(&clipped, mask, spec, 1.0f, 1.0f,
                                            &clipped_diagnostics, &error));
  CHECK_NEAR(clipped_diagnostics.gradient_norm_raw, expected_norm, 1.0e-4);
  CHECK_NEAR(clipped_diagnostics.gradient_norm_applied, 1.0, 1.0e-6);
  const double first_gradient = gradient[spec.first_row][x2::d5::kVelocityGuidanceFirstChannel];
  const double second_gradient = gradient[spec.first_row][x2::d5::kVelocityGuidanceFirstChannel + 1];
  const double first_delta =
      static_cast<double>(clipped[spec.first_row][x2::d5::kVelocityGuidanceFirstChannel]) -
      static_cast<double>(window[spec.first_row][x2::d5::kVelocityGuidanceFirstChannel]);
  const double second_delta =
      static_cast<double>(clipped[spec.first_row][x2::d5::kVelocityGuidanceFirstChannel + 1]) -
      static_cast<double>(window[spec.first_row][x2::d5::kVelocityGuidanceFirstChannel + 1]);
  CHECK_NEAR(-first_delta / first_gradient, 1.0 / expected_norm, 1.0e-6);
  CHECK_NEAR(-second_delta / second_gradient, 1.0 / expected_norm, 1.0e-6);
  CHECK_NEAR(first_delta / second_delta, first_gradient / second_gradient, 1.0e-6);

  // A bound above the raw norm does not change the update, and the diagnostics report the free
  // norm.
  TokenWindow unclipped = window;
  VelocityGuidanceDiagnostics unclipped_diagnostics;
  CHECK(x2::d5::ApplyVelocityGuidanceUpdate(&unclipped, mask, spec, 1.0f, 1000.0f,
                                            &unclipped_diagnostics, &error));
  CHECK_NEAR(unclipped_diagnostics.gradient_norm_applied, expected_norm, 1.0e-4);
  const double unclipped_delta =
      static_cast<double>(unclipped[spec.first_row][x2::d5::kVelocityGuidanceFirstChannel]) -
      static_cast<double>(window[spec.first_row][x2::d5::kVelocityGuidanceFirstChannel]);
  CHECK_NEAR(unclipped_delta, -first_gradient, 1.0e-5);
}

/// The plan measurement the owner runtime reports as evidence: it must be the same norm the
/// update subtracts, and it must write no token.
void MeasurementEqualsTheAppliedNorm()
{
  VelocityGuidanceSpec spec = SyntheticSpec();
  spec.goal_ch = {2.0f, -1.0f};
  spec.mean = {0.5f, 0.25f};
  spec.std = {0.75f, 1.5f};
  spec.strength = 1.0f;
  const CleanMask mask = MeasuredMask();
  const TokenWindow window = SyntheticWindow();

  TokenWindow updated = window;
  VelocityGuidanceDiagnostics update_diagnostics;
  std::string error;
  CHECK(x2::d5::ApplyVelocityGuidanceUpdate(&updated, mask, spec, 0.5f, 1.0f,
                                            &update_diagnostics, &error));

  VelocityGuidanceDiagnostics measured;
  CHECK(x2::d5::MeasureVelocityGuidanceGradient(window, mask, spec, 1.0f, &measured, &error));
  CHECK_NEAR(measured.gradient_norm_raw, update_diagnostics.gradient_norm_raw, 1.0e-6);
  CHECK_NEAR(measured.gradient_norm_applied, update_diagnostics.gradient_norm_applied, 1.0e-6);
  CHECK(measured.gradient_norm_applied <= 1.0f + 1.0e-6f);

  // An unbounded clip reports the free norm, and a zero strength still reports it: the measurement
  // describes the plan, not the size of the step that produced it.
  VelocityGuidanceDiagnostics unbounded;
  CHECK(x2::d5::MeasureVelocityGuidanceGradient(window, mask, spec, 1000.0f, &unbounded, &error));
  CHECK(unbounded.gradient_norm_applied > 1.0f);
  CHECK_NEAR(unbounded.gradient_norm_applied, unbounded.gradient_norm_raw, 1.0e-6);
  spec.strength = 0.0f;
  VelocityGuidanceDiagnostics zero_strength;
  CHECK(x2::d5::MeasureVelocityGuidanceGradient(window, mask, spec, 1000.0f, &zero_strength, &error));
  CHECK_NEAR(zero_strength.gradient_norm_raw, unbounded.gradient_norm_raw, 1.0e-6);

  // A refused measurement reports the gradient's refusal and leaves the diagnostics zeroed.
  spec.active = false;
  VelocityGuidanceDiagnostics refused;
  error.clear();
  CHECK(!x2::d5::MeasureVelocityGuidanceGradient(window, mask, spec, 1.0f, &refused, &error));
  CHECK(error.find("not active") != std::string::npos);
  CHECK(refused.gradient_norm_raw == 0.0f);
  CHECK(refused.gradient_norm_applied == 0.0f);
}

/// The shared structural rule that the wire codec and the planner worker both apply.  It is
/// tested here on the pure unit so the worker's second line of defence is not reachable only
/// through a payload that the codec has already accepted.
void OverlayValidationRefusals()
{
  const auto refuse = [](x2::d5::DiffusionTaskMode mode, const VelocityGuidanceSpec& spec,
                         const char* expected) {
    std::string error;
    CHECK(!x2::d5::ValidateVelocityGuidanceSpec(mode, spec, &error));
    CHECK(error == expected);
  };
  VelocityGuidanceSpec valid = SyntheticSpec();
  std::string error;
  CHECK(x2::d5::ValidateVelocityGuidanceSpec(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, valid,
                                             &error));
  CHECK(x2::d5::ValidateVelocityGuidanceSpec(x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION,
                                             VelocityGuidanceSpec{}, &error));
  CHECK(x2::d5::ValidateVelocityGuidanceSpec(x2::d5::DiffusionTaskMode::KEYFRAME_INPAINTING,
                                             VelocityGuidanceSpec{}, &error));

  const char* const kInactive =
      "a velocity planner request must carry an active velocity guidance spec";
  const char* const kPresent =
      "a non-velocity planner request must not carry a velocity guidance spec";
  const char* const kCost = "velocity guidance cost values must be finite with a positive std";
  const char* const kStrength = "velocity guidance strength must be a non-negative finite value";
  const char* const kClip = "velocity guidance gradient clip norm must be a positive finite value";
  const char* const kRows = "velocity guidance row range is outside the generated rows";
  // Presence: exactly the velocity mode carries an active overlay.
  VelocityGuidanceSpec inactive = valid;
  inactive.active = false;
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, inactive, kInactive);
  refuse(x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION, valid, kPresent);
  refuse(x2::d5::DiffusionTaskMode::KEYFRAME_INPAINTING, valid, kPresent);

  // Cost section.
  VelocityGuidanceSpec cost = valid;
  cost.goal_ch[0] = std::numeric_limits<float>::quiet_NaN();
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, cost, kCost);
  cost = valid;
  cost.goal_ch[1] = std::numeric_limits<float>::infinity();
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, cost, kCost);
  cost = valid;
  cost.mean[1] = -std::numeric_limits<float>::infinity();
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, cost, kCost);
  cost = valid;
  cost.std[0] = 0.0f;
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, cost, kCost);
  cost = valid;
  cost.std[1] = -1.0f;
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, cost, kCost);
  cost = valid;
  cost.std[1] = std::numeric_limits<float>::quiet_NaN();
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, cost, kCost);

  // Step size and gradient clip.
  VelocityGuidanceSpec tuning = valid;
  tuning.strength = -0.1f;
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, tuning, kStrength);
  tuning.strength = std::numeric_limits<float>::quiet_NaN();
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, tuning, kStrength);
  tuning = valid;
  tuning.gradient_clip_norm = 0.0f;
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, tuning, kClip);
  tuning.gradient_clip_norm = -1.0f;
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, tuning, kClip);
  tuning.gradient_clip_norm = std::numeric_limits<float>::infinity();
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, tuning, kClip);

  // Row range.
  VelocityGuidanceSpec rows = valid;
  rows.first_row = x2::d5::kCurrentRow;
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, rows, kRows);
  rows = valid;
  rows.last_row = x2::d5::kWindowRows;
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, rows, kRows);
  rows.first_row = x2::d5::kCurrentRow + 2;
  rows.last_row = x2::d5::kCurrentRow + 1;
  refuse(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, rows, kRows);
  // The two inclusive boundaries are accepted.
  rows.first_row = x2::d5::kCurrentRow + 1;
  rows.last_row = x2::d5::kWindowRows - 1;
  CHECK(x2::d5::ValidateVelocityGuidanceSpec(x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE, rows,
                                             &error));
}

void SigmaSquaredHelpers()
{
  std::array<float, x2::d5::kScheduleLevels> alpha_bars{};
  alpha_bars[0] = 1.0f;
  for (int level = 1; level < x2::d5::kScheduleLevels; ++level)
    alpha_bars[level] = 1.0f - static_cast<float>(level) / 1001.0f;

  CHECK(x2::d5::DdimGuidanceSigmaSquared(alpha_bars, 0) == 0.0f);
  for (int level = 1; level < x2::d5::kScheduleLevels; ++level)
    CHECK(x2::d5::DdimGuidanceSigmaSquared(alpha_bars, level) >
          x2::d5::DdimGuidanceSigmaSquared(alpha_bars, level - 1));
  CHECK(x2::d5::DdimGuidanceSigmaSquared(alpha_bars, -1) == 0.0f);
  CHECK(x2::d5::DdimGuidanceSigmaSquared(alpha_bars, x2::d5::kScheduleLevels) == 0.0f);

  CHECK(x2::d5::FlowGuidanceSigmaSquared(0, 1000) == 0.0f);
  CHECK(x2::d5::FlowGuidanceSigmaSquared(1000, 1000) == 1.0f);
  CHECK_NEAR(x2::d5::FlowGuidanceSigmaSquared(500, 1000), 0.25, 1.0e-7);
  for (int level = 1; level <= 1000; ++level)
    CHECK(x2::d5::FlowGuidanceSigmaSquared(level, 1000) >
          x2::d5::FlowGuidanceSigmaSquared(level - 1, 1000));
  CHECK(x2::d5::FlowGuidanceSigmaSquared(-1, 1000) == 0.0f);
  CHECK(x2::d5::FlowGuidanceSigmaSquared(500, 0) == 0.0f);
  CHECK(x2::d5::FlowGuidanceSigmaSquared(1001, 1000) == 0.0f);
}

void RefusalBoundaries()
{
  const CleanMask mask = MeasuredMask();
  const TokenWindow window = SyntheticWindow();
  TokenWindow gradient{};
  std::string error;

  VelocityGuidanceSpec inactive = SyntheticSpec();
  inactive.active = false;
  CHECK(!x2::d5::ComputeVelocityGuidanceGradient(window, mask, inactive, &gradient, &error));
  CHECK(!error.empty());

  VelocityGuidanceSpec bad_rows = SyntheticSpec();
  bad_rows.first_row = x2::d5::kCurrentRow;
  CHECK(!x2::d5::ComputeVelocityGuidanceGradient(window, mask, bad_rows, &gradient, &error));
  VelocityGuidanceSpec bad_last = SyntheticSpec();
  bad_last.last_row = x2::d5::kWindowRows;
  CHECK(!x2::d5::ComputeVelocityGuidanceGradient(window, mask, bad_last, &gradient, &error));
  VelocityGuidanceSpec zero_std = SyntheticSpec();
  zero_std.std[1] = 0.0f;
  CHECK(!x2::d5::ComputeVelocityGuidanceGradient(window, mask, zero_std, &gradient, &error));
  CHECK(!x2::d5::ComputeVelocityGuidanceGradient(window, mask, SyntheticSpec(), nullptr, &error));

  TokenWindow copy = window;
  CHECK(!x2::d5::ApplyVelocityGuidanceUpdate(nullptr, mask, SyntheticSpec(), 1.0f, 1.0f, nullptr, &error));
  CHECK(!x2::d5::ApplyVelocityGuidanceUpdate(&copy, mask, SyntheticSpec(), -1.0f, 1.0f, nullptr, &error));
  CHECK(!x2::d5::ApplyVelocityGuidanceUpdate(&copy, mask, SyntheticSpec(), 1.0f, 0.0f, nullptr, &error));
  CHECK(SameWindow(copy, window));
}

}  // namespace

int main()
{
  ClosedFormGradientMatchesCentralDifferences();
  ZeroGradientWhenVelocityEqualsGoal();
  SparsityAndCleanMask();
  ClipBindsAndPreservesDirection();
  MeasurementEqualsTheAppliedNorm();
  OverlayValidationRefusals();
  SigmaSquaredHelpers();
  RefusalBoundaries();

  if (failures == 0) {
    std::cout << "diffusion velocity guidance tests: all passed (" << checks << " checks)\n";
    return 0;
  }
  std::cerr << "diffusion velocity guidance tests: " << failures << " of " << checks
            << " checks failed\n";
  return 1;
}
