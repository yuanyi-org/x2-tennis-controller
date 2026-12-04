// Focused tests for the D5 numerical seam.  No ROS, no simulator, CPU ONNX Runtime only.
//
// The pure numerical checks (hybrid transform, statistics parsing, clean-mask invariance and
// an independent synthetic x0 DDIM oracle) always run.  The ONNX Runtime checks run when the
// caller passes the frozen denoiser/decoder paths and the synthetic-signature fixture
// directory; they are reported as SKIP otherwise.
//
// usage: x2_diffusion_numerics_tests [denoiser.onnx decoder.onnx fixtures_dir [stats.json]]

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_guidance.h"
#include "x2_rl_deploy_controller/diffusion_numerics.h"
#include "x2_rl_deploy_controller/diffusion_velocity_guidance.h"
#include "diffusion_clean_mask_cases.h"
#include "test_support.h"

using x2_test::failures;

namespace d5 = x2::d5;

namespace {

int skipped = 0;

bool Near(double actual, double expected, double tolerance = 1.0e-5)
{
  return std::abs(actual - expected) <= tolerance + tolerance * std::abs(expected);
}

// Serialize at source precision so a float64 statistic round-trips exactly through JSON.
template <typename T>
std::string Floats(const std::vector<T>& values)
{
  std::ostringstream out;
  out << "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    out << (i ? "," : "") << std::setprecision(17) << static_cast<double>(values[i]);
  }
  out << "]";
  return out.str();
}

template <typename T>
std::string StatsJson(const std::vector<T>& state_mean, const std::vector<T>& state_std,
                      const std::vector<T>& latent_mean, const std::vector<T>& latent_std,
                      const std::string& extra = "")
{
  return "{\"state_mean\":" + Floats(state_mean) + ",\"state_std\":" + Floats(state_std) +
         ",\"latent_mean\":" + Floats(latent_mean) + ",\"latent_std\":" + Floats(latent_std) + extra + "}";
}

d5::StateLatentStats UnitStats()
{
  d5::StateLatentStats stats;
  stats.state.mean.assign(d5::kStateDim, 0.0f);
  stats.state.std.assign(d5::kStateDim, 1.0f);
  stats.latent.mean.assign(d5::kLatentDim, 0.0f);
  stats.latent.std.assign(d5::kLatentDim, 1.0f);
  stats.state.valid = true;
  stats.latent.valid = true;
  stats.valid = true;
  return stats;
}

void SetRootYaw(d5::WorldState* state, double yaw)
{
  const double half = yaw / 2.0;
  state->root_quaternion_wxyz = {static_cast<float>(std::cos(half)), 0.0f, 0.0f,
                                 static_cast<float>(std::sin(half))};
}

std::vector<unsigned char> ReadBytes(const std::string& path, bool* ok)
{
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    *ok = false;
    return {};
  }
  stream.seekg(0, std::ios::end);
  const std::streamoff size = stream.tellg();
  stream.seekg(0);
  if (size <= 0) {
    *ok = false;
    return {};
  }
  std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
  stream.read(reinterpret_cast<char*>(bytes.data()), size);
  *ok = static_cast<bool>(stream);
  return bytes;
}

// ---------------------------------------------------------------------------
// 1. Statistics artifact parsing
// ---------------------------------------------------------------------------

void StatisticsParsing()
{
  const std::vector<float> state_mean(135, 0.5f), state_std(135, 2.0f), latent_mean(32, -0.25f),
      latent_std(32, 0.5f);
  std::string error;
  d5::StateLatentStats stats;
  CHECK(d5::ParseStateLatentStats(StatsJson(state_mean, state_std, latent_mean, latent_std), &stats, &error));
  CHECK(stats.valid && stats.state.valid && stats.latent.valid);
  CHECK(stats.state.mean.size() == 135 && stats.state.std.size() == 135);
  CHECK(stats.latent.mean.size() == 32 && stats.latent.std.size() == 32);
  CHECK(Near(stats.state.mean[0], 0.5) && Near(stats.latent.mean[31], -0.25) && Near(stats.state.std[0], 2.0));
  CHECK(stats.statistics_sha256.empty());

  // statistics_sha256 is the source identity, not a self-hash, and is accepted as an optional string.
  CHECK(d5::ParseStateLatentStats(
      StatsJson(state_mean, state_std, latent_mean, latent_std, ",\"statistics_sha256\":\"abc\""), &stats, &error));
  CHECK(stats.statistics_sha256 == "abc");

  // Unknown key.
  error.clear();
  CHECK(!d5::ParseStateLatentStats(
      StatsJson(state_mean, state_std, latent_mean, latent_std, ",\"matrix\":[]"), &stats, &error));
  CHECK(!error.empty());

  // Wrong width.
  error.clear();
  std::vector<float> short_mean(134, 0.0f);
  CHECK(!d5::ParseStateLatentStats(StatsJson(short_mean, state_std, latent_mean, latent_std), &stats, &error));

  // Missing required key.
  error.clear();
  CHECK(!d5::ParseStateLatentStats("{\"state_mean\":" + Floats(state_mean) + "}", &stats, &error));

  // Standard deviation below the frozen floor.
  error.clear();
  std::vector<float> tiny_std(135, 1.0e-8f);
  CHECK(!d5::ParseStateLatentStats(StatsJson(state_mean, tiny_std, latent_mean, latent_std), &stats, &error));

  // Negative mean is valid; means need only be finite.
  error.clear();
  std::vector<float> negative_mean(135, -3.0f);
  CHECK(d5::ParseStateLatentStats(StatsJson(negative_mean, state_std, latent_mean, latent_std), &stats, &error));
  CHECK(Near(stats.state.mean[0], -3.0));

  // Non-numeric entry.
  error.clear();
  CHECK(!d5::ParseStateLatentStats(
      "{\"state_mean\":[nan],\"state_std\":" + Floats(state_std) + ",\"latent_mean\":" + Floats(latent_mean) +
          ",\"latent_std\":" + Floats(latent_std) + "}",
      &stats, &error));

  // Empty bytes.
  error.clear();
  CHECK(!d5::ParseStateLatentStats("", &stats, &error));
}

// ---------------------------------------------------------------------------
// 1a. Launch-time denoiser warm call
// ---------------------------------------------------------------------------

void DenoiserWarmCall()
{
  std::string error;
  int calls = 0;
  bool tokens_were_zero = false;
  bool step_ids_were_zero = false;

  // One real inference on a zero window: exactly one call, zero inputs, discarded output.
  d5::DenoiserCall fine = [&](const d5::TokenWindow& tokens, const d5::StepIds& step_ids,
                              d5::TokenWindow* x0_hat, std::string*) {
    ++calls;
    tokens_were_zero = true;
    step_ids_were_zero = true;
    for (std::size_t row = 0; row < tokens.size(); ++row) {
      for (std::size_t column = 0; column < tokens[row].size(); ++column) {
        if (tokens[row][column] != 0.0f) tokens_were_zero = false;
      }
    }
    for (std::size_t row = 0; row < step_ids.size(); ++row) {
      for (std::size_t column = 0; column < step_ids[row].size(); ++column) {
        if (step_ids[row][column] != 0) step_ids_were_zero = false;
      }
    }
    *x0_hat = d5::TokenWindow{};
    return true;
  };
  CHECK(d5::RunDenoiserWarmCall(fine, &error));
  CHECK(calls == 1);
  CHECK(tokens_were_zero);
  CHECK(step_ids_were_zero);

  // A provider failure is propagated, not swallowed: the worker must refuse to report READY.
  error.clear();
  d5::DenoiserCall failing = [](const d5::TokenWindow&, const d5::StepIds&, d5::TokenWindow*,
                                std::string* failure) {
    if (failure != nullptr) *failure = "synthetic session failure";
    return false;
  };
  CHECK(!d5::RunDenoiserWarmCall(failing, &error));
  CHECK(error == "synthetic session failure");

  // Non-finite output is rejected.
  error.clear();
  d5::DenoiserCall non_finite = [](const d5::TokenWindow&, const d5::StepIds&,
                                   d5::TokenWindow* x0_hat, std::string*) {
    *x0_hat = d5::TokenWindow{};
    (*x0_hat)[0][0] = std::numeric_limits<float>::quiet_NaN();
    return true;
  };
  CHECK(!d5::RunDenoiserWarmCall(non_finite, &error));
  CHECK(error.find("non-finite") != std::string::npos);

  // An unbound callback is refused before any call.
  error.clear();
  CHECK(!d5::RunDenoiserWarmCall(d5::DenoiserCall{}, &error));
  CHECK(!error.empty());
}

// ---------------------------------------------------------------------------
// 1b. Real source floor regression (float64 source vs float32 storage)
// ---------------------------------------------------------------------------

void RealFloorStatistics(const std::string& real_stats_path)
{
  // The real source artifact has state_std[15] == 1e-6 exactly.  Statistics are preserved in
  // double precision, so the source value survives the parse unchanged.
  std::string error;
  d5::StateLatentStats stats;
  std::vector<double> state_mean(135, 0.1), state_std(135, 1.0), latent_mean(32, 0.0), latent_std(32, 0.5);
  state_std[15] = 1.0e-6;
  const bool floor_accepted = d5::ParseStateLatentStats(StatsJson(state_mean, state_std, latent_mean, latent_std),
                                                        &stats, &error);
  CHECK(floor_accepted);
  if (floor_accepted) {
    CHECK(stats.state.std[15] == 1.0e-6);
    CHECK(stats.state.std[15] > 0.0);
  }

  // One float64 ulp below the source floor must still be rejected.
  error.clear();
  std::vector<double> below = state_std;
  below[15] = std::nextafter(1.0e-6, 0.0);
  CHECK(!d5::ParseStateLatentStats(StatsJson(state_mean, below, latent_mean, latent_std), &stats, &error));
  CHECK(error.find("state_std must be at least 1e-6") != std::string::npos);

  // Same boundary on the latent statistics.
  error.clear();
  std::vector<double> latent_floor = latent_std;
  latent_floor[7] = 1.0e-6;
  CHECK(d5::ParseStateLatentStats(StatsJson(state_mean, state_std, latent_mean, latent_floor), &stats, &error));
  error.clear();
  latent_floor[7] = std::nextafter(1.0e-6, 0.0);
  CHECK(!d5::ParseStateLatentStats(StatsJson(state_mean, state_std, latent_mean, latent_floor), &stats, &error));

  // Direct regression with the real source array when the artifact path is supplied.
  if (real_stats_path.empty()) {
    std::cout << "SKIP real stats artifact: pass the stats.json path as the fourth argument\n";
    ++skipped;
    return;
  }
  bool readable = false;
  const std::vector<unsigned char> bytes = ReadBytes(real_stats_path, &readable);
  CHECK(readable);
  if (!readable) return;
  error.clear();
  const bool real_accepted = d5::ParseStateLatentStats(std::string(bytes.begin(), bytes.end()), &stats, &error);
  CHECK(real_accepted);
  if (!real_accepted) {
    std::cerr << "real stats error: " << error << "\n";
    return;
  }
  CHECK(stats.valid);
  CHECK(stats.statistics_sha256 == "7711a7537c91322536deaad447e9b5be4c4cbd35753b35354bba9e55bbac19fe");
  CHECK(stats.state.std.size() == 135 && stats.state.mean.size() == 135);
  double minimum = stats.state.std[0];
  for (const double value : stats.state.std) minimum = std::min(minimum, value);
  CHECK(minimum > 0.0);
  CHECK(minimum == stats.state.std[15]);
  CHECK(Near(stats.state.mean[0], 0.21457915069850225, 1.0e-6));
}

// ---------------------------------------------------------------------------
// 2. Nontrivial yaw / root / body transform
// ---------------------------------------------------------------------------

void HybridTransform()
{
  d5::HybridStatePacker packer;
  std::string error;
  CHECK(packer.Init(UnitStats(), &error));

  d5::WorldStateHistory history{};
  for (int row = 0; row < 9; ++row) {
    d5::WorldState& state = history[row];
    SetRootYaw(&state, 0.0);
    state.root_position = {2.0f, 2.0f, 3.0f};
    state.root_linear_velocity = {0.0f, 0.0f, 0.0f};
    state.root_angular_velocity = {0.0f, 0.0f, 0.0f};
    for (int body = 0; body < d5::kBodyCount; ++body) {
      state.body_positions[body] = {2.0f, 3.0f, 3.0f};
      state.body_linear_velocities[body] = {0.0f, 0.0f, 0.0f};
    }
  }
  // Current row: +90 degree yaw, moved root, non-zero twist, body offset along world +x.
  d5::WorldState& current = history[d5::kCurrentRow];
  current.root_position = {1.0f, 2.0f, 3.0f};
  current.root_linear_velocity = {0.5f, -0.25f, 0.1f};
  current.root_angular_velocity = {0.1f, 0.2f, 0.3f};
  SetRootYaw(&current, M_PI / 2.0);
  for (int body = 0; body < d5::kBodyCount; ++body) {
    current.body_positions[body] = {2.0f, 2.0f, 3.0f};
    current.body_linear_velocities[body] = {0.5f, -0.25f, 1.1f};
  }

  d5::RawLatentHistory latents{};
  d5::Conditioning conditioning{};
  d5::HybridWindow window;
  d5::HybridRebaseFrame rebase;
  CHECK(packer.Pack(history, latents, conditioning, &window, &error, nullptr, &rebase));

  // Measured rows and guidance target rows share one packing implementation: the single-row
  // helper reproduces every measured row's state token bit for bit against the window's rebase
  // frame, which is the frame the guided request packs its keyframe rows with.
  for (int row = 0; row <= d5::kCurrentRow; ++row) {
    d5::HybridState normalized{};
    CHECK(packer.NormalizeWorldStateRow(history[row], rebase, &normalized, &error));
    for (int col = 0; col < d5::kStateDim; ++col)
      CHECK(window.tokens[row][col] == normalized[col]);
  }
  error.clear();
  d5::WorldState degenerate{};
  degenerate.root_quaternion_wxyz = {0.0f, 0.0f, 0.0f, 0.0f};  // the zero quaternion is refused
  d5::HybridState degenerate_row{};
  CHECK(!packer.NormalizeWorldStateRow(degenerate, rebase, &degenerate_row, &error));
  CHECK(!error.empty());

  // Row 8 (current): zero relative root position/velocity, identity relative rotation,
  // root angular velocity rotated into the current yaw frame, body offset rotated by the
  // current row's own yaw.
  const d5::DiffusionTokenRow& row8 = window.tokens[d5::kCurrentRow];
  CHECK(Near(row8[0], 0.0) && Near(row8[1], 0.0) && Near(row8[2], 0.0));
  CHECK(Near(row8[3], 1.0) && Near(row8[4], 0.0) && Near(row8[5], 0.0));
  CHECK(Near(row8[6], 0.0) && Near(row8[7], 1.0) && Near(row8[8], 0.0));
  CHECK(Near(row8[9], 0.0) && Near(row8[10], 0.0) && Near(row8[11], 0.0));
  CHECK(Near(row8[12], 0.2) && Near(row8[13], -0.1) && Near(row8[14], 0.3));
  CHECK(Near(row8[15], 0.0) && Near(row8[16], -1.0) && Near(row8[17], 0.0));
  CHECK(Near(row8[75], 0.0) && Near(row8[76], 0.0) && Near(row8[77], 1.0));

  // Row 7 (past): subtract the SAME row's root, rotate the root by the current yaw and the
  // body by the row's own (identity) yaw.
  const d5::DiffusionTokenRow& row7 = window.tokens[7];
  CHECK(Near(row7[0], 0.0) && Near(row7[1], -1.0) && Near(row7[2], 0.0));
  CHECK(Near(row7[3], 0.0) && Near(row7[4], -1.0) && Near(row7[5], 0.0));
  CHECK(Near(row7[6], 1.0) && Near(row7[7], 0.0) && Near(row7[8], 0.0));
  CHECK(Near(row7[9], 0.25) && Near(row7[10], 0.5) && Near(row7[11], -0.1));
  CHECK(Near(row7[12], 0.0) && Near(row7[13], 0.0) && Near(row7[14], 0.0));
  CHECK(Near(row7[15], 0.0) && Near(row7[16], 1.0) && Near(row7[17], 0.0));

  // Frozen mask and zero-filled generated rows.
  const d5::CleanMask frozen = d5::FrozenCleanMask();
  for (int row = 0; row < d5::kWindowRows; ++row) {
    CHECK(window.mask.state_clean[row] == (row <= d5::kCurrentRow ? 1 : 0));
    CHECK(window.mask.latent_clean[row] == (row < d5::kLatentHistoryRows ? 1 : 0));
    CHECK(window.mask.state_clean[row] == frozen.state_clean[row]);
    CHECK(window.mask.latent_clean[row] == frozen.latent_clean[row]);
  }
  for (int col = 0; col < d5::kTokenDim; ++col) CHECK(window.tokens[d5::kCurrentRow][d5::kStateDim + col] == 0.0f);
  for (int row = d5::kStateHistoryRows; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col) CHECK(window.tokens[row][col] == 0.0f);

  // Inverse of the current-row rebase round-trips the measured current row.
  d5::HybridState hybrid8{};
  for (int i = 0; i < d5::kStateDim; ++i) hybrid8[i] = row8[i];
  d5::WorldState recovered;
  CHECK(packer.HybridToWorld(hybrid8, window.context, &recovered, &error));
  CHECK(Near(recovered.root_position[0], 1.0) && Near(recovered.root_position[1], 2.0) && Near(recovered.root_position[2], 3.0));
  CHECK(Near(recovered.root_linear_velocity[0], 0.5) && Near(recovered.root_linear_velocity[1], -0.25) &&
        Near(recovered.root_linear_velocity[2], 0.1));
  CHECK(Near(recovered.root_angular_velocity[0], 0.1) && Near(recovered.root_angular_velocity[1], 0.2) &&
        Near(recovered.root_angular_velocity[2], 0.3));
  CHECK(Near(recovered.root_quaternion_wxyz[0], current.root_quaternion_wxyz[0]) &&
        Near(recovered.root_quaternion_wxyz[3], current.root_quaternion_wxyz[3]));
  CHECK(Near(recovered.body_positions[0][0], 2.0) && Near(recovered.body_positions[0][1], 2.0) &&
        Near(recovered.body_positions[0][2], 3.0));
  CHECK(Near(recovered.body_linear_velocities[0][0], 0.5) && Near(recovered.body_linear_velocities[0][1], -0.25) &&
        Near(recovered.body_linear_velocities[0][2], 1.1));

  // Normalization uses the frozen statistics separately for state and latent.
  d5::StateLatentStats skewed;
  skewed.state.mean.assign(d5::kStateDim, 1.0f);
  skewed.state.std.assign(d5::kStateDim, 4.0f);
  skewed.latent.mean.assign(d5::kLatentDim, -2.0f);
  skewed.latent.std.assign(d5::kLatentDim, 0.5f);
  skewed.state.valid = skewed.latent.valid = skewed.valid = true;
  d5::HybridStatePacker second;
  CHECK(second.Init(skewed, &error));
  // The velocity-guidance request reads the planar root channels from the same statistics the
  // packer used.  An uninitialized packer reports an invalid object instead of a dangling one.
  CHECK(second.Statistics().state.mean[9] == 1.0);
  CHECK(second.Statistics().state.std[10] == 4.0);
  CHECK(second.Statistics().valid);
  d5::HybridStatePacker uninitialized;
  CHECK(!uninitialized.Statistics().valid);
  d5::HybridState state;
  state.fill(5.0f);
  d5::HybridState normalized;
  CHECK(second.NormalizeState(state, &normalized, &error));
  CHECK(Near(normalized[0], 1.0));
  d5::RawLatent latent;
  latent.fill(-1.0f);
  d5::RawLatent normalized_latent;
  CHECK(second.NormalizeLatent(latent, &normalized_latent, &error));
  CHECK(Near(normalized_latent[0], 2.0));
  d5::RawLatent round_trip;
  CHECK(second.DenormalizeLatent(normalized_latent, &round_trip, &error));
  CHECK(Near(round_trip[0], -1.0));

  // Degenerate quaternion is rejected.
  error.clear();
  d5::WorldStateHistory broken = history;
  broken[3].root_quaternion_wxyz = {0.0f, 0.0f, 0.0f, 0.0f};
  CHECK(!packer.Pack(broken, latents, conditioning, &window, &error));
  CHECK(!error.empty());

  // Non-finite measured value is rejected.
  error.clear();
  broken = history;
  broken[0].body_positions[5][2] = std::numeric_limits<float>::quiet_NaN();
  CHECK(!packer.Pack(broken, latents, conditioning, &window, &error));
}

// ---------------------------------------------------------------------------
// 2b. Zero-fill rows: an absent pair carries the exact raw-zero token
// ---------------------------------------------------------------------------

void ZeroFillRows()
{
  // Non-unit statistics so a raw-zero token is a distinctive value, not a zero that the window
  // would carry anyway: state (0 - 0.5) / 2 = -0.25, latent (0 - 1.5) / 0.5 = -3.
  d5::StateLatentStats stats = UnitStats();
  stats.state.mean.assign(d5::kStateDim, 0.5f);
  stats.state.std.assign(d5::kStateDim, 2.0f);
  stats.latent.mean.assign(d5::kLatentDim, 1.5f);
  stats.latent.std.assign(d5::kLatentDim, 0.5f);
  d5::HybridStatePacker packer;
  std::string error;
  CHECK(packer.Init(stats, &error));

  d5::WorldStateHistory history{};
  for (int row = 0; row < d5::kStateHistoryRows; ++row) {
    d5::WorldState& state = history[row];
    SetRootYaw(&state, 0.0);
    state.root_position = {2.0f, 2.0f, 3.0f};
    for (int body = 0; body < d5::kBodyCount; ++body) {
      state.body_positions[body] = {2.0f, 3.0f, 3.0f};
      state.body_linear_velocities[body] = {0.5f, -0.25f, 1.1f};
    }
  }
  d5::RawLatentHistory latents{};
  for (d5::RawLatent& latent : latents) latent.fill(-1.0f);
  d5::Conditioning conditioning{};

  // Reference pack: every row measured.
  d5::HybridWindow measured_window;
  CHECK(packer.Pack(history, latents, conditioning, &measured_window, &error));
  CHECK(!d5::HasSyntheticRows(d5::NoSyntheticRows()));

  // Rows 0..2 absent.  Their placeholder values are deliberately different from the measured
  // rows and their quaternions are degenerate: `Pack` must neither read nor validate them.
  d5::WorldStateHistory placeholder = history;
  for (int row = 0; row < 3; ++row) {
    placeholder[row].root_position = {-5.0f, 7.0f, 1.0f};
    placeholder[row].root_quaternion_wxyz = {0.0f, 0.0f, 0.0f, 0.0f};
  }
  d5::SyntheticRowMask synthetic = d5::NoSyntheticRows();
  synthetic[0] = 1;
  synthetic[1] = 1;
  synthetic[2] = 1;
  CHECK(d5::HasSyntheticRows(synthetic));

  d5::HybridWindow zero_window;
  CHECK(packer.Pack(placeholder, latents, conditioning, &zero_window, &error, &synthetic));

  // The raw-zero token: state (0 - 0.5) / 2, latent (0 - 1.5) / 0.5, for every absent row.
  for (int row = 0; row < 3; ++row) {
    for (int i = 0; i < d5::kStateDim; ++i) CHECK(Near(zero_window.tokens[row][i], -0.25));
    for (int i = 0; i < d5::kLatentDim; ++i)
      CHECK(Near(zero_window.tokens[row][d5::kStateDim + i], -3.0));
  }

  // A measured row is byte-identical to the mask-free pack, so the mask changes nothing else.
  for (int row = 3; row < d5::kStateHistoryRows; ++row) {
    for (int i = 0; i < d5::kTokenDim; ++i) {
      CHECK(zero_window.tokens[row][i] == measured_window.tokens[row][i]);
    }
  }

  // The world-frame context still comes from the live current row, and the clean mask is the
  // frozen one: rows 0..8 state, rows 0..7 latent.  Absent rows stay observed, exactly as the
  // closed-loop reference observes its zero prefix.
  CHECK(zero_window.context.center_yaw == measured_window.context.center_yaw);
  CHECK(zero_window.context.center_position[0] == measured_window.context.center_position[0]);
  CHECK(zero_window.context.center_linear_velocity[2] == measured_window.context.center_linear_velocity[2]);
  for (int row = 0; row <= d5::kCurrentRow; ++row) CHECK(zero_window.mask.state_clean[row] == 1);
  for (int row = 0; row < d5::kLatentHistoryRows; ++row) CHECK(zero_window.mask.latent_clean[row] == 1);
  for (int row = d5::kCurrentRow + 1; row < d5::kWindowRows; ++row)
    CHECK(zero_window.mask.state_clean[row] == 0);

  // The current row is never absent: marking it is a wiring error, not a legal window.
  error.clear();
  d5::SyntheticRowMask marks_current = synthetic;
  marks_current[d5::kCurrentRow] = 1;
  CHECK(!packer.Pack(placeholder, latents, conditioning, &zero_window, &error, &marks_current));
  CHECK(error.find("current row cannot be absent") != std::string::npos);

  // Without the mask the degenerate placeholder is refused: the zero-fill rule, not a relaxed
  // validator, is what makes the absent rows legal.
  error.clear();
  CHECK(!packer.Pack(placeholder, latents, conditioning, &zero_window, &error));
  CHECK(error.find("degenerate quaternion") != std::string::npos);
}

// ---------------------------------------------------------------------------
// 2c. Frozen rebase frame: one frame for a whole plan-chaining engagement
// ---------------------------------------------------------------------------

/// The frozen frame of a plan-chaining engagement replaces the current row's frame, so a row of
/// one plan can be copied into the next request and keep its root block.  Only the 15 root dims
/// move with the frame: the 20 body blocks are each packed against the row's own root and yaw, so
/// no frame enters them.
void FrozenRebaseFrame()
{
  d5::HybridStatePacker packer;
  std::string error;
  CHECK(packer.Init(UnitStats(), &error));

  d5::WorldStateHistory history{};
  for (int row = 0; row < 9; ++row) {
    d5::WorldState& state = history[row];
    SetRootYaw(&state, 0.0);
    state.root_position = {2.0f, 2.0f, 3.0f};
    state.root_linear_velocity = {0.0f, 0.0f, 0.0f};
    state.root_angular_velocity = {0.0f, 0.0f, 0.0f};
    for (int body = 0; body < d5::kBodyCount; ++body) {
      state.body_positions[body] = {2.0f, 3.0f, 3.0f};
      state.body_linear_velocities[body] = {0.0f, 0.0f, 0.0f};
    }
  }
  d5::WorldState& current = history[d5::kCurrentRow];
  current.root_position = {1.0f, 2.0f, 3.0f};
  current.root_linear_velocity = {0.5f, -0.25f, 0.1f};
  current.root_angular_velocity = {0.1f, 0.2f, 0.3f};
  SetRootYaw(&current, M_PI / 2.0);
  for (int body = 0; body < d5::kBodyCount; ++body) {
    current.body_positions[body] = {2.0f, 2.0f, 3.0f};
    current.body_linear_velocities[body] = {0.5f, -0.25f, 1.1f};
  }

  d5::RawLatentHistory latents{};
  d5::Conditioning conditioning{};
  // Per-plan frame: the current row's own root and yaw, which is what every request packs against
  // when no frame is frozen.
  d5::HybridWindow plan_window;
  d5::HybridRebaseFrame plan_frame;
  CHECK(packer.Pack(history, latents, conditioning, &plan_window, &error, nullptr, &plan_frame));
  CHECK(Near(plan_frame.position[0], 1.0) && Near(plan_frame.position[1], 2.0) &&
        Near(plan_frame.position[2], 3.0));
  CHECK(Near(plan_frame.yaw, M_PI / 2.0));
  CHECK(Near(plan_frame.linear_velocity[0], 0.5) && Near(plan_frame.linear_velocity[1], -0.25) &&
        Near(plan_frame.linear_velocity[2], 0.1));

  // Frozen frame: 0.5 m behind the current row along world +x, the current row's own yaw, and a
  // different linear velocity, so the root block of every row really moves.
  d5::HybridRebaseFrame frozen;
  frozen.position[0] = 0.5;
  frozen.position[1] = 2.0;
  frozen.position[2] = 3.0;
  frozen.yaw = plan_frame.yaw;
  frozen.linear_velocity[0] = 0.0;
  frozen.linear_velocity[1] = 0.0;
  frozen.linear_velocity[2] = 0.0;

  d5::HybridWindow frozen_window;
  d5::HybridRebaseFrame reported;
  CHECK(packer.Pack(history, latents, conditioning, &frozen_window, &error, nullptr, &reported, &frozen));

  // `Pack` reports the frozen frame back, so the guidance target rows and the world context of this
  // request are expressed in the frame the measured rows were packed against.
  CHECK(Near(reported.position[0], 0.5) && Near(reported.position[1], 2.0) &&
        Near(reported.position[2], 3.0));
  CHECK(Near(reported.yaw, frozen.yaw));
  CHECK(Near(frozen_window.context.center_position[0], 0.5) &&
        Near(frozen_window.context.center_position[1], 2.0) &&
        Near(frozen_window.context.center_position[2], 3.0));
  CHECK(Near(frozen_window.context.center_yaw, frozen.yaw));

  // The current row's root block is the displacement from the frozen origin, rotated into the
  // frozen yaw: (1.0 - 0.5, 0.0, 0.0) at 90 degrees is (0, -0.5, 0).  The relative rotation is the
  // identity because the frozen yaw is the row's own yaw, and the linear velocity block is the
  // difference (0.5, -0.25, 0.1) rotated the same way.
  const d5::DiffusionTokenRow& frozen_row8 = frozen_window.tokens[d5::kCurrentRow];
  CHECK(Near(frozen_row8[0], 0.0) && Near(frozen_row8[1], -0.5) && Near(frozen_row8[2], 0.0));
  CHECK(Near(frozen_row8[3], 1.0) && Near(frozen_row8[4], 0.0) && Near(frozen_row8[5], 0.0));
  CHECK(Near(frozen_row8[6], 0.0) && Near(frozen_row8[7], 1.0) && Near(frozen_row8[8], 0.0));
  CHECK(Near(frozen_row8[9], -0.25) && Near(frozen_row8[10], -0.5) && Near(frozen_row8[11], 0.1));
  // Root angular velocity carries no subtraction, so it is the same value as in the per-plan
  // window when the two yaws agree.
  CHECK(Near(frozen_row8[12], plan_window.tokens[d5::kCurrentRow][12]));
  CHECK(Near(frozen_row8[13], plan_window.tokens[d5::kCurrentRow][13]));
  CHECK(Near(frozen_row8[14], plan_window.tokens[d5::kCurrentRow][14]));

  // The 20 body blocks are unchanged: dims 15..74 are the body positions and 75..134 the body
  // velocities, and each row packs them against its OWN root and yaw.  Row 7's first block is a
  // real value, (0, 1, 0), in both windows.
  for (int row = 0; row <= d5::kCurrentRow; ++row) {
    for (int column = 15; column < d5::kStateDim; ++column) {
      CHECK(frozen_window.tokens[row][column] == plan_window.tokens[row][column]);
    }
  }
  CHECK(Near(frozen_window.tokens[7][15], 0.0) && Near(frozen_window.tokens[7][16], 1.0) &&
        Near(frozen_window.tokens[7][17], 0.0));
  CHECK(Near(frozen_row8[75], 0.0) && Near(frozen_row8[76], 0.0) && Near(frozen_row8[77], 1.0));

  // The frozen window still inverts to the world rows it was packed from, because the retained
  // context is the frame the tokens were packed against.
  d5::HybridState hybrid8{};
  for (int i = 0; i < d5::kStateDim; ++i) hybrid8[i] = frozen_row8[i];
  d5::WorldState recovered;
  CHECK(packer.HybridToWorld(hybrid8, frozen_window.context, &recovered, &error));
  CHECK(Near(recovered.root_position[0], 1.0) && Near(recovered.root_position[1], 2.0) &&
        Near(recovered.root_position[2], 3.0));
  CHECK(Near(recovered.root_linear_velocity[0], 0.5) && Near(recovered.root_linear_velocity[1], -0.25) &&
        Near(recovered.root_linear_velocity[2], 0.1));
  CHECK(Near(recovered.body_positions[0][0], 2.0) && Near(recovered.body_positions[0][1], 2.0) &&
        Near(recovered.body_positions[0][2], 3.0));
}

// ---------------------------------------------------------------------------
// 3. Schedule, clean-mask invariance and an independent synthetic DDIM oracle
// ---------------------------------------------------------------------------

std::array<float, d5::kScheduleLevels> FrozenAlpha()
{
  std::array<float, d5::kScheduleLevels> alpha{};
  for (int i = 0; i < d5::kScheduleLevels; ++i) alpha[i] = static_cast<float>(std::pow(0.999, i));
  alpha[0] = 1.0f;
  return alpha;
}

bool SyntheticX0(const d5::TokenWindow& tokens, const d5::StepIds& ids, d5::TokenWindow* out)
{
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col)
      (*out)[row][col] = 0.25f * tokens[row][col] + 0.5f * static_cast<float>(ids[row][0]) +
                         0.25f * static_cast<float>(ids[row][1]) + 0.001f * static_cast<float>(row + col % 7);
  return true;
}

d5::TokenWindow IndependentOracle(const d5::SamplerConditions& conditions, const d5::TokenWindow& initial_noise,
                                  const std::array<float, d5::kScheduleLevels>& alpha)
{
  d5::TokenWindow sample = initial_noise;
  d5::CleanMask mask = d5::FrozenCleanMask();
  for (int row = 0; row < d5::kWindowRows; ++row) {
    if (mask.state_clean[row])
      for (int col = 0; col < d5::kStateDim; ++col) sample[row][col] = conditions.clean_tokens[row][col];
    if (mask.latent_clean[row])
      for (int col = 0; col < d5::kLatentDim; ++col)
        sample[row][d5::kStateDim + col] = conditions.clean_tokens[row][d5::kStateDim + col];
  }
  for (int jump = 0; jump < d5::kDdimUpdates; ++jump) {
    const int source = 1000 - 50 * jump;
    const int destination = 950 - 50 * jump;
    d5::StepIds ids{};
    for (int row = 0; row < d5::kWindowRows; ++row) {
      ids[row][0] = mask.state_clean[row] ? 0 : source;
      ids[row][1] = mask.latent_clean[row] ? 0 : source;
    }
    d5::TokenWindow x0{};
    SyntheticX0(sample, ids, &x0);
    d5::TokenWindow jumped{};
    if (destination == 0) {
      jumped = x0;
    } else {
      // Mirror the frozen source precision: mjlab ddim_jump runs in the float32 sample dtype.
      const float alpha_source = alpha[source];
      const float alpha_destination = alpha[destination];
      const float source_noise = std::sqrt(1.0f - alpha_source);
      const float source_signal = std::sqrt(alpha_source);
      const float destination_signal = std::sqrt(alpha_destination);
      const float destination_noise = std::sqrt(1.0f - alpha_destination);
      for (int row = 0; row < d5::kWindowRows; ++row)
        for (int col = 0; col < d5::kTokenDim; ++col) {
          const float epsilon = (sample[row][col] - source_signal * x0[row][col]) / source_noise;
          jumped[row][col] = destination_signal * x0[row][col] + destination_noise * epsilon;
        }
    }
    sample = jumped;
    for (int row = 0; row < d5::kWindowRows; ++row) {
      if (mask.state_clean[row])
        for (int col = 0; col < d5::kStateDim; ++col) sample[row][col] = conditions.clean_tokens[row][col];
      if (mask.latent_clean[row])
        for (int col = 0; col < d5::kLatentDim; ++col)
          sample[row][d5::kStateDim + col] = conditions.clean_tokens[row][d5::kStateDim + col];
    }
  }
  return sample;
}

void ScheduleAndSampler()
{
  const std::array<float, d5::kScheduleLevels> alpha = FrozenAlpha();
  std::string error;
  d5::DiffusionSchedule schedule;
  CHECK(d5::BuildFrozenSchedule(alpha, &schedule, &error));
  CHECK(schedule.valid);
  for (int i = 0; i < d5::kDdimUpdates; ++i) {
    CHECK(schedule.source_levels[i] == 1000 - 50 * i);
    CHECK(schedule.destination_levels[i] == 950 - 50 * i);
  }
  CHECK(schedule.source_levels[d5::kDdimUpdates - 1] == 50);
  CHECK(schedule.destination_levels[d5::kDdimUpdates - 1] == 0);

  // Reject a non-decreasing alpha_bar.
  error.clear();
  std::array<float, d5::kScheduleLevels> broken = alpha;
  broken[500] = broken[499];
  CHECK(!d5::BuildFrozenSchedule(broken, &schedule, &error));
  CHECK(!error.empty());
  error.clear();
  broken = alpha;
  broken[0] = 0.5f;
  CHECK(!d5::BuildFrozenSchedule(broken, &schedule, &error));

  d5::SamplerConditions conditions;
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col)
      conditions.clean_tokens[row][col] =
          (row < d5::kStateHistoryRows && col < d5::kStateDim) || (row < d5::kLatentHistoryRows && col >= d5::kStateDim)
              ? 0.01f * static_cast<float>(row * d5::kTokenDim + col)
              : 0.0f;
  conditions.clean_mask = d5::FrozenCleanMask();
  d5::TokenWindow initial_noise{};
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col)
      initial_noise[row][col] = 0.1f * std::sin(static_cast<float>(row * 7 + col));

  std::vector<d5::StepIds> observed_ids;
  d5::DenoiserCall recording = [&](const d5::TokenWindow& tokens, const d5::StepIds& ids, d5::TokenWindow* out,
                                   std::string*) {
    observed_ids.push_back(ids);
    return SyntheticX0(tokens, ids, out);
  };
  d5::TokenWindow output{};
  d5::DdimDiagnostics diagnostics;
  CHECK(d5::RunDdimSampler(recording, schedule, conditions, initial_noise, &output, &diagnostics, &error));
  CHECK(diagnostics.denoiser_calls == d5::kDdimUpdates);
  CHECK(diagnostics.jumps == d5::kDdimUpdates);
  CHECK(diagnostics.final_index == 0);
  for (int i = 0; i < d5::kDdimUpdates; ++i) CHECK(diagnostics.source_ids_seen[i] == 1000 - 50 * i);
  CHECK(observed_ids.size() == static_cast<std::size_t>(d5::kDdimUpdates));

  // Fixed entries are restored bit-identically after every update, including the last.
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col) {
      const bool clean = (row <= d5::kCurrentRow && col < d5::kStateDim) ||
                         (row < d5::kLatentHistoryRows && col >= d5::kStateDim);
      if (clean) CHECK(output[row][col] == conditions.clean_tokens[row][col]);
    }

  // Step ids: fixed slices use zero, generated slices use the source level.  No call at zero.
  for (int jump = 0; jump < d5::kDdimUpdates; ++jump) {
    const d5::StepIds& ids = observed_ids[static_cast<std::size_t>(jump)];
    CHECK(ids[0][0] == 0 && ids[0][1] == 0);
    CHECK(ids[d5::kCurrentRow][0] == 0);
    CHECK(ids[d5::kCurrentRow][1] == 1000 - 50 * jump);
    CHECK(ids[d5::kStateHistoryRows][0] == 1000 - 50 * jump);
    CHECK(ids[d5::kStateHistoryRows][1] == 1000 - 50 * jump);
    CHECK(ids[d5::kWindowRows - 1][1] == 1000 - 50 * jump);
    CHECK(ids[d5::kWindowRows - 1][1] != 0);
  }

  // Independent synthetic x0 oracle; compare with the frozen contract rule.
  const d5::TokenWindow reference = IndependentOracle(conditions, initial_noise, alpha);
  double max_abs = 0.0;
  std::size_t violations = 0;
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col) {
      const double difference = std::abs(static_cast<double>(output[row][col]) - reference[row][col]);
      max_abs = std::max(max_abs, difference);
      if (difference > 1.0e-5 + 1.0e-5 * std::abs(reference[row][col])) ++violations;
    }
  CHECK(violations == 0);
  std::cout << "oracle max_abs=" << max_abs << " (atol=rtol=1e-5 rule)\n";
}

// ---------------------------------------------------------------------------
// 4. Rejection boundaries
// ---------------------------------------------------------------------------

void RejectionBoundaries()
{
  const std::array<float, d5::kScheduleLevels> alpha = FrozenAlpha();
  std::string error;
  d5::DiffusionSchedule schedule;
  CHECK(d5::BuildFrozenSchedule(alpha, &schedule, &error));
  d5::SamplerConditions conditions;
  conditions.clean_mask = d5::FrozenCleanMask();
  d5::TokenWindow noise{};
  noise[0][0] = 0.25f;
  d5::TokenWindow output{};
  d5::DdimDiagnostics diagnostics;
  d5::DenoiserCall good = [](const d5::TokenWindow& tokens, const d5::StepIds& ids, d5::TokenWindow* out, std::string*) {
    return SyntheticX0(tokens, ids, out);
  };

  error.clear();
  CHECK(!d5::RunDdimSampler(d5::DenoiserCall{}, schedule, conditions, noise, &output, &diagnostics, &error));
  CHECK(!error.empty());

  error.clear();
  d5::DiffusionSchedule invalid = schedule;
  invalid.valid = false;
  CHECK(!d5::RunDdimSampler(good, invalid, conditions, noise, &output, &diagnostics, &error));

  // A hand-built schedule that is not the frozen 20-jump grid is rejected.
  error.clear();
  d5::DiffusionSchedule wrong_grid = schedule;
  wrong_grid.source_levels[0] = 999;
  wrong_grid.destination_levels[0] = 949;
  CHECK(!d5::RunDdimSampler(good, wrong_grid, conditions, noise, &output, &diagnostics, &error));
  CHECK(error.find("frozen 20-jump grid") != std::string::npos);

  // Non-frozen mask is rejected.
  error.clear();
  d5::SamplerConditions wrong_mask = conditions;
  wrong_mask.clean_mask = d5::CleanMask{};
  CHECK(!d5::RunDdimSampler(good, schedule, wrong_mask, noise, &output, &diagnostics, &error));

  // Non-finite clean tokens and initial noise are rejected.
  error.clear();
  d5::SamplerConditions bad_clean = conditions;
  bad_clean.clean_tokens[0][0] = std::numeric_limits<float>::infinity();
  CHECK(!d5::RunDdimSampler(good, schedule, bad_clean, noise, &output, &diagnostics, &error));
  error.clear();
  d5::TokenWindow bad_noise = noise;
  bad_noise[4][7] = std::numeric_limits<float>::quiet_NaN();
  CHECK(!d5::RunDdimSampler(good, schedule, conditions, bad_noise, &output, &diagnostics, &error));

  // A failing or non-finite denoiser is rejected.
  error.clear();
  d5::DenoiserCall failing = [](const d5::TokenWindow&, const d5::StepIds&, d5::TokenWindow*, std::string* call_error) {
    if (call_error) *call_error = "synthetic failure";
    return false;
  };
  CHECK(!d5::RunDdimSampler(failing, schedule, conditions, noise, &output, &diagnostics, &error));
  CHECK(error == "synthetic failure");
  error.clear();
  d5::DenoiserCall non_finite = [](const d5::TokenWindow&, const d5::StepIds&, d5::TokenWindow* out, std::string*) {
    (*out)[0][0] = std::numeric_limits<float>::quiet_NaN();
    return true;
  };
  CHECK(!d5::RunDdimSampler(non_finite, schedule, conditions, noise, &output, &diagnostics, &error));
}

// ---------------------------------------------------------------------------
// 5. Keyframe guidance: the request mask rule and the guided sampler conditions
// ---------------------------------------------------------------------------

/// The mask rule is the single narrowed replacement for the old frozen-mask equality check: a
/// guided request may fix complete future state rows, a partial clear of the history prefix is
/// permitted, no request may clear the current measured row or fix a generated future latent
/// row, and an unguided request still needs the exact frozen mask.
void RequestMaskRules()
{
  std::string error;
  CHECK(d5::ValidateRequestCleanMask(d5::FrozenCleanMask(), d5::DiffusionTaskMode::UNGUIDED_CONTINUATION, &error));

  d5::CleanMask guided = d5::FrozenCleanMask();
  guided.state_clean[d5::kKeyframeNearRow] = 1;
  error.clear();
  CHECK(!d5::ValidateRequestCleanMask(guided, d5::DiffusionTaskMode::UNGUIDED_CONTINUATION, &error));
  CHECK(error.find("unguided") != std::string::npos);
  error.clear();
  CHECK(d5::ValidateRequestCleanMask(guided, d5::DiffusionTaskMode::KEYFRAME_INPAINTING, &error));

  d5::CleanMask both = guided;
  both.state_clean[d5::kKeyframeFarRow] = 1;
  CHECK(d5::ValidateRequestCleanMask(both, d5::DiffusionTaskMode::KEYFRAME_INPAINTING, &error));

  // A partial clear of the history prefix is accepted.  The refusal that used to live here made
  // the mixed-history mode impossible to run, and therefore impossible to measure.
  d5::CleanMask cleared_history = both;
  cleared_history.state_clean[3] = 0;
  CHECK(d5::ValidateRequestCleanMask(cleared_history, d5::DiffusionTaskMode::KEYFRAME_INPAINTING, &error));

  d5::CleanMask cleared_current = both;
  cleared_current.state_clean[d5::kCurrentRow] = 0;
  CHECK(!d5::ValidateRequestCleanMask(cleared_current, d5::DiffusionTaskMode::KEYFRAME_INPAINTING, &error));

  d5::CleanMask fixed_latent = both;
  fixed_latent.latent_clean[d5::kKeyframeNearRow] = 1;
  error.clear();
  CHECK(!d5::ValidateRequestCleanMask(fixed_latent, d5::DiffusionTaskMode::KEYFRAME_INPAINTING, &error));
  CHECK(error.find("latent") != std::string::npos);

  CHECK(!d5::ValidateRequestCleanMask(both, static_cast<d5::DiffusionTaskMode>(9), &error));
}

/// The velocity mode uses the frozen measured mask, exactly like the unguided mode: the cost
/// guides generated rows, so no future state row may be fixed.  The case list is shared with the
/// spawned-fixture suite (tests/diffusion_clean_mask_cases.h), so this call and the fixture's
/// link-substituted double are held to the same answers and the same error text.
void VelocityRequestMaskRules()
{
  std::string error;
  for (const x2_clean_mask_cases::Case& mask_case : x2_clean_mask_cases::AllCases()) {
    error.clear();
    const bool accepted = d5::ValidateRequestCleanMask(mask_case.mask, mask_case.mode, &error);
    CHECK(accepted == mask_case.accepted);
    if (!mask_case.accepted) CHECK(error == mask_case.error);
  }
  // A mode the controller never emits is refused before the mask rule; a non-0/1 byte is refused
  // before any mode-specific row rule.  These two cases cannot cross the wire (the codec refuses
  // them first), so they are not part of the shared table.
  CHECK(!d5::ValidateRequestCleanMask(d5::FrozenCleanMask(),
                                      static_cast<d5::DiffusionTaskMode>(9), &error));
  CHECK(error == "request guidance mode is not supported");
  d5::CleanMask not_a_flag = d5::FrozenCleanMask();
  not_a_flag.state_clean[3] = 2;
  CHECK(!d5::ValidateRequestCleanMask(not_a_flag, d5::DiffusionTaskMode::VELOCITY_GUIDANCE, &error));
  CHECK(error == "request clean mask is not a 0/1 mask");
}

/// A guided run fixes the complete future state rows of its keyframe targets on all 20 denoiser
/// calls and on the final window, while every latent row stays generated and the measured prefix
/// is untouched.  One-target mode fixes only the near row.  The unguided path is unchanged: the
/// same noise with the frozen mask still reproduces the independent oracle.
void GuidedSamplerConditions()
{
  const std::array<float, d5::kScheduleLevels> alpha = FrozenAlpha();
  std::string error;
  d5::DiffusionSchedule schedule;
  CHECK(d5::BuildFrozenSchedule(alpha, &schedule, &error));

  const auto fill_clean = [](d5::SamplerConditions* conditions) {
    for (int row = 0; row < d5::kWindowRows; ++row) {
      for (int col = 0; col < d5::kTokenDim; ++col) {
        const bool clean = (row <= d5::kCurrentRow && col < d5::kStateDim) ||
                           (row < d5::kLatentHistoryRows && col >= d5::kStateDim);
        conditions->clean_tokens[row][col] =
            clean ? 0.01f * static_cast<float>(row * d5::kTokenDim + col) : 0.0f;
      }
    }
    for (int col = 0; col < d5::kStateDim; ++col) {
      conditions->clean_tokens[d5::kKeyframeNearRow][col] = 100.0f + static_cast<float>(col);
      conditions->clean_tokens[d5::kKeyframeFarRow][col] = -100.0f - static_cast<float>(col);
    }
  };
  d5::TokenWindow initial_noise{};
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col)
      initial_noise[row][col] = 0.1f * std::sin(static_cast<float>(row * 7 + col));

  // The unguided reference first: it must not change at all.
  d5::SamplerConditions unguided;
  fill_clean(&unguided);
  unguided.clean_mask = d5::FrozenCleanMask();
  unguided.task_mode = d5::DiffusionTaskMode::UNGUIDED_CONTINUATION;
  d5::DenoiserCall synthetic = [](const d5::TokenWindow& tokens, const d5::StepIds& ids,
                                  d5::TokenWindow* out, std::string*) {
    return SyntheticX0(tokens, ids, out);
  };
  d5::TokenWindow unguided_output{};
  d5::DdimDiagnostics unguided_diagnostics;
  CHECK(d5::RunDdimSampler(synthetic, schedule, unguided, initial_noise, &unguided_output,
                          &unguided_diagnostics, &error));
  const d5::TokenWindow oracle = IndependentOracle(unguided, initial_noise, alpha);
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col)
      CHECK(Near(unguided_output[row][col], oracle[row][col]));

  // Two-target guided run.
  d5::SamplerConditions guided = unguided;
  guided.task_mode = d5::DiffusionTaskMode::KEYFRAME_INPAINTING;
  guided.clean_mask.state_clean[d5::kKeyframeNearRow] = 1;
  guided.clean_mask.state_clean[d5::kKeyframeFarRow] = 1;
  std::vector<d5::TokenWindow> seen;
  std::vector<d5::StepIds> seen_ids;
  d5::DenoiserCall recording = [&](const d5::TokenWindow& tokens, const d5::StepIds& ids,
                                   d5::TokenWindow* out, std::string*) {
    seen.push_back(tokens);
    seen_ids.push_back(ids);
    return SyntheticX0(tokens, ids, out);
  };
  d5::TokenWindow guided_output{};
  d5::DdimDiagnostics guided_diagnostics;
  CHECK(d5::RunDdimSampler(recording, schedule, guided, initial_noise, &guided_output,
                          &guided_diagnostics, &error));
  CHECK(seen.size() == static_cast<std::size_t>(d5::kDdimUpdates));
  CHECK(guided_diagnostics.denoiser_calls == d5::kDdimUpdates);
  const int keyframe_rows[2] = {d5::kKeyframeNearRow, d5::kKeyframeFarRow};
  for (std::size_t call = 0; call < seen.size(); ++call) {
    const int source = 1000 - 50 * static_cast<int>(call);
    for (int row : keyframe_rows) {
      // Fixed state slice: step id zero on every call, and the clean value restored before it.
      CHECK(seen_ids[call][row][0] == 0);
      CHECK(seen_ids[call][row][1] == source);
      for (int col = 0; col < d5::kStateDim; ++col)
        CHECK(seen[call][row][col] == guided.clean_tokens[row][col]);
    }
  }
  for (int row : keyframe_rows) {
    for (int col = 0; col < d5::kStateDim; ++col)
      CHECK(guided_output[row][col] == guided.clean_tokens[row][col]);
    // The future latent slice of a keyframe row stays generated, and it is not the clean latent.
    CHECK(guided_output[row][d5::kStateDim] != guided.clean_tokens[row][d5::kStateDim]);
    CHECK(seen_ids[d5::kDdimUpdates - 1][row][1] != 0);
  }
  // The measured prefix, the current row and the generated rows are unchanged by the fix.
  for (int row = 0; row <= d5::kCurrentRow; ++row)
    for (int col = 0; col < d5::kStateDim; ++col)
      CHECK(guided_output[row][col] == unguided_output[row][col]);
  for (int row = d5::kStateHistoryRows; row < d5::kWindowRows; ++row) {
    if (row == d5::kKeyframeNearRow || row == d5::kKeyframeFarRow) continue;
    for (int col = 0; col < d5::kTokenDim; ++col)
      CHECK(guided_output[row][col] == unguided_output[row][col]);
  }

  // One-target mode: the near row is fixed and the far row stays generated.
  d5::SamplerConditions near_only = unguided;
  near_only.task_mode = d5::DiffusionTaskMode::KEYFRAME_INPAINTING;
  near_only.clean_mask.state_clean[d5::kKeyframeNearRow] = 1;
  d5::TokenWindow near_output{};
  d5::DdimDiagnostics near_diagnostics;
  CHECK(d5::RunDdimSampler(synthetic, schedule, near_only, initial_noise, &near_output,
                          &near_diagnostics, &error));
  CHECK(near_diagnostics.denoiser_calls == d5::kDdimUpdates);
  for (int col = 0; col < d5::kStateDim; ++col)
    CHECK(near_output[d5::kKeyframeNearRow][col] == near_only.clean_tokens[d5::kKeyframeNearRow][col]);
  CHECK(near_output[d5::kKeyframeFarRow][0] != guided_output[d5::kKeyframeFarRow][0]);

  // A guided mask that clears one measured history row is accepted: a partial clear of the history
  // prefix is permitted, so the sampler generates that row instead of conditioning on it.  The
  // refusal that used to live here made the mixed-history mode impossible to run, and therefore
  // impossible to measure.  The cleared row must come out generated rather than fixed, or this case
  // would pass without the clear having any effect.
  d5::SamplerConditions mixed_history = guided;
  mixed_history.clean_mask.state_clean[2] = 0;
  error.clear();
  CHECK(d5::RunDdimSampler(synthetic, schedule, mixed_history, initial_noise, &guided_output,
                           &guided_diagnostics, &error));
  CHECK(error.empty());
  CHECK(guided_output[2][0] != mixed_history.clean_tokens[2][0]);
}

// ---------------------------------------------------------------------------
// 5a. Flow grid construction and refusal boundaries
// ---------------------------------------------------------------------------

void FlowGridConstruction()
{
  CHECK(d5::kMaxFlowUpdates == 64);
  const int step_counts[] = {1, 2, 3, 5, 6, 8, 10, 16, 20, 64};
  std::string error;
  for (int steps : step_counts) {
    d5::FlowGrid grid;
    error.clear();
    CHECK(d5::BuildFlowGrid(1000, steps, &grid, &error));
    CHECK(grid.valid);
    CHECK(grid.max_level == 1000);
    CHECK(grid.steps == steps);
    CHECK(grid.levels[0] == 1000);
    CHECK(grid.levels[steps] == 0);
    for (int i = 0; i < steps; ++i) CHECK(grid.levels[i] > grid.levels[i + 1]);
  }

  // Exact grids.  The half-to-even case is decisive: 1000 / 16 = 62.5 gives 62, and
  // std::lround would give 63.
  d5::FlowGrid six;
  error.clear();
  CHECK(d5::BuildFlowGrid(1000, 6, &six, &error));
  const int expected_six[7] = {1000, 833, 667, 500, 333, 167, 0};
  for (int i = 0; i <= 6; ++i) CHECK(six.levels[i] == expected_six[i]);

  d5::FlowGrid sixteen;
  error.clear();
  CHECK(d5::BuildFlowGrid(1000, 16, &sixteen, &error));
  const int expected_sixteen[17] = {1000, 938, 875, 812, 750, 688, 625, 562, 500,
                                    438,  375, 312, 250, 188, 125, 62,  0};
  for (int i = 0; i <= 16; ++i) CHECK(sixteen.levels[i] == expected_sixteen[i]);
  CHECK(sixteen.levels[15] == 62);

  // Refusals: a step count of zero, a step count over the frozen bound, a process maximum below
  // the step count, a zero maximum, a maximum over the schedule top and a null output.
  d5::FlowGrid grid;
  error.clear();
  CHECK(!d5::BuildFlowGrid(1000, 0, &grid, &error));
  CHECK(!error.empty());
  error.clear();
  CHECK(!d5::BuildFlowGrid(1000, 65, &grid, &error));
  CHECK(!error.empty());
  error.clear();
  CHECK(!d5::BuildFlowGrid(4, 6, &grid, &error));
  CHECK(!error.empty());
  error.clear();
  CHECK(!d5::BuildFlowGrid(0, 1, &grid, &error));
  CHECK(!error.empty());
  error.clear();
  CHECK(!d5::BuildFlowGrid(1001, 6, &grid, &error));
  CHECK(!error.empty());
  error.clear();
  CHECK(!d5::BuildFlowGrid(1000, 6, nullptr, &error));
  CHECK(!error.empty());

  // The largest accepted step count is exactly kMaxFlowUpdates.
  error.clear();
  CHECK(d5::BuildFlowGrid(1000, d5::kMaxFlowUpdates, &grid, &error));
  CHECK(grid.steps == d5::kMaxFlowUpdates);
}

// ---------------------------------------------------------------------------
// 5b. The Euler x0 sampler: accounting, step ids, clean restore, no level-zero call
// ---------------------------------------------------------------------------

d5::SamplerConditions FlowConditions(d5::DiffusionTaskMode mode)
{
  d5::SamplerConditions conditions;
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col)
      conditions.clean_tokens[row][col] =
          (row < d5::kStateHistoryRows && col < d5::kStateDim) ||
                  (row < d5::kLatentHistoryRows && col >= d5::kStateDim)
              ? 0.01f * static_cast<float>(row * d5::kTokenDim + col)
              : 0.0f;
  conditions.clean_mask = d5::FrozenCleanMask();
  conditions.task_mode = mode;
  return conditions;
}

d5::TokenWindow FlowInitialNoise()
{
  d5::TokenWindow noise{};
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col)
      noise[row][col] = 0.1f * std::sin(static_cast<float>(row * 7 + col));
  return noise;
}

d5::DenoiserCall FlowSyntheticDenoiser()
{
  return [](const d5::TokenWindow& tokens, const d5::StepIds& ids, d5::TokenWindow* out, std::string*) {
    return SyntheticX0(tokens, ids, out);
  };
}

void FlowSamplerAccounting()
{
  std::string error;
  d5::FlowGrid grid;
  CHECK(d5::BuildFlowGrid(1000, 6, &grid, &error));
  const d5::SamplerConditions conditions = FlowConditions(d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);
  const d5::TokenWindow initial_noise = FlowInitialNoise();

  std::vector<d5::StepIds> observed_ids;
  std::vector<d5::TokenWindow> observed_tokens;
  d5::DenoiserCall recording = [&](const d5::TokenWindow& tokens, const d5::StepIds& ids,
                                   d5::TokenWindow* out, std::string*) {
    observed_ids.push_back(ids);
    observed_tokens.push_back(tokens);
    return SyntheticX0(tokens, ids, out);
  };

  d5::TokenWindow output{};
  d5::FlowDiagnostics diagnostics;
  CHECK(d5::RunEulerFlowSampler(recording, grid, conditions, initial_noise, &output, &diagnostics, &error));
  CHECK(diagnostics.method == d5::SamplerMethod::EULER_X0);
  CHECK(diagnostics.denoiser_calls == grid.steps);
  CHECK(diagnostics.updates == grid.steps);
  CHECK(diagnostics.final_level == 0);
  CHECK(observed_ids.size() == static_cast<std::size_t>(grid.steps));
  for (int i = 0; i < grid.steps; ++i) {
    CHECK(diagnostics.source_ids_seen[i] == grid.levels[i]);
    CHECK(diagnostics.source_ids_seen[i] >= 1);  // never a call at source level zero
  }

  // Step ids: a clean state row sends zero on the state block, a clean latent row sends zero on
  // the latent block, and every generated slice sends the source level of that call.
  for (int update = 0; update < grid.steps; ++update) {
    const d5::StepIds& ids = observed_ids[static_cast<std::size_t>(update)];
    const int source = grid.levels[update];
    for (int row = 0; row <= d5::kCurrentRow; ++row) CHECK(ids[row][0] == 0);
    for (int row = 0; row < d5::kLatentHistoryRows; ++row) CHECK(ids[row][1] == 0);
    for (int row = d5::kCurrentRow; row < d5::kWindowRows; ++row) CHECK(ids[row][1] == source);
    for (int row = d5::kStateHistoryRows; row < d5::kWindowRows; ++row) CHECK(ids[row][0] == source);
    for (int row = 0; row < d5::kWindowRows; ++row)
      for (int block = 0; block < 2; ++block)
        CHECK(ids[row][block] == 0 || ids[row][block] == source);
  }

  // The first call sees the masked initial noise, and every call sees the declared clean tokens
  // on every fixed slice.  A fixed entry is therefore never a network value.
  const auto fixed = [](int row, int col) {
    return (row <= d5::kCurrentRow && col < d5::kStateDim) ||
           (row < d5::kLatentHistoryRows && col >= d5::kStateDim);
  };
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col)
      if (fixed(row, col)) CHECK(observed_tokens[0][row][col] == conditions.clean_tokens[row][col]);
  for (std::size_t call = 0; call < observed_tokens.size(); ++call)
    for (int row = 0; row < d5::kWindowRows; ++row)
      for (int col = 0; col < d5::kTokenDim; ++col)
        if (fixed(row, col)) CHECK(observed_tokens[call][row][col] == conditions.clean_tokens[row][col]);

  // Fixed entries are restored bit-identically after every update, including the last.
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col)
      if (fixed(row, col)) CHECK(output[row][col] == conditions.clean_tokens[row][col]);
}

void FlowSamplerRefusals()
{
  std::string error;
  d5::FlowGrid grid;
  CHECK(d5::BuildFlowGrid(1000, 6, &grid, &error));
  const d5::SamplerConditions conditions = FlowConditions(d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);
  d5::TokenWindow noise{};
  noise[0][0] = 0.25f;
  d5::TokenWindow output{};
  d5::FlowDiagnostics diagnostics;
  const d5::DenoiserCall good = FlowSyntheticDenoiser();

  // An empty denoiser is refused before any call.
  error.clear();
  CHECK(!d5::RunEulerFlowSampler(d5::DenoiserCall{}, grid, conditions, noise, &output, &diagnostics, &error));
  CHECK(!error.empty());

  // An invalid grid is refused.
  error.clear();
  d5::FlowGrid invalid = grid;
  invalid.valid = false;
  CHECK(!d5::RunEulerFlowSampler(good, invalid, conditions, noise, &output, &diagnostics, &error));
  CHECK(error.find("not valid") != std::string::npos);

  // A hand-built ladder that is not strictly descending is refused before any call.
  error.clear();
  d5::FlowGrid ascending = grid;
  ascending.levels[3] = 900;
  CHECK(!d5::RunEulerFlowSampler(good, ascending, conditions, noise, &output, &diagnostics, &error));
  CHECK(error.find("descending") != std::string::npos);

  // A hand-built ladder whose last level is not zero is refused.
  error.clear();
  d5::FlowGrid nonzero_end = grid;
  nonzero_end.levels[6] = 5;
  CHECK(!d5::RunEulerFlowSampler(good, nonzero_end, conditions, noise, &output, &diagnostics, &error));
  CHECK(error.find("level zero") != std::string::npos);

  // A null output is refused.
  error.clear();
  CHECK(!d5::RunEulerFlowSampler(good, grid, conditions, noise, nullptr, &diagnostics, &error));
  CHECK(!error.empty());

  // Non-finite clean tokens and non-finite initial noise are refused.
  error.clear();
  d5::SamplerConditions bad_clean = conditions;
  bad_clean.clean_tokens[0][0] = std::numeric_limits<float>::infinity();
  CHECK(!d5::RunEulerFlowSampler(good, grid, bad_clean, noise, &output, &diagnostics, &error));
  CHECK(error.find("clean tokens") != std::string::npos);
  error.clear();
  d5::TokenWindow bad_noise = noise;
  bad_noise[4][7] = std::numeric_limits<float>::quiet_NaN();
  CHECK(!d5::RunEulerFlowSampler(good, grid, conditions, bad_noise, &output, &diagnostics, &error));
  CHECK(error.find("initial noise") != std::string::npos);

  // An invalid clean mask for the request mode is refused: the current measured state row cannot
  // be cleared, and an unsupported mode is refused outright.
  error.clear();
  d5::SamplerConditions bad_mask = conditions;
  bad_mask.clean_mask.state_clean[d5::kCurrentRow] = 0;
  CHECK(!d5::RunEulerFlowSampler(good, grid, bad_mask, noise, &output, &diagnostics, &error));
  CHECK(!error.empty());
  error.clear();
  d5::SamplerConditions bad_mode = conditions;
  bad_mode.task_mode = static_cast<d5::DiffusionTaskMode>(9);
  CHECK(!d5::RunEulerFlowSampler(good, grid, bad_mode, noise, &output, &diagnostics, &error));
  CHECK(!error.empty());

  // A failing denoiser propagates its own error text and a non-finite prediction is refused.
  error.clear();
  d5::DenoiserCall failing = [](const d5::TokenWindow&, const d5::StepIds&, d5::TokenWindow*,
                                std::string* call_error) {
    if (call_error != nullptr) *call_error = "synthetic flow failure";
    return false;
  };
  CHECK(!d5::RunEulerFlowSampler(failing, grid, conditions, noise, &output, &diagnostics, &error));
  CHECK(error == "synthetic flow failure");
  error.clear();
  d5::DenoiserCall non_finite = [](const d5::TokenWindow&, const d5::StepIds&, d5::TokenWindow* out,
                                   std::string*) {
    (*out)[0][0] = std::numeric_limits<float>::quiet_NaN();
    return true;
  };
  CHECK(!d5::RunEulerFlowSampler(non_finite, grid, conditions, noise, &output, &diagnostics, &error));
  CHECK(error.find("non-finite") != std::string::npos);
}

// ---------------------------------------------------------------------------
// 5c. An all-known mask cannot be expressed in D5
// ---------------------------------------------------------------------------

/// mjlab `sample_trajectory` returns the clean tokens without a denoiser call when the mask marks
/// every state/latent slice known.  The D5 request mask cannot express that condition:
/// `ValidateRequestCleanMask` forbids fixing any generated future latent row, so latent rows
/// 8..40 are always unknown.  The D5 equivalent of the mjlab early return is therefore the mask
/// refusal below, not a sampler branch, and the flow sampler always walks its grid.
void FlowAllKnownMask()
{
  std::string error;
  d5::CleanMask all_known;
  for (int row = 0; row < d5::kWindowRows; ++row) {
    all_known.state_clean[row] = 1;
    all_known.latent_clean[row] = 1;
  }
  CHECK(!d5::ValidateRequestCleanMask(all_known, d5::DiffusionTaskMode::UNGUIDED_CONTINUATION, &error));
  error.clear();
  CHECK(!d5::ValidateRequestCleanMask(all_known, d5::DiffusionTaskMode::KEYFRAME_INPAINTING, &error));
  CHECK(error.find("generated future latent row") != std::string::npos);

  // With the frozen mask, nine state rows and eight latent rows are fixed, and the sampler still
  // takes one call per grid step and restores every fixed entry.
  d5::FlowGrid grid;
  error.clear();
  CHECK(d5::BuildFlowGrid(1000, 6, &grid, &error));
  const d5::SamplerConditions conditions = FlowConditions(d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);
  d5::TokenWindow noise{};
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col) noise[row][col] = 1.0f;
  d5::TokenWindow output{};
  d5::FlowDiagnostics diagnostics;
  CHECK(d5::RunEulerFlowSampler(FlowSyntheticDenoiser(), grid, conditions, noise, &output, &diagnostics, &error));
  CHECK(diagnostics.denoiser_calls == grid.steps);
  for (int row = 0; row <= d5::kCurrentRow; ++row)
    for (int col = 0; col < d5::kStateDim; ++col) CHECK(output[row][col] == conditions.clean_tokens[row][col]);
  for (int row = 0; row < d5::kLatentHistoryRows; ++row)
    for (int col = d5::kStateDim; col < d5::kTokenDim; ++col)
      CHECK(output[row][col] == conditions.clean_tokens[row][col]);
}

// ---------------------------------------------------------------------------
// 5d. The float32 update order is pinned
// ---------------------------------------------------------------------------

/// Independent float32 reference of the whole flow window.  `two_divisions` selects the frozen
/// mjlab ratio, `(destination / scale) / (source / scale)`; `false` selects the naive
/// `destination / source` form that this test must reject.
///
/// This is a deliberate copy of the sampler loop, not a call into it: the sampler can agree with
/// a reference that shares its implementation only if the test writes the arithmetic out again.
d5::TokenWindow FlowReference(const d5::DenoiserCall& denoiser, const d5::SamplerConditions& conditions,
                              const d5::TokenWindow& initial_noise, const d5::FlowGrid& grid,
                              bool two_divisions)
{
  d5::TokenWindow sample = initial_noise;
  const d5::CleanMask& mask = conditions.clean_mask;
  const auto restore = [&](d5::TokenWindow* tokens) {
    for (int row = 0; row < d5::kWindowRows; ++row) {
      if (mask.state_clean[row])
        for (int col = 0; col < d5::kStateDim; ++col) (*tokens)[row][col] = conditions.clean_tokens[row][col];
      if (mask.latent_clean[row])
        for (int col = d5::kStateDim; col < d5::kTokenDim; ++col)
          (*tokens)[row][col] = conditions.clean_tokens[row][col];
    }
  };
  restore(&sample);
  const float scale = static_cast<float>(grid.max_level);
  for (int update = 0; update < grid.steps; ++update) {
    const int source = grid.levels[update];
    const int destination = grid.levels[update + 1];
    d5::StepIds ids{};
    for (int row = 0; row < d5::kWindowRows; ++row) {
      ids[row][0] = mask.state_clean[row] ? 0 : source;
      ids[row][1] = mask.latent_clean[row] ? 0 : source;
    }
    d5::TokenWindow x0{};
    std::string call_error;
    denoiser(sample, ids, &x0, &call_error);
    const float ratio = two_divisions
                            ? (static_cast<float>(destination) / scale) / (static_cast<float>(source) / scale)
                            : static_cast<float>(destination) / static_cast<float>(source);
    for (int row = 0; row < d5::kWindowRows; ++row)
      for (int col = 0; col < d5::kTokenDim; ++col)
        sample[row][col] = ratio * sample[row][col] + (1.0f - ratio) * x0[row][col];
    restore(&sample);
  }
  return sample;
}

void FlowFloat32UpdateOrder()
{
  std::string error;
  // The level pair (600, 400) of this grid distinguishes the two ratio forms in float32: with
  // scale = 1000, (400/1000)/(600/1000) is 0.6666666269..., while 400/600 is 0.6666666865...
  // That pair is update 2, so the third denoiser call sees the window after it.
  d5::FlowGrid grid;
  CHECK(d5::BuildFlowGrid(1000, 5, &grid, &error));
  CHECK(grid.levels[2] == 600 && grid.levels[3] == 400);
  const float hand_ratio = 0.6666666269302368f;   // (400/1000)/(600/1000) in float32
  const float naive_ratio = 0.6666666865348816f;  // 400/600 in float32
  CHECK((400.0f / 1000.0f) / (600.0f / 1000.0f) == hand_ratio);
  CHECK(400.0f / 600.0f == naive_ratio);
  CHECK(hand_ratio != naive_ratio);

  const d5::SamplerConditions conditions = FlowConditions(d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);
  // A constant unit sample makes the pinned update a hand-checkable value on every generated row.
  d5::TokenWindow noise{};
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col) noise[row][col] = 1.0f;

  // x0_hat = -10 * sample keeps every level factor non-zero, so a ratio difference at update 2
  // survives to the final window instead of collapsing to zero at a factor of one half.
  d5::DenoiserCall scaled_negate = [](const d5::TokenWindow& tokens, const d5::StepIds&,
                                      d5::TokenWindow* out, std::string*) {
    for (int row = 0; row < d5::kWindowRows; ++row)
      for (int col = 0; col < d5::kTokenDim; ++col) (*out)[row][col] = -10.0f * tokens[row][col];
    return true;
  };

  std::vector<d5::TokenWindow> observed_tokens;
  d5::DenoiserCall recording = [&](const d5::TokenWindow& tokens, const d5::StepIds& ids,
                                   d5::TokenWindow* out, std::string* call_error) {
    observed_tokens.push_back(tokens);
    return scaled_negate(tokens, ids, out, call_error);
  };
  d5::TokenWindow output{};
  d5::FlowDiagnostics diagnostics;
  CHECK(d5::RunEulerFlowSampler(recording, grid, conditions, noise, &output, &diagnostics, &error));
  CHECK(observed_tokens.size() == static_cast<std::size_t>(grid.steps));

  // Hand check on update 2.  Row 20 is fully generated, so no restore touches it.  `sample_before`
  // is the window after update 1: both ratio forms agree on updates 0 and 1, so this input is the
  // same under either form and isolates update 2's ratio.
  const float sample_before = observed_tokens[2][20][0];
  const float expected_update_two = hand_ratio * sample_before + (1.0f - hand_ratio) * (-10.0f * sample_before);
  CHECK(observed_tokens[3][20][0] == expected_update_two);
  CHECK(hand_ratio * sample_before + (1.0f - naive_ratio) * (-10.0f * sample_before) !=
        expected_update_two);

  // Whole-window check: the two-division reference must match bit for bit, and the
  // single-division reference must differ somewhere, so a later simplification fails here.
  const d5::TokenWindow two_division_reference = FlowReference(scaled_negate, conditions, noise, grid, true);
  const d5::TokenWindow single_division_reference = FlowReference(scaled_negate, conditions, noise, grid, false);
  std::size_t mismatches_with_two = 0;
  std::size_t mismatches_with_single = 0;
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col) {
      if (output[row][col] != two_division_reference[row][col]) ++mismatches_with_two;
      if (output[row][col] != single_division_reference[row][col]) ++mismatches_with_single;
    }
  CHECK(mismatches_with_two == 0);
  CHECK(mismatches_with_single > 0);
  std::cout << "flow float32 order: two_divisions=" << hand_ratio << " single_division=" << naive_ratio
            << " update2_in=" << sample_before << " update2_out=" << expected_update_two
            << " mismatches_single=" << mismatches_with_single << "\n";
}

// ---------------------------------------------------------------------------
// 5e. Sampler-method names
// ---------------------------------------------------------------------------

void SamplerMethodNames()
{
  CHECK(std::string(d5::SamplerMethodName(d5::SamplerMethod::DDIM)) == "ddim");
  CHECK(std::string(d5::SamplerMethodName(d5::SamplerMethod::EULER_X0)) == "euler_x0");
  CHECK(std::string(d5::SamplerMethodName(static_cast<d5::SamplerMethod>(7))) == "unknown");
}

// ---------------------------------------------------------------------------
// 5f. Root-velocity guidance inside both samplers
// ---------------------------------------------------------------------------

/// One root-velocity spec with the statistics the frozen packer convention uses here (mean 0,
/// std 1), so the channel velocity of a token is its normalized value itself.
d5::VelocityGuidanceSpec VelocitySpec(float strength, float goal_x)
{
  d5::VelocityGuidanceSpec spec;
  spec.active = true;
  spec.strength = strength;
  spec.goal_ch = {goal_x, 0.0f};
  spec.mean = {0.0f, 0.0f};
  spec.std = {1.0f, 1.0f};
  spec.first_row = d5::kCurrentRow + 1;
  spec.last_row = d5::kWindowRows - 1;
  return spec;
}

/// A denoiser that predicts the same window on every call.  Both samplers return that prediction
/// exactly at their last update (DDIM's destination-zero jump and the flow tap at ratio zero), so
/// the guidance effect is measurable without depending on the trajectory.
d5::DenoiserCall ConstantX0Denoiser(const d5::TokenWindow& predicted)
{
  return [predicted](const d5::TokenWindow&, const d5::StepIds&, d5::TokenWindow* out, std::string*) {
    *out = predicted;
    return true;
  };
}

/// Mean planar root velocity of the guided rows in the packed hybrid channel, whose velocity is
/// `mean + std * u`.
double MeanPlanarSpeed(const d5::TokenWindow& window, const d5::VelocityGuidanceSpec& spec)
{
  double sum[2] = {0.0, 0.0};
  int rows = 0;
  for (int row = spec.first_row; row <= spec.last_row; ++row) {
    for (int channel = 0; channel < d5::kVelocityGuidanceChannelCount; ++channel) {
      const int column = d5::kVelocityGuidanceFirstChannel + channel;
      sum[channel] += static_cast<double>(spec.mean[channel]) +
                      static_cast<double>(spec.std[channel]) * static_cast<double>(window[row][column]);
    }
    ++rows;
  }
  return std::hypot(sum[0] / rows, sum[1] / rows);
}

/// Both samplers run ONE closed-form guidance update between the x0 prediction and their own
/// frozen step.  `strength = 0` must stay bit-identical to the unguided sampler, the measured
/// rows must stay bit-identical at every strength, and the mean predicted planar speed must rise
/// monotonically with the strength on a frozen window.
void VelocityGuidedSamplers()
{
  std::string error;
  d5::DiffusionSchedule schedule;
  CHECK(d5::BuildFrozenSchedule(FrozenAlpha(), &schedule, &error));
  d5::FlowGrid grid;
  error.clear();
  CHECK(d5::BuildFlowGrid(1000, 20, &grid, &error));
  const d5::TokenWindow noise = FlowInitialNoise();
  d5::DenoiserCall synthetic = FlowSyntheticDenoiser();
  const d5::SamplerConditions unguided = FlowConditions(d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);

  // Unguided reference runs.  Both must stay exactly where they are.
  d5::TokenWindow ddim_unguided{}, flow_unguided{};
  d5::DdimDiagnostics ddim_diagnostics;
  d5::FlowDiagnostics flow_diagnostics;
  CHECK(d5::RunDdimSampler(synthetic, schedule, unguided, noise, &ddim_unguided, &ddim_diagnostics, &error));
  CHECK(d5::RunEulerFlowSampler(synthetic, grid, unguided, noise, &flow_unguided, &flow_diagnostics, &error));

  // strength = 0 with an active spec: bit-identical to the unguided sampler, for both families.
  d5::SamplerConditions zero = unguided;
  zero.task_mode = d5::DiffusionTaskMode::VELOCITY_GUIDANCE;
  zero.velocity_guidance = VelocitySpec(0.0f, 0.5f);
  d5::TokenWindow ddim_zero{}, flow_zero{};
  CHECK(d5::RunDdimSampler(synthetic, schedule, zero, noise, &ddim_zero, &ddim_diagnostics, &error));
  CHECK(d5::RunEulerFlowSampler(synthetic, grid, zero, noise, &flow_zero, &flow_diagnostics, &error));
  std::size_t ddim_zero_mismatches = 0, flow_zero_mismatches = 0;
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col) {
      if (ddim_zero[row][col] != ddim_unguided[row][col]) ++ddim_zero_mismatches;
      if (flow_zero[row][col] != flow_unguided[row][col]) ++flow_zero_mismatches;
    }
  CHECK(ddim_zero_mismatches == 0);
  CHECK(flow_zero_mismatches == 0);

  // Frozen window: the denoiser predicts zero, so the start planar velocity is zero and the goal is
  // 0.5 m/s forward.  The clip binds here (the raw gradient norm is about 2.8), so the update is a
  // fixed-magnitude step toward the goal and the mean speed must rise with the strength.
  const d5::DenoiserCall frozen = ConstantX0Denoiser(d5::TokenWindow{});
  d5::SamplerConditions frozen_unguided = unguided;
  d5::TokenWindow ddim_frozen_unguided{}, flow_frozen_unguided{};
  CHECK(d5::RunDdimSampler(frozen, schedule, frozen_unguided, noise, &ddim_frozen_unguided,
                           &ddim_diagnostics, &error));
  CHECK(d5::RunEulerFlowSampler(frozen, grid, frozen_unguided, noise, &flow_frozen_unguided,
                                &flow_diagnostics, &error));
  const float strengths[4] = {0.0f, 0.5f, 1.0f, 2.0f};
  double previous_ddim_speed = -1.0, previous_flow_speed = -1.0;
  for (float strength : strengths) {
    d5::SamplerConditions guided = frozen_unguided;
    guided.task_mode = d5::DiffusionTaskMode::VELOCITY_GUIDANCE;
    guided.velocity_guidance = VelocitySpec(strength, 0.5f);
    d5::TokenWindow ddim_out{}, flow_out{};
    CHECK(d5::RunDdimSampler(frozen, schedule, guided, noise, &ddim_out, &ddim_diagnostics, &error));
    CHECK(d5::RunEulerFlowSampler(frozen, grid, guided, noise, &flow_out, &flow_diagnostics, &error));
    const double ddim_speed = MeanPlanarSpeed(ddim_out, guided.velocity_guidance);
    const double flow_speed = MeanPlanarSpeed(flow_out, guided.velocity_guidance);
    CHECK(ddim_speed > previous_ddim_speed);
    CHECK(flow_speed > previous_flow_speed);
    previous_ddim_speed = ddim_speed;
    previous_flow_speed = flow_speed;
    // Rows 0..8 are fixed entries: the guidance can never move them, in either family.
    for (int row = 0; row <= d5::kCurrentRow; ++row)
      for (int col = 0; col < d5::kTokenDim; ++col) {
        CHECK(ddim_out[row][col] == ddim_frozen_unguided[row][col]);
        CHECK(flow_out[row][col] == flow_frozen_unguided[row][col]);
      }
    // The guided channels stay inside the generated rows and never touch the latent columns.
    for (int row = 0; row < d5::kWindowRows; ++row)
      for (int col = d5::kStateDim; col < d5::kTokenDim; ++col) {
        CHECK(ddim_out[row][col] == ddim_frozen_unguided[row][col]);
        CHECK(flow_out[row][col] == flow_frozen_unguided[row][col]);
      }
    if (strength > 0.0f) {
      // The update had a real effect, so the monotonicity above is not vacuous.
      CHECK(ddim_out[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel] !=
            ddim_frozen_unguided[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel]);
      CHECK(flow_out[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel] !=
            flow_frozen_unguided[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel]);
    }
  }

  // The same fixed-row guarantee on a live trajectory: the synthetic denoiser predicts a
  // non-zero window, so the guided run differs from the unguided one and the clean rows can only
  // match because the sampler restores them.  Rows 0..8 and every latent column stay bit-identical.
  d5::SamplerConditions synthetic_guided = unguided;
  synthetic_guided.task_mode = d5::DiffusionTaskMode::VELOCITY_GUIDANCE;
  synthetic_guided.velocity_guidance = VelocitySpec(2.0f, 0.5f);
  d5::TokenWindow ddim_synthetic{}, flow_synthetic{};
  CHECK(d5::RunDdimSampler(synthetic, schedule, synthetic_guided, noise, &ddim_synthetic,
                           &ddim_diagnostics, &error));
  CHECK(d5::RunEulerFlowSampler(synthetic, grid, synthetic_guided, noise, &flow_synthetic,
                                &flow_diagnostics, &error));
  for (int row = 0; row <= d5::kCurrentRow; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col) {
      CHECK(ddim_synthetic[row][col] == ddim_unguided[row][col]);
      CHECK(flow_synthetic[row][col] == flow_unguided[row][col]);
    }
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = d5::kStateDim; col < d5::kTokenDim; ++col) {
      CHECK(ddim_synthetic[row][col] == ddim_unguided[row][col]);
      CHECK(flow_synthetic[row][col] == flow_unguided[row][col]);
    }
  CHECK(ddim_synthetic[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel] !=
        ddim_unguided[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel]);
  CHECK(flow_synthetic[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel] !=
        flow_unguided[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel]);

  // The configuration upper bound (5.0) must keep every token finite in both families, and the
  // clipped update must still leave the fixed rows and the latent columns untouched.
  const float max_strength = 5.0f;
  d5::SamplerConditions max_guided = frozen_unguided;
  max_guided.task_mode = d5::DiffusionTaskMode::VELOCITY_GUIDANCE;
  max_guided.velocity_guidance = VelocitySpec(max_strength, 0.5f);
  d5::TokenWindow ddim_max{}, flow_max{};
  CHECK(d5::RunDdimSampler(frozen, schedule, max_guided, noise, &ddim_max, &ddim_diagnostics,
                           &error));
  CHECK(d5::RunEulerFlowSampler(frozen, grid, max_guided, noise, &flow_max, &flow_diagnostics,
                                &error));
  std::size_t ddim_nonfinite = 0, flow_nonfinite = 0;
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col) {
      if (!std::isfinite(ddim_max[row][col])) ++ddim_nonfinite;
      if (!std::isfinite(flow_max[row][col])) ++flow_nonfinite;
    }
  CHECK(ddim_nonfinite == 0);
  CHECK(flow_nonfinite == 0);
  for (int row = 0; row <= d5::kCurrentRow; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col) {
      CHECK(ddim_max[row][col] == ddim_frozen_unguided[row][col]);
      CHECK(flow_max[row][col] == flow_frozen_unguided[row][col]);
    }
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = d5::kStateDim; col < d5::kTokenDim; ++col) {
      CHECK(ddim_max[row][col] == ddim_frozen_unguided[row][col]);
      CHECK(flow_max[row][col] == flow_frozen_unguided[row][col]);
    }
  CHECK(ddim_max[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel] !=
        ddim_frozen_unguided[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel]);
  CHECK(flow_max[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel] !=
        flow_frozen_unguided[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel]);

  // The clip travels with the request: the samplers read `spec.gradient_clip_norm`, never a
  // constant of their own.  With the frozen denoiser the raw norm is about 2.83, so 0.1 yields the
  // smallest step, the frozen default 1.0 the middle one and 100 the unclipped update.
  double previous_ddim_step = -1.0, previous_flow_step = -1.0;
  for (const float clip : {0.1f, 1.0f, 100.0f}) {
    d5::SamplerConditions clipped = frozen_unguided;
    clipped.task_mode = d5::DiffusionTaskMode::VELOCITY_GUIDANCE;
    clipped.velocity_guidance = VelocitySpec(1.0f, 0.5f);
    clipped.velocity_guidance.gradient_clip_norm = clip;
    d5::TokenWindow ddim_clipped{}, flow_clipped{};
    CHECK(d5::RunDdimSampler(frozen, schedule, clipped, noise, &ddim_clipped, &ddim_diagnostics,
                             &error));
    CHECK(d5::RunEulerFlowSampler(frozen, grid, clipped, noise, &flow_clipped, &flow_diagnostics,
                                  &error));
    const std::size_t channel = static_cast<std::size_t>(d5::kVelocityGuidanceFirstChannel);
    const std::size_t row = static_cast<std::size_t>(d5::kCurrentRow + 1);
    const double ddim_step =
        std::fabs(static_cast<double>(ddim_clipped[row][channel] - ddim_frozen_unguided[row][channel]));
    const double flow_step =
        std::fabs(static_cast<double>(flow_clipped[row][channel] - flow_frozen_unguided[row][channel]));
    CHECK(ddim_step > previous_ddim_step);
    CHECK(flow_step > previous_flow_step);
    previous_ddim_step = ddim_step;
    previous_flow_step = flow_step;
  }

  std::cout << "velocity guidance: ddim_mean_speed=" << previous_ddim_speed
            << " flow_mean_speed=" << previous_flow_speed << "\n";
}

/// The configured `gradient_clip_norm` is the only bound the samplers apply.  The frozen denoiser
/// predicts a zero window, so the closed-form gradient is the same at every reverse level and the
/// final plan is affine in the clip scale.  Two clips above the free norm must therefore produce
/// bit-identical plans (an above-norm bound leaves the update unchanged), and a clip below it must
/// scale the guided step by exactly `clip / norm`.
void VelocityGuidanceGradientClipBound()
{
  std::string error;
  d5::DiffusionSchedule schedule;
  CHECK(d5::BuildFrozenSchedule(FrozenAlpha(), &schedule, &error));
  d5::FlowGrid grid;
  error.clear();
  CHECK(d5::BuildFlowGrid(1000, 20, &grid, &error));
  const d5::TokenWindow noise = FlowInitialNoise();
  const d5::DenoiserCall frozen = ConstantX0Denoiser(d5::TokenWindow{});
  const d5::SamplerConditions unguided = FlowConditions(d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);
  d5::SamplerConditions guided = unguided;
  guided.task_mode = d5::DiffusionTaskMode::VELOCITY_GUIDANCE;
  guided.velocity_guidance = VelocitySpec(1.0f, 0.5f);

  // The first guided x0 is the frozen prediction with only the measured rows restored, so this is
  // the free norm the samplers see on every update.
  d5::VelocityGuidanceDiagnostics free_norm;
  CHECK(d5::MeasureVelocityGuidanceGradient(d5::TokenWindow{}, guided.clean_mask,
                                            guided.velocity_guidance, 1.0e6f, &free_norm, &error));
  CHECK(free_norm.gradient_norm_raw > 1.0f);
  CHECK(free_norm.gradient_norm_applied == free_norm.gradient_norm_raw);

  const auto run = [&](const d5::SamplerConditions& conditions, d5::TokenWindow* ddim_out,
                       d5::TokenWindow* flow_out) {
    d5::DdimDiagnostics ddim_diagnostics;
    d5::FlowDiagnostics flow_diagnostics;
    CHECK(d5::RunDdimSampler(frozen, schedule, conditions, noise, ddim_out, &ddim_diagnostics, &error));
    CHECK(d5::RunEulerFlowSampler(frozen, grid, conditions, noise, flow_out, &flow_diagnostics, &error));
  };
  d5::TokenWindow ddim_unguided{}, flow_unguided{};
  run(unguided, &ddim_unguided, &flow_unguided);

  const auto with_clip = [&](float clip, d5::TokenWindow* ddim_out, d5::TokenWindow* flow_out) {
    d5::SamplerConditions conditions = guided;
    conditions.velocity_guidance.gradient_clip_norm = clip;
    run(conditions, ddim_out, flow_out);
  };

  // Above the free norm: two different bounds are both inactive, so both plans are identical.
  d5::TokenWindow free_ddim{}, free_flow{};
  with_clip(2.0f * free_norm.gradient_norm_raw, &free_ddim, &free_flow);
  d5::TokenWindow loose_ddim{}, loose_flow{};
  with_clip(4.0f * free_norm.gradient_norm_raw + 10.0f, &loose_ddim, &loose_flow);
  std::size_t different = 0;
  for (int row = 0; row < d5::kWindowRows; ++row)
    for (int col = 0; col < d5::kTokenDim; ++col) {
      if (free_ddim[row][col] != loose_ddim[row][col]) ++different;
      if (free_flow[row][col] != loose_flow[row][col]) ++different;
    }
  CHECK(different == 0);

  // Below the free norm: the bound binds and the plan is the unguided plan plus the free update
  // scaled by clip / norm.
  const float below = 0.4f * free_norm.gradient_norm_raw;
  d5::TokenWindow bound_ddim{}, bound_flow{};
  with_clip(below, &bound_ddim, &bound_flow);
  const double scale = static_cast<double>(below) / static_cast<double>(free_norm.gradient_norm_raw);
  CHECK(scale < 1.0);
  int compared = 0;
  for (int row = guided.velocity_guidance.first_row; row <= guided.velocity_guidance.last_row; ++row) {
    for (int channel = 0; channel < d5::kVelocityGuidanceChannelCount; ++channel) {
      const int col = d5::kVelocityGuidanceFirstChannel + channel;
      const double free_ddim_delta = free_ddim[row][col] - ddim_unguided[row][col];
      const double bound_ddim_delta = bound_ddim[row][col] - ddim_unguided[row][col];
      CHECK(Near(bound_ddim_delta, scale * free_ddim_delta, 1.0e-4));
      const double free_flow_delta = free_flow[row][col] - flow_unguided[row][col];
      const double bound_flow_delta = bound_flow[row][col] - flow_unguided[row][col];
      CHECK(Near(bound_flow_delta, scale * free_flow_delta, 1.0e-4));
      ++compared;
    }
  }
  CHECK(compared == (guided.velocity_guidance.last_row - guided.velocity_guidance.first_row + 1) * 2);
  // The bound really moved the plan: a below-norm clip is not silently equal to the free update.
  CHECK(free_ddim[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel] !=
        bound_ddim[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel]);
  CHECK(free_flow[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel] !=
        bound_flow[d5::kCurrentRow + 1][d5::kVelocityGuidanceFirstChannel]);
}

// ---------------------------------------------------------------------------
// 6. ONNX Runtime signature checks
// ---------------------------------------------------------------------------

void OrtChecks(const std::string& denoiser_path, const std::string& decoder_path, const std::string& fixtures)
{
  std::string error;
  bool ok = false;
  const std::vector<unsigned char> denoiser_bytes = ReadBytes(denoiser_path, &ok);
  CHECK(ok);
  const std::vector<unsigned char> decoder_bytes = ReadBytes(decoder_path, &ok);
  CHECK(ok);

  std::unique_ptr<d5::DenoiserModel> denoiser = d5::DenoiserModel::CreateFromBytes(denoiser_bytes, &error);
  CHECK(denoiser != nullptr);
  if (denoiser) {
    d5::TokenWindow tokens{};
    d5::StepIds ids{};
    for (int row = 0; row < d5::kWindowRows; ++row) {
      ids[row][0] = 500;
      ids[row][1] = 500;
    }
    d5::TokenWindow x0{};
    error.clear();
    CHECK(denoiser->Run(tokens, ids, &x0, &error));
    CHECK(x0[0][0] != 0.0f);  // the real frozen model is not an identity
  }

  // Production factory seam loads the same bytes and returns a usable callback.
  d5::DenoiserCall call;
  d5::DenoiserFactory factory = d5::MakeOrtDenoiserFactory();
  CHECK(static_cast<bool>(factory));
  CHECK(factory(denoiser_bytes, &call, &error));
  if (call) {
    d5::TokenWindow tokens{}, x0{};
    d5::StepIds ids{};
    CHECK(call(tokens, ids, &x0, &error));
  }

  std::unique_ptr<d5::DecoderModel> decoder = d5::DecoderModel::CreateFromBytes(decoder_bytes, &error);
  CHECK(decoder != nullptr);
  if (decoder) {
    d5::RawLatent latent{};
    d5::Conditioning conditioning{};
    d5::Action action{};
    for (int i = 0; i < d5::kActionDim; ++i) action[i] = std::numeric_limits<float>::quiet_NaN();
    error.clear();
    CHECK(decoder->Run(latent, conditioning, &action, &error));
    CHECK(std::isfinite(action[0]));
  }

  // Empty or garbage bytes never produce a session.
  error.clear();
  CHECK(d5::DenoiserModel::CreateFromBytes({}, &error) == nullptr);
  CHECK(!error.empty());
  const std::vector<unsigned char> garbage = {'n', 'o', 't', ' ', 'o', 'n', 'n', 'x'};
  error.clear();
  CHECK(d5::BootstrapEncoderModel::CreateFromBytes(garbage, d5::kBootstrapEncoderInputCapacity, &error) == nullptr);
  CHECK(!error.empty());

  // Synthetic signature fixtures: each must be rejected for its declared reason.
  struct Negative
  {
    const char* file;
    const char* family;  // "denoiser", "decoder", "encoder"
    const char* reason;  // required substring of the rejection message
  };
  const Negative negatives[] = {
      {"bad_denoiser_float64_input.onnx", "denoiser", "must be float32"},
      {"bad_denoiser_wrong_token_width.onnx", "denoiser", "shape"},
      {"bad_denoiser_dynamic_axis1.onnx", "denoiser", "shape"},
      {"bad_denoiser_wrong_input_name.onnx", "denoiser", "missing 'noisy_tokens'"},
      {"bad_decoder_legacy_output_name.onnx", "decoder", "missing 'action'"},
      {"bad_encoder_wrong_output_name.onnx", "encoder", "missing 'latent'"},
  };
  for (const Negative& negative : negatives) {
    const std::vector<unsigned char> bytes = ReadBytes(fixtures + "/" + negative.file, &ok);
    if (!ok) {
      std::cout << "SKIP missing fixture " << negative.file << "\n";
      ++skipped;
      continue;
    }
    error.clear();
    const std::string family = negative.family;
    bool created = false;
    if (family == "denoiser") {
      created = d5::DenoiserModel::CreateFromBytes(bytes, &error) != nullptr;
    } else if (family == "decoder") {
      created = d5::DecoderModel::CreateFromBytes(bytes, &error) != nullptr;
    } else {
      created = d5::BootstrapEncoderModel::CreateFromBytes(bytes, d5::kBootstrapEncoderInputCapacity, &error) != nullptr;
    }
    if (created) {
      std::cerr << "FAIL " << negative.file << " was accepted\n";
      ++failures;
      continue;
    }
    // Reject for the declared reason, not an unrelated load failure.
    if (error.find(negative.reason) == std::string::npos) {
      std::cerr << "FAIL " << negative.file << " rejected for the wrong reason: " << error << "\n";
      ++failures;
    }
  }

  // A compatible bootstrap encoder signature loads and runs.
  const std::vector<unsigned char> encoder_bytes = ReadBytes(fixtures + "/synthetic_encoder.onnx", &ok);
  if (!ok) {
    std::cout << "SKIP missing fixture synthetic_encoder.onnx\n";
    ++skipped;
  } else {
    error.clear();
    // The width is the contract's, never a constant: the model is created for the declared
    // width and the graph must declare that same width.
    const int synthetic_width = 68;
    std::unique_ptr<d5::BootstrapEncoderModel> encoder =
        d5::BootstrapEncoderModel::CreateFromBytes(encoder_bytes, synthetic_width, &error);
    CHECK(encoder != nullptr);
    if (encoder) {
      d5::BootstrapEncoderInput reference{};
      d5::RawLatent latent{};
      reference[0] = 1.0f;
      reference[static_cast<std::size_t>(synthetic_width) - 1] = -1.0f;
      error.clear();
      CHECK(encoder->Encode(reference, synthetic_width, &latent, &error));
      CHECK(std::isfinite(latent[0]));
      // A width the graph does not declare never reaches a tensor.
      error.clear();
      CHECK(!encoder->Encode(reference, synthetic_width + 62, &latent, &error));
      CHECK(error.find("disagrees") != std::string::npos);
      // A contract width the graph does not declare is refused at creation, before any tensor.
      error.clear();
      CHECK(d5::BootstrapEncoderModel::CreateFromBytes(encoder_bytes, synthetic_width + 62, &error) == nullptr);
      CHECK(error.find("shape") != std::string::npos);
      // A width outside the staging capacity is refused too.
      error.clear();
      CHECK(d5::BootstrapEncoderModel::CreateFromBytes(
                encoder_bytes, d5::kBootstrapEncoderInputCapacity + 1, &error) == nullptr);
    }
  }

  // The frozen decoder output name is `action`, never the legacy `actions`.
  error.clear();
  CHECK(d5::DecoderModel::CreateFromBytes(denoiser_bytes, &error) == nullptr);
  CHECK(!error.empty());
}

}  // namespace

int main(int argc, char** argv)
{
  StatisticsParsing();
  DenoiserWarmCall();
  RealFloorStatistics(argc >= 5 ? argv[4] : "");
  HybridTransform();
  FrozenRebaseFrame();
  ZeroFillRows();
  ScheduleAndSampler();
  RequestMaskRules();
  VelocityRequestMaskRules();
  GuidedSamplerConditions();
  RejectionBoundaries();
  FlowGridConstruction();
  FlowSamplerAccounting();
  FlowSamplerRefusals();
  FlowAllKnownMask();
  FlowFloat32UpdateOrder();
  VelocityGuidedSamplers();
  VelocityGuidanceGradientClipBound();
  SamplerMethodNames();

  if (argc >= 4) {
    OrtChecks(argv[1], argv[2], argv[3]);
  } else {
    std::cout << "SKIP ONNX Runtime checks: pass <denoiser.onnx> <decoder.onnx> <fixtures_dir>\n";
    skipped += 1;
  }

  std::cout << (failures == 0 ? "PASS" : "FAIL") << " diffusion_numerics_tests failures=" << failures
            << " skipped=" << skipped << "\n";
  return failures == 0 ? 0 : 1;
}
