// D5 request-local noise and request writing.
//
// The generator is a frozen xoshiro256** stream over the request's own four-word state, so a
// request carries all of its randomness.  The two request-writing helpers below write one
// complete 135-state row into a request's token window with the SAME rebase frame and equations
// the measured prefix used.

#include "x2_rl_deploy_controller/diffusion_noise.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "x2_rl_deploy_controller/diffusion_guidance.h"
#include "x2_rl_deploy_controller/diffusion_numerics.h"

namespace x2::d5 {

// ---------------------------------------------------------------------------
// Owner request writing
// ---------------------------------------------------------------------------

/// Write one selected keyframe target into an owned request: its complete normalized 135-state
/// slice, packed with the SAME rebase frame and equations the measured prefix used, plus its
/// state clean bit.  The 32-latent slice stays unknown (a future latent is never fixed).  The
/// owner, not the packer, owns the window, so this is a request write and not a new convention.
bool WriteKeyframeRow(const HybridStatePacker& packer, const HybridRebaseFrame& rebase,
                      const KeyframeTarget& target, PlannerRequest* request, std::string* error)
{
  if (request == nullptr) {
    if (error != nullptr) *error = "the keyframe request target is null";
    return false;
  }
  if (target.window_row < kStateHistoryRows || target.window_row >= kWindowRows) {
    if (error != nullptr) *error = "the keyframe window row is not a generated future row";
    return false;
  }
  HybridState normalized{};
  if (!packer.NormalizeWorldStateRow(target.aligned_state, rebase, &normalized, error)) return false;
  for (int column = 0; column < kStateDim; ++column) {
    request->clean_tokens[static_cast<std::size_t>(target.window_row)]
                         [static_cast<std::size_t>(column)] = normalized[static_cast<std::size_t>(column)];
  }
  request->clean_mask.state_clean[static_cast<std::size_t>(target.window_row)] = 1u;
  return true;
}

/// The reference motion's state at one frame, written into the window's CURRENT row with the same
/// rebase frame and equations the measured prefix used.  The current row is not a generated row, so
/// this does not go through the keyframe path, whose guard admits future rows only.  The reference
/// frame is aligned first: the clip carries its own world frame, which is not the robot's.  Only the
/// 135-dim state slice is written; the current row's latent stays unknown, so the sampler generates
/// it against this state, and that latent is the one the scheduler decodes into the action.
bool WriteCurrentRowState(const HybridStatePacker& packer, const HybridRebaseFrame& rebase,
                          int frame_index, const GuidanceReference& reference,
                          const GuidanceAlignment& alignment, PlannerRequest* request,
                          std::string* error)
{
  if (request == nullptr) {
    if (error != nullptr) *error = "the current-row request is null";
    return false;
  }
  if (frame_index < 0 || frame_index >= static_cast<int>(reference.frames.size())) {
    if (error != nullptr) *error = "the reference current-row frame index is out of range";
    return false;
  }
  const WorldState aligned =
      AlignReferenceFrame(reference.frames[static_cast<std::size_t>(frame_index)], alignment);
  HybridState normalized{};
  if (!packer.NormalizeWorldStateRow(aligned, rebase, &normalized, error)) return false;
  for (int column = 0; column < kStateDim; ++column) {
    request->clean_tokens[static_cast<std::size_t>(kCurrentRow)][static_cast<std::size_t>(column)] =
        normalized[static_cast<std::size_t>(column)];
  }
  request->clean_mask.state_clean[static_cast<std::size_t>(kCurrentRow)] = 1u;
  return true;
}

/// Cycle trace: the decoder's action, the row the scheduler chose, and the denoised plan that row
/// belongs to, for the first `cycle_trace_records` executed cycles.  Gated on the same `X2_DEBUG`
/// switch as the other debug artefacts, which the controller sets from `debug:` in the config.
bool CycleTraceEnabled()
{
  const char* flag = std::getenv("X2_DEBUG");
  return flag != nullptr && flag[0] != '\0' && flag[0] != '0';
}

namespace {

std::uint64_t RotateLeft64(std::uint64_t value, int shift)
{
  return (value << shift) | (value >> (64 - shift));
}

}  // namespace

// ---------------------------------------------------------------------------
// RequestNoiseGenerator
// ---------------------------------------------------------------------------

RequestNoiseGenerator::RequestNoiseGenerator(RequestRngState state) : state_(state)
{
  if ((state_[0] | state_[1] | state_[2] | state_[3]) == 0ull) state_ = kFrozenFallbackRngState;
}

RequestRngState RequestNoiseGenerator::state() const
{
  return state_;
}

bool RequestNoiseGenerator::FillInitialNoise(TokenWindow* noise, std::string* error)
{
  if (noise == nullptr) {
    if (error != nullptr) *error = "initial-noise target is null";
    return false;
  }
  // xoshiro256** with the frozen 4x64 state, then Box-Muller on two uniforms per pair of
  // entries.  The draw order is row-major over the 41x167 window.  Cross-language parity does
  // not depend on this generator: the parity fixtures inject the exact initial noise into the
  // request (see diffusion_types.h), so no Torch generator state is ever reinterpreted here.
  auto next = [this]() -> std::uint64_t {
    const std::uint64_t result = RotateLeft64(state_[1] * 5ull, 7) * 9ull;
    const std::uint64_t t = state_[1] << 17;
    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];
    state_[2] ^= t;
    state_[3] = RotateLeft64(state_[3], 45);
    return result;
  };
  constexpr double kTwoPow53 = 9007199254740992.0;
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  double spare = 0.0;
  bool has_spare = false;
  for (int row = 0; row < kWindowRows; ++row) {
    for (int column = 0; column < kTokenDim; ++column) {
      if (!has_spare) {
        const double u1 = 0.5 + 0.5 * (static_cast<double>(next() >> 11) / kTwoPow53);
        const double u2 = static_cast<double>(next() >> 11) / kTwoPow53;
        const double radius = std::sqrt(-2.0 * std::log(u1));
        const double angle = kTwoPi * u2;
        const double first = radius * std::cos(angle);
        spare = radius * std::sin(angle);
        has_spare = true;
        (*noise)[row][column] = static_cast<float>(first);
      } else {
        (*noise)[row][column] = static_cast<float>(spare);
        has_spare = false;
      }
    }
  }
  return true;
}

}  // namespace x2::d5
