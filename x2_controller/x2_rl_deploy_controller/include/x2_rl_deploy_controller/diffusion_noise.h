#pragma once

// D5 request-local noise and request writing.
//
// The noise generator is request-local: the owner snapshots its state before warmup and
// restores it after warmup, so warmup never consumes production randomness.  This section of
// the owner also holds the two request-writing helpers that fill a token window with a
// reference row, and the `X2_DEBUG` switch that both debug writers share.

#include <array>
#include <cstdint>
#include <string>

#include "x2_rl_deploy_controller/diffusion_types.h"

namespace x2::d5 {

class HybridStatePacker;  // defined in diffusion_numerics.h; the writers borrow one
struct HybridRebaseFrame;  // defined in diffusion_numerics.h; reported, never held here

struct GuidanceReference;  // defined in diffusion_guidance.h; the owner borrows one per engagement
struct GuidanceAlignment;  // defined in diffusion_guidance.h
struct KeyframeTarget;     // defined in diffusion_guidance.h; one selected future state row

// ---------------------------------------------------------------------------
// Request-local portable noise generator
// ---------------------------------------------------------------------------

/// Portable 64-bit generator state.  Never reinterpret a Torch generator-state byte blob.
using RequestRngState = std::array<std::uint64_t, 4>;

/// Request-local noise generator.  The owner snapshots the state before warmup and restores
/// it after warmup, so warmup never consumes production randomness.  Tests inject the exact
/// initial noise into the request instead of relying on this generator.
class RequestNoiseGenerator
{
 public:
  explicit RequestNoiseGenerator(RequestRngState state);
  RequestRngState state() const;
  /// Fill one explicit 41x167 initial-noise window with the frozen standard-normal draw.
  bool FillInitialNoise(TokenWindow* noise, std::string* error);

 private:
  RequestRngState state_{};
};

/// Frozen fallback state.  An all-zero RequestRngState is the xoshiro256** fixed point (it
/// would yield an all-zero noise window); the generator substitutes this documented constant
/// instead of producing a degenerate stream.  Integration must seed the config explicitly.
inline constexpr RequestRngState kFrozenFallbackRngState = {
    0x9E3779B97F4A7C15ull, 0xBF58476D1CE4E5B9ull, 0x94D049BB133111EBull, 0x2545F4914F6CDD1Dull};

// ---------------------------------------------------------------------------
// Request writing
//
// The owner fills one token window per request.  These two writers are the two ways a row of that
// window can be filled from the guidance clip instead of from the measured state, and
// `CycleTraceEnabled` is the `X2_DEBUG` switch that the JSON cycle trace and the binary window
// trace both read.  The definitions carry the full contract.
// ---------------------------------------------------------------------------

bool WriteKeyframeRow(const HybridStatePacker& packer, const HybridRebaseFrame& rebase,
                      const KeyframeTarget& target, PlannerRequest* request, std::string* error);
bool WriteCurrentRowState(const HybridStatePacker& packer, const HybridRebaseFrame& rebase,
                          int frame_index, const GuidanceReference& reference,
                          const GuidanceAlignment& alignment, PlannerRequest* request,
                          std::string* error);

/// True while `X2_DEBUG` is set, which is the one gate of both per-cycle debug writers.
bool CycleTraceEnabled();

}  // namespace x2::d5
