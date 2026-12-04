#pragma once

// ORT-free frozen flow-matching (x0 Euler) grid declarations.
//
// This header owns the sampler selector and the uniform flow grid: the pure integer/double
// arithmetic that the descriptor, the request payload and the bounded Euler sampler all share.
// It includes no project header and no ONNX Runtime type, so a bundle closure or the shared
// value-types header can carry the grid without linking the numerics unit or ONNX Runtime.
//
// Frozen convention this header encodes (never re-derive it): the uniform flow grid is
// `levels[i] = round_half_to_even(max_level * (steps - i) / steps)` for `i` in `0..steps`,
// evaluated in double.  See `BuildFlowGrid`.

#include <array>
#include <cmath>
#include <cstdint>
#include <string>

namespace x2::d5 {

/// The update rule a bundle declares in its descriptor.  The runtime and the worker dispatch on
/// the method and never substitute one rule for the other: the DDIM path is the frozen 20-jump
/// loop, and the flow path is the bounded Euler x0 loop.
enum class SamplerMethod
{
  DDIM,
  EULER_X0,
};

/// Stable method name for descriptors and evidence: "ddim" or "euler_x0".  The parsers compare
/// the exact string, so any other value is refused rather than guessed.
inline const char* SamplerMethodName(SamplerMethod method)
{
  switch (method) {
    case SamplerMethod::DDIM: return "ddim";
    case SamplerMethod::EULER_X0: return "euler_x0";
  }
  return "unknown";
}

/// Frozen upper bound on the Euler step count.  It bounds the descriptor's `sampler.steps`, the
/// request payload (`steps + 1` levels) and the diagnostics arrays, so one fixed payload layout
/// holds every legal grid.
inline constexpr int kMaxFlowUpdates = 64;

/// Highest level a flow grid may name.  The frozen diffusion schedule has `kScheduleLevels`
/// (1001) alpha values indexed 0..1000, so a flow process tops out at level 1000.  This header is
/// the lower layer of the value types and includes no project header, so it states the bound
/// itself; the two are the same frozen level count.
inline constexpr int kMaxFlowLevel = 1000;

/// One flow sampling grid.  `levels[0..steps]` is the descending level ladder: `levels[0]` is the
/// process maximum, `levels[steps]` is zero, and update `i` runs from `levels[i]` to
/// `levels[i + 1]`.  Entries above `steps` are unused and zero.  `valid` is set only by
/// `BuildFlowGrid`.
struct FlowGrid
{
  int max_level{0};
  int steps{0};
  std::array<int, kMaxFlowUpdates + 1> levels{};
  bool valid{false};
};

/// Build and validate the frozen uniform flow grid, exactly mjlab `FlowGrid.uniform`:
/// `levels[i] = round_half_to_even(max_level * (steps - i) / steps)` for `i` in `0..steps`, with
/// the product and the division evaluated in double precision.  The rounding is half-to-even
/// (`std::nearbyint` under the default `FE_TONEAREST`), so `max_level = 1000, steps = 16` gives
/// 62 at the last non-zero level, never 63.  Refuses `steps < 1`, `steps > kMaxFlowUpdates`,
/// `max_level < 1`, `max_level > kMaxFlowLevel`, `max_level < steps` and a null output.
/// The built grid is strictly descending, distinct, starts at `max_level` and ends at zero.
///
/// The grid is reproducible from `(max_level, steps)` alone.  A declared grid must equal this
/// function's result exactly; a merely plausible ladder is not accepted.
inline bool BuildFlowGrid(int max_level, int steps, FlowGrid* grid, std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error) *error = text;
    return false;
  };
  if (!grid) return fail("flow grid output is null");
  if (steps < 1) return fail("flow steps must be a positive integer");
  if (steps > kMaxFlowUpdates)
    return fail("flow steps must be at most " + std::to_string(kMaxFlowUpdates));
  if (max_level < 1) return fail("the flow process max level must be at least 1");
  if (max_level > kMaxFlowLevel)
    return fail("the flow process max level must be at most " + std::to_string(kMaxFlowLevel));
  if (max_level < steps)
    return fail("the flow process max level must be at least the step count");
  FlowGrid built;
  built.max_level = max_level;
  built.steps = steps;
  const double scale = static_cast<double>(max_level);
  const double divisor = static_cast<double>(steps);
  for (int i = 0; i <= steps; ++i) {
    // Double-precision expression with half-to-even rounding, exactly mjlab
    // `FlowGrid.uniform`.  Integer division would truncate, and std::lround would round the
    // half case away from zero: 1000 / 16 = 62.5 must give 62, not 63.
    const double level = scale * static_cast<double>(steps - i) / divisor;
    built.levels[i] = static_cast<int>(std::nearbyint(level));
  }
  // The half-to-even rule and the level bounds make these properties hold for every accepted
  // pair.  They are checked rather than assumed: the builder is the one grid authority.
  if (built.levels[0] != max_level)
    return fail("the flow grid must start at the process max level");
  if (built.levels[steps] != 0)
    return fail("the flow grid must end at level zero");
  for (int i = 1; i <= steps; ++i) {
    if (built.levels[i] >= built.levels[i - 1])
      return fail("the flow grid must be strictly descending and distinct");
  }
  built.valid = true;
  *grid = built;
  return true;
}

}  // namespace x2::d5
