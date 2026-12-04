#pragma once

// Shared monotonic-time alias of the controller.
//
// The header keeps its historical name so the files that include it by name do not move.  The
// removed plan lanes carried the rest of the D5 value types; the one symbol the kept code still
// reads from here is the monotonic microsecond clock domain the ball providers stamp arrival
// times in.  `policy_runner.h` owns the policy-runner aliases and is not replaced by this file.

#include <cstdint>

namespace x2::d5
{

using MonotonicTimeUs = std::int64_t;

}  // namespace x2::d5
