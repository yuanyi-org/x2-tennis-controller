#pragma once

// How the three `ball_hist_pelvis` slots are selected from the accepted samples.
//
// The default is the shipped behaviour and is unchanged: the three most recently ACCEPTED samples,
// newest first, exactly as `BallSampleStore` has always kept them.  The spaced mode is an opt-in
// simulation A/B: slot 0 is the same latest sample, while slots 1 and 2 are the newest retained
// samples at or before the latest sample's own capture stamp minus 60 ms and 120 ms.  It exists to
// compare one controller-side difference without moving the publisher, the physical configuration,
// the action layout or the observation layout.
//
// The spacing is fixed.  It is not a tunable framework: a second spacing would be a new mode with
// its own evidence, not another config number whose meaning drifts between runs.
//
// The selector never interpolates and never invents a timestamp.  A slot carries a real accepted
// sample, with that sample's true capture stamp, age and frame.  When no retained sample is old
// enough it repeats the oldest one; when a stream gap leaves no sample near a target it repeats
// that older one as well.  Repetition is visible from the sample sequence numbers and the equal
// ages, and is deliberately not hidden by a synthetic value.

#include <cstdint>

namespace x2::d5 {

/// The bounded retention a spaced selection searches.  Roughly one second at the measured 63-115
/// Hz motion-capture delivery rate, which is far more than the 120 ms span the selector reads.
inline constexpr int kBallRetainedSampleCapacity = 64;

/// The two spaced targets, in microseconds from the latest accepted sample's capture stamp.  Slot
/// `n` targets `latest - n * kSpacedBallHistoryStepUs`; slot 0 is the latest sample itself.
inline constexpr std::int64_t kSpacedBallHistoryStepUs = 60000;

enum class BallHistoryMode
{
  /// The shipped selector: the three most recently accepted samples, newest first.
  kLatestThree = 0,
  /// The opt-in simulation selector: latest, latest <= -60 ms, latest <= -120 ms.
  kSpaced = 1,
};

}  // namespace x2::d5
