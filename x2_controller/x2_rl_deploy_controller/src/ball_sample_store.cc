// The accepted-sample store: validity, ordering, publisher epochs, retention and aging.
//
// ROS-free on purpose (see the header): no node, no clock, no logger, no topic.  The default
// latest-three rules are the ones the stereo provider carried in its own `Impl`, moved here
// unchanged so a second source cannot grow a second version of them.  The opt-in spaced selector
// is implemented here too, because it is the same retention and age problem, not a second source.

#include "x2_rl_deploy_controller/ball_sample_store.h"

#include <cmath>
#include <utility>

namespace x2::d5 {
namespace {

bool Fail(std::string* reason, const char* identifier)
{
  if (reason != nullptr) { *reason = identifier; }
  return false;
}

/// The ordering stamp of one sample, in nanoseconds.  The threshold
/// (`kEpochRestartBackwardJumpNs`) and the original comparison are stated in nanoseconds, so the
/// sample's microsecond field is widened here instead of restating the threshold in microseconds.
/// Consequence: two messages that differ only BELOW one microsecond widen to the same stamp and the
/// later one is refused as not newer.  The published estimators run at 19-180 Hz, so that cannot
/// happen in service, and the alternative would be a second stamp field in the contract that says
/// the same instant in a finer unit.
std::int64_t OrderingStampNs(const BallObservation& sample)
{
  return sample.capture_stamp_us * 1000LL;
}

/// Write one aged slot, enforcing the rule that a later (older) slot can never report a smaller age
/// than an earlier one.  `earlier_age_s` is the floor carried between slots.
void WriteAgedEntry(const BallObservation& source, std::int64_t now_ns, double* earlier_age_s,
                    AgedBallObservation* entry)
{
  entry->estimate           = source;
  const std::int64_t age_ns = now_ns - source.capture_stamp_us * 1000;
  // A normal sample is older than the read: report the real latency, whatever it is.  Only a stamp
  // that LEADS the read clock needs a rule, because a negative age is not a latency.  Inside the
  // skew allowance it is clock jitter on a shared domain and clamps to 0; beyond it the sample
  // cannot be aged at all, and it must NOT claim 0 - 0 means "measured this tick", which is the one
  // answer that would let a policy trust a sample it cannot place in time.
  double age_s = 0.0;
  if (age_ns >= 0) {
    age_s = static_cast<double>(age_ns) / 1e9;
  } else if (age_ns < -kFutureSkewAllowanceNs) {
    age_s = kUnageableSampleAgeS;
  }
  entry->age_s = age_s > *earlier_age_s ? age_s : *earlier_age_s;
  *earlier_age_s = entry->age_s;
}

}  // namespace

BallSampleStore::BallSampleStore(BallHistoryMode mode) : mode_(mode) {}

BallAcceptOutcome BallSampleStore::Accept(const BallObservation& candidate)
{
  const std::int64_t stamp_ns = OrderingStampNs(candidate);

  std::lock_guard<std::mutex> lock(mutex_);
  ++stats_.received;

  // Check one: a non-finite coordinate is not a measurement.  Nothing else about the value is
  // checked: no range limit, no plausibility window, no rate limit.
  if (!std::isfinite(candidate.point_m[0]) || !std::isfinite(candidate.point_m[1]) ||
      !std::isfinite(candidate.point_m[2])) {
    ++stats_.rejected_nonfinite;
    last_rejection_ = ball_observation_reason::kNonFinitePoint;
    return BallAcceptOutcome::kRejectedNonFinite;
  }
  // Check two: ordering.  A sample is refused when its capture stamp is not strictly newer than
  // the last accepted one, so an out-of-order replay of an older frame never replaces a newer one.
  // This is the ONLY ordering rule, and it measures the new sample against the PREVIOUS SAMPLE,
  // never against a clock.
  //
  // One exception, and it is bounded: a stamp that jumps BACKWARDS by more than
  // kEpochRestartBackwardJumpNs is a publisher restart whose clock began again below the previous
  // epoch, not a reorder.  Refusing it would refuse every later sample of the new epoch and hold
  // one position forever, so it is accepted and counted; a small backwards step stays a refused
  // out-of-order sample.  The counter records every restart, and the restart drops the retained
  // history: a sample of the old epoch is aged on the new epoch's clock.
  //
  // DELIBERATE DEVIATION from HardwareStateProvider, which refuses a sample past `max_age_us` on
  // two clocks: this store has NO age limit, and none must be added back.  The ball estimate is
  // not safety critical, and a source runs slower than the policy, so most ticks necessarily serve
  // the previous sample.  An old estimate is still the best estimate available, and training
  // (`ball_position_hold` in mjlab) fits the actor to exactly this reuse.
  BallAcceptOutcome outcome = BallAcceptOutcome::kAccepted;
  if (has_ordering_stamp_ && stamp_ns <= last_stamp_ns_) {
    if (stamp_ns >= last_stamp_ns_ - kEpochRestartBackwardJumpNs) {
      ++stats_.rejected_stamp_not_newer;
      last_rejection_ = ball_observation_reason::kStampNotNewer;
      return BallAcceptOutcome::kRejectedStampNotNewer;
    }
    ++stats_.accepted_epoch_restart;
    // A new epoch's stamps belong to a new clock domain, so no sample of the old epoch may survive
    // into either selector's retention: a retained old sample would be aged against a clock it was
    // never stamped in, and could look fresher than the new epoch's first sample.  Drop both
    // histories instead; the first sample of the new epoch below is the whole of both.
    history_count_ = 0;
    history_       = {};
    retained_count_       = 0;
    retained_             = {};
    stream_epoch_pending_ = false;
    outcome        = BallAcceptOutcome::kAcceptedNewEpoch;
  }

  BallObservation accepted = candidate;
  accepted.sample_seq      = ++next_sample_seq_;
  sample_                  = accepted;
  if (mode_ == BallHistoryMode::kSpaced) {
    // A frame-id counter restart is not a capture-stamp epoch: the held latest sample stays for
    // hold/readiness, but the next accepted sample starts the spaced ring alone so no slot pairs a
    // pre-restart sample with the new stream.  This branch is reached only in the opt-in mode.
    if (stream_epoch_pending_) {
      retained_count_       = 0;
      retained_             = {};
      stream_epoch_pending_ = false;
    }
    for (int slot = kBallRetainedSampleCapacity - 1; slot > 0; --slot) {
      retained_[static_cast<std::size_t>(slot)] =
          retained_[static_cast<std::size_t>(slot - 1)];
    }
    retained_[0] = sample_;
    if (retained_count_ < kBallRetainedSampleCapacity) { ++retained_count_; }
  } else {
    // Keep the accepted sample for the history term: shift the older ones down, so entry 0 is
    // always the freshest and the ages increase with the entry index.
    for (int slot = kBallHistoryDepth - 1; slot > 0; --slot) {
      history_[static_cast<std::size_t>(slot)] = history_[static_cast<std::size_t>(slot - 1)];
    }
    history_[0] = sample_;
    if (history_count_ < kBallHistoryDepth) { ++history_count_; }
  }
  last_stamp_ns_                = stamp_ns;
  has_ordering_stamp_           = true;
  has_value_                    = true;
  ++stats_.accepted;
  stats_.last_capture_stamp_us  = sample_.capture_stamp_us;
  stats_.last_accept_arrival_us = sample_.arrival_us;
  return outcome;
}

bool BallSampleStore::HasValue() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return has_value_;
}

void BallSampleStore::ResetHistory()
{
  std::lock_guard<std::mutex> lock(mutex_);
  // `last_stamp_ns_` and `has_ordering_stamp_` are DELIBERATELY kept: they are the ordering state,
  // and only the samples go, together with the readiness flag, so `HasValue()` honestly reports
  // that this episode has no estimate yet.  The ordering RULE therefore survives the reset as
  // well: a message older than the newest stamp ever accepted is still refused, so an in-flight
  // sample from before the engage cannot open the run with a position the operator could see
  // seconds ago - which is the whole reason this reset exists.
  //
  // WHY THE REFUSAL IS SAFE.  It cannot block an engagement: a consumer samples its readiness
  // signal BEFORE it calls this, so the reset does not re-gate the episode, and one refused message
  // is followed by the next one 5-50 ms later (19 Hz stereo, ~115 Hz motion capture).  The
  // observation term already reads zeros for "the tick or two" until an estimate of this episode
  // arrives, so one more zero tick is the behaviour it documents, not a stall.
  history_count_ = 0;
  history_       = {};
  retained_count_       = 0;
  retained_             = {};
  stream_epoch_pending_ = false;
  has_value_     = false;
}

void BallSampleStore::NoteStreamEpoch()
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (mode_ != BallHistoryMode::kSpaced) { return; }
  stream_epoch_pending_ = true;
  if (!has_value_) {
    retained_count_ = 0;
    retained_       = {};
    return;
  }
  // Keep the held newest sample for hold/readiness, but no older sample may survive into the new
  // stream.  The next accepted sample then clears this one too (the pending flag above).
  retained_       = {};
  retained_[0]    = sample_;
  retained_count_ = 1;
}

bool BallSampleStore::Latest(BallObservation* out, std::string* reason) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!has_value_) {
    // Counted per read, not per message: this is how often a consumer asked and had nothing, which
    // is the number that matters before the first estimate arrives.  The reason is the identifier
    // of the last refused message when there was one, so an operator can tell a silent publisher
    // from one that keeps sending unusable samples.
    ++stats_.reads_without_value;
    return Fail(reason, last_rejection_.c_str());
  }
  if (out != nullptr) { *out = sample_; }
  return true;
}

bool BallSampleStore::History(BallObservationHistory* out, std::int64_t now_ros_us,
                              std::string* reason) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!has_value_) {
    // Counted like a refusing Latest(): one count per read that had nothing to return.  The ages
    // are only computed below, because a store with no sample has no age to measure.
    ++stats_.reads_without_value;
    return Fail(reason, last_rejection_.c_str());
  }
  // The age is the sample's capture-to-read latency: "read time minus that sample's capture stamp",
  // in the clock domain the source stamped in.  It is measured here, at the read, so a sample no
  // newer message has replaced keeps growing older; nothing about it is ever reset to 0.  Two rules
  // keep a slot from claiming a freshness it does not have:
  //
  //   * a stamp AHEAD of this clock has no latency yet.  A lead of at most `kFutureSkewAllowanceNs`
  //     is clock skew and reports 0; a larger lead cannot be aged on this clock and reports
  //     `kUnageableSampleAgeS`, a large finite stale age.
  //   * the history is newest first, so a later slot's age must never be smaller than an earlier
  //     one's (a slot whose own latency is 0 may not outrank the older slot behind it).  The
  //     monotone floor below enforces it.
  const std::int64_t now_ns = now_ros_us * 1000;
  if (out != nullptr) {
    BallObservationHistory history;
    double                 earlier_age_s = 0.0;
    if (mode_ == BallHistoryMode::kSpaced) {
      // Slot 0 is the held latest sample itself, not a re-selected ring copy.  The two later slots
      // search the ring NEWEST FIRST for the first sample at or before each target.  `<=` is the
      // exact-threshold rule: a sample exactly 60 ms old is the 60 ms slot.  The initial candidate
      // is the oldest retained sample, which is also the fallback when no sample reaches a target
      // (warmup, or a stream gap).
      const BallObservation* selected[kBallHistoryDepth] = {&sample_, &sample_, &sample_};
      const BallObservation* oldest = retained_count_ > 0
                                          ? &retained_[static_cast<std::size_t>(retained_count_ - 1)]
                                          : &sample_;
      for (int slot = 1; slot < kBallHistoryDepth; ++slot) {
        selected[slot]    = oldest;
        const std::int64_t target =
            sample_.capture_stamp_us - static_cast<std::int64_t>(slot) * kSpacedBallHistoryStepUs;
        for (int entry = 0; entry < retained_count_; ++entry) {
          if (retained_[static_cast<std::size_t>(entry)].capture_stamp_us <= target) {
            selected[slot] = &retained_[static_cast<std::size_t>(entry)];
            break;
          }
        }
      }
      history.count = kBallHistoryDepth;
      for (int slot = 0; slot < kBallHistoryDepth; ++slot) {
        WriteAgedEntry(*selected[slot], now_ns, &earlier_age_s,
                       &history.entries[static_cast<std::size_t>(slot)]);
      }
    } else {
      history.count = history_count_;
      for (int slot = 0; slot < history_count_; ++slot) {
        WriteAgedEntry(history_[static_cast<std::size_t>(slot)], now_ns, &earlier_age_s,
                       &history.entries[static_cast<std::size_t>(slot)]);
      }
    }
    *out = std::move(history);
  }
  return true;
}

BallStoreStats BallSampleStore::stats() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return stats_;
}

void BallSampleStore::NoteRejection(const char* reason)
{
  if (reason == nullptr) { return; }
  std::lock_guard<std::mutex> lock(mutex_);
  last_rejection_ = reason;
}

}  // namespace x2::d5
