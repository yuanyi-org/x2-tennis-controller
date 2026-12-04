#pragma once

// The accepted-sample store: the ordering, epoch, retention and aging rules of a ball estimate, in
// one ROS-free unit that every ball source hands its sample to.
//
// The rules are the hard-won part, so they exist once.  Two sources that each kept their own copy
// would eventually disagree about a backwards stamp, a publisher restart or an unageable future
// stamp, and the disagreement would be invisible until an actor consumed the wrong position.  What
// this unit deliberately does NOT do:
//
//   * it owns no node, no subscription, no logger and no clock.  Ordering and aging are arithmetic
//     on the stamps it is given, so its tests run without ROS at all, and a source that wants a
//     console line gets `BallAcceptOutcome::kAcceptedNewEpoch` back and decides how to log it.  A
//     logger here would put one source's topic name and wording in the shared unit.
//   * it applies no age limit, no timeout and no plausibility window on the estimate.  The
//     contract in `ball_observation_provider.h` explains why, and it holds for every source: the
//     newest estimate is reused until a newer one arrives, and an absent message is the only "no
//     estimate" signal.
//   * it does not know which source it serves.  The caller sets `BallObservation::frame`, and the
//     store copies it through unchanged; a frame the consumer cannot honour is the consumer's
//     refusal, never a silent substitution here.
//
// The single mutex below is the only lock: a subscription callback writes from one thread while the
// 50 Hz reader reads from another, and both go through the same store.

#include <array>
#include <cstdint>
#include <mutex>
#include <string>

#include "x2_rl_deploy_controller/ball_history.h"
#include "x2_rl_deploy_controller/ball_observation_provider.h"

namespace x2::d5 {

/// What `BallSampleStore::Accept` did with one candidate sample.
enum class BallAcceptOutcome
{
  kAccepted,               ///< stored as the newest estimate
  kAcceptedNewEpoch,       ///< stored, and the retained history was dropped: a publisher restart
  kRejectedNonFinite,      ///< refused: a point value was not finite
  kRejectedStampNotNewer,  ///< refused: the stamp is not strictly newer than the last accepted one
};

/// The accepted-sample logic the stereo provider used to keep in its own `Impl`, extracted so both
/// sources share it.  The default constructor keeps the shipped latest-three behaviour unchanged;
/// its own tests and the provider's are the gate.  A source opts into `BallHistoryMode::kSpaced`
/// explicitly, and only the motion-capture replay profiles do.
class BallSampleStore
{
 public:
  /// The default is the shipped selector, so every existing caller and profile is unchanged.
  explicit BallSampleStore(BallHistoryMode mode = BallHistoryMode::kLatestThree);

  /// Validate and store one candidate, or refuse it and count the refusal.
  ///
  /// A refusal never changes the stored estimate: an accepted sample is newer evidence than the
  /// refusal that follows it, and this store has no age limit that could drop a value.  The
  /// candidate's `sample_seq` is assigned here, on accept only, so a source cannot supply a
  /// sequence number and two reads of one estimate stay distinguishable from two estimates.
  BallAcceptOutcome Accept(const BallObservation& candidate);

  /// True once one sample has been accepted and forever after, until `ResetHistory`.
  bool HasValue() const;

  /// The newest accepted sample, or false with a stable reason identifier.  While no sample has
  /// ever been accepted the reason identifies the last refused message, or `kNoEstimate` when none
  /// arrived at all.
  bool Latest(BallObservation* out, std::string* reason) const;

  /// The retained samples, newest first, each entry aged at THIS read against `now_ros_us`, which
  /// the caller takes from the clock domain its source stamps in.  The ages belong to the read and
  /// are never stored, so a sample no newer message has replaced keeps a growing age.
  ///
  /// `kLatestThree` returns the three most recently accepted samples, exactly as before.
  /// `kSpaced` returns latest, latest at or before -60 ms, and latest at or before -120 ms, all
  /// measured on capture stamps.  When no retained sample reaches a target it repeats the oldest
  /// retained sample; at a gap both spaced slots may repeat one sample.  The spaced history fills
  /// all three slots once a value exists, so the adapter's padding rule has nothing to add.
  bool History(BallObservationHistory* out, std::int64_t now_ros_us, std::string* reason) const;

  /// Forget every retained sample and go back to "no estimate", keeping the ordering state.  The
  /// samples and `HasValue()` go; the last accepted stamp and the flag that says one exists stay,
  /// so a message older than the newest stamp ever accepted is refused after a reset exactly as it
  /// would be before it, and the first sample of the next episode is the first one IN ORDER rather
  /// than the first one to arrive.  That refusal cannot block an engagement: a consumer samples its
  /// readiness signal before it calls this, and the next message is 5-50 ms away.
  void ResetHistory();

  /// Record a stream-epoch boundary that is NOT a capture-stamp epoch: a motion-capture `frame_id`
  /// counter restart.  In `kSpaced` mode the retained ring is cut to the held newest sample now,
  /// and the next accepted sample starts the ring alone, so a spaced slot can never pair a sample
  /// with a stream that ended before the restart.  The held sample and `HasValue()` stay, so
  /// readiness and hold semantics do not change.  In `kLatestThree` mode this is a no-op: the
  /// shipped selector keeps its existing behaviour across a frame-id restart.
  void NoteStreamEpoch();

  BallStoreStats stats() const;

  /// Record that the CALLER refused a candidate before it reached `Accept`, so a read reason names
  /// that refusal instead of `kNoEstimate`.  Recorded, NOT counted: the counter block accounts for
  /// the samples this store ran on, and this one never did (a mocap payload a decoder could not use
  /// is counted by its source).  `reason` is copied and defaults to no record when it is null.
  void NoteRejection(const char* reason);

 private:
  mutable std::mutex mutex_;  // the ONLY lock: the subscription callback and the 50 Hz reader are
                              // different threads, and the store is shared between them
  const BallHistoryMode mode_;
  bool           has_value_{false};
  BallObservation sample_;
  /// The last accepted samples for `kLatestThree`, NEWEST FIRST: `history_[0]` is the newest, and
  /// `history_count_` says how many slots hold a distinct sample (1..kBallHistoryDepth).
  std::array<BallObservation, kBallHistoryDepth> history_{};
  int            history_count_{0};
  /// The bounded ring `kSpaced` searches, NEWEST FIRST like `history_`.  It is maintained only in
  /// that mode, so the shipped path copies exactly what it copied before.
  std::array<BallObservation, kBallRetainedSampleCapacity> retained_{};
  int            retained_count_{0};
  /// True after `NoteStreamEpoch`: the next accepted sample drops the ring before it is inserted,
  /// so the held pre-restart sample cannot become a spaced slot behind the new stream's sample.
  bool           stream_epoch_pending_{false};
  /// Capture stamp of the last accepted sample, in nanoseconds, the unit the epoch threshold is
  /// stated in.  Kept across `ResetHistory` because it orders messages, not samples.
  std::int64_t   last_stamp_ns_{0};
  /// True once one sample has been accepted, and never cleared - not even by `ResetHistory`.  It
  /// gates the ordering comparison, while `has_value_` gates the reads: a reset ends the episode,
  /// not the ordering state, so `last_stamp_ns_` stays comparable against the next message.
  bool           has_ordering_stamp_{false};
  std::uint64_t  next_sample_seq_{0};
  /// Mutable because a refusing read is counted: `Latest()` and `History()` are const and still
  /// record that a consumer asked and had nothing.
  mutable BallStoreStats stats_;
  /// Identifier of the most recent refused sample, or `kNoEstimate` while none has arrived.  A read
  /// reports it only while no sample has been accepted.  Copied, not pointed at: `NoteRejection`
  /// takes the caller's `const char*`, and a caller's reason string may be a local one.
  std::string    last_rejection_{ball_observation_reason::kNoEstimate};
};

}  // namespace x2::d5
