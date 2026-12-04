// The measured-joint ring buffer: append one joint vector, and answer with the vector at a past
// instant.  See joint_history.h for the contract, the clock domain and the threading rule.
//
// This file is pure logic: no ROS, no Eigen, no allocation.  The search is a bounded walk over at
// most `kCapacity` entries, and the interpolation is one pass over the 31 joint values.

#include "x2_rl_deploy_controller/joint_history.h"

namespace x2
{

void JointHistory::Push(std::int64_t stamp_us, const std::array<float, kJointCount>& position)
{
  counters_.pushes.fetch_add(1, std::memory_order_relaxed);
  const std::size_t size = size_.load(std::memory_order_relaxed);
  if (size > 0 && stamp_us <= newest_stamp_us_.load(std::memory_order_relaxed)) {
    // Out-of-order replay: keep the newer entry.  Rejecting (rather than replacing) is what makes
    // the entry stamps monotonic, which `At()` relies on to bracket a lookup with one walk.
    counters_.rejected.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  if (size == 0) {
    newest_index_ = 0;
    oldest_stamp_us_.store(stamp_us, std::memory_order_relaxed);
  } else {
    newest_index_ = (newest_index_ + 1) % kCapacity;
    if (size == kCapacity) {
      // The write below overwrites the oldest entry.  The oldest RETAINED entry is the one after
      // the new newest in ring order, and its stamp is still in the slot we have not touched yet.
      oldest_stamp_us_.store(entries_[(newest_index_ + 1) % kCapacity].stamp_us,
                             std::memory_order_relaxed);
    }
  }
  entries_[newest_index_].stamp_us = stamp_us;
  entries_[newest_index_].position = position;
  newest_stamp_us_.store(stamp_us, std::memory_order_relaxed);
  if (size < kCapacity) size_.store(size + 1, std::memory_order_relaxed);
}

bool JointHistory::At(std::int64_t stamp_us, std::array<float, kJointCount>* out, Match* how) const
{
  const auto report = [how](Match match) {
    if (how != nullptr) *how = match;
  };
  const std::size_t size = size_.load(std::memory_order_relaxed);
  if (size == 0) {
    report(Match::kEmpty);
    return false;
  }
  if (stamp_us > newest_stamp_us_.load(std::memory_order_relaxed)) {
    // A stamp ahead of every entry is clock skew, not a measurement this ring can bracket.  Bound
    // the lead by the same 60 ms the interpolation uses: a stalled joint stream makes the entry
    // stamps stop advancing, so without this bound every later ball sample would resolve as a hit
    // on a pose from before the stall.  Beyond the bound the caller falls back to this tick's
    // joints, which is the pre-ring behaviour, and the lookup is counted as a gap.
    if (stamp_us - newest_stamp_us_.load(std::memory_order_relaxed) > kMaxInterpolationSpanUs) {
      counters_.gaps.fetch_add(1, std::memory_order_relaxed);
      report(Match::kGap);
      return false;
    }
    // The newest vector is the closest value available; the caller sees kFuture and counts it, so
    // a persistent skew cannot hide behind a generic fallback.
    *out = entries_[newest_index_].position;
    counters_.future.fetch_add(1, std::memory_order_relaxed);
    report(Match::kFuture);
    return true;
  }

  // Walk from newest to oldest.  The stamps are strictly increasing in that direction, so the
  // first entry older than the request, together with the entry just newer, is the only bracket.
  std::size_t index = newest_index_;
  for (std::size_t i = 0; i < size; ++i) {
    const Entry& older = entries_[index];
    if (older.stamp_us == stamp_us) {
      *out = older.position;
      counters_.exact_hits.fetch_add(1, std::memory_order_relaxed);
      report(Match::kExact);
      return true;
    }
    if (older.stamp_us < stamp_us) {
      // i > 0: the request is below the newest entry (handled above), so a newer slot exists.
      const Entry& newer = entries_[(index + 1) % kCapacity];
      const std::int64_t span_us = newer.stamp_us - older.stamp_us;
      if (span_us > kMaxInterpolationSpanUs) {
        counters_.gaps.fetch_add(1, std::memory_order_relaxed);
        report(Match::kGap);
        return false;
      }
      const double alpha = static_cast<double>(stamp_us - older.stamp_us) /
                           static_cast<double>(span_us);
      for (std::size_t joint = 0; joint < kJointCount; ++joint) {
        (*out)[joint] = static_cast<float>(
            static_cast<double>(older.position[joint]) +
            alpha * (static_cast<double>(newer.position[joint]) -
                     static_cast<double>(older.position[joint])));
      }
      counters_.interpolated_hits.fetch_add(1, std::memory_order_relaxed);
      report(Match::kInterpolated);
      return true;
    }
    index = (index + kCapacity - 1) % kCapacity;
  }
  counters_.too_old.fetch_add(1, std::memory_order_relaxed);
  report(Match::kTooOld);
  return false;
}

JointHistory::Counters JointHistory::counters() const noexcept
{
  Counters snapshot;
  snapshot.pushes = counters_.pushes.load(std::memory_order_relaxed);
  snapshot.rejected = counters_.rejected.load(std::memory_order_relaxed);
  snapshot.exact_hits = counters_.exact_hits.load(std::memory_order_relaxed);
  snapshot.interpolated_hits = counters_.interpolated_hits.load(std::memory_order_relaxed);
  snapshot.too_old = counters_.too_old.load(std::memory_order_relaxed);
  snapshot.gaps = counters_.gaps.load(std::memory_order_relaxed);
  snapshot.future = counters_.future.load(std::memory_order_relaxed);
  snapshot.unstamped_pushes = counters_.unstamped_pushes.load(std::memory_order_relaxed);
  snapshot.skipped_pushes = counters_.skipped_pushes.load(std::memory_order_relaxed);
  return snapshot;
}

}  // namespace x2
