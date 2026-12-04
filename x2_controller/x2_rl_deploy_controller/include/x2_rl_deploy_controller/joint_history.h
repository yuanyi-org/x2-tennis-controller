#pragma once

// Measured-joint ring buffer: the joint angles as they were at a past instant.
//
// The tennis ball terms are expressed relative to the measured joint angles.  A ball sample
// carries the CAMERA CAPTURE time, not the time it is read, so converting it with the joints of
// the tick that reads it rotates the point through a pose the robot no longer holds.  The
// measured cost of that mismatch is 20 mm p50, 69 mm p95 and 154 mm max of ball-position error
// at a capture-to-use p50 of 101 ms.  This ring keeps the last `kCapacity` measured joint
// vectors, each with the time it describes, and `At()` returns the vector at a requested time:
// an exact entry, or a linear interpolation between the two entries that bracket it.
//
// TIMESTAMP DOMAIN.  An entry stamp is on the ROS clock, so it compares directly with
// `x2::d5::BallObservation::capture_stamp_us`.  The stamp is "the time the joint values
// describe", NOT the time they were read: the runtime subtracts the worst joint receipt age of
// the board copy it feeds, so a 50 Hz tick whose joints are 3 ms old is placed 3 ms back.
//
// SINGLE-THREAD DATA PATH.  `Push()` and `At()` are called from one thread only (the 50 Hz
// inference loop) and the class has no mutex.  The counters, the fill level and the entry stamps
// are atomics so the 1 Hz evidence recorder on the other thread can read them without a lock.
//
// Pure logic: no ROS, no Eigen, no heap allocation.  The joint count and its order come from the
// generated model table, so the ring is keyed by the canonical model joint order.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "x2_rl_deploy_controller/x2_body_table_generated.h"

namespace x2
{

class JointHistory
{
 public:
  /// Ring depth.  At the 50 Hz inference rate this spans 1.28 s, which covers the measured
  /// capture-to-use latency and the 0.2-0.74 s sample ages the tennis training models.
  static constexpr std::size_t kCapacity = 64;

  /// The widest two-entry bracket that is still interpolated.  60 ms is three 50 Hz ticks: a
  /// longer bracket means the joint stream stalled, and interpolating across the stall would
  /// invent a motion that was never measured.  Such a bracket is reported as `kGap`.
  static constexpr std::int64_t kMaxInterpolationSpanUs = 60000;

  /// Number of measured hinges, in the generated table's canonical order.  The same table
  /// declares it; this alias keeps the ring independent of the Eigen-bearing kinematics header.
  static constexpr std::size_t kJointCount =
      static_cast<std::size_t>(kinematics::table::kJointCount);

  /// One measured joint vector and the instant it describes.
  struct Entry
  {
    std::int64_t stamp_us{0};
    std::array<float, kJointCount> position{};
  };

  /// How `At()` answered.  `kExact` and `kInterpolated` return a value; `kFuture` also returns a
  /// value (the newest entry's) because a sample ahead of the newest entry is clock skew, and the
  /// newest measurement is the closest one the ring has.  `kTooOld`, `kGap` and `kEmpty` return
  /// false and leave the output untouched.
  enum class Match
  {
    kEmpty,
    kExact,
    kInterpolated,
    kTooOld,
    kGap,
    kFuture,
  };

  /// Diagnostic counters, read by the evidence recorder.  Every `At()` outcome is counted; the
  /// feed-side counters (`unstamped_pushes`, `skipped_pushes`) belong to the runtime's board read.
  struct Counters
  {
    std::uint64_t pushes{0};
    std::uint64_t rejected{0};
    std::uint64_t exact_hits{0};
    std::uint64_t interpolated_hits{0};
    std::uint64_t too_old{0};
    std::uint64_t gaps{0};
    std::uint64_t future{0};
    std::uint64_t unstamped_pushes{0};
    std::uint64_t skipped_pushes{0};
  };

  /// Append one measured joint vector.  A stamp that is not strictly newer than the newest entry
  /// is refused and counted; the ring never reorders and never replaces a newer entry with an
  /// older one.
  void Push(std::int64_t stamp_us, const std::array<float, kJointCount>& position);

  /// The joint vector at `stamp_us`.  On `kExact` or `kInterpolated` `*out` is the requested
  /// vector; on `kFuture` it is the newest entry's vector.  On `kTooOld`, `kGap` and `kEmpty`
  /// the function returns false and leaves `*out` untouched.  `how` may be null.
  bool At(std::int64_t stamp_us, std::array<float, kJointCount>* out, Match* how) const;

  /// Feed-side evidence: one board copy had a joint with no usable receipt time and was stamped
  /// with the plain read time, or had a listed joint missing so nothing was pushed.
  void NoteUnstampedPush() { counters_.unstamped_pushes.fetch_add(1, std::memory_order_relaxed); }
  void NoteSkippedPush() { counters_.skipped_pushes.fetch_add(1, std::memory_order_relaxed); }

  std::size_t size() const noexcept { return size_.load(std::memory_order_relaxed); }
  /// Newest entry stamp, or 0 when the ring is empty.
  std::int64_t newest_stamp_us() const noexcept
  {
    return size() == 0 ? 0 : newest_stamp_us_.load(std::memory_order_relaxed);
  }
  /// Oldest retained entry stamp, or 0 when the ring is empty.
  std::int64_t oldest_stamp_us() const noexcept
  {
    return size() == 0 ? 0 : oldest_stamp_us_.load(std::memory_order_relaxed);
  }
  /// Newest minus oldest entry stamp, or 0 when the ring is empty.
  std::int64_t span_us() const noexcept
  {
    return size() < 2 ? 0 : newest_stamp_us() - oldest_stamp_us();
  }
  Counters counters() const noexcept;

 private:
  struct AtomicCounters
  {
    std::atomic<std::uint64_t> pushes{0};
    std::atomic<std::uint64_t> rejected{0};
    std::atomic<std::uint64_t> exact_hits{0};
    std::atomic<std::uint64_t> interpolated_hits{0};
    std::atomic<std::uint64_t> too_old{0};
    std::atomic<std::uint64_t> gaps{0};
    std::atomic<std::uint64_t> future{0};
    std::atomic<std::uint64_t> unstamped_pushes{0};
    std::atomic<std::uint64_t> skipped_pushes{0};
  };

  std::array<Entry, kCapacity> entries_{};
  /// Index of the newest entry; only meaningful while `size_` is nonzero.
  std::size_t newest_index_{0};
  std::atomic<std::size_t> size_{0};
  std::atomic<std::int64_t> newest_stamp_us_{0};
  std::atomic<std::int64_t> oldest_stamp_us_{0};
  /// Incremented by `Push()`/`At()` from the feeding thread; relaxed atomics for the evidence
  /// reader on the other thread.
  mutable AtomicCounters counters_{};
};

/// How one ball sample's joint angles were taken for its capture-time conversion.  Recorded in the
/// evidence, not only in the counters: a persistent `kFuture` (clock skew) or a persistent
/// `kFallback` disables the fix, and both must be visible in the log.
enum class BallJointMatch
{
  kNone,
  kExact,
  kInterpolated,
  kFuture,
  kFallback,
};

/// Capture-time conversion evidence for the ball terms.  The inference thread writes it; the
/// control thread's 1 Hz ball_observation line reads it, so every field is atomic.
struct BallJointMatchEvidence
{
  std::atomic<BallJointMatch> last{BallJointMatch::kNone};
  std::atomic<long long>      capture_age_us{-1};
  std::atomic<std::uint64_t>  fallback{0};
  std::atomic<std::uint64_t>  future{0};
};

}  // namespace x2
