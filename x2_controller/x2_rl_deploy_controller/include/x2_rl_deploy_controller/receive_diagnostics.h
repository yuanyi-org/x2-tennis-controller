#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace x2_rl_deploy_controller
{

/// The fixed receive topics of the hardware HAL sensor path.  `kCount` is the array size and
/// is never a valid topic.  Fixed order means fixed storage: the set cannot grow at runtime.
enum class ReceiveTopic : std::uint8_t
{
  kJointArm = 0,
  kJointHead = 1,
  kJointLeg = 2,
  kJointWaist = 3,
  kTorsoImu = 4,
  kChestImu = 5,
  kJoy = 6,
  kCount = 7,
};

inline constexpr std::size_t kReceiveTopicCount = static_cast<std::size_t>(ReceiveTopic::kCount);

inline std::size_t ReceiveTopicIndex(ReceiveTopic topic) { return static_cast<std::size_t>(topic); }

/// Stable short name of a topic for log lines.  Never null.
const char *ReceiveTopicName(ReceiveTopic topic);

/// State of the last completed sample's header stamp, relative to the source clock.
/// `kNoSample`: no completed sample yet.  `kMissing`: the last sample had no usable header
/// stamp (zero or absent).  `kOk`: a usable stamp exists and its source-domain age is known.
/// `kFuture`: the stamp is ahead of the supplied source clock.  `kUnknown`: a usable stamp
/// exists but `Capture` was called without a source-domain clock, so no age is derived.
enum class SourceStampState : std::uint8_t
{
  kNoSample = 0,
  kMissing = 1,
  kOk = 2,
  kFuture = 3,
  kUnknown = 4,
};

/// Entry token returned by OnCallbackEntry and passed back to the lock and commit calls.
/// It carries only the monotonic entry time and the topic, so no allocation is needed.
struct CallbackTicket
{
  ReceiveTopic topic{ReceiveTopic::kJointArm};
  long long     entry_mono_us{-1};
};

/// Per-topic diagnostic values in a ReceiveSnapshot.  All times are microseconds.  A value of
/// -1 means "not available": no sample yet, or the value cannot be derived in its own domain.
/// The two derived ages, `receipt_age_us` and `entry_age_us`, never return a negative value
/// other than -1.  A derived age of 0 is a SATURATED age: the caller's snapshot clock is not
/// newer than the recorded completion (or entry), because a commit or entry landed between the
/// caller's clock sample and the helper lock.  A saturated 0 is an available value, not the
/// -1 sentinel; the real event time stays in `last_completion_mono_us` / `last_entry_mono_us`.
struct TopicDiagnostics
{
  long long        callback_count{0};       ///< cumulative OnCallbackEntry calls
  long long        completion_count{0};     ///< cumulative OnUpdateCommitted calls
  long long        in_flight{0};            ///< callback_count - completion_count (>0 = a callback is inside)
  long long        last_entry_mono_us{-1};  ///< monotonic time of the last callback entry
  long long        entry_age_us{-1};        ///< now_mono_us - last_entry_mono_us (monotonic domain, saturated at 0)
  long long        last_completion_mono_us{-1};  ///< monotonic time of the last committed sample
  long long        receipt_age_us{-1};      ///< now_mono_us - last_completion_mono_us (monotonic domain, saturated at 0)
  long long        last_callback_gap_us{-1};     ///< last entry - previous entry (monotonic domain)
  long long        max_callback_gap_us{-1};      ///< largest observed entry gap
  long long        last_lock_wait_us{-1};        ///< lock acquired - entry (monotonic domain)
  long long        max_lock_wait_us{-1};         ///< largest observed lock wait
  long long        last_callback_duration_us{-1};  ///< commit - entry (monotonic domain, includes lock wait)
  long long        max_callback_duration_us{-1};   ///< largest observed callback duration
  SourceStampState stamp_state{SourceStampState::kNoSample};
  long long        last_source_stamp_us{-1};  ///< header stamp of the last valid sample (source domain)
  long long        source_stamp_delta_us{-1}; ///< last valid stamp - previous valid stamp (source domain)
  long long        source_stamp_age_us{-1};   ///< source_now_us - last valid stamp (source domain, kOk only)
};

/// Coherent copy of every topic's diagnostics at one instant.
struct ReceiveSnapshot
{
  long long now_mono_us{-1};   ///< monotonic clock used for receipt ages (-1 = not supplied)
  long long source_now_us{-1}; ///< source-domain clock used for header ages (-1 = not supplied)
  std::array<TopicDiagnostics, kReceiveTopicCount> topics{};
};

/**
 * @brief Bounded receive-path diagnostics for the hardware HAL sensor callbacks.
 *
 * Purpose.  The safety watchdog knows when a sensor value is stale, but it cannot say
 * whether the callback ran and stalled, or never ran.  This helper records that evidence
 * per receive topic: callback entries, completed updates, callback gaps, callback duration,
 * sensor-lock wait, and the header stamp of the last completed sample.
 *
 * Ordering contract.  The runtime places three calls in every subscription callback:
 *   1. OnCallbackEntry(...)        BEFORE taking the sensor mutex.
 *   2. OnLockAcquired(...)         immediately AFTER the sensor mutex is acquired.
 *   3. OnUpdateCommitted(...)      AFTER the sensor data is written to shared state.
 * Step 1 only records that the callback started.  It never marks safety freshness, never
 * touches the safety watchdog, and never changes shared sensor data.  Only the runtime call
 * that commits the sample feeds the watchdog.
 *
 * Clock domains.  Two independent domains are carried and never mixed:
 *   - Monotonic domain: `*_mono_us` values come from the runtime's steady clock (the same
 *     clock as `HardwareRuntime::NowUs`).  Gaps, durations, lock waits, receipt ages and entry
 *     ages are differences inside this domain only.
 *   - Source (header) domain: `source_stamp_us` and `source_now_us` come from the publisher's
 *     header clock (the same clock as `HardwareRuntime::UsOfStamp`).  A source-header age is
 *     computed only as `source_now_us - source_stamp_us` inside that domain.  The helper never
 *     subtracts a header stamp from a monotonic value, so a missing header, an unknown source
 *     clock, or an ahead-of-clock (future) header can never become a plausible valid age:
 *     such a topic reports `source_stamp_age_us == -1` and a non-`kOk` `stamp_state`.
 *
 * Threading.  Callers are the ROS executor thread (subscription callbacks).  Readers are the
 * control loop and the keyboard thread (1 Hz snapshot, and a snapshot on latch).  Every read
 * and write of the topic state takes one non-recursive mutex and copies fixed arrays, so a
 * snapshot is coherent and can run while a callback is blocked inside the sensor mutex.  An
 * in-flight callback is visible as `in_flight > 0` with `last_completion_mono_us` unchanged.
 *
 * Storage and cost.  Storage is one fixed array of `kReceiveTopicCount` entries: no map, no
 * queue, no string, no heap allocation and no file write on the receive path.  Capture is
 * O(kReceiveTopicCount) and is intended for a 1 Hz and latch-triggered snapshot, not for
 * per-message logging.  Callbacks and completion are required to be 1:1; `in_flight` is
 * `callback_count - completion_count`.
 *
 * This class is not part of the safety decision.  It reports evidence only.
 */
class ReceiveDiagnostics
{
 public:
  /// Record a callback entry.  Call BEFORE the sensor mutex and before any data write, at the
  /// top of the subscription callback.  Returns the ticket for OnLockAcquired/OnUpdateCommitted.
  CallbackTicket OnCallbackEntry(ReceiveTopic topic, long long entry_mono_us);

  /// Record the moment the sensor mutex was acquired.  The sensor-lock wait is
  /// `lock_mono_us - ticket.entry_mono_us`.  Optional: skipping it leaves the lock-wait
  /// fields at -1.
  void OnLockAcquired(const CallbackTicket &ticket, long long lock_mono_us);

  /// Record a completed sensor update.  Call AFTER the sample is written to shared state
  /// (and after the runtime's own safety marking), so completion means the data is committed.
  /// `source_stamp_valid` is false when the message carries no usable header stamp; in that
  /// case `source_stamp_us` is ignored and the topic reports `kMissing`.
  void OnUpdateCommitted(const CallbackTicket &ticket, bool source_stamp_valid,
                         long long source_stamp_us, long long commit_mono_us);

  /// Take a coherent snapshot of all topics.  `now_mono_us` is the receive (steady) clock and
  /// is required for the derived monotonic ages.  `source_now_us` is the header (publisher)
  /// clock and is required only for header ages; pass -1 when that clock is unknown.  Never
  /// pass the monotonic clock as `source_now_us`.
  /// The snapshot copies the topic state under the helper lock, so a commit or entry can land
  /// after the caller sampled `now_mono_us`.  In that case `receipt_age_us`/`entry_age_us`
  /// saturate at 0 (available) instead of going negative and colliding with the -1 sentinel.
  /// The snapshot's `now_mono_us` and the topic's `last_completion_mono_us`/`last_entry_mono_us`
  /// still carry the real times, so the saturation is visible and not hidden.
  ReceiveSnapshot Capture(long long now_mono_us, long long source_now_us) const;

  /// Debug reader: never waits for the diagnostic mutex. False means no snapshot was taken.
  bool TryCapture(long long now_mono_us, long long source_now_us, ReceiveSnapshot *snapshot) const;

 private:
  ReceiveSnapshot CaptureLocked(long long now_mono_us, long long source_now_us) const;
  struct TopicState
  {
    long long callback_count{0};
    long long completion_count{0};
    long long last_entry_mono_us{-1};
    long long last_completion_mono_us{-1};
    long long last_gap_us{-1};
    long long max_gap_us{-1};
    long long last_lock_wait_us{-1};
    long long max_lock_wait_us{-1};
    long long last_duration_us{-1};
    long long max_duration_us{-1};
    bool      have_sample{false};
    bool      last_stamp_valid{false};
    bool      have_valid_stamp{false};
    long long last_source_stamp_us{-1};
    long long prev_source_stamp_us{-1};
    long long source_stamp_delta_us{-1};
  };

  mutable std::mutex                         mutex_;
  std::array<TopicState, kReceiveTopicCount> topics_{};
};

}  // namespace x2_rl_deploy_controller
