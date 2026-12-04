// ROS-free tests for the bounded receive-path diagnostics helper.
//
// The tests drive the documented callback order (entry -> lock acquired -> commit) with fixed
// monotonic and source clocks, so every age, gap, duration and stamp state is checked exactly.
// The concurrency cases check that a snapshot stays coherent while callbacks run and that an
// in-flight callback is visible to a reader.

#include <atomic>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "x2_rl_deploy_controller/receive_diagnostics.h"
#include "test_support.h"

using x2_test::g_assertions;
using x2_test::g_failures;

namespace
{

using x2_rl_deploy_controller::CallbackTicket;
using x2_rl_deploy_controller::kReceiveTopicCount;
using x2_rl_deploy_controller::ReceiveDiagnostics;
using x2_rl_deploy_controller::ReceiveSnapshot;
using x2_rl_deploy_controller::ReceiveTopic;
using x2_rl_deploy_controller::ReceiveTopicName;
using x2_rl_deploy_controller::SourceStampState;

constexpr std::size_t kArm = 0;
constexpr std::size_t kHead = 1;
constexpr std::size_t kLeg = 2;
constexpr std::size_t kWaist = 3;
constexpr std::size_t kTorsoImu = 4;
constexpr std::size_t kChestImu = 5;
constexpr std::size_t kJoy = 6;

/// Drive one complete, healthy callback: entry before the lock, commit after the data write.
void HealthyCallback(ReceiveDiagnostics &diag, ReceiveTopic topic, long long entry_mono_us,
                     long long lock_wait_us, long long duration_us, long long source_stamp_us)
{
  const CallbackTicket ticket = diag.OnCallbackEntry(topic, entry_mono_us);
  diag.OnLockAcquired(ticket, entry_mono_us + lock_wait_us);
  diag.OnUpdateCommitted(ticket, true, source_stamp_us, entry_mono_us + duration_us);
}

void TestTopicSet()
{
  // Fixed storage: seven receive topics, no runtime growth.  The enum and the array length
  // must agree or a topic would be silently dropped.
  CHECK(kReceiveTopicCount == 7);
  CHECK(ReceiveTopicName(ReceiveTopic::kJointArm)[0] == 'a');
  CHECK(std::string(ReceiveTopicName(ReceiveTopic::kJointHead)) == "head");
  CHECK(std::string(ReceiveTopicName(ReceiveTopic::kJointLeg)) == "leg");
  CHECK(std::string(ReceiveTopicName(ReceiveTopic::kJointWaist)) == "waist");
  CHECK(std::string(ReceiveTopicName(ReceiveTopic::kTorsoImu)) == "torso_imu");
  CHECK(std::string(ReceiveTopicName(ReceiveTopic::kChestImu)) == "chest_imu");
  CHECK(std::string(ReceiveTopicName(ReceiveTopic::kJoy)) == "joy");
}

void TestHealthyCallbacks()
{
  ReceiveDiagnostics diag;
  const ReceiveTopic topic = ReceiveTopic::kJointLeg;

  // Before any sample: no fabricated evidence.
  {
    const ReceiveSnapshot snap = diag.Capture(500, 400);
    CHECK(snap.topics[kLeg].callback_count == 0);
    CHECK(snap.topics[kLeg].completion_count == 0);
    CHECK(snap.topics[kLeg].in_flight == 0);
    CHECK(snap.topics[kLeg].receipt_age_us == -1);
    CHECK(snap.topics[kLeg].entry_age_us == -1);
    CHECK(snap.topics[kLeg].last_completion_mono_us == -1);
    CHECK(snap.topics[kLeg].last_callback_gap_us == -1);
    CHECK(snap.topics[kLeg].max_callback_gap_us == -1);
    CHECK(snap.topics[kLeg].stamp_state == SourceStampState::kNoSample);
    CHECK(snap.topics[kLeg].source_stamp_age_us == -1);
  }

  // First callback: gap has no predecessor, so it stays -1; receipt age is exact.
  HealthyCallback(diag, topic, 1000, 20, 60, 9000);
  {
    const ReceiveSnapshot snap = diag.Capture(1500, 9060);
    const auto &d = snap.topics[kLeg];
    CHECK(d.callback_count == 1);
    CHECK(d.completion_count == 1);
    CHECK(d.in_flight == 0);
    CHECK(d.last_entry_mono_us == 1000);
    CHECK(d.last_completion_mono_us == 1060);
    CHECK(d.receipt_age_us == 440);
    CHECK(d.entry_age_us == 500);
    CHECK(d.last_callback_gap_us == -1);
    CHECK(d.max_callback_gap_us == -1);
    CHECK(d.last_lock_wait_us == 20);
    CHECK(d.max_lock_wait_us == 20);
    CHECK(d.last_callback_duration_us == 60);
    CHECK(d.max_callback_duration_us == 60);
    CHECK(d.stamp_state == SourceStampState::kOk);
    CHECK(d.last_source_stamp_us == 9000);
    CHECK(d.source_stamp_delta_us == -1);  // one valid stamp so far
    CHECK(d.source_stamp_age_us == 60);
  }

  // Second and third callbacks: gap, duration and lock wait are per-interval values and the
  // max window keeps the largest one seen.
  HealthyCallback(diag, topic, 11000, 25, 65, 19000);
  HealthyCallback(diag, topic, 21000, 5, 40, 29000);
  {
    const ReceiveSnapshot snap = diag.Capture(21500, 29120);
    const auto &d = snap.topics[kLeg];
    CHECK(d.callback_count == 3);
    CHECK(d.completion_count == 3);
    CHECK(d.in_flight == 0);
    CHECK(d.last_entry_mono_us == 21000);
    CHECK(d.last_completion_mono_us == 21040);
    CHECK(d.receipt_age_us == 460);
    CHECK(d.entry_age_us == 500);
    CHECK(d.last_callback_gap_us == 10000);  // 21000 - 11000
    CHECK(d.max_callback_gap_us == 10000);
    CHECK(d.last_lock_wait_us == 5);
    CHECK(d.max_lock_wait_us == 25);
    CHECK(d.last_callback_duration_us == 40);
    CHECK(d.max_callback_duration_us == 65);
    CHECK(d.stamp_state == SourceStampState::kOk);
    CHECK(d.last_source_stamp_us == 29000);
    CHECK(d.source_stamp_delta_us == 10000);
    CHECK(d.source_stamp_age_us == 120);
  }

  // The source clock is a separate domain: with no source clock, the header age is unknown,
  // never derived from the monotonic clock.
  {
    const ReceiveSnapshot snap = diag.Capture(21500, -1);
    CHECK(snap.topics[kLeg].stamp_state == SourceStampState::kUnknown);
    CHECK(snap.topics[kLeg].source_stamp_age_us == -1);
    CHECK(snap.topics[kLeg].receipt_age_us == 460);
    CHECK(snap.topics[kLeg].entry_age_us == 500);
  }
}

void TestWithheldCallback()
{
  ReceiveDiagnostics diag;
  const ReceiveTopic topic = ReceiveTopic::kTorsoImu;
  for (int i = 0; i < 3; ++i) HealthyCallback(diag, topic, 1000 + 1000 * i, 10, 30, 500 + 1000 * i);

  // Callback entered and still inside: the completion count and the receipt age must not move.
  const CallbackTicket ticket = diag.OnCallbackEntry(topic, 10000);
  {
    const ReceiveSnapshot snap = diag.Capture(25000, 2500);
    const auto &d = snap.topics[kTorsoImu];
    CHECK(d.callback_count == 4);
    CHECK(d.completion_count == 3);
    CHECK(d.in_flight == 1);
    CHECK(d.last_entry_mono_us == 10000);
    CHECK(d.last_completion_mono_us == 3030);
    CHECK(d.receipt_age_us == 21970);
    CHECK(d.entry_age_us == 15000);
    CHECK(d.last_callback_gap_us == 7000);
    CHECK(d.max_callback_gap_us == 7000);
  }

  // Second snapshot while still blocked: the receipt age grows, in_flight stays 1.
  {
    const ReceiveSnapshot snap = diag.Capture(90000, 2500);
    CHECK(snap.topics[kTorsoImu].in_flight == 1);
    CHECK(snap.topics[kTorsoImu].receipt_age_us == 86970);
    CHECK(snap.topics[kTorsoImu].entry_age_us == 80000);
    CHECK(snap.topics[kTorsoImu].completion_count == 3);
  }

  // After the callback commits, in-flight returns to 0.
  diag.OnUpdateCommitted(ticket, true, 4000, 10040);
  {
    const ReceiveSnapshot snap = diag.Capture(10050, 4100);
    CHECK(snap.topics[kTorsoImu].callback_count == 4);
    CHECK(snap.topics[kTorsoImu].completion_count == 4);
    CHECK(snap.topics[kTorsoImu].in_flight == 0);
    CHECK(snap.topics[kTorsoImu].receipt_age_us == 10);
  }
}

void TestBlockedBeforeUpdate()
{
  ReceiveDiagnostics diag;
  const ReceiveTopic topic = ReceiveTopic::kJointWaist;

  // The callback entered, then waited a long time for the sensor mutex before committing.
  // The lock wait and the duration are separate values.
  HealthyCallback(diag, topic, 1000, 4000, 5100, 80000);
  {
    const ReceiveSnapshot snap = diag.Capture(17000, 85000);
    const auto &d = snap.topics[kWaist];
    CHECK(d.last_lock_wait_us == 4000);
    CHECK(d.max_lock_wait_us == 4000);
    CHECK(d.last_callback_duration_us == 5100);
    CHECK(d.max_callback_duration_us == 5100);
    CHECK(d.in_flight == 0);
    CHECK(d.receipt_age_us == 10900);
  }

  // A later fast callback does not erase the observed maximum.
  HealthyCallback(diag, topic, 20000, 30, 90, 88000);
  {
    const ReceiveSnapshot snap = diag.Capture(20100, 88200);
    const auto &d = snap.topics[kWaist];
    CHECK(d.last_lock_wait_us == 30);
    CHECK(d.max_lock_wait_us == 4000);
    CHECK(d.last_callback_duration_us == 90);
    CHECK(d.max_callback_duration_us == 5100);
  }

  // A callback that acquires the lock but never commits: lock wait is visible while the
  // callback is still in flight, and no completion is recorded.
  const CallbackTicket ticket = diag.OnCallbackEntry(topic, 30000);
  diag.OnLockAcquired(ticket, 30010);
  {
    const ReceiveSnapshot snap = diag.Capture(31000, 90000);
    const auto &d = snap.topics[kWaist];
    CHECK(d.callback_count == 3);
    CHECK(d.completion_count == 2);
    CHECK(d.in_flight == 1);
    CHECK(d.last_lock_wait_us == 10);
    CHECK(d.max_lock_wait_us == 4000);
    CHECK(d.last_completion_mono_us == 20090);
  }
}

void TestMissingAndFutureStamps()
{
  ReceiveDiagnostics diag;
  const ReceiveTopic topic = ReceiveTopic::kChestImu;

  // Missing header stamp: no usable stamp, so no age and no source delta can be fabricated.
  {
    const CallbackTicket ticket = diag.OnCallbackEntry(topic, 1000);
    diag.OnUpdateCommitted(ticket, false, 0, 1050);
    const ReceiveSnapshot snap = diag.Capture(2000, 2000);
    const auto &d = snap.topics[kChestImu];
    CHECK(d.completion_count == 1);
    CHECK(d.stamp_state == SourceStampState::kMissing);
    CHECK(d.last_source_stamp_us == -1);
    CHECK(d.source_stamp_age_us == -1);
    CHECK(d.source_stamp_delta_us == -1);
  }

  // A later valid stamp recovers the state and starts the source delta at -1.
  {
    const CallbackTicket ticket = diag.OnCallbackEntry(topic, 10000);
    diag.OnUpdateCommitted(ticket, true, 50000, 10050);
    const ReceiveSnapshot snap = diag.Capture(11000, 50100);
    const auto &d = snap.topics[kChestImu];
    CHECK(d.stamp_state == SourceStampState::kOk);
    CHECK(d.last_source_stamp_us == 50000);
    CHECK(d.source_stamp_delta_us == -1);
    CHECK(d.source_stamp_age_us == 100);
  }

  // A header stamp ahead of the source clock is a future stamp.  It must not become a
  // plausible age (a negative number would look valid to a naive consumer).
  {
    const CallbackTicket ticket = diag.OnCallbackEntry(topic, 20000);
    diag.OnUpdateCommitted(ticket, true, 70000, 20050);
    const ReceiveSnapshot snap = diag.Capture(21000, 65000);
    const auto &d = snap.topics[kChestImu];
    CHECK(d.stamp_state == SourceStampState::kFuture);
    CHECK(d.source_stamp_age_us == -1);
    CHECK(d.last_source_stamp_us == 70000);
  }

  // Boundary: a stamp exactly at the source clock is valid with age 0.
  {
    const CallbackTicket ticket = diag.OnCallbackEntry(topic, 30000);
    diag.OnUpdateCommitted(ticket, true, 90000, 30050);
    const ReceiveSnapshot snap = diag.Capture(31000, 90000);
    CHECK(snap.topics[kChestImu].stamp_state == SourceStampState::kOk);
    CHECK(snap.topics[kChestImu].source_stamp_age_us == 0);
  }

  // A future sample does not corrupt the next normal sample.
  {
    const CallbackTicket ticket = diag.OnCallbackEntry(topic, 40000);
    diag.OnUpdateCommitted(ticket, true, 91000, 40050);
    const ReceiveSnapshot snap = diag.Capture(41000, 92000);
    CHECK(snap.topics[kChestImu].stamp_state == SourceStampState::kOk);
    CHECK(snap.topics[kChestImu].source_stamp_age_us == 1000);
  }
}

void TestTopicIndependence()
{
  ReceiveDiagnostics diag;

  // Two topics advance independently: counts, gaps and maxima must not leak across topics.
  for (int i = 0; i < 5; ++i) HealthyCallback(diag, ReceiveTopic::kJointArm, 1000 + 2000 * i, 10, 40, 100 + 2000 * i);
  for (int i = 0; i < 3; ++i) HealthyCallback(diag, ReceiveTopic::kJointLeg, 500 + 5000 * i, 15, 50, 100 + 5000 * i);

  const ReceiveSnapshot snap = diag.Capture(30000, 100000);
  CHECK(snap.topics[kArm].callback_count == 5);
  CHECK(snap.topics[kArm].completion_count == 5);
  CHECK(snap.topics[kArm].last_callback_gap_us == 2000);
  CHECK(snap.topics[kArm].max_callback_gap_us == 2000);
  CHECK(snap.topics[kArm].last_callback_duration_us == 40);

  CHECK(snap.topics[kLeg].callback_count == 3);
  CHECK(snap.topics[kLeg].last_callback_gap_us == 5000);
  CHECK(snap.topics[kLeg].max_callback_gap_us == 5000);
  CHECK(snap.topics[kLeg].last_callback_duration_us == 50);

  CHECK(snap.topics[kHead].callback_count == 0);
  CHECK(snap.topics[kWaist].callback_count == 0);
  CHECK(snap.topics[kTorsoImu].callback_count == 0);
  CHECK(snap.topics[kChestImu].callback_count == 0);
  CHECK(snap.topics[kJoy].callback_count == 0);
  CHECK(snap.topics[kHead].stamp_state == SourceStampState::kNoSample);

  // The joyful receive path is diagnosed the same way as the sensor groups.
  HealthyCallback(diag, ReceiveTopic::kJoy, 60000, 10, 20, 59000);
  const ReceiveSnapshot joy = diag.Capture(60050, 59010);
  CHECK(joy.topics[kJoy].callback_count == 1);
  CHECK(joy.topics[kJoy].completion_count == 1);
  CHECK(joy.topics[kJoy].receipt_age_us == 30);
  CHECK(joy.topics[kJoy].stamp_state == SourceStampState::kOk);
  CHECK(joy.topics[kJoy].source_stamp_age_us == 10);
}

void TestSaturatedAges()
{
  ReceiveDiagnostics diag;
  const ReceiveTopic topic = ReceiveTopic::kTorsoImu;

  // Reproduces /tmp/x2-sensor-watchdog-gate-0Kkhxt/capture-time-repro.cc: the control tick
  // samples now_us before a concurrent callback commits.  The completion is real and later
  // than the snapshot clock, so the receipt age must saturate at 0 instead of colliding with
  // the -1 sentinel.  The real snapshot and completion times stay in the snapshot.
  {
    const CallbackTicket ticket = diag.OnCallbackEntry(topic, 1000);
    diag.OnUpdateCommitted(ticket, true, 5000, 1002);
    const ReceiveSnapshot snap = diag.Capture(1001, 5001);
    const auto &d = snap.topics[kTorsoImu];
    CHECK(d.completion_count == 1);
    CHECK(d.receipt_age_us == 0);  // was -1 before the fix
    CHECK(snap.now_mono_us == 1001);
    CHECK(d.last_completion_mono_us == 1002);
    CHECK(d.entry_age_us == 1);
    CHECK(d.last_entry_mono_us == 1000);
  }

  // A completion 1 us newer than the snapshot clock and a completion far newer both saturate
  // to 0; the stored completion time is unchanged either way.
  {
    ReceiveDiagnostics behind;
    const CallbackTicket ticket = behind.OnCallbackEntry(topic, 2000);
    behind.OnUpdateCommitted(ticket, true, 9000, 5000);
    {
      const ReceiveSnapshot snap = behind.Capture(4999, 9000);
      CHECK(snap.topics[kTorsoImu].receipt_age_us == 0);
    }
    {
      const ReceiveSnapshot snap = behind.Capture(0, 9000);
      CHECK(snap.topics[kTorsoImu].receipt_age_us == 0);
      CHECK(snap.topics[kTorsoImu].last_completion_mono_us == 5000);
    }
  }

  // Exact boundary: snapshot clock equal to the completion time is 0; the next microsecond is 1.
  {
    ReceiveDiagnostics boundary;
    const CallbackTicket ticket = boundary.OnCallbackEntry(topic, 1000);
    boundary.OnUpdateCommitted(ticket, true, 100, 1200);
    CHECK(boundary.Capture(1200, 100).topics[kTorsoImu].receipt_age_us == 0);
    CHECK(boundary.Capture(1201, 100).topics[kTorsoImu].receipt_age_us == 1);
  }

  // Unavailable stays -1: no completion, no entry, or no snapshot clock.
  {
    ReceiveDiagnostics empty;
    {
      const ReceiveSnapshot snap = empty.Capture(5000, 5000);
      CHECK(snap.topics[kLeg].receipt_age_us == -1);
      CHECK(snap.topics[kLeg].entry_age_us == -1);
    }
    const CallbackTicket ticket = empty.OnCallbackEntry(ReceiveTopic::kJointLeg, 4000);
    {
      const ReceiveSnapshot snap = empty.Capture(6500, 5000);
      CHECK(snap.topics[kLeg].in_flight == 1);
      CHECK(snap.topics[kLeg].receipt_age_us == -1);   // no completion yet
      CHECK(snap.topics[kLeg].entry_age_us == 2500);   // the entry exists and is measured
    }
    empty.OnUpdateCommitted(ticket, true, 5000, 4500);
    {
      const ReceiveSnapshot snap = empty.Capture(-1, 5000);
      CHECK(snap.topics[kLeg].completion_count == 1);
      CHECK(snap.topics[kLeg].receipt_age_us == -1);  // no snapshot clock
      CHECK(snap.topics[kLeg].entry_age_us == -1);     // no snapshot clock
      CHECK(snap.now_mono_us == -1);
    }
  }

  // In-flight entry age: while a callback is inside, entry_age_us measures how long it has
  // been open, and receipt_age_us still measures the last completion.
  {
    ReceiveDiagnostics blocked;
    HealthyCallback(blocked, ReceiveTopic::kChestImu, 1000, 10, 30, 500);
    blocked.OnCallbackEntry(ReceiveTopic::kChestImu, 20000);  // never committed
    {
      const ReceiveSnapshot snap = blocked.Capture(21000, 600);
      CHECK(snap.topics[kChestImu].in_flight == 1);
      CHECK(snap.topics[kChestImu].entry_age_us == 1000);
      CHECK(snap.topics[kChestImu].receipt_age_us == 19970);
    }
    {
      const ReceiveSnapshot snap = blocked.Capture(40000, 600);
      CHECK(snap.topics[kChestImu].entry_age_us == 20000);
      CHECK(snap.topics[kChestImu].receipt_age_us == 38970);
    }
    // An entry newer than the snapshot clock also saturates at 0, while a topic with an entry
    // but no completion keeps receipt_age_us at the -1 sentinel.  The two states stay distinct.
    blocked.OnCallbackEntry(ReceiveTopic::kJoy, 50000);
    const ReceiveSnapshot straddle = blocked.Capture(49999, 600);
    CHECK(straddle.topics[kJoy].entry_age_us == 0);
    CHECK(straddle.topics[kJoy].receipt_age_us == -1);
  }
}

void TestConcurrentSnapshotsAndInflight()
{
  ReceiveDiagnostics diag;

  // Reader threads snapshot while a writer thread commits on several topics.  The snapshot
  // must be coherent: it never observes a completion without its matching entry.
  std::atomic<bool>        stop{false};
  std::atomic<int>         incoherent{0};
  std::vector<std::thread> readers;
  for (int r = 0; r < 3; ++r) {
    readers.emplace_back([&]() {
      long long now = 0;
      while (!stop.load(std::memory_order_relaxed)) {
        const ReceiveSnapshot snap = diag.Capture(now, -1);
        for (std::size_t i = 0; i < kReceiveTopicCount; ++i) {
          const auto &d = snap.topics[i];
          if (d.callback_count < d.completion_count) incoherent.fetch_add(1);
          if (d.in_flight != d.callback_count - d.completion_count) incoherent.fetch_add(1);
          if (d.in_flight < 0) incoherent.fetch_add(1);
          // Sentinel contract: -1 only when the event or the snapshot clock is missing, and
          // never a negative value other than -1 (the readers' clock lags the writer, so most
          // ages here are saturated 0).
          if (d.completion_count > 0 ? d.receipt_age_us < 0 : d.receipt_age_us != -1) incoherent.fetch_add(1);
          if (d.callback_count > 0 ? d.entry_age_us < 0 : d.entry_age_us != -1) incoherent.fetch_add(1);
          if (d.receipt_age_us < -1 || d.entry_age_us < -1) incoherent.fetch_add(1);
        }
        now += 100;
      }
    });
  }

  const ReceiveTopic topics[6] = {ReceiveTopic::kJointArm, ReceiveTopic::kJointHead, ReceiveTopic::kJointLeg,
                                  ReceiveTopic::kJointWaist, ReceiveTopic::kTorsoImu,  ReceiveTopic::kChestImu};
  long long now = 0;
  for (int i = 0; i < 2000; ++i) {
    for (const ReceiveTopic topic : topics) {
      now += 100;
      HealthyCallback(diag, topic, now, 5, 20, now + 1000);
    }
  }
  stop.store(true, std::memory_order_relaxed);
  for (std::thread &th : readers) th.join();
  CHECK(incoherent.load() == 0);

  const ReceiveSnapshot snap = diag.Capture(now + 100, now + 1100);
  for (const ReceiveTopic topic : topics) {
    const auto &d = snap.topics[static_cast<std::size_t>(topic)];
    CHECK(d.callback_count == 2000);
    CHECK(d.completion_count == 2000);
    CHECK(d.in_flight == 0);
  }

  // An in-flight callback blocked before its update is visible to every reader, and the
  // snapshot itself does not block on the callback.
  std::atomic<bool> entered{false};
  std::atomic<bool> release{false};
  std::atomic<bool> saw_inflight{false};
  std::atomic<int>  blocked_readers{0};
  std::thread blocker([&]() {
    const CallbackTicket ticket = diag.OnCallbackEntry(ReceiveTopic::kJointArm, now + 1000);
    entered.store(true, std::memory_order_release);
    while (!release.load(std::memory_order_acquire)) std::this_thread::yield();
    diag.OnUpdateCommitted(ticket, true, now + 3000, now + 1500);
  });
  while (!entered.load(std::memory_order_acquire)) std::this_thread::yield();

  for (int r = 0; r < 4; ++r) {
    const ReceiveSnapshot in_flight = diag.Capture(now + 1100, now + 2100);
    if (in_flight.topics[kArm].in_flight == 1 && in_flight.topics[kArm].completion_count == 2000 &&
        in_flight.topics[kArm].callback_count == 2001) {
      saw_inflight.store(true, std::memory_order_relaxed);
    }
    ++blocked_readers;
  }
  release.store(true, std::memory_order_release);
  blocker.join();

  CHECK(saw_inflight.load());
  CHECK(blocked_readers.load() == 4);
  const ReceiveSnapshot after = diag.Capture(now + 2000, now + 3000);
  CHECK(after.topics[kArm].in_flight == 0);
  CHECK(after.topics[kArm].completion_count == 2001);
}
}  // namespace

int main()
{
  TestTopicSet();
  TestHealthyCallbacks();
  TestWithheldCallback();
  TestBlockedBeforeUpdate();
  TestMissingAndFutureStamps();
  TestTopicIndependence();
  TestSaturatedAges();
  TestConcurrentSnapshotsAndInflight();

  std::printf("receive_diagnostics_tests: assertions=%d failures=%d\n", g_assertions, g_failures);
  return g_failures == 0 ? 0 : 1;
}
