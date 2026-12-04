// ROS-free tests for the accepted-sample store (ball_sample_store.h).
//
// The store is the one place the ball ordering, publisher-epoch, retention and aging rules live,
// and it owns no node, no clock and no logger, so every rule is driven directly here: one Accept or
// read call per assertion, no publisher, no executor, no timing and no tolerance on "wait until".
// The default latest-three selector and the opt-in spaced selector are both driven from the same
// store, so their shared slot 0 and age rules cannot drift.
//
// The behaviour asserted is the behaviour the stereo provider had before the extraction, so this
// suite and `tests/ball_observation_provider_tests.cc` are two halves of one gate: a rule cannot
// change on the ROS-free side without this file, and cannot change on the ROS side without that
// one.
//
// Build: x2_ball_sample_store_tests (see CMakeLists.txt).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

#include "test_support.h"
#include "x2_rl_deploy_controller/ball_sample_store.h"

using x2_test::g_assertions;
using x2_test::g_failures;

#define CHECK_NEAR(actual, expected, tolerance) \
  X2_TEST_CHECK_NEAR_WITH_TOLERANCE_17G(actual, expected, tolerance)

namespace {

using x2::d5::BallAcceptOutcome;
using x2::d5::BallObservation;
using x2::d5::BallObservationHistory;
using x2::d5::BallSampleStore;
using x2::d5::BallStoreStats;

constexpr std::int64_t kStamp0Us = 5000000;  // 5 s on the source's clock
constexpr std::int64_t kReadUs   = 9000000;  // 9 s on the read clock: 4 s after the first sample

/// One candidate sample.  `arrival_us` is a constant on purpose: it identifies the receipt and is
/// never an age, so an age assertion below cannot pass through it by accident.
BallObservation Sample(double x, double y, double z, std::int64_t capture_stamp_us)
{
  BallObservation sample;
  sample.point_m          = {x, y, z};
  sample.capture_stamp_us = capture_stamp_us;
  sample.frame_id         = "ken_stereo_left_rectified_optical";
  sample.arrival_us       = 42;
  return sample;
}

// ---------------------------------------------------------------- first accept ----------------

void TestFirstAccept()
{
  std::printf("first accept, and the read that had nothing before it\n");
  BallSampleStore store;
  BallObservation latest;
  BallObservationHistory history;
  std::string reason;

  // A read without a value counts itself and reports the no-estimate identifier, not a refusal:
  // nothing has been refused yet, nothing has arrived.
  CHECK(!store.HasValue());
  CHECK(!store.Latest(&latest, &reason));
  CHECK(reason == "ball_observation.no_estimate_yet");
  CHECK(store.stats().reads_without_value == 1);
  CHECK(!store.History(&history, kReadUs, &reason));
  CHECK(reason == "ball_observation.no_estimate_yet");
  CHECK(store.stats().reads_without_value == 2);

  // One finite sample with a stamp: accepted, and every field of it is what the source supplied.
  CHECK(store.Accept(Sample(0.12, -0.34, 1.56, kStamp0Us)) == BallAcceptOutcome::kAccepted);
  CHECK(store.HasValue());
  CHECK(store.Latest(&latest, &reason));
  CHECK_NEAR(latest.point_m[0], 0.12, 0.0);
  CHECK_NEAR(latest.point_m[1], -0.34, 0.0);
  CHECK_NEAR(latest.point_m[2], 1.56, 0.0);
  CHECK(latest.capture_stamp_us == kStamp0Us);
  CHECK(latest.frame_id == "ken_stereo_left_rectified_optical");
  // The store copies the declared frame through unchanged: it never decides a frame itself.
  CHECK(latest.frame == x2::d5::BallFrame::kCameraOptical);

  // The sequence number is assigned by the store, on accept only, and starts at 1.
  CHECK(latest.sample_seq == 1);
  const BallStoreStats stats = store.stats();
  CHECK(stats.received == 1);
  CHECK(stats.accepted == 1);
  CHECK(stats.accepted_epoch_restart == 0);
  CHECK(stats.rejected_nonfinite == 0);
  CHECK(stats.rejected_stamp_not_newer == 0);
  CHECK(stats.last_capture_stamp_us == kStamp0Us);
  CHECK(stats.last_accept_arrival_us == 42);

  // A read never clears the value: the counters show the earlier refusing read and nothing else.
  CHECK(store.stats().reads_without_value == 2);
}

// ---------------------------------------------------------------- refusals ---------------------

void TestRefusals()
{
  std::printf("a non-finite point and a not-newer stamp are refused, and a refusal never clears\n");
  BallSampleStore store;
  CHECK(store.Accept(Sample(0.1, 0.2, 1.0, kStamp0Us)) == BallAcceptOutcome::kAccepted);

  // A non-finite coordinate is not a measurement.  It carries a NEWER stamp on purpose, so the
  // finiteness rule must refuse it before the ordering rule can look at the stamp.
  CHECK(store.Accept(Sample(std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0,
                            kStamp0Us + 1000)) == BallAcceptOutcome::kRejectedNonFinite);
  CHECK(store.stats().rejected_nonfinite == 1);

  BallObservation latest;
  std::string reason;
  CHECK(store.Latest(&latest, &reason) && latest.sample_seq == 1);
  CHECK_NEAR(latest.point_m[0], 0.1, 0.0);

  // A stamp 1 ms older is an out-of-order replay: refused, and the stored sample is held.
  CHECK(store.Accept(Sample(9.0, 9.0, 9.0, kStamp0Us - 1000)) ==
        BallAcceptOutcome::kRejectedStampNotNewer);
  CHECK(store.stats().rejected_stamp_not_newer == 1);
  // The same stamp again is not strictly newer either, so a duplicate is refused as well.
  CHECK(store.Accept(Sample(9.0, 9.0, 9.0, kStamp0Us)) ==
        BallAcceptOutcome::kRejectedStampNotNewer);
  CHECK(store.stats().rejected_stamp_not_newer == 2);
  CHECK(store.stats().accepted == 1);
  CHECK(store.Latest(&latest, &reason) && latest.sample_seq == 1);

  // Before the first accept, a read reports the identifier of the last refused sample, so an
  // operator can tell a silent source from one that keeps sending unusable samples.
  BallSampleStore refused_only;
  CHECK(refused_only.Accept(Sample(std::numeric_limits<double>::infinity(), 0.0, 0.0, kStamp0Us)) ==
        BallAcceptOutcome::kRejectedNonFinite);
  CHECK(!refused_only.HasValue());
  CHECK(!refused_only.Latest(&latest, &reason));
  CHECK(reason == "ball_observation.nonfinite_point");
  CHECK(refused_only.stats().reads_without_value == 1);
}

// ---------------------------------------------------------------- publisher epoch --------------

void TestEpochRestart()
{
  std::printf("a >1 s backwards jump is a publisher restart: accepted, counted, history dropped\n");
  BallSampleStore store;
  BallObservationHistory history;
  std::string reason;
  CHECK(store.Accept(Sample(0.1, 0.2, 0.3, kStamp0Us)) == BallAcceptOutcome::kAccepted);
  CHECK(store.Accept(Sample(0.4, 0.5, 0.6, kStamp0Us + 20000)) == BallAcceptOutcome::kAccepted);
  CHECK(store.History(&history, kReadUs, &reason) && history.count == 2);

  // 2 s backwards is a restart whose clock began again below the previous epoch.  Refusing it
  // would refuse every later sample and hold one position forever.
  const std::int64_t restart_us = kStamp0Us - 2000000;
  CHECK(store.Accept(Sample(0.7, 0.8, 0.9, restart_us)) == BallAcceptOutcome::kAcceptedNewEpoch);
  CHECK(store.stats().accepted_epoch_restart == 1);
  CHECK(store.stats().accepted == 3);
  // A new epoch's stamps are a new clock domain, so the retained history went with the old one: the
  // first sample of the new epoch is the whole of it.
  CHECK(store.History(&history, kReadUs, &reason) && history.count == 1);
  if (history.count == 1) {
    CHECK_NEAR(history.entries[0].estimate.point_m[0], 0.7, 0.0);
    CHECK(history.entries[0].estimate.sample_seq == 3);
  }

  // Inside the new epoch the ordinary rule resumes, which is what proves the freeze is gone.
  CHECK(store.Accept(Sample(1.0, 1.1, 1.2, restart_us + 20000)) == BallAcceptOutcome::kAccepted);
  CHECK(store.History(&history, kReadUs, &reason) && history.count == 2);
  CHECK(store.stats().accepted_epoch_restart == 1);

  // Exactly at the threshold is still an ordinary out-of-order sample, not a restart: the rule is
  // "more than 1 s", so a stamp precisely 1 s older (1e9 ns, i.e. 1e6 us) is refused.
  CHECK(store.Accept(Sample(2.0, 2.0, 2.0, restart_us + 20000 - 1000000)) ==
        BallAcceptOutcome::kRejectedStampNotNewer);
  CHECK(store.stats().accepted_epoch_restart == 1);
}

// ---------------------------------------------------------------- retention --------------------

void TestHistoryRetention()
{
  std::printf("three retained samples, newest first, ages measured at the read\n");
  BallSampleStore store;
  BallObservationHistory history;
  std::string reason;

  // One sample: three slots exist, one holds a distinct sample, and the rest are untouched
  // defaults rather than copies.
  CHECK(store.Accept(Sample(0.1, 0.0, 0.0, kStamp0Us)) == BallAcceptOutcome::kAccepted);
  CHECK(store.History(&history, kReadUs, &reason) && history.count == 1);
  CHECK(history.entries[1].estimate.sample_seq == 0);
  CHECK(history.entries[2].estimate.sample_seq == 0);
  CHECK(history.entries[1].age_s == 0.0);

  CHECK(store.Accept(Sample(0.2, 0.0, 0.0, kStamp0Us + 20000)) == BallAcceptOutcome::kAccepted);
  CHECK(store.Accept(Sample(0.3, 0.0, 0.0, kStamp0Us + 40000)) == BallAcceptOutcome::kAccepted);
  CHECK(store.History(&history, kReadUs, &reason) && history.count == 3);
  CHECK_NEAR(history.entries[0].estimate.point_m[0], 0.3, 0.0);
  CHECK_NEAR(history.entries[1].estimate.point_m[0], 0.2, 0.0);
  CHECK_NEAR(history.entries[2].estimate.point_m[0], 0.1, 0.0);
  // Ages are capture-to-read latencies at THIS read: 4 s minus each sample's own offset.  They are
  // non-decreasing with the slot index because the history is newest first.
  CHECK_NEAR(history.entries[0].age_s, 3.96, 1e-9);
  CHECK_NEAR(history.entries[1].age_s, 3.98, 1e-9);
  CHECK_NEAR(history.entries[2].age_s, 4.0, 1e-9);
  CHECK(history.entries[0].age_s <= history.entries[1].age_s);
  CHECK(history.entries[1].age_s <= history.entries[2].age_s);

  // A fourth sample shifts the window and the oldest falls out; the depth is fixed at three.
  CHECK(store.Accept(Sample(0.4, 0.0, 0.0, kStamp0Us + 60000)) == BallAcceptOutcome::kAccepted);
  CHECK(store.History(&history, kReadUs, &reason) && history.count == 3);
  CHECK_NEAR(history.entries[0].estimate.point_m[0], 0.4, 0.0);
  CHECK_NEAR(history.entries[2].estimate.point_m[0], 0.2, 0.0);

  // A read never re-ages or clears: the same read again returns the same ages, and a later read
  // returns ages that grew by the time that passed.
  BallObservationHistory repeated;
  BallObservationHistory later;
  CHECK(store.History(&repeated, kReadUs, &reason));
  CHECK_NEAR(repeated.entries[0].age_s, history.entries[0].age_s, 0.0);
  CHECK(store.History(&later, kReadUs + 500000, &reason));
  CHECK_NEAR(later.entries[0].age_s - history.entries[0].age_s, 0.5, 1e-9);
}

// ---------------------------------------------------------------- ages --------------------------

void TestAgeRules()
{
  std::printf("a small future lead reports 0, a large one reports the unageable age\n");
  BallSampleStore store;
  BallObservationHistory history;
  std::string reason;

  // 50 ms ahead of the read clock is skew on a shared domain, not a future measurement: 0 means
  // "measured on this tick", which is the honest answer inside the allowance.
  CHECK(store.Accept(Sample(0.1, 0.0, 0.0, kReadUs + 50000)) == BallAcceptOutcome::kAccepted);
  CHECK(store.History(&history, kReadUs, &reason) && history.count == 1);
  CHECK_NEAR(history.entries[0].age_s, 0.0, 0.0);

  // 2 s ahead cannot be aged on the read clock at all.  It reports a LARGE FINITE age, never 0 and
  // never an infinity a policy would consume as a number, and the monotone floor carries it into
  // the older slot so no slot behind it claims to be fresher.
  CHECK(store.Accept(Sample(0.2, 0.0, 0.0, kReadUs + 2000000)) == BallAcceptOutcome::kAccepted);
  CHECK(store.History(&history, kReadUs, &reason) && history.count == 2);
  CHECK_NEAR(history.entries[0].age_s, 3600.0, 0.0);
  CHECK(std::isfinite(history.entries[0].age_s));
  CHECK_NEAR(history.entries[1].age_s, 3600.0, 0.0);

  // A sample no newer message replaces keeps a growing age; it is never refreshed to 0.
  BallSampleStore single;
  BallObservationHistory first;
  BallObservationHistory second;
  CHECK(single.Accept(Sample(0.3, 0.0, 0.0, kStamp0Us)) == BallAcceptOutcome::kAccepted);
  CHECK(single.History(&first, kReadUs, &reason));
  CHECK(single.History(&second, kReadUs + 500000, &reason));
  CHECK_NEAR(second.entries[0].age_s - first.entries[0].age_s, 0.5, 1e-9);
}

// ---------------------------------------------------------------- reset -------------------------

void TestResetHistory()
{
  std::printf("reset clears the samples and the readiness flag, and the ordering rule still holds\n");
  BallSampleStore store;
  BallObservationHistory history;
  BallObservation latest;
  std::string reason;
  CHECK(store.Accept(Sample(0.1, 0.0, 0.0, kStamp0Us)) == BallAcceptOutcome::kAccepted);
  CHECK(store.Accept(Sample(0.2, 0.0, 0.0, kStamp0Us + 20000)) == BallAcceptOutcome::kAccepted);

  store.ResetHistory();
  CHECK(!store.HasValue());
  CHECK(!store.Latest(&latest, &reason));
  CHECK(reason == "ball_observation.no_estimate_yet");
  CHECK(!store.History(&history, kReadUs, &reason));
  CHECK(store.stats().reads_without_value == 2);

  // The ordering state is kept AND the rule still applies: an in-flight sample older than the newest
  // stamp ever accepted is refused even though nothing has been accepted since the reset, so an
  // episode cannot open with a position captured before the engage.  The readiness fact is sampled
  // before the reset, so one refused message cannot block the engagement, and the next message is
  // 5-50 ms away; that is why the refusal is the safer of the two behaviours.
  CHECK(store.Accept(Sample(9.0, 9.0, 9.0, kStamp0Us + 10000)) ==
        BallAcceptOutcome::kRejectedStampNotNewer);
  CHECK(!store.HasValue());
  CHECK(store.stats().accepted_epoch_restart == 0);

  // From an accepted sample on, the strict rule resumes: an older stamp is an out-of-order replay
  // again, and a newer one is accepted and restarts the ring at ONE entry, never at the three the
  // reset discarded.
  CHECK(store.Accept(Sample(9.0, 9.0, 9.0, kStamp0Us + 30000)) == BallAcceptOutcome::kAccepted);
  CHECK(store.HasValue());
  CHECK(store.Accept(Sample(9.0, 9.0, 9.0, kStamp0Us - 1000)) ==
        BallAcceptOutcome::kRejectedStampNotNewer);
  CHECK(store.Accept(Sample(0.3, 0.0, 0.0, kStamp0Us + 40000)) == BallAcceptOutcome::kAccepted);
  // Two entries, both of this episode: the reset cleared the two samples the old episode held, and
  // the sequence numbers continue (1, 2 before the reset; 3 and 4 after it) because the store never
  // rewinds them.
  CHECK(store.History(&history, kReadUs, &reason) && history.count == 2);
  CHECK_NEAR(history.entries[0].estimate.point_m[0], 0.3, 0.0);
  CHECK(history.entries[0].estimate.sample_seq == 4);
  CHECK_NEAR(history.entries[1].estimate.point_m[0], 9.0, 0.0);
  CHECK(history.entries[1].estimate.sample_seq == 3);
}

// ---------------------------------------------------------------- spaced selector ---------------

void CheckSameEstimate(const BallObservation& actual, const BallObservation& expected,
                       const std::string& what)
{
  CHECK(actual.point_m == expected.point_m);
  CHECK(actual.frame == expected.frame);
  CHECK(actual.capture_stamp_us == expected.capture_stamp_us);
  CHECK(actual.frame_id == expected.frame_id);
  CHECK(actual.sample_seq == expected.sample_seq);
  CHECK(actual.arrival_us == expected.arrival_us);
  (void)what;
}

void TestSpacedMatchesLatestEveryRead()
{
  std::printf("spaced and latest selectors agree on slot 0 at every 50 Hz read\n");
  BallSampleStore latest;
  BallSampleStore spaced(x2::d5::BallHistoryMode::kSpaced);
  // Irregular, bursty arrivals: pairs a few milliseconds apart, then gaps of 10-130 ms.  The
  // selectors must not depend on read cadence or arrival count.  `stamp_us` is the capture stamp
  // of the sample; it is also the event time here, so a 50 Hz read sees the samples that arrived
  // by that instant and nothing later.
  struct Arrival
  {
    std::int64_t stamp_us;
    double       x;
  };
  const Arrival arrivals[] = {
      {5000000, 0.00}, {5003000, 0.01}, {5007000, 0.02}, {5040000, 0.03}, {5041000, 0.04},
      {5045000, 0.05}, {5120000, 0.06}, {5120500, 0.07}, {5200000, 0.08}, {5200100, 0.09},
      {5260000, 0.10}, {5330000, 0.11}, {5333000, 0.12}, {5400000, 0.13}, {5460000, 0.14},
      {5461000, 0.15}, {5462000, 0.16}, {5540000, 0.17}, {5700000, 0.18}, {5701000, 0.19},
  };
  std::size_t next_arrival = 0;
  for (std::int64_t read_us = 5000000; read_us <= 6000000; read_us += 20000) {
    while (next_arrival < sizeof(arrivals) / sizeof(arrivals[0]) &&
           arrivals[next_arrival].stamp_us <= read_us) {
      const Arrival& arrival = arrivals[next_arrival];
      CHECK(latest.Accept(Sample(arrival.x, 0.2, 0.3, arrival.stamp_us)) ==
            BallAcceptOutcome::kAccepted);
      CHECK(spaced.Accept(Sample(arrival.x, 0.2, 0.3, arrival.stamp_us)) ==
            BallAcceptOutcome::kAccepted);
      ++next_arrival;
    }
    if (next_arrival == 0) {
      CHECK(!latest.HasValue());
      CHECK(!spaced.HasValue());
      continue;
    }

    // Slot 0 is the same sample and the same age on every read, whether a message arrived since
    // the previous read or the read falls inside a 10-130 ms gap.
    BallObservation latest_sample;
    BallObservation spaced_sample;
    std::string reason;
    CHECK(latest.Latest(&latest_sample, &reason));
    CHECK(spaced.Latest(&spaced_sample, &reason));
    CheckSameEstimate(spaced_sample, latest_sample, "the latest read agrees");

    BallObservationHistory latest_history;
    BallObservationHistory spaced_history;
    CHECK(latest.History(&latest_history, read_us, &reason));
    CHECK(spaced.History(&spaced_history, read_us, &reason));
    CHECK(spaced_history.count == 3);
    CheckSameEstimate(spaced_history.entries[0].estimate, latest_sample, "spaced slot 0");
    CheckSameEstimate(latest_history.entries[0].estimate, latest_sample, "latest slot 0");
    CHECK(spaced_history.entries[0].age_s == latest_history.entries[0].age_s);
  }
  CHECK(next_arrival == sizeof(arrivals) / sizeof(arrivals[0]));
}

void TestSpacedExactTargets()
{
  std::printf("a sample exactly 60/120 ms old is selected, with its true age\n");
  BallSampleStore spaced(x2::d5::BallHistoryMode::kSpaced);
  BallObservationHistory history;
  std::string reason;
  CHECK(spaced.Accept(Sample(0.1, 0.0, 0.0, 4880000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.Accept(Sample(0.2, 0.0, 0.0, 4940000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.Accept(Sample(0.3, 0.0, 0.0, 5000000)) == BallAcceptOutcome::kAccepted);

  CHECK(spaced.History(&history, 9000000, &reason) && history.count == 3);
  CHECK_NEAR(history.entries[0].estimate.point_m[0], 0.3, 0.0);
  CHECK_NEAR(history.entries[1].estimate.point_m[0], 0.2, 0.0);
  CHECK_NEAR(history.entries[2].estimate.point_m[0], 0.1, 0.0);
  CHECK(history.entries[1].estimate.capture_stamp_us == 4940000);
  CHECK(history.entries[2].estimate.capture_stamp_us == 4880000);
  // Ages are true capture-to-read latencies, not target offsets: 4.00, 4.06 and 4.12 s.
  CHECK_NEAR(history.entries[0].age_s, 4.00, 1e-9);
  CHECK_NEAR(history.entries[1].age_s, 4.06, 1e-9);
  CHECK_NEAR(history.entries[2].age_s, 4.12, 1e-9);
}

void TestSpacedBetweenTargets()
{
  std::printf("between targets, the newest sample at or before the target wins\n");
  BallSampleStore spaced(x2::d5::BallHistoryMode::kSpaced);
  BallObservationHistory history;
  std::string reason;
  // Targets from the latest 5.000 s are 4.940 s and 4.880 s.  The 4.959999 s sample is newer than
  // the first target, so it cannot fill slot 1; the 4.900 s sample is the first at or before it.
  CHECK(spaced.Accept(Sample(1.0, 0.0, 0.0, 4870000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.Accept(Sample(2.0, 0.0, 0.0, 4900000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.Accept(Sample(3.0, 0.0, 0.0, 4959999)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.Accept(Sample(4.0, 0.0, 0.0, 5000000)) == BallAcceptOutcome::kAccepted);

  CHECK(spaced.History(&history, 9000000, &reason) && history.count == 3);
  CHECK(history.entries[0].estimate.sample_seq == 4);
  CHECK(history.entries[1].estimate.sample_seq == 2);
  CHECK(history.entries[2].estimate.sample_seq == 1);
  CHECK(history.entries[1].estimate.capture_stamp_us == 4900000);
  CHECK(history.entries[2].estimate.capture_stamp_us == 4870000);
}

void TestSpacedWarmupAndFallback()
{
  std::printf("empty refuses; warmup and gaps repeat the oldest retained sample\n");
  BallSampleStore spaced(x2::d5::BallHistoryMode::kSpaced);
  BallObservationHistory history;
  BallObservation latest;
  std::string reason;

  CHECK(!spaced.History(&history, 9000000, &reason));
  CHECK(reason == "ball_observation.no_estimate_yet");

  // One sample: all three slots are that sample, with one true age and no invented timestamp.
  CHECK(spaced.Accept(Sample(0.7, 0.8, 0.9, 5000000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.History(&history, 9000000, &reason) && history.count == 3);
  for (int slot = 0; slot < 3; ++slot) {
    CHECK(history.entries[static_cast<std::size_t>(slot)].estimate.sample_seq == 1);
    CHECK(history.entries[static_cast<std::size_t>(slot)].estimate.capture_stamp_us == 5000000);
    CHECK_NEAR(history.entries[static_cast<std::size_t>(slot)].age_s, 4.0, 1e-9);
  }

  // A second sample 10 ms later is the latest; both targets miss and the oldest sample repeats.
  CHECK(spaced.Accept(Sample(0.6, 0.8, 0.9, 5010000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.History(&history, 9000000, &reason) && history.count == 3);
  CHECK(history.entries[0].estimate.sample_seq == 2);
  CHECK(history.entries[1].estimate.sample_seq == 1);
  CHECK(history.entries[2].estimate.sample_seq == 1);

  // A later read re-ages the same selections; it does not invent a sample or move the selection.
  BallObservationHistory later;
  CHECK(spaced.History(&later, 9500000, &reason));
  CHECK(later.entries[0].estimate.sample_seq == 2);
  CHECK(later.entries[1].estimate.sample_seq == 1);
  CHECK(later.entries[2].estimate.sample_seq == 1);
  CHECK_NEAR(later.entries[0].age_s - history.entries[0].age_s, 0.5, 1e-9);
  CHECK_NEAR(later.entries[1].age_s - history.entries[1].age_s, 0.5, 1e-9);
  CHECK_NEAR(later.entries[2].age_s - history.entries[2].age_s, 0.5, 1e-9);
}

void TestSpacedGapRepeats()
{
  std::printf("a long stream gap makes both later slots repeat the same older sample\n");
  BallSampleStore spaced(x2::d5::BallHistoryMode::kSpaced);
  BallObservationHistory history;
  std::string reason;
  CHECK(spaced.Accept(Sample(0.1, 0.0, 0.0, 4000000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.Accept(Sample(0.2, 0.0, 0.0, 4500000)) == BallAcceptOutcome::kAccepted);

  CHECK(spaced.History(&history, 9000000, &reason) && history.count == 3);
  CHECK(history.entries[0].estimate.sample_seq == 2);
  CHECK(history.entries[1].estimate.sample_seq == 1);
  CHECK(history.entries[2].estimate.sample_seq == 1);
  CHECK(history.entries[1].estimate.capture_stamp_us == 4000000);
  CHECK(history.entries[2].estimate.capture_stamp_us == 4000000);
}

void TestSpacedRejectedRows()
{
  std::printf("refused candidates never enter the spaced ring\n");
  BallSampleStore spaced(x2::d5::BallHistoryMode::kSpaced);
  BallObservationHistory history;
  std::string reason;
  CHECK(spaced.Accept(Sample(0.1, 0.0, 0.0, 5000000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.Accept(Sample(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 5001000)) ==
        BallAcceptOutcome::kRejectedNonFinite);
  CHECK(spaced.Accept(Sample(9.0, 9.0, 9.0, 4999000)) ==
        BallAcceptOutcome::kRejectedStampNotNewer);

  CHECK(spaced.History(&history, 9000000, &reason) && history.count == 3);
  for (int slot = 0; slot < 3; ++slot) {
    CHECK(history.entries[static_cast<std::size_t>(slot)].estimate.sample_seq == 1);
  }
  CHECK(spaced.stats().accepted == 1);
  CHECK(spaced.stats().rejected_nonfinite == 1);
  CHECK(spaced.stats().rejected_stamp_not_newer == 1);
}

void TestSpacedRingWrapAndBoundedFallback()
{
  std::printf("the 64-entry ring wraps; a target older than it falls back to its oldest sample\n");
  BallSampleStore spaced(x2::d5::BallHistoryMode::kSpaced);
  BallObservationHistory history;
  std::string reason;
  constexpr std::int64_t kBaseUs = 5000000;
  constexpr int kAccepted = 70;
  for (int i = 0; i < kAccepted; ++i) {
    CHECK(spaced.Accept(Sample(static_cast<double>(i), 0.0, 0.0, kBaseUs + i * 1000)) ==
          BallAcceptOutcome::kAccepted);
  }
  // Latest 5.069 s.  The 60 ms target 5.009 s is index 9.  The 120 ms target 4.949 s is older than
  // the retained window, whose oldest entry is index 6 (64 entries: 6..69), so slot 2 falls back to
  // that oldest sample.  The expired samples 0..5 cannot reappear.
  CHECK(spaced.History(&history, 9000000, &reason) && history.count == 3);
  CHECK(history.entries[0].estimate.sample_seq == 70);
  CHECK(history.entries[1].estimate.sample_seq == 10);
  CHECK(history.entries[1].estimate.capture_stamp_us == kBaseUs + 9000);
  CHECK(history.entries[2].estimate.sample_seq == 7);
  CHECK(history.entries[2].estimate.capture_stamp_us == kBaseUs + 6000);
}

void TestSpacedResetAndEpoch()
{
  std::printf("reset and a capture-stamp epoch clear the spaced retention\n");
  BallSampleStore spaced(x2::d5::BallHistoryMode::kSpaced);
  BallObservationHistory history;
  BallObservation latest;
  std::string reason;
  CHECK(spaced.Accept(Sample(0.1, 0.0, 0.0, 5000000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.Accept(Sample(0.2, 0.0, 0.0, 5020000)) == BallAcceptOutcome::kAccepted);

  spaced.ResetHistory();
  CHECK(!spaced.HasValue());
  CHECK(!spaced.Latest(&latest, &reason));
  CHECK(reason == "ball_observation.no_estimate_yet");
  CHECK(!spaced.History(&history, 9000000, &reason));
  // Ordering survives: a sample from before the reset is refused.
  CHECK(spaced.Accept(Sample(9.0, 9.0, 9.0, 5010000)) ==
        BallAcceptOutcome::kRejectedStampNotNewer);
  CHECK(spaced.Accept(Sample(0.3, 0.0, 0.0, 5030000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.History(&history, 9000000, &reason) && history.count == 3);
  for (int slot = 0; slot < 3; ++slot) {
    CHECK(history.entries[static_cast<std::size_t>(slot)].estimate.sample_seq == 3);
  }

  // A >1 s backwards capture stamp is a publisher epoch; both selectors drop all old samples.
  BallSampleStore epoch(x2::d5::BallHistoryMode::kSpaced);
  CHECK(epoch.Accept(Sample(0.1, 0.0, 0.0, 5000000)) == BallAcceptOutcome::kAccepted);
  CHECK(epoch.Accept(Sample(0.2, 0.0, 0.0, 5020000)) == BallAcceptOutcome::kAccepted);
  CHECK(epoch.Accept(Sample(0.3, 0.0, 0.0, 5040000)) == BallAcceptOutcome::kAccepted);
  CHECK(epoch.Accept(Sample(0.4, 0.0, 0.0, 2000000)) ==
        BallAcceptOutcome::kAcceptedNewEpoch);
  CHECK(epoch.History(&history, 9000000, &reason) && history.count == 3);
  for (int slot = 0; slot < 3; ++slot) {
    CHECK(history.entries[static_cast<std::size_t>(slot)].estimate.sample_seq == 4);
  }
  CHECK(epoch.Accept(Sample(0.5, 0.0, 0.0, 2020000)) == BallAcceptOutcome::kAccepted);
  CHECK(epoch.History(&history, 9000000, &reason) && history.count == 3);
  CHECK(history.entries[0].estimate.sample_seq == 5);
  CHECK(history.entries[1].estimate.sample_seq == 4);
  CHECK(history.entries[2].estimate.sample_seq == 4);
}

void TestSpacedStreamEpoch()
{
  std::printf("a mocap frame-id restart cuts spaced retention, and is a no-op for latest-three\n");
  BallSampleStore spaced(x2::d5::BallHistoryMode::kSpaced);
  BallObservationHistory history;
  std::string reason;
  CHECK(spaced.Accept(Sample(0.1, 0.0, 0.0, 5000000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.Accept(Sample(0.2, 0.0, 0.0, 5020000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.Accept(Sample(0.3, 0.0, 0.0, 5040000)) == BallAcceptOutcome::kAccepted);

  spaced.NoteStreamEpoch();
  CHECK(spaced.History(&history, 9000000, &reason) && history.count == 3);
  for (int slot = 0; slot < 3; ++slot) {
    CHECK(history.entries[static_cast<std::size_t>(slot)].estimate.sample_seq == 3);
  }

  // The next accepted sample starts the new stream alone: the held sample 3 is gone from the ring.
  CHECK(spaced.Accept(Sample(0.4, 0.0, 0.0, 5060000)) == BallAcceptOutcome::kAccepted);
  CHECK(spaced.History(&history, 9000000, &reason) && history.count == 3);
  CHECK(history.entries[0].estimate.sample_seq == 4);
  CHECK(history.entries[1].estimate.sample_seq == 4);
  CHECK(history.entries[2].estimate.sample_seq == 4);

  // The shipped selector is untouched by the same event.
  BallSampleStore latest;
  CHECK(latest.Accept(Sample(0.1, 0.0, 0.0, 5000000)) == BallAcceptOutcome::kAccepted);
  CHECK(latest.Accept(Sample(0.2, 0.0, 0.0, 5020000)) == BallAcceptOutcome::kAccepted);
  CHECK(latest.Accept(Sample(0.3, 0.0, 0.0, 5040000)) == BallAcceptOutcome::kAccepted);
  latest.NoteStreamEpoch();
  CHECK(latest.History(&history, 9000000, &reason) && history.count == 3);
  CHECK(history.entries[0].estimate.sample_seq == 3);
  CHECK(history.entries[1].estimate.sample_seq == 2);
  CHECK(history.entries[2].estimate.sample_seq == 1);
}

}  // namespace

int main()
{
  TestFirstAccept();
  TestRefusals();
  TestEpochRestart();
  TestHistoryRetention();
  TestAgeRules();
  TestResetHistory();
  TestSpacedMatchesLatestEveryRead();
  TestSpacedExactTargets();
  TestSpacedBetweenTargets();
  TestSpacedWarmupAndFallback();
  TestSpacedGapRepeats();
  TestSpacedRejectedRows();
  TestSpacedRingWrapAndBoundedFallback();
  TestSpacedResetAndEpoch();
  TestSpacedStreamEpoch();

  std::printf("ball sample store tests: assertions=%d failures=%d\n", g_assertions, g_failures);
  return g_failures == 0 ? 0 : 1;
}
