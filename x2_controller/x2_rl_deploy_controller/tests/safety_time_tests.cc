// ROS-free tests for the strong safety time values and typed action watchdog entry points.

#include <atomic>
#include <cstdio>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "x2_rl_deploy_controller/safety_supervisor.h"
#include "x2_rl_deploy_controller/safety_time.h"
#include "test_support.h"

using x2_test::g_assertions;
using x2_test::g_failures;

namespace
{

template <typename T, typename = void>
struct HasDivisionByInteger : std::false_type
{
};

template <typename T>
struct HasDivisionByInteger<T, std::void_t<decltype(std::declval<T>() / 1000LL)>> : std::true_type
{
};
}  // namespace

int main()
{
  using safety_time::MonotonicTimeMs;
  using safety_time::MonotonicTimeUs;
  using safety_time::ToMilliseconds;

  // Explicit constructors are usable by a clock binding, but bare integers cannot silently
  // satisfy either type.  The time values also have no arithmetic that can hide a unit change.
  CHECK((std::is_constructible_v<MonotonicTimeUs, long long>));
  CHECK((std::is_constructible_v<MonotonicTimeMs, long long>));
  CHECK((!std::is_convertible_v<long long, MonotonicTimeUs>));
  CHECK((!std::is_convertible_v<long long, MonotonicTimeMs>));
  CHECK((!std::is_convertible_v<MonotonicTimeUs, MonotonicTimeMs>));
  CHECK(!HasDivisionByInteger<MonotonicTimeMs>::value);

  // These exact values catch seconds, factor-of-1000-up, and factor-of-1000-down reverts.
  CHECK(ToMilliseconds(MonotonicTimeUs(100000)).count() == 100);
  CHECK(ToMilliseconds(MonotonicTimeUs(1000000)).count() == 1000);
  CHECK(ToMilliseconds(MonotonicTimeUs(100123)).count() == 100);

  // The typed overload delegates to the unchanged watchdog arithmetic and latch semantics.
  SafetySupervisor typed;
  SafetySupervisor::Thresholds thresholds;
  thresholds.action_timeout_ms = 100;
  typed.SetThresholds(thresholds);
  typed.MarkAction(ToMilliseconds(MonotonicTimeUs(250000)));
  CHECK(typed.CheckAction(MonotonicTimeMs(350), true));
  CHECK(!typed.CheckAction(MonotonicTimeMs(351), true));
  CHECK(typed.latched());
  CHECK(typed.reason() == "action_stale");

  // The legacy untyped API remains callable with the original signature.
  SafetySupervisor legacy;
  legacy.SetThresholds(thresholds);
  legacy.MarkAction(1000LL);
  CHECK(legacy.CheckAction(1100LL, true));
  CHECK(!legacy.CheckAction(1101LL, true));

  // Regression for the pre-G5 call site in HardwareRuntime::ControlLoop.  The publish loop holds
  // `now_ms` (monotonic milliseconds, from NowUs()/1000) and MarkAction stores milliseconds, but
  // the RL branch passed `now_ms / 1000` to CheckAction.  The age was therefore a large NEGATIVE
  // number: the 100 ms limit could never be exceeded and the watchdog never latched after the
  // first accepted action.  These two cases use one realistic uptime and prove both halves.
  {
    const long long uptime_ms = 5400000LL;  // 90 minutes of monotonic uptime
    SafetySupervisor shipped;
    shipped.SetThresholds(thresholds);
    shipped.MarkAction(safety_time::ToMilliseconds(MonotonicTimeUs(uptime_ms * 1000LL - 101000LL)));
    // The repaired call: 101 ms since the last accepted action must latch.
    CHECK(!shipped.CheckAction(MonotonicTimeMs(uptime_ms), true));
    CHECK(shipped.latched());
    CHECK(shipped.reason() == "action_stale");

    SafetySupervisor pre_fix;
    pre_fix.SetThresholds(thresholds);
    pre_fix.MarkAction(safety_time::ToMilliseconds(MonotonicTimeUs(uptime_ms * 1000LL - 101000LL)));
    // The pre-fix call: the same 101 ms stall expressed as seconds never reaches the limit, and
    // neither does a whole second.  Asserting this keeps the failure mode documented: a future
    // refactor that reintroduces the division fails here instead of silently disarming the
    // watchdog.
    CHECK(pre_fix.CheckAction(uptime_ms / 1000LL, true));
    CHECK(pre_fix.CheckAction(uptime_ms / 1000LL + 1LL, true));
    CHECK(!pre_fix.latched());

    // The opposite scoping mistake is loud, not silent: a milliseconds value handed to a
    // seconds-style caller reads as an age of about 1.5 hours and latches immediately.
    SafetySupervisor mis_scaled;
    mis_scaled.SetThresholds(thresholds);
    mis_scaled.MarkAction(0LL);
    CHECK(!mis_scaled.CheckAction(uptime_ms, true));
    CHECK(mis_scaled.latched());
  }

  // ------------------------------------------------------ cross-thread supervision ---------
  // The runtime calls the supervisor from four threads: the ROS executor thread (MarkSensor /
  // MarkJoy in the subscription callbacks), the inference thread (MarkAction through the
  // PolicyManager mark_action hook), the 500 Hz control loop (Check*/Worst*AgeUs /
  // StaleNonCriticalGroups/MarkTilt/CheckTilt) and the keyboard/status thread (latched /
  // reason / detail / tilt).  These tests reproduce that shape.  Their assertions are
  // invariants that hold for every interleaving, so they are deterministic (no timing to
  // flake) and meaningful in Release/NDEBUG (CHECK never compiles out).
  {
    // Pre-registration mirrors runtime start-up: register every group before the threads exist.
    // A registered group stays unarmed (never-seen semantics) until a real sample arrives, so
    // registration never fabricates a timeout and the vector cannot grow under a live reader.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 100;
    t.non_critical_sensor_timeout_ms = 500;
    t.non_critical_groups = {"arm", "chest_imu"};
    t.unmonitored_groups  = {"head"};
    safety.SetThresholds(t);
    safety.RegisterSensors({"arm", "head", "leg", "waist", "torso_imu", "chest_imu"});
    CHECK(safety.CheckSensors(1000000000LL, true));
    CHECK(!safety.latched());
    CHECK(safety.WorstSensorAgeUs(1000000000LL) == -1);
    CHECK(safety.WorstCriticalSensorAgeUs(1000000000LL) == -1);
    CHECK(safety.StaleNonCriticalGroups(1000000000LL).empty());
  }
  {
    // Registration is idempotent and never re-arms or rewrites a live source.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 100;
    safety.SetThresholds(t);
    safety.RegisterSensor("leg");
    safety.MarkSensor("leg", 1000);
    safety.RegisterSensor("leg");            // must not clear the sample or the arm flag
    CHECK(safety.CheckSensors(1100, true));  // exactly 100 ms: allowed
    CHECK(!safety.CheckSensors(1101, true)); // 101 ms: latched
    CHECK(safety.latched());
    CHECK(safety.reason() == "sensor_stale");
    CHECK(safety.detail().find("leg") != std::string::npos);
  }
  {
    // The 100/101 ms boundaries and the per-watchdog comparison operators.
    SafetySupervisor sensor;
    SafetySupervisor::Thresholds ts;
    ts.sensor_timeout_ms = 100;
    sensor.SetThresholds(ts);
    sensor.MarkSensor("leg", 1000);
    CHECK(sensor.CheckSensors(1100, true));  // age == limit: allowed
    CHECK(!sensor.CheckSensors(1101, true)); // age == limit + 1: latched
    CHECK(sensor.reason() == "sensor_stale");
    CHECK(sensor.detail().find("101 ms") != std::string::npos);

    SafetySupervisor action;
    SafetySupervisor::Thresholds ta;
    ta.action_timeout_ms = 100;
    action.SetThresholds(ta);
    action.MarkAction(1000);
    CHECK(action.CheckAction(1100, true));  // 100 ms: allowed
    CHECK(!action.CheckAction(1101, true)); // 101 ms: latched
    CHECK(action.reason() == "action_stale");

    SafetySupervisor gap;
    SafetySupervisor::Thresholds tg;
    tg.loop_gap_latch_ms = 100;
    gap.SetThresholds(tg);
    CHECK(gap.CheckLoopGap(1000, true));  // first tick arms the gap watchdog
    CHECK(gap.CheckLoopGap(1100, true));  // 100 ms gap: allowed
    CHECK(!gap.CheckLoopGap(1201, true)); // 101 ms gap: latched
    CHECK(gap.reason() == "loop_gap");

    SafetySupervisor joy;
    SafetySupervisor::Thresholds tj;
    tj.joy_timeout_ms = 1000;
    joy.SetThresholds(tj);
    joy.MarkJoy(1000);
    CHECK(joy.CheckJoy(2000, true));  // 1000 ms: allowed
    CHECK(!joy.CheckJoy(2001, true)); // 1001 ms: latched
    CHECK(joy.reason() == "joy_timeout");

    SafetySupervisor noncritical;
    SafetySupervisor::Thresholds tn;
    tn.sensor_timeout_ms = 100;
    tn.non_critical_sensor_timeout_ms = 500;
    tn.non_critical_groups = {"arm"};
    noncritical.SetThresholds(tn);
    noncritical.MarkSensor("arm", 1000);
    CHECK(noncritical.StaleNonCriticalGroups(1500).empty());  // exactly 500 ms: not reported
    const auto stale_501 = noncritical.StaleNonCriticalGroups(1501);
    CHECK(stale_501.size() == 1 && stale_501[0].second == 501);
    CHECK(!noncritical.latched());  // reported, never latched
  }
  {
    // Concurrent sensor freshness.  The ROS executor thread marks every group while the control
    // loop and the status reader scan the vector.  Every mark uses the same timestamp, so no
    // timeout can legitimately fire: any latch here is a torn read.  The same shape grows the
    // unregistered-vector path in the legacy test below; ThreadSanitizer reports either race.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.sensor_timeout_ms = 100;
    t.non_critical_sensor_timeout_ms = 500;
    t.non_critical_groups = {"arm", "chest_imu"};
    t.unmonitored_groups  = {"head"};
    safety.SetThresholds(t);
    const std::vector<std::string> groups = {"arm", "head", "leg", "waist", "torso_imu", "chest_imu"};
    safety.RegisterSensors(groups);  // production pattern: register before threads

    const long long   now_ms = 1000;
    std::atomic<bool> stop{false};
    std::atomic<long long> reader_iterations{0};
    std::atomic<bool> spurious_latch{false};

    std::vector<std::thread> producers;
    for (const std::string &group : groups) {
      producers.emplace_back([&safety, &stop, group, now_ms]() {
        while (!stop.load(std::memory_order_relaxed)) safety.MarkSensor(group, now_ms);
      });
    }
    std::vector<std::thread> readers;
    for (int r = 0; r < 3; ++r) {
      readers.emplace_back([&]() {
        while (!stop.load(std::memory_order_relaxed)) {
          if (!safety.CheckSensors(now_ms, true)) spurious_latch.store(true);
          (void)safety.StaleNonCriticalGroups(now_ms);
          (void)safety.WorstSensorAgeUs(now_ms);
          (void)safety.WorstCriticalSensorAgeUs(now_ms);
          if (safety.latched()) spurious_latch.store(true);
          reader_iterations.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    while (reader_iterations.load(std::memory_order_relaxed) < 30000) std::this_thread::yield();
    stop.store(true, std::memory_order_relaxed);
    for (std::thread &th : producers) th.join();
    for (std::thread &th : readers) th.join();

    CHECK(!spurious_latch.load());
    CHECK(!safety.latched());
    CHECK(safety.WorstSensorAgeUs(now_ms) == 0);
    CHECK(safety.WorstCriticalSensorAgeUs(now_ms) == 0);
    CHECK(safety.StaleNonCriticalGroups(now_ms).empty());
  }
  {
    // Legacy path: a group that was never pre-registered still grows the vector on its first
    // sample.  A reader iterating the vector concurrently must not observe corrupt state.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    safety.SetThresholds(t);
    const long long   now_ms = 5000;
    std::atomic<bool> stop{false};
    std::thread reader([&]() {
      while (!stop.load(std::memory_order_relaxed)) {
        (void)safety.WorstSensorAgeUs(now_ms);
        (void)safety.CheckSensors(now_ms, false);  // observe-only: cannot latch
      }
    });
    for (int i = 0; i < 500; ++i) safety.MarkSensor("late_" + std::to_string(i), now_ms);
    stop.store(true, std::memory_order_relaxed);
    reader.join();
    CHECK(!safety.latched());
    CHECK(safety.WorstSensorAgeUs(now_ms) == 0);
  }
  {
    // Concurrent action freshness: the inference thread re-marks the accepted action while the
    // control loop checks it.  The age is always 50 ms, so a latch here is a race.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.action_timeout_ms = 100;
    safety.SetThresholds(t);
    const long long   now_ms = 2000;
    safety.MarkAction(now_ms);  // the first accepted action arms the watchdog
    std::atomic<bool> stop{false};
    std::atomic<bool> spurious_latch{false};
    std::thread inference([&]() {
      while (!stop.load(std::memory_order_relaxed)) safety.MarkAction(now_ms);
    });
    for (int i = 0; i < 30000; ++i) {
      if (!safety.CheckAction(now_ms + 50, true)) spurious_latch.store(true);
    }
    stop.store(true, std::memory_order_relaxed);
    inference.join();
    CHECK(!spurious_latch.load());
    CHECK(!safety.latched());
    // Boundary after the producer stops: 100 ms is allowed, 101 ms latches.
    CHECK(safety.CheckAction(now_ms + 100, true));
    CHECK(!safety.CheckAction(now_ms + 101, true));
    CHECK(safety.latched() && safety.reason() == "action_stale");
    // A late sample cannot clear the latch.
    safety.MarkAction(now_ms + 5000);
    CHECK(safety.latched());
  }
  {
    // Concurrent /joy freshness across the subscription callback and the control loop.
    SafetySupervisor safety;
    SafetySupervisor::Thresholds t;
    t.joy_timeout_ms = 1000;
    safety.SetThresholds(t);
    const long long   now_ms = 3000;
    safety.MarkJoy(now_ms);
    std::atomic<bool> stop{false};
    std::atomic<bool> spurious_latch{false};
    std::thread joy_sub([&]() {
      while (!stop.load(std::memory_order_relaxed)) safety.MarkJoy(now_ms);
    });
    for (int i = 0; i < 30000; ++i) {
      if (!safety.CheckJoy(now_ms + 500, true)) spurious_latch.store(true);
    }
    stop.store(true, std::memory_order_relaxed);
    joy_sub.join();
    CHECK(!spurious_latch.load());
    CHECK(!safety.latched());
    CHECK(safety.CheckJoy(now_ms + 1000, true));
    CHECK(!safety.CheckJoy(now_ms + 1001, true));
    CHECK(safety.latched() && safety.reason() == "joy_timeout");
  }
  {
    // Concurrent latch publication.  Every writer offers a matching "r:<k>"/"d:<k>" pair, and
    // every reader that observes latched() == true must see one complete, self-consistent pair:
    // the winning reason and detail always come from the same writer.  Publishing the flag
    // before the strings would let a reader see latched() == true with an empty or stale pair.
    bool inconsistent = false;
    for (int round = 0; round < 200 && !inconsistent; ++round) {
      SafetySupervisor safety;
      std::atomic<bool> reader_bad{false};
      std::vector<std::thread> readers;
      for (int r = 0; r < 3; ++r) {
        readers.emplace_back([&safety, &reader_bad]() {
          for (long long spin = 0; spin < 50000000LL; ++spin) {
            if (!safety.latched()) {
              std::this_thread::yield();
              continue;
            }
            const std::string reason = safety.reason();
            const std::string detail = safety.detail();
            const bool complete = reason.size() > 2 && detail.size() > 2 &&
                                  reason.compare(0, 2, "r:") == 0 && detail.compare(0, 2, "d:") == 0 &&
                                  reason.substr(2) == detail.substr(2);
            if (!complete) reader_bad.store(true);
            return;
          }
        });
      }
      std::vector<std::thread> writers;
      for (int k = 0; k < 4; ++k) {
        writers.emplace_back([&safety, k]() { safety.Latch("r:" + std::to_string(k), "d:" + std::to_string(k)); });
      }
      for (std::thread &th : writers) th.join();
      for (std::thread &th : readers) th.join();
      CHECK(safety.latched());
      const std::string reason = safety.reason();
      const std::string detail = safety.detail();
      CHECK(reason.compare(0, 2, "r:") == 0);
      CHECK(detail.compare(0, 2, "d:") == 0);
      CHECK(reason.substr(2) == detail.substr(2));
      if (reader_bad.load()) inconsistent = true;
    }
    CHECK(!inconsistent);
  }
  {
    // Exactly one concurrent latch wins, and no later call overwrites the winning pair.
    SafetySupervisor safety;
    std::vector<std::thread> writers;
    for (int k = 0; k < 8; ++k) {
      writers.emplace_back([&safety, k]() { safety.Latch("r:" + std::to_string(k), "d:" + std::to_string(k)); });
    }
    for (std::thread &th : writers) th.join();
    CHECK(safety.latched());
    const std::string reason = safety.reason();
    const std::string detail = safety.detail();
    CHECK(reason.substr(2) == detail.substr(2));  // the pair comes from one writer
    CHECK(reason.size() == 3);
    safety.Latch("r:99", "d:99");
    CHECK(safety.reason() == reason && safety.detail() == detail);
  }

  std::printf("safety_time_tests: assertions=%d failures=%d\n", g_assertions, g_failures);
  return g_failures == 0 ? 0 : 1;
}