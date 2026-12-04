// Unit tests for the Stage A hardware root-state provider.
//
// The provider subscribes through an rclcpp node, so these tests run one in-process
// publisher node and one in-process consumer node on a single-threaded executor: no external
// graph, no robot, no HAL.  Each case publishes the estimator's two topics itself, so the
// exact rejected cases (stale, delayed, future, non-finite, duplicate, not ready, expired
// diagnostics) are reproducible.
//
// The odometry header stamp is measured against the consumer node's ROS clock, which is the
// clock the provider reads.  Every stamp here is therefore built from that same clock, and
// the earlier epoch-relative constants (1.0 s, 2.0 s) would now be correctly refused as
// delayed sensor samples.
//
// Build: x2_hardware_state_provider_tests (see CMakeLists.txt).

#include "x2_rl_deploy_controller/hardware_state_provider.h"

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>

namespace {

int g_checks = 0;
int g_failures = 0;

void Check(bool condition, const std::string& what)
{
  ++g_checks;
  std::printf("  [%s] %s\n", condition ? "PASS" : "FAIL", what.c_str());
  if (!condition) { ++g_failures; }
}

void CheckNear(double actual, double expected, double tolerance, const std::string& what)
{
  const bool ok = std::abs(actual - expected) <= tolerance;
  Check(ok, ok ? what : what + " (got " + std::to_string(actual) + ", expected " +
                             std::to_string(expected) + ")");
}

void CheckEq(const std::string& actual, const std::string& expected, const std::string& what)
{
  const bool ok = actual == expected;
  Check(ok, ok ? what : what + " (got '" + actual + "', expected '" + expected + "')");
}

bool Contains(const std::string& haystack, const std::string& needle)
{
  return haystack.find(needle) != std::string::npos;
}

rclcpp::QoS TestQos()
{
  // The estimator publishes RELIABLE/VOLATILE; the provider subscribes with the same profile.
  return rclcpp::QoS(rclcpp::KeepLast(10));
}

constexpr std::int64_t kNanosecondsPerSecond = 1000000000LL;

nav_msgs::msg::Odometry MakeOdometry(double x, double y, double vx, double vy, double yaw,
                                     double yaw_rate, std::int64_t stamp_ns)
{
  nav_msgs::msg::Odometry msg;
  msg.header.stamp.sec = static_cast<std::int32_t>(stamp_ns / kNanosecondsPerSecond);
  msg.header.stamp.nanosec = static_cast<std::uint32_t>(stamp_ns % kNanosecondsPerSecond);
  msg.header.frame_id = "world_uwb";
  msg.child_frame_id = "pelvis";
  msg.pose.pose.position.x = x;
  msg.pose.pose.position.y = y;
  msg.pose.pose.position.z = 0.0;  // the node's contract: z is 0, not a height
  msg.pose.pose.orientation.x = 0.0;  // the node publishes yaw only
  msg.pose.pose.orientation.y = 0.0;
  msg.pose.pose.orientation.z = std::sin(yaw * 0.5);
  msg.pose.pose.orientation.w = std::cos(yaw * 0.5);
  msg.twist.twist.linear.x = vx;
  msg.twist.twist.linear.y = vy;
  msg.twist.twist.linear.z = 0.0;
  msg.twist.twist.angular.z = yaw_rate;
  msg.pose.covariance[0] = 0.0025;  // sigma_x = 0.05
  msg.pose.covariance[7] = 0.0100;  // sigma_y = 0.10
  msg.pose.covariance[14] = 1e6;    // the node's LARGE_VARIANCE for an unestimated channel
  msg.twist.covariance[0] = 0.0400; // sigma_vx = 0.20
  msg.twist.covariance[7] = 0.0900; // sigma_vy = 0.30
  msg.twist.covariance[14] = 1e6;
  return msg;
}

std::string MakeDiagnostics(bool ready)
{
  // Shape and key set of root_state_kf_node.publish_diagnostics (json.dumps, sort_keys=True).
  // yaw_uwb_deg is present on purpose: a scanner that matched substrings instead of quoted
  // keys would read it as psi_deg.
  return std::string("{\"bias\": [0.001, -0.002], \"consumers\": 1, \"counts\": {\"escapes\": 0, "
                     "\"imu\": 1200, \"rejected\": 0, \"updates\": 12, \"uwb\": 12}, "
                     "\"elapsed_s\": 24.0, \"initialised\": true, \"nis_mean_20\": 0.9, "
                     "\"published\": 1200, \"psi_deg\": 2.5, \"psi_sigma_deg\": 1.5, \"ready\": ") +
         (ready ? "true" : "false") +
         ", \"sigma_v\": [0.01, 0.02], \"state\": [1.5, -0.25, 0.4, -0.1], \"yaw_uwb_deg\": 17.2}";
}

/// One estimator topic pair plus the executor that runs both nodes.
struct EstimatorFixture
{
  EstimatorFixture(const std::string& name, const std::string& odometry_topic,
                   const std::string& diagnostics_topic)
      : publisher_node(std::make_shared<rclcpp::Node>(name + "_estimator")),
        consumer_node(std::make_shared<rclcpp::Node>(name + "_consumer")),
        odometry_topic(odometry_topic),
        diagnostics_topic(diagnostics_topic)
  {
    odometry_pub = publisher_node->create_publisher<nav_msgs::msg::Odometry>(odometry_topic, TestQos());
    diagnostics_pub = publisher_node->create_publisher<std_msgs::msg::String>(diagnostics_topic, TestQos());
    executor.add_node(publisher_node);
    executor.add_node(consumer_node);
  }

  x2::d5::HardwareRootStateConfig Config(std::int64_t max_age_us, bool require_ready) const
  {
    x2::d5::HardwareRootStateConfig config;
    config.configured = true;
    config.odometry_topic = odometry_topic;
    config.diagnostics_topic = diagnostics_topic;
    config.max_age_us = max_age_us;
    config.require_ready = require_ready;
    return config;
  }

  /// The consumer node's ROS clock, which is the domain the provider ages the sensor stamp in.
  std::int64_t NowNs() const { return consumer_node->get_clock()->now().nanoseconds(); }

  void PublishOdometry(const nav_msgs::msg::Odometry& message) { odometry_pub->publish(message); }
  void PublishDiagnostics(const std::string& json)
  {
    std_msgs::msg::String message;
    message.data = json;
    diagnostics_pub->publish(message);
  }

  /// Republish and spin until the predicate holds.  VOLATILE durability drops a sample
  /// published before the discovery handshake completes, so every retry publishes again; an
  /// identical republish is harmless because the provider refuses a repeated stamp itself.
  template <typename Predicate>
  bool PublishUntil(const std::function<void()>& publish, Predicate done,
                    std::chrono::milliseconds timeout = std::chrono::seconds(5))
  {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
      publish();
      executor.spin_some();
      if (done()) { return true; }
      if (std::chrono::steady_clock::now() >= deadline) { return false; }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  }

  std::shared_ptr<rclcpp::Node> publisher_node;
  std::shared_ptr<rclcpp::Node> consumer_node;
  std::string odometry_topic;
  std::string diagnostics_topic;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry_pub;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr diagnostics_pub;
  rclcpp::executors::SingleThreadedExecutor executor;
};

void TestAcceptedSampleAndOrdering()
{
  std::printf("accepted sample, real sensor stamp, duplicate and older-stamp rejection\n");
  EstimatorFixture fixture("ordering", "/x2_test_ordering/odometry", "/x2_test_ordering/diagnostics");
  // A long limit: this case tests the clock checks and ordering, not the 100 ms bound.  The
  // fixed epoch-relative stamps of the earlier test would be correctly delayed here.
  x2::d5::HardwareStateProvider provider(fixture.consumer_node.get(),
                                        fixture.Config(30000000, true));

  x2::d5::HardwareRootState state;
  std::string reason;
  Check(!provider.Latest(&state, &reason), "no sample yet: Latest refuses");
  CheckEq(reason, "no root-state sample received yet", "no sample yet: exact reason");
  Check(provider.stats().received == 0, "no sample yet: nothing received");

  // Build the stamps from the consumer clock, with a small past offset so the first publish is
  // never ahead of the receipt clock (the default future-skew limit is 0).
  const std::int64_t base_ns = fixture.NowNs() - 5000000LL;  // 5 ms ago
  const auto first = MakeOdometry(1.5, -0.25, 0.4, -0.1, 0.3, 0.05, base_ns);
  const bool accepted = fixture.PublishUntil(
      [&] {
        fixture.PublishDiagnostics(MakeDiagnostics(true));
        fixture.PublishOdometry(first);
      },
      [&] { return provider.Latest(&state, &reason); });
  Check(accepted, "a published sample is accepted");
  CheckNear(state.x, 1.5, 1e-9, "position x from the message");
  CheckNear(state.y, -0.25, 1e-9, "position y from the message");
  CheckNear(state.vx, 0.4, 1e-9, "velocity vx from the message");
  CheckNear(state.vy, -0.1, 1e-9, "velocity vy from the message");
  CheckNear(state.yaw_rad, 0.3, 1e-6, "yaw recovered from the quaternion");
  CheckNear(state.yaw_rate_rad_s, 0.05, 1e-9, "yaw rate from the message");
  CheckNear(state.sigma_x, 0.05, 1e-9, "sigma_x is the published variance's square root");
  CheckNear(state.sigma_vy, 0.3, 1e-9, "sigma_vy is the published variance's square root");
  Check(state.ready, "ready comes from the diagnostics JSON");
  CheckNear(state.psi_deg, 2.5, 1e-9, "psi_deg from the diagnostics JSON");
  CheckNear(state.psi_sigma_deg, 1.5, 1e-9, "psi_sigma_deg from the diagnostics JSON");
  Check(state.sample_seq == 1, "first accepted sample has sequence 1");
  Check(state.sensor_stamp_ns == base_ns, "the accepted sample exposes the real odometry stamp");
  Check(state.received_ros_ns >= state.sensor_stamp_ns,
        "the ROS receipt time is not before the sensor stamp");
  Check(state.sensor_age_us >= 0 && state.sensor_age_us <= 30000000,
        "the exposed sensor age is inside the limit and non-negative");

  const auto second = MakeOdometry(2.0, -0.5, 0.6, 0.1, 0.2, 0.02, base_ns + 1000000LL);
  const bool second_accepted = fixture.PublishUntil(
      [&] { fixture.PublishOdometry(second); },
      [&] { return provider.Latest(&state, &reason) && state.sample_seq == 2; });
  Check(second_accepted, "a newer stamp is accepted");
  CheckNear(state.x, 2.0, 1e-9, "the accepted sample is the newer one");

  // Same stamp, different values: a duplicate must not be accepted.
  const std::uint64_t duplicates_before = provider.stats().rejected_duplicate;
  const auto duplicate = MakeOdometry(9.9, 9.9, 0.6, 0.1, 0.2, 0.02, base_ns + 1000000LL);
  const auto duplicate_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
  while (std::chrono::steady_clock::now() < duplicate_deadline) {
    fixture.PublishOdometry(duplicate);
    fixture.executor.spin_some();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  Check(provider.Latest(&state, &reason) && state.sample_seq == 2 && state.x == 2.0,
        "a repeated stamp is refused: the accepted sample is unchanged");
  Check(provider.stats().rejected_duplicate > duplicates_before,
        "every repeated stamp was counted as a duplicate");

  // An older stamp is a reorder, not a new sample.
  std::uint64_t duplicates_after_repeats = provider.stats().rejected_duplicate;
  const auto older = MakeOdometry(7.7, 7.7, 0.0, 0.0, 0.0, 0.0, base_ns);
  const auto reorder_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
  while (std::chrono::steady_clock::now() < reorder_deadline) {
    fixture.PublishOdometry(older);
    fixture.executor.spin_some();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  Check(provider.Latest(&state, &reason) && state.sample_seq == 2 && state.x == 2.0,
        "an older stamp is refused: the accepted sample is unchanged");
  Check(provider.stats().rejected_duplicate > duplicates_after_repeats,
        "the older stamp was refused too");
  Check(provider.stats().received >= 3, "every published odometry message was counted");
}

void TestStaleSample()
{
  std::printf("stale arrival (the operator's 100 ms limit, exercised at 30 ms)\n");
  EstimatorFixture fixture("stale", "/x2_test_stale/odometry", "/x2_test_stale/diagnostics");
  x2::d5::HardwareStateProvider provider(fixture.consumer_node.get(),
                                        fixture.Config(30000, false));

  x2::d5::HardwareRootState state;
  std::string reason;
  // Recompute the stamp on every retry: the 30 ms limit applies to the sensor stamp too, so a
  // stale fixed stamp could never be accepted.
  const bool accepted = fixture.PublishUntil(
      [&] { fixture.PublishOdometry(MakeOdometry(0.5, 0.5, 0.1, 0.1, 0.1, 0.01, fixture.NowNs())); },
      [&] { return provider.Latest(&state, &reason); });
  Check(accepted, "a fresh sample is accepted inside the 30 ms limit");

  std::this_thread::sleep_for(std::chrono::milliseconds(90));
  Check(!provider.Latest(&state, &reason), "the same sample is refused once it is old");
  const std::string prefix = "root-state sample is ";
  const std::string suffix = " ms old, limit 30 ms";
  const bool shape_ok = reason.rfind(prefix, 0) == 0 && reason.size() > prefix.size() + suffix.size() &&
                        reason.compare(reason.size() - suffix.size(), suffix.size(), suffix) == 0;
  Check(shape_ok, "stale refusal names the arrival age and the limit: '" + reason + "'");
  if (shape_ok) {
    const long reported_ms = std::stol(reason.substr(prefix.size(), reason.size() - prefix.size() - suffix.size()));
    Check(reported_ms >= 80 && reported_ms <= 2000, "the reported age is the measured age");
  }
  Check(provider.stats().rejected_stale >= 1, "the stale refusal is counted");
}

void TestSensorAgeAndFutureStamps()
{
  std::printf("sensor age: delayed and future stamps are refused by name\n");
  EstimatorFixture fixture("sensor_age", "/x2_test_sensor_age/odometry", "/x2_test_sensor_age/diagnostics");
  x2::d5::HardwareStateProvider provider(fixture.consumer_node.get(),
                                        fixture.Config(100000, false));

  x2::d5::HardwareRootState state;
  std::string reason;

  // Delayed: the message arrives now but its stamp is 500 ms behind the ROS clock.  A fixed
  // offset keeps it delayed for the whole retry window.
  const auto delayed = MakeOdometry(3.0, 3.0, 0.0, 0.0, 0.1, 0.0, fixture.NowNs() - 500000000LL);
  const bool delayed_delivered = fixture.PublishUntil(
      [&] { fixture.PublishOdometry(delayed); },
      [&] { return provider.stats().received >= 1; });
  Check(delayed_delivered, "the delayed sample reached the provider");
  Check(!provider.Latest(&state, &reason), "a delayed sensor stamp is refused");
  Check(Contains(reason, "sensor age"), "the delayed refusal is named: '" + reason + "'");
  Check(provider.stats().rejected_delayed >= 1, "the delayed refusal is counted");

  // Future: the stamp runs ahead of the ROS clock.  The offset is large enough that the retry
  // window cannot catch up to it.
  const auto future = MakeOdometry(4.0, 4.0, 0.0, 0.0, 0.1, 0.0, fixture.NowNs() + 60000000000LL);
  const bool future_delivered = fixture.PublishUntil(
      [&] { fixture.PublishOdometry(future); },
      [&] { return provider.stats().received >= 2; });
  Check(future_delivered, "the future sample reached the provider");
  Check(!provider.Latest(&state, &reason), "a future sensor stamp is refused");
  Check(Contains(reason, "ahead of the controller clock"),
        "the future refusal is named: '" + reason + "'");
  Check(provider.stats().rejected_future >= 1, "the future refusal is counted");

  // A fresh increasing stamp is accepted and exposes its provenance.
  std::int64_t accepted_stamp_ns = 0;
  const bool accepted = fixture.PublishUntil(
      [&] {
        const auto candidate = MakeOdometry(5.0, 5.0, 0.1, 0.1, 0.2, 0.01, fixture.NowNs());
        accepted_stamp_ns = candidate.header.stamp.sec * kNanosecondsPerSecond +
                            candidate.header.stamp.nanosec;
        fixture.PublishOdometry(candidate);
      },
      [&] { return provider.Latest(&state, &reason); });
  Check(accepted, "a fresh stamp inside the limit is accepted");
  Check(state.sensor_stamp_ns == accepted_stamp_ns, "the accepted sample exposes its real stamp");
  Check(state.received_ros_ns >= state.sensor_stamp_ns, "the receipt time follows the sensor stamp");
  Check(state.sensor_age_us >= 0 && state.sensor_age_us <= 100000,
        "the accepted sensor age is inside the 100 ms limit");
  Check(fixture.NowNs() - state.sensor_stamp_ns <= 100000000LL,
        "the accepted sensor stamp is a recent clock reading, not an invented time");
}

void TestCurrentSensorAgeAndStableCapture()
{
  std::printf("held sample: the sensor age is re-measured on every read, the capture instant is not\n");
  EstimatorFixture fixture("held", "/x2_test_held/odometry", "/x2_test_held/diagnostics");
  x2::d5::HardwareStateProvider provider(fixture.consumer_node.get(),
                                        fixture.Config(100000, false));

  x2::d5::HardwareRootState state;
  std::string reason;
  // A sample that is ALREADY 80 ms old when it arrives: inside the 100 ms limit, so it is accepted
  // with a fresh receipt.  Only the sensor age can refuse it later.
  const bool accepted = fixture.PublishUntil(
      [&] {
        fixture.PublishOdometry(
            MakeOdometry(0.5, 0.25, 0.1, 0.05, 0.1, 0.01, fixture.NowNs() - 80000000LL));
      },
      [&] { return provider.Latest(&state, &reason); });
  Check(accepted, "a sample received 80 ms old is accepted inside the 100 ms limit");
  Check(state.sensor_age_us >= 70000 && state.sensor_age_us <= 95000,
        "the accepted sample reports its measured sensor age (" +
            std::to_string(state.sensor_age_us) + " us)");
  // The capture instant is the real receipt time minus that age, so it is about 80 ms behind now.
  Check(state.capture_mono_us > 0, "the accepted sample exposes a capture instant");
  Check(state.capture_mono_us <= state.received_at.time_since_epoch().count() / 1000,
        "the capture instant is not after the receipt");

  // Hold the sample: nothing is republished.  After 30 ms more, the sensor age is about 110 ms
  // while the arrival age is only about 30 ms, so only the sensor-age rule can refuse it.
  const std::uint64_t stale_before = provider.stats().rejected_stale;
  const std::uint64_t sensor_stale_before = provider.stats().rejected_sensor_stale;
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  Check(!provider.Latest(&state, &reason), "the same held sample is refused once its sensor age passes 100 ms");
  Check(Contains(reason, "sensor age"),
        "the refusal names the sensor age, not the arrival age: '" + reason + "'");
  Check(Contains(reason, "at read"),
        "the refusal states that the age was measured at read: '" + reason + "'");
  Check(provider.stats().rejected_sensor_stale > sensor_stale_before,
        "the sensor-age refusal is counted");
  Check(provider.stats().rejected_stale == stale_before,
        "the arrival age was still inside the limit: only the sensor-age rule fired");

  // A fresh sample gives a stable capture instant: repeated reads of the same held sample report
  // the SAME capture time while the sensor age grows.
  const auto fresh = MakeOdometry(1.0, 0.5, 0.2, 0.1, 0.2, 0.02, fixture.NowNs() - 10000000LL);
  const bool fresh_accepted = fixture.PublishUntil(
      [&] { fixture.PublishOdometry(fresh); },
      [&] { return provider.Latest(&state, &reason) && state.x == 1.0; });
  Check(fresh_accepted, "a fresh sample replaces the held one");
  const std::int64_t first_capture = state.capture_mono_us;
  const double first_age_us = static_cast<double>(state.sensor_age_us);
  const std::uint64_t first_seq = state.sample_seq;

  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  Check(provider.Latest(&state, &reason), "the same fresh sample is still inside the limit 30 ms later");
  Check(state.capture_mono_us == first_capture,
        "the capture instant of a held sample does not advance");
  Check(state.sample_seq == first_seq, "the held sample keeps its identity");
  Check(static_cast<double>(state.sensor_age_us) > first_age_us,
        "the reported sensor age is the age of THIS read (" +
            std::to_string(state.sensor_age_us) + " us vs " + std::to_string(first_age_us) + " us)");
}

void TestNonFiniteSample()
{
  std::printf("non-finite sample\n");
  EstimatorFixture fixture("nonfinite", "/x2_test_nonfinite/odometry", "/x2_test_nonfinite/diagnostics");
  x2::d5::HardwareStateProvider provider(fixture.consumer_node.get(),
                                        fixture.Config(30000000, false));

  auto sample = MakeOdometry(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, fixture.NowNs());
  sample.pose.pose.position.x = std::numeric_limits<double>::quiet_NaN();
  const bool delivered = fixture.PublishUntil(
      [&] { fixture.PublishOdometry(sample); },
      [&] { return provider.stats().received >= 1; });
  Check(delivered, "the non-finite sample reached the provider");

  x2::d5::HardwareRootState state;
  std::string reason;
  Check(!provider.Latest(&state, &reason), "a non-finite sample is never handed out");
  CheckEq(reason, "root-state sample is not finite", "non-finite refusal names the rejection");
  Check(provider.stats().rejected_nonfinite >= 1, "the non-finite refusal is counted");
}

void TestRequireReadyGate()
{
  std::printf("require_ready gate and the diagnostics parse\n");
  EstimatorFixture fixture("ready", "/x2_test_ready/odometry", "/x2_test_ready/diagnostics");
  x2::d5::HardwareStateProvider provider(fixture.consumer_node.get(),
                                        fixture.Config(30000000, true));

  x2::d5::HardwareRootState state;
  std::string reason;
  const bool delivered = fixture.PublishUntil(
      [&] { fixture.PublishOdometry(MakeOdometry(0.1, 0.2, 0.3, 0.4, 0.5, 0.06, fixture.NowNs())); },
      [&] { return provider.stats().received >= 1; });
  Check(delivered, "the odometry sample reached the provider");
  Check(!provider.Latest(&state, &reason), "require_ready refuses a sample with no diagnostics");
  CheckEq(reason, "root-state sample is not ready: the estimator has published no readable diagnostics yet",
          "the unknown-ready refusal names the missing diagnostics");

  const bool ready = fixture.PublishUntil([&] { fixture.PublishDiagnostics(MakeDiagnostics(true)); },
                                          [&] { return provider.Latest(&state, &reason); });
  Check(ready, "ready:true in the diagnostics makes the sample usable");
  Check(state.ready, "the returned state carries the ready flag");

  // A malformed diagnostics message must not clear the flag it cannot parse, and within the
  // default expiry it must not expire a fresh ready:true either.
  fixture.PublishDiagnostics("{\"ready\": tru");
  fixture.PublishDiagnostics("{\"consumers\": 0}");
  for (int i = 0; i < 10; ++i) {
    fixture.PublishDiagnostics("{\"ready\": tru");
    fixture.executor.spin_some();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  Check(provider.Latest(&state, &reason) && state.ready,
        "an unreadable diagnostics message leaves the last ready flag in place");

  const bool refused = fixture.PublishUntil(
      [&] { fixture.PublishDiagnostics(MakeDiagnostics(false)); },
      [&] { return !provider.Latest(&state, &reason); });
  Check(refused, "ready:false refuses the sample");
  CheckEq(reason, "root-state sample is not ready: the estimator diagnostics report ready:false",
          "the ready:false refusal names the rejection");
}

void TestReadyFlagWithoutGate()
{
  std::printf("require_ready false: the ready flag is reported, not enforced\n");
  EstimatorFixture fixture("ready_off", "/x2_test_ready_off/odometry", "/x2_test_ready_off/diagnostics");
  x2::d5::HardwareStateProvider provider(fixture.consumer_node.get(),
                                        fixture.Config(30000000, false));
  const auto sample = MakeOdometry(0.9, 0.8, 0.7, 0.6, 0.5, 0.04, 0);

  x2::d5::HardwareRootState state;
  std::string reason;
  const bool accepted = fixture.PublishUntil(
      [&] {
        auto fresh = sample;
        const std::int64_t stamp_ns = fixture.NowNs();
        fresh.header.stamp.sec = static_cast<std::int32_t>(stamp_ns / kNanosecondsPerSecond);
        fresh.header.stamp.nanosec = static_cast<std::uint32_t>(stamp_ns % kNanosecondsPerSecond);
        fixture.PublishOdometry(fresh);
        fixture.PublishDiagnostics(MakeDiagnostics(false));
      },
      [&] { return provider.Latest(&state, &reason); });
  Check(accepted, "a ready:false sample is usable when the gate is off");
  Check(!state.ready, "the reported ready flag is still the measured false");
}

void TestDiagnosticsExpiry()
{
  std::printf("diagnostics expiry: a previous ready:true does not survive lost diagnostics\n");
  EstimatorFixture fixture("diag_expiry", "/x2_test_diag_expiry/odometry",
                           "/x2_test_diag_expiry/diagnostics");
  // 200 ms: a few times the estimator's 1 Hz diagnostics period, so the expiry is exercised in
  // bounded test time.  The odometry limit stays long, so only the diagnostics expire.
  auto config = fixture.Config(30000000, true);
  config.max_diagnostics_age_us = 200000;
  x2::d5::HardwareStateProvider provider(fixture.consumer_node.get(), config);

  x2::d5::HardwareRootState state;
  std::string reason;
  const bool ready = fixture.PublishUntil(
      [&] {
        fixture.PublishOdometry(MakeOdometry(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, fixture.NowNs()));
        fixture.PublishDiagnostics(MakeDiagnostics(true));
      },
      [&] { return provider.Latest(&state, &reason) && state.ready; });
  Check(ready, "a fresh ready:true sample is usable");

  // Continue odometry, stop diagnostics: the last ready:true must not authorise the sample
  // forever.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(600);
  while (std::chrono::steady_clock::now() < deadline) {
    fixture.PublishOdometry(MakeOdometry(1.1, 1.1, 0.0, 0.0, 0.0, 0.0, fixture.NowNs()));
    fixture.executor.spin_some();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  x2::d5::HardwareRootState expired_state;
  std::string expired_reason;
  Check(!provider.Latest(&expired_state, &expired_reason), "lost diagnostics expire the readiness");
  Check(Contains(expired_reason, "diagnostics expired"),
        "the expiry refusal is named: '" + expired_reason + "'");
  Check(provider.stats().rejected_ready_stale >= 1, "the expiry refusal is counted");

  // A fresh readable message restores readiness.
  const bool restored = fixture.PublishUntil(
      [&] { fixture.PublishDiagnostics(MakeDiagnostics(true)); },
      [&] { return provider.Latest(&state, &reason) && state.ready; });
  Check(restored, "a new readable diagnostics message restores readiness");
}

void TestUnconfiguredProviderIsInert()
{
  std::printf("absent config: the provider subscribes to nothing\n");
  // The fixture publishes on the provider's own default topic names, so a subscription that
  // should not exist would certainly receive these messages.
  EstimatorFixture fixture("inert", "/x2_root_state/odometry", "/x2_root_state/diagnostics");
  x2::d5::HardwareStateProvider provider(fixture.consumer_node.get(), x2::d5::HardwareRootStateConfig{});

  const auto sample = MakeOdometry(1.0, 2.0, 3.0, 4.0, 0.1, 0.01, fixture.NowNs());
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
  while (std::chrono::steady_clock::now() < deadline) {
    fixture.PublishOdometry(sample);
    fixture.PublishDiagnostics(MakeDiagnostics(true));
    fixture.executor.spin_some();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  x2::d5::HardwareRootState state;
  std::string reason;
  Check(!provider.Latest(&state, &reason), "an unconfigured provider refuses");
  CheckEq(reason, "root-state provider is not configured", "the inert refusal names the config");
  const auto stats = provider.stats();
  Check(stats.received == 0, "no subscription: not one message was received");
  Check(stats.rejected_stale == 0 && stats.rejected_delayed == 0 && stats.rejected_future == 0 &&
            stats.rejected_nonfinite == 0 && stats.rejected_duplicate == 0 &&
            stats.rejected_missing == 0 && stats.rejected_ready_stale == 0,
        "no subscription: no counter moved");
}

}  // namespace

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  TestAcceptedSampleAndOrdering();
  TestStaleSample();
  TestSensorAgeAndFutureStamps();
  TestCurrentSensorAgeAndStableCapture();
  TestNonFiniteSample();
  TestRequireReadyGate();
  TestReadyFlagWithoutGate();
  TestDiagnosticsExpiry();
  TestUnconfiguredProviderIsInert();
  rclcpp::shutdown();

  if (g_failures == 0) {
    std::printf("hardware state provider tests: all %d checks passed\n", g_checks);
    return 0;
  }
  std::printf("hardware state provider tests: %d of %d checks failed\n", g_failures, g_checks);
  return 1;
}
