// Unit tests for the Stage 2a ball-estimate provider.
//
// The provider subscribes through an rclcpp node, so these tests run one in-process publisher node
// and one in-process consumer node on a single-threaded executor: no external graph, no camera, no
// robot, no HAL.  Each case publishes the PointStamped message itself, so the exact accepted and
// refused cases are reproducible.
//
// Covered: HasValue() false until the first accept, a finite fresh point accepted with its own
// values, a non-finite point refused, a small backwards stamp (out-of-order replay) refused, and a
// stamp that jumps backwards by more than the epoch threshold accepted as a new publisher epoch and
// followed by its own increasing stamps.  The last block is the regression for the permanent freeze
// a strict "newer than the last accepted" rule would cause after a publisher restart.
//
// The provider has no age gate on purpose (see ball_observation_provider.h), so no case here
// expects an old estimate to be refused.
//
// Build: x2_ball_observation_provider_tests (see CMakeLists.txt).

#include "x2_rl_deploy_controller/ball_observation_provider.h"

#include <geometry_msgs/msg/point_stamped.hpp>
#include <rclcpp/rclcpp.hpp>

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

constexpr std::int64_t kNanosecondsPerSecond = 1000000000LL;
constexpr const char* kCameraFrame = "ken_stereo_left_rectified_optical";

geometry_msgs::msg::PointStamped MakePoint(double x, double y, double z, std::int64_t stamp_ns)
{
  geometry_msgs::msg::PointStamped message;
  message.header.stamp.sec = static_cast<std::int32_t>(stamp_ns / kNanosecondsPerSecond);
  message.header.stamp.nanosec = static_cast<std::uint32_t>(stamp_ns % kNanosecondsPerSecond);
  message.header.frame_id = kCameraFrame;
  message.point.x = x;
  message.point.y = y;
  message.point.z = z;
  return message;
}

/// One provider topic plus the executor that runs both nodes.
struct BallFixture
{
  BallFixture(const std::string& name, const std::string& topic)
      : publisher_node(std::make_shared<rclcpp::Node>(name + "_estimator")),
        consumer_node(std::make_shared<rclcpp::Node>(name + "_consumer")),
        topic(topic)
  {
    // The provider subscribes with SensorDataQoS: BEST_EFFORT, VOLATILE, depth 1.  The publisher
    // offers the same profile, so the pair matches exactly and no sample waits in a queue.
    const rclcpp::QoS qos = rclcpp::SensorDataQoS().keep_last(1);
    publisher = publisher_node->create_publisher<geometry_msgs::msg::PointStamped>(topic, qos);
    executor.add_node(publisher_node);
    executor.add_node(consumer_node);
  }

  x2::d5::BallObservationConfig Config() const
  {
    x2::d5::BallObservationConfig config;
    config.configured = true;
    config.topic = topic;
    return config;
  }

  void Publish(const geometry_msgs::msg::PointStamped& message) const { publisher->publish(message); }

  /// Republish and spin until the predicate holds.  VOLATILE durability drops a sample published
  /// before the discovery handshake completes, so every retry publishes again.  A repeated publish
  /// is harmless: the provider refuses a stamp it has already accepted.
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

  /// The same, for one message that is republished unchanged.
  template <typename Predicate>
  bool PublishUntil(const geometry_msgs::msg::PointStamped& message, Predicate done,
                    std::chrono::milliseconds timeout = std::chrono::seconds(5))
  {
    return PublishUntil([&] { Publish(message); }, done, timeout);
  }

  std::shared_ptr<rclcpp::Node> publisher_node;
  std::shared_ptr<rclcpp::Node> consumer_node;
  std::string topic;
  rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr publisher;
  rclcpp::executors::SingleThreadedExecutor executor;
};

void TestNoEstimateYet()
{
  std::printf("no estimate yet: HasValue false and Latest refuses with the stable reason\n");
  BallFixture fixture("ball_empty", "/x2_test_ball_empty/ball_camera");
  x2::d5::BallObservationProvider provider(fixture.consumer_node.get(), fixture.Config());

  x2::d5::BallObservation estimate;
  std::string reason;
  Check(!provider.HasValue(), "no estimate yet: HasValue is false");
  Check(!provider.Latest(&estimate, &reason), "no estimate yet: Latest refuses");
  CheckEq(reason, "ball_observation.no_estimate_yet", "no estimate yet: exact reason identifier");
  Check(provider.stats().received == 0, "no estimate yet: nothing received");
  Check(provider.stats().reads_without_value >= 1, "no estimate yet: the refusing read is counted");
}

void TestAcceptRefuseAndRestart()
{
  std::printf("accept, refuse, hold, and the publisher-restart epoch rule\n");
  BallFixture fixture("ball_sequence", "/x2_test_ball_sequence/ball_camera");
  x2::d5::BallObservationProvider provider(fixture.consumer_node.get(), fixture.Config());

  x2::d5::BallObservation estimate;
  std::string reason;

  // A finite fresh point, published with its own capture stamp.
  const std::int64_t first_stamp_ns = 5000000000LL;  // 5 s on the publisher's clock
  const bool accepted = fixture.PublishUntil(
      MakePoint(0.12, -0.34, 1.56, first_stamp_ns),
      [&] { return provider.stats().received >= 1 && provider.HasValue(); });
  Check(accepted, "a finite fresh point is accepted");
  Check(provider.HasValue(), "HasValue is true after the first accept");
  Check(provider.Latest(&estimate, &reason), "Latest returns the accepted estimate");
  CheckNear(estimate.point_m[0], 0.12, 1e-12, "x is the published value");
  CheckNear(estimate.point_m[1], -0.34, 1e-12, "y is the published value");
  CheckNear(estimate.point_m[2], 1.56, 1e-12, "z is the published value");
  Check(estimate.capture_stamp_us == first_stamp_ns / 1000, "capture stamp is the header stamp");
  CheckEq(estimate.frame_id, kCameraFrame, "frame_id is stored as published");
  Check(estimate.sample_seq == 1, "the first accepted estimate has sequence 1");
  Check(provider.stats().accepted == 1, "one accept is counted");
  Check(provider.stats().accepted_epoch_restart == 0, "a first accept is not an epoch restart");

  // A non-finite point is not a measurement.  It gets a newer stamp on purpose: the finiteness
  // check must refuse it before the ordering rule can look at the stamp.
  const std::uint64_t nonfinite_before = provider.stats().rejected_nonfinite;
  const bool nonfinite_seen = fixture.PublishUntil(
      MakePoint(std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0, first_stamp_ns + 1000000LL),
      [&] { return provider.stats().rejected_nonfinite > nonfinite_before; });
  Check(nonfinite_seen, "a non-finite point reaches the provider and is counted as refused");
  Check(provider.Latest(&estimate, &reason) && estimate.sample_seq == 1,
        "a non-finite point never clears or replaces the stored estimate");
  CheckNear(estimate.point_m[0], 0.12, 1e-12, "the stored estimate still carries the accepted value");

  // A small backwards step is an out-of-order replay, not a new epoch: refused, value held.
  const std::uint64_t not_newer_before = provider.stats().rejected_stamp_not_newer;
  const std::int64_t stale_stamp_ns = first_stamp_ns - 1000000LL;  // 1 ms older
  const bool stale_seen = fixture.PublishUntil(
      MakePoint(9.0, 9.0, 9.0, stale_stamp_ns),
      [&] { return provider.stats().rejected_stamp_not_newer > not_newer_before; });
  Check(stale_seen, "a stamp 1 ms older than the last accepted one is refused");
  Check(provider.Latest(&estimate, &reason) && estimate.sample_seq == 1,
        "an out-of-order sample does not replace the stored estimate");
  CheckNear(estimate.point_m[0], 0.12, 1e-12, "the held value is still the accepted one");
  Check(provider.stats().accepted_epoch_restart == 0, "a 1 ms backwards step is not a new epoch");

  // A stamp that jumps backwards by more than the epoch threshold is a publisher restart: without
  // this rule every later sample of the new epoch would be refused and the held position would
  // freeze forever.
  const std::int64_t restart_stamp_ns = first_stamp_ns - 2000000000LL;  // 2 s behind
  const bool restart_accepted = fixture.PublishUntil(
      MakePoint(0.5, 0.25, 0.75, restart_stamp_ns),
      [&] { return provider.Latest(&estimate, &reason) && estimate.sample_seq == 2; });
  Check(restart_accepted, "a 2 s backwards jump is accepted as a new publisher epoch");
  Check(provider.stats().accepted_epoch_restart == 1, "the epoch restart is counted once");
  Check(provider.stats().accepted == 2, "the restart is an accept, not a refusal");
  CheckNear(estimate.point_m[0], 0.5, 1e-12, "the new epoch's value replaced the old one");
  Check(estimate.capture_stamp_us == restart_stamp_ns / 1000, "the new epoch's stamp is stored");

  // Within the new epoch the ordinary rule applies again: a newer stamp is accepted and the old
  // strict ordering resumes, which is what proves the freeze is gone.
  const bool new_epoch_accepted = fixture.PublishUntil(
      MakePoint(0.6, 0.35, 0.85, restart_stamp_ns + 1000000LL),
      [&] { return provider.Latest(&estimate, &reason) && estimate.sample_seq == 3; });
  Check(new_epoch_accepted, "a newer stamp of the new epoch is accepted");
  CheckNear(estimate.point_m[0], 0.6, 1e-12, "the newest estimate is the one returned");
  Check(provider.stats().accepted_epoch_restart == 1, "an ordinary accept is not an epoch restart");

  // Latest() never clears: two reads return the same stored estimate.
  x2::d5::BallObservation first_read;
  x2::d5::BallObservation second_read;
  Check(provider.Latest(&first_read, &reason) && provider.Latest(&second_read, &reason),
        "two consecutive reads both succeed");
  Check(first_read.sample_seq == second_read.sample_seq && first_read.point_m == second_read.point_m,
        "a read never clears or changes the stored estimate");
  Check(provider.Latest(&first_read, &reason) && first_read.sample_seq == 3,
        "the stored estimate is still the newest accepted one");

  // A second restart is counted too: the console line is written once, the counter is not.
  const bool second_restart = fixture.PublishUntil(
      MakePoint(0.7, 0.45, 0.95, restart_stamp_ns + 1000000LL - 3000000000LL),
      [&] { return provider.Latest(&estimate, &reason) && estimate.sample_seq == 4; });
  Check(second_restart, "a second restart is accepted as well");
  Check(provider.stats().accepted_epoch_restart == 2, "every restart is counted");
  Check(provider.stats().rejected_nonfinite >= 1 && provider.stats().rejected_stamp_not_newer >= 1,
        "both refusal kinds were exercised");
}

void TestUnconfiguredProvider()
{
  std::printf("unconfigured provider: no subscription, every read refuses\n");
  BallFixture fixture("ball_unconfigured", "/x2_test_ball_unconfigured/ball_camera");
  x2::d5::BallObservationConfig config;
  config.configured = false;
  x2::d5::BallObservationProvider provider(fixture.consumer_node.get(), config);

  x2::d5::BallObservation estimate;
  std::string reason;
  Check(!provider.HasValue(), "unconfigured: HasValue is false");
  Check(!provider.Latest(&estimate, &reason), "unconfigured: Latest refuses");
  CheckEq(reason, "ball_observation.not_configured", "unconfigured: exact reason identifier");

  // A published message must reach nothing: the provider created no subscription.
  const bool delivered = fixture.PublishUntil(
      [&] { fixture.Publish(MakePoint(0.1, 0.2, 0.3, 5000000000LL)); },
      [&] { return provider.stats().received > 0; }, std::chrono::milliseconds(300));
  Check(!delivered, "unconfigured: a published estimate is not received");
  Check(provider.stats().received == 0, "unconfigured: nothing is counted as received");
}

void TestResetHistory()
{
  std::printf("reset at engagement: the ring and the readiness flag go, the ordering state stays\n");
  BallFixture fixture("ball_reset", "/x2_test_ball_reset/ball_camera");
  x2::d5::BallObservationProvider provider(fixture.consumer_node.get(), fixture.Config());

  const std::int64_t stamp_ns = 7000000000LL;
  const bool first = fixture.PublishUntil(
      MakePoint(0.11, 0.22, 0.33, stamp_ns),
      [&] { return provider.HasValue() && provider.stats().accepted >= 1; });
  const bool second = fixture.PublishUntil(
      MakePoint(0.44, 0.55, 0.66, stamp_ns + 20000000LL),
      [&] { return provider.stats().accepted >= 2; });
  Check(first && second, "two samples are accepted before the reset");

  x2::d5::BallObservationHistory history;
  std::string reason;
  Check(provider.History(&history, &reason) && history.count == 2,
        "the history holds both samples before the reset");

  provider.ResetHistory();
  Check(!provider.HasValue(), "after a reset HasValue is false: this episode has no estimate yet");
  x2::d5::BallObservation latest;
  Check(!provider.Latest(&latest, &reason), "after a reset Latest refuses");
  CheckEq(reason, "ball_observation.no_estimate_yet", "after a reset the reason is the no-estimate one");
  Check(!provider.History(&history, &reason), "after a reset History refuses");

  // The ordering rule survives the reset, and this is the case that discriminates it: a stamp older
  // than the newest one accepted BEFORE the reset is refused although nothing has been accepted
  // since, so an in-flight sample cannot become this episode's first estimate.  The case at the end
  // of this function cannot prove that - there a newer sample is already stored, so the ordinary
  // rule refuses the older one whether or not the pre-reset stamp is honoured.
  const std::uint64_t not_newer_after_reset = provider.stats().rejected_stamp_not_newer;
  const bool stale_first = fixture.PublishUntil(
      MakePoint(9.0, 9.0, 9.0, stamp_ns + 10000000LL),
      [&] { return provider.stats().rejected_stamp_not_newer > not_newer_after_reset; });
  Check(stale_first, "an older stamp is refused immediately after the reset");
  Check(!provider.HasValue(), "the refused in-flight sample did not become the first estimate");

  // A fresh message restarts the ring at ONE entry: the reset must not leave the older samples
  // behind, or the first engaged tick would carry a position captured before the engage.
  const bool refilled = fixture.PublishUntil(
      MakePoint(0.77, 0.88, 0.99, stamp_ns + 40000000LL),
      [&] { return provider.HasValue(); });
  Check(refilled, "a message after the reset is accepted");
  Check(provider.History(&history, &reason) && history.count == 1,
        "the ring restarted at one entry, not three");
  if (history.count >= 1) {
    CheckNear(history.entries[0].estimate.point_m[0], 0.77, 1e-12,
              "the single entry is the post-reset sample");
  }

  // The ordering state survives the reset: a sample older than the newest stamp ever accepted is
  // still an out-of-order replay, so a message in flight from before the reset cannot be read.
  const std::uint64_t not_newer_before = provider.stats().rejected_stamp_not_newer;
  const bool stale_seen = fixture.PublishUntil(
      MakePoint(9.0, 9.0, 9.0, stamp_ns + 30000000LL),
      [&] { return provider.stats().rejected_stamp_not_newer > not_newer_before; });
  Check(stale_seen, "a sample older than the last accepted stamp is still refused after the reset");
  Check(provider.History(&history, &reason) && history.count == 1,
        "the stale sample did not enter the restarted ring");
}

}  // namespace

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  TestNoEstimateYet();
  TestAcceptRefuseAndRestart();
  TestResetHistory();
  TestUnconfiguredProvider();
  rclcpp::shutdown();
  std::printf("ball observation provider tests: %d checks, %d failure(s)\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
