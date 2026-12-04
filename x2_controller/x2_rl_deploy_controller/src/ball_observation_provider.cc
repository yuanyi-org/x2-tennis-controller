// Ball estimate provider: the controller-side consumer of the tennis perception topic.
//
// This class is the seam's `stereo` source.  It owns no estimator, no camera model and no
// publisher, and - since the rules moved to `ball_sample_store.h` - it owns no ball logic either.
// What it owns is exactly what a ROS source must: the subscription, the message-to-sample
// conversion, the frame the samples are expressed in, the ROS clock an age is measured on, and the
// one console line the ROS-free store cannot write.  The rejection discipline (refuse with a stable
// reason and never substitute a value) is the store's, shared with every other source.

#include "x2_rl_deploy_controller/ball_observation_provider.h"

#include <geometry_msgs/msg/point_stamped.hpp>
#include <rclcpp/rclcpp.hpp>

#include <chrono>
#include <cstdint>

#include "x2_rl_deploy_controller/ball_sample_store.h"

namespace x2::d5 {
namespace {

bool Fail(std::string* reason, const char* identifier)
{
  if (reason != nullptr) { *reason = identifier; }
  return false;
}

/// Microseconds since the steady-clock epoch.  The controller's `CLOCK_MONOTONIC` and this clock
/// are the same clock on Linux, which is the deployment target, so an arrival instant recorded
/// here is comparable with the runtime's own monotonic values.
MonotonicTimeUs NowMonoUs()
{
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/// The one clock an age is measured on, in microseconds.  The publisher stamps its capture instant
/// with its own `this->now()`, i.e. in this same ROS clock domain, so subtracting here is
/// meaningful; the local steady clock has a different epoch and could only produce a nonsense age.
/// This is the only place the store's `now_ros_us` argument is produced.
std::int64_t NowRosUs(const rclcpp::Clock::SharedPtr& clock)
{
  return clock->now().nanoseconds() / 1000;
}

}  // namespace

struct BallObservationProvider::Impl
{
  explicit Impl(const BallObservationConfig& cfg) : config(cfg), store(cfg.history) {}

  BallObservationConfig config;

  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr subscription;

  /// Copied from the node at construction so a restart notice can be logged from the callback.
  /// Unused when the provider is not configured and therefore subscribes to nothing.
  rclcpp::Logger logger{rclcpp::get_logger("ball_observation_provider")};

  /// The node's clock.  Set only when the provider is configured, which is the only case a sample
  /// can arrive in.
  rclcpp::Clock::SharedPtr ros_clock;

  /// The accepted samples and every rule about them, shared with the other ball sources.
  BallSampleStore store;

  /// True once the one console line for an epoch restart has been written.  The counter
  /// (`stats.accepted_epoch_restart`) records every restart; the line is written once so a
  /// publisher that flaps between two epochs cannot flood the log at message rate.
  bool restart_logged{false};

  void OnPoint(const geometry_msgs::msg::PointStamped::ConstSharedPtr& message);
};

BallObservationProvider::BallObservationProvider(rclcpp::Node* node,
                                                 const BallObservationConfig& config)
    : impl_(std::make_unique<Impl>(config))
{
  if (!config.configured || node == nullptr) { return; }
  impl_->logger = node->get_logger();
  impl_->ros_clock = node->get_clock();
  // Sensor data: BEST_EFFORT, VOLATILE, depth 1.  A perception publisher offers best effort, and
  // this consumer wants the newest frame, never a backlog: an estimate that waited in a queue is
  // older than the one behind it, and the policy only ever consumes one position per tick.
  rclcpp::QoS qos = rclcpp::SensorDataQoS().keep_last(1);
  impl_->subscription = node->create_subscription<geometry_msgs::msg::PointStamped>(
      config.topic, qos, [this](geometry_msgs::msg::PointStamped::ConstSharedPtr message) {
        impl_->OnPoint(message);
      });
}

BallObservationProvider::~BallObservationProvider() = default;

void BallObservationProvider::Impl::OnPoint(
    const geometry_msgs::msg::PointStamped::ConstSharedPtr& message)
{
  const auto& point = message->point;
  // The capture stamp is the message's own header stamp.  It is read here, together with the arrival
  // instant, and both travel in the one sample the store accepts, so the two stored values belong to
  // the same receipt.
  const std::int64_t stamp_ns =
      static_cast<std::int64_t>(message->header.stamp.sec) * 1000000000LL +
      static_cast<std::int64_t>(message->header.stamp.nanosec);
  const MonotonicTimeUs arrival_us = NowMonoUs();

  BallObservation candidate;
  candidate.point_m = {point.x, point.y, point.z};
  // This source publishes in the camera OPTICAL frame, so every sample it produces declares that
  // frame.  Declaring it here, at the only place that knows how the estimate was produced, is what
  // lets a consumer dispatch instead of assuming.
  candidate.frame            = BallFrame::kCameraOptical;
  candidate.frame_id         = message->header.frame_id;
  candidate.capture_stamp_us = stamp_ns / 1000;
  candidate.arrival_us       = arrival_us;

  // The store decides what happens to the sample; the only thing this callback still needs is the
  // size of the backwards jump, for the restart line.  The ordering stamp it would subtract from is
  // the store's state, so it is read here rather than duplicated: on a first sample, a refusal or
  // an ordinary accept the value is unused.
  const std::int64_t previous_stamp_us = store.stats().last_capture_stamp_us;
  if (store.Accept(candidate) != BallAcceptOutcome::kAcceptedNewEpoch) { return; }
  if (restart_logged) { return; }
  restart_logged = true;
  RCLCPP_WARN(logger,
              "ball observation: capture stamp jumped back by %.3f s on %s; treating it as a "
              "new publisher epoch and accepting it",
              static_cast<double>(previous_stamp_us - candidate.capture_stamp_us) / 1e6,
              config.topic.c_str());
}

bool BallObservationProvider::HasValue() const { return impl_->store.HasValue(); }

void BallObservationProvider::ResetHistory() { impl_->store.ResetHistory(); }

bool BallObservationProvider::Latest(BallObservation* out, std::string* reason) const
{
  // The configuration check stays here, not in the store: a config that declares no ball source has
  // no store to consult, and this is the one reason that belongs to a launch rather than to a
  // message.  It is checked before the store so an unconfigured provider counts no refusing reads.
  if (!impl_->config.configured) {
    return Fail(reason, ball_observation_reason::kNotConfigured);
  }
  return impl_->store.Latest(out, reason);
}

bool BallObservationProvider::History(BallObservationHistory* out, std::string* reason) const
{
  if (!impl_->config.configured) {
    return Fail(reason, ball_observation_reason::kNotConfigured);
  }
  // The age is measured on the node's ROS clock, at this read; the store computes it from the
  // instant it is given and never stores a sample's age.
  return impl_->store.History(out, NowRosUs(impl_->ros_clock), reason);
}

BallObservationProvider::Stats BallObservationProvider::stats() const
{
  return impl_->store.stats();
}

const char* BallObservationProvider::source_name() const { return "stereo"; }

}  // namespace x2::d5
