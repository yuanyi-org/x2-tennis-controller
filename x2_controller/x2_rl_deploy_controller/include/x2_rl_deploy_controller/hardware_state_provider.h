#pragma once

// Stage A hardware root-state provider: the controller side of the estimator seam.
//
// The estimator node (analysis/root_state_estimator/root_state_kf_node.py) publishes the
// planar root state on a nav_msgs/msg/Odometry topic at 50 Hz and a JSON diagnostics string
// at 1 Hz:
//
//   pose.pose.position.x/.y   root position, estimator frame [m]; .z is always 0.0 and is
//                             NOT a height (the estimator is planar)
//   pose.pose.orientation     yaw only (a pure-yaw quaternion)
//   twist.twist.linear.x/.y   root velocity [m/s]; .z is always 0.0
//   twist.twist.angular.z     yaw rate [rad/s]
//   pose/twist.covariance     filled; a channel the planar filter does not estimate carries
//                             1e6 (LARGE_VARIANCE)
//   header.stamp              the newest IMU sample, not the node's publish time
//   diagnostics JSON          ready, psi_deg, psi_sigma_deg, sigma_v, consumers, counts
//
// This provider subscribes to both and returns a sample only after it passes every check:
// finite read fields, a message stamp strictly newer than the last accepted stamp, a sensor age
// and an arrival age inside the configured limit, and (when required) fresh readable
// diagnostics.  A refusal carries a reason, and the caller must treat the state as unavailable.
// The provider never substitutes zeros, a reference pose or a stale value, and it publishes
// nothing.
//
// The two clocks are kept separate.  Arrival age is a local monotonic measurement: the time
// between the message's receipt and now.  Sensor age is the odometry header stamp, which is the
// estimator's newest IMU sample, measured against the node's ROS clock.  A fresh receipt of a
// delayed sensor sample is refused, and a stamp ahead of the ROS clock is refused as a future
// sample.  The accepted sample carries both the real sensor stamp and the ROS receipt time so the
// later integration can align it with the sensor streams.
//
// Sensor age is checked twice, because a held sample ages after it was accepted: once at accept
// time, and again on EVERY read, where `Latest()` recomputes `now_ros - sensor_stamp_ns` and
// returns that current value.  A sample accepted at 80 ms of age therefore stops being usable
// 20 ms later even though its receipt age is still small.
//
// Read scope: the runtime reads this for its evidence log and, when the configuration declares the
// hardware D5 state source, for the measured world state.

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

#include "x2_rl_deploy_controller/diffusion_types.h"  // MonotonicTimeUs

namespace rclcpp
{
class Node;
}

namespace x2::d5 {

struct HardwareRootStateConfig
{
  std::string     odometry_topic{"/x2_root_state/odometry"};
  std::string     diagnostics_topic{"/x2_root_state/diagnostics"};
  /// Staleness limit, in microseconds, applied to two clocks (operator decision: 100 ms):
  ///   * the arrival (receipt) age, measured on the local monotonic clock from the moment the
  ///     message was received;
  ///   * the sensor age, measured on the node's ROS clock as now() minus the odometry header
  ///     stamp, which is the newest IMU sample.
  /// Both must pass, so a fresh receipt of a delayed sensor sample is refused.  0 disables both
  /// checks.
  MonotonicTimeUs max_age_us{100000};
  /// How far the odometry header stamp may run ahead of the node's ROS clock before the sample
  /// is a future sample, in microseconds.  0 means any stamp ahead of the receipt clock is
  /// refused.  The estimator's stamps and the node clock share the ROS clock domain.
  MonotonicTimeUs max_future_skew_us{0};
  /// Diagnostics freshness limit, in microseconds.  The estimator publishes its readiness
  /// diagnostics at 1 Hz, so this expiry tolerates a few missing messages.  Once it elapses
  /// with no new readable diagnostics, a previous ready:true no longer authorises the sample.
  /// An unreadable message neither refreshes the timer nor clears a readable flag.  0 disables
  /// the expiry check.
  MonotonicTimeUs max_diagnostics_age_us{3000000};
  /// False: the provider creates no subscription and Latest() refuses.  A hardware config
  /// that does not declare the root-state block leaves the launch exactly as it was.
  bool configured{false};
  /// True: a sample is usable only while the estimator's diagnostics report ready:true.
  bool require_ready{true};
};

/// One validated root-state sample.  Every field is measured; nothing is defaulted in.
struct HardwareRootState
{
  double x{0}, y{0};            ///< metres, estimator frame
  double vx{0}, vy{0};          ///< m/s, estimator frame
  double yaw_rad{0};            ///< from the published quaternion
  double yaw_rate_rad_s{0};
  double sigma_x{0}, sigma_y{0}, sigma_vx{0}, sigma_vy{0};  ///< sqrt of the published variances
  /// The estimator's readiness flag from the diagnostics JSON.  False until a diagnostics
  /// message arrives, false after the diagnostics expire, so false means "not ready or not yet
  /// known", never "measured false".
  bool   ready{false};
  double psi_deg{0}, psi_sigma_deg{0};  ///< frame offset and its uncertainty (diagnostics)
  std::uint64_t sample_seq{0};          ///< monotonic, assigned on accept only
  std::chrono::steady_clock::time_point received_at{};
  /// The odometry header stamp (the estimator's newest IMU sample), nanoseconds in the node's
  /// ROS clock domain.  This is the measured sensor time, not a receipt time.
  std::int64_t sensor_stamp_ns{0};
  /// The same sample's receipt time on the node's ROS clock, so sensor_stamp_ns stays auditable
  /// against the domain it was measured in.
  std::int64_t received_ros_ns{0};
  /// The sensor age of this read: `now_ros - sensor_stamp_ns`, in microseconds.  It is recomputed
  /// on every successful `Latest()` call, so a held sample reports the age it has now, not the age
  /// it had when it was accepted.  A read refuses before this can exceed `max_age_us`.
  MonotonicTimeUs sensor_age_us{0};
  /// The measured capture instant of THIS sample on the local monotonic clock, in microseconds:
  /// the real receipt instant minus the sensor age measured at receipt.  It is a stored property
  /// of the sample, so it does not advance while the same sample is held and can be used as the
  /// sample's capture time.  The controller's monotonic clock (`CLOCK_MONOTONIC`) and the
  /// provider's steady clock are the same clock on Linux, which is the deployment target.
  MonotonicTimeUs capture_mono_us{0};
};

class HardwareStateProvider
{
 public:
  /// Bounded counters for evidence logging.
  struct Stats
  {
    std::uint64_t received{0};           ///< odometry messages that arrived
    std::uint64_t rejected_stale{0};     ///< reads refused because the arrival age exceeded the limit
    std::uint64_t rejected_delayed{0};   ///< samples refused because the sensor stamp was too old
    std::uint64_t rejected_future{0};    ///< samples refused because the sensor stamp ran ahead
    std::uint64_t rejected_nonfinite{0}; ///< samples refused for a non-finite/unusable field value
    std::uint64_t rejected_duplicate{0}; ///< samples refused because the stamp was not strictly newer
    std::uint64_t rejected_missing{0};   ///< samples refused for a missing stamp; reads with no sample
    std::uint64_t rejected_ready_stale{0}; ///< reads refused because the ready diagnostics expired
    std::uint64_t rejected_sensor_stale{0}; ///< reads refused because the SENSOR age exceeded the limit
  };

  /// Creates the two subscriptions when config.configured is true, and nothing when it is
  /// false.  `node` must outlive the provider.
  HardwareStateProvider(rclcpp::Node* node, const HardwareRootStateConfig& config);
  ~HardwareStateProvider();
  HardwareStateProvider(const HardwareStateProvider&) = delete;
  HardwareStateProvider& operator=(const HardwareStateProvider&) = delete;

  /// Newest valid state, or false with a reason naming the rejection.  Never a stale or
  /// filled value: on false the caller has no root state.
  bool Latest(HardwareRootState* out, std::string* reason) const;

  Stats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace x2::d5
