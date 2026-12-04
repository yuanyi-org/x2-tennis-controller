// Hardware root-state provider (Stage A).
//
// This is the controller-side consumer of the estimator node's odometry and diagnostics
// topics.  It owns no estimator, no filter and no publisher: the node is started and stopped
// by the launcher, and this class only validates what the node publishes.  The rejection
// discipline mirrors DiffusionSimSnapshotReader: refuse with a named reason and never
// substitute a value.

#include "x2_rl_deploy_controller/hardware_state_provider.h"

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include <charconv>
#include <cmath>
#include <mutex>
#include <utility>

#include "x2_rl_deploy_controller/detail/numeric_checks.h"

namespace x2::d5 {
namespace {

using x2::detail::AllFinite;

bool Fail(std::string* reason, const std::string& message)
{
  if (reason != nullptr) { *reason = message; }
  return false;
}

// --- minimal scanners for the diagnostics string ------------------------------------------
//
// The node publishes json.dumps(dict, sort_keys=True) with flat scalar values only, so the
// three fields this provider needs are found by their quoted key.  A JSON library for three
// scalars would be a new dependency for no validation gain; an unreadable message is ignored.

bool FindValueStart(const std::string& json, const std::string& key, std::size_t* position)
{
  const std::string needle = "\"" + key + "\"";
  const std::size_t at = json.find(needle);
  if (at == std::string::npos) { return false; }
  const std::size_t colon = json.find(':', at + needle.size());
  if (colon == std::string::npos) { return false; }
  std::size_t begin = colon + 1;
  while (begin < json.size() && (json[begin] == ' ' || json[begin] == '\t')) { ++begin; }
  *position = begin;
  return true;
}

bool FindBool(const std::string& json, const std::string& key, bool* out)
{
  std::size_t position = 0;
  if (!FindValueStart(json, key, &position)) { return false; }
  if (json.compare(position, 4, "true") == 0) { *out = true; return true; }
  if (json.compare(position, 5, "false") == 0) { *out = false; return true; }
  return false;
}

bool FindNumber(const std::string& json, const std::string& key, double* out)
{
  std::size_t position = 0;
  if (!FindValueStart(json, key, &position)) { return false; }
  // from_chars is locale-independent, so a decimal comma in the process locale can never
  // turn one of these values into a different number.
  const char* begin = json.c_str() + position;
  const char* const end = json.c_str() + json.size();
  double value = 0.0;
  const auto parsed = std::from_chars(begin, end, value);
  if (parsed.ec != std::errc{} || parsed.ptr == begin || !std::isfinite(value)) { return false; }
  *out = value;
  return true;
}

}  // namespace

struct HardwareStateProvider::Impl
{
  HardwareRootStateConfig config;
  mutable std::mutex      mutex;
  /// The node's ROS clock.  The odometry header stamp is an estimator stamp in this domain, so
  /// sensor age is measured against it; a local steady_clock would compare two different clocks.
  rclcpp::Clock::SharedPtr ros_clock;

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_sub;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr   diagnostics_sub;

  Stats         stats;
  bool          has_sample{false};
  std::int64_t  last_stamp_ns{0};
  std::uint64_t next_sample_seq{0};
  HardwareRootState sample;
  /// Reason recorded by the most recent refused odometry message.  Only reported while no
  /// sample has been accepted, because an accepted sample is always newer than a refusal.
  std::string last_rejection;

  // Diagnostics state.  `diagnostics_seen` stays false until one full readable message
  // arrives, so the ready flag is never guessed.  The receipt time advances only on a full
  // readable message, so an unreadable message cannot extend a ready:true past its expiry.
  bool   diagnostics_seen{false};
  bool   ready{false};
  double psi_deg{0.0};
  double psi_sigma_deg{0.0};
  std::chrono::steady_clock::time_point diagnostics_received_at{};

  void OnOdometry(const nav_msgs::msg::Odometry::SharedPtr message);
  void OnDiagnostics(const std_msgs::msg::String::SharedPtr message);
};

HardwareStateProvider::HardwareStateProvider(rclcpp::Node* node, const HardwareRootStateConfig& config)
    : impl_(std::make_unique<Impl>())
{
  impl_->config = config;
  if (!config.configured || node == nullptr) { return; }
  impl_->ros_clock = node->get_clock();
  // The estimator publishes RELIABLE/VOLATILE at 50 Hz.  A RELIABLE publisher can feed a
  // BEST_EFFORT subscriber (the offered reliability is at least the requested one), but a
  // RELIABLE subscriber can only match a RELIABLE publisher.  This subscription therefore
  // requests RELIABLE so it matches the estimator's offered reliability;
  // it is deliberately not the best-effort SensorDataQoS the HAL topics use.
  // RELIABLE compatibility is retained, but old samples must not accumulate behind callbacks.
  // Keep only the latest root-state and diagnostics messages, as for the HAL sensor inputs.
  rclcpp::QoS qos(rclcpp::KeepLast(1));
  impl_->odometry_sub = node->create_subscription<nav_msgs::msg::Odometry>(
      config.odometry_topic, qos,
      [this](nav_msgs::msg::Odometry::SharedPtr message) { impl_->OnOdometry(std::move(message)); });
  impl_->diagnostics_sub = node->create_subscription<std_msgs::msg::String>(
      config.diagnostics_topic, qos,
      [this](std_msgs::msg::String::SharedPtr message) { impl_->OnDiagnostics(std::move(message)); });
}

HardwareStateProvider::~HardwareStateProvider() = default;

void HardwareStateProvider::Impl::OnOdometry(const nav_msgs::msg::Odometry::SharedPtr message)
{
  const auto& pose = message->pose.pose;
  const auto& twist = message->twist.twist;
  const double qx = pose.orientation.x;
  const double qy = pose.orientation.y;
  const double qz = pose.orientation.z;
  const double qw = pose.orientation.w;
  const double variances[4] = {message->pose.covariance[0], message->pose.covariance[7],
                               message->twist.covariance[0], message->twist.covariance[7]};
  const double read_fields[13] = {pose.position.x, pose.position.y,
                                  twist.linear.x, twist.linear.y, twist.angular.z,
                                  qx, qy, qz, qw,
                                  variances[0], variances[1], variances[2], variances[3]};
  const std::int64_t stamp_ns = static_cast<std::int64_t>(message->header.stamp.sec) * 1000000000LL +
                                static_cast<std::int64_t>(message->header.stamp.nanosec);
  // Both clocks are read before the lock: they do not touch provider state.  The sensor stamp is
  // ordered on the estimator's own clock, so its age must be measured in that same ROS clock
  // domain, not on the local steady_clock.
  const std::int64_t now_ros_ns = ros_clock->now().nanoseconds();

  std::lock_guard<std::mutex> lock(mutex);
  ++stats.received;

  if (!AllFinite(read_fields, 13)) {
    ++stats.rejected_nonfinite;
    last_rejection = "root-state sample is not finite";
    return;
  }
  // A negative variance has no square root and a zero quaternion has no yaw; both are
  // unusable values rather than measurements.
  for (const double variance : variances) {
    if (variance < 0.0) {
      ++stats.rejected_nonfinite;
      last_rejection = "root-state sample carries a negative variance";
      return;
    }
  }
  if (qx * qx + qy * qy + qz * qz + qw * qw < 1e-12) {
    ++stats.rejected_nonfinite;
    last_rejection = "root-state sample has no orientation (zero quaternion)";
    return;
  }
  if (stamp_ns == 0) {
    // Without a stamp the ordering rule below ("strictly newer") has nothing to compare, and
    // the estimator contract requires the header stamp to be the newest IMU sample.
    ++stats.rejected_missing;
    last_rejection = "root-state sample has no message stamp";
    return;
  }
  const std::int64_t sensor_age_ns = now_ros_ns - stamp_ns;
  if (config.max_age_us > 0 && sensor_age_ns > config.max_age_us * 1000) {
    // The sensor stamp is older than the staleness limit even though the message just arrived.
    ++stats.rejected_delayed;
    last_rejection = "root-state sample sensor age " + std::to_string(sensor_age_ns / 1000000) +
                     " ms exceeds the " + std::to_string(config.max_age_us / 1000) + " ms limit";
    return;
  }
  if (sensor_age_ns < -config.max_future_skew_us * 1000) {
    // The stamp is ahead of the receipt clock: the sample cannot be ordered or aged.
    ++stats.rejected_future;
    last_rejection = "root-state sample sensor stamp is " +
                     std::to_string(-sensor_age_ns / 1000000) +
                     " ms ahead of the controller clock";
    return;
  }
  if (has_sample && stamp_ns <= last_stamp_ns) {
    ++stats.rejected_duplicate;
    last_rejection = "root-state sample is not newer than the last accepted sample";
    return;
  }

  HardwareRootState state;
  state.x = pose.position.x;
  state.y = pose.position.y;
  state.vx = twist.linear.x;
  state.vy = twist.linear.y;
  // The node publishes a pure-yaw quaternion; this recovers that yaw exactly.
  state.yaw_rad = std::atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));
  state.yaw_rate_rad_s = twist.angular.z;
  state.sigma_x = std::sqrt(variances[0]);
  state.sigma_y = std::sqrt(variances[1]);
  state.sigma_vx = std::sqrt(variances[2]);
  state.sigma_vy = std::sqrt(variances[3]);
  state.sample_seq = ++next_sample_seq;
  state.received_at = std::chrono::steady_clock::now();
  state.sensor_stamp_ns = stamp_ns;
  state.received_ros_ns = now_ros_ns;
  // The future check above guarantees a non-negative age for every accepted sample.
  state.sensor_age_us = sensor_age_ns / 1000;
  // The stable capture instant of this measurement: the real receipt instant minus the sensor age
  // measured at receipt.  Storing it here is what makes the value identical on every later read of
  // the same held sample; it is never advanced by a read.
  state.capture_mono_us =
      std::chrono::duration_cast<std::chrono::microseconds>(state.received_at.time_since_epoch())
          .count() -
      state.sensor_age_us;

  sample = state;
  last_stamp_ns = stamp_ns;
  has_sample = true;
}

void HardwareStateProvider::Impl::OnDiagnostics(const std_msgs::msg::String::SharedPtr message)
{
  bool   ready = false;
  double psi_deg = 0.0;
  double psi_sigma_deg = 0.0;
  // All three fields or none: a partial message must not leave one of them at a previous
  // value that the estimator no longer reports.
  if (!FindBool(message->data, "ready", &ready) ||
      !FindNumber(message->data, "psi_deg", &psi_deg) ||
      !FindNumber(message->data, "psi_sigma_deg", &psi_sigma_deg)) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex);
  diagnostics_seen = true;
  this->ready = ready;
  this->psi_deg = psi_deg;
  this->psi_sigma_deg = psi_sigma_deg;
  // Only a full readable message extends the readiness: an unreadable one is ignored above,
  // so it can neither refresh a stale flag nor clear a readable one.
  diagnostics_received_at = std::chrono::steady_clock::now();
}

bool HardwareStateProvider::Latest(HardwareRootState* out, std::string* reason) const
{
  Impl& impl = *impl_;
  std::lock_guard<std::mutex> lock(impl.mutex);
  if (!impl.config.configured) { return Fail(reason, "root-state provider is not configured"); }
  if (!impl.has_sample) {
    ++impl.stats.rejected_missing;
    if (!impl.last_rejection.empty()) { return Fail(reason, impl.last_rejection); }
    return Fail(reason, "no root-state sample received yet");
  }

  const auto now_mono = std::chrono::steady_clock::now();
  const auto age_us =
      std::chrono::duration_cast<std::chrono::microseconds>(now_mono - impl.sample.received_at)
          .count();
  if (impl.config.max_age_us > 0 && age_us > impl.config.max_age_us) {
    ++impl.stats.rejected_stale;
    return Fail(reason, "root-state sample is " + std::to_string(age_us / 1000) + " ms old, limit " +
                            std::to_string(impl.config.max_age_us / 1000) + " ms");
  }
  // The sensor stamp ages while the sample is held, so its age is measured again here against the
  // estimator's own clock domain.  A sample that was accepted just inside the limit therefore
  // stops being usable as soon as its measured age passes the limit, even when the receipt is
  // still fresh.
  const std::int64_t current_sensor_age_ns =
      impl.ros_clock->now().nanoseconds() - impl.sample.sensor_stamp_ns;
  if (impl.config.max_age_us > 0 && current_sensor_age_ns > impl.config.max_age_us * 1000) {
    ++impl.stats.rejected_sensor_stale;
    return Fail(reason, "root-state sample sensor age " +
                            std::to_string(current_sensor_age_ns / 1000000) +
                            " ms exceeds the " + std::to_string(impl.config.max_age_us / 1000) +
                            " ms limit at read");
  }
  // The diagnostics age is one measurement used twice: it enforces the require_ready gate and
  // it decides whether the reported ready flag is still valid.  -1 means no readable
  // diagnostics has arrived at all.
  std::int64_t diagnostics_age_us = -1;
  if (impl.diagnostics_seen) {
    diagnostics_age_us = std::chrono::duration_cast<std::chrono::microseconds>(
                             now_mono - impl.diagnostics_received_at)
                             .count();
  }
  const bool diagnostics_fresh =
      diagnostics_age_us >= 0 &&
      (impl.config.max_diagnostics_age_us <= 0 ||
       diagnostics_age_us <= impl.config.max_diagnostics_age_us);
  if (impl.config.require_ready) {
    if (!impl.diagnostics_seen) {
      return Fail(reason, "root-state sample is not ready: the estimator has published no readable diagnostics yet");
    }
    if (!diagnostics_fresh) {
      ++impl.stats.rejected_ready_stale;
      return Fail(reason, "root-state sample is not ready: the estimator diagnostics expired " +
                              std::to_string(diagnostics_age_us / 1000) + " ms ago, limit " +
                              std::to_string(impl.config.max_diagnostics_age_us / 1000) + " ms");
    }
    if (!impl.ready) {
      return Fail(reason, "root-state sample is not ready: the estimator diagnostics report ready:false");
    }
  }
  if (out != nullptr) {
    *out = impl.sample;
    // Report the measured flag only while the diagnostics are fresh, even when require_ready is
    // off, so a caller that reads the flag itself cannot be misled by expired diagnostics.
    out->ready = impl.diagnostics_seen && impl.ready && diagnostics_fresh;
    out->psi_deg = impl.psi_deg;
    out->psi_sigma_deg = impl.psi_sigma_deg;
    // The age of THIS read, not the age the sample had when it was accepted.
    out->sensor_age_us = current_sensor_age_ns / 1000;
    // A stored property of the sample: identical on every read of the same measurement.
    out->capture_mono_us = impl.sample.capture_mono_us;
  }
  return true;
}

HardwareStateProvider::Stats HardwareStateProvider::stats() const
{
  Impl& impl = *impl_;
  std::lock_guard<std::mutex> lock(impl.mutex);
  return impl.stats;
}

}  // namespace x2::d5
