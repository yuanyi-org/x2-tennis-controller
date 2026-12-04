#include "x2_rl_deploy_controller/safety_supervisor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace
{
const char *FormatLatch(const std::string &reason, const std::string &detail, char *buf, size_t len)
{
  std::snprintf(buf, len, "LATCH: %s (%s)", reason.c_str(), detail.c_str());
  return buf;
}
}  // namespace

void SafetySupervisor::Latch(const std::string &reason, const std::string &detail)
{
  // Prepare the complete winning message while locked, publish reason_/detail_ and the latch
  // flag coherently, then release latch_mutex_ before the stderr write.  Printing outside the
  // lock keeps a reason()/detail() reader from waiting on output I/O.  The losers return
  // inside the lock, so only the winner reaches the fprintf; the buffer is local, so no source
  // lock and no nested lock is ever held across I/O.
  char message[512];
  {
    std::lock_guard<std::mutex> lock(latch_mutex_);
    if (latched_.load(std::memory_order_relaxed)) return;  // first reason wins and is preserved
    reason_ = reason;
    detail_ = detail;
    latched_.store(true, std::memory_order_release);
    FormatLatch(reason, detail, message, sizeof(message));
  }
  std::fprintf(stderr, "[safety] %s\n", message);
}

void SafetySupervisor::RegisterSensor(const std::string &group)
{
  std::lock_guard<std::mutex> lock(sources_mutex_);
  for (const auto &entry : sensors_) {
    if (entry.first == group) return;  // already registered: never re-arm or rewrite it
  }
  // Unarmed with no timestamp: identical to a source that has never been seen.
  sensors_.emplace_back(group, Source{-1, false});
}

void SafetySupervisor::RegisterSensors(const std::vector<std::string> &groups)
{
  std::lock_guard<std::mutex> lock(sources_mutex_);
  for (const std::string &group : groups) {
    bool present = false;
    for (const auto &entry : sensors_) {
      if (entry.first == group) {
        present = true;
        break;
      }
    }
    if (!present) sensors_.emplace_back(group, Source{-1, false});
  }
}

void SafetySupervisor::MarkSensor(const std::string &group, long long now_ms)
{
  std::lock_guard<std::mutex> lock(sources_mutex_);
  auto it = std::find_if(sensors_.begin(), sensors_.end(),
                         [&](const std::pair<std::string, Source> &entry) { return entry.first == group; });
  if (it == sensors_.end()) {
    sensors_.emplace_back(group, Source{now_ms, true});
    return;
  }
  it->second.last_ms = now_ms;
  it->second.armed   = true;
}

void SafetySupervisor::MarkAction(long long now_ms)
{
  std::lock_guard<std::mutex> lock(sources_mutex_);
  action_.last_ms = now_ms;
  action_.armed   = true;
}

void SafetySupervisor::MarkAction(safety_time::MonotonicTimeMs now_ms)
{
  MarkAction(now_ms.count());
}

void SafetySupervisor::MarkJoy(long long now_ms)
{
  std::lock_guard<std::mutex> lock(sources_mutex_);
  joy_.last_ms = now_ms;
  joy_.armed   = true;
}

bool SafetySupervisor::CheckSensors(long long now_ms, bool watchdogs_enabled)
{
  if (latched_.load(std::memory_order_acquire)) return false;
  std::string latch_reason;
  std::string latch_detail;
  std::string warning;
  {
    std::lock_guard<std::mutex> lock(sources_mutex_);
    for (const auto &[group, source] : sensors_) {
      if (!source.armed) continue;  // never seen: not yet armed, not a timeout
      if (!watchdogs_enabled) continue;
      if (IsUnmonitored(group)) continue;  // checked by nobody: no latch and no report
      const bool critical = !IsNonCritical(group);
      const int  limit    = critical ? thresholds_.sensor_timeout_ms
                                    : thresholds_.non_critical_sensor_timeout_ms;
      const long long age = now_ms - source.last_ms;
      if (age <= limit) continue;
      if (critical) {
        latch_reason = "sensor_stale";
        latch_detail = group + " silent for " + std::to_string(age) + " ms (limit " +
                       std::to_string(limit) + " ms)";
        break;
      }
      // Non-critical timeout: throttled stderr warning, do NOT latch.
      // The upper body is not balance-critical; a damping latch would drop the robot.
      const long long last_warn = noncritical_stale_warn_ms_[group];
      if (now_ms - last_warn >= 1000 || last_warn < 0) {
        noncritical_stale_warn_ms_[group] = now_ms;
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "[safety] REPORT (no latch): %s silent for %lld ms (limit %d ms, group is non-critical)\n",
                      group.c_str(), static_cast<long long>(age), limit);
        warning += buf;  // keep every stale group's line, not only the last one
      }
    }
  }
  // File I/O and the latch stay outside the sources lock: Latch takes latch_mutex_, and no
  // caller may ever take the two mutexes in the other order.
  if (!warning.empty()) std::fputs(warning.c_str(), stderr);
  if (!latch_reason.empty()) {
    Latch(latch_reason, latch_detail);
    return false;
  }
  return true;
}

bool SafetySupervisor::CheckAction(long long now_ms, bool rl_active)
{
  if (latched_.load(std::memory_order_acquire)) return false;
  if (!rl_active) return true;
  Source action;
  {
    std::lock_guard<std::mutex> lock(sources_mutex_);
    action = action_;
  }
  if (!action.armed) {
    // RL is active but no action has ever been accepted: treat as stale.
    Latch("action_stale", "no policy action accepted since RL start");
    return false;
  }
  if (now_ms - action.last_ms > thresholds_.action_timeout_ms) {
    Latch("action_stale", "no fresh valid action for " + std::to_string(now_ms - action.last_ms) + " ms (limit " +
                              std::to_string(thresholds_.action_timeout_ms) + " ms)");
    return false;
  }
  return true;
}

bool SafetySupervisor::CheckAction(safety_time::MonotonicTimeMs now_ms, bool rl_active)
{
  return CheckAction(now_ms.count(), rl_active);
}

bool SafetySupervisor::CheckJoy(long long now_ms, bool ps5_mode)
{
  if (latched_.load(std::memory_order_acquire)) return false;
  if (!ps5_mode) return true;
  Source joy;
  {
    std::lock_guard<std::mutex> lock(sources_mutex_);
    joy = joy_;
  }
  if (!joy.armed) return true;  // nothing seen yet; the /joy subscription arms it
  if (now_ms - joy.last_ms > thresholds_.joy_timeout_ms) {
    Latch("joy_timeout", "/joy silent for " + std::to_string(now_ms - joy.last_ms) + " ms (limit " +
                             std::to_string(thresholds_.joy_timeout_ms) + " ms)");
    return false;
  }
  return true;
}

bool SafetySupervisor::CheckLoopGap(long long now_ms, bool watchdogs_enabled)
{
  if (latched_.load(std::memory_order_acquire)) return false;
  // Nothing is commanded: the gap is not a fault and must not carry forward as debt.  Moving the
  // tick forward means the first enabled iteration measures its own, short gap instead of the
  // freeze that happened while the joints were limp.
  if (!watchdogs_enabled) {
    last_loop_tick_ms_ = now_ms;
    return true;
  }
  if (last_loop_tick_ms_ >= 0) {
    const long long gap = now_ms - last_loop_tick_ms_;
    if (gap > thresholds_.loop_gap_latch_ms) {
      Latch("loop_gap", "control loop gap of " + std::to_string(gap) + " ms (limit " +
                            std::to_string(thresholds_.loop_gap_latch_ms) + " ms)");
      last_loop_tick_ms_ = now_ms;
      return false;
    }
  }
  last_loop_tick_ms_ = now_ms;
  return true;
}

long long SafetySupervisor::WorstSensorAgeUs(long long now_ms) const
{
  std::lock_guard<std::mutex> lock(sources_mutex_);
  long long worst_ms = -1;
  for (const auto &[name, source] : sensors_) {
    (void)name;
    if (!source.armed || source.last_ms < 0) continue;
    const long long age_ms = now_ms - source.last_ms;
    if (age_ms > worst_ms) worst_ms = age_ms;
  }
  return worst_ms < 0 ? -1 : worst_ms * 1000;
}

long long SafetySupervisor::WorstCriticalSensorAgeUs(long long now_ms) const
{
  std::lock_guard<std::mutex> lock(sources_mutex_);
  long long worst_ms = -1;
  for (const auto &[name, source] : sensors_) {
    if (!source.armed || source.last_ms < 0) continue;
    if (IsNonCritical(name)) continue;
    if (IsUnmonitored(name)) continue;
    const long long age_ms = now_ms - source.last_ms;
    if (age_ms > worst_ms) worst_ms = age_ms;
  }
  return worst_ms < 0 ? -1 : worst_ms * 1000;
}

std::vector<std::pair<std::string, long long>> SafetySupervisor::StaleNonCriticalGroups(long long now_ms) const
{
  std::lock_guard<std::mutex> lock(sources_mutex_);
  std::vector<std::pair<std::string, long long>> result;
  for (const auto &[name, source] : sensors_) {
    if (!source.armed || source.last_ms < 0) continue;
    if (!IsNonCritical(name)) continue;
    if (IsUnmonitored(name)) continue;
    const long long age = now_ms - source.last_ms;
    if (age > thresholds_.non_critical_sensor_timeout_ms) {
      result.emplace_back(name, age);
    }
  }
  return result;
}

void SafetySupervisor::CountLimitSaturation(int joint_index)
{
  (void)joint_index;
  limit_saturation_count_.fetch_add(1, std::memory_order_relaxed);
}

void SafetySupervisor::MarkTilt(double tilt_deg, long long now_ms)
{
  if (!std::isfinite(tilt_deg)) return;  // defensive: same guard as ProjectedGravity
  last_tilt_deg_.store(tilt_deg, std::memory_order_release);
  last_tilt_ms_ = now_ms;
}

bool SafetySupervisor::CheckTilt(long long now_ms, bool rl_active)
{
  if (latched_.load(std::memory_order_acquire)) return false;
  if (!rl_active) {
    // JOINT_DEFAULT / OBSERVE_ONLY: rigging and manual placement legitimately tilt
    // the pelvis far and long. Only update the status value, never latch.
    tilt_above_since_ms_ = -1;
    return true;
  }
  // Fail-open on stale tilt samples: a dead IMU is the sensor watchdog's job.
  if (last_tilt_ms_ < 0 || now_ms - last_tilt_ms_ > thresholds_.sensor_timeout_ms) {
    tilt_above_since_ms_ = -1;
    return true;
  }
  const double tilt = last_tilt_deg_.load(std::memory_order_acquire);
  if (tilt <= thresholds_.tilt_limit_deg) {
    tilt_above_since_ms_ = -1;  // back inside the limit: reset the fall timer
    return true;
  }
  if (tilt_above_since_ms_ < 0) tilt_above_since_ms_ = now_ms;  // start the timer
  const long long sustained_ms = now_ms - tilt_above_since_ms_;
  if (sustained_ms >= thresholds_.tilt_sustain_ms) {
    char detail[160];
    std::snprintf(detail, sizeof(detail),
                  "pelvis tilt %.1f deg (limit %.1f) sustained %lld ms (limit %d ms)",
                  tilt, thresholds_.tilt_limit_deg, sustained_ms, thresholds_.tilt_sustain_ms);
    Latch("tilt_exceeded", detail);
    return false;
  }
  return true;
}
