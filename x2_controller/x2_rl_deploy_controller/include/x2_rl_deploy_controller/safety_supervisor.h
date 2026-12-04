#pragma once

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/safety_time.h"

/**
 * @brief Watchdogs and the irreversible damping latch (design section 10).
 *
 * All thresholds are expressed in milliseconds against a monotonic millisecond clock the
 * caller supplies, so unit tests can drive the clock. The latch is idempotent, records the
 * first reason, and has no clear path: recovery is a process restart.
 *
 * Threading.  The runtime calls this object from four threads:
 *  - ROS executor thread: the subscription callbacks call MarkSensor and MarkJoy.
 *  - Inference thread: PolicyManager::Tick calls MarkAction through its mark_action hook.
 *  - Control loop thread (500 Hz): CheckSensors/CheckAction/CheckJoy/CheckLoopGap/MarkTilt/
 *    CheckTilt/StaleNonCriticalGroups/Worst*AgeUs and most Latch calls.
 *  - Keyboard thread and ROS service handlers: latched()/reason()/detail()/tilt() and Latch.
 * The freshness sources behind those calls are synchronized by `sources_mutex_`; the latch
 * metadata is published under `latch_mutex_` before the `latched_` flag, so a reader that sees
 * latched() == true always sees the complete winning reason/detail pair.  SetThresholds must
 * run before any thread starts (the constructor does this); the tilt timers, loop-gap tick and
 * saturation counter are touched by one thread each and are documented in place.
 */
class SafetySupervisor
{
 public:
  struct Thresholds
  {
    /// Timeout for a CHECKED balance-critical group (leg, waist, pelvis IMU, chest IMU).
    int sensor_timeout_ms{100};
    /// Reporting tolerance for a group listed in non_critical_groups (upper body).  Such a group
    /// is reported and never latches, whatever this timeout is.
    int non_critical_sensor_timeout_ms{500};
    int action_timeout_ms{100};   // no fresh valid policy action during RL
    int loop_gap_latch_ms{100};   // a single 500 Hz loop gap above this latches
    int joy_timeout_ms{1000};     // /joy silence in PS5 mode

    // Upper-body sensor groups whose staleness is reported but never latches (arm is
    // not balance-critical; a damping latch from an arm timeout would drop the
    // robot). Groups not in this list remain balance-critical.
    std::vector<std::string> non_critical_groups;
    // Groups the watchdog does not check at all: no latch and no staleness report (the head).
    // They are still marked, so the evidence age keeps showing them, and they are excluded
    // from the worst-critical-age value.
    std::vector<std::string> unmonitored_groups;

    // Pelvis fall watchdog: tilt is the angle between the body z-axis and world z
    // (rotation-invariant). Only RL modes can latch — JOINT_DEFAULT covers rigging
    // and manual placement where large sustained tilt is legitimate.
    double tilt_limit_deg{60.0};   // tilt beyond this starts the fall timer
    int    tilt_sustain_ms{500};   // sustained tilt above the limit latches
  };

  void SetThresholds(const Thresholds &t) { thresholds_ = t; }

  /// Latch with a reason. Idempotent: the first reason wins and is preserved.  Safe to call
  /// from any runtime thread; the winning reason/detail pair is fully published before
  /// latched() can return true.
  void Latch(const std::string &reason, const std::string &detail);

  /// True once latched. Never becomes false again for the life of the process.
  bool latched() const { return latched_.load(std::memory_order_acquire); }
  /// The winning latch reason.  Callers must check latched() first: once it is true this
  /// reference names immutable published metadata, so it stays valid for the process and for
  /// every reader thread.  The lock covers the (single) write during Latch only.
  const std::string &reason() const
  {
    std::lock_guard<std::mutex> lock(latch_mutex_);
    return reason_;
  }
  /// The winning latch detail.  Same contract as reason().
  const std::string &detail() const
  {
    std::lock_guard<std::mutex> lock(latch_mutex_);
    return detail_;
  }

  // --- per-source freshness, in monotonic milliseconds -------------------------------
  // A source is "armed" once its first sample has arrived; the timeout only applies after
  // that, so a controller that starts before the sensors do is not instantly latched.
  /// Pre-register a sensor group before the runtime threads start.  A registered group starts
  /// UNARMED with no timestamp, exactly like a source that has never been seen: it is never
  /// treated as a timeout until MarkSensor receives a real sample, so registration never
  /// fabricates armed state.  Registration is idempotent and never re-arms or rewrites an
  /// existing source.  Calling it before the subscription and control threads exist keeps the
  /// source vector from growing under a concurrent read (MarkSensor still inserts a group it
  /// has not seen before, so an unregistered source keeps working).
  void RegisterSensor(const std::string &group);
  /// Register every group in order.  Same contract as RegisterSensor.
  void RegisterSensors(const std::vector<std::string> &groups);
  void MarkSensor(const std::string &group, long long now_ms);
  // Keep the legacy integer entry point for existing callers. New bindings should use the
  // strongly typed overload so the unit conversion is visible at the call site.
  void MarkAction(long long now_ms);
  void MarkAction(safety_time::MonotonicTimeMs now_ms);
  void MarkJoy(long long now_ms);

  /// Check all armed sensor groups.  `watchdogs_enabled` enables the sensor watchdog: the
  /// runtime passes it true only while the controller commands a posture or a policy
  /// (JOINT_DEFAULT_TRANSITION through RL_ACTIVE).  In DAMPING, LATCHED_DAMPING and
  /// OBSERVE_ONLY nothing is commanded, so a stale sample cannot make the robot do anything and
  /// this check neither latches nor reports.  An unarmed group is never timed out either, so a
  /// startup that precedes the first sample cannot latch.  Returns false and latches on timeout
  /// when enabled.
  /// A CHECKED group uses `sensor_timeout_ms`.  Groups in thresholds_.unmonitored_groups are
  /// skipped entirely.  Groups in thresholds_.non_critical_groups are reported at
  /// `non_critical_sensor_timeout_ms` and never latch — the control loop queries
  /// StaleNonCriticalGroups() separately for evidence events.
  bool CheckSensors(long long now_ms, bool watchdogs_enabled);
  /// True when the policy action is fresh enough. Latches when stale in RL.
  bool CheckAction(long long now_ms, bool rl_active);
  bool CheckAction(safety_time::MonotonicTimeMs now_ms, bool rl_active);
  /// True while /joy is fresh enough in PS5 mode. Latches on timeout.
  bool CheckJoy(long long now_ms, bool ps5_mode);

  /// A 500 Hz loop gap above loop_gap_latch_ms latches on the next iteration.
  /// `watchdogs_enabled` has the same meaning as in CheckSensors: while nothing is commanded
  /// the gap is measured and discarded, so a scheduling freeze during the start state cannot
  /// latch and cannot fire later against a stale tick.
  /// Returns true to continue (no latch), false once latched.
  bool CheckLoopGap(long long now_ms, bool watchdogs_enabled);

  // --- pelvis tilt (fall) watchdog -----------------------------------------------------
  /// Record the current pelvis tilt in degrees (angle between body z and world z).
  /// Called every control cycle regardless of mode; CheckTilt decides latch eligibility.
  void   MarkTilt(double tilt_deg, long long now_ms);
  /// True while tilt is within the limit (or the watchdog is disabled/not in RL).
  /// Latches "tilt_exceeded" when tilt > limit sustained for tilt_sustain_ms in RL modes.
  /// Tilt samples older than sensor_timeout_ms reset the timer (fail-open: a dead IMU
  /// is the sensor watchdog's job, not this one's).
  bool   CheckTilt(long long now_ms, bool rl_active);
  /// Last marked tilt in degrees (-1 when never marked). Status/evidence only.
  double tilt() const { return last_tilt_deg_.load(std::memory_order_acquire); }

  /// Worst armed-sensor age in microseconds at `now_ms`, or -1 when no source is armed yet.
  /// Evidence only: the watchdog decision itself stays in CheckSensors/CheckAction.
  long long WorstSensorAgeUs(long long now_ms) const;

  /// Worst CRITICAL (checked, balance-critical, non-excluded) armed-sensor age in microseconds,
  /// or -1 when no critical source is armed yet. Used by PrintStatus and the latch
  /// decision path to ignore a chronically stale arm and an unmonitored head.
  long long WorstCriticalSensorAgeUs(long long now_ms) const;

  /// Groups in thresholds_.non_critical_groups whose sensor data is currently stale
  /// at `now_ms`. Each entry carries (group-name, age-ms). The control loop uses this
  /// to emit a throttled evidence event, so the operator knows the arm is dark but
  /// the watchdog has not latched.
  std::vector<std::pair<std::string, long long>> StaleNonCriticalGroups(long long now_ms) const;

  /// Joint-limit saturation counter, reported in the run summary.
  void CountLimitSaturation(int joint_index);
  long long limit_saturation_count() const { return limit_saturation_count_.load(); }

 private:
  struct Source
  {
    long long last_ms{-1};
    bool      armed{false};
  };

  // Source freshness crosses threads, so every read and write of these three members takes
  // sources_mutex_.  Writers: ROS executor thread (MarkSensor/MarkJoy) and the inference
  // thread (MarkAction).  Readers: the control loop and the keyboard/status thread through the
  // Check*/Worst*AgeUs/StaleNonCriticalGroups methods.  The critical sections are short list
  // scans, and Latch never takes this mutex, so there is no lock cycle.
  mutable std::mutex sources_mutex_;
  std::vector<std::pair<std::string, Source>> sensors_;
  Source                                      action_;
  Source                                      joy_;

  // Set once by SetThresholds before the runtime threads start and only read afterwards, so it
  // is not guarded by sources_mutex_.  IsNonCritical/IsUnmonitored classify groups from these
  // lists during the locked scan.
  Thresholds     thresholds_;

  // Latch metadata.  latched_ is the publication flag; reason_/detail_ are written exactly
  // once, under latch_mutex_, BEFORE latched_ is set, so a reader that observes latched() ==
  // true sees the complete winning pair.  There is no clear path.
  mutable std::mutex latch_mutex_;
  std::atomic<bool> latched_{false};
  std::string    reason_;
  std::string    detail_;

  // Loop-gap state: CheckLoopGap runs only on the control loop thread, so the tick stays
  // unguarded; no callback reads or writes it.
  long long      last_loop_tick_ms_{-1};

  // Joint-limit saturation counter: incremented by the command pipeline and read for the run
  // summary.  Atomic; no other synchronization is needed.
  std::atomic<long long> limit_saturation_count_{0};

  // Throttle map for non-critical stale warnings (group -> last-reported-ms).  It is touched
  // only by CheckSensors (control loop thread) and guarded by sources_mutex_ because it is
  // updated inside the same locked scan.  The supervisor prints to stderr at most once per
  // second per group.
  mutable std::map<std::string, long long> noncritical_stale_warn_ms_;

  // Pelvis tilt (fall) watchdog state.  MarkTilt/CheckTilt run only on the control loop
  // thread, so the two timers stay unguarded; last_tilt_deg_ is atomic because the keyboard
  // status reader reads it through tilt().
  std::atomic<double> last_tilt_deg_{-1.0};  // last marked tilt (status/evidence)
  long long           last_tilt_ms_{-1};     // last MarkTilt time (staleness reset)
  long long           tilt_above_since_ms_{-1};  // when tilt first exceeded the limit

  bool IsNonCritical(const std::string &group) const
  {
    return std::find(thresholds_.non_critical_groups.begin(),
                     thresholds_.non_critical_groups.end(), group) !=
           thresholds_.non_critical_groups.end();
  }

  /// True for a group the watchdog does not check at all (no latch, no report).
  bool IsUnmonitored(const std::string &group) const
  {
    return std::find(thresholds_.unmonitored_groups.begin(),
                     thresholds_.unmonitored_groups.end(), group) !=
           thresholds_.unmonitored_groups.end();
  }
};
