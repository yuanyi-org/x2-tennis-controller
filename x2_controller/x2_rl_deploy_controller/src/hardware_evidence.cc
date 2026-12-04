// HardwareRuntime: the evidence records the control loop writes.
//
// The per-sample record and the root-state record.
//
// This is a partial-class split: every hardware_*.cc file in this package defines members of
// the one class declared in hardware_runtime.h.

#include "x2_rl_deploy_controller/hardware_runtime.h"
#include "x2_rl_deploy_controller/anchor_contract.h"
#include "x2_rl_deploy_controller/hardware_config_ball.h"
#include "x2_rl_deploy_controller/mocap_frame_check.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"
#include "x2_rl_deploy_controller/ort_value_guard.h"
#include "x2_rl_deploy_controller/runtime_policy_logic.h"
#include "x2_rl_deploy_controller/ort_policy_engine.h"
#include "x2_rl_deploy_controller/x2_kinematics.h"
#include "x2_rl_deploy_controller/frame_timing.h"
#include "x2_rl_deploy_controller/detail/hardware_runtime_internal.h"

#include <onnxruntime_cxx_api.h>

#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <limits>
#include <map>
#include <sstream>
#include <string_view>
#include <thread>

// The receive diagnostics live in their own namespace; this translation unit names them
// directly.  These using-declarations are file-local.
using x2_rl_deploy_controller::CallbackTicket;
using x2_rl_deploy_controller::ReceiveDebug;
using x2_rl_deploy_controller::ReceiveCallbackProbe;
using x2_rl_deploy_controller::ReceiveSnapshot;
using x2_rl_deploy_controller::ReceiveTopic;
using x2_rl_deploy_controller::ReceiveTopicName;
using x2_rl_deploy_controller::SourceStampState;
using x2_rl_deploy_controller::TopicDiagnostics;
using x2_rl_deploy_controller::kReceiveTopicCount;

void HardwareRuntime::RecordSample(long long worst_sensor_age_us)
{
  EvidenceSample sample;
  sample.t_wall = this->now().seconds();
  sample.t_mono = static_cast<double>(NowUs() - start_mono_us_) / 1e6;
  // The policy manager tick is the counter the D5 lanes stamp into their trace, so recording it
  // here is what lets a reader join this row to a trace record without guessing an offset.
  sample.control_tick = static_cast<long long>(policy_manager_tick_.load(std::memory_order_acquire));
  sample.state  = static_cast<int>(mode_.load());
  sample.sensor_age_us = worst_sensor_age_us;
  // One lock, one copy: the coherent post-tick evidence bundle carries owner identity,
  // generation, observation, raw action, sequence and manager duration from the SAME accepted
  // command, so no lock or tick can split them (the retired control-loop snapshot used to leave
  // the obs block all zeros with a stale identity).
  ManagerEvidenceBundle evidence;
  {
    std::lock_guard<std::mutex> lock(inference_mutex_);
    evidence = latest_inference_.evidence;
    sample.action_age_us = latest_inference_.valid ? NowUs() - latest_inference_.created_us : -1;
    sample.inference_ms  = latest_inference_.inference_ms;
    sample.inference_seq = latest_inference_.seq;
  }
  sample.engagement_generation  = evidence.engagement_generation;
  sample.active_policy_identity = evidence.identity;
  sample.raw_action             = evidence.raw_action;
  // One copy of all six streams for this row: the copy takes each stream lock once and holds
  // none while the row is built.  Before this, two separate scopes took one mutex for all streams.
  // The raw motion-capture measurement the control tick used, before the pelvis conversion.
  if (ball_provider_) {
    x2::d5::BallWorldPose ball_world;
    if (ball_provider_->LatestBallWorld(&ball_world) && ball_world.valid) {
      sample.mocap_valid            = 1;
      sample.mocap_frame_id         = ball_world.frame_id;
      sample.mocap_capture_stamp_us = ball_world.capture_stamp_ns / 1000;
      sample.mocap_receipt_us       = ball_world.receipt_us;
      sample.ball_wx                = ball_world.position.x();
      sample.ball_wy                = ball_world.position.y();
      sample.ball_wz                = ball_world.position.z();
    }
    x2::d5::RobotBodyPose robot_pose;
    if (ball_provider_->LatestRobotBodyPose(&robot_pose) && robot_pose.valid) {
      sample.robot_wx = robot_pose.position.x();
      sample.robot_wy = robot_pose.position.y();
      sample.robot_wz = robot_pose.position.z();
      sample.robot_qw = robot_pose.orientation_wxyz.w();
      sample.robot_qx = robot_pose.orientation_wxyz.x();
      sample.robot_qy = robot_pose.orientation_wxyz.y();
      sample.robot_qz = robot_pose.orientation_wxyz.z();
    }
  }
  SensorBoard board;
  CopySensorBoard(&board);
  {
    const int n = static_cast<int>(metadata_.joint_names.size());
    sample.joint_pos.resize(static_cast<size_t>(n));
    sample.joint_vel.resize(static_cast<size_t>(n));
    sample.joint_effort.resize(static_cast<size_t>(n));
    sample.commanded_effort.resize(static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
      const auto it = board.joints.find(metadata_.joint_names[static_cast<size_t>(i)]);
      if (it == board.joints.end()) continue;
      sample.joint_pos[static_cast<size_t>(i)]  = it->second.position;
      sample.joint_vel[static_cast<size_t>(i)]  = it->second.velocity;
      sample.joint_effort[static_cast<size_t>(i)] = it->second.effort;
    }
    sample.quat_w = board.quat[0];
    sample.quat_x = board.quat[1];
    sample.quat_y = board.quat[2];
    sample.quat_z = board.quat[3];
    sample.ang_vel_x = board.ang_vel[0];
    sample.ang_vel_y = board.ang_vel[1];
    sample.ang_vel_z = board.ang_vel[2];
  }
  // The observation comes only from the accepted command's own this-tick input, and stays absent
  // (empty, width 0) when the manager recorded none; a prior tick's or another lane's vector is
  // never substituted.
  if (evidence.has_observation) {
    sample.observation = evidence.observation;
    sample.true_observation_width = static_cast<long long>(evidence.observation.size());
    // Fixed obs width for the whole run (see max_obs_size_): a run engaging both policies must
    // not change the CSV schema mid-file, and a stable schema is what the analyzer depends on.
    if (static_cast<long long>(sample.observation.size()) < max_obs_size_) {
      sample.observation.resize(static_cast<size_t>(max_obs_size_), 0.0F);
    }
  }
  for (const auto &name : metadata_joints_) {
    sample.target_position.push_back(last_target_position_.count(name) ? last_target_position_.at(name) : 0.0);
  }
  sample.published_position.reserve(last_published_position_.size());
  for (const auto &name : metadata_joints_) {
    sample.published_position.push_back(last_published_position_.count(name) ? last_published_position_.at(name) : 0.0);
    sample.published_stiffness.push_back(last_published_stiffness_.count(name) ? last_published_stiffness_.at(name) : 0.0);
    sample.published_damping.push_back(last_published_damping_.count(name) ? last_published_damping_.at(name) : 0.0);
  }
  {
    // Commanded torque of this cycle, from the published gains and the pipeline target.  This is
    // the DEMAND: the joint lock and the torque ceiling rewrite the target before it is published,
    // and `published_position` records what the actuator is sent.  Kept apart from `joint_effort`,
    // which stays whatever the source measured: the simulator reports a zero effort, so without
    // this block a sim run would have no torque in its evidence at all.
    sample.commanded_effort.assign(metadata_joints_.size(), 0.0);
    for (size_t i = 0; i < metadata_joints_.size(); ++i) {
      const std::string &name = metadata_joints_[i];
      const auto it = board.joints.find(name);
      const double q = it != board.joints.end() ? it->second.position : 0.0;
      const double dq = it != board.joints.end() ? it->second.velocity : 0.0;
      const double target = last_target_position_.count(name) ? last_target_position_.at(name) : 0.0;
      const double kp = last_published_stiffness_.count(name) ? last_published_stiffness_.at(name) : 0.0;
      const double kd = last_published_damping_.count(name) ? last_published_damping_.at(name) : 0.0;
      sample.commanded_effort[i] = kp * (target - q) + kd * (0.0 - dq);
    }
  }
  evidence_.PushSample(sample);
}

void HardwareRuntime::RecordRootStateEvidence()
{
  // Evidence: the measured root state plus its real provenance, or the provider's refusal
  // reason.  The event line is written once per second (the CSV ring holds control-tick rows, so
  // adding columns there would change the schema for one low-rate source).
  x2::d5::HardwareRootState state;
  std::string reason;
  if (root_state_provider_->Latest(&state, &reason)) {
    // The pelvis IMU acceleration and the relative-height state are reported with the measured
    // root state, so an observe-only run exposes the sensor convention (a specific force at rest
    // has a norm near 9.81 m/s^2; a gravity-compensated stream does not) and the height
    // convention (a relative origin, established only by an explicit reset).  Neither value is
    // inferred; both are measurements or their propagated state.
    double accel[3] = {0.0, 0.0, 0.0};
    bool have_accel = false;
    {
      // Narrow copy: only the pelvis IMU stream, never all six, and no lock held afterwards.
      const SensorImu imu = CopyTorsoImu();
      if (imu.has) {
        have_accel = true;
        accel[0] = imu.accel[0];
        accel[1] = imu.accel[1];
        accel[2] = imu.accel[2];
      }
    }
    const double accel_norm =
        have_accel ? std::sqrt(accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]) : 0.0;
    bool height_origin = false;
    double relative_height_m = 0.0;
    {
      std::lock_guard<std::mutex> lock(hardware_state_mutex_);
      height_origin = hardware_world_state_.relative_origin_established();
      if (height_origin) relative_height_m = hardware_world_state_.relative_height_m();
    }
    char line[640];
    std::snprintf(line, sizeof(line),
                  "x=%.3f y=%.3f vx=%.3f vy=%.3f yaw_rad=%.4f ready=%d sigma_x=%.4f "
                  "sigma_vy=%.4f sample_seq=%llu sensor_age_ms=%.1f sensor_stamp_ns=%lld "
                  "capture_mono_us=%lld accel_m_s2=(%.2f,%.2f,%.2f) accel_norm=%.2f "
                  "height_origin=%d rel_height_m=%.4f",
                  state.x, state.y, state.vx, state.vy, state.yaw_rad, state.ready ? 1 : 0,
                  state.sigma_x, state.sigma_vy,
                  static_cast<unsigned long long>(state.sample_seq),
                  static_cast<double>(state.sensor_age_us) / 1000.0,
                  static_cast<long long>(state.sensor_stamp_ns),
                  static_cast<long long>(state.capture_mono_us),
                  have_accel ? accel[0] : 0.0, have_accel ? accel[1] : 0.0,
                  have_accel ? accel[2] : 0.0, accel_norm, height_origin ? 1 : 0,
                  relative_height_m);
    evidence_.Event("root_state", line);
    return;
  }
  const auto stats = root_state_provider_->stats();
  evidence_.Event("root_state_unavailable",
                  reason + " (received=" + std::to_string(stats.received) +
                      " stale=" + std::to_string(stats.rejected_stale) +
                      " delayed=" + std::to_string(stats.rejected_delayed) +
                      " future=" + std::to_string(stats.rejected_future) +
                      " nonfinite=" + std::to_string(stats.rejected_nonfinite) +
                      " duplicate=" + std::to_string(stats.rejected_duplicate) +
                      " missing=" + std::to_string(stats.rejected_missing) +
                      " ready_stale=" + std::to_string(stats.rejected_ready_stale) + ")");
}

namespace
{
/// Stable evidence spelling of one ball-term joint match.  These names are part of the log
/// contract: an analyzer distinguishes a clock-skew `future` from a genuine `fallback`.
const char* BallJointMatchName(x2::BallJointMatch match)
{
  switch (match) {
    case x2::BallJointMatch::kNone: return "none";
    case x2::BallJointMatch::kExact: return "exact";
    case x2::BallJointMatch::kInterpolated: return "interpolated";
    case x2::BallJointMatch::kFuture: return "future";
    case x2::BallJointMatch::kFallback: return "fallback";
  }
  return "unknown";
}

/// The ball-term capture-time match fields of the 1 Hz ball_observation event.
std::string BallJointMatchDetail(const x2::BallJointMatchEvidence& evidence)
{
  const x2::BallJointMatch last = evidence.last.load(std::memory_order_relaxed);
  const long long      capture_age_us = evidence.capture_age_us.load(std::memory_order_relaxed);
  // -1 means "no ball term has been built yet"; print it as -1 ms rather than -0.001 ms.
  const double capture_age_ms =
      last == x2::BallJointMatch::kNone ? -1.0 : static_cast<double>(capture_age_us) / 1000.0;
  char text[192];
  std::snprintf(text, sizeof(text),
                "joint_match=%s capture_age_ms=%.1f joint_fallback_samples=%llu "
                "joint_future_samples=%llu",
                BallJointMatchName(last), capture_age_ms,
                static_cast<unsigned long long>(evidence.fallback.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(evidence.future.load(std::memory_order_relaxed)));
  return text;
}

/// The measured-joint ring fields of the 1 Hz ball_observation event.  `newest_age_ms` is the age
/// of the newest entry AT THIS EVIDENCE READ, not the capture age the term used.
std::string JointHistoryDetail(const x2::JointHistory& history, long long now_ros_us)
{
  const x2::JointHistory::Counters counters = history.counters();
  const long long newest_stamp_us = history.newest_stamp_us();
  char            text[640];
  std::snprintf(
      text, sizeof(text),
      "joint_ring_fill=%zu/%zu joint_ring_span_ms=%.1f joint_ring_newest_age_ms=%.1f "
      "joint_ring_pushes=%llu joint_ring_rejected=%llu joint_ring_exact=%llu "
      "joint_ring_interpolated=%llu joint_ring_too_old=%llu joint_ring_gap=%llu "
      "joint_ring_future=%llu joint_ring_unstamped=%llu joint_ring_skipped=%llu",
      history.size(), x2::JointHistory::kCapacity,
      static_cast<double>(history.span_us()) / 1000.0,
      newest_stamp_us > 0 ? static_cast<double>(now_ros_us - newest_stamp_us) / 1000.0 : -1.0,
      static_cast<unsigned long long>(counters.pushes),
      static_cast<unsigned long long>(counters.rejected),
      static_cast<unsigned long long>(counters.exact_hits),
      static_cast<unsigned long long>(counters.interpolated_hits),
      static_cast<unsigned long long>(counters.too_old),
      static_cast<unsigned long long>(counters.gaps),
      static_cast<unsigned long long>(counters.future),
      static_cast<unsigned long long>(counters.unstamped_pushes),
      static_cast<unsigned long long>(counters.skipped_pushes));
  return text;
}
}  // namespace

void HardwareRuntime::RecordBallObservationEvidence()
{
  // Evidence for the tennis ball term, at most once per second: the estimate the observation is
  // built from, or the reason there is none, plus how many observations have carried the zero
  // placeholder.  The point is printed in the frame the SAMPLE declares - `frame=pelvis` for motion
  // capture, the camera optical frame for stereo - and was never converted here; converting it
  // here would use a second, later joint snapshot and report a value the policy never saw.  The
  // `source=` field names the producer, so which frame `frame=` holds is readable and not inferred
  // from a payload string.
  //
  // The joint-match fields say whether the term converted at its capture time (exact or
  // interpolated), used the newest entry under clock skew (future), or fell back to this tick's
  // joints (fallback).  The ring fields make the same run auditable: a fill of 0 or a newest age
  // older than one tick means the feed seam is not running.
  const std::uint64_t without_estimate = ball_observations_without_estimate_.load();
  const long long     now_ros_us = this->now().nanoseconds() / 1000;
  const std::string   joint_match = BallJointMatchDetail(ball_joint_match_);
  const std::string   joint_ring = JointHistoryDetail(joint_history_, now_ros_us);
  if (cfg_.ball_observation.log_joint_history) {
    char history_line[640];
    std::snprintf(history_line, sizeof(history_line),
                  "fill=%zu/%zu span_ms=%.1f newest_stamp_us=%lld %s",
                  joint_history_.size(), x2::JointHistory::kCapacity,
                  static_cast<double>(joint_history_.span_us()) / 1000.0,
                  static_cast<long long>(joint_history_.newest_stamp_us()),
                  joint_ring.c_str());
    evidence_.Event("joint_history", history_line);
  }
  if (ball_provider_ == nullptr) {
    evidence_.Event("ball_observation_unavailable",
                    std::string(x2::d5::ball_observation_reason::kNotConfigured) +
                        " obs_without_ball=" + std::to_string(without_estimate) + " " +
                        joint_match + " " + joint_ring);
    return;
  }
  x2::d5::BallObservation estimate;
  std::string reason;
  // A source may carry counters of its own - motion capture reports the frame loss the shared store
  // cannot see - and the event gains them only when it has them, so a stereo event is unchanged.
  const std::string source_detail = ball_provider_->stats_detail();
  if (ball_provider_->Latest(&estimate, &reason)) {
    char line[1024];
    std::snprintf(line, sizeof(line),
                  "source=%s frame=%s x=%.4f y=%.4f z=%.4f sample_seq=%llu capture_stamp_us=%lld "
                  "arrival_us=%lld obs_without_ball=%llu %s %s",
                  ball_provider_->source_name(), estimate.frame_id.c_str(), estimate.point_m[0],
                  estimate.point_m[1], estimate.point_m[2],
                  static_cast<unsigned long long>(estimate.sample_seq),
                  static_cast<long long>(estimate.capture_stamp_us),
                  static_cast<long long>(estimate.arrival_us),
                  static_cast<unsigned long long>(without_estimate), joint_match.c_str(),
                  joint_ring.c_str());
    evidence_.Event("ball_observation", source_detail.empty() ? std::string(line)
                                                             : std::string(line) + " " + source_detail);
    return;
  }
  const auto  stats = ball_provider_->stats();
  std::string unavailable =
      reason + " (received=" + std::to_string(stats.received) +
      " nonfinite=" + std::to_string(stats.rejected_nonfinite) +
      " stamp_not_newer=" + std::to_string(stats.rejected_stamp_not_newer) +
      " epoch_restart=" + std::to_string(stats.accepted_epoch_restart) +
      " obs_without_ball=" + std::to_string(without_estimate) + ") " + joint_match + " " +
      joint_ring;
  if (!source_detail.empty()) { unavailable += " " + source_detail; }
  evidence_.Event("ball_observation_unavailable", unavailable);
}

void HardwareRuntime::RecordBoundedEvidence(long long now_us)
{
  // One call site for the low-rate evidence records, so the control loop stays one statement.
  // Both are evidence only and both are gated on a declaration: the measured root state on
  // `hardware.root_state`, the ball estimate on `hardware.ball_observation` or on a loaded standing
  // export that ends with a ball term (either tennis layout).  A launch with neither writes no new
  // evidence line.
  if (root_state_provider_ != nullptr && now_us - root_state_evidence_us_ >= 1000000) {
    root_state_evidence_us_ = now_us;
    RecordRootStateEvidence();
  }
  if ((ball_provider_ != nullptr || VelocityObservationDeclaresBallTerm(metadata_)) &&
      now_us - ball_evidence_us_ >= 1000000) {
    ball_evidence_us_ = now_us;
    RecordBallObservationEvidence();
  }
  // The frame self-check is called every tick and returns immediately unless a measurement window
  // is open, so an idle tick costs one atomic exchange and one branch.  Warning only, and it never
  // returns.
  RecordMocapFrameCheck(now_us);
}

void HardwareRuntime::RecordMocapFrameCheck(long long now_us)
{
  // One-time setup on the first control tick: the limits come from
  // `hardware.ball_observation.mocap.frame_check`, the transform is copied from the SAME parsed
  // block the ball source converts with, and the joint names are written once so the steady-state
  // tick only stores values.  This setup, and a checker failure's hinge-naming reason, are the
  // only allocations this check makes; the passing per-tick path allocates nothing.
  if (!mocap_frame_check_.configured) {
    mocap_frame_check_.config = MocapFrameCheckConfigFrom(cfg_.ball_observation);
    mocap_frame_check_.window.Configure(mocap_frame_check_.config);
    // The 12 leg hinges only, from the `leg` group: the checker walks the two six-hinge leg chains
    // and reads no other hinge, and every `CopyJoint` is a stream lock plus a string-keyed lookup.
    // The group is the model's own leg hinges in metadata order, so copying it once here means the
    // steady-state tick reads 12 joints instead of all 31.
    mocap_frame_check_.positions.clear();
    mocap_frame_check_.velocities.clear();
    const auto leg = std::find(group_order_.begin(), group_order_.end(), std::string("leg"));
    if (leg != group_order_.end()) {
      for (const std::string &name :
           group_names_[static_cast<std::size_t>(leg - group_order_.begin())]) {
        mocap_frame_check_.positions.push_back({name, 0.0F});
        mocap_frame_check_.velocities.push_back({name, 0.0F});
      }
    }
    mocap_frame_check_.configured = true;
  }
  if (!mocap_frame_check_.config.enabled || ball_provider_ == nullptr) { return; }

  // The measurement is REQUESTED, never automatic.  The console's 'c' sets the flag from its own
  // thread and the next control tick consumes it.  The lane is tested again here: the operator may
  // have stopped or switched between the key and this tick, and a window opened in the wrong lane
  // would count another lane's pose as this one's.
  if (mocap_frame_check_request_.exchange(false, std::memory_order_acq_rel)) {
    if (!FrameCheckLaneActive(mode_.load(), active_policy_.load())) {
      std::fprintf(stdout, "mocap frame check: 'c' ignored, it needs the a+3 standing lane\n");
      std::fflush(stdout);
    } else if (mocap_frame_check_.window.Start(now_us * 1000LL)) {
      std::fprintf(stdout, "mocap frame check: measuring for %.2f s\n",
                   static_cast<double>(mocap_frame_check_.config.measure_duration_s));
      std::fflush(stdout);
    } else {
      std::fprintf(stdout, "mocap frame check: already measuring, 'c' ignored\n");
      std::fflush(stdout);
    }
  }
  // No window, no work: an idle tick copies no joint and runs no forward kinematics.
  if (!mocap_frame_check_.window.running()) { return; }

  x2::d5::MocapFrameCheckTick tick;
  tick.enabled       = true;
  // The standing RL lane ONLY: `active_policy_` mirrors STANDING before any manager owns a policy,
  // so a family-only test measured JOINT_DEFAULT_HOLD too (run 20261111T032906Z).
  tick.standing_lane = FrameCheckLaneActive(mode_.load(), active_policy_.load());

  x2::d5::RobotBodyPose body;
  x2::d5::MocapFrameCheckResult result;
  if (ball_provider_->LatestRobotBodyPose(&body)) {
    // The pose stamp is the source's monotonic receipt instant, the same clock as `now_us`.  A stamp
    // just ahead of this tick's start is the callback racing the tick, not an old pose: clamp to 0.
    const long long age_us = now_us - body.stamp_ns / 1000LL;
    tick.pose_age_ms       = static_cast<int>(std::max(0LL, age_us) / 1000LL);
    tick.pose_available =
        age_us <= static_cast<long long>(mocap_frame_check_.config.max_pose_age_ms) * 1000LL;
  }
  if (tick.pose_available && tick.standing_lane) {
    // Only the values are written: the names were stored once above and a missing hinge becomes
    // NaN, which the checker refuses instead of measuring a stale value.
    for (std::size_t i = 0; i < mocap_frame_check_.positions.size(); ++i) {
      JointSample sample;
      if (CopyJoint(mocap_frame_check_.positions[i].name, &sample)) {
        mocap_frame_check_.positions[i].value  = static_cast<float>(sample.position);
        mocap_frame_check_.velocities[i].value = static_cast<float>(sample.velocity);
      } else {
        mocap_frame_check_.positions[i].value  = std::numeric_limits<float>::quiet_NaN();
        mocap_frame_check_.velocities[i].value = std::numeric_limits<float>::quiet_NaN();
      }
    }
    result = x2::d5::CheckMocapFrame(mocap_frame_check_.positions, mocap_frame_check_.velocities,
                                     body, mocap_frame_check_.config);
  }
  if (!mocap_frame_check_.window.Observe(now_us * 1000LL, tick, result)) { return; }

  // One report per window, on stdout because the contract puts this line there (not RCLCPP_WARN),
  // plus a second structured copy in the run's event log.  The counts always add up to the tick
  // count, so "50 ticks: 44 passed, 6 failed, 0 skipped" can be checked against the control rate.
  const x2::d5::MocapFrameCheckReport &report = mocap_frame_check_.window.LastReport();
  char text[640];
  std::snprintf(text, sizeof(text),
                "mocap frame check%s: %.2f s, %d ticks: %d passed, %d failed, %d skipped | "
                "worst normal %.2f deg (limit %.2f), worst offset %+.1f mm (limit %.1f), "
                "sole spread %.2f deg%s%s",
                report.interrupted ? " (interrupted, left a+3)" : "",
                static_cast<double>(report.elapsed_s), report.ticks, report.passed, report.failed,
                report.skipped, static_cast<double>(report.worst_normal_deg),
                static_cast<double>(mocap_frame_check_.config.max_normal_deg),
                static_cast<double>(report.worst_offset_mm),
                static_cast<double>(mocap_frame_check_.config.max_offset_mm),
                static_cast<double>(report.worst_sole_spread_deg),
                report.first_reason.empty() ? "" : ", first failure ",
                report.first_reason.c_str());
  std::fprintf(stdout, "%s\n", text);
  std::fflush(stdout);
  evidence_.Event("mocap_frame_check", text);
}

// The frame self-check lane, pinned at compile time so no build can widen it again.  Every
// non-RL_ACTIVE case below was reachable when the gate tested only the policy family, which is how
// run 20261111T032906Z measured the robot during JOINT_DEFAULT_HOLD, 16 s before the standing
// policy was even requested.  These live here rather than in the header because the class
// definition cannot use its own member function yet, and the header is at its line limit.
static_assert(HardwareRuntime::FrameCheckLaneActive(HardwareRuntime::Mode::RL_ACTIVE,
                                                    HardwareRuntime::ActivePolicy::STANDING),
              "the standing RL lane must run the frame self-check");
static_assert(!HardwareRuntime::FrameCheckLaneActive(HardwareRuntime::Mode::RL_BLEND,
                                                     HardwareRuntime::ActivePolicy::STANDING),
              "the blend into the lane is not the lane");
static_assert(!HardwareRuntime::FrameCheckLaneActive(HardwareRuntime::Mode::JOINT_DEFAULT_TRANSITION,
                                                     HardwareRuntime::ActivePolicy::STANDING),
              "the joint-default transition must not run the frame self-check");
static_assert(!HardwareRuntime::FrameCheckLaneActive(HardwareRuntime::Mode::JOINT_DEFAULT_HOLD,
                                                     HardwareRuntime::ActivePolicy::STANDING),
              "the joint-default hold must not run the frame self-check");
static_assert(!HardwareRuntime::FrameCheckLaneActive(HardwareRuntime::Mode::DAMPING,
                                                     HardwareRuntime::ActivePolicy::STANDING),
              "DAMPING must not run the frame self-check");
static_assert(!HardwareRuntime::FrameCheckLaneActive(HardwareRuntime::Mode::LATCHED_DAMPING,
                                                     HardwareRuntime::ActivePolicy::STANDING),
              "the latched damping must not run the frame self-check");
static_assert(!HardwareRuntime::FrameCheckLaneActive(HardwareRuntime::Mode::OBSERVE_ONLY,
                                                     HardwareRuntime::ActivePolicy::STANDING),
              "observe-only must not run the frame self-check");
static_assert(!HardwareRuntime::FrameCheckLaneActive(HardwareRuntime::Mode::RL_ACTIVE,
                                                     HardwareRuntime::ActivePolicy::TENNIS),
              "the tennis lane must not run the standing frame self-check");
static_assert(!HardwareRuntime::FrameCheckLaneActive(HardwareRuntime::Mode::RL_ACTIVE,
                                                     HardwareRuntime::ActivePolicy::TRACKING),
              "a tracking lane must not run the standing frame self-check");
