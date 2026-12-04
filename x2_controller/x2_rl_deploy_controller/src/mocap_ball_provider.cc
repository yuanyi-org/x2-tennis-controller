// The motion-capture ball source: subscription, payload-to-sample conversion and the console lines.
//
// Everything that decides what to do with a sample - ordering, the publisher-restart epoch, the
// three-slot retention (latest-three or the opt-in spaced selection) and the per-read ages - belongs
// to `BallSampleStore`, which the stereo source shares.  This file owns only what a ROS source must
// own (see the header for the stamping and QoS rationale).

#include "x2_rl_deploy_controller/mocap_ball_provider.h"

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>

#include "x2_rl_deploy_controller/ball_sample_store.h"

namespace x2::d5 {
namespace {

bool Fail(std::string* reason, const char* identifier)
{
  if (reason != nullptr) { *reason = identifier; }
  return false;
}

/// Microseconds since the steady-clock epoch.  The controller's `CLOCK_MONOTONIC` and this clock are
/// the same clock on Linux, the deployment target, so an arrival instant recorded here is comparable
/// with the runtime's own monotonic values.  It identifies a receipt and is never an age.
MonotonicTimeUs NowMonoUs()
{
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/// The one clock an age is measured on, in microseconds.  The capture stamp of a mocap sample is
/// taken on this same clock, so subtracting one from the other is meaningful.
std::int64_t NowRosUs(const rclcpp::Clock::SharedPtr& clock)
{
  return clock->now().nanoseconds() / 1000;
}

}  // namespace

struct MocapBallProvider::Impl
{
  explicit Impl(BallHistoryMode mode) : store(mode) {}

  MocapBallConfig config;

  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr subscription;

  /// Copied from the node at construction so a refusal can be logged from the callback.
  rclcpp::Logger logger{rclcpp::get_logger("mocap_ball_provider")};

  /// The node's clock: the domain the capture stamp and every age are in.  Set only when a node was
  /// supplied, which is the only case a sample can arrive in.
  rclcpp::Clock::SharedPtr ros_clock;

  /// The accepted samples and every rule about them, shared with the stereo source.
  BallSampleStore store;

  /// True when a node was supplied and the subscription exists.  A provider built without a node
  /// has no clock to age a sample on, so it refuses reads the way an unconfigured stereo provider
  /// does.
  bool configured{false};

  /// ONE mutex for the counters and the frame-id ordering state below: the subscription callback
  /// writes them from one thread while the 1 Hz evidence line reads them from another.  The store
  /// keeps its own lock and never takes this one, so the two cannot deadlock.
  mutable std::mutex counters_mutex_;
  MocapStats         counters;
  /// `frame_id` of the newest ACCEPTED frame; a later frame must be strictly greater.
  bool      has_accepted_frame_id{false};
  long long last_accepted_frame_id{-1};
  /// The pose of the configured `robot_body` from the newest frame that MEASURED it, with the
  /// monotonic receipt instant of that frame.  It does not wait for a ball: a standing robot usually
  /// has the ball out of view, and the frame self-check needs the pelvis pose exactly then.
  /// Guarded by `counters_mutex_`, the same lock the counters use, because the 500 Hz runtime reads
  /// it from another thread than the subscription callback.
  RobotBodyPose robot_body_pose;
  /// The newest accepted ball in the capture world frame. Guarded by `counters_mutex_`, like the
  /// pose above, because the subscription callback writes it and the evidence row reads it.
  BallWorldPose ball_world_pose;
  /// The frame-id ordering of the stored POSE, kept apart from the sample ordering: a frame whose
  /// ball is untracked never reaches the sample ordering, so it cannot advance that one.
  bool      has_robot_body_frame_id{false};
  long long last_robot_body_frame_id{-1};
  /// True once the one console line for a refusing payload has been written, so a source that
  /// keeps sending unusable frames cannot flood the log at message rate.
  bool decode_failure_logged{false};
  /// True once the one console line for a frame-id counter restart has been written: a relay that
  /// restarts more than once is still counted by `frame_id_restart`, but the log says it once.
  bool frame_id_restart_logged{false};

  void OnFrame(const std_msgs::msg::String::ConstSharedPtr& message);
  void RefuseFrame(const std::string& reason);
  /// Decode one payload and store its pelvis pose when THAT body is tracked, before the ball can
  /// refuse the frame: the frame self-check exists for a robot standing still, and a standing robot
  /// usually has the ball out of view.  Returns false with `reason` when the frame as a whole was
  /// refused; `frame` is untouched then, as always.  The ball path is unchanged by the pose store.
  bool DecodeFrame(const std_msgs::msg::String& message, MonotonicTimeUs arrival_us,
                   MocapFrame* frame, std::string* reason);
  /// Copy one tracked `robot_body` pose and its monotonic receipt instant into the slot
  /// `LatestRobotBodyPose` reads.  A pose whose `frame_id` is not newer than the stored one is
  /// refused, so an out-of-order frame cannot replace a newer pose; a `frame_id` that jumps back by
  /// more than `kFrameIdRestartBackwardJump` is a relay restart, not a late frame, and re-baselines
  /// the pose ordering exactly as the sample ordering does.
  void RememberRobotBodyPose(const MocapRobotBody& robot_body, MonotonicTimeUs arrival_us);
  void RememberBallWorld(const MocapFrame& frame, MonotonicTimeUs arrival_us);
};

MocapBallProvider::MocapBallProvider(rclcpp::Node* node, const MocapBallConfig& config)
    : impl_(std::make_unique<Impl>(config.history))
{
  impl_->config = config;
  if (node == nullptr) { return; }
  impl_->configured = true;
  impl_->logger = node->get_logger();
  impl_->ros_clock = node->get_clock();
  // Depth 1, best effort: the newest frame is the only useful one, and a best-effort subscriber is
  // compatible with the relay's RELIABLE publisher as well as with a best-effort one.
  const rclcpp::QoS qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
  impl_->subscription = node->create_subscription<std_msgs::msg::String>(
      config.topic, qos, [this](std_msgs::msg::String::ConstSharedPtr message) {
        impl_->OnFrame(message);
      });
}

MocapBallProvider::~MocapBallProvider() = default;

void MocapBallProvider::Impl::RefuseFrame(const std::string& reason)
{
  bool log_it = false;
  {
    std::lock_guard<std::mutex> lock(counters_mutex_);
    // Tracking loss is a normal motion-capture event and is counted on its own; everything else is
    // a payload this source could not use.
    if (reason == mocap_ball_reason::kTrackingInvalid) {
      ++counters.tracking_invalid;
    } else {
      ++counters.decode_failures;
    }
    if (!decode_failure_logged) {
      decode_failure_logged = true;
      log_it = true;
    }
  }
  // The store never saw this candidate, so it cannot record why: without this a read would report
  // `no_estimate_yet` while unusable frames keep arriving, and a mocap run would be undiagnosable.
  // Called OUTSIDE the counters lock, which is never held while the store's own lock is taken.
  store.NoteRejection(reason.c_str());
  if (log_it) {
    RCLCPP_WARN(logger,
                "mocap ball: refusing a frame on %s (%s); this line is written once per run and "
                "the counters keep counting",
                config.topic.c_str(), reason.c_str());
  }
}

void MocapBallProvider::Impl::RememberBallWorld(const MocapFrame& frame, MonotonicTimeUs arrival_us)
{
  std::lock_guard<std::mutex> lock(counters_mutex_);
  ball_world_pose.valid            = true;
  ball_world_pose.frame_id         = frame.frame_id;
  ball_world_pose.receipt_us       = static_cast<std::int64_t>(arrival_us);
  ball_world_pose.capture_stamp_ns =
      static_cast<std::int64_t>(arrival_us) * 1000 -
      static_cast<std::int64_t>(std::llround(config.capture_offset_s * 1e6)) * 1000;
  ball_world_pose.position = Eigen::Vector3f(static_cast<float>(frame.ball.position_m[0]),
                                             static_cast<float>(frame.ball.position_m[1]),
                                             static_cast<float>(frame.ball.position_m[2]));
}

bool MocapBallProvider::LatestBallWorld(BallWorldPose* out) const
{
  std::lock_guard<std::mutex> lock(impl_->counters_mutex_);
  if (!impl_->ball_world_pose.valid) { return false; }
  if (out != nullptr) { *out = impl_->ball_world_pose; }
  return true;
}

void MocapBallProvider::Impl::RememberRobotBodyPose(const MocapRobotBody& robot_body,
                                                    MonotonicTimeUs arrival_us)
{
  std::lock_guard<std::mutex> lock(counters_mutex_);
  if (has_robot_body_frame_id && robot_body.frame_id <= last_robot_body_frame_id &&
      robot_body.frame_id >= last_robot_body_frame_id - kFrameIdRestartBackwardJump) {
    return;
  }
  has_robot_body_frame_id  = true;
  last_robot_body_frame_id = robot_body.frame_id;
  robot_body_pose.valid    = true;
  robot_body_pose.stamp_ns = static_cast<std::int64_t>(arrival_us) * 1000;
  robot_body_pose.position = Eigen::Vector3f(static_cast<float>(robot_body.body.position_m[0]),
                                             static_cast<float>(robot_body.body.position_m[1]),
                                             static_cast<float>(robot_body.body.position_m[2]));
  robot_body_pose.orientation_wxyz =
      Eigen::Quaternionf(static_cast<float>(robot_body.body.orientation_xyzw[3]),
                         static_cast<float>(robot_body.body.orientation_xyzw[0]),
                         static_cast<float>(robot_body.body.orientation_xyzw[1]),
                         static_cast<float>(robot_body.body.orientation_xyzw[2]));
}

bool MocapBallProvider::Impl::DecodeFrame(const std_msgs::msg::String& message,
                                          MonotonicTimeUs arrival_us, MocapFrame* frame,
                                          std::string* reason)
{
  MocapRobotBody robot_body;
  const bool     decoded = DecodeMocapFrame(message.data, config, frame, &robot_body, reason);
  // Stamped at RECEIPT on the monotonic clock, not with the payload's capture stamp: that stamp is
  // on the ROS clock, a different epoch from the runtime's tick.  Stored before the ball can
  // refuse the frame, and independently of it, so a robot standing still with the ball out of view
  // still feeds the frame self-check.
  if (robot_body.body.tracking_valid) { RememberRobotBodyPose(robot_body, arrival_us); }
  if (decoded) { RememberBallWorld(*frame, arrival_us); }
  return decoded;
}

void MocapBallProvider::Impl::OnFrame(const std_msgs::msg::String::ConstSharedPtr& message)
{
  // The receipt instant, taken first: the capture stamp below is this instant minus the measured
  // differential offset, so the decode cost never leaks into the stamp.
  const std::int64_t      receipt_us = NowRosUs(ros_clock);
  const MonotonicTimeUs   arrival_us = NowMonoUs();
  {
    std::lock_guard<std::mutex> lock(counters_mutex_);
    ++counters.frames_received;
  }

  MocapFrame  frame;
  std::string reason;
  if (!DecodeFrame(*message, arrival_us, &frame, &reason)) {
    RefuseFrame(reason);
    return;
  }

  // Ordering on the payload's own `frame_id`, before the conversion: a frame that arrived late is
  // older evidence than the sample already stored, and the store cannot see this - its stamps are
  // receipt times, which always increase.
  //
  // A `frame_id` that jumps BACKWARDS by more than `kFrameIdRestartBackwardJump` is NOT a late
  // frame: the relay or Motive began counting again.  It is accepted and the frame-id ordering is
  // re-baselined on it, because refusing it would refuse every frame of the new run until the
  // counter passed the old value - about 52 minutes for the measured 358118.  The restart is
  // counted and logged once, so a mid-run restart is visible instead of silent.  A smaller
  // backwards step is still an ordinary out-of-order frame and is refused.
  bool      log_frame_id_restart = false;
  bool      frame_id_restart     = false;
  bool      frame_id_not_newer   = false;
  long long previous_frame_id    = -1;
  {
    std::lock_guard<std::mutex> lock(counters_mutex_);
    ++counters.frames_decoded;
    if (has_accepted_frame_id && frame.frame_id <= last_accepted_frame_id) {
      if (frame.frame_id < last_accepted_frame_id - kFrameIdRestartBackwardJump) {
        ++counters.frame_id_restart;
        frame_id_restart        = true;
        previous_frame_id       = last_accepted_frame_id;
        log_frame_id_restart    = !frame_id_restart_logged;
        frame_id_restart_logged = true;
        // Re-baseline: the new counter's ids are unrelated to the old one's, so the next accepted
        // frame starts a fresh gap count instead of reporting millions of ids that never existed.
        has_accepted_frame_id  = false;
        last_accepted_frame_id = -1;
      } else {
        ++counters.non_monotonic_frame_id;
        frame_id_not_newer = true;
      }
    }
  }
  if (frame_id_not_newer) {
    // Recorded as the read reason, outside the counters lock: the store never saw this frame.
    store.NoteRejection(mocap_ball_reason::kFrameIdNotNewer);
    return;
  }
  // A frame-id counter restart is a stream epoch, not a capture-stamp epoch: the ROS receipt clock
  // keeps increasing, so the store's own epoch rule cannot see it.  In spaced mode this cuts the
  // ring to the held latest sample; the next accepted sample starts it alone.  Latest-three is a
  // no-op.  Called after the counters lock is released, as the store has its own lock.
  if (frame_id_restart) { store.NoteStreamEpoch(); }
  if (log_frame_id_restart) {
    RCLCPP_WARN(logger,
                "mocap ball: frame_id jumped backwards by more than %lld on %s (%lld -> %lld); "
                "treating it as a counter restart and accepting the frame (this line is written "
                "once per run, and frame_id_restart counts every restart)",
                kFrameIdRestartBackwardJump, config.topic.c_str(), previous_frame_id,
                frame.frame_id);
  }

  Eigen::Vector3f point;
  if (!MocapBallToPelvis(frame, config, &point, &reason)) {
    // The decode already checked the same values, so this is a safety net for a frame that decoded
    // but still cannot be expressed in the pelvis frame; it is refused, never replaced by a guess.
    RefuseFrame(reason);
    return;
  }

  BallObservation candidate;
  candidate.point_m = {static_cast<double>(point.x()), static_cast<double>(point.y()),
                       static_cast<double>(point.z())};
  // Already pelvis-relative: the markers are bolted to the pelvis, so a consumer must NOT run the
  // camera mount or the head and waist hinges on this sample.
  candidate.frame = BallFrame::kPelvisBody;
  // The declared frame identifier of a mocap sample.  The payload's own `frame_id` is a Motive frame
  // counter, not a frame of reference, so it goes to the counters below and not into this field.
  candidate.frame_id         = "pelvis";
  candidate.capture_stamp_us = receipt_us - std::llround(config.capture_offset_s * 1e6);
  candidate.arrival_us       = arrival_us;

  const BallAcceptOutcome outcome = store.Accept(candidate);
  if (outcome == BallAcceptOutcome::kRejectedNonFinite ||
      outcome == BallAcceptOutcome::kRejectedStampNotNewer) {
    // The store owns the refusal counters and the last refusal reason; nothing else to record.
    return;
  }

  {
    std::lock_guard<std::mutex> lock(counters_mutex_);
    if (has_accepted_frame_id) {
      // Strictly greater was established above, so the subtraction cannot wrap here.
      counters.dropped_frame_ids +=
          static_cast<std::uint64_t>(frame.frame_id - last_accepted_frame_id - 1);
    }
    last_accepted_frame_id = frame.frame_id;
    has_accepted_frame_id  = true;
  }

  if (outcome == BallAcceptOutcome::kAcceptedNewEpoch) {
    // Only a backwards step of the ROS clock can produce this here, because the stamp is taken at
    // receipt; the store has already dropped the old epoch's history.  Logged per event, because a
    // clock step is rare and an operator needs to know when the history restarted.
    RCLCPP_WARN(logger,
                "mocap ball: capture stamp jumped backwards on %s; treating it as a new epoch and "
                "restarting the retained history (%llu so far)",
                config.topic.c_str(),
                static_cast<unsigned long long>(store.stats().accepted_epoch_restart));
  }
}

bool MocapBallProvider::HasValue() const { return impl_->store.HasValue(); }

void MocapBallProvider::ResetHistory() { impl_->store.ResetHistory(); }

bool MocapBallProvider::Latest(BallObservation* out, std::string* reason) const
{
  // A provider built without a node never subscribes, so it has no sample and no clock: the reason
  // belongs to the launch, exactly as it does for an unconfigured stereo provider.
  if (!impl_->configured) { return Fail(reason, ball_observation_reason::kNotConfigured); }
  return impl_->store.Latest(out, reason);
}

bool MocapBallProvider::History(BallObservationHistory* out, std::string* reason) const
{
  if (!impl_->configured) { return Fail(reason, ball_observation_reason::kNotConfigured); }
  // The age is measured on the node's ROS clock, at this read; the store never stores an age.
  return impl_->store.History(out, NowRosUs(impl_->ros_clock), reason);
}

BallStoreStats MocapBallProvider::stats() const { return impl_->store.stats(); }

std::string MocapBallProvider::stats_detail() const
{
  // The counters this source can measure and the shared store cannot: a payload that never decodes,
  // loses tracking or arrives out of order never reaches `Accept`, so `BallStoreStats` cannot see
  // it.  Without this line the measured 34-44 % frame loss would be inferred, not read.
  const MocapStats counters = mocap_stats();
  return "mocap_frames_received=" + std::to_string(counters.frames_received) +
         " mocap_frames_decoded=" + std::to_string(counters.frames_decoded) +
         " mocap_decode_failures=" + std::to_string(counters.decode_failures) +
         " mocap_tracking_invalid=" + std::to_string(counters.tracking_invalid) +
         " mocap_dropped_frame_ids=" + std::to_string(counters.dropped_frame_ids) +
         " mocap_non_monotonic_frame_id=" + std::to_string(counters.non_monotonic_frame_id) +
         " mocap_frame_id_restart=" + std::to_string(counters.frame_id_restart);
}

const char* MocapBallProvider::source_name() const { return "mocap"; }

bool MocapBallProvider::LatestRobotBodyPose(RobotBodyPose* out) const
{
  if (!impl_->configured) { return false; }
  std::lock_guard<std::mutex> lock(impl_->counters_mutex_);
  if (!impl_->robot_body_pose.valid) { return false; }
  if (out != nullptr) { *out = impl_->robot_body_pose; }
  return true;
}

MocapStats MocapBallProvider::mocap_stats() const
{
  std::lock_guard<std::mutex> lock(impl_->counters_mutex_);
  return impl_->counters;
}

}  // namespace x2::d5
