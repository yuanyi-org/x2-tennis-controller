#pragma once

// The motion-capture ball source: `/optitrack/frames` in, an accepted ball sample in the pelvis
// body frame out, on the same seam the stereo provider implements.
//
// This class is the seam's `mocap` implementation.  It owns exactly what a ROS source must: the
// subscription, the payload-to-sample conversion, the frame its samples are expressed in, the ROS
// clock an age is measured on, and the console lines the ROS-free units cannot write.  Every
// ordering, epoch, retention and aging rule is `BallSampleStore`'s, shared with the stereo source,
// so a second source cannot grow a second version of them.  The one opt-in retention choice is
// `MocapBallConfig::history`: `kLatestThree` is the shipped selector and `kSpaced` is the
// simulation A/B selector; the store owns both algorithms and this source only forwards the
// configured mode.
//
// THE CAPTURE STAMP IS TAKEN AT RECEIPT, NOT READ FROM THE PAYLOAD.  A payload carries
// `motive_timestamp_s` (Motive's own application uptime: a captured frame shows 1989.54) and
// `received_at_unix_ms` (stamped on the upstream relay host, measured 869-885 ms behind the robot
// clock and not stable to better than ~15 ms).  Neither can be aged against the ROS clock that
// every age in this controller is measured on: the first is in a foreign epoch, and the second is
// on a foreign and unstable clock.  So the capture instant is placed at receipt:
//
//   capture_stamp_us = node ROS now - llround(capture_offset_s * 1e6)
//
// with `capture_offset_s` the measured DIFFERENCE of path delays (run 20261109T100134Z: the capture
// reaches the robot about 20 ms after the encoder stream).  Subtracting it makes a sample 20 ms
// older than its receipt, which is what pairs the ball with the joints of the same physical
// instant.  The age a consumer reads is then a real latency on one clock, not a number with no
// meaning.  The payload's own `frame_id` is still read and kept: it orders frames and counts the
// ids that never arrive, which is why the decoder refuses a payload without one.
//
// SUBSCRIPTION: depth 1, BEST_EFFORT.  A queued frame is older than the one behind it, and the
// source delivers about 115 Hz, so the newest frame is the only useful one.  Best effort also
// matches either publisher QoS: the relay offers RELIABLE on the robot, and a RELIABLE subscriber
// matched nothing on the HAL streams last time.  A best-effort subscriber is compatible with both.
//
// NO AGE GATE, NO TIMEOUT, NO PLAUSIBILITY WINDOW.  The banner in `ball_observation_provider.h`
// explains why for both sources, and it holds here: the newest estimate is reused until a newer one
// arrives, and an absent message is the only "no estimate" signal.

#include <cstdint>
#include <memory>
#include <string>

#include "x2_rl_deploy_controller/ball_source.h"
#include "x2_rl_deploy_controller/mocap_ball_adapter.h"

namespace rclcpp
{
class Node;
}

namespace x2::d5 {

/// How far `frame_id` may step BACKWARDS before it is a counter restart rather than an out-of-order
/// frame.  A relay or Motive restart begins its counter again at 0, and a strict rule would then
/// refuse every frame until it passed the old value - 358118 ids at about 115 Hz is roughly 52
/// minutes of a blind source.  1000 ids is about 9 s at that rate: far longer than any reorder
/// window (frames arrive in order, and a late one is a handful of ids behind) and far shorter than a
/// restart offset.  A smaller backwards step is still an ordinary out-of-order frame and is refused.
inline constexpr long long kFrameIdRestartBackwardJump = 1000;

/// Bounded counters for the motion-capture path, reported next to the shared `BallStoreStats` so a
/// silent loss is visible rather than inferred.  Only 63.7-65.9 % of the source's frame ids reached
/// a python consumer in the measured run, so `dropped_frame_ids` is an evidence field, not a
/// debugging aid.
struct MocapStats
{
  /// Payloads that reached the callback, before decoding.
  std::uint64_t frames_received{0};
  /// Payloads that decoded into a complete frame.
  std::uint64_t frames_decoded{0};
  /// Frames refused for anything except `tracking_valid`: malformed, wrong schema, a non-finite
  /// value, an unusable quaternion, or a point that cannot be expressed in the pelvis frame.
  std::uint64_t decode_failures{0};
  /// Frames refused because `tracking_valid` was false or missing for either body: the solver had
  /// no fix, which is a normal event on a motion-capture system and is counted separately.
  std::uint64_t tracking_invalid{0};
  /// Sum of the positive `frame_id` gaps between ACCEPTED frames, minus one per gap: the frame ids
  /// that did not become a sample, whether the relay never delivered them or delivered them and this
  /// source refused them.  That is the number an operator needs, because a refused frame is as
  /// absent from the observation as a lost one.
  std::uint64_t dropped_frame_ids{0};
  /// Frames whose `frame_id` was not greater than the last accepted one, and did not jump backwards
  /// by more than `kFrameIdRestartBackwardJump`.  Refused and counted: an out-of-order frame is
  /// older evidence than the sample already stored.
  std::uint64_t non_monotonic_frame_id{0};
  /// Frames whose `frame_id` jumped BACKWARDS by more than `kFrameIdRestartBackwardJump`: the relay
  /// or Motive began counting again.  ACCEPTED, with the frame-id ordering re-baselined on the new
  /// counter, because the alternative is refusing every frame of the new run for up to ~52 minutes.
  std::uint64_t frame_id_restart{0};
};

class MocapBallProvider final : public BallSource
{
 public:
  /// Creates the subscription when `node` is not null.  `node` must outlive the provider.
  MocapBallProvider(rclcpp::Node* node, const MocapBallConfig& config);
  ~MocapBallProvider();
  MocapBallProvider(const MocapBallProvider&) = delete;
  MocapBallProvider& operator=(const MocapBallProvider&) = delete;

  /// True once one sample has been accepted and forever after: the stored sample is never
  /// discarded, so this is the readiness signal a consumer gates engagement on.
  bool HasValue() const override;

  /// The newest valid sample, or false with a stable reason identifier.  On false the caller has no
  /// ball position; on true the stored sample is returned unchanged, however old it is.
  bool Latest(BallObservation* out, std::string* reason) const override;

  /// The retained samples, newest first, each entry aged against the node's ROS clock at THIS read.
  /// Every age therefore includes the configured `capture_offset_s`; a fresher sample cannot report
  /// a smaller latency than that correction.  The selector is `config.history`: the default keeps
  /// the three most recently accepted samples, and `kSpaced` selects latest / <= -60 ms / <= -120 ms
  /// from the bounded retained ring without interpolation.
  bool History(BallObservationHistory* out, std::string* reason) const override;

  /// Forget every retained sample and go back to "no estimate".  Kept for the episode boundary the
  /// tennis family calls it on; the frame-id ordering state is kept too, so a replayed old frame is
  /// still refused afterwards.
  void ResetHistory() override;

  /// The shared accepted-sample counters (received, accepted, refusals, the last stamp).
  BallStoreStats stats() const override;

  /// `frames_received frames_decoded decode_failures tracking_invalid dropped_frame_ids
  /// non_monotonic_frame_id frame_id_restart`, as `mocap_<name>=<value>` fields: the loss this
  /// source can measure and the shared store cannot, because a refused payload never reaches it.
  std::string stats_detail() const override;

  /// "mocap": these samples come from the motion-capture relay and are already pelvis-relative.
  const char* source_name() const override;

  /// The measured pose of the configured `robot_body` from the newest frame that MEASURED that
  /// body, with the monotonic receipt stamp of that frame.  It does not need the ball: a standing
  /// robot usually has the ball out of view, and the frame self-check needs the pelvis pose exactly
  /// then.  False until one such frame has arrived, and false on a provider built without a node.
  /// Warning-only input: no consumer may command from it.
  bool LatestRobotBodyPose(RobotBodyPose* out) const override;

  /// The newest accepted ball in the capture world frame, with the payload's frame id and the
  /// receipt instant.  False until one frame carried a valid ball.
  bool LatestBallWorld(BallWorldPose* out) const override;

  /// The motion-capture counters above.  Sampled by the evidence line, so it is safe to call from
  /// another thread than the subscription callback.
  MocapStats mocap_stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace x2::d5
