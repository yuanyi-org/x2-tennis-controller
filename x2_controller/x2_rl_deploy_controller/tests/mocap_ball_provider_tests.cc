// Unit tests for the motion-capture ball source.
//
// The provider subscribes through an rclcpp node, so these tests run one in-process publisher node
// and one in-process consumer node on a single-threaded executor: no relay, no motion-capture
// system, no robot, no HAL.  Each case publishes the std_msgs/String payload itself, so every
// accepted and refused case is reproducible.
//
// Covered: the first frame is accepted and reports the pelvis frame and its own frame_id; a frame
// whose `frame_id` is not newer is refused while the stored sample is kept; a frame whose
// `frame_id` jumps far backwards is accepted as a counter restart, counted and re-baselined; a
// refused payload becomes the READ's reason instead of `no_estimate_yet`; a frame with
// `tracking_valid: false` is refused and counted as tracking loss; a malformed payload
// is refused and counted as a decode failure; the delivered frame ids are gap-counted; a fresh
// sample's age is at least the configured capture offset and less than that plus 0.5 s (the offset
// is the measured difference of path delays, so a fresher sample cannot report a smaller latency);
// the pelvis pose is stored from a frame whose ball is out of view, with the ball counters
// unchanged, and an older frame cannot replace a newer pose; and ResetHistory returns the source to
// "no sample" without reopening the frame-id ordering.
//
// The test config uses an IDENTITY rotation and a zero translation.  The default payload puts the
// robot body at the world origin, so the pelvis point equals the published ball position exactly;
// one helper moves the body so two stored poses can be told apart.  The measured transform is the
// adapter suite's case, not this one's.
//
// Build: x2_mocap_ball_provider_tests (see CMakeLists.txt).

#include "x2_rl_deploy_controller/mocap_ball_provider.h"

// The value types a source hands out are forward-declared by the seam header; a caller that reads a
// sample's fields includes the ball contract.
#include "x2_rl_deploy_controller/ball_observation_provider.h"

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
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

/// One `/optitrack/frames` payload.  The robot body sits at the world origin with the identity
/// orientation, so with an identity config rotation the ball's pelvis point is its world position.
std::string Payload(long long frame_id, double x, double y, double z, bool ball_tracked = true,
                    bool robot_tracked = true)
{
  char text[768];
  std::snprintf(text, sizeof(text),
                "{\"frame_id\":%lld,\"schema_version\":1,\"rigid_bodies\":["
                "{\"name\":\"robot-234\",\"position_m\":[0.0,0.0,0.0],"
                "\"orientation_xyzw\":[0.0,0.0,0.0,1.0],\"tracking_valid\":%s},"
                "{\"name\":\"Tennis_10MK\",\"position_m\":[%.6f,%.6f,%.6f],"
                "\"orientation_xyzw\":[0.0,0.0,0.0,1.0],\"tracking_valid\":%s}]}",
                frame_id, robot_tracked ? "true" : "false", x, y, z, ball_tracked ? "true" : "false");
  return text;
}

constexpr double kCaptureOffsetS = 0.020;

/// One payload whose robot body carries a distinctive position and whose ball is tracked at the
/// origin: the case that tells two stored poses apart.
std::string BodyPayload(long long frame_id, double x, double y, double z)
{
  char text[768];
  std::snprintf(text, sizeof(text),
                "{\"frame_id\":%lld,\"schema_version\":1,\"rigid_bodies\":["
                "{\"name\":\"robot-234\",\"position_m\":[%.6f,%.6f,%.6f],"
                "\"orientation_xyzw\":[0.0,0.0,0.0,1.0],\"tracking_valid\":true},"
                "{\"name\":\"Tennis_10MK\",\"position_m\":[0.1,0.2,0.3],"
                "\"orientation_xyzw\":[0.0,0.0,0.0,1.0],\"tracking_valid\":true}]}",
                frame_id, x, y, z);
  return text;
}

/// One provider topic plus the executor that runs both nodes.
struct MocapFixture
{
  MocapFixture(const std::string& name, const std::string& topic)
      : publisher_node(std::make_shared<rclcpp::Node>(name + "_relay")),
        consumer_node(std::make_shared<rclcpp::Node>(name + "_controller")),
        topic(topic)
  {
    // The measured relay offers RELIABLE on `/optitrack/frames`, and the provider subscribes with
    // BEST_EFFORT: the pair is compatible, which is exactly what this test pins.  A best-effort
    // subscriber would also match a best-effort publisher.
    const rclcpp::QoS qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable();
    publisher = publisher_node->create_publisher<std_msgs::msg::String>(topic, qos);
    executor.add_node(publisher_node);
    executor.add_node(consumer_node);
  }

  x2::d5::MocapBallConfig Config(
      x2::d5::BallHistoryMode history = x2::d5::BallHistoryMode::kLatestThree) const
  {
    x2::d5::MocapBallConfig config;
    config.topic                            = topic;
    config.robot_body                       = "robot-234";
    config.ball_body                        = "Tennis_10MK";
    config.capture_offset_s                 = kCaptureOffsetS;
    config.rotation_body_to_pelvis_rpy_deg  = {0.0, 0.0, 0.0};
    config.translation_body_origin_in_pelvis_m = {0.0, 0.0, 0.0};
    config.history                          = history;
    return config;
  }

  void Publish(const std::string& payload) const
  {
    std_msgs::msg::String message;
    message.data = payload;
    publisher->publish(message);
  }

  /// Republish and spin until the predicate holds.  VOLATILE durability drops a sample published
  /// before the discovery handshake completes, so every retry publishes again.  A repeated payload
  /// is harmless for the cases here: the provider refuses a frame id it has already accepted.
  template <typename Predicate>
  bool PublishUntil(const std::string& payload, Predicate done,
                    std::chrono::milliseconds timeout = std::chrono::seconds(5))
  {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
      Publish(payload);
      executor.spin_some();
      if (done()) { return true; }
      if (std::chrono::steady_clock::now() >= deadline) { return false; }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  }

  std::shared_ptr<rclcpp::Node> publisher_node;
  std::shared_ptr<rclcpp::Node> consumer_node;
  std::string topic;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher;
  rclcpp::executors::SingleThreadedExecutor executor;
};

void TestNoSampleYet()
{
  std::printf("no sample yet: HasValue false, the read refuses, nothing is counted\n");
  MocapFixture fixture("mocap_empty", "/x2_test_mocap_empty/frames");
  x2::d5::MocapBallProvider provider(fixture.consumer_node.get(), fixture.Config());

  x2::d5::BallObservation estimate;
  std::string             reason;
  Check(!provider.HasValue(), "no sample yet: HasValue is false");
  Check(!provider.Latest(&estimate, &reason), "no sample yet: Latest refuses");
  CheckEq(reason, "ball_observation.no_estimate_yet", "no sample yet: the exact reason identifier");
  Check(provider.stats().received == 0, "no sample yet: nothing is counted as received");
  Check(provider.stats().reads_without_value >= 1, "no sample yet: the refusing read is counted");
  CheckEq(provider.source_name(), "mocap", "the source names itself 'mocap'");
  Check(provider.mocap_stats().frames_received == 0, "no sample yet: no frame arrived");

  // A provider built without a node subscribes to nothing, and says so with the launch-level reason
  // instead of pretending a message is on its way.
  x2::d5::MocapBallProvider detached(nullptr, fixture.Config());
  Check(!detached.Latest(&estimate, &reason), "a provider with no node refuses a read");
  CheckEq(reason, "ball_observation.not_configured", "the no-node reason identifier");
}

void TestAcceptAndRestamp()
{
  std::printf("the first frame is accepted, declares the pelvis frame, and is aged by the offset\n");
  MocapFixture fixture("mocap_accept", "/x2_test_mocap_accept/frames");
  x2::d5::MocapBallProvider provider(fixture.consumer_node.get(), fixture.Config());

  const bool accepted = fixture.PublishUntil(Payload(100, 0.1, 0.2, 0.3),
                                             [&] { return provider.HasValue(); });
  Check(accepted, "the first frame is accepted");
  Check(provider.stats().received >= 1, "the frame is counted as received");
  Check(provider.stats().accepted >= 1, "the store accepted a sample");

  x2::d5::BallObservation estimate;
  std::string             reason;
  Check(provider.Latest(&estimate, &reason), "Latest returns the stored sample");
  // Identity rotation and a robot body at the origin: the pelvis point is the published position.
  CheckNear(estimate.point_m[0], 0.1, 1e-6, "pelvis x is the published ball x");
  CheckNear(estimate.point_m[1], 0.2, 1e-6, "pelvis y is the published ball y");
  CheckNear(estimate.point_m[2], 0.3, 1e-6, "pelvis z is the published ball z");
  Check(estimate.frame == x2::d5::BallFrame::kPelvisBody,
        "the sample declares the pelvis body frame, so no consumer applies the camera mount");
  CheckEq(estimate.frame_id, "pelvis", "the sample's frame_id is the pelvis frame");
  Check(estimate.sample_seq == 1, "the first accepted sample has sequence 1");

  const x2::d5::MocapStats counters = provider.mocap_stats();
  Check(counters.frames_decoded >= 1, "the frame decoded");
  Check(counters.decode_failures == 0 && counters.tracking_invalid == 0,
        "an accepted frame is not counted as a refusal");
  Check(counters.dropped_frame_ids == 0, "the first accepted frame establishes the baseline");
  Check(counters.non_monotonic_frame_id == 0, "the first frame is not out of order");

  // The capture stamp is the receipt instant minus the measured offset, and the age is measured at
  // the read, so a fresh sample is at least `capture_offset_s` old - never younger - and nowhere
  // near stale.
  x2::d5::BallObservationHistory history;
  Check(provider.History(&history, &reason), "History returns the retained sample");
  Check(history.count == 1, "the history holds the one accepted sample");
  if (history.count >= 1) {
    Check(history.entries[0].age_s >= kCaptureOffsetS,
          "a fresh sample is at least the capture offset old");
    Check(history.entries[0].age_s < kCaptureOffsetS + 0.5,
          "a fresh sample is not stale (age < offset + 0.5 s)");
    Check(history.entries[0].estimate.frame == x2::d5::BallFrame::kPelvisBody,
          "every retained entry carries the pelvis frame");
  }

  // Latest() never clears: two reads return the same stored sample.
  x2::d5::BallObservation second;
  Check(provider.Latest(&second, &reason) && second.sample_seq == estimate.sample_seq &&
            second.point_m == estimate.point_m,
        "a read never clears or changes the stored sample");
}

void TestOrderingAndRefusals()
{
  std::printf("an old frame, an untracked ball and a bad payload are refused, the sample is kept\n");
  MocapFixture fixture("mocap_refuse", "/x2_test_mocap_refuse/frames");
  x2::d5::MocapBallProvider provider(fixture.consumer_node.get(), fixture.Config());

  const bool accepted = fixture.PublishUntil(Payload(100, 0.1, 0.2, 0.3),
                                             [&] { return provider.HasValue(); });
  Check(accepted, "a first frame is accepted for the refusal cases");
  x2::d5::BallObservation estimate;
  std::string             reason;
  Check(provider.Latest(&estimate, &reason) && estimate.sample_seq == 1,
        "the accepted sample is stored before the refusals");

  // An older frame id is older evidence than the sample already stored: refused, and the sample is
  // kept.  The store cannot make this decision - its stamps are receipt times, which always grow.
  const std::uint64_t not_monotonic_before = provider.mocap_stats().non_monotonic_frame_id;
  const bool old_frame_seen = fixture.PublishUntil(
      Payload(99, 9.0, 9.0, 9.0),
      [&] { return provider.mocap_stats().non_monotonic_frame_id > not_monotonic_before; });
  Check(old_frame_seen, "a frame with an older frame_id is refused and counted");
  Check(provider.Latest(&estimate, &reason) && estimate.sample_seq == 1,
        "an out-of-order frame does not replace the stored sample");
  CheckNear(estimate.point_m[0], 0.1, 1e-6, "the held value is still the accepted one");

  // A tracked-away ball: the solver had no fix, so there is no measurement to convert.
  const std::uint64_t tracking_before = provider.mocap_stats().tracking_invalid;
  const bool untracked_seen = fixture.PublishUntil(
      Payload(101, 9.0, 9.0, 9.0, /*ball_tracked=*/false),
      [&] { return provider.mocap_stats().tracking_invalid > tracking_before; });
  Check(untracked_seen, "an untracked ball is refused and counted as tracking loss");
  Check(provider.Latest(&estimate, &reason) && estimate.sample_seq == 1,
        "an untracked ball does not replace the stored sample");

  // A payload that is not even JSON: a decode failure, counted separately from tracking loss.
  const std::uint64_t decode_before = provider.mocap_stats().decode_failures;
  const bool bad_payload_seen = fixture.PublishUntil(
      "{not a payload", [&] { return provider.mocap_stats().decode_failures > decode_before; });
  Check(bad_payload_seen, "a malformed payload is refused and counted as a decode failure");
  Check(provider.Latest(&estimate, &reason) && estimate.sample_seq == 1,
        "a malformed payload does not replace the stored sample");

  const x2::d5::MocapStats counters = provider.mocap_stats();
  Check(counters.frames_received > counters.frames_decoded,
        "received frames exceed decoded frames once frames are refused");
  Check(counters.dropped_frame_ids == 0, "a refused frame is not a gap between ACCEPTED frames");

  // Gap counting: 101 was refused (untracked) and 102..110 never arrived, so the accepted sequence
  // 100 -> 111 reports the ten frame ids in between.  A refusal is a gap in what was ACCEPTED, which
  // is exactly what an operator needs to see: the ids the controller did not use.
  const bool gap_seen = fixture.PublishUntil(
      Payload(111, 0.4, 0.5, 0.6),
      [&] { return provider.Latest(&estimate, &reason) && estimate.sample_seq == 2; });
  Check(gap_seen, "a newer frame id is accepted");
  Check(provider.mocap_stats().dropped_frame_ids == 10,
        "the ten frame ids between the two accepted ones are counted");
  CheckNear(estimate.point_m[1], 0.5, 1e-6, "the newest accepted frame is the one returned");
}

void TestResetHistory()
{
  std::printf("a reset goes back to 'no sample' and does not reopen the frame-id ordering\n");
  MocapFixture fixture("mocap_reset", "/x2_test_mocap_reset/frames");
  x2::d5::MocapBallProvider provider(fixture.consumer_node.get(), fixture.Config());

  const bool first = fixture.PublishUntil(Payload(200, 0.1, 0.2, 0.3),
                                          [&] { return provider.HasValue(); });
  const bool second = fixture.PublishUntil(
      Payload(201, 0.11, 0.22, 0.33),
      [&] { return provider.stats().accepted >= 2; });
  Check(first && second, "two frames are accepted before the reset");

  provider.ResetHistory();
  Check(!provider.HasValue(), "after a reset HasValue is false: this episode has no sample");
  x2::d5::BallObservation latest;
  std::string             reason;
  Check(!provider.Latest(&latest, &reason), "after a reset Latest refuses");
  CheckEq(reason, "ball_observation.no_estimate_yet", "after a reset the reason is the no-sample one");

  // The ordering state is NOT reset: a frame replayed from before the reset is still older
  // evidence, so it cannot become this episode's first sample.
  const std::uint64_t not_monotonic_before = provider.mocap_stats().non_monotonic_frame_id;
  const bool replayed = fixture.PublishUntil(
      Payload(190, 9.0, 9.0, 9.0),
      [&] { return provider.mocap_stats().non_monotonic_frame_id > not_monotonic_before; });
  Check(replayed, "a frame older than the last accepted id is refused after the reset");
  Check(!provider.HasValue(), "the replayed frame did not become a sample");

  const bool refilled = fixture.PublishUntil(Payload(202, 0.44, 0.55, 0.66),
                                             [&] { return provider.HasValue(); });
  Check(refilled, "a newer frame after the reset is accepted");
  x2::d5::BallObservationHistory history;
  Check(provider.History(&history, &reason) && history.count == 1,
        "the history restarted at one entry, not three");
  if (history.count >= 1) {
    CheckNear(history.entries[0].estimate.point_m[2], 0.66, 1e-6,
              "the single entry is the post-reset frame");
  }
}

void TestRefusalBecomesReadReason()
{
  std::printf("a refused frame is the read's reason, not 'no estimate yet'\n");
  MocapFixture fixture("mocap_reason", "/x2_test_mocap_reason/frames");
  x2::d5::MocapBallProvider provider(fixture.consumer_node.get(), fixture.Config());

  // A decode failure happens BEFORE the shared store's `Accept`, so the store cannot record why on
  // its own: without the provider noting it, every read would say `no_estimate_yet` while unusable
  // frames kept arriving, and a mocap run would be undiagnosable.  `[]` is valid JSON and not the
  // object a frame must be, so it fails in the decoder and never reaches the store.
  const bool refused = fixture.PublishUntil("[]",
                                            [&] { return provider.mocap_stats().decode_failures > 0; });
  Check(refused, "a payload that is not a frame object is refused and counted");
  x2::d5::BallObservation estimate;
  std::string             reason;
  Check(!provider.Latest(&estimate, &reason), "the read still has no estimate");
  CheckEq(reason, "mocap_ball.payload_unparsable",
          "the read reports the refusal identifier, not the no-estimate one");
  Check(provider.stats().received == 0,
        "the refusal is recorded, not counted: the store never ran on the payload");
}

void TestFrameIdCounterRestart()
{
  std::printf("a frame_id far backwards is a counter restart: accepted, counted, re-baselined\n");
  MocapFixture fixture("mocap_restart", "/x2_test_mocap_restart/frames");
  x2::d5::MocapBallProvider provider(fixture.consumer_node.get(), fixture.Config());

  const bool first = fixture.PublishUntil(Payload(2000, 0.1, 0.2, 0.3),
                                          [&] { return provider.HasValue(); });
  Check(first, "a frame with a high frame_id is accepted as the ordering baseline");

  // 2000 ids backwards is not a late frame: the relay or Motive began counting again.  A strict
  // rule would refuse every frame until the new counter passed the old value - 358118 ids is about
  // 52 minutes at 115 Hz - with the source looking silent the whole time.
  x2::d5::BallObservation estimate;
  std::string             reason;
  const bool restarted = fixture.PublishUntil(
      Payload(0, 0.4, 0.5, 0.6),
      [&] { return provider.Latest(&estimate, &reason) && estimate.sample_seq == 2; });
  Check(restarted, "the far-backwards frame is accepted, not refused");
  Check(provider.mocap_stats().frame_id_restart == 1,
        "the frame is counted as a counter restart");
  CheckNear(estimate.point_m[1], 0.5, 1e-6, "the restarted sample is the one returned");
  Check(provider.mocap_stats().dropped_frame_ids == 0,
        "no gap is counted across the restart: the two counters are unrelated");

  // Ordering resumes from the restart frame, so an id below it is an ordinary out-of-order frame
  // again rather than another restart.
  const std::uint64_t not_monotonic_before = provider.mocap_stats().non_monotonic_frame_id;
  const bool stale_seen = fixture.PublishUntil(
      Payload(0, 9.0, 9.0, 9.0),
      [&] { return provider.mocap_stats().non_monotonic_frame_id > not_monotonic_before; });
  Check(stale_seen, "a repeated frame_id after the restart is refused as out of order");
  Check(provider.mocap_stats().frame_id_restart == 1, "the ordinary refusal is not a new restart");
  Check(provider.Latest(&estimate, &reason) && estimate.sample_seq == 2,
        "the refused frame did not replace the restarted sample");
}

void TestSpacedHistoryWiring()
{
  std::printf("the configured spaced selector reaches the provider, and a frame-id restart cuts it\n");
  MocapFixture fixture("mocap_spaced", "/x2_test_mocap_spaced/frames");
  x2::d5::MocapBallProvider provider(fixture.consumer_node.get(),
                                     fixture.Config(x2::d5::BallHistoryMode::kSpaced));

  // One accepted frame is enough to prove the mode reached the store: the shipped selector reports
  // count 1 here, while spaced fills all three slots with the one real sample.
  const bool accepted = fixture.PublishUntil(Payload(2000, 0.1, 0.2, 0.3),
                                             [&] { return provider.HasValue(); });
  Check(accepted, "the first frame is accepted");
  x2::d5::BallObservationHistory history;
  std::string reason;
  Check(provider.History(&history, &reason), "spaced History returns");
  Check(history.count == 3, "spaced mode fills all three slots after one sample");
  for (int slot = 0; slot < history.count; ++slot) {
    Check(history.entries[static_cast<std::size_t>(slot)].estimate.sample_seq == 1,
          "the warmup slots repeat the one accepted sample");
    Check(history.entries[static_cast<std::size_t>(slot)].estimate.capture_stamp_us ==
              history.entries[0].estimate.capture_stamp_us,
          "the warmup slots keep the true capture stamp");
  }

  // A frame-id counter restart is a stream epoch, not a capture-stamp epoch.  In spaced mode the
  // next accepted sample must be the whole retained history; the pre-restart sample cannot become
  // slot 1 or 2.
  x2::d5::BallObservation latest;
  const bool restarted = fixture.PublishUntil(
      Payload(0, 0.4, 0.5, 0.6),
      [&] { return provider.Latest(&latest, &reason) && provider.stats().accepted >= 2; });
  Check(restarted, "the far-backwards frame is accepted");
  Check(provider.History(&history, &reason), "History returns after the restart");
  Check(history.count == 3, "the spaced history still fills three slots");
  for (int slot = 0; slot < history.count; ++slot) {
    Check(history.entries[static_cast<std::size_t>(slot)].estimate.sample_seq == 2,
          "the restart sample is the whole retained history");
  }
}

void TestLatestRobotBodyPose()
{
  std::printf("the body pose is the last decoded robot body, stamped on the monotonic receipt\n");
  MocapFixture fixture("mocap_body_pose", "/x2_test_mocap_body_pose/frames");
  x2::d5::MocapBallProvider provider(fixture.consumer_node.get(), fixture.Config());

  x2::d5::RobotBodyPose pose;
  Check(!provider.LatestRobotBodyPose(&pose), "no body pose before a frame decodes");

  const bool decoded = fixture.PublishUntil(
      Payload(300, 0.1, 0.2, 0.3),
      [&] { return provider.LatestRobotBodyPose(&pose); });
  Check(decoded, "the body pose is available after the frame decodes");
  Check(pose.valid, "the returned pose is marked valid");
  CheckNear(pose.position.x(), 0.0, 1e-6, "the robot body origin x is the published value");
  CheckNear(pose.position.y(), 0.0, 1e-6, "the robot body origin y is the published value");
  CheckNear(pose.position.z(), 0.0, 1e-6, "the robot body origin z is the published value");
  CheckNear(pose.orientation_wxyz.w(), 1.0, 1e-6, "the identity orientation keeps w = 1");
  Check(pose.stamp_ns > 0, "the pose carries the monotonic receipt stamp, not zero");

  // A provider built without a node never subscribes, so it has no pose to report either.
  x2::d5::MocapBallProvider detached(nullptr, fixture.Config());
  x2::d5::RobotBodyPose       absent;
  Check(!detached.LatestRobotBodyPose(&absent), "a provider with no node reports no body pose");
}

void TestRobotBodyPoseWithoutBall()
{
  std::printf("the body pose is stored while the ball is out of view, and the ball path is unchanged\n");
  MocapFixture fixture("mocap_body_no_ball", "/x2_test_mocap_body_no_ball/frames");
  x2::d5::MocapBallProvider provider(fixture.consumer_node.get(), fixture.Config());

  x2::d5::RobotBodyPose pose;
  Check(!provider.LatestRobotBodyPose(&pose), "no body pose before any frame arrives");

  // The standing-validation case: the pelvis is tracked and the ball is not.  The pose must be
  // stored anyway, or the frame self-check silently never runs while `--check-config` says it is
  // enabled.
  const x2::d5::MocapStats before = provider.mocap_stats();
  const std::int64_t       before_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count();
  const bool delivered = fixture.PublishUntil(
      Payload(300, 0.1, 0.2, 0.3, /*ball_tracked=*/false),
      [&] { return provider.LatestRobotBodyPose(&pose); });
  const std::int64_t after_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count();
  Check(delivered, "an untracked ball does not stop the body pose being stored");
  Check(pose.valid, "the stored pose is marked valid");
  Check(pose.stamp_ns >= before_us * 1000 && pose.stamp_ns <= after_us * 1000,
        "the pose stamp is fresh: the monotonic receipt instant of this frame");
  CheckNear(pose.position.x(), 0.0, 1e-6, "the pose is the published robot body origin");

  // The ball path is untouched: no sample, and exactly the counters an untracked-ball frame raised
  // before this change - received and tracking-invalid, never decoded, never ordering.
  x2::d5::BallObservation estimate;
  std::string             reason;
  Check(!provider.HasValue(), "the untracked ball stored no sample");
  Check(!provider.Latest(&estimate, &reason), "the ball read still refuses");
  CheckEq(reason, "mocap_ball.tracking_invalid", "the refusal reason is still the ball tracking one");
  const x2::d5::MocapStats after = provider.mocap_stats();
  Check(after.frames_received > before.frames_received &&
            after.tracking_invalid - before.tracking_invalid ==
                after.frames_received - before.frames_received,
        "every received frame was refused as tracking loss (received " +
            std::to_string(before.frames_received) + " -> " +
            std::to_string(after.frames_received) + ", tracking_invalid " +
            std::to_string(before.tracking_invalid) + " -> " +
            std::to_string(after.tracking_invalid) + ")");
  Check(after.frames_decoded == before.frames_decoded,
        "the untracked-ball frame is still not counted as decoded");
  Check(after.decode_failures == before.decode_failures,
        "it is still not counted as a decode failure");
  Check(after.non_monotonic_frame_id == before.non_monotonic_frame_id &&
            after.dropped_frame_ids == before.dropped_frame_ids &&
            after.frame_id_restart == before.frame_id_restart,
        "the ball ordering counters are still untouched");
  Check(provider.stats().received == 0, "the shared ball store never saw a candidate");
}

void TestRobotBodyPoseOrdering()
{
  std::printf("an out-of-order frame cannot replace a newer body pose\n");
  MocapFixture fixture("mocap_body_order", "/x2_test_mocap_body_order/frames");
  x2::d5::MocapBallProvider provider(fixture.consumer_node.get(), fixture.Config());

  x2::d5::RobotBodyPose pose;
  const bool newer = fixture.PublishUntil(BodyPayload(301, 0.3, -0.2, 0.9),
                                          [&] { return provider.LatestRobotBodyPose(&pose); });
  Check(newer, "frame 301 stores its body pose");
  CheckNear(pose.position.x(), 0.3, 1e-6, "the stored pose is the one frame 301 measured");
  CheckNear(pose.position.y(), -0.2, 1e-6, "the stored pose y is frame 301's");
  CheckNear(pose.position.z(), 0.9, 1e-6, "the stored pose z is frame 301's");

  // Frame 300 arrives late.  It is older evidence than the pose already stored, so the out-of-order
  // guard must keep the newer pose; a plain overwrite would silently move the self-check backwards.
  const std::uint64_t not_monotonic_before = provider.mocap_stats().non_monotonic_frame_id;
  const bool older = fixture.PublishUntil(
      BodyPayload(300, -0.5, 0.4, 0.1),
      [&] { return provider.mocap_stats().non_monotonic_frame_id > not_monotonic_before; });
  Check(older, "frame 300 is refused as out of order");
  x2::d5::RobotBodyPose held;
  Check(provider.LatestRobotBodyPose(&held), "a pose is still available after the late frame");
  CheckNear(held.position.x(), 0.3, 1e-6, "the newer pose x is retained");
  CheckNear(held.position.y(), -0.2, 1e-6, "the newer pose y is retained");
  CheckNear(held.position.z(), 0.9, 1e-6, "the newer pose z is retained");
}

}  // namespace

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  TestNoSampleYet();
  TestAcceptAndRestamp();
  TestLatestRobotBodyPose();
  TestRobotBodyPoseWithoutBall();
  TestRobotBodyPoseOrdering();
  TestOrderingAndRefusals();
  TestResetHistory();
  TestRefusalBecomesReadReason();
  TestFrameIdCounterRestart();
  TestSpacedHistoryWiring();
  rclcpp::shutdown();
  std::printf("mocap ball provider tests: %d checks, %d failure(s)\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
