// The ball-source factory: the block's source selection, its manifest fields and its console line.

#include "x2_rl_deploy_controller/ball_source_factory.h"

#include <array>
#include <cstdio>
#include <string>

#include <rclcpp/rclcpp.hpp>

#include "x2_rl_deploy_controller/ball_observation_provider.h"
#include "x2_rl_deploy_controller/hardware_config_ball.h"
#include "x2_rl_deploy_controller/mocap_ball_provider.h"

namespace x2::d5 {
namespace {
/// A three-vector as the manifest reports it: one comma-separated field, the unit and the decimals
/// of the value it carries.  Kept as text because the manifest stores scalars, and six decimals is
/// what the shipped motion-capture config carries.
std::string TripleText(const std::array<double, 3>& value, const char* format)
{
  char text[128];
  std::snprintf(text, sizeof(text), format, value[0], value[1], value[2]);
  return text;
}
}  // namespace

std::unique_ptr<BallSource> MakeBallSource(rclcpp::Node* node,
                                           const HardwareConfig::BallObservation& cfg,
                                           const std::function<void(std::string, std::string)>&
                                               set_manifest)
{
  if (!cfg.configured) { return nullptr; }

  // Per-source detail for the one console line, so a stereo launch keeps the line it had.
  std::string detail;
  std::string topic;
  std::unique_ptr<x2::d5::BallSource> source;

  if (cfg.source == HardwareConfig::BallSourceKind::kMocap) {
    const x2::d5::MocapBallConfig mocap = MocapBallConfigFrom(cfg);
    topic = mocap.topic;
    source = std::make_unique<x2::d5::MocapBallProvider>(node, mocap);
    // The transform is recorded because it is an input to every measurement this source produces:
    // one robot at one marker mounting, measured outside the controller.
    set_manifest("ball_observation_rotation_rpy_deg",
                 TripleText(mocap.rotation_body_to_pelvis_rpy_deg, "%.6f,%.6f,%.6f"));
    set_manifest("ball_observation_translation_m",
                 TripleText(mocap.translation_body_origin_in_pelvis_m, "%.4f,%.4f,%.4f"));
    char offset[64];
    std::snprintf(offset, sizeof(offset), "%.3f", mocap.capture_offset_s);
    const char *const history =
        mocap.history == x2::d5::BallHistoryMode::kSpaced ? "spaced" : "latest";
    // The selector changes the observation history, not the topic, so record it explicitly: without
    // this field a baseline run and a spaced run have indistinguishable manifests and startup lines.
    set_manifest("ball_observation_capture_offset_s", offset);
    set_manifest("ball_observation_robot_body", mocap.robot_body);
    set_manifest("ball_observation_ball_body", mocap.ball_body);
    detail = " robot_body=" + mocap.robot_body + " ball_body=" + mocap.ball_body +
             " capture_offset_s=" + offset + " history=" + history;
  } else {
    x2::d5::BallObservationConfig stereo;
    stereo.configured = true;
    stereo.topic      = cfg.topic;
    // The shared selector: the stereo lane serves the same store and the same contract, so a
    // `history: spaced` block must reach it without a per-source key.
    stereo.history    = cfg.history;
    topic             = stereo.topic;
    source            = std::make_unique<x2::d5::BallObservationProvider>(node, stereo);
    detail = std::string(" history=") +
             (cfg.history == x2::d5::BallHistoryMode::kSpaced ? "spaced" : "latest");
  }

  // Recorded for every source, because the two lanes are only comparable when the manifest says
  // which history each was served.
  set_manifest("ball_observation_history",
               cfg.history == x2::d5::BallHistoryMode::kSpaced ? "spaced" : "latest");

  // The source reports its own name, so the manifest and the console line cannot describe a
  // different implementation than the one that was built.
  set_manifest("ball_observation_source", source->source_name());
  set_manifest("ball_observation_topic", topic);
  set_manifest("ball_observation_require_ready", cfg.require_ready ? "true" : "false");
  if (node != nullptr) {
    RCLCPP_INFO(node->get_logger(), "ball observation: source=%s topic=%s (require_ready %s)%s",
                source->source_name(), topic.c_str(), cfg.require_ready ? "true" : "false",
                detail.c_str());
  }
  return source;
}

}  // namespace x2::d5
