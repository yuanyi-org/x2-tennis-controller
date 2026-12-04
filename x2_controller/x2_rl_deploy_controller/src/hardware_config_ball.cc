// The `hardware.ball_observation` block parser.  See hardware_config_ball.h for why it is apart
// from the file-wide parser and what the keys mean.

#include "x2_rl_deploy_controller/hardware_config_ball.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <string>

namespace {

/// The accepted block-level keys, in one place so every refusal names the same list.
const char kAcceptedBlockKeys[] =
    "source, topic, require_ready, log_joint_history, history, mocap";

/// The accepted keys of the `mocap:` sub-block.
const char kAcceptedMocapKeys[] =
    "topic, robot_body, ball_body, capture_offset_s, rotation_body_to_pelvis_rpy_deg, "
    "translation_body_origin_in_pelvis_m, history, frame_check";

/// The accepted keys of the `frame_check:` sub-block.
const char kAcceptedFrameCheckKeys[] =
    "enabled, rest_joint_speed_rad_s, max_normal_deg, max_offset_mm, max_sole_spread_deg, "
    "expected_floor_offset_m, measure_duration_s, max_pose_age_ms";

/// The fields of the `mocap:` block that have NO code default.  Each belongs to one robot at one
/// marker mounting, so a block that omits one is refused instead of filled in.
const char *const kRequiredMocapKeys[] = {"robot_body", "ball_body", "capture_offset_s",
                                          "rotation_body_to_pelvis_rpy_deg",
                                          "translation_body_origin_in_pelvis_m"};

/// `mean_error_m` and its thresholded spelling are refused EVERYWHERE, with the reason: it is the one
/// payload field a reader is most likely to think deserves a limit here.
bool IsMeanErrorKey(const std::string &key)
{
  return key == "mean_error_m" || key == "max_mean_error_m";
}

std::string MeanErrorRefusal(const std::string &where, const std::string &key)
{
  return where + ": '" + key +
         "' is not used by design: it is a rigid-body fit residual, so on a moving ball it measures "
         "the solver's fit, not the ball's position.  Remove the key; no code reads or thresholds it.";
}

/// One scalar string of the `mocap:` block.  A sequence or map here is refused with the key's name.
bool ReadMocapString(const YAML::Node &node, const std::string &key,
                     std::function<void(const std::string &)> const &err, std::string *out)
{
  if (!node.IsScalar()) {
    err("hardware.ball_observation.mocap." + key + " must be a string");
    return false;
  }
  *out = node.as<std::string>();
  return true;
}

/// Three numbers from one sequence node of the `mocap:` block.
bool ReadMocapTriple(const YAML::Node &node, const std::string &key,
                     std::function<void(const std::string &)> const &err,
                     std::array<double, 3> *out)
{
  if (!node || !node.IsSequence() || node.size() != 3) {
    err("hardware.ball_observation.mocap." + key + " must be a list of 3 numbers");
    return false;
  }
  for (std::size_t index = 0; index < 3; ++index) {
    const YAML::Node entry = node[index];
    if (!entry.IsScalar()) {
      err("hardware.ball_observation.mocap." + key + " entries must be numbers");
      return false;
    }
    try {
      (*out)[index] = entry.as<double>();
    } catch (const YAML::Exception &) {
      err("hardware.ball_observation.mocap." + key + " entries must be numbers");
      return false;
    }
  }
  return true;
}

/// One finite scalar of the `frame_check:` block.
bool ReadFrameCheckFloat(const YAML::Node &node, const std::string &key,
                         const std::function<void(const std::string &)> &err, float *out)
{
  const std::string where = "hardware.ball_observation.mocap.frame_check." + key;
  if (!node || !node.IsScalar()) {
    err(where + " must be a number");
    return false;
  }
  double value = 0.0;
  try {
    value = node.as<double>();
  } catch (const YAML::Exception &) {
    err(where + " must be a number");
    return false;
  }
  const float narrowed = static_cast<float>(value);
  if (!std::isfinite(value) || !std::isfinite(narrowed)) {
    err(where + " must be finite");
    return false;
  }
  *out = narrowed;
  return true;
}

/// One boolean of the `frame_check:` block.  A non-scalar or an unconvertible word is refused
/// rather than silently defaulted, so a misspelt `false` cannot become true.
bool ReadFrameCheckBool(const YAML::Node &node, const std::string &key,
                        const std::function<void(const std::string &)> &err, bool *out)
{
  const std::string where = "hardware.ball_observation.mocap.frame_check." + key;
  if (!node || !node.IsScalar()) {
    err(where + " must be a boolean");
    return false;
  }
  try {
    *out = node.as<bool>();
  } catch (const YAML::Exception &) {
    err(where + " must be a boolean");
    return false;
  }
  return true;
}

/// The `frame_check:` sub-block.  Every key is optional; the defaults are the shipped limits, so
/// an existing `mocap:` block that omits the whole block is unchanged.
bool ParseFrameCheckBlock(const YAML::Node &node,
                          HardwareConfig::BallObservation::MocapBall::FrameCheck *out,
                          const std::function<void(const std::string &)> &err)
{
  if (!node.IsMap()) {
    err("hardware.ball_observation.mocap.frame_check must be a mapping (accepted: " +
        std::string(kAcceptedFrameCheckKeys) + ")");
    return false;
  }
  for (const auto &item : node) {
    if (!item.first.IsScalar()) {
      err("hardware.ball_observation.mocap.frame_check keys must be strings");
      continue;
    }
    const std::string key = item.first.as<std::string>();
    if (key != "enabled" && key != "rest_joint_speed_rad_s" && key != "max_normal_deg" &&
        key != "max_offset_mm" && key != "max_sole_spread_deg" &&
        key != "expected_floor_offset_m" && key != "measure_duration_s" &&
        key != "max_pose_age_ms") {
      err("hardware.ball_observation.mocap.frame_check: unknown field '" + key +
          "' (accepted: " + std::string(kAcceptedFrameCheckKeys) + ")");
    }
  }

  bool ok = true;
  if (node["enabled"]) {
    ok = ReadFrameCheckBool(node["enabled"], "enabled", err, &out->enabled) && ok;
  }
  if (node["rest_joint_speed_rad_s"]) {
    ok = ReadFrameCheckFloat(node["rest_joint_speed_rad_s"], "rest_joint_speed_rad_s", err,
                             &out->rest_joint_speed_rad_s) &&
         ok;
    if (out->rest_joint_speed_rad_s < 0.0F) {
      err("hardware.ball_observation.mocap.frame_check.rest_joint_speed_rad_s must be >= 0");
      ok = false;
    }
  }
  if (node["max_normal_deg"]) {
    ok = ReadFrameCheckFloat(node["max_normal_deg"], "max_normal_deg", err,
                             &out->max_normal_deg) &&
         ok;
    if (out->max_normal_deg < 0.0F) {
      err("hardware.ball_observation.mocap.frame_check.max_normal_deg must be >= 0");
      ok = false;
    }
  }
  if (node["max_offset_mm"]) {
    ok = ReadFrameCheckFloat(node["max_offset_mm"], "max_offset_mm", err, &out->max_offset_mm) &&
         ok;
    if (out->max_offset_mm < 0.0F) {
      err("hardware.ball_observation.mocap.frame_check.max_offset_mm must be >= 0");
      ok = false;
    }
  }
  if (node["max_sole_spread_deg"]) {
    ok = ReadFrameCheckFloat(node["max_sole_spread_deg"], "max_sole_spread_deg", err,
                             &out->max_sole_spread_deg) &&
         ok;
    if (out->max_sole_spread_deg < 0.0F) {
      err("hardware.ball_observation.mocap.frame_check.max_sole_spread_deg must be >= 0");
      ok = false;
    }
  }
  if (node["expected_floor_offset_m"]) {
    ok = ReadFrameCheckFloat(node["expected_floor_offset_m"], "expected_floor_offset_m", err,
                             &out->expected_floor_offset_m) &&
         ok;
  }
  if (node["measure_duration_s"]) {
    ok = ReadFrameCheckFloat(node["measure_duration_s"], "measure_duration_s", err,
                             &out->measure_duration_s) &&
         ok;
    if (out->measure_duration_s <= 0.0F) {
      err("hardware.ball_observation.mocap.frame_check.measure_duration_s must be > 0");
      ok = false;
    }
  }
  if (node["max_pose_age_ms"]) {
    const std::string where = "hardware.ball_observation.mocap.frame_check.max_pose_age_ms";
    if (!node["max_pose_age_ms"].IsScalar()) {
      err(where + " must be an integer");
      ok = false;
    } else {
      try {
        out->max_pose_age_ms = node["max_pose_age_ms"].as<int>();
      } catch (const YAML::Exception &) {
        err(where + " must be an integer");
        ok = false;
      }
      if (out->max_pose_age_ms <= 0) {
        err(where + " must be > 0");
        ok = false;
      }
    }
  }
  return ok;
}

/// The `mocap:` sub-block.  Returns false when anything in it is missing or unusable.  Every refusal
/// message names the accepted keys, because the reader has to be able to fix the file from it.
bool ParseMocapBlock(const YAML::Node &node, HardwareConfig::BallObservation *out,
                     bool block_history_given,
                     const std::function<void(const std::string &)> &err)
{
  if (!node.IsMap()) {
    err("hardware.ball_observation.mocap must be a mapping (accepted: " +
        std::string(kAcceptedMocapKeys) + ")");
    return false;
  }
  for (const auto &item : node) {
    if (!item.first.IsScalar()) {
      err("hardware.ball_observation.mocap keys must be strings");
      continue;
    }
    const std::string key = item.first.as<std::string>();
    if (IsMeanErrorKey(key)) {
      err(MeanErrorRefusal("hardware.ball_observation.mocap", key));
      continue;
    }
    if (key != "topic" && key != "robot_body" && key != "ball_body" &&
        key != "capture_offset_s" && key != "rotation_body_to_pelvis_rpy_deg" &&
        key != "translation_body_origin_in_pelvis_m" && key != "history" &&
        key != "frame_check") {
      err("hardware.ball_observation.mocap: unknown field '" + key + "' (accepted: " +
          std::string(kAcceptedMocapKeys) + ")");
    }
  }
  bool complete = true;
  for (const char *key : kRequiredMocapKeys) {
    if (node[key]) {
      continue;
    }
    err("hardware.ball_observation.mocap." + std::string(key) +
        " is required: there is no code default, because the value belongs to one robot at one "
        "marker mounting (accepted: " + std::string(kAcceptedMocapKeys) + ")");
    complete = false;
  }
  if (!complete) {
    return false;
  }

  HardwareConfig::BallObservation::MocapBall &mocap = out->mocap;
  bool       ok = ReadMocapString(node["robot_body"], "robot_body", err, &mocap.robot_body);
  ok = ReadMocapString(node["ball_body"], "ball_body", err, &mocap.ball_body) && ok;
  if (node["topic"]) {
    ok = ReadMocapString(node["topic"], "topic", err, &mocap.topic) && ok;
  }
  if (mocap.topic.empty()) {
    err("hardware.ball_observation.mocap.topic must not be empty");
    ok = false;
  }
  const YAML::Node offset = node["capture_offset_s"];
  if (!offset.IsScalar()) {
    err("hardware.ball_observation.mocap.capture_offset_s must be a number");
    ok = false;
  } else {
    try {
      mocap.capture_offset_s = offset.as<double>();
    } catch (const YAML::Exception &) {
      err("hardware.ball_observation.mocap.capture_offset_s must be a number");
      ok = false;
    }
  }
  ok = ReadMocapTriple(node["rotation_body_to_pelvis_rpy_deg"], "rotation_body_to_pelvis_rpy_deg",
                       err, &mocap.rotation_body_to_pelvis_rpy_deg) &&
       ok;
  ok = ReadMocapTriple(node["translation_body_origin_in_pelvis_m"],
                       "translation_body_origin_in_pelvis_m", err,
                       &mocap.translation_body_origin_in_pelvis_m) &&
       ok;
  if (node["history"]) {
    const YAML::Node history = node["history"];
    std::string      value;
    bool             valid = history.IsScalar();
    if (valid) {
      try {
        value = history.as<std::string>();
      } catch (const YAML::Exception &) {
        valid = false;
      }
    }
    if (valid && value == "latest") {
      mocap.history = x2::d5::BallHistoryMode::kLatestThree;
    } else if (valid && value == "spaced") {
      mocap.history = x2::d5::BallHistoryMode::kSpaced;
    } else {
      err("hardware.ball_observation.mocap.history must be 'latest' or 'spaced'");
      ok = false;
    }
    // The block-level `history:` is the shared selector and wins.  The sub-key stays accepted so
    // every existing mocap config keeps working; a config that states both must not state two
    // different histories, because only one of them can be served.
    if (ok && block_history_given && mocap.history != out->history) {
      err("hardware.ball_observation.history and hardware.ball_observation.mocap.history disagree; "
          "keep the block-level key, which covers both sources");
      ok = false;
    }
    if (ok && !block_history_given) { out->history = mocap.history; }
  }
  if (node["frame_check"]) {
    ok = ParseFrameCheckBlock(node["frame_check"], &mocap.frame_check, err) && ok;
  }
  if (!ok) {
    return false;
  }

  // The transform is checked HERE, at load, and never at message rate.  A wrong transform is a
  // silent wrong measurement, and a non-finite angle would silently become the identity rotation, so
  // the launch must stop rather than produce plausible numbers.
  std::string reason;
  if (!x2::d5::ValidateMocapConfig(MocapBallConfigFrom(*out), &reason)) {
    err("hardware.ball_observation.mocap: " + reason +
        " (the two body names must be non-empty and must name DIFFERENT bodies, every number must "
        "be finite, and rotation_body_to_pelvis_rpy_deg must compose to a rotation)");
    return false;
  }
  return true;
}

}  // namespace

void ParseBallObservationBlock(const YAML::Node &node, HardwareConfig::BallObservation *out,
                               const std::function<void(const std::string &)> &err)
{
  if (!node) return;
  if (!node.IsMap()) {
    err("hardware.ball_observation must be a mapping (accepted: " +
        std::string(kAcceptedBlockKeys) + ")");
    return;
  }
  out->configured = true;

  // `source` is read first: it decides which keys are legal below, so an unusable value is reported
  // before a key that only the other source accepts is judged.
  bool source_valid = true;
  if (node["source"]) {
    const YAML::Node source_node = node["source"];
    std::string      source;
    if (!source_node.IsScalar()) {
      source_valid = false;
    } else if ((source = source_node.as<std::string>()) == "stereo") {
      out->source = HardwareConfig::BallSourceKind::kStereo;
    } else if (source == "mocap") {
      out->source = HardwareConfig::BallSourceKind::kMocap;
    } else {
      source_valid = false;
    }
    if (!source_valid) {
      err("hardware.ball_observation.source must be 'stereo' or 'mocap' (accepted: " +
          std::string(kAcceptedBlockKeys) + ")");
    }
  }

  for (const auto &item : node) {
    if (!item.first.IsScalar()) {
      err("hardware.ball_observation keys must be strings");
      continue;
    }
    const std::string key = item.first.as<std::string>();
    if (IsMeanErrorKey(key)) {
      err(MeanErrorRefusal("hardware.ball_observation", key));
      continue;
    }
    if (key != "source" && key != "topic" && key != "require_ready" &&
        key != "log_joint_history" && key != "history" && key != "mocap") {
      err("hardware.ball_observation: unknown field '" + key + "' (accepted: " +
          std::string(kAcceptedBlockKeys) + "; an age limit is deliberately not supported, the last "
          "estimate is reused indefinitely)");
    }
  }
  if (node["require_ready"]) out->require_ready = node["require_ready"].as<bool>();
  if (node["log_joint_history"]) out->log_joint_history = node["log_joint_history"].as<bool>();
  // The shared history selector.  It is read before the source branch because both sources serve
  // the same store, and it is validated the same way the mocap sub-key was.
  const bool block_history_given = static_cast<bool>(node["history"]);
  if (block_history_given) {
    const YAML::Node history = node["history"];
    std::string      value;
    bool             valid = history.IsScalar();
    if (valid) {
      try {
        value = history.as<std::string>();
      } catch (const YAML::Exception &) {
        valid = false;
      }
    }
    if (valid && value == "latest") {
      out->history = x2::d5::BallHistoryMode::kLatestThree;
    } else if (valid && value == "spaced") {
      out->history = x2::d5::BallHistoryMode::kSpaced;
    } else {
      err("hardware.ball_observation.history must be 'latest' or 'spaced'");
    }
  }
  if (!source_valid) return;

  if (out->source == HardwareConfig::BallSourceKind::kMocap) {
    if (node["topic"]) {
      err("hardware.ball_observation.topic is the STEREO topic and is refused with source: mocap; "
          "put the relay topic under mocap.topic");
    }
    if (!node["mocap"]) {
      err("hardware.ball_observation: source: mocap requires a mocap: block (accepted under it: " +
          std::string(kAcceptedMocapKeys) + ")");
      return;
    }
    ParseMocapBlock(node["mocap"], out, block_history_given, err);
    return;
  }

  if (node["mocap"]) {
    err("hardware.ball_observation.mocap is refused while source is 'stereo' (the default): set "
        "source: mocap, or delete the block so it cannot look wired");
  }
  if (node["topic"]) out->topic = node["topic"].as<std::string>();
  if (out->topic.empty()) err("hardware.ball_observation.topic must not be empty");
}

x2::d5::MocapBallConfig MocapBallConfigFrom(const HardwareConfig::BallObservation &cfg)
{
  x2::d5::MocapBallConfig out;
  out.topic                              = cfg.mocap.topic;
  out.robot_body                         = cfg.mocap.robot_body;
  out.ball_body                          = cfg.mocap.ball_body;
  out.capture_offset_s                   = cfg.mocap.capture_offset_s;
  out.rotation_body_to_pelvis_rpy_deg    = cfg.mocap.rotation_body_to_pelvis_rpy_deg;
  out.translation_body_origin_in_pelvis_m = cfg.mocap.translation_body_origin_in_pelvis_m;
  // The shared block-level selector, already reconciled with the legacy sub-key by the parser.
  out.history                            = cfg.history;
  return out;
}

x2::d5::MocapFrameCheckConfig MocapFrameCheckConfigFrom(const HardwareConfig::BallObservation &cfg)
{
  // The transform comes from the adapter's own view of the block, not from a second reading of
  // the same fields: the checker must check the transform the ball source actually converts with.
  const x2::d5::MocapBallConfig adapter = MocapBallConfigFrom(cfg);
  x2::d5::MocapFrameCheckConfig out;
  out.enabled                            = cfg.mocap.frame_check.enabled;
  out.rest_joint_speed_rad_s             = cfg.mocap.frame_check.rest_joint_speed_rad_s;
  out.max_normal_deg                     = cfg.mocap.frame_check.max_normal_deg;
  out.max_offset_mm                      = cfg.mocap.frame_check.max_offset_mm;
  out.max_sole_spread_deg                = cfg.mocap.frame_check.max_sole_spread_deg;
  out.expected_floor_offset_m            = cfg.mocap.frame_check.expected_floor_offset_m;
  out.measure_duration_s                 = cfg.mocap.frame_check.measure_duration_s;
  out.max_pose_age_ms                    = cfg.mocap.frame_check.max_pose_age_ms;
  out.rotation_body_to_pelvis_rpy_deg    = adapter.rotation_body_to_pelvis_rpy_deg;
  out.translation_body_origin_in_pelvis_m = adapter.translation_body_origin_in_pelvis_m;
  return out;
}
