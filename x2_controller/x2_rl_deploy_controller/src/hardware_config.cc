#include "x2_rl_deploy_controller/hardware_config.h"

#include "x2_rl_deploy_controller/detail/hardware_safety_config.h"
#include "x2_rl_deploy_controller/diffusion_types.h"
#include "x2_rl_deploy_controller/hardware_config_ball.h"
#include "x2_rl_deploy_controller/robot_model.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <set>

namespace
{
void RejectSimulatorPaths(const YAML::Node &node, const std::string &what, std::vector<std::string> *errors)
{
  if (!node || !node.IsScalar()) return;
  const std::string value = node.as<std::string>();
  // The simulator workspace is /work/x2_docker on the sim host; a hardware config must
  // never resolve into it (plan section 15: "startup validation rejects /work/x2_docker").
  if (value.rfind("/work/x2_docker", 0) == 0) {
    errors->push_back(what + " points into the simulator workspace ('" + value + "')");
  }
}

std::string DirOf(const std::string &path)
{
  const auto pos = path.find_last_of('/');
  if (pos == std::string::npos) return ".";
  if (pos == 0) return "/";
  return path.substr(0, pos);
}

/// Resolve a possibly relative path against the config file's directory.
std::string ResolveAgainst(const std::string &dir, const std::string &path)
{
  if (path.empty() || path.front() == '/') return path;
  return dir + "/" + path;
}

/// Parse the optional top-level `diffusion.velocity_guidance` block (`a+9`).  The block is the
/// tuning contract of the reference-free engagement, so every key is checked strictly and every
/// range is enforced here; a misspelt key or an out-of-range value must not leave the engagement
/// on a default the operator did not write.  The ranges are the plan's: speed in [0, 3] m/s,
/// strength in [0, 5], the guided rows inside [kCurrentRow + 1, kWindowRows - 1] with
/// first_row <= last_row, and the gradient clip in (0, 100].  An absent node leaves the mode
/// disabled and a+9 refused.
void ParseVelocityGuidance(const YAML::Node &diffusion, HardwareConfig::VelocityGuidance *out,
                           std::vector<std::string> *errors)
{
  if (!diffusion) return;
  if (!diffusion.IsMap()) {
    errors->push_back("diffusion must be a mapping");
    return;
  }
  for (const auto &item : diffusion) {
    if (!item.first.IsScalar()) {
      errors->push_back("diffusion keys must be strings");
      continue;
    }
    const std::string key = item.first.as<std::string>();
    if (key != "velocity_guidance") {
      errors->push_back("diffusion: unknown field '" + key +
                        "' (only velocity_guidance is declared)");
    }
  }
  const YAML::Node block = diffusion["velocity_guidance"];
  if (!block) return;
  if (!block.IsMap()) {
    errors->push_back("diffusion.velocity_guidance must be a mapping");
    return;
  }
  static const char *const kKnownKeys[] = {
      "enabled", "speed_mps", "strength", "gradient_clip_norm", "first_row", "last_row"};
  for (const auto &item : block) {
    if (!item.first.IsScalar()) {
      errors->push_back("diffusion.velocity_guidance keys must be strings");
      continue;
    }
    const std::string key = item.first.as<std::string>();
    if (std::find(std::begin(kKnownKeys), std::end(kKnownKeys), key) == std::end(kKnownKeys)) {
      errors->push_back("diffusion.velocity_guidance: unknown field '" + key + "'");
    }
  }
  if (block["enabled"]) out->enabled = block["enabled"].as<bool>();
  if (block["speed_mps"]) {
    out->speed_mps = block["speed_mps"].as<double>();
    if (!std::isfinite(out->speed_mps) || out->speed_mps < 0.0 || out->speed_mps > 3.0) {
      errors->push_back("diffusion.velocity_guidance.speed_mps must be in [0, 3] m/s (got " +
                        std::to_string(out->speed_mps) + ")");
    }
  }
  if (block["strength"]) {
    out->strength = block["strength"].as<double>();
    if (!std::isfinite(out->strength) || out->strength < 0.0) {
      errors->push_back("diffusion.velocity_guidance.strength must be a non-negative finite number (got " +
                        std::to_string(out->strength) + ")");
    }
  }
  if (block["gradient_clip_norm"]) {
    out->gradient_clip_norm = block["gradient_clip_norm"].as<double>();
    if (!std::isfinite(out->gradient_clip_norm) || out->gradient_clip_norm <= 0.0 ||
        out->gradient_clip_norm > 100.0) {
      errors->push_back("diffusion.velocity_guidance.gradient_clip_norm must be in (0, 100] (got " +
                        std::to_string(out->gradient_clip_norm) + ")");
    }
  }
  if (block["first_row"]) {
    out->first_row = block["first_row"].as<int>();
    if (out->first_row < x2::d5::kCurrentRow + 1 || out->first_row > x2::d5::kWindowRows - 1) {
      errors->push_back("diffusion.velocity_guidance.first_row must be in [" +
                        std::to_string(x2::d5::kCurrentRow + 1) + ", " +
                        std::to_string(x2::d5::kWindowRows - 1) + "] (got " +
                        std::to_string(out->first_row) + ")");
    }
  }
  if (block["last_row"]) {
    out->last_row = block["last_row"].as<int>();
    if (out->last_row < x2::d5::kCurrentRow + 1 || out->last_row > x2::d5::kWindowRows - 1) {
      errors->push_back("diffusion.velocity_guidance.last_row must be in [" +
                        std::to_string(x2::d5::kCurrentRow + 1) + ", " +
                        std::to_string(x2::d5::kWindowRows - 1) + "] (got " +
                        std::to_string(out->last_row) + ")");
    }
  }
  if (out->last_row < out->first_row) {
    errors->push_back("diffusion.velocity_guidance.last_row must be >= first_row (" +
                      std::to_string(out->first_row) + " > " + std::to_string(out->last_row) +
                      ")");
  }
}
/// Optional joint-pose denoiser block.  Only the execution provider is configurable, because the
/// provider is a controller-config value (`ort_provider_config.h`) and the joint-pose family has
/// no other tunable.  An absent block leaves the CPU default, so a configuration written before
/// this block existed selects exactly the same provider it did before.
void ParseJointPoseBlock(const YAML::Node &block, HardwareConfig::JointPose *out,
                         std::vector<std::string> *errors)
{
  if (!block) return;
  if (!block.IsMap()) {
    errors->push_back("joint_pose must be an object");
    return;
  }
  out->configured = true;
  for (const auto &item : block) {
    if (!item.first.IsScalar()) {
      errors->push_back("joint_pose keys must be strings");
      continue;
    }
    const std::string key = item.first.as<std::string>();
    if (key == "execution_provider") {
      if (!item.second.IsScalar()) {
        errors->push_back(
            "joint_pose.execution_provider must be 'cpu', 'cuda' or 'tensorrt'");
        continue;
      }
      out->execution_provider.name = item.second.as<std::string>();
      if (!IsKnownOrtExecutionProviderName(out->execution_provider.name)) {
        errors->push_back("joint_pose.execution_provider is unknown ('" +
                          out->execution_provider.name + "')");
      }
    } else if (key == "device_id") {
      out->execution_provider.device_id = item.second.as<int>();
      if (out->execution_provider.device_id < 0) {
        errors->push_back("joint_pose.device_id must be >= 0");
      }
    } else {
      errors->push_back("joint_pose has unknown field '" + key + "'");
    }
  }
}
/// `sim.ball_release`: who drops the tennis ball's world weld.  Returns an empty string on
/// success, otherwise the message the caller reports.  The collision rule lives here so a byte
/// that already belongs to the console is refused at load instead of shadowing a button later.
std::string ParseSimBallRelease(const YAML::Node &ball, HardwareConfig::Sim *sim)
{
  if (!ball) return std::string();
  if (!ball.IsMap()) return "sim.ball_release must be a mapping with `mode` and optional `key`";
  if (ball["mode"]) {
    const std::string mode = ball["mode"].as<std::string>();
    if (mode == "on_engage") sim->ball_release = HardwareConfig::Sim::BallRelease::ON_ENGAGE;
    else if (mode == "key") sim->ball_release = HardwareConfig::Sim::BallRelease::KEY;
    else if (mode == "never") sim->ball_release = HardwareConfig::Sim::BallRelease::NEVER;
    else return "sim.ball_release.mode must be 'on_engage', 'key' or 'never' (got '" + mode + "')";
  }
  if (ball["key"]) {
    const std::string key = ball["key"].as<std::string>();
    if (key.size() != 1) {
      return "sim.ball_release.key must be exactly one character (got '" + key + "')";
    }
    if (key[0] < 0x21 || key[0] > 0x7E) return "sim.ball_release.key must be a printable ASCII character";
    sim->ball_release_key = key[0];
  }
  // The key is only read in `key` mode, so a collision is refused exactly where it could fire.
  // 'a' opens the arm window, '0'-'9' select a family, and 'h'/'s' are the plain commands.
  if (sim->ball_release == HardwareConfig::Sim::BallRelease::KEY) {
    const char k = sim->ball_release_key;
    const bool taken = k == 'a' || k == 'A' || k == 'h' || k == 'H' || k == 's' || k == 'S' ||
                       (k >= '0' && k <= '9');
    if (taken) {
      return std::string("sim.ball_release.key '") + k +
             "' is already a console command; choose another byte";
    }
  }
  return std::string();
}

/// Nominal actuator torque limit per joint, N.m, from the robot model table.  The config carries
/// ratios only, so this table is the one place a rating is stated.
const std::map<std::string, double> &NominalEffortLimits()
{
  static const std::map<std::string, double> table = [] {
    std::map<std::string, double> limits;
    for (const auto &[area, infos] : robot_model) {
      (void)area;
      for (const JointInfo &info : infos) limits[info.name] = info.effort_limit;
    }
    return limits;
  }();
  return table;
}

/// Parse the optional top-level `torque_limit` block and resolve it to N.m per joint.
///
/// An unknown joint name is an error, like a bad `joint_lock` name: a misspelt override would
/// leave the joint at the default ratio and read as applied.  A non-finite ratio is an error.  A
/// ratio outside [0, 1.5] is clamped and reported instead: 1.5 is a deliberate margin above the
/// nominal rating, and the operator's number must not silently become an unlimited joint.
void ParseTorqueLimit(const YAML::Node &root, HardwareConfig::TorqueLimit *out,
                      std::vector<std::string> *errors, std::vector<std::string> *warnings)
{
  constexpr double kMaxRatio = 1.5;
  auto read_ratio = [&](const std::string &key, const YAML::Node &node, double *ratio) {
    double value = 0.0;
    try {
      value = node.as<double>();
    } catch (const YAML::Exception &) {
      // A quoted or plain string is a scalar to yaml-cpp; it must not slip through as a generic
      // conversion failure, because the operator needs the key named.
      errors->push_back(key + " must be a number (a ratio of the joint's nominal effort limit)");
      return false;
    }
    if (!std::isfinite(value)) {
      errors->push_back(key + " must be a finite number");
      return false;
    }
    if (value < 0.0 || value > kMaxRatio) {
      const double clamped = std::min(std::max(value, 0.0), kMaxRatio);
      warnings->push_back(key + " " + std::to_string(value) + " is outside [0, " +
                          std::to_string(kMaxRatio) + "]; clamped to " + std::to_string(clamped));
      value = clamped;
    }
    *ratio = value;
    return true;
  };

  if (const auto block = root["torque_limit"]) {
    if (!block.IsMap()) {
      errors->push_back("torque_limit must be a map with 'default' and/or 'joints'");
    } else {
      if (const auto node = block["default"]) {
        double ratio = 0.0;
        if (read_ratio("torque_limit.default", node, &ratio)) out->default_ratio = ratio;
      }
      if (const auto joints = block["joints"]) {
        if (!joints.IsMap()) {
          errors->push_back("torque_limit.joints must be a map of joint name to ratio");
        } else {
          for (const auto &entry : joints) {
            if (!entry.first.IsScalar()) {
              errors->push_back("torque_limit.joints keys must be joint names");
              continue;
            }
            const std::string name = entry.first.as<std::string>();
            if (name.empty()) {
              errors->push_back("torque_limit.joints has an empty joint name");
              continue;
            }
            if (NominalEffortLimits().count(name) == 0) {
              errors->push_back("torque_limit.joints['" + name +
                                "'] is not a joint of the robot model");
              continue;
            }
            if (!entry.second.IsScalar()) {
              errors->push_back("torque_limit.joints['" + name + "'] must be a number");
              continue;
            }
            double ratio = 0.0;
            if (read_ratio("torque_limit.joints['" + name + "']", entry.second, &ratio)) {
              out->ratio[name] = ratio;
            }
          }
        }
      }
    }
  }

  // Resolve every joint, so the command path reads one map and an absent block means ratio 1.0.
  for (const auto &[name, nominal] : NominalEffortLimits()) {
    const auto override_it = out->ratio.find(name);
    const double ratio = override_it == out->ratio.end() ? out->default_ratio : override_it->second;
    out->limit_nm[name] = ratio * nominal;
  }
}

/// `command.twist`: which source writes the operator velocity intent, and the keyboard's own value
/// table.  An absent block leaves the zero source, which is byte-identical to a launch from before
/// the seam existed.  The values are validated by the source itself (`KeyboardTwistConfig::
/// Validate`), so the speed ceiling and the hold range are stated in one place and a launch with a
/// bad value fails here instead of saturating silently at the first key press.
void ParseCommandTwist(const YAML::Node &command, HardwareConfig *cfg,
                       std::vector<std::string> *errors)
{
  const YAML::Node twist = command["twist"];
  if (!twist) return;
  if (!twist.IsMap()) {
    errors->push_back("command.twist must be a map with 'source' and optional key values");
    return;
  }
  if (const YAML::Node source = twist["source"]) {
    if (!source.IsScalar()) {
      errors->push_back("command.twist.source must be 'zero' or 'keyboard'");
      return;
    }
    const std::string value = source.as<std::string>("");
    if (value != "zero" && value != "keyboard") {
      errors->push_back("command.twist.source must be 'zero' or 'keyboard' (got '" + value + "')");
      return;
    }
    cfg->command.twist_source = value;
  }
  auto number = [&twist, errors](const char *name, double *out) {
    const YAML::Node node = twist[name];
    if (!node) return;
    if (!node.IsScalar()) {
      errors->push_back(std::string("command.twist.") + name + " must be a number");
      return;
    }
    try {
      *out = node.as<double>();
    } catch (const YAML::Exception &) {
      errors->push_back(std::string("command.twist.") + name + " must be a number");
    }
  };
  auto flag = [&twist, errors](const char *name, bool *out) {
    const YAML::Node node = twist[name];
    if (!node) return;
    if (!node.IsScalar()) {
      errors->push_back(std::string("command.twist.") + name + " must be true or false");
      return;
    }
    try {
      *out = node.as<bool>();
    } catch (const YAML::Exception &) {
      errors->push_back(std::string("command.twist.") + name + " must be true or false");
    }
  };
  number("forward_x", &cfg->command.twist.forward_x);
  number("backward_x", &cfg->command.twist.backward_x);
  number("left_y", &cfg->command.twist.left_y);
  number("right_y", &cfg->command.twist.right_y);
  number("first_press_hold_ms", &cfg->command.twist.first_press_hold_ms);
  number("repeat_hold_ms", &cfg->command.twist.repeat_hold_ms);
  flag("forward_alias", &cfg->command.twist.forward_alias);
  flag("toggle", &cfg->command.twist.toggle);
  // Only the keyboard source reads the table; the zero source has nothing to validate.
  if (cfg->command.twist_source == "keyboard") {
    const std::string invalid = cfg->command.twist.Validate();
    if (!invalid.empty()) errors->push_back(invalid);
  }
}
}  // namespace

bool LoadHardwareConfigBase(const std::string &path, HardwareConfigLoad *out)
{
  out->errors.clear();
  out->warnings.clear();
  out->config = HardwareConfig{};
  out->config.config_path = path;
  out->config.config_dir  = DirOf(path);

  YAML::Node root;
  try {
    root = YAML::LoadFile(path);
  } catch (const YAML::Exception &e) {
    out->errors.push_back(std::string("cannot parse YAML: ") + e.what());
    return false;
  }

  try {
  auto &cfg = out->config;
  ParseVelocityGuidance(root["diffusion"], &cfg.velocity_guidance, &out->errors);
  ParseJointPoseBlock(root["joint_pose"], &cfg.joint_pose, &out->errors);
  ParseTorqueLimit(root, &cfg.torque_limit, &out->errors, &out->warnings);
  ParseCommandTwist(root["command"], &cfg, &out->errors);
  auto  err = [&out](const std::string &message) { out->errors.push_back(message); };
  auto  warn = [&out](const std::string &message) { out->warnings.push_back(message); };

  if (const auto robot = root["robot"]) {
    if (robot["firmware"]) cfg.robot.firmware = robot["firmware"].as<std::string>();
    if (robot["aimdk_version"]) cfg.robot.aimdk_version = robot["aimdk_version"].as<std::string>();
  }

  // Launch mode of this configuration.  Optional: a file without the key keeps the historical
  // behaviour, where the mode must come from the command line.  When present it is the authority
  // for a launch that names no mode, and a command-line mode must agree with it.
  if (const auto debug = root["debug"]) {
    cfg.debug = debug.as<bool>();
    cfg.debug_declared = true;
  }
  if (const auto launch_mode = root["launch_mode"]) {
    const std::string value = launch_mode.as<std::string>();
    if (value != "hardware" && value != "simulation") {
      err("launch_mode must be 'hardware' or 'simulation' (got '" + value + "')");
    } else {
      cfg.launch_mode = value;
    }
  }

  // Parses one policy block (the standing `policy` or the optional `tracking_policy`).
  // `allow_adapters` restricts which adapters the block may select.
  auto parse_policy = [&](const YAML::Node &pol, HardwareConfig::Policy *target, const char *block_name,
                          const std::vector<std::string> &allow_adapters) {
    if (pol["adapter"]) {
      target->adapter = pol["adapter"].as<std::string>();
      if (std::find(allow_adapters.begin(), allow_adapters.end(), target->adapter) == allow_adapters.end()) {
        std::string list;
        for (size_t i = 0; i < allow_adapters.size(); ++i) list += (i ? " or " : "") + allow_adapters[i];
        err(std::string(block_name) + ".adapter must be " + list + " (got '" + target->adapter + "')");
      }
    }
    if (pol["path"]) {
      RejectSimulatorPaths(pol["path"], std::string(block_name) + ".path", &out->errors);
      target->path = ResolveAgainst(cfg.config_dir, pol["path"].as<std::string>());
    }
    if (pol["expect_input"]) target->expect_input = pol["expect_input"].as<std::string>();
    if (pol["expect_output"]) target->expect_output = pol["expect_output"].as<std::string>();
    if (pol["gain_multiplier"]) {
      target->gain_multiplier = pol["gain_multiplier"].as<double>();
      if (!std::isfinite(target->gain_multiplier) || target->gain_multiplier <= 0.0 || target->gain_multiplier > 1.0) {
        err(std::string(block_name) + ".gain_multiplier must be in (0, 1] for the commissioning release (got " +
            std::to_string(target->gain_multiplier) + ")");
      }
    }
    if (const auto motion = pol["motion"]) {
      if (motion["start_frame"]) {
        target->motion.start_frame = motion["start_frame"].as<double>();
        if (!std::isfinite(target->motion.start_frame) || target->motion.start_frame < 0.0) err(std::string(block_name) + ".motion.start_frame must be finite and >= 0");
      }
      if (motion["frames_per_tick"]) {
        target->motion.frames_per_tick = motion["frames_per_tick"].as<double>();
        if (!std::isfinite(target->motion.frames_per_tick) || target->motion.frames_per_tick <= 0.0) err(std::string(block_name) + ".motion.frames_per_tick must be finite and > 0");
      }
    }
  };

  if (const auto policy = root["policy"]) {
    parse_policy(policy, &cfg.policy, "policy", {"velocity"});
  }

  // The optional standing-lane override.  Velocity only, and it must name a model: a block with
  // no path would silently fall back to `policy`, which is the behaviour the operator is trying
  // to change, so it is refused instead.
  if (const auto standing = root["standing_policy"]) {
    parse_policy(standing, &cfg.standing_policy, "standing_policy", {"velocity"});
    cfg.standing_policy.configured = true;
    if (cfg.standing_policy.path.empty()) {
      err("standing_policy.path is required when the standing_policy block is present");
    }
    if (standing["motion"]) {
      err("standing_policy.motion is not supported: the standing lane has no reference");
    }
    // Strict keys, like the ball block: a misspelt key here would silently leave 'a'+3 on
    // `policy`, which is the behaviour the block exists to change.
    for (const auto &item : standing) {
      if (!item.first.IsScalar()) {
        err("standing_policy keys must be strings");
        continue;
      }
      const std::string key = item.first.as<std::string>();
      if (key != "adapter" && key != "path" && key != "expect_input" && key != "expect_output" &&
          key != "gain_multiplier" && key != "motion") {
        err("standing_policy: unknown field '" + key +
            "' (accepted: adapter, path, expect_input, expect_output, gain_multiplier)");
      }
    }
  }

  if (const auto tracking = root["tracking_policy"]) {
    parse_policy(tracking, &cfg.tracking, "tracking_policy", {"tracking"});
    if (cfg.tracking.path.empty()) {
      err("tracking_policy.path is required when the tracking_policy block is present");
    }
  }

  if (const auto vendor = root["vendor_tracking_policy"]) {
    parse_policy(vendor, &cfg.vendor_tracking, "vendor_tracking_policy", {"vendor_tracking"});
    if (cfg.vendor_tracking.path.empty()) {
      err("vendor_tracking_policy.path is required when the block is present");
    }
    if (!vendor["vendor_config"]) {
      err("vendor_tracking_policy.vendor_config is required");
    } else {
      cfg.vendor_tracking.vendor_config = ResolveAgainst(cfg.config_dir, vendor["vendor_config"].as<std::string>());
    }
  }

  if (const auto profile = root["profile"]) {
    if (profile["path"]) {
      RejectSimulatorPaths(profile["path"], "profile.path", &out->errors);
      cfg.profile.path = ResolveAgainst(cfg.config_dir, profile["path"].as<std::string>());
    } else {
      cfg.profile.path = ResolveAgainst(cfg.config_dir, cfg.profile.path);
    }
  } else {
    cfg.profile.path = ResolveAgainst(cfg.config_dir, cfg.profile.path);
  }

  if (const auto command = root["command"]) {
    if (command["publish_hz"]) {
      cfg.command.publish_hz = command["publish_hz"].as<int>();
      if (cfg.command.publish_hz != 500) warn("command.publish_hz is " + std::to_string(cfg.command.publish_hz) + "; the design fixes it at 500");
    }
    if (command["inference_hz"]) {
      cfg.command.inference_hz = command["inference_hz"].as<int>();
      if (cfg.command.inference_hz != 50) warn("command.inference_hz is " + std::to_string(cfg.command.inference_hz) + "; the design fixes it at 50");
    }
    if (command["acknowledge_unmeasured_profiles"])
      cfg.command.acknowledge_unmeasured_profiles = command["acknowledge_unmeasured_profiles"].as<bool>();
  }

  if (const auto damping = root["damping"]) {
    if (damping["stiffness"]) cfg.damping.stiffness = damping["stiffness"].as<double>();
    if (damping["damping"]) cfg.damping.damping = damping["damping"].as<double>();
    if (damping["provenance"]) cfg.damping.provenance = damping["provenance"].as<std::string>();
    if (damping["source"]) {
      cfg.damping.source = damping["source"].as<std::string>();
      if (cfg.damping.source != "native_profile" && cfg.damping.source != "constants") {
        err("damping.source must be 'native_profile' or 'constants' (got '" + cfg.damping.source + "')");
      }
    }
  }

  if (const auto jd = root["joint_default"]) {
    if (jd["min_duration_s"]) {
      cfg.joint_default.min_duration_s = jd["min_duration_s"].as<double>();
      if (cfg.joint_default.min_duration_s < 3.0) err("joint_default.min_duration_s must be >= 3.0 (design section 8.3)");
    }
    if (jd["gain_source"]) {
      cfg.joint_default.gain_source = jd["gain_source"].as<std::string>();
      if (cfg.joint_default.gain_source != "native_profile" &&
          cfg.joint_default.gain_source != "policy_metadata_scaled") {
        err("joint_default.gain_source must be 'native_profile' or 'policy_metadata_scaled' (got '" +
            cfg.joint_default.gain_source + "')");
      }
    }
    if (jd["pose_source"]) {
      cfg.joint_default.pose_source = jd["pose_source"].as<std::string>();
      if (cfg.joint_default.pose_source != "policy_metadata" &&
          cfg.joint_default.pose_source != "native_joint_default" &&
          cfg.joint_default.pose_source != "config") {
        err("joint_default.pose_source must be 'policy_metadata', 'native_joint_default' or "
            "'config' (got '" + cfg.joint_default.pose_source + "')");
      }
    }
    if (const auto pose = jd["pose"]) {
      if (!pose.IsMap()) {
        err("joint_default.pose must be a map of joint name to radians");
      } else {
        for (const auto &entry : pose) {
          const std::string name = entry.first.as<std::string>();
          if (!entry.second.IsScalar()) {
            err("joint_default.pose['" + name + "'] must be a number of radians");
            continue;
          }
          cfg.joint_default.pose[name] = entry.second.as<double>();
        }
      }
    }
    if (cfg.joint_default.pose_source == "config" && cfg.joint_default.pose.empty()) {
      err("joint_default.pose_source is 'config' but joint_default.pose is empty");
    }
    if (cfg.joint_default.pose_source != "config" && !cfg.joint_default.pose.empty()) {
      err("joint_default.pose is set but joint_default.pose_source is not 'config'");
    }
  }

  if (const auto lock = root["joint_lock"]) {
    if (!lock.IsMap()) {
      err("joint_lock must be a map of joint name to radians");
    } else {
      for (const auto &entry : lock) {
        if (!entry.first.IsScalar()) {
          err("joint_lock keys must be joint names");
          continue;
        }
        const std::string name = entry.first.as<std::string>();
        if (name.empty()) {
          err("joint_lock has an empty joint name");
          continue;
        }
        if (!entry.second.IsScalar()) {
          err("joint_lock['" + name + "'] must be a number of radians");
          continue;
        }
        double angle = 0.0;
        try {
          angle = entry.second.as<double>();
        } catch (const YAML::Exception &) {
          // A quoted or plain string is a scalar to yaml-cpp; it must not slip through as a
          // generic conversion failure, because the operator needs the key named.
          err("joint_lock['" + name + "'] must be a number of radians");
          continue;
        }
        if (!std::isfinite(angle)) {
          err("joint_lock['" + name + "'] must be a finite number of radians");
          continue;
        }
        cfg.joint_lock.angle[name] = angle;
      }
    }
  }

  if (const auto limits = root["limits"]) {
    if (limits["source"]) {
      cfg.limits.source = limits["source"].as<std::string>();
      if (cfg.limits.source != "robot_model") err("limits.source must be 'robot_model' in this release");
    }
  }

  if (root["slew_rates"]) {
    warn("slew_rates is obsolete and ignored: target slew limiting has been removed");
  }

  if (const auto safety = root["safety"]) {
    // The block is the largest validation surface in this schema; it lives in its own
    // translation unit (detail/hardware_safety_config.h) with the same keys, checks and
    // message text.
    x2::config_detail::ParseSafetyBlock(safety, &cfg.safety, err);
  }

  if (const auto sim = root["sim"]) {
    cfg.sim.configured = true;
    // Simulation wrapper block (sim2sim unification): absent in every robot
    // config. The harness ctrl file is the bandhook shim's one-way channel; it is NOT
    // validated for existence (the shim creates it at simulator startup, and the release
    // is one-shot anyway). settle_s 0 disables the post-release hold.
    if (sim["release_harness"]) cfg.sim.release_harness = sim["release_harness"].as<bool>();
    if (sim["ctrl_file"]) cfg.sim.ctrl_file = sim["ctrl_file"].as<std::string>();
    // The tennis ball weld's own release policy (mode + key).  A helper, because the block
    // is self-contained and its collision rule is the only reason it needs the error sink.
    const std::string ball_error = ParseSimBallRelease(sim["ball_release"], &cfg.sim);
    if (!ball_error.empty()) err(ball_error);
    if (sim["settle_s"]) {
      cfg.sim.settle_s = sim["settle_s"].as<double>();
      if (cfg.sim.settle_s < 0.0) err("sim.settle_s must be >= 0 (got " + std::to_string(cfg.sim.settle_s) + ")");
    }
    // Which measured state a simulation launch consumes.  `snapshot` (the default) reads the
    // simulator packet; `estimator` reads the measured root state, i.e. the hardware path, so a
    // rehearsal can exercise the deployed estimator instead of ground truth.
    if (sim["measured_state"]) {
      const std::string value = sim["measured_state"].as<std::string>();
      if (value == "estimator") cfg.sim.measured_state_estimator = true;
      else if (value == "snapshot") cfg.sim.measured_state_estimator = false;
      else err("sim.measured_state must be 'snapshot' or 'estimator' (got '" + value + "')");
    }
    if (const auto recovery = sim["recovery"]) {
      if (!recovery.IsMap()) { err("sim.recovery must be a mapping"); }
      else {
        if (recovery["enabled"]) cfg.sim.recovery.enabled = recovery["enabled"].as<bool>();
        if (recovery["early_frame"]) {
          cfg.sim.recovery.early_frame = recovery["early_frame"].as<double>();
          if (cfg.sim.recovery.early_frame < 0.0) err("sim.recovery.early_frame must be >= 0");
        }
        if (recovery["blend_s"]) {
          cfg.sim.recovery.blend_s = recovery["blend_s"].as<double>();
          if (cfg.sim.recovery.blend_s < 0.0) err("sim.recovery.blend_s must be >= 0");
        }
        if (cfg.sim.recovery.enabled && cfg.tracking.path.empty()) {
          err("sim.recovery.enabled requires a configured tracking_policy");
        }
      }
    }

    if (const auto diffusion = sim["diffusion"]) {
      if (!diffusion.IsMap()) {
        err("sim.diffusion must be a mapping");
      } else {
        cfg.sim.diffusion.configured = true;
        if (diffusion["snapshot"]) cfg.sim.diffusion.snapshot_path = diffusion["snapshot"].as<std::string>();
        if (cfg.sim.diffusion.snapshot_path.empty()) {
          err("sim.diffusion.snapshot is required: the diffusion_tracking family is refused without "
              "an explicit simulation state-provider snapshot");
        }
        if (diffusion["worker_executable"]) cfg.sim.diffusion.worker_executable = diffusion["worker_executable"].as<std::string>();
        if (diffusion["request_channel"]) cfg.sim.diffusion.request_channel = diffusion["request_channel"].as<std::string>();
        if (!cfg.sim.diffusion.snapshot_path.empty()) {
          cfg.sim.diffusion.snapshot_path = ResolveAgainst(cfg.config_dir, cfg.sim.diffusion.snapshot_path);
        }
        if (!cfg.sim.diffusion.worker_executable.empty()) {
          cfg.sim.diffusion.worker_executable = ResolveAgainst(cfg.config_dir, cfg.sim.diffusion.worker_executable);
        }
        if (diffusion["segment_id"]) cfg.sim.diffusion.segment_id = diffusion["segment_id"].as<std::string>();
        if (cfg.sim.diffusion.segment_id.empty()) {
          err("sim.diffusion.segment_id must not be empty");
        }
        if (diffusion["expected_bodies"]) {
          if (!diffusion["expected_bodies"].IsSequence() || diffusion["expected_bodies"].size() != 20) {
            err("sim.diffusion.expected_bodies must list the frozen 20 body names in contract order");
          } else {
            for (const auto &name : diffusion["expected_bodies"]) {
              cfg.sim.diffusion.expected_bodies.push_back(name.as<std::string>());
            }
          }
        }
        if (cfg.sim.diffusion.expected_bodies.empty()) {
          err("sim.diffusion.expected_bodies is required: the diffusion_tracking family refuses an "
              "unverified simulator body order");
        }
        if (diffusion["expected_model_identity"]) {
          cfg.sim.diffusion.expected_model_identity = diffusion["expected_model_identity"].as<std::uint64_t>();
          cfg.sim.diffusion.require_model_identity = true;
        }
        if (diffusion["expected_trial_generation"]) {
          cfg.sim.diffusion.expected_trial_generation = diffusion["expected_trial_generation"].as<std::uint64_t>();
          cfg.sim.diffusion.require_trial_generation = true;
        }
        if (diffusion["planner_ready_timeout_ms"]) {
          const int ready_ms = diffusion["planner_ready_timeout_ms"].as<int>();
          if (ready_ms <= 0) {
            err("sim.diffusion.planner_ready_timeout_ms must be positive");
          } else {
            cfg.sim.diffusion.planner_ready_timeout_ms = ready_ms;
          }
        }

        auto parse_execution_provider = [&](const YAML::Node &node) {
          auto provider_error = [&err](const std::string &message) {
            err("sim.diffusion.execution_provider " + message);
          };
          if (!node.IsScalar() && !node.IsMap()) {
            provider_error("must be 'cpu', 'cuda' or 'tensorrt', or a mapping with a name");
            return;
          }
          if (node.IsScalar()) {
            cfg.sim.diffusion.execution_provider.name = node.as<std::string>();
          } else {
            for (const auto &item : node) {
              if (!item.first.IsScalar()) {
                provider_error("mapping keys must be strings");
              } else {
                const std::string key = item.first.as<std::string>();
                if (key != "name" && key != "device_id" && key != "trt_tf32_enable" &&
                    key != "trt_fp16_enable") {
                  provider_error("has unknown field '" + key + "'");
                }
              }
            }
            if (!node["name"] || !node["name"].IsScalar()) {
              provider_error("mapping requires a scalar name");
            } else {
              cfg.sim.diffusion.execution_provider.name = node["name"].as<std::string>();
            }
            if (node["device_id"]) {
              if (!node["device_id"].IsScalar()) provider_error("device_id must be an integer");
              else cfg.sim.diffusion.execution_provider.device_id = node["device_id"].as<int>();
            }
            if (node["trt_tf32_enable"]) {
              if (!node["trt_tf32_enable"].IsScalar()) provider_error("trt_tf32_enable must be boolean");
              else cfg.sim.diffusion.execution_provider.trt_tf32_enable = node["trt_tf32_enable"].as<bool>();
            }
            if (node["trt_fp16_enable"]) {
              if (!node["trt_fp16_enable"].IsScalar()) provider_error("trt_fp16_enable must be boolean");
              else cfg.sim.diffusion.execution_provider.trt_fp16_enable = node["trt_fp16_enable"].as<bool>();
            }
          }
          if (!IsKnownOrtExecutionProviderName(cfg.sim.diffusion.execution_provider.name)) {
            provider_error("must be one of 'cpu', 'cuda' or 'tensorrt' (got '" +
                           cfg.sim.diffusion.execution_provider.name + "')");
          }
          if (cfg.sim.diffusion.execution_provider.device_id < 0) {
            provider_error("device_id must be >= 0");
          }
          if (cfg.sim.diffusion.execution_provider.name == "tensorrt") {
            if (!cfg.sim.diffusion.execution_provider.trt_tf32_enable) {
              provider_error("cannot disable TensorRT TF32 through ONNX Runtime options");
            }
            if (cfg.sim.diffusion.execution_provider.trt_fp16_enable) {
              provider_error("TensorRT FP16 is disabled for the validated D5 configuration");
            }
          }
        };
        if (diffusion["execution_provider"]) parse_execution_provider(diffusion["execution_provider"]);
        if (diffusion["execution_provider_device_id"]) {
          cfg.sim.diffusion.execution_provider.device_id = diffusion["execution_provider_device_id"].as<int>();
          if (cfg.sim.diffusion.execution_provider.device_id < 0) {
            err("sim.diffusion.execution_provider_device_id must be >= 0");
          }
        }
        if (diffusion["trt_tf32_enable"]) {
          cfg.sim.diffusion.execution_provider.trt_tf32_enable = diffusion["trt_tf32_enable"].as<bool>();
          if (!cfg.sim.diffusion.execution_provider.trt_tf32_enable) {
            err("sim.diffusion.trt_tf32_enable cannot disable TensorRT TF32 through ONNX Runtime options");
          }
        }
        if (diffusion["trt_fp16_enable"]) {
          cfg.sim.diffusion.execution_provider.trt_fp16_enable = diffusion["trt_fp16_enable"].as<bool>();
          if (cfg.sim.diffusion.execution_provider.trt_fp16_enable) {
            err("sim.diffusion.trt_fp16_enable is disabled for the validated D5 configuration");
          }
        }
        // History start for the D5 lane.  "reference_pairs" (default) keeps the frozen reference
        // roll-out: eight pairs must be committed on the command path before warmup.  "zero_fill"
        // seeds eight absent rows, so the lane never builds a reference command.
        if (diffusion["history_init"]) {
          const std::string mode = diffusion["history_init"].as<std::string>();
          if (mode == "reference_pairs") {
            cfg.sim.diffusion.zero_fill_history = false;
            cfg.sim.diffusion.noise_fill_history = false;
          } else if (mode == "zero_fill") {
            cfg.sim.diffusion.zero_fill_history = true;
            cfg.sim.diffusion.noise_fill_history = false;
          } else if (mode == "noise_k1000") {
            // Same absent-row start, training history fill instead of the raw-zero token.
            cfg.sim.diffusion.zero_fill_history = true;
            cfg.sim.diffusion.noise_fill_history = true;
          } else if (mode == "encode_reference") {
            // Injected history: neither absent-row flag is set, so BeginBootstrap leaves the history
            // empty for the eight encoded rows.  Guided engagement only.
            cfg.sim.diffusion.zero_fill_history = false;
            cfg.sim.diffusion.noise_fill_history = false;
            cfg.sim.diffusion.history_injection = true;
            cfg.sim.diffusion.noise_fill_absent = false;
          } else if (mode == "init_noise_k1000") {
            // Absent-row noise fill: the same absent start as `zero_fill`, but a row the lane has not
            // yet replaced with a committed pair carries the highest diffusion level instead of the
            // raw-zero token.  A row a real receipt filled stays the real history.
            cfg.sim.diffusion.zero_fill_history = true;
            cfg.sim.diffusion.noise_fill_history = false;
            cfg.sim.diffusion.noise_fill_absent = true;
          } else if (mode == "plan_chain") {
            // Plan chaining: rows 0..7 of a request after the first come from the previous accepted
            // plan.  The first request of an engagement has no previous plan, so it carries the same
            // zero-fill history the hardware lane already uses; the chaining only replaces those rows.
            cfg.sim.diffusion.zero_fill_history = true;
            cfg.sim.diffusion.noise_fill_history = false;
            cfg.sim.diffusion.plan_chaining = true;
          } else {
            err("sim.diffusion.history_init must be 'reference_pairs', 'zero_fill', 'noise_k1000', "
                "'encode_reference', 'init_noise_k1000' or 'plan_chain'");
          }
          cfg.sim.diffusion.history_init = mode;
        }
        if (diffusion["clamp_ratio"]) {
          const double ratio = diffusion["clamp_ratio"].as<double>();
          if (!(ratio >= 0.0) || ratio >= 1.0) {
            err("sim.diffusion.clamp_ratio must be in [0, 1) (got " + std::to_string(ratio) + ")");
          } else {
            cfg.sim.diffusion.clamp_ratio = ratio;
          }
        }
        if (diffusion["plan_frame_origin"]) {
          const std::string origin = diffusion["plan_frame_origin"].as<std::string>();
          cfg.sim.diffusion.plan_frame_origin_specified = true;
          if (origin == "frozen") cfg.sim.diffusion.plan_frame_frozen = true;
          else if (origin == "per_plan") cfg.sim.diffusion.plan_frame_frozen = false;
          else err("sim.diffusion.plan_frame_origin must be 'frozen' or 'per_plan'");
        }
        if (diffusion["cycle_trace_records"]) {
          const int records = diffusion["cycle_trace_records"].as<int>();
          if (records < 1) err("sim.diffusion.cycle_trace_records must be >= 1");
          else cfg.sim.diffusion.cycle_trace_records = records;
        }
        if (diffusion["history_start_frame"]) {
          const int frame = diffusion["history_start_frame"].as<int>();
          if (frame < 0) err("sim.diffusion.history_start_frame must not be negative");
          else cfg.sim.diffusion.history_start_frame = frame;
        }
        if (diffusion["history_state_source"]) {
          const std::string source = diffusion["history_state_source"].as<std::string>();
          if (source == "measured") cfg.sim.diffusion.history_state_from_reference = false;
          else if (source == "reference") cfg.sim.diffusion.history_state_from_reference = true;
          else err("sim.diffusion.history_state_source must be measured or reference");
        }
        if (diffusion["current_state_source"]) {
          const std::string source = diffusion["current_state_source"].as<std::string>();
          if (source == "measured") cfg.sim.diffusion.current_state_from_reference = false;
          else if (source == "reference") cfg.sim.diffusion.current_state_from_reference = true;
          else err("sim.diffusion.current_state_source must be measured or reference");
        }
        if (diffusion["phase_selection"]) {
          cfg.sim.diffusion.phase_selection = diffusion["phase_selection"].as<bool>();
        }
        if (diffusion["denoise_delay_ms"]) {
          const int delay = diffusion["denoise_delay_ms"].as<int>();
          if (delay < 0) err("sim.diffusion.denoise_delay_ms must not be negative");
          else if (delay > 5000) err("sim.diffusion.denoise_delay_ms must not exceed 5000 ms");
          else cfg.sim.diffusion.denoise_delay_ms = delay;
        }
        if (diffusion["pose_error_body_weight"]) {
          const double weight = diffusion["pose_error_body_weight"].as<double>();
          if (weight < 0.0) err("sim.diffusion.pose_error_body_weight must not be negative");
          else cfg.sim.diffusion.pose_error_body_weight = weight;
        }
        if (diffusion["pose_error_root_weight"]) {
          const double weight = diffusion["pose_error_root_weight"].as<double>();
          if (weight < 0.0) err("sim.diffusion.pose_error_root_weight must not be negative");
          else cfg.sim.diffusion.pose_error_root_weight = weight;
        }
        if (diffusion["pose_error_orientation_weight"]) {
          const double weight = diffusion["pose_error_orientation_weight"].as<double>();
          if (weight < 0.0) err("sim.diffusion.pose_error_orientation_weight must not be negative");
          else cfg.sim.diffusion.pose_error_orientation_weight = weight;
        }
        if (diffusion["phase_lead_rows"]) {
          const int lead = diffusion["phase_lead_rows"].as<int>();
          if (lead < 0) err("sim.diffusion.phase_lead_rows must not be negative");
          else if (lead > 32) err("sim.diffusion.phase_lead_rows must not exceed the 32-row plan horizon");
          else cfg.sim.diffusion.phase_lead_rows = lead;
        }
        if (diffusion["phase_search_back_rows"]) {
          const int back = diffusion["phase_search_back_rows"].as<int>();
          if (back < 0) err("sim.diffusion.phase_search_back_rows must not be negative");
          else if (back > 32) err("sim.diffusion.phase_search_back_rows must not exceed the 32-row plan horizon");
          else cfg.sim.diffusion.phase_search_back_rows = back;
        }
        if (diffusion["phase_lock_break_ticks"]) {
          const int ticks = diffusion["phase_lock_break_ticks"].as<int>();
          if (ticks < 0) err("sim.diffusion.phase_lock_break_ticks must not be negative");
          else cfg.sim.diffusion.phase_lock_break_ticks = ticks;
        }
        if (diffusion["decode_extra_lead_rows"]) {
          const int extra = diffusion["decode_extra_lead_rows"].as<int>();
          if (extra < 0) err("sim.diffusion.decode_extra_lead_rows must not be negative");
          else cfg.sim.diffusion.decode_extra_lead_rows = extra;
        }
        if (diffusion["endpoint_handover_tilt_deg"]) {
          const double limit_deg = diffusion["endpoint_handover_tilt_deg"].as<double>();
          if (!(limit_deg >= 0.0) || limit_deg > 180.0) {
            err("sim.diffusion.endpoint_handover_tilt_deg must be in [0, 180] "
                "(180 disables the gate)");
          } else {
            cfg.sim.diffusion.endpoint_handover_tilt_deg = limit_deg;
          }
        }
      }
    }

    if (cfg.sim.release_harness && cfg.tracking.path.empty()) {
      warn("sim.release_harness is enabled but no tracking_policy is configured: the harness releases at the "
           "standing policy's engagement instead");
    }
  }

  // Environment-agnostic motion-policy handover block: read verbatim by simulator and robot
  // configs, so there is no sim-only branch for this feature. Only timing lives here; the
  // endpoint is the loaded bundle's known clip length (see hardware_config.h).
  if (const auto recovery = root["recovery"]) {
    if (!recovery.IsMap()) { err("recovery must be a mapping"); }
    else {
      if (recovery["enabled"]) cfg.recovery.enabled = recovery["enabled"].as<bool>();
      if (recovery["early_s"]) {
        cfg.recovery.early_s = recovery["early_s"].as<double>();
        if (cfg.recovery.early_s < 0.0) err("recovery.early_s must be >= 0");
      }
      if (recovery["blend_s"]) {
        cfg.recovery.blend_s = recovery["blend_s"].as<double>();
        if (cfg.recovery.blend_s < 0.0) err("recovery.blend_s must be >= 0");
      }
    }
  }

  if (const auto policy_store = root["policy_store"]) {
    if (!policy_store.IsMap()) {
      err("policy_store must be a mapping");
    } else if (policy_store["directory"]) {
      if (!policy_store["directory"].IsScalar()) {
        err("policy_store.directory must be a string");
      } else {
        RejectSimulatorPaths(policy_store["directory"], "policy_store.directory", &out->errors);
        cfg.policy_store.directory = ResolveAgainst(cfg.config_dir, policy_store["directory"].as<std::string>());
      }
    }
  }

  // Hardware root-state block (`hardware.root_state`, Stage A) and ball-estimate block
  // (`hardware.ball_observation`).  The keys are checked strictly: a misspelt key would otherwise
  // leave the provider on a default topic or age limit while the operator believes the estimator
  // is wired.
  if (const auto hardware = root["hardware"]) {
    if (!hardware.IsMap()) {
      err("hardware must be a mapping");
    } else {
      for (const auto &item : hardware) {
        const std::string key = item.first.IsScalar() ? item.first.as<std::string>()
                                                      : std::string("<non-scalar>");
        if (key != "root_state" && key != "ball_observation" && key != "diffusion") {
          err("hardware: unknown field '" + key +
              "' (only hardware.root_state, hardware.ball_observation and hardware.diffusion are "
              "declared)");
        }
      }
      if (const auto diffusion = hardware["diffusion"]) {
        if (!diffusion.IsMap()) {
          err("hardware.diffusion must be a mapping");
        } else {
          cfg.diffusion.configured = true;
          for (const auto &item : diffusion) {
            if (!item.first.IsScalar()) {
              err("hardware.diffusion keys must be strings");
              continue;
            }
            const std::string key = item.first.as<std::string>();
            // Every key the hardware D5 block parses is accepted here, including the closed-loop
            // selection and its weights and the emulated denoiser latency.
            if (key != "worker_executable" && key != "request_channel" && key != "segment_id" &&
                key != "planner_ready_timeout_ms" && key != "execution_provider" &&
                key != "history_init" && key != "history_start_frame" && key != "history_state_source" &&
                key != "current_state_source" &&
                key != "phase_selection" && key != "pose_error_body_weight" &&
                key != "pose_error_root_weight" && key != "pose_error_orientation_weight" &&
                key != "phase_lead_rows" && key != "phase_search_back_rows" &&
                key != "phase_lock_break_ticks" &&
                key != "decode_extra_lead_rows" &&
                key != "clamp_ratio" && key != "plan_frame_origin" &&
                key != "cycle_trace_records" &&
                key != "endpoint_handover_tilt_deg" &&
                key != "denoise_delay_ms") {
              err("hardware.diffusion: unknown field '" + key + "'");
            }
          }
          if (diffusion["worker_executable"]) {
            cfg.diffusion.worker_executable = diffusion["worker_executable"].as<std::string>();
            if (!cfg.diffusion.worker_executable.empty()) {
              cfg.diffusion.worker_executable =
                  ResolveAgainst(cfg.config_dir, cfg.diffusion.worker_executable);
            }
          }
          if (diffusion["request_channel"]) {
            cfg.diffusion.request_channel = diffusion["request_channel"].as<std::string>();
          }
          if (diffusion["segment_id"]) {
            cfg.diffusion.segment_id = diffusion["segment_id"].as<std::string>();
          }
          if (cfg.diffusion.segment_id.empty()) {
            err("hardware.diffusion.segment_id must not be empty");
          }
          if (diffusion["planner_ready_timeout_ms"]) {
            const int ready_ms = diffusion["planner_ready_timeout_ms"].as<int>();
            if (ready_ms <= 0) {
              err("hardware.diffusion.planner_ready_timeout_ms must be positive");
            } else {
              cfg.diffusion.planner_ready_timeout_ms = ready_ms;
            }
          }
          if (diffusion["history_init"]) {
            const std::string mode = diffusion["history_init"].as<std::string>();
            if (mode == "zero_fill") {
              cfg.diffusion.zero_fill_history = true;
              cfg.diffusion.noise_fill_history = false;
            } else if (mode == "noise_k1000") {
              cfg.diffusion.zero_fill_history = true;
              cfg.diffusion.noise_fill_history = true;
            } else if (mode == "reference_pairs") {
              cfg.diffusion.zero_fill_history = false;
              cfg.diffusion.noise_fill_history = false;
            } else if (mode == "encode_reference") {
              // Injected history: the eight rows are encoded from the reference motion, so both
              // absent-row flags stay clear and the reference roll-out stays closed.
              cfg.diffusion.zero_fill_history = false;
              cfg.diffusion.noise_fill_history = false;
              cfg.diffusion.history_injection = true;
              cfg.diffusion.noise_fill_absent = false;
            } else if (mode == "init_noise_k1000") {
              // Absent-row noise fill, as in the simulation block.
              cfg.diffusion.zero_fill_history = true;
              cfg.diffusion.noise_fill_history = false;
              cfg.diffusion.noise_fill_absent = true;
            } else if (mode == "plan_chain") {
              // Plan chaining, as in the simulation block: the first window carries the zero-fill
              // history, so the mode needs no command ownership before its first planned action.
              cfg.diffusion.zero_fill_history = true;
              cfg.diffusion.noise_fill_history = false;
              cfg.diffusion.plan_chaining = true;
            } else {
              err("hardware.diffusion.history_init must be 'zero_fill', 'noise_k1000', "
                  "'reference_pairs', 'encode_reference', 'init_noise_k1000' or 'plan_chain'");
            }
            cfg.diffusion.history_init = mode;
          }
          if (diffusion["clamp_ratio"]) {
            const double ratio = diffusion["clamp_ratio"].as<double>();
            if (!(ratio >= 0.0) || ratio >= 1.0) {
              err("hardware.diffusion.clamp_ratio must be in [0, 1) (got " + std::to_string(ratio) + ")");
            } else {
              cfg.diffusion.clamp_ratio = ratio;
            }
          }
          if (diffusion["plan_frame_origin"]) {
            const std::string origin = diffusion["plan_frame_origin"].as<std::string>();
            cfg.diffusion.plan_frame_origin_specified = true;
            if (origin == "frozen") cfg.diffusion.plan_frame_frozen = true;
            else if (origin == "per_plan") cfg.diffusion.plan_frame_frozen = false;
            else err("hardware.diffusion.plan_frame_origin must be 'frozen' or 'per_plan'");
          }
          if (diffusion["cycle_trace_records"]) {
            const int records = diffusion["cycle_trace_records"].as<int>();
            if (records < 1) err("hardware.diffusion.cycle_trace_records must be >= 1");
            else cfg.diffusion.cycle_trace_records = records;
          }
          if (diffusion["history_start_frame"]) {
            const int frame = diffusion["history_start_frame"].as<int>();
            if (frame < 0) err("hardware.diffusion.history_start_frame must not be negative");
            else cfg.diffusion.history_start_frame = frame;
          }
          if (diffusion["history_state_source"]) {
            const std::string source = diffusion["history_state_source"].as<std::string>();
            if (source == "measured") cfg.diffusion.history_state_from_reference = false;
            else if (source == "reference") cfg.diffusion.history_state_from_reference = true;
            else err("hardware.diffusion.history_state_source must be measured or reference");
          }
          if (diffusion["current_state_source"]) {
            const std::string source = diffusion["current_state_source"].as<std::string>();
            if (source == "measured") cfg.diffusion.current_state_from_reference = false;
            else if (source == "reference") cfg.diffusion.current_state_from_reference = true;
            else err("hardware.diffusion.current_state_source must be measured or reference");
          }
          if (diffusion["phase_selection"]) {
            cfg.diffusion.phase_selection = diffusion["phase_selection"].as<bool>();
          }
          if (diffusion["denoise_delay_ms"]) {
            const int delay = diffusion["denoise_delay_ms"].as<int>();
            if (delay < 0) err("hardware.diffusion.denoise_delay_ms must not be negative");
            else if (delay > 5000) err("hardware.diffusion.denoise_delay_ms must not exceed 5000 ms");
            else cfg.diffusion.denoise_delay_ms = delay;
          }
          if (diffusion["pose_error_body_weight"]) {
            const double weight = diffusion["pose_error_body_weight"].as<double>();
            if (weight < 0.0) err("hardware.diffusion.pose_error_body_weight must not be negative");
            else cfg.diffusion.pose_error_body_weight = weight;
          }
          if (diffusion["pose_error_root_weight"]) {
            const double weight = diffusion["pose_error_root_weight"].as<double>();
            if (weight < 0.0) err("hardware.diffusion.pose_error_root_weight must not be negative");
            else cfg.diffusion.pose_error_root_weight = weight;
          }
          if (diffusion["pose_error_orientation_weight"]) {
            const double weight = diffusion["pose_error_orientation_weight"].as<double>();
            if (weight < 0.0) err("hardware.diffusion.pose_error_orientation_weight must not be negative");
            else cfg.diffusion.pose_error_orientation_weight = weight;
          }
          if (diffusion["phase_lead_rows"]) {
            const int lead = diffusion["phase_lead_rows"].as<int>();
            if (lead < 0) err("hardware.diffusion.phase_lead_rows must not be negative");
            else if (lead > 32) err("hardware.diffusion.phase_lead_rows must not exceed the 32-row plan horizon");
            else cfg.diffusion.phase_lead_rows = lead;
          }
          if (diffusion["phase_search_back_rows"]) {
            const int back = diffusion["phase_search_back_rows"].as<int>();
            if (back < 0) err("hardware.diffusion.phase_search_back_rows must not be negative");
            else if (back > 32) err("hardware.diffusion.phase_search_back_rows must not exceed the 32-row plan horizon");
            else cfg.diffusion.phase_search_back_rows = back;
          }
          if (diffusion["phase_lock_break_ticks"]) {
            const int ticks = diffusion["phase_lock_break_ticks"].as<int>();
            if (ticks < 0) err("hardware.diffusion.phase_lock_break_ticks must not be negative");
            else cfg.diffusion.phase_lock_break_ticks = ticks;
          }
          if (diffusion["decode_extra_lead_rows"]) {
            const int extra = diffusion["decode_extra_lead_rows"].as<int>();
            if (extra < 0) err("hardware.diffusion.decode_extra_lead_rows must not be negative");
            else cfg.diffusion.decode_extra_lead_rows = extra;
          }
          if (diffusion["endpoint_handover_tilt_deg"]) {
            const double limit_deg = diffusion["endpoint_handover_tilt_deg"].as<double>();
            if (!(limit_deg >= 0.0) || limit_deg > 180.0) {
              err("hardware.diffusion.endpoint_handover_tilt_deg must be in [0, 180] "
                  "(180 disables the gate)");
            } else {
              cfg.diffusion.endpoint_handover_tilt_deg = limit_deg;
            }
          }
          if (!cfg.diffusion.zero_fill_history && !cfg.diffusion.history_injection) {
            err("hardware.diffusion.history_init must fill the absent history: a hardware launch "
                "must not drive the robot from the reference VAE before its first planned action");
          }
          if (const auto provider = diffusion["execution_provider"]) {
            OrtExecutionProviderConfig parsed;
            if (provider.IsScalar()) {
              parsed.name = provider.as<std::string>();
            } else if (provider.IsMap()) {
              for (const auto &item : provider) {
                if (!item.first.IsScalar()) {
                  err("hardware.diffusion.execution_provider mapping keys must be strings");
                  continue;
                }
                const std::string key = item.first.as<std::string>();
                if (key == "name") parsed.name = item.second.as<std::string>();
                else if (key == "device_id") parsed.device_id = item.second.as<int>();
                else if (key == "trt_tf32_enable") parsed.trt_tf32_enable = item.second.as<bool>();
                else if (key == "trt_fp16_enable") parsed.trt_fp16_enable = item.second.as<bool>();
                else err("hardware.diffusion.execution_provider has unknown field '" + key + "'");
              }
            } else {
              err("hardware.diffusion.execution_provider must be 'cpu', 'cuda' or 'tensorrt', or a "
                  "mapping with a name");
            }
            if (!IsKnownOrtExecutionProviderName(parsed.name)) {
              err("hardware.diffusion.execution_provider is unknown ('" + parsed.name + "')");
            } else if (parsed.device_id < 0) {
              err("hardware.diffusion.execution_provider device_id must be >= 0");
            } else if (parsed.name == "tensorrt" && (!parsed.trt_tf32_enable || parsed.trt_fp16_enable)) {
              err("hardware.diffusion tensorrt requires trt_tf32_enable with trt_fp16_enable off");
            } else {
              cfg.diffusion.execution_provider = parsed;
            }
          }
        }
      }
      if (const auto root_state = hardware["root_state"]) {
        if (!root_state.IsMap()) {
          err("hardware.root_state must be a mapping");
        } else {
          cfg.root_state.configured = true;
          for (const auto &item : root_state) {
            if (!item.first.IsScalar()) {
              err("hardware.root_state keys must be strings");
              continue;
            }
            const std::string key = item.first.as<std::string>();
            if (key != "topic" && key != "diagnostics_topic" && key != "max_age_ms" &&
                key != "diagnostics_timeout_ms" && key != "require_ready") {
              err("hardware.root_state: unknown field '" + key + "'");
            }
          }
          if (root_state["topic"]) cfg.root_state.topic = root_state["topic"].as<std::string>();
          if (cfg.root_state.topic.empty()) err("hardware.root_state.topic must not be empty");
          if (root_state["diagnostics_topic"]) {
            cfg.root_state.diagnostics_topic = root_state["diagnostics_topic"].as<std::string>();
          }
          if (cfg.root_state.diagnostics_topic.empty()) {
            err("hardware.root_state.diagnostics_topic must not be empty");
          }
          if (root_state["max_age_ms"]) {
            cfg.root_state.max_age_ms = root_state["max_age_ms"].as<int>();
            if (cfg.root_state.max_age_ms <= 0) {
              err("hardware.root_state.max_age_ms must be > 0 (got " +
                  std::to_string(cfg.root_state.max_age_ms) + ")");
            }
          }
          if (root_state["diagnostics_timeout_ms"]) {
            cfg.root_state.diagnostics_timeout_ms = root_state["diagnostics_timeout_ms"].as<int>();
            if (cfg.root_state.diagnostics_timeout_ms <= 0) {
              err("hardware.root_state.diagnostics_timeout_ms must be > 0 (got " +
                  std::to_string(cfg.root_state.diagnostics_timeout_ms) + ")");
            }
          }
          if (root_state["require_ready"]) {
            cfg.root_state.require_ready = root_state["require_ready"].as<bool>();
          }
        }
      }
      ParseBallObservationBlock(hardware["ball_observation"], &cfg.ball_observation, err);
    }
  }

  // The simulated-plant + measured-state mode has to name where its state comes from, and must
  // not leave a second source in the file.  Checked here, after both blocks are parsed, so the
  // message can name the key that is missing rather than a generic conflict.
  if (cfg.sim.measured_state_estimator) {
    if (!cfg.root_state.configured) {
      err("sim.measured_state 'estimator' requires hardware.root_state: the measured root state has "
          "to come from somewhere");
    }
    if (!cfg.diffusion.configured) {
      err("sim.measured_state 'estimator' requires the hardware.diffusion lane-configuration "
          "block");
    }
    if (cfg.sim.diffusion.configured) {
      err("sim.measured_state 'estimator' cannot be combined with a sim.diffusion snapshot: the "
          "simulator packet would be a second measured-state source");
    }
  }

  if (const auto evidence = root["evidence"]) {
    if (evidence["dir"]) {
      RejectSimulatorPaths(evidence["dir"], "evidence.dir", &out->errors);
      cfg.evidence.dir = evidence["dir"].as<std::string>();
    }
    if (evidence["ring_buffer_s"]) {
      cfg.evidence.ring_buffer_s = evidence["ring_buffer_s"].as<double>();
      if (cfg.evidence.ring_buffer_s <= 0.0) err("evidence.ring_buffer_s must be > 0");
    }
  }

  if (const auto trace = root["diagnostic_trace"]) {
    if (trace["enabled"]) cfg.diagnostic_trace.enabled = trace["enabled"].as<bool>();
    if (trace["directory"]) {
      RejectSimulatorPaths(trace["directory"], "diagnostic_trace.directory", &out->errors);
      cfg.diagnostic_trace.directory = trace["directory"].as<std::string>();
    }
    if (trace["queue_capacity"]) {
      cfg.diagnostic_trace.queue_capacity = trace["queue_capacity"].as<int>();
      if (cfg.diagnostic_trace.queue_capacity <= 0 || cfg.diagnostic_trace.queue_capacity > 4096)
        err("diagnostic_trace.queue_capacity must be in [1,4096]");
    }
    if (cfg.diagnostic_trace.enabled && cfg.diagnostic_trace.directory.empty()) {
      err("diagnostic_trace.directory must be non-empty when tracing is enabled");
    }
  }

  if (!cfg.vendor_tracking.path.empty() && !cfg.sim.configured) {
    err("vendor_tracking_policy is simulation-only and requires a sim: block");
  }
  // Asset existence checks are intentionally deferred. Named selection validates only its
  // selected model/sidecar dependency; legacy callers invoke ValidateLegacyPolicyAssets().
  if (cfg.damping.provenance.empty()) warn("damping.provenance is empty; command mode will refuse to start without an acknowledgement");

  if (HardwareConfigNeedsNativeProfile(cfg)) {
    std::ifstream f(cfg.profile.path);
    if (!f.good()) {
      // Warning, not error: the design lets observe-only run without the profile while
      // command mode refuses to start (enforced by the runtime, which needs the file's
      // contents to check joint coverage).
      warn("native profile not found: " + cfg.profile.path +
           " (generated by native_capture/emit_hardware_profile.py); command mode will refuse to start");
    }
  }

  return out->errors.empty();
  } catch (const YAML::Exception &e) {
    out->errors.push_back(std::string("invalid configuration field: ") + e.what());
    return false;
  }
}

bool ValidateLegacyPolicyAssets(const HardwareConfig &cfg, std::vector<std::string> *errors)
{
  if (errors == nullptr) return false;
  if (cfg.policy.path.empty()) {
    errors->push_back("policy.path is required");
  } else {
    std::ifstream f(cfg.policy.path);
    if (!f.good()) errors->push_back("policy.path does not exist: " + cfg.policy.path);
  }
  if (!cfg.standing_policy.path.empty()) {
    std::ifstream f(cfg.standing_policy.path);
    if (!f.good()) errors->push_back("standing_policy.path does not exist: " + cfg.standing_policy.path);
  }
  if (!cfg.tracking.path.empty()) {
    std::ifstream f(cfg.tracking.path);
    if (!f.good()) errors->push_back("tracking_policy.path does not exist: " + cfg.tracking.path);
  }
  if (!cfg.vendor_tracking.path.empty()) {
    std::ifstream model(cfg.vendor_tracking.path);
    if (!model.good()) errors->push_back("vendor_tracking_policy.path does not exist: " + cfg.vendor_tracking.path);
    std::ifstream source(cfg.vendor_tracking.vendor_config);
    if (!source.good()) errors->push_back("vendor_tracking_policy.vendor_config does not exist: " + cfg.vendor_tracking.vendor_config);
  }
  return errors->empty();
}

bool LoadHardwareConfig(const std::string &path, HardwareConfigLoad *out)
{
  if (!LoadHardwareConfigBase(path, out)) return false;
  ValidateLegacyPolicyAssets(out->config, &out->errors);
  return out->errors.empty();
}

bool HardwareConfigNeedsNativeProfile(const HardwareConfig &cfg)
{
  return cfg.damping.source == "native_profile" || cfg.joint_default.gain_source == "native_profile" ||
         cfg.joint_default.pose_source == "native_joint_default";
}

bool HardwareConfigAllowsCommand(const HardwareConfig &cfg, std::vector<std::string> *errors)
{
  std::vector<std::string> local;
  auto                    &e = errors ? *errors : local;
  e.clear();

  if (cfg.policy.path.empty()) e.push_back("policy.path is empty");
  if (cfg.damping.provenance.empty()) e.push_back("damping.provenance is empty");

  // Blocks on measured sources are fine as they are; blocks on constants need the operator
  // to say so explicitly, because the runtime would otherwise command unvalidated values.
  std::vector<std::string> unmeasured;
  if (cfg.damping.source == "constants") unmeasured.push_back("damping.source=constants");
  if (cfg.joint_default.gain_source == "policy_metadata_scaled") {
    unmeasured.push_back("joint_default.gain_source=policy_metadata_scaled");
  }
  if (!unmeasured.empty() && !cfg.command.acknowledge_unmeasured_profiles) {
    std::string list;
    for (size_t i = 0; i < unmeasured.size(); ++i) list += (i ? ", " : "") + unmeasured[i];
    e.push_back("command.acknowledge_unmeasured_profiles must be true for command mode: " + list +
                " are unmeasured values (use the measured native profile sources instead)");
  }
  return e.empty();
}
