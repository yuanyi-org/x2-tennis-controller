#include "x2_rl_deploy_controller/hardware_config.h"

#include "x2_rl_deploy_controller/detail/hardware_safety_config.h"
#include "x2_rl_deploy_controller/detail/hardware_retired_blocks.h"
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
  ParseJointPoseBlock(root["joint_pose"], &cfg.joint_pose, &out->errors);
  ParseTorqueLimit(root, &cfg.torque_limit, &out->errors, &out->warnings);
  ParseCommandTwist(root["command"], &cfg, &out->errors);
  auto  err = [&out](const std::string &message) { out->errors.push_back(message); };
  auto  warn = [&out](const std::string &message) { out->warnings.push_back(message); };
  x2::config_detail::AppendRetiredLaneBlockErrors(root, err);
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

    if (cfg.sim.release_harness && cfg.tracking.path.empty()) {
      warn("sim.release_harness is enabled but no tracking_policy is configured: the harness releases at the "
           "standing policy's engagement instead");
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

  // Ball-estimate block (`hardware.ball_observation`).  The keys are checked strictly: a misspelt
  // key would otherwise leave the provider on a default source or topic while the operator
  // believes the block is wired.
  if (const auto hardware = root["hardware"]) {
    if (!hardware.IsMap()) {
      err("hardware must be a mapping");
    } else {
      for (const auto &item : hardware) {
        const std::string key = item.first.IsScalar() ? item.first.as<std::string>()
                                                      : std::string("<non-scalar>");
        if (key != "ball_observation") {
          err("hardware: unknown field '" + key +
              "' (only hardware.ball_observation is declared)");
        }
      }
      ParseBallObservationBlock(hardware["ball_observation"], &cfg.ball_observation, err);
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
