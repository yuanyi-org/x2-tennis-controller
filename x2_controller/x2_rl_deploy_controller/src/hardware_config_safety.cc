// The `safety` block parser, split out of hardware_config.cc.
//
// Same keys, same validation, same error text: this file is a move, not a rewrite.  It exists as
// its own translation unit so the configuration file and LoadHardwareConfigBase stay inside the
// repository's structure limits.  See detail/hardware_safety_config.h for the contract.

#include "x2_rl_deploy_controller/detail/hardware_safety_config.h"

#include <algorithm>
#include <set>
#include <string>
#include <vector>

namespace x2::config_detail
{
namespace
{
/// The six HAL sensor group names a configuration may classify.
const std::vector<std::string> kKnownGroups = {"arm", "head", "leg", "waist", "torso_imu", "chest_imu"};
/// Sources the robot cannot balance without: a configuration may never exclude or unmonitor them.
const std::vector<std::string> kBalanceCritical = {"leg", "waist", "torso_imu"};

bool Contains(const std::vector<std::string> &names, const std::string &value)
{
  return std::find(names.begin(), names.end(), value) != names.end();
}

/// Parse one `safety.<key>` group list, keeping the first occurrence of each name and rejecting a
/// name that is not a HAL group or that is balance-critical.
void ParseGroupList(const YAML::Node &safety, const char *key, const std::vector<std::string> &forbidden,
                    const std::string &forbidden_why,
                    std::vector<std::string> *out,
                    const std::function<void(const std::string &)> &err)
{
  const YAML::Node node = safety[key];
  if (!node) return;
  const std::string prefix = std::string("safety.") + key;
  if (!node.IsSequence()) {
    err(prefix + " must be a list");
    return;
  }
  std::set<std::string> dedup;
  for (const auto &entry : node) {
    if (!entry.IsScalar()) {
      err(prefix + " entries must be strings");
      continue;
    }
    const std::string group = entry.as<std::string>();
    if (!Contains(kKnownGroups, group)) {
      err(prefix + ": unknown group '" + group + "'");
      continue;
    }
    if (Contains(forbidden, group)) {
      err(prefix + ": '" + group + "' " + forbidden_why);
      continue;
    }
    if (!dedup.insert(group).second) continue;
    out->push_back(group);
  }
}
}  // namespace

void ParseSafetyBlock(const YAML::Node &safety, HardwareConfig::Safety *out,
                      const std::function<void(const std::string &)> &err)
{
  HardwareConfig::Safety &cfg_safety = *out;
  if (safety["sensor_timeout_ms"]) {
    cfg_safety.sensor_timeout_ms = safety["sensor_timeout_ms"].as<int>();
    if (cfg_safety.sensor_timeout_ms <= 0) err("safety.sensor_timeout_ms must be > 0");
  }
  if (safety["non_critical_sensor_timeout_ms"]) {
    cfg_safety.non_critical_sensor_timeout_ms = safety["non_critical_sensor_timeout_ms"].as<int>();
    if (cfg_safety.non_critical_sensor_timeout_ms <= 0) {
      err("safety.non_critical_sensor_timeout_ms must be > 0");
    }
  }
  if (safety["action_timeout_ms"]) {
    cfg_safety.action_timeout_ms = safety["action_timeout_ms"].as<int>();
    if (cfg_safety.action_timeout_ms <= 0) err("safety.action_timeout_ms must be > 0");
  }
  if (safety["loop_gap_latch_ms"]) {
    cfg_safety.loop_gap_latch_ms = safety["loop_gap_latch_ms"].as<int>();
    if (cfg_safety.loop_gap_latch_ms <= 0) err("safety.loop_gap_latch_ms must be > 0");
  }
  if (safety["joy_timeout_ms"]) {
    cfg_safety.joy_timeout_ms = safety["joy_timeout_ms"].as<int>();
    if (cfg_safety.joy_timeout_ms <= 0) err("safety.joy_timeout_ms must be > 0");
  }
  if (safety["arm_window_ms"]) cfg_safety.arm_window_ms = safety["arm_window_ms"].as<int>();
  if (safety["switch_ang_vel_max"]) {
    cfg_safety.switch_ang_vel_max = safety["switch_ang_vel_max"].as<double>();
    if (cfg_safety.switch_ang_vel_max <= 0.0) err("safety.switch_ang_vel_max must be > 0");
  }
  if (safety["switch_joint_vel_max"]) {
    cfg_safety.switch_joint_vel_max = safety["switch_joint_vel_max"].as<double>();
    if (cfg_safety.switch_joint_vel_max <= 0.0) err("safety.switch_joint_vel_max must be > 0");
  }
  if (safety["switch_blend_s"]) {
    cfg_safety.switch_blend_s = safety["switch_blend_s"].as<double>();
    if (cfg_safety.switch_blend_s < 0.0) err("safety.switch_blend_s must be >= 0");
  }

  // Tennis target slew limit.  Absent means disabled (0), which is the behaviour every lane
  // had before this key existed; a present block must state a usable positive rate, because a
  // silent 0 would read as "limited" in the file and limit nothing on the robot.
  if (const auto limit = safety["tennis_joint_rate_limit"]) {
    if (!limit.IsMap()) {
      err("safety.tennis_joint_rate_limit must be a map with max_rad_s and exempt_joints");
    } else {
      if (limit["max_rad_s"]) {
        cfg_safety.tennis_joint_rate_limit.max_rad_s = limit["max_rad_s"].as<double>();
        if (!(cfg_safety.tennis_joint_rate_limit.max_rad_s > 0.0)) {
          err("safety.tennis_joint_rate_limit.max_rad_s must be > 0");
        }
      } else {
        err("safety.tennis_joint_rate_limit needs max_rad_s");
      }
      if (limit["exempt_joints"]) {
        if (!limit["exempt_joints"].IsSequence()) {
          err("safety.tennis_joint_rate_limit.exempt_joints must be a list");
        } else {
          std::set<std::string> dedup;
          for (const auto &node : limit["exempt_joints"]) {
            if (!node.IsScalar()) {
              err("safety.tennis_joint_rate_limit.exempt_joints entries must be strings");
              continue;
            }
            const std::string joint = node.as<std::string>();
            if (!dedup.insert(joint).second) continue;
            cfg_safety.tennis_joint_rate_limit.exempt_joints.push_back(joint);
          }
        }
      }
    }
  }

  // The two group lists differ only in their key, their message and which sources they forbid, so
  // one helper parses both.  Forbidding a balance-critical group is what keeps a configuration
  // from silencing the watchdog on a source the robot needs to balance.
  ParseGroupList(safety, "non_critical_sensor_groups", kBalanceCritical,
                 "is balance-critical and cannot be excluded from the latch",
                 &cfg_safety.non_critical_sensor_groups, err);
  ParseGroupList(safety, "unmonitored_sensor_groups", kBalanceCritical,
                 "is balance-critical and must stay checked", &cfg_safety.unmonitored_sensor_groups, err);

  // Groups the watchdog does not check at all.  A balance-critical group can never be listed:
  // silence there must stop the robot.
  if (safety["tilt_limit_deg"]) {
    cfg_safety.tilt_limit_deg = safety["tilt_limit_deg"].as<double>();
    if (!(cfg_safety.tilt_limit_deg > 0.0) || cfg_safety.tilt_limit_deg > 180.0) {
      err("safety.tilt_limit_deg must be in (0, 180]");
    }
  }
  if (safety["tilt_sustain_ms"]) {
    cfg_safety.tilt_sustain_ms = safety["tilt_sustain_ms"].as<int>();
    if (cfg_safety.tilt_sustain_ms < 0) err("safety.tilt_sustain_ms must be >= 0");
  }
}
}  // namespace x2::config_detail
