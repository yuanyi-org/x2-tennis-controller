#pragma once

#include <string>
#include <vector>

struct ControllerCliOptions
{
  enum class Mode { NONE, HARDWARE, SIMULATION, OBSERVE, CHECK, LIST } mode{Mode::NONE};
  /// Requested launching mode for the publisher-free `--check-config` preflight.  Only HARDWARE
  /// and SIMULATION are accepted, and only together with CHECK; that check applies the same
  /// eligibility predicate the runtime applies before a node is constructed.  NONE (the default)
  /// skips the eligibility check and preserves the legacy `--check-config` contract.
  Mode launch_mode{Mode::NONE};
  std::string config;
  std::string tracking_policy;
  std::string policy_dir;
  std::string control_input{"keyboard"};
  bool json{false};
  bool require_command_ready{false};
  bool has_ros_args{false};
};

/// Parse controller-owned arguments without mutating argv.  A --ros-args boundary is
/// preserved for rclcpp and is permitted only for runtime modes.
bool ParseControllerCliOptions(const std::vector<std::string> &arguments,
                               ControllerCliOptions *options, std::string *error);
