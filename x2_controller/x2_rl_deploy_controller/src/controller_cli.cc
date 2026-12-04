#include "x2_rl_deploy_controller/controller_cli.h"

namespace
{
bool SetMode(ControllerCliOptions::Mode mode, const std::string &value,
             ControllerCliOptions *options, std::string *error)
{
  if (options->mode != ControllerCliOptions::Mode::NONE) {
    *error = "conflicting operation modes";
    return false;
  }
  if (!value.empty()) {
    if (!options->config.empty() && options->config != value) {
      *error = "conflicting config selections";
      return false;
    }
    options->config = value;
  }
  options->mode = mode;
  return true;
}
bool SetConfig(const std::string &value, ControllerCliOptions *options, std::string *error)
{
  if (value.empty()) { *error = "--config requires a value"; return false; }
  if (!options->config.empty() && options->config != value) {
    *error = "conflicting config selections";
    return false;
  }
  options->config = value;
  return true;
}

bool SetOnce(std::string *target, const std::string &value, const char *option, std::string *error)
{
  if (value.empty()) { *error = std::string(option) + " requires a value"; return false; }
  if (!target->empty() && *target != value) {
    *error = std::string("conflicting repeated ") + option;
    return false;
  }
  *target = value;
  return true;
}
bool ValueAt(const std::vector<std::string> &arguments, size_t *index, const char *option,
             std::string *value, std::string *error)
{
  if (*index + 1 >= arguments.size()) { *error = std::string(option) + " requires a value"; return false; }
  *value = arguments[++*index];
  if (value->empty() || *value == "--ros-args") { *error = std::string(option) + " requires a value"; return false; }
  return true;
}
}  // namespace

bool ParseControllerCliOptions(const std::vector<std::string> &arguments,
                               ControllerCliOptions *options, std::string *error)
{
  if (options == nullptr || error == nullptr) return false;
  *options = ControllerCliOptions{};
  for (size_t i = 0; i < arguments.size(); ++i) {
    const std::string &arg = arguments[i];
    if (arg == "--ros-args") {
      options->has_ros_args = true;
      break;  // rclcpp receives this untouched block from main's original argv.
    }
    std::string value;
    if (arg == "--hardware") { if (!ValueAt(arguments, &i, "--hardware", &value, error) || !SetMode(ControllerCliOptions::Mode::HARDWARE, value, options, error)) return false; }
    else if (arg == "--simulation") { if (!ValueAt(arguments, &i, "--simulation", &value, error) || !SetMode(ControllerCliOptions::Mode::SIMULATION, value, options, error)) return false; }
    else if (arg == "--observe-only") { if (!ValueAt(arguments, &i, "--observe-only", &value, error) || !SetMode(ControllerCliOptions::Mode::OBSERVE, value, options, error)) return false; }
    else if (arg == "--check-config") { if (!ValueAt(arguments, &i, "--check-config", &value, error) || !SetMode(ControllerCliOptions::Mode::CHECK, value, options, error)) return false; }
    else if (arg == "--list-policies") { if (!SetMode(ControllerCliOptions::Mode::LIST, "", options, error)) return false; }
    else if (arg == "--config") { if (!ValueAt(arguments, &i, "--config", &value, error) || !SetConfig(value, options, error)) return false; }
    else if (arg == "--launch-mode") {
      if (!ValueAt(arguments, &i, "--launch-mode", &value, error)) return false;
      ControllerCliOptions::Mode requested;
      if (value == "hardware") requested = ControllerCliOptions::Mode::HARDWARE;
      else if (value == "simulation") requested = ControllerCliOptions::Mode::SIMULATION;
      else { *error = "--launch-mode must be hardware or simulation"; return false; }
      if (options->launch_mode != ControllerCliOptions::Mode::NONE && options->launch_mode != requested) {
        *error = "conflicting repeated --launch-mode";
        return false;
      }
      options->launch_mode = requested;
    }
    else if (arg == "--tracking-policy") { if (!ValueAt(arguments, &i, "--tracking-policy", &value, error) || !SetOnce(&options->tracking_policy, value, "--tracking-policy", error)) return false; }
    else if (arg == "--policy-dir") { if (!ValueAt(arguments, &i, "--policy-dir", &value, error) || !SetOnce(&options->policy_dir, value, "--policy-dir", error)) return false; }
    else if (arg == "--control-input") { if (!ValueAt(arguments, &i, "--control-input", &value, error) || !SetOnce(&options->control_input, value, "--control-input", error)) return false; }
    else if (arg == "--json") options->json = true;
    else if (arg == "--require-command-ready") options->require_command_ready = true;
    else { *error = "unknown or malformed option: " + arg; return false; }
  }
  if (options->mode == ControllerCliOptions::Mode::NONE && options->config.empty()) { *error = "no mode selected: pass --hardware/--simulation/--observe-only, or --config for a configuration that declares launch_mode"; return false; }
  const bool offline = options->mode == ControllerCliOptions::Mode::CHECK || options->mode == ControllerCliOptions::Mode::LIST;
  if (offline && options->has_ros_args) { *error = "offline commands do not accept ROS arguments"; return false; }
  if (options->launch_mode != ControllerCliOptions::Mode::NONE && options->mode != ControllerCliOptions::Mode::CHECK) {
    *error = "--launch-mode is only valid with --check-config";
    return false;
  }
  if (options->mode == ControllerCliOptions::Mode::LIST && options->policy_dir.empty() && options->config.empty()) { *error = "--list-policies requires --policy-dir or --config (the binary will not guess an install layout)"; return false; }
  if (options->mode == ControllerCliOptions::Mode::LIST && (!options->tracking_policy.empty() || options->require_command_ready)) { *error = "--list-policies conflicts with selection/readiness options"; return false; }
  if (options->mode == ControllerCliOptions::Mode::OBSERVE && options->require_command_ready) { *error = "--require-command-ready conflicts with --observe-only"; return false; }
  return true;
}
