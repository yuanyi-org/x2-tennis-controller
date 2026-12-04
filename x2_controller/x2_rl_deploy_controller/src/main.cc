#include <rclcpp/rclcpp.hpp>

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <cstdlib>

#include "x2_rl_deploy_controller/controller_cli.h"
#include "x2_rl_deploy_controller/diffusion_controller_lane.h"
#include "x2_rl_deploy_controller/hardware_config.h"
#include "x2_rl_deploy_controller/hardware_runtime.h"
#include "x2_rl_deploy_controller/json_util.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"
#include "x2_rl_deploy_controller/runtime_policy_logic.h"

namespace
{
void PrintUsage()
{
  std::fprintf(stderr,
    "Usage:\n"
    "  x2_rl_deploy_controller --hardware <config.yaml> [--tracking-policy NAME] [--policy-dir DIR] [--ros-args ...]\n"
    "  x2_rl_deploy_controller --simulation <config.yaml> [--tracking-policy NAME] [--policy-dir DIR] [--ros-args ...]\n"
    "  x2_rl_deploy_controller --observe-only <config.yaml> [--tracking-policy NAME] [--policy-dir DIR] [--ros-args ...]\n"
    "  x2_rl_deploy_controller --check-config <config.yaml> [--tracking-policy NAME] [--policy-dir DIR] [--launch-mode hardware|simulation] [--json]\n"
    "  x2_rl_deploy_controller --list-policies [--policy-dir DIR | --config CONFIG] [--json]\n"
    "Options are parsed before dispatch. --list-policies and --check-config create no ROS/DDS objects.\n");
}

void PrintJsonError(const std::string &message)
{
  std::fprintf(stdout, "{\"ok\":false,\"error\":%s}\n", JsonQuote(message).c_str());
}

/// Action width of a checked policy: a VAE bundle declares it in the contract, every other
/// family carries it in the ONNX metadata, where a named action order can make it narrower than
/// the joint count (the 112-wide tennis export drives 29 of 31 joints).
size_t LoadedPolicyActionWidth(const LoadedPolicy &loaded){
  return loaded.spec.family == PolicyFamily::VAE_TRACKING ? loaded.vae.contract.action_dim
                                                          : static_cast<size_t>(PolicyActionWidth(loaded.metadata));
}

int RunList(const ControllerCliOptions &options)
{
  std::string store = options.policy_dir;
  std::string error;
  if (!options.config.empty()) {
    HardwareConfigLoad config_load;
    if (!LoadHardwareConfigBase(options.config, &config_load)) {
      const std::string detail = config_load.errors.empty() ? "config parse failed" : config_load.errors.front();
      if (options.json) PrintJsonError(detail); else std::fprintf(stdout, "error: %s\n", detail.c_str());
      return 1;
    }
    if (!ResolvePolicyStoreDirectory(config_load.config, options.policy_dir, &store, &error)) {
      if (options.json) PrintJsonError(error); else std::fprintf(stdout, "error: %s\n", error.c_str());
      return 1;
    }
  }
  std::vector<PolicyCatalogEntry> entries;
  if (!ListPolicyCatalog(store, &entries, &error)) {
    if (options.json) PrintJsonError(error); else std::fprintf(stdout, "error: %s\n", error.c_str());
    return 1;
  }
  if (options.json) {
    std::fprintf(stdout, "{\"ok\":true,\"store\":%s,\"validation\":\"filename-sidecar-availability-only\",\"policies\":[", JsonQuote(store).c_str());
    for (size_t i = 0; i < entries.size(); ++i) {
      const auto &entry = entries[i];
      const std::string members_json = entry.family == PolicyFamily::VAE_TRACKING
          ? ",\"vae_members\":" + std::to_string(entry.vae_members)
          : "";
      std::fprintf(stdout, "%s{\"name\":%s,\"family\":%s%s,\"valid\":%s,\"diagnostic\":%s}",
                   i ? "," : "", JsonQuote(entry.name).c_str(), JsonQuote(PolicyFamilyName(entry.family)).c_str(), members_json.c_str(),
                   entry.valid ? "true" : "false", JsonQuote(entry.diagnostic).c_str());
    }
    std::fprintf(stdout, "]}\n");
  } else {
    std::fprintf(stdout, "list validation: filename/sidecar availability only; use --check-config to load ONNX contracts\n");
    for (const auto &entry : entries) std::fprintf(stdout, "%s\t%s%s%s\n", entry.name.c_str(),
      entry.valid ? "valid" : "invalid", entry.diagnostic.empty() ? "" : ": ", entry.diagnostic.c_str());
  }
  return 0;
}

/// The single mode-eligibility predicate shared by the runtime entry and the publisher-free
/// `--check-config --launch-mode` preflight.  An empty return accepts the requested launch mode;
/// otherwise the string is the refusal reason.  Both call sites must stay on this one spelling so
/// the wrapper's preflight can never accept a mode the runtime would then refuse.
///
/// The D5 family adds its own rule: the measured-state declaration must agree with the launch
/// mode.  A `sim.diffusion` snapshot alone is still refused in `--hardware` mode (a simulation
/// state source can never authorise a hardware launch), and a `hardware.root_state` declaration
/// alone is refused in `--simulation` mode.
std::string LaunchModeRefusal(ControllerCliOptions::Mode mode, const PreparedLaunch &prepared)
{
  if (PreparedLaunchSelectsDiffusion(&prepared)) {
    const HardwareConfig &config = prepared.config_load.config;
    const DiffusionStateSource source = ClassifyDiffusionStateSource(
        config.sim.configured && config.sim.diffusion.configured &&
            !config.sim.diffusion.snapshot_path.empty(),
        config.root_state.configured);
    if (mode == ControllerCliOptions::Mode::HARDWARE) {
      const std::string reason = DiffusionLaunchModeRefusal(0, source, config.sim.measured_state_estimator);
      if (!reason.empty()) return reason;
    }
    if (mode == ControllerCliOptions::Mode::SIMULATION) {
      const std::string reason = DiffusionLaunchModeRefusal(1, source, config.sim.measured_state_estimator);
      if (!reason.empty()) return reason;
    }
  }
  if (mode == ControllerCliOptions::Mode::SIMULATION && !prepared.config_load.config.sim.configured) {
    return "--simulation requires an explicitly simulation-configured launch (config has no sim: block)";
  }
  return std::string();
}

int RunConfigCheck(const ControllerCliOptions &options)
{
  // --check-config runs the identical shared preparation path as --hardware/--observe-only:
  // resolve selection, read/hash/load/validate every required model, compile plans, run the
  // bounded probe, and evaluate command readiness. The only difference is that check reports
  // instead of constructing a node.
  PreparedLaunch prepared;
  std::string error;
  if (!PrepareControllerLaunch(options.config, options.tracking_policy, options.policy_dir, &prepared, &error)) {
    if (options.json) PrintJsonError(error); else std::fprintf(stdout, "error: %s\n", error.c_str());
    return 1;
  }
  std::vector<const LoadedPolicy *> loaded;
  loaded.push_back(prepared.standing.get());
  if (prepared.standing_override) loaded.push_back(prepared.standing_override.get());
  if (prepared.tracking) loaded.push_back(prepared.tracking.get());
  if (prepared.vendor) loaded.push_back(prepared.vendor.get());
  // A selected VAE bundle is a checked policy too: --check-config --json must report both graph
  // contracts, the bundle hashes and the resolved frames, not just the standing policy.
  if (prepared.vae) loaded.push_back(prepared.vae.get());
  // The selected D5 bundle keeps its own family payload slot: a flow bundle is reported from
  // the flow slot and a diffusion bundle from the diffusion slot.
  if (prepared.diffusion) loaded.push_back(prepared.diffusion.get());
  if (prepared.flow) loaded.push_back(prepared.flow.get());
  if (prepared.joint_pose) loaded.push_back(prepared.joint_pose.get());

  const bool command_ready = prepared.command_ready;
  const std::vector<std::string> &gate = prepared.command_reasons;
  // Publisher-free mode eligibility.  An explicit --launch-mode decides it; otherwise the mode the
  // configuration declares for itself is checked, so `--check-config <config.yaml>` alone verifies
  // eligibility for the mode that config is for.  A file that declares no mode keeps the legacy
  // output: no launch mode is reported at all.
  const ControllerCliOptions::Mode check_mode =
      options.launch_mode != ControllerCliOptions::Mode::NONE
          ? options.launch_mode
          : (prepared.config_load.config.launch_mode == "simulation"
                 ? ControllerCliOptions::Mode::SIMULATION
                 : (prepared.config_load.config.launch_mode == "hardware"
                        ? ControllerCliOptions::Mode::HARDWARE
                        : ControllerCliOptions::Mode::NONE));
  const std::string launch_refusal = check_mode == ControllerCliOptions::Mode::NONE
      ? std::string() : LaunchModeRefusal(check_mode, prepared);
  const bool launch_eligible = launch_refusal.empty();
  const char *const launch_mode_name = check_mode == ControllerCliOptions::Mode::SIMULATION
      ? "simulation" : "hardware";
  if (options.json) {
    std::fprintf(stdout, "{\"ok\":true,\"command_mode\":%s,\"policies\":[", JsonQuote(command_ready ? "allowed" : "blocked").c_str());
    for (size_t i = 0; i < loaded.size(); ++i) std::fprintf(stdout, "%s%s", i ? "," : "", LoadedPolicyJson(*loaded[i]).c_str());
    std::fprintf(stdout, "],\"command_reasons\":[");
    for (size_t i = 0; i < gate.size(); ++i) std::fprintf(stdout, "%s%s", i ? "," : "", JsonQuote(gate[i]).c_str());
    std::fprintf(stdout, "]");
    if (check_mode != ControllerCliOptions::Mode::NONE) {
      std::fprintf(stdout, ",\"launch_mode\":%s,\"launch_eligible\":%s",
                   JsonQuote(launch_mode_name).c_str(), launch_eligible ? "true" : "false");
      if (!launch_eligible) std::fprintf(stdout, ",\"launch_refusal\":%s", JsonQuote(launch_refusal).c_str());
    }
    std::fprintf(stdout, "}\n");
  } else {
    for (const auto *item : loaded) std::fprintf(stdout,
      "policy: %s\n  adapter: %s\n  model: %s\n  sha256: %s\n  obs: %d actions: %zu\n  RL gain multiplier: %.6g (%s)\n",
      item->spec.name.c_str(), PolicyFamilyName(item->spec.family), item->spec.model_path.c_str(), item->spec.model_sha256.c_str(),
      LoadedPolicyObservationWidth(*item), LoadedPolicyActionWidth(*item), item->spec.effective_gain_multiplier, item->spec.gain_source.c_str());
    const auto &joint_default = prepared.config_load.config.joint_default;
    if (joint_default.pose_source == "config") {
      std::fprintf(stdout, "joint_default pose: config (%zu joints)\n", joint_default.pose.size());
    } else {
      std::fprintf(stdout, "joint_default pose: %s\n", joint_default.pose_source.c_str());
    }
    // A locked joint changes the observation and removes a position loop, so a preflight states
    // it.  Nothing is printed when the key is absent, keeping an unlocked config's output as it was.
    const auto &joint_lock = prepared.config_load.config.joint_lock;
    if (!joint_lock.angle.empty()) {
      std::fprintf(stdout, "joint lock: %zu joint(s) read a fixed angle, commanded damping only",
                   joint_lock.angle.size());
      for (const auto &[name, angle] : joint_lock.angle) {
        std::fprintf(stdout, " [%s=%.4f]", name.c_str(), angle);
      }
      std::fprintf(stdout, "\n");
    }
    // The tennis target slew limit is a safety property, so a launch states whether it is on and
    // how many joints it exempts: a silently disabled limit would look identical to a working one.
    const auto &rate_limit = prepared.config_load.config.safety.tennis_joint_rate_limit;
    if (rate_limit.max_rad_s > 0.0) {
      std::fprintf(stdout, "tennis joint rate limit: %.3g rad/s (%zu exempt)\n", rate_limit.max_rad_s,
                   rate_limit.exempt_joints.size());
    }
    // The warning-only mocap frame self-check changes no command, so it is stated once at load:
    // an operator must be able to see whether it is on, with which limits, and in which lane.
    // Printed only for a motion-capture launch, so a stereo or no-ball config is byte-identical.
    if (prepared.config_load.config.ball_observation.source ==
        HardwareConfig::BallSourceKind::kMocap) {
      const auto &frame_check = prepared.config_load.config.ball_observation.mocap.frame_check;
      std::fprintf(stdout, "mocap frame check: %s, %.1f deg normal, %.1f mm offset, %.1f s on 'c', %s lane\n",
                   frame_check.enabled ? "enabled" : "disabled",
                   static_cast<double>(frame_check.max_normal_deg),
                   static_cast<double>(frame_check.max_offset_mm),
                   static_cast<double>(frame_check.measure_duration_s),
                   PolicyFamilyLabel(PolicyFamilyId::STANDING));
    }
    std::fprintf(stdout, "config check: PASS\ncommand readiness: %s\n", command_ready ? "allowed" : "blocked");
    // A blocked readiness with no stated reason is a dead end for the operator: --check-config is
    // the only place a launch refusal can be read before the robot is involved.
    for (const auto &reason : gate) std::fprintf(stdout, "  refused: %s\n", reason.c_str());
    if (check_mode != ControllerCliOptions::Mode::NONE) {
      const std::string state = launch_eligible ? "eligible" : "refused: " + launch_refusal;
      std::fprintf(stdout, "launch mode %s: %s\n", launch_mode_name, state.c_str());
    }
  }
  if (!launch_eligible) return 4;
  return options.require_command_ready && !command_ready ? 3 : 0;
}

}  // namespace

int main(int argc, char *argv[])
{
  std::vector<std::string> arguments;
  for (int i = 1; i < argc; ++i) arguments.emplace_back(argv[i]);
  ControllerCliOptions options;
  std::string error;
  if (!ParseControllerCliOptions(arguments, &options, &error)) {
    PrintUsage();
    if (options.json) PrintJsonError(error); else std::fprintf(stderr, "error: %s\n", error.c_str());
    return 2;
  }
  if (options.mode == ControllerCliOptions::Mode::LIST) return RunList(options);
  if (options.mode == ControllerCliOptions::Mode::CHECK) return RunConfigCheck(options);
  // The launch mode comes from the configuration when the command line does not name one, so a run
  // is ONE config file plus a policy name.  The file is read here before dispatch; a read failure is
  // reported by the real load path below with its exact message.  A mode flag and a declared
  // launch_mode must agree, so one configuration can never run in a mode it does not describe.
  if (!options.config.empty()) {
    HardwareConfigLoad mode_load;
    if (LoadHardwareConfigBase(options.config, &mode_load)) {
      // The debug writers are a parameter of the run, like the launch mode: when the file names
      // `debug`, it decides, and the controller sets the same switch the environment would.  A file
      // that does not name it leaves the environment untouched, so an old config behaves as before.
      if (mode_load.config.debug_declared) {
        ::setenv("X2_DEBUG", mode_load.config.debug ? "1" : "0", 1);
      }
      const std::string &declared = mode_load.config.launch_mode;
      if (options.mode == ControllerCliOptions::Mode::NONE) {
        if (declared.empty()) {
          std::fprintf(stderr,
                       "error: no launch mode: declare launch_mode (hardware|simulation) in %s, or "
                       "pass --hardware / --simulation / --observe-only\n",
                       options.config.c_str());
          return 2;
        }
        options.mode = declared == "simulation" ? ControllerCliOptions::Mode::SIMULATION
                                                 : ControllerCliOptions::Mode::HARDWARE;
      } else if (!declared.empty()) {
        if (options.mode == ControllerCliOptions::Mode::OBSERVE && declared == "simulation") {
          std::fprintf(stderr,
                       "error: an observe-only run needs a hardware configuration, but %s declares "
                       "launch_mode: simulation\n",
                       options.config.c_str());
          return 2;
        }
        const char *const requested =
            options.mode == ControllerCliOptions::Mode::SIMULATION
                ? "simulation"
                : (options.mode == ControllerCliOptions::Mode::OBSERVE
                       ? "hardware"
                       : (options.mode == ControllerCliOptions::Mode::HARDWARE ? "hardware" : ""));
        if (requested[0] != '\0' && declared != requested) {
          std::fprintf(stderr,
                       "error: launch mode conflict: the command line asks for %s but %s declares "
                       "launch_mode: %s\n",
                       requested, options.config.c_str(), declared.c_str());
          return 2;
        }
      }
    }
  }
  if (options.control_input != "keyboard" && options.control_input != "ps5") {
    std::fprintf(stderr, "unknown --control-input '%s' (ps5|keyboard)\n", options.control_input.c_str());
    return 2;
  }
  // Shared ROS-free preparation: resolve/load/check every required asset and command
  // readiness before rclcpp::init and before any node/IO/threads. --hardware and
  // --observe-only run the identical PrepareControllerLaunch validation as --check-config,
  // then hand the checked payload to the node so it never reopens a possibly-different asset.
  PreparedLaunch prepared;
  std::string prepare_error;
  if (!PrepareControllerLaunch(options.config, options.tracking_policy, options.policy_dir, &prepared, &prepare_error)) {
    std::fprintf(stderr, "startup refused: %s\n", prepare_error.c_str());
    return 1;
  }
  // Mode eligibility is refused HERE, before rclcpp::init and before any node/thread/publisher
  // is constructed, through the same LaunchModeRefusal predicate the publisher-free
  // --check-config --launch-mode preflight runs.  HARDWARE refuses the simulation-only
  // diffusion_tracking family even when the configuration carries a valid sim.diffusion block;
  // SIMULATION refuses a launch that is not explicitly simulation-configured (no `sim:` block).
  // --check-config stays publisher-free and --observe-only is unaffected.
  const std::string launch_refusal = LaunchModeRefusal(options.mode, prepared);
  if (!launch_refusal.empty()) {
    std::fprintf(stderr, "startup refused: %s\n", launch_refusal.c_str());
    return 1;
  }
  // Original argv is handed unchanged to rclcpp, including the ROS block parsed above.
  // Keep ROS's SIGINT/SIGTERM handlers. They defer shutdown to a normal thread;
  // calling rclcpp::shutdown() from our own asynchronous handler deadlocks uninstall.
  rclcpp::init(argc, argv);
  std::shared_ptr<HardwareRuntime> node;
  try {
    node = std::make_shared<HardwareRuntime>("x2_hardware_runtime", options.config,
      options.mode == ControllerCliOptions::Mode::OBSERVE, options.control_input, options.tracking_policy,
      options.policy_dir, &prepared);
    node->QueryAndRecordSystemState();
    node->Spin();
    node->Shutdown();
    node.reset();
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception &e) {
    RCLCPP_ERROR(rclcpp::get_logger("main"), "controller failed: %s", e.what());
    if (node) {
      node->Shutdown();
      node.reset();
    }
    rclcpp::shutdown();
    return 1;
  }
}
