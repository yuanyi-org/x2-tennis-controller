// HardwareRuntime: construction (`ConstructRuntime`), the 500 Hz control loop, the 50 Hz
// inference loop, the policy-manager command path and the latch.  The ROS IO edge
// (`CreateSubscriptions`, `CreatePublishers`) lives in `hardware_io.cc`.
//
// This is a partial-class split: every hardware_*.cc file in this package defines members of
// the one class declared in hardware_runtime.h.  The file-local helpers the members use live in
// detail/hardware_runtime_internal.h.

#include "x2_rl_deploy_controller/hardware_runtime.h"
#include "x2_rl_deploy_controller/anchor_contract.h"
#include "x2_rl_deploy_controller/ball_source_factory.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"
#include "x2_rl_deploy_controller/ort_value_guard.h"
#include "x2_rl_deploy_controller/runtime_policy_logic.h"
#include "x2_rl_deploy_controller/ort_policy_engine.h"
#include "x2_rl_deploy_controller/x2_kinematics.h"
#include "x2_rl_deploy_controller/frame_timing.h"
#include "x2_rl_deploy_controller/diffusion_velocity_guidance.h"
#include "x2_rl_deploy_controller/detail/hardware_runtime_internal.h"

#include <onnxruntime_cxx_api.h>

#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <sstream>
#include <thread>

// The receive diagnostics live in their own namespace; this translation unit names them
// directly.  These using-declarations are file-local.
using x2_rl_deploy_controller::CallbackTicket;
using x2_rl_deploy_controller::ReceiveDebug;
using x2_rl_deploy_controller::ReceiveCallbackProbe;
using x2_rl_deploy_controller::ReceiveSnapshot;
using x2_rl_deploy_controller::ReceiveTopic;
using x2_rl_deploy_controller::ReceiveTopicName;
using x2_rl_deploy_controller::SourceStampState;
using x2_rl_deploy_controller::TopicDiagnostics;
using x2_rl_deploy_controller::kReceiveTopicCount;

// The file-local helpers of the partial-class split live in one detail header; this
// translation unit names the ones it uses.
using x2::detail::kMetadataJointCount;
using x2::detail::kReceiveDiagPeriodUs;
using x2::detail::TiltFromQuat;
using x2::detail::SteadyUs;
using x2::detail::JointDefaultPoseMatches;

long long HardwareRuntime::NowUs() { return SteadyUs(); }

long long HardwareRuntime::UsOfStamp(int32_t sec, uint32_t nsec)
{
  return static_cast<long long>(sec) * 1000000LL + static_cast<long long>(nsec) / 1000LL;
}

HardwareRuntime::HardwareRuntime(const std::string &node_name, const std::string &config_path, bool observe_only,
                                 const std::string &control_input, const std::string &tracking_policy,
                                 const std::string &policy_dir, PreparedLaunch *prepared)
    : Node(node_name), observe_only_(observe_only), control_input_(control_input)
{
  start_mono_us_ = NowUs();
  mode_ = observe_only_ ? Mode::OBSERVE_ONLY : Mode::DAMPING;

  named_policy_mode_ = !tracking_policy.empty();
  selected_policy_name_ = tracking_policy;
  selected_policy_dir_ = policy_dir;

  // Single check/run preparation path: when main hands over an already-validated
  // PrepareControllerLaunch payload, the node adopts its config, resolved spec, checked
  // sessions, and shared command-readiness result. It never re-resolves or reopens the
  // models, so --check-config and --hardware run identical validation on identical bytes.
  if (prepared != nullptr) {
    config_load_ = std::move(prepared->config_load);
    cfg_ = config_load_.config;
    if (named_policy_mode_) {
      selected_policy_spec_ = prepared->selected_policy_spec;
      const ResolvedPolicySpec &selected = selected_policy_spec_;
      // Project the selected spec into the single experimental slot exactly as the resolve
      // path does, so evidence fields, gains, and the motion clock match --check-config.
      if (selected.family == PolicyFamily::TRACKING) {
        cfg_.tracking.path = selected.model_path;
        cfg_.tracking.expect_input = "obs";
        cfg_.tracking.expect_output = "actions";
        cfg_.tracking.gain_multiplier = selected.effective_gain_multiplier;
        cfg_.tracking.motion.start_frame = selected.start_frame;
        cfg_.tracking.motion.frames_per_tick = selected.frames_per_tick;
        cfg_.vendor_tracking.path.clear();
      } else if (selected.family == PolicyFamily::VENDOR_TRACKING) {
        cfg_.vendor_tracking.path = selected.model_path;
        cfg_.vendor_tracking.vendor_config = selected.vendor_config_path;
        cfg_.vendor_tracking.expect_input = "obs";
        cfg_.vendor_tracking.expect_output = "actions";
        cfg_.vendor_tracking.gain_multiplier = selected.effective_gain_multiplier;
        cfg_.vendor_tracking.motion.start_frame = selected.start_frame;
        cfg_.vendor_tracking.motion.frames_per_tick = selected.frames_per_tick;
        cfg_.tracking.path.clear();
      } else {
        // A VAE bundle is loaded from its own resolved payload. Clearing both legacy slots
        // keeps the base config's leftover single-ONNX paths from loading a second policy.
        cfg_.tracking.path.clear();
        cfg_.vendor_tracking.path.clear();
      }
    }
    for (const auto &w : config_load_.warnings) RCLCPP_WARN(this->get_logger(), "config: %s", w.c_str());
    RCLCPP_INFO(this->get_logger(), "hardware config loaded: %s (policy %s)", cfg_.config_path.c_str(),
                cfg_.policy.path.c_str());
    // The command gate uses the same prepared readiness that --check-config reports. This is
    // the shared native-profile + joint-mapping gate, not a divergent runtime-only check.
    if (!observe_only_ && !prepared->command_ready) {
      for (const auto &r : prepared->command_reasons) RCLCPP_ERROR(this->get_logger(), "command gate: %s", r.c_str());
      throw std::runtime_error("command mode requires the operator acknowledgement (observe-only may run)");
    }
    std::string adopt_error;
    if (!AdoptPreparedPolicies(prepared, &adopt_error)) {
      RCLCPP_ERROR(this->get_logger(), "prepared policy adoption failed: %s", adopt_error.c_str());
      throw std::runtime_error("prepared policy adoption failed: " + adopt_error);
    }
    ConstructRuntime();
    return;
  }
  if (named_policy_mode_) {
    // Named policy selection intentionally parses the base config without touching obsolete
    // legacy experiment paths.  The selected sidecar/spec is then projected into the existing
    // single experimental slot, preserving all standing/JD/safety settings.
    if (!LoadHardwareConfigBase(config_path, &config_load_)) {
      for (const auto &e : config_load_.errors) RCLCPP_ERROR(this->get_logger(), "config: %s", e.c_str());
      throw std::runtime_error("hardware config failed validation: " + config_path);
    }
    cfg_ = config_load_.config;
    ResolvedPolicySpec selected;
    std::string select_error;
    if (!ResolveNamedPolicy(cfg_, tracking_policy, policy_dir, &selected, &select_error)) {
      throw std::runtime_error("named tracking policy failed resolution: " + select_error);
    }
    selected_policy_spec_ = selected;
    if (selected.family == PolicyFamily::TRACKING) {
      cfg_.tracking.path = selected.model_path;
      cfg_.tracking.expect_input = "obs";
      cfg_.tracking.expect_output = "actions";
      cfg_.tracking.gain_multiplier = selected.effective_gain_multiplier;
      cfg_.tracking.motion.start_frame = selected.start_frame;
      cfg_.tracking.motion.frames_per_tick = selected.frames_per_tick;
      cfg_.vendor_tracking.path.clear();
    } else if (selected.family == PolicyFamily::VENDOR_TRACKING) {
      cfg_.vendor_tracking.path = selected.model_path;
      cfg_.vendor_tracking.vendor_config = selected.vendor_config_path;
      cfg_.vendor_tracking.expect_input = "obs";
      cfg_.vendor_tracking.expect_output = "actions";
      cfg_.vendor_tracking.gain_multiplier = selected.effective_gain_multiplier;
      cfg_.vendor_tracking.motion.start_frame = selected.start_frame;
      cfg_.vendor_tracking.motion.frames_per_tick = selected.frames_per_tick;
      cfg_.tracking.path.clear();
    } else {
      cfg_.tracking.path.clear();
      cfg_.vendor_tracking.path.clear();
    }
  } else if (!LoadHardwareConfig(config_path, &config_load_)) {
    for (const auto &e : config_load_.errors) RCLCPP_ERROR(this->get_logger(), "config: %s", e.c_str());
    throw std::runtime_error("hardware config failed validation: " + config_path);
  } else {
    cfg_ = config_load_.config;
  }
  for (const auto &w : config_load_.warnings) RCLCPP_WARN(this->get_logger(), "config: %s", w.c_str());
  RCLCPP_INFO(this->get_logger(), "hardware config loaded: %s (policy %s)", cfg_.config_path.c_str(),
              cfg_.policy.path.c_str());

  if (!observe_only_) {
    std::vector<std::string> gate_errors;
    if (!HardwareConfigAllowsCommand(cfg_, &gate_errors)) {
      for (const auto &e : gate_errors) RCLCPP_ERROR(this->get_logger(), "command gate: %s", e.c_str());
      throw std::runtime_error("command mode requires the operator acknowledgement (observe-only may run)");
    }
  }

  // --- policy ------------------------------------------------------------------------
  if (!LoadPolicy()) {
    throw std::runtime_error("policy failed to load or validate");
  }
  if (!cfg_.tracking.path.empty()) {
    if (!LoadTrackingPolicy()) {
      throw std::runtime_error("tracking_policy failed to load or validate");
    }
    tracking_configured_ = true;
  }
  if (!cfg_.vendor_tracking.path.empty()) {
    if (!LoadVendorTrackingPolicy()) {
      throw std::runtime_error("vendor_tracking_policy failed to load or validate");
    }
    vendor_tracking_configured_ = true;
  }
  if (selected_policy_spec_.family == PolicyFamily::VAE_TRACKING) {
    // The named VAE bundle replaces both single-ONNX slots: a legacy tracking_policy block in
    // the base config must never be loaded (and could not be, after the clear above).
    if (!LoadVaePolicy()) throw std::runtime_error("VAE tracking policy failed to load or validate");
    vae_configured_ = true;
  }

  ConstructRuntime();
}

void HardwareRuntime::ConstructRuntime()
{
  BuildJointTables();

  // --- measured native profile (Stage A) ---------------------------------------------
  LoadNativeProfileIfNeeded();
  // --- pipeline / safety -------------------------------------------------------------
  params_     = BuildPipelineParams(metadata_joints_);
  if (tracking_configured_) {
    tracking_pipeline_params_ = BuildPipelineParams(tracking_metadata_.joint_names);
  }
  if (vendor_tracking_configured_) {
    vendor_tracking_pipeline_params_ = BuildPipelineParams(vendor_tracking_metadata_.joint_names);
  }
  if (vae_configured_) {
    vae_pipeline_params_ = BuildPipelineParams(vae_metadata_.joint_names);
  }
  if (diffusion_configured_) {
    diffusion_pipeline_params_ = BuildPipelineParams(diffusion_metadata_.joint_names);
  }
  if (joint_pose_configured_) {
    // The pipeline parameters depend on the robot model and the native profile, which are built
    // above; a bundle's own params must not be built before those tables exist.
    joint_pose_pipeline_params_ = BuildPipelineParams(joint_pose_metadata_.joint_names);
  }
  pipeline_.Init(metadata_, params_, &safety_);

  // The standing observation width comes from the loaded export's own observation_names, and
  // LoadPolicy() has already refused every layout the adapter cannot assemble, so this is 102 for
  // the standing export, 105 when the tennis export appends `ball_pos`, and 112 when it appends the
  // `ball_hist_pelvis` history (whose 29-name action order makes the action term 29 wide).
  const int standing_obs_width = VelocityObservationWidth(metadata_);

  // Evidence obs width is fixed for the whole run: a run may engage both policies, and the
  // tracking observation is 164 vs 102/105/112 for standing. Padding keeps the CSV schema stable.
  max_obs_size_ = std::max<long long>(standing_obs_width,
                                      tracking_configured_ ? tracking_adapter_.observation_size() : 0);
  if (vendor_tracking_configured_) {
    max_obs_size_ = std::max<long long>(max_obs_size_, VendorTrackingAdapter::ObsSize(
                                                            static_cast<int>(vendor_tracking_metadata_.joint_names.size())));
  }
  if (vae_configured_) {
    max_obs_size_ = std::max<long long>(max_obs_size_, vae_bundle_.contract.conditioning_dim);
  }
  if (diffusion_configured_) {
    max_obs_size_ = std::max<long long>(max_obs_size_, diffusion_metadata_.joint_names.size());
  }
  if (joint_pose_configured_) {
    max_obs_size_ = std::max<long long>(max_obs_size_, joint_pose_payload_.contract.observation_dim);
  }

  SafetySupervisor::Thresholds thresholds;
  thresholds.sensor_timeout_ms = cfg_.safety.sensor_timeout_ms;
  thresholds.non_critical_sensor_timeout_ms = cfg_.safety.non_critical_sensor_timeout_ms;
  thresholds.action_timeout_ms = cfg_.safety.action_timeout_ms;
  thresholds.loop_gap_latch_ms = cfg_.safety.loop_gap_latch_ms;
  thresholds.joy_timeout_ms    = cfg_.safety.joy_timeout_ms;
  thresholds.non_critical_groups = cfg_.safety.non_critical_sensor_groups;
  thresholds.unmonitored_groups  = cfg_.safety.unmonitored_sensor_groups;
  thresholds.tilt_limit_deg     = cfg_.safety.tilt_limit_deg;
  thresholds.tilt_sustain_ms    = cfg_.safety.tilt_sustain_ms;
  safety_.SetThresholds(thresholds);

  // Pre-register every sensor group the subscriptions will mark, BEFORE the subscription and
  // control threads start.  A registered group starts unarmed with no timestamp, exactly like
  // a source that has never been seen, so registration can never arm a group or time one out.
  // `group_order_` is the same list CreateSubscriptions iterates, and the requirement-scoped
  // chest IMU stays unarmed until ChestImuCallback actually marks it, so a robot that never
  // publishes a topic is not latched by it.
  {
    std::vector<std::string> sensor_groups = group_order_;
    sensor_groups.emplace_back("torso_imu");
    sensor_groups.emplace_back("chest_imu");
    safety_.RegisterSensors(sensor_groups);
  }

  // The previous-action history is the raw action, `PolicyActionWidth` values wide; the adapter
  // refuses an observation whose history is the wrong width, so it is sized from the export too.
  prev_action_ = Eigen::VectorXf::Zero(PolicyActionWidth(metadata_));
  obs_snapshot_ = Eigen::VectorXf::Zero(standing_obs_width);

  // --- evidence ----------------------------------------------------------------------
  {
    std::string evidence_error;
    if (evidence_.Configure(cfg_.evidence.dir, cfg_.evidence.ring_buffer_s,
                            1.0 / static_cast<double>(cfg_.command.publish_hz), &evidence_error)) {
      RCLCPP_INFO(this->get_logger(), "evidence: %s (ring %.0f s)", cfg_.evidence.dir.c_str(),
                  cfg_.evidence.ring_buffer_s);
    } else {
      // Loud, not silent: without this the run would end with an empty evidence directory.
      RCLCPP_ERROR(this->get_logger(), "evidence logging DISABLED: %s", evidence_error.c_str());
    }
  }
  evidence_.SetManifestField("evidence_schema_version", "2");
  // Metric scope, stated once so a reader cannot mistake the CSV for policy conditioning or for
  // ONNX-only timing: the obs block is the manager-supplied runner input, and inference_ms is
  // the synchronous PolicyManager::Tick wall time.
  evidence_.SetManifestField("evidence_observation_representation", kEvidenceObservationRepresentation);
  evidence_.SetManifestField("evidence_inference_ms_scope", kEvidenceInferenceMsScope);
  evidence_.SetManifestField("evidence_target_scope", kEvidenceTargetScope);
  evidence_.SetManifestField("observe_only", observe_only_ ? "true" : "false");
  evidence_.SetManifestField("control_input", control_input_);
  evidence_.SetManifestField("config_path", cfg_.config_path);
  evidence_.SetManifestField("policy_path", cfg_.policy.path);
  evidence_.SetManifestField("firmware", cfg_.robot.firmware);
  evidence_.SetManifestField("aimdk_version", cfg_.robot.aimdk_version);
  evidence_.SetManifestField("gain_multiplier", std::to_string(cfg_.policy.gain_multiplier));
  evidence_.SetManifestField("damping_provenance", cfg_.damping.provenance);
  evidence_.SetManifestField("damping_source", cfg_.damping.source);
  evidence_.SetManifestField("joint_default_gain_source", cfg_.joint_default.gain_source);
  evidence_.SetManifestField("joint_default_pose_source", cfg_.joint_default.pose_source);
  // A locked joint changes what the policy reads and what the actuator gets, so every run states
  // it.  "none" keeps a config without the key byte-identical to a build without the feature.
  {
    std::string lock_text = "none";
    for (const auto &[name, angle] : cfg_.joint_lock.angle) {
      if (lock_text == "none") lock_text.clear();
      if (!lock_text.empty()) lock_text += ",";
      lock_text += name + "=" + std::to_string(angle);
    }
    evidence_.SetManifestField("joint_lock", lock_text);
    if (!cfg_.joint_lock.angle.empty()) {
      RCLCPP_INFO(this->get_logger(),
                  "joint lock: %zu joint(s) read a fixed angle and are commanded in damping only "
                  "(stiffness 0): %s", cfg_.joint_lock.angle.size(), lock_text.c_str());
    }
  }
  // The actuator torque ceiling changes what the actuator is given, so every run states it: the
  // nominal ratings are the robot model's, the file carries ratios only, and the resolved N.m
  // range says what the projection can deliver.  "none" for the overrides keeps a config without
  // the block byte-identical to a build without the feature.
  {
    evidence_.SetManifestField("torque_limit_source", "robot_model");
    evidence_.SetManifestField("torque_limit_default_ratio",
                               std::to_string(cfg_.torque_limit.default_ratio));
    std::string ratios = "none";
    for (const auto &[name, ratio] : cfg_.torque_limit.ratio) {
      if (ratios == "none") ratios.clear();
      if (!ratios.empty()) ratios += ",";
      ratios += name + "=" + std::to_string(ratio);
    }
    evidence_.SetManifestField("torque_limit_ratios", ratios);
    if (!cfg_.torque_limit.limit_nm.empty()) {
      double minimum_nm = cfg_.torque_limit.limit_nm.begin()->second;
      double maximum_nm = minimum_nm;
      for (const auto &[name, limit] : cfg_.torque_limit.limit_nm) {
        minimum_nm = std::min(minimum_nm, limit);
        maximum_nm = std::max(maximum_nm, limit);
      }
      evidence_.SetManifestField("torque_limit_min_nm", std::to_string(minimum_nm));
      evidence_.SetManifestField("torque_limit_max_nm", std::to_string(maximum_nm));
    }
  }
  evidence_.SetManifestField("native_profile_path", cfg_.profile.path);
  if (!standing_policy_contract_json_.empty()) {
    std::string policy_contracts = "[" + standing_policy_contract_json_;
    for (const auto &contract : optional_policy_contract_jsons_) policy_contracts += "," + contract;
    policy_contracts += "]";
    evidence_.SetManifestJsonField("policy_contracts", policy_contracts);
  }
  if (named_policy_mode_) {
    evidence_.SetManifestField("selected_policy_name", selected_policy_spec_.name);
    evidence_.SetManifestField("selected_policy_family", PolicyFamilyName(selected_policy_spec_.family));
    evidence_.SetManifestField("selected_policy_mode", "named");
    evidence_.SetManifestField("selected_policy_model_sha256", selected_policy_spec_.model_sha256);
    evidence_.SetManifestField("selected_policy_sidecar_sha256", selected_policy_spec_.sidecar_sha256);
    evidence_.SetManifestField("selected_policy_gain_source", selected_policy_spec_.gain_source);
    evidence_.SetManifestField("selected_policy_effective_gain", std::to_string(selected_policy_spec_.effective_gain_multiplier));
  }
  if (tracking_configured_) {
    evidence_.SetManifestField("tracking_policy_path", cfg_.tracking.path);
    evidence_.SetManifestField("tracking_gain_multiplier", std::to_string(cfg_.tracking.gain_multiplier));
    evidence_.SetManifestField("tracking_start_frame", std::to_string(cfg_.tracking.motion.start_frame));
    evidence_.SetManifestField("tracking_frames_per_tick", std::to_string(cfg_.tracking.motion.frames_per_tick));
  }
  if (vendor_tracking_configured_) {
    evidence_.SetManifestField("vendor_tracking_policy_path", cfg_.vendor_tracking.path);
    evidence_.SetManifestField("vendor_tracking_config_path", cfg_.vendor_tracking.vendor_config);
    evidence_.SetManifestField("vendor_tracking_gain_multiplier", std::to_string(cfg_.vendor_tracking.gain_multiplier));
    evidence_.SetManifestField("vendor_tracking_end_frame", std::to_string(vendor_tracking_end_frame_));
  }
  if (vae_configured_) {
    evidence_.SetManifestField("vae_policy_name", vae_policy_name_);
    evidence_.SetManifestField("vae_descriptor_sha256", vae_bundle_.descriptor_sha256);
    evidence_.SetManifestField("vae_encoder_sha256", vae_bundle_.encoder_sha256);
    evidence_.SetManifestField("vae_decoder_sha256", vae_bundle_.decoder_sha256);
    evidence_.SetManifestField("vae_model_id", vae_bundle_.contract.model_id);
    // The member-specific identity (contract id/sha, motion and parity sha, clip length,
    // endpoint and anchor) is published through the same helper every engagement uses, so a
    // committed member can never leave the manifest on the startup member's identity.
    const VaeMemberPayload *initial_member = vae_bundle_.SelectedMember(0);
    if (initial_member != nullptr) PublishVaeMemberManifest(*initial_member);
    evidence_.SetManifestField("vae_gain_source", selected_policy_spec_.gain_source);
    evidence_.SetManifestField("vae_gain_multiplier", std::to_string(selected_policy_spec_.effective_gain_multiplier));
    // The pre-RL JOINT_DEFAULT preparation is shared with the standing lane (pose from the
    // standing joint_default block, gains from the measured native profile). State both
    // sources explicitly and check the pose against the bundle's nominal pose: engagement is
    // refused on a mismatch instead of silently starting from a different posture.
    evidence_.SetManifestField("vae_joint_default_pose_source", cfg_.joint_default.pose_source);
    evidence_.SetManifestField("vae_joint_default_gain_source", cfg_.joint_default.gain_source);
    std::string jd_error;
    if (ValidateVaeJointDefaultCompatibility(&jd_error)) {
      evidence_.SetManifestField("vae_joint_default_compatible", "true");
    } else {
      evidence_.SetManifestField("vae_joint_default_compatible", "false");
      evidence_.SetManifestField("vae_joint_default_detail", jd_error);
      RCLCPP_WARN(this->get_logger(), "[VAE] JOINT_DEFAULT preparation does not match the bundle: %s", jd_error.c_str());
    }
  }
  if (diffusion_configured_) {
    // The closure, decoder and persistent planner worker are all preloaded before any thread
    // starts.  A later a+7 only opens the live snapshot and initializes the owner lifecycle.
    const x2::d5::DiffusionBundleContract &d5_contract = diffusion_payload_.contract;
    evidence_.SetManifestField("diffusion_policy_name", diffusion_policy_name_);
    evidence_.SetManifestField("diffusion_descriptor_sha256", diffusion_policy_model_sha256_);
    evidence_.SetManifestField("diffusion_bootstrap_member", d5_contract.bootstrap_member);
    evidence_.SetManifestField("diffusion_reference_frames",
                               std::to_string(diffusion_payload_.bootstrap_vae.motion.frame_count()));
    evidence_.SetManifestField("diffusion_state_source",
                               diffusion_hardware_state_ ? "hardware_root_state" : "simulator_snapshot");
    evidence_.SetManifestField("diffusion_snapshot_path",
                               diffusion_hardware_state_ ? "none" : cfg_.sim.diffusion.snapshot_path);
    evidence_.SetManifestField("diffusion_segment_id", diffusion_lane_config_.segment_id);
    evidence_.SetManifestField("diffusion_history_init",
                               diffusion_hardware_state_ ? "zero_fill" : cfg_.sim.diffusion.history_init);
    evidence_.SetManifestField("diffusion_zero_fill_history",
                               diffusion_lane_config_.zero_fill_history ? "true" : "false");
    evidence_.SetManifestField("diffusion_history_injection",
                               diffusion_lane_config_.history_injection ? "true" : "false");
    evidence_.SetManifestField("diffusion_history_start_frame",
                               std::to_string(diffusion_lane_config_.history_start_frame));
    evidence_.SetManifestField("diffusion_history_state_source",
                               diffusion_lane_config_.injection_state_from_reference ? "reference"
                                                                                    : "measured");
    evidence_.SetManifestField("diffusion_current_state_source",
                               diffusion_lane_config_.current_state_from_reference ? "reference"
                                                                                   : "measured");
    evidence_.SetManifestField("diffusion_noise_fill_history",
                               diffusion_lane_config_.noise_fill_history ? "true" : "false");
    evidence_.SetManifestField("diffusion_denoise_delay_ms",
                               std::to_string(diffusion_lane_config_.denoise_delay_ms));
    evidence_.SetManifestField("diffusion_phase_selection",
                               diffusion_lane_config_.phase_selection ? "true" : "false");
    evidence_.SetManifestField("diffusion_pose_error_weights",
                               std::to_string(diffusion_lane_config_.pose_error_body_weight) + "/" +
                                   std::to_string(diffusion_lane_config_.pose_error_root_weight) + "/" +
                                   std::to_string(diffusion_lane_config_.pose_error_orientation_weight));
    evidence_.SetManifestField("diffusion_planner_worker", diffusion_lane_config_.planner_worker_executable);
    evidence_.SetManifestField("diffusion_denoiser_execution_provider",
                               diffusion_lane_config_.denoiser_execution_provider.name);
    evidence_.SetManifestField("diffusion_gain_source", selected_policy_spec_.gain_source);
    evidence_.SetManifestField("diffusion_gain_multiplier",
                               std::to_string(selected_policy_spec_.effective_gain_multiplier));
    std::string d5_jd_error;
    if (JointDefaultPoseMatches(metadata_, params_, diffusion_payload_.bootstrap_vae.contract, "D5", &d5_jd_error)) {
      evidence_.SetManifestField("diffusion_joint_default_compatible", "true");
    } else {
      evidence_.SetManifestField("diffusion_joint_default_compatible", "false");
      evidence_.SetManifestField("diffusion_joint_default_detail", d5_jd_error);
      RCLCPP_WARN(this->get_logger(), "[D5] JOINT_DEFAULT preparation does not match the bundle: %s",
                  d5_jd_error.c_str());
    }
  }
  PublishVelocityGuidanceManifest();
  if (diffusion_configured_) {
    std::string preload_error;
    if (!PreloadDiffusionLane(&preload_error)) {
      throw std::runtime_error("D5 startup preload failed: " + preload_error);
    }
    evidence_.SetManifestField("diffusion_startup_preloaded", "true");
  }
  // Recovery configuration (sim-only automatic handover). Must be configured after
  // Recovery configuration:
  //   1. Auto-detect the tracking policy's motion end frame by probing the ONNX model
  //      for the first time_step where the output stops changing (clamp boundary).
  //   2. If sim.recovery.enabled is true, arm recovery automatically at startup.
  //   3. Keyboard 'a'+'6' arms recovery per-engagement (recommended).
  // The probed endpoint is a local: the effective `recovery_end_frame_` below uses it when the
  // probe succeeds and the configured early-frame override otherwise.
  double probed_end_frame = 0.0;
  if (tracking_configured_ && tracking_session_) {
    probed_end_frame = ProbeMotionEndFrame();
    if (probed_end_frame > 0.0) {
      RCLCPP_INFO(this->get_logger(), "[recovery] auto-detected motion end frame: %.0f", probed_end_frame);
    } else {
      RCLCPP_WARN(this->get_logger(), "[recovery] motion end frame probe failed or returned 0 — recovery unavailable");
    }
  }
  // Store detected endpoint; the effective end_frame uses auto-detected value or config override.
  recovery_end_frame_ = probed_end_frame;
  if (tracking_configured_ && cfg_.sim.recovery.early_frame > 0.0) {
    recovery_early_frame_ = cfg_.sim.recovery.early_frame;
  } else {
    recovery_early_frame_ = recovery_end_frame_;
  }
  recovery_blend_s_ = cfg_.sim.recovery.blend_s;
  // Auto-arm if configured (sim.recovery.enabled: true).
  if (cfg_.sim.recovery.enabled && probed_end_frame > 0.0 && tracking_configured_) {
    recovery_configured_ = true;
    const std::string early_note = recovery_early_frame_ != recovery_end_frame_
                                        ? " (early " + std::to_string(recovery_early_frame_) + ")" : "";
    const char* const blend_note = recovery_blend_s_ > 0.0 ? " blend" : " direct";
    RCLCPP_INFO(this->get_logger(), "[recovery] auto-armed: handover at frame %.0f%s%s blend %.2f s",
                recovery_end_frame_, early_note.c_str(), blend_note, recovery_blend_s_);
  }

  // Sim wrapper manifest fields: a harness rehearsal run is recognizable in the evidence
  // long after the fact (the bandhook release is invisible in the joint data).
  sim_configured_ = cfg_.sim.release_harness;
  if (sim_configured_) {
    evidence_.SetManifestField("sim_release_harness", "true");
    evidence_.SetManifestField("sim_settle_s", std::to_string(cfg_.sim.settle_s));
    evidence_.SetManifestField("sim_ctrl_file", cfg_.sim.ctrl_file);
  }
  // The ball's weld is a separate latch, so it is recorded even when the band release is off: a
  // tennis rehearsal can hold the band and still drop the ball, or the other way round.
  if (cfg_.sim.configured) {
    const char* ball_mode = "on_engage";
    if (cfg_.sim.ball_release == HardwareConfig::Sim::BallRelease::KEY) ball_mode = "key";
    else if (cfg_.sim.ball_release == HardwareConfig::Sim::BallRelease::NEVER) ball_mode = "never";
    evidence_.SetManifestField("sim_ball_release", ball_mode);
    if (cfg_.sim.ball_release == HardwareConfig::Sim::BallRelease::KEY) {
      evidence_.SetManifestField("sim_ball_release_key",
                                  std::string(1, cfg_.sim.ball_release_key));
    }
  }
  // The manager and its six configured lane runners are built before any control thread starts.
  // Registration is construction-only; ownership remains standby until an operator request.
  ConfigurePolicyManager();
  // Recovery endpoint manifest (sim-only). The configured and actual end frame may differ
  // when early_frame is used; always log both for offline diagnosis.
  if (cfg_.sim.recovery.enabled) {
    evidence_.SetManifestField("recovery_enabled", "true");
    evidence_.SetManifestField("recovery_probed_end_frame", std::to_string(recovery_end_frame_));
    evidence_.SetManifestField("recovery_early_frame", std::to_string(recovery_early_frame_));
    evidence_.SetManifestField("recovery_blend_s", std::to_string(recovery_blend_s_));
  }
  if (native_profile_.HasDamping()) {
    evidence_.SetManifestField("native_profile_capture", native_profile_.provenance.capture_dir);
    evidence_.SetManifestField("native_profile_bag_sha256", native_profile_.provenance.bag_sha256);
    evidence_.SetManifestField("native_profile_firmware", native_profile_.provenance.firmware);
    evidence_.SetManifestField("native_profile_captured_utc", native_profile_.provenance.captured_utc);
  }
  evidence_.Event("startup", observe_only_ ? "observe_only" : "command_mode");

  // The canonical command trace is explicitly opt-in.  It attaches after ROS-free composition
  // and before the runtime builds a stamped ROS message; the sink itself has no clock fields.
  std::string canonical_trace_error;
  if (!canonical_command_trace_.ConfigureFromEnvironment(&canonical_trace_error)) {
    RCLCPP_ERROR(this->get_logger(), "canonical command trace DISABLED: %s", canonical_trace_error.c_str());
    evidence_.SetManifestField("canonical_command_trace", "disabled");
    evidence_.SetManifestField("canonical_command_trace_detail", canonical_trace_error);
  } else if (canonical_command_trace_.enabled()) {
    const char *const canonical_trace_path = std::getenv(kCanonicalCommandTracePathEnv);
    evidence_.SetManifestField("canonical_command_trace", "enabled");
    evidence_.SetManifestField("canonical_command_trace_path", canonical_trace_path != nullptr ? canonical_trace_path : "");
  } else {
    evidence_.SetManifestField("canonical_command_trace", "disabled");
  }

  if (cfg_.diagnostic_trace.enabled) {
    std::map<std::string, std::string> trace_metadata{
      {"standing_policy_path", cfg_.policy.path},
      {"standing_model_sha256", standing_policy_model_sha256_},
      {"tracking_model_sha256", tracking_policy_model_sha256_},
      {"vendor_model_sha256", vendor_policy_model_sha256_},
      {"vae_encoder_sha256", vae_bundle_.encoder_sha256},
      {"vae_decoder_sha256", vae_bundle_.decoder_sha256},
      {"vae_contract_sha256", vae_bundle_.contract_sha256},
      {"vae_model_id", vae_bundle_.contract.model_id},
      {"standing_policy_contract", standing_policy_contract_json_},
      {"tracking_policy_contract", tracking_policy_contract_json_},
      {"vendor_policy_contract", vendor_policy_contract_json_},
      {"vae_policy_contract", vae_policy_contract_json_},
      {"normalization", "observation is exact float32 adapter output before embedded ONNX normalization"},
      {"schema", "x2_inference_trace_v2"}
    };
    std::string trace_error;
    if (!inference_trace_.Configure(cfg_.diagnostic_trace.directory,
                                    static_cast<size_t>(cfg_.diagnostic_trace.queue_capacity), trace_metadata, &trace_error)) {
      RCLCPP_ERROR(this->get_logger(), "diagnostic inference trace DISABLED: %s", trace_error.c_str());
    } else {
      evidence_.SetManifestField("diagnostic_trace", "enabled");
      evidence_.SetManifestField("diagnostic_trace_directory", cfg_.diagnostic_trace.directory);
    }
  } else {
    evidence_.SetManifestField("diagnostic_trace", "disabled");
  }

  // --- IO ----------------------------------------------------------------------------
  rclcpp::QoS sensor_qos = rclcpp::SensorDataQoS();
  rclcpp::QoS latest_sensor_qos = sensor_qos;
  latest_sensor_qos.keep_last(1);
  CreateSubscriptions(latest_sensor_qos);
  evidence_.SetManifestField("sensor_subscription_depth", "1");
  if (!observe_only_) {
    CreatePublishers(sensor_qos);
  } else {
    // Startup assertion (design section 8.5): observe-only constructs no publishers.
    RCLCPP_INFO(this->get_logger(), "[observe-only] zero command publishers constructed (assertion passed)");
    evidence_.Event("observe_only_assert", "no command publishers constructed");
  }

  // --- measured root state (Stage A/B/C) ----------------------------------------------
  // Only a config that declares hardware.root_state creates the subscription.  The provider
  // validates each sample and refuses with a reason.  A D5 launch whose configuration declares
  // this block reads its complete D5 world state from it (see AdoptDiffusionPolicy); every other
  // launch keeps the Stage-A evidence behaviour and reads no policy state from it.
  if (cfg_.root_state.configured) {
    x2::d5::HardwareRootStateConfig root_state_config;
    root_state_config.configured = true;
    root_state_config.odometry_topic = cfg_.root_state.topic;
    root_state_config.diagnostics_topic = cfg_.root_state.diagnostics_topic;
    root_state_config.max_age_us = static_cast<x2::d5::MonotonicTimeUs>(cfg_.root_state.max_age_ms) * 1000;
    // The readiness expiry of the 1 Hz diagnostics is the operator's declaration, not a hidden
    // provider default: a config that asks for a shorter or longer window gets it.
    root_state_config.max_diagnostics_age_us =
        static_cast<x2::d5::MonotonicTimeUs>(cfg_.root_state.diagnostics_timeout_ms) * 1000;
    root_state_config.require_ready = cfg_.root_state.require_ready;
    root_state_provider_ = std::make_unique<x2::d5::HardwareStateProvider>(this, root_state_config);
    evidence_.SetManifestField("root_state_topic", cfg_.root_state.topic);
    evidence_.SetManifestField("root_state_max_age_ms", std::to_string(cfg_.root_state.max_age_ms));
    evidence_.SetManifestField("root_state_diagnostics_timeout_ms",
                               std::to_string(cfg_.root_state.diagnostics_timeout_ms));
    evidence_.SetManifestField("root_state_require_ready", cfg_.root_state.require_ready ? "true" : "false");
    // The complete measured world-state assembly of the D5 hardware source: the same staleness
    // limit covers the IMU sensor age, the IMU-to-estimator coherence and every measured hinge.
    x2::d5::HardwareWorldStateConfig world_state_config;
    world_state_config.max_age_us =
        static_cast<x2::d5::MonotonicTimeUs>(cfg_.root_state.max_age_ms) * 1000;
    world_state_config.max_imu_skew_us = world_state_config.max_age_us;
    hardware_world_state_.Configure(world_state_config);
    ResetHardwareStateOrigin();
    RCLCPP_INFO(this->get_logger(), "root state: subscribing to %s (max age %d ms, require_ready %s)",
                cfg_.root_state.topic.c_str(), cfg_.root_state.max_age_ms,
                cfg_.root_state.require_ready ? "true" : "false");
  } else {
    evidence_.SetManifestField("root_state_topic", "none");
    evidence_.SetManifestField("root_state_diagnostics_timeout_ms", "none");
  }

  // --- tennis ball estimate (Stage 2a) ------------------------------------------------
  // One factory and one manifest sink.  The block's `source:` selects the implementation - the
  // camera estimator (the default) or the motion-capture relay - and a config that omits the block
  // creates no source and no manifest field, exactly as before.  The factory owns the block's
  // manifest fields and its one console line, so the two sources cannot describe themselves
  // differently, and this function names no concrete provider.
  ball_provider_ = x2::d5::MakeBallSource(
      this, cfg_.ball_observation,
      [this](std::string key, std::string value) { evidence_.SetManifestField(key, value); });

  // --- threads -----------------------------------------------------------------------
  // Validate the only supported input before creating any joinable threads. If construction
  // fails here, member destructors can cleanly finalize tracing without std::terminate.
  if (control_input_ != "keyboard") {
    RCLCPP_ERROR(this->get_logger(), "control input '%s' is not available in this release; use keyboard",
                 control_input_.c_str());
    throw std::runtime_error("unsupported control input");
  }
  receive_debug_ = ReceiveDebug::Create(receive_diag_, cfg_.evidence.dir);
  // X2_DEBUG=1 opens the shared debug file once, before any thread starts, and prints its path
  // once.  The per-frame line and the D5 ownership counter line are written to this file, so an
  // operator run needs no shell redirection and the console stays readable.
  if (x2::frame_timing::DebugEnabled()) {
    if (x2::frame_timing::debug_file().Open(cfg_.evidence.dir, "x2-debug")) {
      RCLCPP_INFO(this->get_logger(), "X2_DEBUG=1: frame timing and D5 counters -> %s",
                  x2::frame_timing::debug_file().path.c_str());
      // The two-column phase trace is opened unconditionally with the debug file: it is the file
      // an operator plots, so its name is stated on the console as well.
      if (x2::frame_timing::phase_trace_file().Open(cfg_.evidence.dir, "x2-phase-trace", ".csv")) {
        static const char kPhaseTraceHeader[] = "control_frame,reference_frame,measured_frame\n";
        x2::frame_timing::phase_trace_file().Write(kPhaseTraceHeader,
                                                   static_cast<int>(sizeof(kPhaseTraceHeader) - 1));
        RCLCPP_INFO(this->get_logger(),
                    "X2_DEBUG=1: phase trace (control frame, reference frame, measured frame) -> %s",
                    x2::frame_timing::phase_trace_file().path.c_str());
      } else {
        RCLCPP_WARN(this->get_logger(), "X2_DEBUG=1 but the phase trace could not be created in %s",
                    cfg_.evidence.dir.c_str());
      }
    } else {
      RCLCPP_WARN(this->get_logger(), "X2_DEBUG=1 but the debug file could not be created in %s",
                  cfg_.evidence.dir.c_str());
    }
  }
  try {
    control_thread_   = std::thread(&HardwareRuntime::ControlLoop, this);
    inference_thread_ = std::thread(&HardwareRuntime::InferenceLoop, this);
    keyboard_thread_  = std::thread(&HardwareRuntime::KeyboardLoop, this);
  } catch (...) {
    StopThreads();
    throw;
  }

  PrintHelp();
}

void HardwareRuntime::RestoreTerminal()
{
  std::lock_guard<std::mutex> lock(termios_mutex_);
  if (!termios_saved_) return;
  int result;
  do {
    result = tcsetattr(STDIN_FILENO, TCSANOW, &orig_termios_);
  } while (result < 0 && errno == EINTR);
  if (result == 0) {
    termios_saved_ = false;
  } else {
    const int error = errno;
    std::fprintf(stderr, "terminal restore failed: %s (errno %d)\n", std::strerror(error), error);
  }
}

void HardwareRuntime::StopThreads()
{
  RequestStop();
  // Restore before any potentially blocking join. Keyboard setup/restore uses the
  // same mutex and cannot put the terminal back into noncanonical mode after stop.
  RestoreTerminal();
  if (control_thread_.joinable()) control_thread_.join();
  if (inference_thread_.joinable()) inference_thread_.join();
  if (keyboard_thread_.joinable()) keyboard_thread_.join();
  RestoreTerminal();  // retry a failed restore after the keyboard has stopped
  if (receive_debug_) receive_debug_->Stop();
}

void HardwareRuntime::Spin()
{
  if (receive_debug_) {
    x2_rl_deploy_controller::SpinReceiveDebug(shared_from_this(), *receive_debug_);
  } else {
    rclcpp::spin(shared_from_this());
  }
}

HardwareRuntime::~HardwareRuntime()
{
  StopThreads();
  // Destroy manager-owned runners before the retained D5 lane. The production D5 backend
  // borrows this lane so its exact-cleanup callback remains valid during runner destruction.
  policy_manager_.reset();
  sim_release_listener_.reset();
  // Backstop for the exact worker reap: Shutdown usually did it already, and Release is
  // idempotent.  Nothing is fabricated if it fails here.
  if (diffusion_configured_ && diffusion_lane_ != nullptr) {
    std::string cleanup_error;
    if (!diffusion_lane_->Release(&cleanup_error)) {
      std::fprintf(stderr, "D5 planner worker cleanup unconfirmed: %s\n", cleanup_error.c_str());
    }
  }
}

void HardwareRuntime::Shutdown()
{
  if (shutdown_done_.exchange(true)) return;
  StopThreads();
  // Exact planner-worker cleanup before the evidence is finalized: the D5 lane suppresses
  // dispatch and then terminates/reaps its own child.  A failed cleanup is reported, never
  // fabricated as success.
  if (diffusion_configured_ && diffusion_lane_ != nullptr) {
    std::string cleanup_error;
    const bool cleaned = diffusion_lane_->Release(&cleanup_error);
    evidence_.SetManifestField("diffusion_cleanup_confirmed", cleaned ? "true" : "false");
    if (!cleaned) {
      RCLCPP_ERROR(this->get_logger(), "D5 planner worker cleanup unconfirmed: %s", cleanup_error.c_str());
    }
  }
  inference_trace_.Finalize();
  if (cfg_.diagnostic_trace.enabled) {
    evidence_.SetManifestField("diagnostic_trace_status", inference_trace_.status());
    evidence_.SetManifestField("diagnostic_trace_dropped_records", std::to_string(inference_trace_.dropped_records()));
    evidence_.SetManifestField("diagnostic_trace_io_errors", std::to_string(inference_trace_.io_errors()));
    evidence_.SetManifestField("diagnostic_trace_capture_errors", std::to_string(inference_trace_.capture_errors()));
    evidence_.SetManifestField("diagnostic_trace_shutdown_timeouts", std::to_string(inference_trace_.shutdown_timeouts()));
  }
  evidence_.Finalize(safety_.latched() ? safety_.reason() : "normal_end");
  if (evidence_.enabled()) {
    const std::string write_error = evidence_.WriteError();
    if (write_error.empty()) {
      RCLCPP_INFO(this->get_logger(), "evidence written to %s", cfg_.evidence.dir.c_str());
    } else {
      RCLCPP_ERROR(this->get_logger(), "evidence incomplete: %s", write_error.c_str());
    }
  }
}
const PolicyMetadata &HardwareRuntime::ActiveMetadata() const
{
  switch (active_policy_.load()) {
    case ActivePolicy::TRACKING: return tracking_metadata_;
    case ActivePolicy::VENDOR_TRACKING: return vendor_tracking_metadata_;
    case ActivePolicy::VAE_TRACKING: return vae_metadata_;
    case ActivePolicy::DIFFUSION_TRACKING: return diffusion_metadata_;
    case ActivePolicy::FLOW_TRACKING: return diffusion_metadata_;
    case ActivePolicy::JOINT_POSE_TRACKING: return joint_pose_metadata_;
    case ActivePolicy::STANDING: return metadata_;
    // The tennis family IS the velocity policy over a tennis layout (105 wide with `ball_pos`, 112
    // with the `ball_hist_pelvis` history), so it reads the same metadata the standing runner was
    // loaded with.
    case ActivePolicy::TENNIS: return metadata_;
  }
  return metadata_;
}

double HardwareRuntime::ActiveGainMultiplier() const
{
  // The D5 family is named-only and carries its own contract gains: the resolved experiment
  // gain is the pipeline multiplier, exactly as for the other named bundles. No new gain
  // semantics and no standing-gain substitution.
  if (ActiveIsPlanLane(active_policy_.load())) {
    return selected_policy_spec_.effective_gain_multiplier;
  }
  if (active_policy_.load() == ActivePolicy::JOINT_POSE_TRACKING) {
    // A named bundle whose own contract supplies the gains, exactly like the D5 families.
    return selected_policy_spec_.effective_gain_multiplier;
  }
  if (active_policy_.load() == ActivePolicy::TENNIS) {
    // The tennis family is the velocity policy with the ball term: it takes the velocity gain
    // source, so a named selection cannot silently replace the block's commissioning multiplier.
    return cfg_.policy.gain_multiplier;
  }
  return ResolveRuntimeGainMultiplier(named_policy_mode_, static_cast<int>(active_policy_.load()),
                                      cfg_.policy.gain_multiplier,
                                      selected_policy_spec_.effective_gain_multiplier,
                                      cfg_.vendor_tracking.gain_multiplier);
}

bool HardwareRuntime::ActiveIsMotionPolicy() const
{
  return active_policy_.load() == ActivePolicy::TRACKING || active_policy_.load() == ActivePolicy::VENDOR_TRACKING ||
         active_policy_.load() == ActivePolicy::VAE_TRACKING || ActiveIsPlanLane(active_policy_.load()) ||
         active_policy_.load() == ActivePolicy::JOINT_POSE_TRACKING;
}

void HardwareRuntime::TickManager()
{
  if (policy_manager_ == nullptr) return;
  const Tick tick = policy_manager_tick_.load(std::memory_order_acquire);
  std::lock_guard<std::mutex> lock(policy_manager_mutex_);
  // The synchronous manager runs every runner engine inside this call, so the measured duration
  // is the owner-budget cost the evidence must report. A handover tick can contain two runner
  // inferences (successor then predecessor); the previous build hardcoded this field to zero.
  const long long tick_start_us = NowUs();
  const TickResult result = policy_manager_->Tick(tick);
  const double tick_ms = static_cast<double>(NowUs() - tick_start_us) / 1000.0;
  if (result.command_accepted) {
    const std::string owner = policy_manager_->owner();
    ActivePolicy policy = ActivePolicy::STANDING;
    if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::TRACKING) policy = ActivePolicy::TRACKING;
    else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::VENDOR_TRACKING) policy = ActivePolicy::VENDOR_TRACKING;
    else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::VAE_TRACKING) policy = ActivePolicy::VAE_TRACKING;
    else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::DIFFUSION_TRACKING) policy = ActivePolicy::DIFFUSION_TRACKING;
    else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::FLOW_TRACKING) policy = ActivePolicy::FLOW_TRACKING;
    else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::JOINT_POSE_TRACKING) policy = ActivePolicy::JOINT_POSE_TRACKING;
    else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::TENNIS) policy = ActivePolicy::TENNIS;
    // Coherent evidence record: the owner is selected POST-tick (ownership is already committed),
    // and identity, generation, observation, accepted raw action, sequence and manager duration
    // are taken together from this one tick. A handover tick therefore records the successor's
    // own input and generation, never the predecessor's observation with the successor's action.
    const Generation generation = policy_manager_->generation();
    const std::vector<double> raw_action = OwnerAcceptedRawAction(owner);
    const long long sequence = inference_seq_ + 1;
    ManagerEvidenceBundle evidence;
    {
      std::lock_guard<std::mutex> elock(manager_evidence_mutex_);
      evidence = ResolveManagerEvidenceBundle(manager_evidence_cache_, owner, named_policy_mode_,
                                              selected_policy_spec_.name,
                                              static_cast<long long>(generation), raw_action,
                                              sequence, tick_ms);
    }
    std::lock_guard<std::mutex> inference_lock(inference_mutex_);
    latest_inference_.policy = policy;
    latest_inference_.engagement_generation = generation;
    latest_inference_.created_us = NowUs();
    latest_inference_.inference_ms = tick_ms;
    latest_inference_.seq = ++inference_seq_;
    latest_inference_.evidence = std::move(evidence);
    latest_inference_.valid = true;
  }
  if (result.ownership_transferred) {
    RCLCPP_INFO(this->get_logger(), "[manager] ownership transferred: owner=%s generation=%lld",
                policy_manager_->owner().c_str(),
                static_cast<long long>(policy_manager_->generation()));
  }
  // A committed D5 owner, or a manager latch, ends the D5 handover observation window.
  if (policy_manager_->latched() ||
      PolicyFamilyIdFromOwner(policy_manager_->owner()) == PolicyFamilyId::DIFFUSION_TRACKING ||
      PolicyFamilyIdFromOwner(policy_manager_->owner()) == PolicyFamilyId::FLOW_TRACKING) {
    diffusion_warm_pending_.store(false, std::memory_order_release);
  } else if (diffusion_warm_pending_.load(std::memory_order_acquire) &&
             (diffusion_runner_ != nullptr || flow_runner_ != nullptr)) {
    // Bounded diagnostic: the manager quarantines a warming successor silently and keeps the
    // predecessor, so without this line the internal reason never reaches any log.  Every value
    // below already existed; nothing new is measured or changed.
    static long long last_d5_diag_ms = -1;
    const long long now_ms = NowUs() / 1000LL;
    if (last_d5_diag_ms < 0 || now_ms - last_d5_diag_ms >= 1000) {
      last_d5_diag_ms = now_ms;
      bool observation_valid = false;
      std::string observation_error;
      {
        std::lock_guard<std::mutex> olock(manager_observation_mutex_);
        observation_valid = manager_diffusion_observation_valid_;
        observation_error = manager_diffusion_observation_error_;
      }
      const std::string warming = policy_manager_->warming_runner();
      const PlanRunner *plan_runner =
          diffusion_runner_ != nullptr ? static_cast<const PlanRunner *>(diffusion_runner_)
                                       : static_cast<const PlanRunner *>(flow_runner_);
      const PolicyFamilyId plan_family = PolicyFamilyIdFromCatalog(selected_policy_spec_.family);
      std::string faults;
      for (const FaultRecord& record : policy_manager_->fault_records()) {
        faults += "{" + record.runner + ":" + record.reason + "}";
      }
      RCLCPP_INFO(this->get_logger(),
                  "[D5-diag] owner=%s gen=%lld warming=%s warming_state=%d runner[%s] "
                  "obs_valid=%d obs_error=\"%s\" faults=%zu%s",
                  policy_manager_->owner().c_str(),
                  static_cast<long long>(policy_manager_->generation()),
                  warming.empty() ? "-" : warming.c_str(),
                  static_cast<int>(policy_manager_->state(PolicyFamilyOwnerName(plan_family))),
                  plan_runner != nullptr ? plan_runner->Diagnostic().c_str() : "-",
                  observation_valid ? 1 : 0,
                  observation_error.c_str(), policy_manager_->fault_records().size(), faults.c_str());
    }
  }
  if (policy_manager_->latched() && !safety_.latched()) {
    EnterLatchedDamping("policy_manager", result.refusal.empty() ? "manager latched" : result.refusal);
  }
  if (diffusion_lane_ != nullptr && diffusion_lane_->reset_detected() && !safety_.latched()) {
    HandleDiffusionReset();
  }
  SyncActivePolicyFromManager();
}

bool HardwareRuntime::PublishManagerCommand(const PublishedCommand& command)
{
  std::map<std::string, double> position;
  std::map<std::string, double> stiffness;
  std::map<std::string, double> damping;
  for (const JointCommand& joint : command.joints) {
    position[joint.name] = joint.position;
    stiffness[joint.name] = joint.stiffness;
    damping[joint.name] = joint.damping;
  }
  if (position.empty()) return false;
  PublishGroupCommands(position, stiffness, damping);
  return true;
}

bool HardwareRuntime::RequestManagerOwnership(const std::string& runner_id,
                                              ActivePolicy policy,
                                              std::string* error)
{
  if (policy_manager_ == nullptr) {
    if (error != nullptr) *error = "policy manager is not configured";
    return false;
  }
  if (policy == ActivePolicy::TENNIS) {
    // Engagement check requested for the capture-time conversion: the ring is fed by the 50 Hz
    // loop from process start, so a fill of 0 or an age older than one tick at this request is a
    // wiring defect, not an operator condition.  One line per tennis request.
    const long long newest_stamp_us = joint_history_.newest_stamp_us();
    const long long now_ros_us = this->now().nanoseconds() / 1000;
    char text[160];
    std::snprintf(text, sizeof(text), "fill=%zu/%zu span_ms=%.1f newest_age_ms=%.1f",
                  joint_history_.size(), x2::JointHistory::kCapacity,
                  static_cast<double>(joint_history_.span_us()) / 1000.0,
                  newest_stamp_us > 0
                      ? static_cast<double>(now_ros_us - newest_stamp_us) / 1000.0
                      : -1.0);
    evidence_.Event("tennis_engage_joint_ring", text);
  }
  std::lock_guard<std::mutex> lock(policy_manager_mutex_);
  std::string local_error;
  if (!policy_manager_->Reengage(runner_id, &local_error)) {
    if (error != nullptr) *error = local_error;
    return false;
  }
  {
    std::lock_guard<std::mutex> observation_lock(manager_observation_mutex_);
    if (PolicyFamilyIdFromOwner(runner_id) == PolicyFamilyId::VAE_TRACKING) manager_vae_observation_valid_ = false;
    if (PolicyFamilyIdFromOwner(runner_id) == PolicyFamilyId::DIFFUSION_TRACKING ||
        PolicyFamilyIdFromOwner(runner_id) == PolicyFamilyId::FLOW_TRACKING) {
      manager_diffusion_observation_valid_ = false;
    }
  }
  if (!policy_manager_->Warm(runner_id, &local_error)) {
    if (error != nullptr) *error = local_error;
    return false;
  }
  // A manager handover to anything but the plan lane closes the a+9 console: its modal keys
  // belong to the engagement that has just ended.  The plan lane itself keeps the console armed
  // while its own preparation is in flight.
  if (PolicyFamilyIdFromOwner(runner_id) != PolicyFamilyId::DIFFUSION_TRACKING &&
      PolicyFamilyIdFromOwner(runner_id) != PolicyFamilyId::FLOW_TRACKING &&
      velocity_guidance_prepared_.load(std::memory_order_acquire)) {
    CloseVelocityGuidanceConsole((std::string("manager handover to ") + runner_id).c_str());
  }
  if (error != nullptr) error->clear();
  return true;
}

void HardwareRuntime::SyncActivePolicyFromManager()
{
  if (policy_manager_ == nullptr) return;
  const std::string owner = policy_manager_->owner();
  if (owner == policy_family_owner::kStandingPolicy) active_policy_.store(ActivePolicy::STANDING);
  else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::TRACKING) active_policy_.store(ActivePolicy::TRACKING);
  else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::VENDOR_TRACKING) active_policy_.store(ActivePolicy::VENDOR_TRACKING);
  else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::VAE_TRACKING) active_policy_.store(ActivePolicy::VAE_TRACKING);
  else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::DIFFUSION_TRACKING) active_policy_.store(ActivePolicy::DIFFUSION_TRACKING);
  else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::FLOW_TRACKING) active_policy_.store(ActivePolicy::FLOW_TRACKING);
  else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::JOINT_POSE_TRACKING) active_policy_.store(ActivePolicy::JOINT_POSE_TRACKING);
  else if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::TENNIS) active_policy_.store(ActivePolicy::TENNIS);
  if (!owner.empty()) engagement_generation_.store(policy_manager_->generation());
  if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::DIFFUSION_TRACKING ||
      PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::FLOW_TRACKING) {
    diffusion_warm_pending_.store(false, std::memory_order_release);
  }
}

void HardwareRuntime::InferenceLoop()
{
  if (receive_debug_) receive_debug_->Mark(ReceiveDebug::Inference, ReceiveDebug::Cycle);
  const double period_s = 1.0 / static_cast<double>(cfg_.command.inference_hz);
  while (running_ && rclcpp::ok()) {
    // This iteration's own deadline, set here and nowhere else: a late tick starts late instead of
    // chasing a date it missed.
    const x2::frame_timing::CycleDeadline cycle_deadline(period_s);
    // Frame timing: Begin() clears the stage accumulators and opens the first interval.  Every
    // stage below is a clock read plus an accumulate.  Nothing is printed between the marks; the
    // one summary line is written at the END of this frame, so its cost cannot land inside a
    // measured interval, and it is charged to the next frame's unaccounted time.
    x2::frame_timing::frame().Begin();
    policy_manager_tick_.fetch_add(1, std::memory_order_acq_rel);
    if (receive_debug_) receive_debug_->Mark(ReceiveDebug::Inference, ReceiveDebug::Cycle);
    ServiceDiffusionStartupRequest();
    x2::frame_timing::frame().Mark(x2::frame_timing::kService);
    // The measured-joint ring: one board copy per 50 Hz tick, at the top of the observation feed
    // and before any mode or lane branch, so it is full before an operator can engage.
    FeedJointHistory();
    // This tick's evidence cache: an entry is valid only for the tick that wrote it, so a missing
    // input can never be filled from a previous tick or another lane.
    {
      std::lock_guard<std::mutex> elock(manager_evidence_mutex_);
      manager_evidence_cache_.Clear();
    }
    std::string observation_error;
    (void)FeedManagerObservations(&observation_error);
    if (!observation_error.empty() && mode_ != Mode::DAMPING && mode_ != Mode::OBSERVE_ONLY) {
      static long long last_observation_warning_ms = -1;
      const long long now_ms = NowUs() / 1000LL;
      if (last_observation_warning_ms < 0 || now_ms - last_observation_warning_ms > 2000) {
        last_observation_warning_ms = now_ms;
        RCLCPP_WARN(this->get_logger(), "manager observation not ready: %s", observation_error.c_str());
      }
    }
    x2::frame_timing::frame().Mark(x2::frame_timing::kFeed);
    TickManager();
    x2::frame_timing::frame().Mark(x2::frame_timing::kManagerAfter);
    // Hardware measured-state loss: the D5 world state of a hardware launch has no other source,
    // so a lost state ends the engagement through the existing standing handover.  This runs
    // after the manager tick and OUTSIDE the manager lock (RequestManagerOwnership takes it), and
    // it never runs on a simulation launch, which keeps its own reset path above.
    ServiceHardwareStateLoss();
    // Guided handover, on the same thread that latches it (the manager tick drives the guided
    // owner step) and outside the manager lock. The owner runtime already stopped building new
    // requests at the endpoint; this only hands command ownership back to the standing policy,
    // without a velocity gate and without clearing the guided fallback.  Two triggers: the clip ran
    // out, or the pelvis tilt is past the rescue limit.  The second one fires anywhere in the clip
    // and switches at once: the standing policy is the only controller that can still act, while
    // holding the final reference row cannot reduce a tilt that is already past the limit.
    if (GuidanceHandoverReady()) {
      if (PostureRescueDueNow() && !diffusion_lane_->guidance_endpoint_reached()) {
        const double handover_tilt_deg = safety_.tilt();
        const double handover_limit_deg = EndpointHandoverTiltLimitDeg();
        evidence_.Event("guidance_posture_handover",
                        "tilt " + std::to_string(static_cast<int>(handover_tilt_deg * 10) / 10) +
                            " deg exceeds the " + std::to_string(static_cast<int>(handover_limit_deg)) +
                            " deg rescue limit; handing the command path to the standing policy "
                            "before the clip ends");
        RCLCPP_WARN(this->get_logger(),
                    "[D5] pelvis tilt is %.1f deg (rescue limit %.0f deg): switching to the "
                    "standing policy now instead of holding the reference",
                    handover_tilt_deg, handover_limit_deg);
        (void)ExecuteGuidanceEndpointHandover("posture rescue");
      } else {
        (void)ExecuteGuidanceEndpointHandover("guidance endpoint");
      }
    }
    x2::frame_timing::frame().Mark(x2::frame_timing::kPost);

    // Frame end.  All stages are already measured, so the single summary line is emitted here.
    // X2_DEBUG=1 writes one line per frame to the debug file.  The older X2_FRAME_TIMING=1 path
    // still prints to stdout, and X2_FRAME_TIMING_EVERY=N still thins that stdout stream.  Either
    // way the write cost is reported as prev_print_ms on the next line, never inside a stage.
    static const bool legacy_stdout = []() {
      const char* value = std::getenv("X2_FRAME_TIMING");
      return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    static const unsigned long long legacy_every = []() {
      const char* value = std::getenv("X2_FRAME_TIMING_EVERY");
      const long long parsed = (value == nullptr) ? 1 : std::atoll(value);
      return parsed > 0 ? static_cast<unsigned long long>(parsed) : 1ULL;
    }();
    static unsigned long long stdout_records = 0;
    static unsigned long long stdout_since_flush = 0;
    static long long d5_next_us = 0;
    static unsigned long long d5_ticks = 0;
    static unsigned long long d5_accepted = 0;
    static unsigned long long d5_prev_seq = 0;
    {
      x2::frame_timing::Frame& frame_timing = x2::frame_timing::frame();
      x2::frame_timing::DebugFile& debug = x2::frame_timing::debug_file();
      const bool debug_on = x2::frame_timing::DebugEnabled() && debug.Writable();
      const bool want_line = debug_on || (legacy_stdout && stdout_records < 40000ULL &&
                                          (frame_timing.frame_index % legacy_every) == 0);
      if (want_line) {
        const double period_ms = frame_timing.PeriodMs();
        const double work_ms = frame_timing.WorkMs();
        const long long write_begin_us = x2::frame_timing::NowUs();
        char line[768];
        const int length = std::snprintf(
            line, sizeof(line),
            "[frame] i=%llu owner=%s period_ms=%.3f work_ms=%.3f unacc_ms=%.3f "
            "service=%.3f feed=%.3f mgr_enter=%.3f mgr_settick=%.3f mgr_succ=%.3f "
            "mgr_owner=%.3f mgr_tail=%.3f mgr_after=%.3f post=%.3f prev_print_ms=%.3f\n",
            frame_timing.frame_index,
            policy_manager_ ? policy_manager_->owner().c_str() : "-", period_ms, work_ms,
            period_ms - work_ms, frame_timing.ms[x2::frame_timing::kService],
            frame_timing.ms[x2::frame_timing::kFeed],
            frame_timing.ms[x2::frame_timing::kManagerEnter],
            frame_timing.ms[x2::frame_timing::kManagerSetTick],
            frame_timing.ms[x2::frame_timing::kManagerSuccessor],
            frame_timing.ms[x2::frame_timing::kManagerOwner],
            frame_timing.ms[x2::frame_timing::kManagerTail],
            frame_timing.ms[x2::frame_timing::kManagerAfter],
            frame_timing.ms[x2::frame_timing::kPost], frame_timing.previous_print_ms);
        if (debug_on) {
          debug.Write(line, length);
        } else {
          std::fwrite(line, 1, static_cast<size_t>(length), stdout);
          ++stdout_records;
          if (++stdout_since_flush >= 25ULL) {
            stdout_since_flush = 0;
            std::fflush(stdout);
          }
        }
        frame_timing.previous_print_ms =
            static_cast<double>(x2::frame_timing::NowUs() - write_begin_us) / 1000.0;
      }

      // D5 ownership line, once per second, to the debug file only.  It states the quantity the
      // CSV cannot: how many frames the lane owned and how many of them produced a NEW accepted
      // command, next to the runner's own state counters.  Missing = owned frames with no new
      // command, which is the cadence shortfall seen on hardware.
      if (debug_on) {
        unsigned long long seq_now = 0;
        {
          std::lock_guard<std::mutex> lock(inference_mutex_);
          seq_now = latest_inference_.valid ? static_cast<unsigned long long>(latest_inference_.seq) : 0ULL;
        }
        const std::string owner = policy_manager_ ? policy_manager_->owner() : std::string("-");
        const bool d5_owns = PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::DIFFUSION_TRACKING ||
                             PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::FLOW_TRACKING;
        if (d5_owns) {
          ++d5_ticks;
          if (d5_prev_seq != 0 && seq_now > d5_prev_seq) d5_accepted += seq_now - d5_prev_seq;
          // One line per owned control frame: the frames since the engagement and the reference
          // frame this tick plays.  A frozen reference shows as a flat second column while the
          // first keeps rising.  The header line is written when the file is opened.
          if (diffusion_lane_ != nullptr) {
            x2::frame_timing::DebugFile& trace = x2::frame_timing::phase_trace_file();
            if (trace.Writable()) {
              char trace_line[64];
              // Column 1 is the lane's own frame count since the engagement, NOT the `d5_ticks`
              // counter: that counter restarts whenever the lane goes idle, which would make the
              // plotted x-axis jump backwards.  All three columns share the engagement origin.
              const int trace_length = std::snprintf(
                  trace_line, sizeof(trace_line), "%llu,%llu,%d\n",
                  static_cast<unsigned long long>(diffusion_lane_->control_frame()),
                  static_cast<unsigned long long>(diffusion_lane_->reference_frame()),
                  diffusion_lane_->measured_frame());
              trace.Write(trace_line, trace_length);
            }
          }
        }
        d5_prev_seq = seq_now;
        const long long now_us = x2::frame_timing::NowUs();
        if (d5_next_us == 0) d5_next_us = now_us + 1000000;
        if (now_us >= d5_next_us) {
          d5_next_us = now_us + 1000000;
          bool observation_valid = false;
          std::string observation_error;
          {
            std::lock_guard<std::mutex> olock(manager_observation_mutex_);
            observation_valid = manager_diffusion_observation_valid_;
            observation_error = manager_diffusion_observation_error_;
          }
          const PlanRunner *owned_runner =
              diffusion_runner_ != nullptr ? static_cast<const PlanRunner *>(diffusion_runner_)
                                           : static_cast<const PlanRunner *>(flow_runner_);
          const std::string runner =
              owned_runner != nullptr ? owned_runner->Diagnostic() : std::string("absent");
          char d5_line[2048];
          const int d5_length = std::snprintf(
              d5_line, sizeof(d5_line),
              "[d5] t=%.3f owner=%s gen=%lld d5_ticks=%llu d5_accepted=%llu d5_missing=%lld "
              "obs_valid=%d runner[%s] obs_error=\"%s\"\n",
              this->now().seconds(), owner.c_str(),
              policy_manager_ ? static_cast<long long>(policy_manager_->generation()) : -1LL,
              d5_ticks, d5_accepted,
              static_cast<long long>(d5_ticks) - static_cast<long long>(d5_accepted),
              observation_valid ? 1 : 0, runner.c_str(), observation_error.c_str());
        if (d5_ticks > 0 && diffusion_lane_ != nullptr && diffusion_lane_->active()) {
          char curve_line[1024];
          int offset = std::snprintf(curve_line, sizeof(curve_line), "[curve] i=%llu",
                                     frame_timing.frame_index);
          const auto& errors = diffusion_lane_->row_errors();
          for (int row = 0; row < x2::d5::kPlanRows; ++row) {
            offset += std::snprintf(curve_line + offset, sizeof(curve_line) - static_cast<std::size_t>(offset),
                                    " %.5f", errors[static_cast<std::size_t>(row)]);
            if (static_cast<std::size_t>(offset) + 16 >= sizeof(curve_line)) break;
          }
          offset += std::snprintf(curve_line + offset, sizeof(curve_line) - static_cast<std::size_t>(offset),
                                  "\n");
          debug.Write(curve_line, offset);
        }
          debug.Write(d5_line, d5_length);
          d5_ticks = 0;
          d5_accepted = 0;
        }
        // Closed-loop phase trace, one line per frame while the D5 lane is active.  `phase` is the
        // absolute tick of the executed row, so `i - phase` is the accumulated lag of the
        // reference timeline behind the wall-clock frame counter, and err_open is what the legacy
        // one-row-per-tick mapping would have scored on the SAME measurement and plan.
        if (diffusion_lane_ != nullptr && diffusion_lane_->active()) {
          char phase_line[512];
          const double* sel = diffusion_lane_->selected_components();
          const double* nxt = diffusion_lane_->next_components();
          const int phase_length = std::snprintf(
              phase_line, sizeof(phase_line),
              "[phase] i=%llu owner=%s row=%d decode_row=%d phase=%lld lead=%d err=%.4f err_match=%.4f "
              "err_open=%.4f sel[root=%.4f ang=%.4f body=%.4f] next[root=%.4f ang=%.4f "
              "body=%.4f] forced=%llu\n",
              frame_timing.frame_index, policy_manager_ ? policy_manager_->owner().c_str() : "-",
              diffusion_lane_->selected_row(), diffusion_lane_->decode_row(),
              static_cast<long long>(diffusion_lane_->phase_tick()), diffusion_lane_->phase_lead(),
              diffusion_lane_->selected_error(),
              diffusion_lane_->matched_error(), diffusion_lane_->open_loop_error(), sel[0], sel[1],
              sel[2], nxt[0], nxt[1], nxt[2],
              static_cast<unsigned long long>(diffusion_lane_->phase_forced_advances()));
          debug.Write(phase_line, phase_length);
        }
      }
    }
  }
}

double HardwareRuntime::latest_result_ms()
{
  std::lock_guard<std::mutex> lock(inference_mutex_);
  return latest_inference_.inference_ms;
}

void HardwareRuntime::EnterLatchedDamping(const std::string &reason, const std::string &detail)
{
  safety_.Latch(reason, detail);
  evidence_.Event("latch", reason + ": " + detail);
  mode_ = Mode::LATCHED_DAMPING;
}

void HardwareRuntime::PublishDamping()
{
  if (observe_only_ || group_pubs_.empty()) return;
  std::map<std::string, double> position, stiffness, damping;
  for (const auto &name : metadata_joints_) {
    position[name] = 0.0;
    // Measured profile when available: per-joint Kp (0 in the vendor command) and Kd, which is
    // the vendor's own DAMPING_DEFAULT command. Otherwise the uniform constants fallback.
    stiffness[name] = damping_stiffness_.count(name) ? damping_stiffness_.at(name) : cfg_.damping.stiffness;
    damping[name]   = damping_gains_.count(name) ? damping_gains_.at(name) : cfg_.damping.damping;
  }
  PublishGroupCommands(position, stiffness, damping);
}

void HardwareRuntime::PublishGroupCommands(const std::map<std::string, double> &position,
                                           const std::map<std::string, double> &stiffness,
                                           const std::map<std::string, double> &damping)
{
  // Locked joints are commanded in damping only.  This is the single funnel every lane publishes
  // through, so the rule holds for RL, JOINT_DEFAULT and the latch, and a caller cannot bypass it.
  std::map<std::string, double> locked_position = position;
  std::map<std::string, double> locked_stiffness = stiffness;
  std::map<std::string, double> locked_damping = damping;
  ApplyJointLock(cfg_.joint_lock.angle, &locked_position, &locked_stiffness, &locked_damping);
  // The actuator torque ceiling, applied to the position target because position is the only
  // channel this controller owns: the training plant clamps every actuator to its effort limit on
  // every physics step and the HAL clamps nothing.  It runs after the lock, so a locked joint
  // (stiffness 0) is skipped, and before composition, so the composed and traced target is the one
  // the actuator receives.  One board copy serves every joint.
  {
    SensorBoard torque_board;
    CopySensorBoard(&torque_board);
    ApplyTorqueLimit(cfg_.torque_limit.limit_nm, torque_board.joints, &locked_position,
                     locked_stiffness, locked_damping);
  }
  // Compose the full robot-model command without ROS.  The composer owns dispatch order,
  // metadata order and omitted-joint fallback; this method retains the stamp, message build,
  // publish call and last-published state updates.
  std::map<std::string, std::vector<std::string>> group_names_by_name;
  for (size_t g = 0; g < group_order_.size(); ++g) {
    group_names_by_name[group_order_[g]] = group_names_[g];
  }
  const CommandComposition composition = ComposeCommandGroups(
      group_names_by_name, locked_position, locked_stiffness, locked_damping, last_published_position_,
      last_published_stiffness_, last_published_damping_);
  std::string canonical_trace_error;
  if (!canonical_command_trace_.Record(composition, &canonical_trace_error)) {
    RCLCPP_ERROR(this->get_logger(), "canonical command trace write failed: %s", canonical_trace_error.c_str());
  }

  for (const ComposedGroupCommand &composed_group : composition.groups) {
    auto it = group_pubs_.find(composed_group.name);
    if (it == group_pubs_.end()) continue;
    aimdk_msgs::msg::JointCommandArray msg;
    msg.header.stamp = this->now();
    for (const ComposedJointCommand &composed : composed_group.joints) {
      aimdk_msgs::msg::JointCommand cmd;
      cmd.name      = composed.name;
      cmd.position  = composed.position;
      cmd.velocity  = composed.velocity;
      cmd.effort    = composed.effort;
      cmd.stiffness = composed.stiffness;
      cmd.damping   = composed.damping;
      msg.joints.push_back(cmd);
    }
    if (!msg.joints.empty()) {
      it->second->publish(msg);
      for (const auto &cmd : msg.joints) {
        last_published_position_[cmd.name]  = cmd.position;
        last_published_stiffness_[cmd.name] = cmd.stiffness;
        last_published_damping_[cmd.name]   = cmd.damping;
      }
    }
  }
  last_target_position_ = position;
  have_published_ = true;
}

void HardwareRuntime::ControlLoop()
{
  if (receive_debug_) receive_debug_->Mark(ReceiveDebug::Control, ReceiveDebug::Cycle);
  const auto period = std::chrono::duration<double>(1.0 / static_cast<double>(cfg_.command.publish_hz));

  while (running_ && rclcpp::ok()) {
    // One command period, measured from THIS cycle's start: no deadline outlives the iteration, so
    // a long cycle (a blocked publish, say) cannot leave debt that fires later cycles back to back.
    const x2::frame_timing::CycleDeadline cycle_deadline(period.count());
    const long long now_us  = NowUs();
    const long long now_ms  = now_us / 1000LL;
    const double    dt_s    = std::chrono::duration<double>(period).count();
    ++control_cycles_;
    if (receive_debug_) receive_debug_->Mark(ReceiveDebug::Control, ReceiveDebug::Cycle);

    // Receive-path diagnostics.  Capture and emission are separate: CaptureReceiveDiagnostics
    // copies the fixed array and samples both clocks at that instant, while
    // EmitReceiveDiagnostics formats and writes.  The latch record is captured in this loop at
    // its own point and emitted only after the first damping dispatch.
    bool            latch_snapshot_pending = false;
    ReceiveSnapshot latch_snapshot;

    // Bounded 1 Hz evidence, in every mode and before every `continue` in this loop.
    if (now_us - last_receive_diag_us_ >= kReceiveDiagPeriodUs) {
      last_receive_diag_us_ = now_us;
      EmitReceiveDiagnostics(CaptureReceiveDiagnostics(), /*at_latch=*/false);
    }
    // Measured root state (Stage A) and the tennis ball estimate (Stage 2a): evidence only, at
    // most one line per second each, and in EVERY mode - the observe-only branch below continues
    // before the loop tail, and an observe-only run is how the operator checks the ball estimate.
    RecordBoundedEvidence(now_us);
    // Fallback latch capture for a latch raised OUTSIDE this loop (the inference or keyboard
    // thread): sample the receive path here and emit it after the damping dispatch below.  The
    // snapshot's own now_mono_us names the sampled instant; the emission is later, and
    // emit_lag_us states by how much.  A sensor latch raised inside this loop is captured at
    // its own point, so this fallback does not run for it.
    if (safety_.latched() && !receive_diag_latch_logged_) {
      receive_diag_latch_logged_ = true;
      latch_snapshot = CaptureReceiveDiagnostics();
      latch_snapshot_pending = true;
    }

    // Loop-gap watchdog: a single scheduling gap above the threshold latches.
    if (!safety_.CheckLoopGap(now_ms, CommandingMode(mode_.load()))) {
      PublishDamping();
      // The stop is already dispatched; only now may the latch record be written.
      if (latch_snapshot_pending) EmitReceiveDiagnostics(latch_snapshot, /*at_latch=*/true);
      continue;
    }

    // Mode transitions in evidence.
    if (mode_ != mode_last_) {
      evidence_.Event("mode", ModeName(mode_.load()));
      mode_last_ = mode_.load();
    }

    // Watchdogs.
    const bool commanding = CommandingMode(mode_.load());
    const bool latched_before_sensors = safety_.latched();
    safety_.CheckSensors(now_ms, commanding);
    // A sensor latch raised by the call above is captured HERE, in the same iteration and before
    // the tilt read below copies the pelvis IMU stream, so the record shows the receive path at the latch
    // instant rather than after a later commit.  The capture is cheap: nothing is formatted or
    // written until the deferred emission after the damping dispatch.
    if (!latched_before_sensors && safety_.latched() && !receive_diag_latch_logged_) {
      receive_diag_latch_logged_ = true;
      latch_snapshot = CaptureReceiveDiagnostics();
      latch_snapshot_pending = true;
    }
    safety_.CheckJoy(now_ms, control_input_ == "ps5" && commanding);
    // Pelvis tilt (fall) watchdog. Source: /aima/hal/imu/torso/state — despite its
    // name this is the PELVIS-mount IMU on both hardware and sim (the sim's pelvis
    // sensor group imu_0 is real and valid at 500 Hz). The chest topic must never
    // feed this watchdog: on hardware it is the upper-torso mount, which legitimately
    // tilts far during arm motions (tennis swings), and in sim it is unusable (no
    // imu_1 sensors in the vendor model; see SIM_TORSO_IMU.md). Mark every cycle
    // under a short lock, compute outside. RL modes only can latch (JD covers
    // rigging/placement).
    {
      // Narrow copy of the pelvis IMU stream only: this runs at 500 Hz, so it must not copy the
      // joint streams (one shared lock used to make it wait behind them, and them behind it).
      const SensorImu imu = CopyTorsoImu();
      const bool   has_imu = imu.has;
      double       quat[4] = {imu.quat[0], imu.quat[1], imu.quat[2], imu.quat[3]};
      if (has_imu) {
        const double tilt_deg = TiltFromQuat(quat[0], quat[1], quat[2], quat[3]);
        if (tilt_deg >= 0.0) safety_.MarkTilt(tilt_deg, now_ms);
      }
      const bool rl_active = (mode_ == Mode::RL_BLEND || mode_ == Mode::RL_ACTIVE);
      safety_.CheckTilt(now_ms, rl_active);
    }
    // Non-critical (upper-body) staleness is report-only: emit an evidence event when the stale
    // SET changes, so the operator knows the arm is dark but the watchdog has not latched (and
    // will not drop the robot).  The comparison uses group NAMES only: StaleNonCriticalGroups
    // returns a growing age for an unchanged stale set, so comparing the ages would write one
    // event per control cycle.  The measured ages still appear in the event detail, at each
    // transition.  The transition back to an empty set is reported too, otherwise the last
    // stale report would stay the newest word in the evidence after the upper body recovered.
    {
      const auto stale_noncritical = safety_.StaleNonCriticalGroups(now_ms);
      std::vector<std::string> stale_names;
      stale_names.reserve(stale_noncritical.size());
      for (const auto &entry : stale_noncritical) stale_names.push_back(entry.first);
      if (stale_names != last_stale_noncritical_groups_) {
        last_stale_noncritical_groups_ = stale_names;
        if (stale_names.empty()) {
          evidence_.Event("sensor_stale_clear", "no non-critical group is stale");
        } else {
          std::string stale_detail;
          for (const auto &[group, age_ms] : stale_noncritical) {
            if (!stale_detail.empty()) stale_detail += ", ";
            stale_detail += group + " silent for " + std::to_string(age_ms) + " ms";
          }
          evidence_.Event("sensor_stale_report", stale_detail + " (non-critical: no latch)");
        }
      }
    }
    if (safety_.latched()) {
      // Watchdog latches (sensor/action/loop-gap/joy/tilt) latch without going through
      // EnterLatchedDamping, so they left no evidence event — the manifest stop_reason
      // was the only trace. Record it once here, at the source.
      if (mode_ != Mode::LATCHED_DAMPING) {
        evidence_.Event("latch", safety_.reason() + ": " + safety_.detail());
        mode_ = Mode::LATCHED_DAMPING;
      }
      // A stop invalidates outstanding VAE requests: nothing after this point can be commanded
      // from a request built before the stop.
      InvalidateVaeRequests();
      InvalidateDiffusionCommands();
      PublishDamping();
      // Only now, after the first damping dispatch, is the latch receive-path record written.
      if (latch_snapshot_pending) EmitReceiveDiagnostics(latch_snapshot, /*at_latch=*/true);
      continue;
    }

    // The manager owns the 50 Hz command source. The 500 Hz loop only reads its immutable
    // snapshot and composes the already accepted full-model command. No runner or manager lock
    // is taken on this path.
    if (mode_ == Mode::OBSERVE_ONLY) {
      if (vae_configured_ && !vae_diagnostic_started_) {
        std::string diagnostic_error;
        if (!EnsureVaeObserveOnlySession(&diagnostic_error)) {
          static long long last_diagnostic_warning_ms = -1;
          if (last_diagnostic_warning_ms < 0 || now_ms - last_diagnostic_warning_ms > 2000) {
            last_diagnostic_warning_ms = now_ms;
            RCLCPP_WARN(this->get_logger(), "[observe-only] VAE manager session not ready: %s",
                        diagnostic_error.c_str());
          }
        }
      }
      // Observe-only has no command publishers and therefore never publishes a fabricated hold.
      continue;
    }

    switch (mode_.load()) {
      case Mode::DAMPING:
      case Mode::LATCHED_DAMPING:
        PublishDamping();
        break;
      case Mode::JOINT_DEFAULT_TRANSITION:
      case Mode::JOINT_DEFAULT_HOLD: {
        Eigen::VectorXd measured = Eigen::VectorXd::Zero(metadata_.joint_names.size());
        {
          JointSample sample;  // per-name copies: each from its own group's stream and lock
          for (size_t i = 0; i < metadata_.joint_names.size(); ++i) {
            if (CopyJoint(metadata_.joint_names[i], &sample)) {
              measured(static_cast<Eigen::Index>(i)) = sample.position;
            }
          }
        }
        std::string hold_error;
        if (joint_default_runner_ == nullptr ||
            !joint_default_runner_->AdvanceControlStep(measured, dt_s, &hold_error)) {
          EnterLatchedDamping("joint_default_failure", hold_error);
          PublishDamping();
          break;
        }
        PublishedCommand command;
        if (policy_manager_ != nullptr && policy_manager_->ReadPublishable(&command) &&
            command.tag.runner == policy_family_owner::kJointDefault) {
          PublishManagerCommand(command);
        } else {
          PublishDamping();
        }
        if (mode_ == Mode::JOINT_DEFAULT_TRANSITION && joint_default_runner_->joint_default_complete()) {
          mode_ = Mode::JOINT_DEFAULT_HOLD;
          jd_complete_us_ = now_us;
          evidence_.Event("joint_default_complete", "manager-owned JOINT_DEFAULT trajectory complete");
          RCLCPP_INFO(this->get_logger(),
                      "[JOINT_DEFAULT] trajectory complete. Verify the posture, then press 'a' then '3' to engage the standing policy.");
        }
        break;
      }
      case Mode::RL_BLEND:
      case Mode::RL_ACTIVE: {
        PublishedCommand command;
        const bool publishable = policy_manager_ != nullptr && policy_manager_->ReadPublishable(&command);
        // G5 unit repair.  This call used to be four owner branches that all passed
        // `now_ms / 1000LL`, while MarkAction stores monotonic MILLISECONDS.  The watchdog then
        // compared a seconds value against a milliseconds value, so the age
        // `now_ms/1000 - last_action_ms` was a large NEGATIVE number and the 100 ms limit could
        // never be exceeded: the action watchdog was dead in every RL mode after the first
        // accepted action.  It takes the same monotonic-millisecond `now_ms` as every other
        // watchdog in this loop.  The typed value keeps the unit visible at the call site.
        safety_.CheckAction(safety_time::MonotonicTimeMs(now_ms), true);
        if (!publishable) {
          PublishDamping();
          break;
        }
        PublishManagerCommand(command);
        if (sim_configured_) SimUpdateSettle();
        if (mode_ == Mode::RL_BLEND && publishable && command.tag.runner != policy_family_owner::kJointDefault) {
          mode_ = Mode::RL_ACTIVE;
        }

        // Recovery remains an explicit manager request. The predecessor continues to own the
        // command until the standing successor passes the manager output path.
        if (!recovery_triggered_.load()) {
          const ActivePolicy active = active_policy_.load();
          if (active == ActivePolicy::TRACKING && RecoveryHandoverReady()) {
            (void)ExecuteRecoveryHandover();
          } else if (active == ActivePolicy::VAE_TRACKING && VaeRecoveryHandoverReady()) {
            (void)ExecuteVaeRecoveryHandover();
          }
        }
        break;
      }
      default:
        PublishDamping();
        break;
    }

    // Evidence for command runs: the ring holds 2500 samples, so recording at the policy
    // interval gives a ~50 s window. Without this a commanded run would leave no trace.
    const long long evidence_us = NowUs();
    if (evidence_us - last_evidence_us_ >= 20000) {
      last_evidence_us_ = evidence_us;
      RecordSample(safety_.WorstSensorAgeUs(now_ms));
    }
  }
}
