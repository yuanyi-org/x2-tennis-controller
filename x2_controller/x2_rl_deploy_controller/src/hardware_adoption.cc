// HardwareRuntime: policy loading, adoption and the manager wiring for all five families.
//
// The Load* / Adopt* pairs, the pipeline parameters, the manager configuration, the tracking
// reference probes and the joint tables.
//
// This is a partial-class split: every hardware_*.cc file in this package defines members of
// the one class declared in hardware_runtime.h.

#include "x2_rl_deploy_controller/hardware_runtime.h"
#include "x2_rl_deploy_controller/joint_pose_adapter.h"
#include "x2_rl_deploy_controller/joint_pose_runner.h"
#include "x2_rl_deploy_controller/anchor_contract.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"
#include "x2_rl_deploy_controller/ort_value_guard.h"
#include "x2_rl_deploy_controller/runtime_policy_logic.h"
#include "x2_rl_deploy_controller/ort_policy_engine.h"
#include "x2_rl_deploy_controller/x2_kinematics.h"
#include "x2_rl_deploy_controller/frame_timing.h"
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
using x2::detail::DefaultPlannerWorkerExecutable;
using x2::detail::DefaultPlannerChannelPath;
using x2::detail::JointDefaultPoseMatches;
using x2::detail::RuntimeObservationAdapter;
using x2::detail::VaeOrtPolicyEngine;
using x2::detail::DecodeSensorSnapshot;

bool HardwareRuntime::LoadPolicy()
{
  ort_env_ = std::make_shared<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "hardware_runtime");
  LoadedPolicy loaded;
  std::string error;
  if (!LoadStandingPolicy(cfg_, ort_env_, &loaded, &error)) {
    RCLCPP_ERROR(this->get_logger(), "standing policy loader failed: %s", error.c_str());
    return false;
  }
  AdoptStandingPolicy(&loaded);
  RCLCPP_INFO(this->get_logger(), "policy loaded from checked bytes: %s (obs %d, actions %zu)",
              cfg_.policy.path.c_str(), VelocityObservationWidth(metadata_),
              metadata_.joint_names.size());
  return true;
}

void HardwareRuntime::AdoptStandingPolicy(LoadedPolicy *loaded)
{
  // Move the session that was checked from the exact in-memory bytes.  Runtime never
  // reopens cfg_.policy.path after validation.
  ort_session_ = std::move(loaded->session);
  standing_policy_contract_json_ = LoadedPolicyJson(*loaded);
  standing_policy_model_sha256_ = loaded->spec.model_sha256;

  ort_output_names_ = std::move(loaded->output_names);
  ort_input_name_ = loaded->input_name;
  ort_output_name_ = loaded->output_name;
  metadata_ = std::move(loaded->metadata);
  adapter_.Init(metadata_, cfg_.policy.expect_input, cfg_.policy.expect_output);
}

bool HardwareRuntime::LoadTrackingPolicy()
{
  ResolvedPolicySpec spec;
  if (named_policy_mode_) {
    spec = selected_policy_spec_;
  } else {
    spec.name = "legacy-local-tracking";
    spec.model_path = cfg_.tracking.path;
    spec.family = PolicyFamily::TRACKING;
    spec.mode = ResolvedPolicyMode::LEGACY;
    // Deliberate legacy compatibility: local tracking uses the standing multiplier.
    spec.effective_gain_multiplier = cfg_.policy.gain_multiplier;
    spec.gain_source = "standing configuration (legacy local tracking)";
    spec.start_frame = cfg_.tracking.motion.start_frame;
    spec.frames_per_tick = cfg_.tracking.motion.frames_per_tick;
  }
  LoadedPolicy loaded;
  std::string loader_error;
  if (!LoadResolvedPolicy(spec, cfg_, ort_env_, &loaded, &loader_error)) {
    RCLCPP_ERROR(this->get_logger(), "tracking policy loader failed: %s", loader_error.c_str());
    return false;
  }
  if (!AdoptTrackingPolicy(&loaded, &loader_error)) {
    RCLCPP_ERROR(this->get_logger(), "tracking adapter setup failed: %s", loader_error.c_str());
    return false;
  }
  RCLCPP_INFO(this->get_logger(), "tracking policy loaded from checked bytes: %s (obs %d)",
              spec.name.c_str(), tracking_adapter_.observation_size());
  return true;
}

bool HardwareRuntime::AdoptTrackingPolicy(LoadedPolicy *loaded, std::string *error)
{
  // The checked byte-backed session is adopted directly. Do not reopen its path here.
  tracking_session_ = std::move(loaded->session);
  selected_policy_contract_json_ = LoadedPolicyJson(*loaded);
  tracking_policy_contract_json_ = selected_policy_contract_json_;
  selected_policy_model_sha256_ = loaded->spec.model_sha256;
  tracking_policy_model_sha256_ = loaded->spec.model_sha256;
  optional_policy_contract_jsons_.push_back(selected_policy_contract_json_);

  tracking_output_names_ = std::move(loaded->output_names);
  tracking_input_name_ = loaded->input_name;
  tracking_time_step_name_ = loaded->time_step_name;
  tracking_metadata_ = std::move(loaded->metadata);
  tracking_body_names_ = std::move(loaded->body_names);
  const std::string tracking_anchor_body_name = loaded->anchor_body_name;
  // Init validates the installed adapter with the same rules the family applies below
  // (tracking_adapter.cc: Init ends by calling Validate), so the live adapter's plan, anchor
  // contract and IMU source are exactly what the family's verdict accepted or refused.
  tracking_adapter_.Init(tracking_metadata_, "obs", "actions", tracking_anchor_body_name, tracking_body_names_);
  // Plan R7: the family object owns the adoption contract.  The installation above stays here
  // because it moves runtime state, and it stays FIRST, so the installed metadata, anchor
  // selection and body table are exactly what the contract accepts or refuses.
  const PolicyFamilyHost *family = FindPolicyFamilyHost(PolicyFamilyId::TRACKING);
  if (family == nullptr) {
    if (error != nullptr) *error = "tracking family host is not registered";
    return false;
  }
  PolicyFamilyAdoptFacts facts;
  facts.metadata = &tracking_metadata_;
  facts.anchor_body_name = tracking_anchor_body_name.c_str();
  facts.body_names = &tracking_body_names_;
  const PolicyFamilyAdoptVerdict verdict = family->Adopt(facts);
  if (!verdict.accepted) {
    if (error != nullptr) *error = verdict.refusal;
    return false;
  }
  // The chest IMU is only armed in the watchdog once a torso-IMU policy exists, so an
  // unused topic can never latch the controller.
  requires_torso_imu_ = tracking_adapter_.imu_source() == ImuSource::TORSO;
  if (error != nullptr) error->clear();
  return true;
}

bool HardwareRuntime::LoadVaePolicy()
{
  LoadedPolicy loaded;
  std::string error;
  if (!LoadResolvedPolicy(selected_policy_spec_, cfg_, ort_env_, &loaded, &error)) {
    RCLCPP_ERROR(this->get_logger(), "VAE policy loader failed: %s", error.c_str());
    return false;
  }
  if (!AdoptVaePolicy(&loaded, &error)) {
    RCLCPP_ERROR(this->get_logger(), "VAE adapter setup failed: %s", error.c_str());
    return false;
  }
  RCLCPP_INFO(this->get_logger(), "VAE tracking policy loaded from checked bytes: %s (%d frames, encoder+decoder)",
              vae_policy_name_.c_str(), vae_active_motion_.frame_count());
  return true;
}

bool HardwareRuntime::AdoptVaePolicy(LoadedPolicy *loaded, std::string *error)
{
  if (loaded == nullptr || !loaded->vae_encoder_session || !loaded->vae_decoder_session) {
    if (error) *error = "prepared VAE payload has no encoder or decoder session";
    return false;
  }
  if (!loaded->vae.contract.valid) {
    if (error) *error = "prepared VAE payload has no validated deployment contract";
    return false;
  }
  vae_encoder_session_ = std::move(loaded->vae_encoder_session);
  vae_decoder_session_ = std::move(loaded->vae_decoder_session);
  vae_bundle_ = std::move(loaded->vae);
  vae_policy_name_ = loaded->spec.name;
  vae_policy_contract_json_ = LoadedPolicyJson(*loaded);
  // The bundle's identity is its descriptor: the four other members are hash-bound to it.
  vae_policy_model_sha256_ = vae_bundle_.descriptor_sha256;
  selected_policy_contract_json_ = vae_policy_contract_json_;
  selected_policy_model_sha256_ = vae_policy_model_sha256_;
  optional_policy_contract_jsons_.push_back(vae_policy_contract_json_);
  // The bundle carries its own joint order, nominal pose, action scales and PD gains; the
  // VAE lane never borrows the standing policy's. (No observation metadata exists here: the
  // lane builds its two graph inputs through VaeTrackingAdapter, not the velocity adapter.)
  const VaeDeploymentContract &contract = vae_bundle_.contract;
  vae_metadata_ = PolicyMetadata{};
  vae_metadata_.joint_names = contract.joint_names;
  vae_metadata_.default_joint_pos.assign(contract.default_joint_position.begin(), contract.default_joint_position.end());
  vae_metadata_.action_scale.assign(contract.action_scales.begin(), contract.action_scales.end());
  vae_metadata_.joint_stiffness.assign(contract.kp.begin(), contract.kp.end());
  vae_metadata_.joint_damping.assign(contract.kd.begin(), contract.kd.end());
  if (vae_metadata_.joint_names.size() != vae_metadata_.default_joint_pos.size() ||
      vae_metadata_.joint_names.size() != vae_metadata_.action_scale.size() ||
      vae_metadata_.joint_names.size() != vae_metadata_.joint_stiffness.size() ||
      vae_metadata_.joint_names.size() != vae_metadata_.joint_damping.size()) {
    if (error) *error = "VAE contract joint/pose/scale/gain widths disagree";
    return false;
  }
  // Multi-member bundles: the adapter drives the runtime's own active-motion copy, so the
  // bundle's member tables stay pristine for later selections. Member 0 is the initial alias;
  // command engagements bind the operator's committed index.
  const VaeMemberPayload *first = vae_bundle_.SelectedMember(0);
  if (first == nullptr) { if (error) *error = "VAE bundle has no members"; return false; }
  vae_active_motion_ = first->motion;
  if (!vae_adapter_.Init(contract, &vae_active_motion_, error)) return false;
  return true;
}

bool HardwareRuntime::ValidateVaeJointDefaultCompatibility(std::string *error) const
{
  if (!vae_bundle_.contract.valid) {
    if (error) *error = "VAE contract is not validated";
    return false;
  }
  return JointDefaultPoseMatches(metadata_, params_, vae_bundle_.contract, "VAE", error);
}

bool HardwareRuntime::AdoptFlowPolicy(LoadedPolicy *loaded, std::string *error)
{
  // The flow bundle is the same D5 closure and lane as the diffusion bundle; only the payload
  // member and the manager runner identity differ.  Name the flow slot here, then run the one
  // shared plan-lane adoption, which reads the family-selected payload.
  if (loaded == nullptr || !loaded->flow.closure_verified) {
    if (error) *error = "prepared flow D5 payload has no verified closure";
    return false;
  }
  return AdoptDiffusionPolicy(loaded, error);
}

bool HardwareRuntime::AdoptJointPosePolicy(LoadedPolicy *loaded, std::string *error)
{
  const auto fail = [error](const std::string &text) {
    if (error) *error = text;
    return false;
  };
  if (loaded == nullptr) return fail("prepared joint-pose policy is null");
  if (!loaded->joint_pose.closure_verified) {
    return fail("prepared joint-pose payload has no verified closure");
  }
  // The family object owns the adoption contract, exactly as for the other registered families.
  const PolicyFamilyHost *family = FindPolicyFamilyHost(PolicyFamilyId::JOINT_POSE_TRACKING);
  if (family == nullptr) return fail("joint-pose family host is not registered");
  PolicyFamilyAdoptFacts facts;
  facts.metadata = &loaded->metadata;
  facts.anchor_body_name = loaded->anchor_body_name.c_str();
  facts.body_names = &loaded->body_names;
  const PolicyFamilyAdoptVerdict verdict = family->Adopt(facts);
  if (!verdict.accepted) return fail(verdict.refusal);
  // The report must read the payload before the runtime takes ownership of its bytes.
  const std::string policy_json = LoadedPolicyJson(*loaded);
  if (!ResolveAnchorContract(loaded->anchor_body_name, loaded->body_names,
                             loaded->observation_plan.requirements().reference_anchor_orientation,
                             &joint_pose_anchor_contract_, error)) {
    return false;
  }
  if (!RejectTorsoImuGravity(joint_pose_anchor_contract_,
                             loaded->observation_plan.requirements().projected_gravity, error)) {
    return false;
  }
  joint_pose_tracker_session_ = std::move(loaded->session);
  joint_pose_metadata_ = std::move(loaded->metadata);
  joint_pose_payload_ = std::move(loaded->joint_pose);
  joint_pose_policy_name_ = loaded->spec.name;
  joint_pose_policy_contract_json_ = policy_json;
  joint_pose_policy_model_sha256_ = loaded->spec.model_sha256;
  selected_policy_contract_json_ = joint_pose_policy_contract_json_;
  selected_policy_model_sha256_ = joint_pose_policy_model_sha256_;
  optional_policy_contract_jsons_.push_back(joint_pose_policy_contract_json_);
  joint_pose_configured_ = true;
  if (error != nullptr) error->clear();
  return true;
}

namespace
{
/// Copy the operator's root-velocity tuning into the lane.  Both measured-state branches call it:
/// the lane forwards these five values to the owner runtime, which is their only reader, so a file
/// that names a speed, a strength, a row range or a gradient clip reaches the samplers instead of
/// leaving them on the runtime defaults.
void ApplyVelocityGuidanceLaneConfig(const HardwareConfig &cfg, DiffusionLaneConfig *lane_config)
{
  lane_config->velocity_guidance_speed_mps = cfg.velocity_guidance.speed_mps;
  lane_config->velocity_guidance_strength = cfg.velocity_guidance.strength;
  lane_config->velocity_guidance_gradient_clip_norm = cfg.velocity_guidance.gradient_clip_norm;
  lane_config->velocity_guidance_first_row = cfg.velocity_guidance.first_row;
  lane_config->velocity_guidance_last_row = cfg.velocity_guidance.last_row;
}
}  // namespace

bool HardwareRuntime::AdoptDiffusionPolicy(LoadedPolicy *loaded, std::string *error)
{
  const auto fail = [error](const std::string &text) {
    if (error) *error = text;
    return false;
  };
  if (loaded == nullptr) {
    return fail("prepared D5 policy is null");
  }
  // The two D5 families own separate payload members.  The lane and its configuration are
  // shared; the selected bundle family is the only thing that chooses the member.
  const bool flow_family = loaded->spec.family == PolicyFamily::FLOW_TRACKING;
  const x2::d5::DiffusionBundlePayload &bundle = flow_family ? loaded->flow : loaded->diffusion;
  if (!bundle.closure_verified) {
    return fail("prepared D5 payload has no verified closure");
  }
  // Exactly one measured-state declaration decides which provider this lane reads.  A simulation
  // snapshot can never authorise hardware operation and a hardware declaration can never read the
  // simulator packet, so a configuration that declares both is refused instead of resolved.
  const bool hardware_source = cfg_.root_state.configured;
  const bool simulation_source = cfg_.sim.configured && cfg_.sim.diffusion.configured &&
                                 !cfg_.sim.diffusion.snapshot_path.empty();
  if (hardware_source && cfg_.sim.configured && cfg_.sim.diffusion.configured) {
    return fail("the D5 lane cannot declare both a sim.diffusion snapshot and a "
                "hardware.root_state measured-state source");
  }
  if (!hardware_source && !simulation_source) {
    return fail("diffusion_tracking requires an explicit measured-state declaration: "
                "hardware.root_state for a hardware launch, or a sim.diffusion snapshot "
                "for a simulation launch");
  }
  if (hardware_source) {
    // The lane and worker settings of a hardware launch are declared under hardware.diffusion;
    // the measurement itself comes from hardware.root_state and from the HAL sensors.
    if (!cfg_.diffusion.configured) {
      return fail("the hardware D5 lane requires an explicit hardware.diffusion "
                  "lane-configuration block");
    }
    if (!cfg_.diffusion.zero_fill_history && !cfg_.diffusion.history_injection) {
      return fail("the hardware D5 lane requires hardware.diffusion.history_init: zero_fill or "
                  "encode_reference, so the standing policy keeps command ownership until the first "
                  "planned action");
    }
  } else if (cfg_.sim.diffusion.expected_bodies.size() != static_cast<size_t>(x2::d5::kBodyCount)) {
    return fail("sim.diffusion.expected_bodies must list the frozen 20 body names in contract order");
  }
  const x2::d5::DiffusionBundleContract &contract = bundle.contract;
  const VaeDeploymentContract &reference = bundle.bootstrap_vae.contract;

  // The D5 action contract carries its own joint order, nominal pose, action scales and PD
  // gains; the lane never borrows the standing policy's, exactly like the VAE lane.
  diffusion_metadata_ = PolicyMetadata{};
  diffusion_metadata_.joint_names = reference.joint_names;
  diffusion_metadata_.default_joint_pos.assign(reference.default_joint_position.begin(),
                                                reference.default_joint_position.end());
  diffusion_metadata_.action_scale.assign(reference.action_scales.begin(), reference.action_scales.end());
  diffusion_metadata_.joint_stiffness.assign(reference.kp.begin(), reference.kp.end());
  diffusion_metadata_.joint_damping.assign(reference.kd.begin(), reference.kd.end());
  if (diffusion_metadata_.joint_names.size() != diffusion_metadata_.default_joint_pos.size() ||
      diffusion_metadata_.joint_names.size() != diffusion_metadata_.action_scale.size() ||
      diffusion_metadata_.joint_names.size() != diffusion_metadata_.joint_stiffness.size() ||
      diffusion_metadata_.joint_names.size() != diffusion_metadata_.joint_damping.size()) {
    return fail("D5 action contract joint/pose/scale/gain widths disagree");
  }

  DiffusionLaneConfig lane_config;
  if (hardware_source) {
    lane_config.hardware_state_source = true;
    // The runtime owns the measured-state read: it holds the estimator subscription and the HAL
    // sensor snapshot the assembly needs.  The lane only consumes the complete world state.
    lane_config.hardware_state_reader = [this](x2::d5::SimWorldSnapshot* snapshot,
                                               std::string* reader_error) {
      return ReadHardwareStateSnapshot(snapshot, reader_error);
    };
    lane_config.planner_worker_executable = cfg_.diffusion.worker_executable.empty()
                                                ? DefaultPlannerWorkerExecutable()
                                                : cfg_.diffusion.worker_executable;
    lane_config.request_channel_path = cfg_.diffusion.request_channel.empty()
                                           ? DefaultPlannerChannelPath()
                                           : cfg_.diffusion.request_channel;
    lane_config.segment_id = cfg_.diffusion.segment_id;
    lane_config.zero_fill_history = cfg_.diffusion.zero_fill_history;
    lane_config.history_injection = cfg_.diffusion.history_injection;
    lane_config.history_start_frame = cfg_.diffusion.history_start_frame;
    lane_config.injection_state_from_reference = cfg_.diffusion.history_state_from_reference;
    lane_config.current_state_from_reference = cfg_.diffusion.current_state_from_reference;
    lane_config.noise_fill_absent = cfg_.diffusion.noise_fill_absent;
    lane_config.noise_fill_history = cfg_.diffusion.noise_fill_history;
    lane_config.plan_chaining = cfg_.diffusion.plan_chaining;
    lane_config.clamp_ratio = cfg_.diffusion.clamp_ratio;
    lane_config.plan_frame_frozen = cfg_.diffusion.plan_frame_frozen;
    lane_config.plan_frame_origin_specified = cfg_.diffusion.plan_frame_origin_specified;
    lane_config.cycle_trace_records = cfg_.diffusion.cycle_trace_records;
    lane_config.phase_selection = cfg_.diffusion.phase_selection;
    // The lead and the search-back are the pose walk's two knobs.  They were parsed and then dropped
    // here, so the lane ran its 1/1 defaults and the file's 10/10 had no effect.
    lane_config.phase_lead_rows = cfg_.diffusion.phase_lead_rows;
    lane_config.phase_search_back_rows = cfg_.diffusion.phase_search_back_rows;
    lane_config.denoise_delay_ms = cfg_.diffusion.denoise_delay_ms;
    lane_config.pose_error_body_weight = cfg_.diffusion.pose_error_body_weight;
    lane_config.pose_error_root_weight = cfg_.diffusion.pose_error_root_weight;
    lane_config.pose_error_orientation_weight = cfg_.diffusion.pose_error_orientation_weight;
    lane_config.phase_lock_break_ticks = cfg_.diffusion.phase_lock_break_ticks;
    lane_config.decode_extra_lead_rows = cfg_.diffusion.decode_extra_lead_rows;
    lane_config.denoiser_execution_provider = cfg_.diffusion.execution_provider;
    lane_config.planner_ready_timeout_ms = cfg_.diffusion.planner_ready_timeout_ms;
    ApplyVelocityGuidanceLaneConfig(cfg_, &lane_config);
  } else {
    lane_config.snapshot.snapshot_path = cfg_.sim.diffusion.snapshot_path;
    lane_config.snapshot.require_expected_body_names = true;
    for (size_t i = 0; i < static_cast<size_t>(x2::d5::kBodyCount); ++i) {
      lane_config.snapshot.expected_body_names[i] = cfg_.sim.diffusion.expected_bodies[i];
    }
    lane_config.snapshot.max_age_us = static_cast<x2::d5::MonotonicTimeUs>(
        contract.max_source_age_seconds * 1e6);
    lane_config.snapshot.max_future_skew_us = static_cast<x2::d5::MonotonicTimeUs>(
        contract.max_future_skew_seconds * 1e6);
    lane_config.snapshot.require_expected_model_identity = cfg_.sim.diffusion.require_model_identity;
    lane_config.snapshot.expected_model_identity = cfg_.sim.diffusion.expected_model_identity;
    lane_config.snapshot.require_expected_trial_generation = cfg_.sim.diffusion.require_trial_generation;
    lane_config.snapshot.expected_trial_generation = cfg_.sim.diffusion.expected_trial_generation;
    lane_config.planner_worker_executable = cfg_.sim.diffusion.worker_executable.empty()
                                                ? DefaultPlannerWorkerExecutable()
                                                : cfg_.sim.diffusion.worker_executable;
    lane_config.request_channel_path = cfg_.sim.diffusion.request_channel.empty()
                                           ? DefaultPlannerChannelPath()
                                           : cfg_.sim.diffusion.request_channel;
    lane_config.segment_id = cfg_.sim.diffusion.segment_id;
    lane_config.zero_fill_history = cfg_.sim.diffusion.zero_fill_history;
    lane_config.history_injection = cfg_.sim.diffusion.history_injection;
    lane_config.history_start_frame = cfg_.sim.diffusion.history_start_frame;
    lane_config.injection_state_from_reference = cfg_.sim.diffusion.history_state_from_reference;
    lane_config.current_state_from_reference = cfg_.sim.diffusion.current_state_from_reference;
    lane_config.noise_fill_absent = cfg_.sim.diffusion.noise_fill_absent;
    lane_config.noise_fill_history = cfg_.sim.diffusion.noise_fill_history;
    lane_config.plan_chaining = cfg_.sim.diffusion.plan_chaining;
    lane_config.clamp_ratio = cfg_.sim.diffusion.clamp_ratio;
    lane_config.plan_frame_frozen = cfg_.sim.diffusion.plan_frame_frozen;
    lane_config.plan_frame_origin_specified = cfg_.sim.diffusion.plan_frame_origin_specified;
    lane_config.cycle_trace_records = cfg_.sim.diffusion.cycle_trace_records;
    lane_config.phase_selection = cfg_.sim.diffusion.phase_selection;
    // See the hardware branch: without these two the walk ignores the configured lead.
    lane_config.phase_lead_rows = cfg_.sim.diffusion.phase_lead_rows;
    lane_config.phase_search_back_rows = cfg_.sim.diffusion.phase_search_back_rows;
    lane_config.denoise_delay_ms = cfg_.sim.diffusion.denoise_delay_ms;
    lane_config.pose_error_body_weight = cfg_.sim.diffusion.pose_error_body_weight;
    lane_config.pose_error_root_weight = cfg_.sim.diffusion.pose_error_root_weight;
    lane_config.pose_error_orientation_weight = cfg_.sim.diffusion.pose_error_orientation_weight;
    lane_config.phase_lock_break_ticks = cfg_.sim.diffusion.phase_lock_break_ticks;
    lane_config.decode_extra_lead_rows = cfg_.sim.diffusion.decode_extra_lead_rows;
    lane_config.denoiser_execution_provider = cfg_.sim.diffusion.execution_provider;
    // The worker pays the accelerator kernel compilation before it reports READY, so the startup
    // bound must cover a first-ever compile on this machine.  CPU keeps the historical default.
    lane_config.planner_ready_timeout_ms = cfg_.sim.diffusion.planner_ready_timeout_ms;
    // Explicit production noise seed: never a Torch generator-state byte blob, and never all
    // zeros (the owner replaces an all-zero state with a documented frozen fallback).
    lane_config.initial_rng_state = {0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL,
                                     0x94d049bb133111ebULL, 0x2545f4914f6cdd1dULL};
    ApplyVelocityGuidanceLaneConfig(cfg_, &lane_config);
  }

  diffusion_hardware_state_ = hardware_source;

  // The contract-derived evidence identity is captured before the closure is retained.
  const std::string policy_json = LoadedPolicyJson(*loaded);
  const std::string descriptor_sha256 = bundle.descriptor_sha256;
  if (flow_family) {
    diffusion_payload_ = std::move(loaded->flow);
  } else {
    diffusion_payload_ = std::move(loaded->diffusion);
  }
  diffusion_lane_config_ = lane_config;
  // The a+8 menu lists the verified guidance references of this bundle. They are parsed once
  // here, before any engagement: no control tick reads a file, and a bundle that declares a
  // reference it cannot verify is refused as a broken install instead of silently listing none.
  guidance_references_.clear();
  {
    std::string reference_error;
    if (!x2::d5::LoadGuidanceReferences(diffusion_payload_, &guidance_references_, &reference_error)) {
      return fail("D5 guidance references rejected: " +
                  (reference_error.empty() ? std::string("unknown load error") : reference_error));
    }
  }
  // Adoption/preflight RETAINS the verified closure and the resolved lane settings.  It does
  // NOT start the planner worker and does NOT read a live simulator snapshot: only an explicit
  // a+7 (PREPARE_BOOTSTRAP, serviced on the owner thread) starts a fresh lane.
  diffusion_policy_name_ = loaded->spec.name;
  diffusion_policy_model_sha256_ = descriptor_sha256;
  diffusion_policy_contract_json_ = policy_json;
  selected_policy_contract_json_ = diffusion_policy_contract_json_;
  selected_policy_model_sha256_ = diffusion_policy_model_sha256_;
  optional_policy_contract_jsons_.push_back(diffusion_policy_contract_json_);
  return true;
}

bool HardwareRuntime::LoadVendorTrackingPolicy()
{
  ResolvedPolicySpec spec;
  if (named_policy_mode_) {
    spec = selected_policy_spec_;
  } else {
    spec.name = "legacy-vendor-tracking";
    spec.model_path = cfg_.vendor_tracking.path;
    spec.vendor_config_path = cfg_.vendor_tracking.vendor_config;
    spec.family = PolicyFamily::VENDOR_TRACKING;
    spec.mode = ResolvedPolicyMode::LEGACY;
    spec.simulation_only = true;
    spec.effective_gain_multiplier = cfg_.vendor_tracking.gain_multiplier;
    spec.gain_source = "vendor tracking configuration";
    spec.start_frame = cfg_.vendor_tracking.motion.start_frame;
    spec.frames_per_tick = cfg_.vendor_tracking.motion.frames_per_tick;
  }
  LoadedPolicy loaded;
  std::string loader_error;
  if (!LoadResolvedPolicy(spec, cfg_, ort_env_, &loaded, &loader_error)) {
    RCLCPP_ERROR(this->get_logger(), "vendor tracking policy loader failed: %s", loader_error.c_str());
    return false;
  }
  if (!AdoptVendorTrackingPolicy(&loaded, &loader_error)) {
    RCLCPP_ERROR(this->get_logger(), "vendor tracking adapter setup failed: %s", loader_error.c_str());
    return false;
  }
  RCLCPP_INFO(this->get_logger(), "vendor tracking policy loaded from checked bytes: %s", spec.name.c_str());
  return true;
}

bool HardwareRuntime::AdoptVendorTrackingPolicy(LoadedPolicy *loaded, std::string *error)
{
  vendor_tracking_session_ = std::move(loaded->session);
  selected_policy_contract_json_ = LoadedPolicyJson(*loaded);
  vendor_policy_contract_json_ = selected_policy_contract_json_;
  vendor_policy_model_sha256_ = loaded->spec.model_sha256;
  selected_policy_model_sha256_ = loaded->spec.model_sha256;
  optional_policy_contract_jsons_.push_back(selected_policy_contract_json_);
  vendor_tracking_time_step_name_ = loaded->time_step_name;
  vendor_tracking_metadata_ = std::move(loaded->metadata);
  vendor_tracking_end_frame_ = loaded->vendor_end_frame;
  vendor_tracking_warmup_frames_ = loaded->vendor_warmup_frames;
  vendor_tracking_adapter_.Init(vendor_tracking_metadata_);
  // Plan R7: the family object owns the adoption contract.  The installation above stays here
  // because it moves runtime state, and it stays FIRST, so the installed metadata is exactly the
  // metadata the contract accepts or refuses.
  const PolicyFamilyHost *family = FindPolicyFamilyHost(PolicyFamilyId::VENDOR_TRACKING);
  if (family == nullptr) {
    if (error != nullptr) *error = "vendor tracking family host is not registered";
    return false;
  }
  PolicyFamilyAdoptFacts facts;
  facts.metadata = &vendor_tracking_metadata_;
  const PolicyFamilyAdoptVerdict verdict = family->Adopt(facts);
  if (!verdict.accepted) {
    if (error != nullptr) *error = verdict.refusal;
    return false;
  }
  if (error != nullptr) error->clear();
  return true;
}

void HardwareRuntime::ConfigureTwistCommandSource()
{
  if (twist_command_source_ != nullptr) return;
  if (cfg_.command.twist_source == "keyboard") {
    // Throws on an invalid table; the config loader has already refused that launch, so reaching
    // the throw here would be a programming error, not an operator one.
    auto keyboard = std::make_shared<x2::d5::KeyboardTwistSource>(cfg_.command.twist);
    keyboard_twist_source_ = keyboard;
    twist_command_source_   = keyboard;
    RCLCPP_INFO(this->get_logger(),
                "operator velocity: source=keyboard up=%.2f down=%.2f left=%.2f right=%.2f m/s "
                "first_hold=%.0f ms repeat_hold=%.0f ms toggle=%s alias_w=%s",
                keyboard->config().forward_x, keyboard->config().backward_x,
                keyboard->config().left_y, keyboard->config().right_y,
                keyboard->config().first_press_hold_ms, keyboard->config().repeat_hold_ms,
                keyboard->config().toggle ? "yes" : "no",
                keyboard->config().forward_alias ? "yes" : "no");
    return;
  }
  // The absent-block default: always (0,0,0), so a launch that does not configure the block
  // behaves exactly as it did before the seam existed.
  twist_command_source_ = std::make_shared<x2::d5::ZeroTwistSource>();
}

bool HardwareRuntime::AdoptPreparedPolicies(PreparedLaunch *prepared, std::string *error)
{
  // The prepared payload already resolved specs, read/hashed the bytes, compiled the plans,
  // and ran the bounded probe under the same PrepareControllerLaunch path that --check-config
  // uses. Here the node consumes those exact checked sessions rather than resolving/reopening.
  ort_env_ = prepared->environment;
  // Operator velocity intent exists before any runner is built, so a handover cannot reset a held
  // key and both velocity families read the same instance.
  ConfigureTwistCommandSource();
  if (!prepared->standing || !prepared->standing->session) { if (error) *error = "prepared launch has no standing policy"; return false; }
  AdoptStandingPolicy(prepared->standing.get());
  if (prepared->standing_override) {
    standing_export_session_ = std::move(prepared->standing_override->session);
    standing_export_contract_json_ = LoadedPolicyJson(*prepared->standing_override);
    standing_export_model_sha256_ = prepared->standing_override->spec.model_sha256;
    standing_export_input_name_ = prepared->standing_override->input_name;
    standing_export_output_name_ = prepared->standing_override->output_name;
    standing_export_metadata_ = std::move(prepared->standing_override->metadata);
    standing_export_configured_ = true;
    // The manifest names every policy the launch could run, so the 'a'+3 override has to be in
    // it: without this line a run can engage it and the manifest would still describe only the
    // tennis export, which is exactly what happened on the first .234 run of this release.
    optional_policy_contract_jsons_.push_back(standing_export_contract_json_);
  }
  if (prepared->tracking) {
    if (!AdoptTrackingPolicy(prepared->tracking.get(), error)) return false;
    tracking_configured_ = true;
  }
  if (prepared->vendor) {
    if (!AdoptVendorTrackingPolicy(prepared->vendor.get(), error)) return false;
    vendor_tracking_configured_ = true;
  }
  if (prepared->vae) {
    if (!AdoptVaePolicy(prepared->vae.get(), error)) return false;
    vae_configured_ = true;
  }
  if (prepared->diffusion) {
    if (!AdoptDiffusionPolicy(prepared->diffusion.get(), error)) return false;
    diffusion_configured_ = true;
  }
  if (prepared->flow) {
    if (!AdoptFlowPolicy(prepared->flow.get(), error)) return false;
    // The shared plan-lane flag covers both D5 families; the runner identity is chosen from the
    // selected bundle family when the policy manager is configured.
    diffusion_configured_ = true;
  }
  if (prepared->joint_pose) {
    if (!AdoptJointPosePolicy(prepared->joint_pose.get(), error)) return false;
  }
  if (error) error->clear();
  return true;
}

JointCommandPipeline::Params HardwareRuntime::BuildPipelineParams(const std::vector<std::string> &joint_order)
{
  JointCommandPipeline::Params params;
  for (const auto &[area, infos] : robot_model) {
    (void)area;
    for (const auto &info : infos) {
      params.limits[info.name] = {info.lower_limit, info.upper_limit};
    }
  }
  params.clamp_to_limits    = true;

  // JOINT_DEFAULT gains/pose: measured values when the config selects them, otherwise the
  // pipeline falls back to exported gains x gain_multiplier and the exported default pose.
  // The arrays are aligned with the argument joint order (which may differ between the
  // standing and tracking policies - the tracking export orders the wrist/head joints
  // differently from robot_model.h).
  if (native_profile_.HasJointDefault() && cfg_.joint_default.gain_source == "native_profile") {
    const int n = static_cast<int>(joint_order.size());
    params.jd_stiffness = Eigen::VectorXd(n);
    params.jd_damping   = Eigen::VectorXd(n);
    for (int i = 0; i < n; ++i) {
      const auto &row = native_profile_.joint_default.at(joint_order[static_cast<size_t>(i)]);
      params.jd_stiffness(i) = row.stiffness;
      params.jd_damping(i)   = row.damping;
    }
  }
  if (native_profile_.HasJointDefault() && cfg_.joint_default.pose_source == "native_joint_default") {
    const int n = static_cast<int>(joint_order.size());
    params.jd_pose = Eigen::VectorXd(n);
    for (int i = 0; i < n; ++i) {
      params.jd_pose(i) = native_profile_.joint_default.at(joint_order[static_cast<size_t>(i)]).position;
    }
  }
  if (cfg_.joint_default.pose_source == "config") {
    // Operator-owned hold target.  Every policy joint must be present: a partially specified hold
    // pose would silently mix a tuned wrist with the exported default elsewhere, and the resulting
    // pose cannot be read off the config.
    const int n = static_cast<int>(joint_order.size());
    params.jd_pose = Eigen::VectorXd(n);
    for (int i = 0; i < n; ++i) {
      const std::string &name = joint_order[static_cast<size_t>(i)];
      const auto         it   = cfg_.joint_default.pose.find(name);
      if (it == cfg_.joint_default.pose.end()) {
        throw std::runtime_error("joint_default.pose misses policy joint '" + name + "'");
      }
      params.jd_pose(i) = it->second;
    }
  }
  return params;
}

namespace
{
/// The vendor_tracking family's policy-manager runner and adaptor id.  The family host owns that
/// string (`manager_runner_id` in `src/policy_family_vendor_tracking.cc`) and the engage path
/// reads the same field for its ownership request, so the registration below and the request
/// cannot name different runners.  A host that is not registered is a build error - the table in
/// `src/policy_family_registry.cc` is a compile-time list - so this throws rather than register a
/// runner under a second spelling of the id.
std::string VendorTrackingRunnerId()
{
  const PolicyFamilyHost *family = FindPolicyFamilyHost(PolicyFamilyId::VENDOR_TRACKING);
  if (family == nullptr) throw std::runtime_error("vendor tracking family host is not registered");
  return family->EvidenceIdentity().manager_runner_id;
}
}  // namespace

void HardwareRuntime::ConfigurePolicyManager()
{
  RobotModel manager_model;
  const std::array<std::pair<const char*, JointArea>, 4> areas = {
      std::make_pair("arm", JointArea::ARM), std::make_pair("head", JointArea::HEAD),
      std::make_pair("leg", JointArea::LEG), std::make_pair("waist", JointArea::WAIST)};
  for (const auto& [name, area] : areas) {
    RobotJointGroup group;
    group.name = name;
    const auto model_it = robot_model.find(area);
    if (model_it != robot_model.end()) {
      for (const JointInfo& info : model_it->second) group.joint_names.push_back(info.name);
    }
    manager_model.groups.push_back(std::move(group));
  }

  PolicyManagerConfig manager_config;
  manager_config.robot_model = std::move(manager_model);
  manager_config.manager_hz = cfg_.command.inference_hz;
  manager_config.max_handover_attempts = 3;
  manager_config.mark_action = [this]() {
    safety_.MarkAction(safety_time::ToMilliseconds(safety_time::MonotonicTimeUs(NowUs())));
  };
  manager_config.ownership_change_listener = [this](const OwnershipChangeEvent& event) {
    (void)event;
    // The manager has already atomically committed the successor before this callback. Mirror
    // that owner before the release callback selects its settle-reference lane.
    SyncActivePolicyFromManager();
    if (sim_release_listener_ != nullptr) (void)sim_release_listener_->OnOwnershipChange(event);
  };
  policy_manager_ = std::make_unique<PolicyManager>(std::move(manager_config));
  if (!policy_manager_->configuration_error().empty()) {
    throw std::runtime_error("policy manager configuration failed: " + policy_manager_->configuration_error());
  }

  sim_release_listener_ = std::make_unique<SimHarnessReleaseListener>(SimHarnessReleaseListenerOptions{
      sim_configured_, observe_only_, [this]() {
        const bool released = SimReleaseHarness();
        // `on_engage` is the pre-ball-key coupling: the shim no longer clears the ball weld on the
        // band release, so the controller writes the second command itself.  In `key` mode the ball
        // stays welded until the operator presses the release byte.
        if (released && cfg_.sim.ball_release == HardwareConfig::Sim::BallRelease::ON_ENGAGE) {
          (void)SimReleaseBall();
        }
        if (!released) {
          const ActivePolicy policy = active_policy_.load();
          if (policy == ActivePolicy::TRACKING) {
            std::lock_guard<std::mutex> lock(tracking_adapter_mutex_);
            tracking_adapter_.HoldReference(false);
            if (tracking_runner_ != nullptr) tracking_runner_->HoldReference(false);
          } else if (policy == ActivePolicy::VENDOR_TRACKING) {
            std::lock_guard<std::mutex> lock(vendor_tracking_adapter_mutex_);
            vendor_tracking_adapter_.HoldReference(false);
            if (vendor_runner_ != nullptr) vendor_runner_->HoldReference(false);
          } else if (policy == ActivePolicy::VAE_TRACKING) {
            vae_reference_hold_ = false;
            if (vae_runner_ != nullptr) vae_runner_->SetReferenceHeld(false);
          }
          return false;
        }
        const ActivePolicy policy = active_policy_.load();
        if (cfg_.sim.settle_s > 0.0 &&
            (policy == ActivePolicy::TRACKING || policy == ActivePolicy::VENDOR_TRACKING ||
             policy == ActivePolicy::VAE_TRACKING || ActiveIsPlanLane(policy))) {
          sim_settle_policy_ = policy;
          sim_settle_start_ = std::chrono::steady_clock::now();
          sim_settle_active_ = true;
        } else if (policy == ActivePolicy::VAE_TRACKING) {
          vae_reference_hold_ = false;
          if (vae_runner_ != nullptr) vae_runner_->SetReferenceHeld(false);
        } else if (policy == ActivePolicy::TRACKING) {
          std::lock_guard<std::mutex> lock(tracking_adapter_mutex_);
          tracking_adapter_.HoldReference(false);
          if (tracking_runner_ != nullptr) tracking_runner_->HoldReference(false);
        } else if (policy == ActivePolicy::VENDOR_TRACKING) {
          std::lock_guard<std::mutex> lock(vendor_tracking_adapter_mutex_);
          vendor_tracking_adapter_.HoldReference(false);
          if (vendor_runner_ != nullptr) vendor_runner_->HoldReference(false);
        }
        return true;
      }});

  const auto fault_probe = [this](std::string* why) {
    if (safety_.latched()) {
      if (why != nullptr) *why = safety_.reason();
      return true;
    }
    return false;
  };
  const auto register_adapter = [this](const std::string& id) {
    std::string error;
    if (!policy_manager_->RegisterAdaptor(std::make_unique<RuntimeObservationAdapter>(id), &error)) {
      throw std::runtime_error("policy manager adapter registration failed: " + error);
    }
  };
  const auto register_runner = [this](const std::string& id, std::unique_ptr<PolicyRunner> runner) {
    RunnerRegistration registration{id, id, Generation{1}};
    PolicyRunner* pointer = runner.get();
    std::string error;
    if (!policy_manager_->RegisterRunner(registration, std::move(runner), &error)) {
      throw std::runtime_error("policy manager runner registration failed: " + error);
    }
    return pointer;
  };

  register_adapter(policy_family_owner::kStandingPolicy);
  // The two velocity families (standing and tennis) share every runner option except the id, the
  // parameters and the observation width, so they are built here once.
  const auto velocity_options = [this, &fault_probe](
                                    const std::string& id,
                                    const JointCommandPipeline::Params& pipeline,
                                    const PolicyMetadata& source) {
    SourceRunnerOptions options;
    options.runner_id = id;
    options.adaptor_name = id;
    options.generation = 1;
    options.metadata = source;
    options.pipeline_params = pipeline;
    // `policy.gain_multiplier` by default; the standing lane overrides it after the call when the
    // config declares a `standing_policy` with its own multiplier.
    options.gain_multiplier = cfg_.policy.gain_multiplier;
    options.inference_dt_s = 1.0 / static_cast<double>(cfg_.command.inference_hz);
    options.observation_size = static_cast<std::size_t>(VelocityObservationWidth(source));
    options.cadence = Cadence{static_cast<double>(cfg_.command.inference_hz), false, 1};
    options.fault_probe = fault_probe;
    // Only the runners built here declare `NeedsTwistCommand()`, which is why the source is
    // injected here and nowhere else: the JOINT_DEFAULT hold and every diffusion runner keep the
    // null source and the pre-seam behaviour.
    options.command_source = twist_command_source_;
    return options;
  };
  // The 'a'+3 standing lane runs ONE export.  When the config names a `standing_policy`, that
  // export replaces `policy` in this lane and nothing else changes: same owner id, same blend,
  // same gains machinery, same evidence name.  The two exports differ in their observation width
  // (102 with six terms against 112 with the ball history) and in their action width (31 joints
  // against 29), so the lane is built from the export it will actually run and the observation is
  // built from that export's own metadata.  Nothing is hand-fed and no width is assumed.
  const bool standing_swap = standing_export_configured_ && standing_export_session_ != nullptr;
  const PolicyMetadata& standing_source = standing_swap ? standing_export_metadata_ : metadata_;
  Ort::Session* const standing_session =
      standing_swap ? standing_export_session_.get() : ort_session_.get();
  const std::string& standing_input = standing_swap ? standing_export_input_name_ : ort_input_name_;
  const std::string& standing_output = standing_swap ? standing_export_output_name_ : ort_output_name_;
  const double standing_gain =
      standing_swap ? cfg_.standing_policy.gain_multiplier : cfg_.policy.gain_multiplier;
  {
    SourceRunnerOptions options =
        velocity_options(policy_family_owner::kStandingPolicy, params_, standing_source);
    options.gain_multiplier = standing_gain;
    auto adapter = std::make_unique<VelocityAdapter>();
    // params_.jd_pose is the operator hold target (`joint_default.pose`); the adapter needs it to
    // hold the joints an export with a named action subset does not command.
    adapter->Init(standing_source, cfg_.policy.expect_input, cfg_.policy.expect_output,
                  params_.jd_pose);
    OrtPolicyEngineConfig engine_config;
    engine_config.environment = ort_env_;
    engine_config.borrowed_session = standing_session;
    engine_config.kind = OrtPolicyEngineKind::kActionOnly;
    engine_config.observation_input = standing_input;
    engine_config.output_names = {standing_output};
    // The engine reads the export's own action width: 31 actions for an export that drives every
    // joint, 29 for the 112-wide tennis layout, whose head joints are not commanded.
    engine_config.action_size = static_cast<std::size_t>(PolicyActionWidth(standing_source));
    standing_runner_ = static_cast<StandingRunner*>(register_runner(policy_family_owner::kStandingPolicy, std::make_unique<StandingRunner>(
                                   std::move(options), std::move(adapter),
                                   std::make_unique<OrtPolicyEngine>(std::move(engine_config)))));
    // The tennis family is this same runner and this same session over a tennis layout (105 wide
    // with `ball_pos` last, 112 wide with the `ball_hist_pelvis` history last), so it is registered
    // with its own manager id rather than a second implementation: the manager, the evidence and
    // the console then name the tennis policy while it runs.  A launch whose export ends with no
    // ball term registers nothing here and is bit-identical to before.
    if (VelocityObservationDeclaresBallTerm(metadata_)) {
      register_adapter(policy_family_owner::kTennis);
      // Tennis-only target slew limit: THIS lane's parameters, so no other lane is clamped.
      const auto &limit = cfg_.safety.tennis_joint_rate_limit;
      JointCommandPipeline::Params tennis_params = JointCommandPipeline::RateLimitedParams(
          params_, limit.max_rad_s, limit.exempt_joints, metadata_.joint_names);
      SourceRunnerOptions tennis_options =
          velocity_options(policy_family_owner::kTennis, tennis_params, metadata_);
      tennis_options.gain_multiplier = cfg_.policy.gain_multiplier;
      auto tennis_adapter = std::make_unique<VelocityAdapter>();
      tennis_adapter->Init(metadata_, cfg_.policy.expect_input, cfg_.policy.expect_output, params_.jd_pose);
      OrtPolicyEngineConfig tennis_engine_config;
      tennis_engine_config.environment = ort_env_;
      tennis_engine_config.borrowed_session = ort_session_.get();
      tennis_engine_config.kind = OrtPolicyEngineKind::kActionOnly;
      tennis_engine_config.observation_input = ort_input_name_;
      tennis_engine_config.output_names = {ort_output_name_};
      tennis_engine_config.action_size = static_cast<std::size_t>(PolicyActionWidth(metadata_));
      tennis_runner_ = static_cast<StandingRunner*>(register_runner(policy_family_owner::kTennis, std::make_unique<StandingRunner>(
                                     std::move(tennis_options), std::move(tennis_adapter),
                                     std::make_unique<OrtPolicyEngine>(std::move(tennis_engine_config)))));
    }
  }

  register_adapter(policy_family_owner::kJointDefault);
  {
    HoldRunnerOptions options;
    options.runner_id = policy_family_owner::kJointDefault;
    options.adaptor_name = policy_family_owner::kJointDefault;
    options.generation = 1;
    options.metadata = metadata_;
    options.pipeline_params = params_;
    options.gain_multiplier = cfg_.policy.gain_multiplier;
    options.minimum_duration_s = cfg_.joint_default.min_duration_s;
    options.observation_size = 0;
    options.cadence = Cadence{static_cast<double>(cfg_.command.inference_hz), false, 1};
    options.fault_probe = fault_probe;
    joint_default_runner_ = static_cast<JointDefaultRunner*>(register_runner(
        policy_family_owner::kJointDefault, std::make_unique<JointDefaultRunner>(std::move(options))));
  }

  if (tracking_configured_) {
    register_adapter(PolicyFamilyOwnerName(PolicyFamilyId::TRACKING));
    SourceRunnerOptions options;
    options.runner_id = PolicyFamilyOwnerName(PolicyFamilyId::TRACKING);
    options.adaptor_name = PolicyFamilyOwnerName(PolicyFamilyId::TRACKING);
    options.generation = 1;
    options.metadata = tracking_metadata_;
    options.pipeline_params = tracking_pipeline_params_;
    options.gain_multiplier = cfg_.tracking.gain_multiplier;
    options.inference_dt_s = 1.0 / static_cast<double>(cfg_.command.inference_hz);
    options.observation_size = static_cast<std::size_t>(tracking_adapter_.observation_size());
    options.cadence = Cadence{static_cast<double>(cfg_.command.inference_hz), false, 1};
    options.fault_probe = fault_probe;
    auto adapter = std::make_unique<TrackingAdapter>();
    adapter->Init(tracking_metadata_, "obs", "actions", tracking_adapter_.anchor_body_name(), tracking_body_names_);
    OrtPolicyEngineConfig engine_config;
    engine_config.environment = ort_env_;
    engine_config.borrowed_session = tracking_session_.get();
    engine_config.kind = OrtPolicyEngineKind::kTracking;
    engine_config.observation_input = tracking_input_name_;
    engine_config.time_step_input = tracking_time_step_name_;
    engine_config.output_names = {"actions", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
                                  "body_lin_vel_w", "body_ang_vel_w"};
    engine_config.action_size = tracking_metadata_.joint_names.size();
    engine_config.reference_size = tracking_metadata_.joint_names.size();
    engine_config.body_count = tracking_body_names_.size();
    auto runner = std::make_unique<TrackingRunner>(
        std::move(options), std::move(adapter), std::make_unique<OrtPolicyEngine>(std::move(engine_config)));
    tracking_runner_ = runner.get();
    register_runner(PolicyFamilyOwnerName(PolicyFamilyId::TRACKING), std::move(runner));
  }
  if (vendor_tracking_configured_) {
    register_adapter(VendorTrackingRunnerId());
    SourceRunnerOptions options;
    options.runner_id = VendorTrackingRunnerId();
    options.adaptor_name = VendorTrackingRunnerId();
    options.generation = 1;
    options.metadata = vendor_tracking_metadata_;
    options.pipeline_params = vendor_tracking_pipeline_params_;
    options.gain_multiplier = cfg_.vendor_tracking.gain_multiplier;
    options.inference_dt_s = 1.0 / static_cast<double>(cfg_.command.inference_hz);
    options.observation_size = static_cast<std::size_t>(VendorTrackingAdapter::ObsSize(
        static_cast<int>(vendor_tracking_metadata_.joint_names.size())));
    options.cadence = Cadence{static_cast<double>(cfg_.command.inference_hz), false, 1};
    options.fault_probe = fault_probe;
    auto adapter = std::make_unique<VendorTrackingAdapter>();
    adapter->Init(vendor_tracking_metadata_);
    OrtPolicyEngineConfig engine_config;
    engine_config.environment = ort_env_;
    engine_config.borrowed_session = vendor_tracking_session_.get();
    engine_config.kind = OrtPolicyEngineKind::kVendor;
    engine_config.observation_input = "obs";
    engine_config.time_step_input = vendor_tracking_time_step_name_;
    engine_config.output_names = {"actions", "joint_pos", "joint_vel"};
    engine_config.action_size = vendor_tracking_metadata_.joint_names.size();
    engine_config.reference_size = vendor_tracking_metadata_.joint_names.size();
    auto runner = std::make_unique<VendorRunner>(
        std::move(options), std::move(adapter), std::make_unique<OrtPolicyEngine>(std::move(engine_config)));
    vendor_runner_ = runner.get();
    register_runner(VendorTrackingRunnerId(), std::move(runner));
  }

  if (vae_configured_) {
    register_adapter(PolicyFamilyOwnerName(PolicyFamilyId::VAE_TRACKING));
    VaeRunnerOptions options;
    options.source.runner_id = PolicyFamilyOwnerName(PolicyFamilyId::VAE_TRACKING);
    options.source.adaptor_name = PolicyFamilyOwnerName(PolicyFamilyId::VAE_TRACKING);
    options.source.generation = 1;
    options.source.metadata = vae_metadata_;
    options.source.pipeline_params = vae_pipeline_params_;
    options.source.gain_multiplier = selected_policy_spec_.effective_gain_multiplier;
    options.source.inference_dt_s = vae_bundle_.contract.control_period_s;
    options.source.observation_size = 0;
    options.source.cadence = Cadence{vae_bundle_.contract.control_hz, true, 1};
    options.source.fault_probe = fault_probe;
    options.contract = vae_bundle_.contract;
    options.sensor_builder = [this](const Observation& observation, VaeSensorSnapshot* sensor,
                                    std::string* error) {
      return DecodeSensorSnapshot(observation.values, vae_metadata_.joint_names.size(), sensor, error);
    };
    // The runtime-aware decoder preserves the complete sensor snapshot in the tagged observation.
    options.robot_anchor = Eigen::Quaternionf::Identity();
    auto motion = std::make_unique<MotionReference>(vae_active_motion_);
    auto adapter = std::make_unique<VaeTrackingAdapter>();
    auto engine = std::make_unique<VaeOrtPolicyEngine>(vae_encoder_session_.get(), vae_decoder_session_.get(),
                                                       vae_bundle_.contract);
    auto runner = std::make_unique<VaeRunner>(std::move(options), std::move(motion), std::move(adapter),
                                              std::move(engine));
    vae_runner_ = runner.get();
    register_runner(PolicyFamilyOwnerName(PolicyFamilyId::VAE_TRACKING), std::move(runner));
  }

  if (diffusion_configured_ && diffusion_lane_ != nullptr) {
    // The lane is shared by the two D5 families; the selected bundle family chooses the manager
    // runner identity.  A flow bundle never constructs the diffusion runner.
    const PolicyFamilyId plan_family = PolicyFamilyIdFromCatalog(selected_policy_spec_.family);
    const char *const plan_owner = PolicyFamilyOwnerName(plan_family);
    register_adapter(plan_owner);
    PlanRunnerOptions options;
    options.runner_id = plan_owner;
    options.adaptor_name = plan_owner;
    options.generation = 1;
    options.observation_size = 0;
    options.cadence = Cadence{static_cast<double>(cfg_.command.inference_hz), true, 1};
    options.metadata = diffusion_metadata_;
    options.pipeline_params = diffusion_pipeline_params_;
    options.gain_multiplier = selected_policy_spec_.effective_gain_multiplier;
    options.inference_dt_s = x2::d5::kControlPeriodSeconds;
    options.input_builder = [this](const Observation& observation, Tick tick, DiffusionRunnerInput* input,
                                    std::string* error) {
      if (input == nullptr) {
        if (error != nullptr) *error = "D5 manager input is null";
        return false;
      }
      input->observation = observation;
      input->tick = tick;
      return DecodeSensorSnapshot(observation.values, diffusion_metadata_.joint_names.size(), &input->sensor, error);
    };
    options.prepare_source = [this](DiffusionRunnerInput* input, std::string* error) {
      if (input == nullptr) {
        if (error != nullptr) *error = "D5 prepare input is null";
        return false;
      }
      std::lock_guard<std::mutex> lock(manager_observation_mutex_);
      if (!manager_diffusion_observation_valid_) {
        if (error != nullptr) error->clear();
        return false;
      }
      input->observation = manager_diffusion_observation_;
      input->tick = policy_manager_tick_.load(std::memory_order_acquire);
      return DecodeSensorSnapshot(input->observation.values, diffusion_metadata_.joint_names.size(), &input->sensor, error);
    };
    if (plan_family == PolicyFamilyId::FLOW_TRACKING) {
      auto backend = MakeFlowRunnerBackend(diffusion_lane_.get());
      auto runner = std::make_unique<FlowRunner>(std::move(options), std::move(backend));
      flow_runner_ = runner.get();
      register_runner(plan_owner, std::move(runner));
    } else {
      auto backend = MakeDiffusionRunnerBackend(diffusion_lane_.get());
      auto runner = std::make_unique<DiffusionRunner>(std::move(options), std::move(backend));
      diffusion_runner_ = runner.get();
      register_runner(plan_owner, std::move(runner));
    }
  }

  if (joint_pose_configured_ && joint_pose_tracker_session_ != nullptr) {
    const char *const owner = PolicyFamilyOwnerName(PolicyFamilyId::JOINT_POSE_TRACKING);
    register_adapter(owner);
    const x2::joint_pose::JointPoseBundleContract &contract = joint_pose_payload_.contract;
    const bool recorded = joint_pose_payload_.has_recorded_reference &&
                          contract.task.mode == x2::joint_pose::kJointPoseRecordedMode;
    std::unique_ptr<x2::joint_pose::JointPoseReferenceSource> reference;
    if (recorded) {
      auto recorded_source = std::make_unique<x2::joint_pose::RecordedReferenceSource>();
      const std::string motion_json(joint_pose_payload_.recorded_reference_bytes.begin(),
                                    joint_pose_payload_.recorded_reference_bytes.end());
      std::string reference_error;
      if (!recorded_source->Load(motion_json, joint_pose_metadata_.joint_names, &reference_error)) {
        throw std::runtime_error("joint-pose recorded reference failed to load: " + reference_error);
      }
      reference = std::move(recorded_source);
    } else {
      if (contract.task.mode != x2::joint_pose::kJointPoseGeneratedMode) {
        throw std::runtime_error("joint-pose bundle declares an unsupported reference mode: " +
                                 contract.task.mode);
      }
      if (joint_pose_payload_.denoiser_bytes.empty()) {
        throw std::runtime_error("joint-pose generated reference requires the denoiser asset");
      }
      reference = std::make_unique<x2::joint_pose::GeneratedReference>();
    }
    auto adapter = std::make_unique<JointPoseReferenceAdapter>();
    adapter->Init(joint_pose_metadata_, contract.lookahead_steps, joint_pose_payload_.stats);
    adapter->SetHistoryGapTicks(contract.history_gap_ticks);
    adapter->SetMaxSourceAgeSeconds(contract.max_source_age_seconds);
    std::string adapter_error;
    if (!adapter->Validate(&adapter_error)) {
      throw std::runtime_error("joint-pose adapter failed to validate: " + adapter_error);
    }
    std::unique_ptr<JointPoseGenerator> generator;
    if (!recorded) {
      std::string model_error;
      auto model = x2::joint_pose::JointPoseDenoiserModel::CreateFromBytes(
          joint_pose_payload_.denoiser_bytes, cfg_.joint_pose.execution_provider, &model_error);
      if (model == nullptr) {
        throw std::runtime_error("joint-pose denoiser failed to load: " + model_error);
      }
      JointPoseGeneratorConfig generator_config;
      generator_config.grid = contract.flow_grid;
      generator_config.stats = joint_pose_payload_.stats;
      generator_config.joint_names = joint_pose_metadata_.joint_names;
      generator_config.waist = x2::joint_pose::FindWaistIndices(generator_config.joint_names);
      generator_config.yaw_jump_warn_deg = contract.yaw_jump_warn_deg;
      generator = std::make_unique<JointPoseGenerator>(
          std::move(model), std::move(generator_config),
          static_cast<x2::joint_pose::GeneratedReference *>(reference.get()));
    }
    SourceRunnerOptions source_options;
    source_options.runner_id = owner;
    source_options.adaptor_name = owner;
    source_options.generation = 1;
    source_options.metadata = joint_pose_metadata_;
    source_options.pipeline_params = joint_pose_pipeline_params_;
    source_options.gain_multiplier = selected_policy_spec_.effective_gain_multiplier;
    source_options.inference_dt_s = contract.control_period_seconds;
    source_options.observation_size = static_cast<std::size_t>(contract.observation_dim);
    source_options.cadence = Cadence{1.0 / contract.control_period_seconds, true, 1};
    source_options.fault_probe = fault_probe;
    OrtPolicyEngineConfig engine_config;
    engine_config.environment = ort_env_;
    engine_config.borrowed_session = joint_pose_tracker_session_.get();
    engine_config.kind = OrtPolicyEngineKind::kActionOnly;
    engine_config.observation_input = "obs";
    engine_config.output_names = {"actions"};
    engine_config.action_size = joint_pose_metadata_.joint_names.size();
    JointPoseRunnerOptions joint_pose_options;
    joint_pose_options.period_ticks = contract.period_ticks;
    joint_pose_options.exhaustion_fallback_ticks = contract.exhaustion_fallback_ticks;
    auto runner = std::make_unique<JointPoseRunner>(
        std::move(source_options), std::move(adapter), std::move(reference),
        std::make_unique<OrtPolicyEngine>(std::move(engine_config)), std::move(generator),
        joint_pose_options);
    joint_pose_runner_ = runner.get();
    register_runner(owner, std::move(runner));
  }
}

bool HardwareRuntime::ProbeTrackingReference(double time_step, Eigen::VectorXf *ref_pos, Eigen::VectorXf *ref_vel,
                                             Eigen::MatrixXf *body_quat_w)
{
  if (!tracking_session_) return false;
  const int n = static_cast<int>(tracking_metadata_.joint_names.size());
  Eigen::VectorXf zero_obs = Eigen::VectorXf::Zero(tracking_adapter_.observation_size());
  try {
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<Ort::Value> input;
    std::vector<int64_t> obs_shape = {1, tracking_adapter_.observation_size()};
    input.push_back(Ort::Value::CreateTensor<float>(memory_info, zero_obs.data(), zero_obs.size(), obs_shape.data(),
                                                    obs_shape.size()));
    std::vector<int64_t> ts_shape = {1, 1};
    float                ts       = static_cast<float>(time_step);
    input.push_back(Ort::Value::CreateTensor<float>(memory_info, &ts, 1, ts_shape.data(), ts_shape.size()));
    const char *input_names[]  = {tracking_input_name_.c_str(), tracking_time_step_name_.c_str()};
    const char *output_names[] = {"actions", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w",
                                  "body_ang_vel_w"};
    auto outputs = tracking_session_->Run(Ort::RunOptions{nullptr}, input_names, input.data(), 2, output_names, 7);
    if (outputs.size() != 7) return false;

    const auto info_pos  = outputs[1].GetTensorTypeAndShapeInfo();
    const auto info_vel  = outputs[2].GetTensorTypeAndShapeInfo();
    const auto info_quat = outputs[4].GetTensorTypeAndShapeInfo();
    if (!ValidateActualFloatTensor(outputs[1], {1, n}, "tracking probe joint_pos", nullptr) ||
        !ValidateActualFloatTensor(outputs[2], {1, n}, "tracking probe joint_vel", nullptr) ||
        !ValidateActualFloatTensor(outputs[4], {1, static_cast<int64_t>(tracking_body_names_.size()), 4},
                                   "tracking probe body_quat_w", nullptr)) return false;
    const float *pos = outputs[1].GetTensorData<float>();
    const float *vel = outputs[2].GetTensorData<float>();
    ref_pos->resize(n);
    ref_vel->resize(n);
    for (int i = 0; i < n; ++i) {
      (*ref_pos)(i) = pos[i];
      (*ref_vel)(i) = vel[i];
      if (!std::isfinite(pos[i]) || !std::isfinite(vel[i])) return false;
    }
    const auto  quat_shape = info_quat.GetShape();
    const auto *qdata      = outputs[4].GetTensorData<float>();
    if (quat_shape.size() != 3 || quat_shape[1] != static_cast<int64_t>(tracking_body_names_.size()) ||
        quat_shape[2] != 4) {
      return false;
    }
    body_quat_w->resize(static_cast<Eigen::Index>(tracking_body_names_.size()), 4);
    for (Eigen::Index r = 0; r < body_quat_w->rows(); ++r) {
      for (Eigen::Index c = 0; c < 4; ++c) {
        const float v = qdata[r * 4 + c];
        (*body_quat_w)(r, c) = v;
        if (!std::isfinite(v)) return false;
      }
    }
    return true;
  } catch (const Ort::Exception &e) {
    RCLCPP_ERROR(this->get_logger(), "tracking reference probe failed: %s", e.what());
    return false;
  }
}

bool HardwareRuntime::ProbeVendorTrackingReference(double time_step, Eigen::VectorXf *ref_pos, Eigen::VectorXf *ref_vel)
{
  if (!vendor_tracking_session_) return false;
  constexpr int n = 29;
  Eigen::VectorXf zero_obs = Eigen::VectorXf::Zero(VendorTrackingAdapter::ObsSize(n));
  try {
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int64_t> obs_shape = {1, VendorTrackingAdapter::ObsSize(n)};
    std::vector<int64_t> ts_shape = {1, 1};
    float ts = static_cast<float>(time_step);
    std::array<Ort::Value, 2> input = {
        Ort::Value::CreateTensor<float>(memory_info, zero_obs.data(), zero_obs.size(), obs_shape.data(), obs_shape.size()),
        Ort::Value::CreateTensor<float>(memory_info, &ts, 1, ts_shape.data(), ts_shape.size())};
    const char *inputs[] = {vendor_tracking_input_name_.c_str(), vendor_tracking_time_step_name_.c_str()};
    const char *outputs[] = {"joint_pos", "joint_vel"};
    auto values = vendor_tracking_session_->Run(Ort::RunOptions{nullptr}, inputs, input.data(), 2, outputs, 2);
    if (values.size() != 2 ||
        !ValidateActualFloatTensor(values[0], {1, n}, "vendor probe joint_pos", nullptr) ||
        !ValidateActualFloatTensor(values[1], {1, n}, "vendor probe joint_vel", nullptr)) return false;
    const float *pos = values[0].GetTensorData<float>();
    const float *vel = values[1].GetTensorData<float>();
    ref_pos->resize(n);
    ref_vel->resize(n);
    for (int i = 0; i < n; ++i) {
      if (!std::isfinite(pos[i]) || !std::isfinite(vel[i])) return false;
      (*ref_pos)(i) = pos[i];
      (*ref_vel)(i) = vel[i];
    }
    return true;
  } catch (const Ort::Exception &e) {
    RCLCPP_ERROR(this->get_logger(), "vendor tracking reference probe failed: %s", e.what());
    return false;
  }
}

void HardwareRuntime::LoadNativeProfileIfNeeded()
{
  if (!HardwareConfigNeedsNativeProfile(cfg_)) {
    RCLCPP_INFO(this->get_logger(),
                "native profile not required by this config (damping %s, joint_default %s/%s)",
                cfg_.damping.source.c_str(), cfg_.joint_default.gain_source.c_str(),
                cfg_.joint_default.pose_source.c_str());
    return;
  }

  NativeProfileLoad load;
  const bool        ok = LoadNativeProfile(cfg_.profile.path, &load);
  for (const auto &w : load.warnings) RCLCPP_WARN(this->get_logger(), "profile: %s", w.c_str());
  for (const auto &e : load.errors) RCLCPP_ERROR(this->get_logger(), "profile: %s", e.c_str());

  if (!ok) {
    // Design section 6: a missing native profile is a startup error in command mode,
    // while observe-only may run with a warning.
    if (!observe_only_) throw std::runtime_error("native profile failed to load: " + cfg_.profile.path);
    RCLCPP_WARN(this->get_logger(), "[observe-only] continuing without the native profile");
    return;
  }

  const std::vector<std::string> need_damping =
    (cfg_.damping.source == "native_profile") ? NativeProfileMissingJoints(load.profile.damping, metadata_joints_)
                                              : std::vector<std::string>{};
  const std::vector<std::string> need_jd =
    (cfg_.joint_default.gain_source == "native_profile" ||
     cfg_.joint_default.pose_source == "native_joint_default")
      ? NativeProfileMissingJoints(load.profile.joint_default, metadata_joints_)
      : std::vector<std::string>{};

  auto describe = [](const std::vector<std::string> &joints) {
    std::string text;
    for (size_t i = 0; i < joints.size() && i < 6; ++i) text += (i ? ", " : "") + joints[i];
    if (joints.size() > 6) text += ", ...(+" + std::to_string(joints.size() - 6) + ")";
    return text;
  };
  if (!need_damping.empty() || !need_jd.empty()) {
    const std::string detail =
      (!need_damping.empty() ? "damping table misses " + describe(need_damping) + "; " : "") +
      (!need_jd.empty() ? "joint_default table misses " + describe(need_jd) : "");
    if (!observe_only_) throw std::runtime_error("native profile does not cover every policy joint: " + detail);
    RCLCPP_WARN(this->get_logger(), "[observe-only] native profile is incomplete: %s", detail.c_str());
    return;
  }

  native_profile_ = load.profile;
  for (const auto &name : metadata_joints_) {
    const auto &row = native_profile_.damping.at(name);
    damping_gains_[name]     = row.damping;
    damping_stiffness_[name] = row.stiffness;
  }

  RCLCPP_INFO(this->get_logger(),
              "native profile loaded: %s (%zu joints, capture %s, firmware %s, bag %s)",
              cfg_.profile.path.c_str(), native_profile_.damping.size(),
              native_profile_.provenance.capture_dir.c_str(), native_profile_.provenance.firmware.c_str(),
              native_profile_.provenance.bag_sha256.substr(0, 12).c_str());
  evidence_.Event("native_profile_loaded",
                  cfg_.profile.path + " capture=" + native_profile_.provenance.capture_dir +
                    " bag_sha256=" + native_profile_.provenance.bag_sha256);
}

void HardwareRuntime::BuildJointTables()
{
  metadata_joints_ = metadata_.joint_names;
  group_order_ = {"arm", "head", "leg", "waist"};
  name_to_area_.clear();
  for (const auto &[area, infos] : robot_model) {
    for (const auto &info : infos) name_to_area_[info.name] = area;
  }
  // Every metadata joint must be known to the robot model; a mismatch is fatal because
  // publishing an unknown joint or dropping a known one would silently move nothing.
  group_names_.assign(group_order_.size(), {});
  group_offsets_.assign(group_order_.size(), -1);  joint_stream_by_name_.clear();
  std::map<std::string, int> group_index;
  for (size_t g = 0; g < group_order_.size(); ++g) group_index[group_order_[g]] = static_cast<int>(g);

  for (size_t i = 0; i < metadata_joints_.size(); ++i) {
    const auto it = name_to_area_.find(metadata_joints_[i]);
    if (it == name_to_area_.end()) {
      throw std::runtime_error("policy joint '" + metadata_joints_[i] + "' is not in robot_model.h");
    }
    const int g = group_index.at(JointAreaName(it->second));
    if (group_offsets_[static_cast<size_t>(g)] < 0) group_offsets_[static_cast<size_t>(g)] = static_cast<int>(i);
    group_names_[static_cast<size_t>(g)].push_back(metadata_joints_[i]);
    joint_stream_by_name_[metadata_joints_[i]] = static_cast<std::size_t>(g);  // group = stream
  }
  for (size_t g = 0; g < group_order_.size(); ++g) {
    if (group_names_[g].empty()) {
      throw std::runtime_error("robot model group '" + group_order_[g] + "' has no policy joints");
    }
  }
  RCLCPP_INFO(this->get_logger(), "joint mapping: %zu policy joints across %zu groups", metadata_joints_.size(),
              group_order_.size());
}

std::string HardwareRuntime::QueryAndRecordSystemState()
{
  if (receive_debug_) receive_debug_->Mark(ReceiveDebug::Executor, ReceiveDebug::Query);
  // Read-only GetSystemState call. The constructor runs before main's rclcpp::spin, so a
  // short-lived executor services the client here. Bounded wait: an unreachable state
  // manager must not hold the controller hostage (the launcher gate already handles the
  // interactive case; this is the per-run evidence record).
  constexpr char kServiceName[] = "/aimdk_5Fmsgs/srv/GetSystemState";
  auto client = create_client<aimdk_msgs::srv::GetSystemState>(kServiceName);
  if (!client->wait_for_service(std::chrono::seconds(2))) {
    RCLCPP_WARN(this->get_logger(), "system state unavailable: %s not found within 2 s", kServiceName);
    evidence_.SetManifestField("system_state", "unreachable");
    evidence_.Event("system_state", "unreachable");
    return "";
  }
  auto request = std::make_shared<aimdk_msgs::srv::GetSystemState::Request>();
  auto future  = client->async_send_request(request);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(this->shared_from_this());
  const auto result = executor.spin_until_future_complete(future, std::chrono::seconds(3));
  executor.remove_node(this->shared_from_this());
  if (result != rclcpp::FutureReturnCode::SUCCESS) {
    RCLCPP_WARN(this->get_logger(), "system state call failed or timed out");
    evidence_.SetManifestField("system_state", "timeout");
    evidence_.Event("system_state", "timeout");
    return "";
  }
  const aimdk_msgs::srv::GetSystemState::Response::SharedPtr resp = future.get();
  const std::string state  = resp->cur_state;
  const int         status = static_cast<int>(resp->curr_status.value);
  // SystemStatus: 0 IN_INITIAL, 1 IN_READY, 2 IN_MOVE, 3 IN_ROLLBACK, 4 IN_FALLBACK,
  // 5 IN_FALLBACK_MOVE.
  static constexpr const char *kStatusNames[] = {"IN_INITIAL", "IN_READY",    "IN_MOVE",
                                                 "IN_ROLLBACK", "IN_FALLBACK", "IN_FALLBACK_MOVE"};
  const char *status_name = (status >= 0 && status <= 5) ? kStatusNames[status] : "UNKNOWN";
  RCLCPP_INFO(this->get_logger(), "robot system state: %s (%s)", state.c_str(), status_name);
  evidence_.SetManifestField("system_state", state);
  evidence_.SetManifestField("system_status", status_name);
  evidence_.Event("system_state", state + " " + status_name);
  // Command-mode sanity check (2026-09-16 incident): outside Develop_MC the native motion
  // controller keeps publishing joint commands and two position loops fight the joints.
  // Evidence-only here; the launcher's Develop_MC gate owns migration (design 10.2).
  if (!observe_only_ && state != "Develop_MC") {
    RCLCPP_ERROR(this->get_logger(),
                 "ROBOT NOT IN Develop_MC (state='%s'): the native motion controller is still "
                 "publishing joint commands. Commanding joints now means two position loops "
                 "fighting the robot (violent oscillation, 2026-09-16 incident). "
                 "bin/launch.sh gates --hardware on Develop_MC; this controller does not migrate.",
                 state.c_str());
    evidence_.Event("system_state_warning", "command_mode started outside Develop_MC: " + state);
  }
  return state;
}
