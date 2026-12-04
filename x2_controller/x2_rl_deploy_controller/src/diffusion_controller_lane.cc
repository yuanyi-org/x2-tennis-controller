// Simulation-only D5 command lane implementation.  See the header for the lane contract.
//
// Nothing here estimates state, reads a legacy harness file, projects a latent or invents a
// hold: measured HAL vectors come from the caller's single sensor snapshot, measured world
// state comes from the coherent shim packet, and the owner runtime owns the lifecycle,
// history and receipts.

#include "x2_rl_deploy_controller/diffusion_controller_lane.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <mutex>
#include <utility>

#include "x2_rl_deploy_controller/detail/diffusion_controller_lane_internal.h"
#include "x2_rl_deploy_controller/detail/numeric_checks.h"
#include "x2_rl_deploy_controller/diffusion_numerics.h"
#include "x2_rl_deploy_controller/diffusion_velocity_guidance.h"
#include "x2_rl_deploy_controller/policy_loader.h"

bool PreparedLaunchSelectsDiffusion(const PreparedLaunch *prepared)
{
  return prepared != nullptr && (prepared->diffusion != nullptr || prepared->flow != nullptr);
}

namespace
{

using x2::detail::MonotonicNowUs;

/// True when a reader rejection is a simulator reset rather than a transient condition.  The
/// state provider rejects an invalidated packet and a declared-guard identity mismatch before
/// the lane can inspect the packet flags, so its error is the only reset signal available
/// across the frozen provider seam.  Staleness, torn reads and duplicate samples are NOT
/// resets: those keep the lane (and its history) waiting for the next coherent sample.
bool SnapshotErrorIsReset(const std::string &error)
{
  return error.find("invalidated") != std::string::npos ||
         error.find("model identity mismatch") != std::string::npos ||
         error.find("trial generation mismatch") != std::string::npos;
}

x2::d5::Conditioning ToConditioning(const std::vector<float>& values)
{
  x2::d5::Conditioning out{};
  for (std::size_t i = 0; i < out.size() && i < values.size(); ++i) out[i] = values[i];
  return out;
}

/// Identity of the actual measurement the snapshot carries.  Nothing here is invented: the
/// sample id, capture time, frame tag and trial generation are the simulator's own fields.
x2::d5::ObservationIdentity MakeObservation(const x2::d5::SimWorldSnapshot& snapshot,
                                            x2::d5::SourceTick control_tick,
                                            const std::string& segment_id)
{
  x2::d5::ObservationIdentity identity;
  identity.sample_id = snapshot.sample_id;
  identity.capture_time_us = snapshot.capture_time_us;
  identity.control_tick = control_tick;
  identity.source_frame = snapshot.source_frame;
  identity.trial_generation = snapshot.trial_generation;
  identity.segment_id = segment_id;
  return identity;
}
}  // namespace

DiffusionControllerLane::DiffusionControllerLane() : impl_(new Impl()) {}

const x2::d5::DiffusionBundleContract& DiffusionControllerLane::contract() const
{
  return payload_->contract;
}

const VaeDeploymentContract& DiffusionControllerLane::reference_contract() const
{
  return payload_->bootstrap_vae.contract;
}

int DiffusionControllerLane::reference_frame_count() const
{
  return payload_->bootstrap_vae.motion.frame_count();
}

DiffusionControllerLane::~DiffusionControllerLane()
{
  // Startup preload can complete before the owner runtime has a live simulator snapshot.  The
  // lane therefore owns cleanup for that interval as well as for an engaged runtime.
  std::string error;
  (void)Release(&error);
}

DiffusionControllerLane::DiffusionControllerLane(DiffusionControllerLane&&) noexcept = default;

DiffusionControllerLane& DiffusionControllerLane::operator=(DiffusionControllerLane&&) noexcept = default;

bool DiffusionControllerLane::Configure(const x2::d5::DiffusionBundlePayload* payload,
                                        const DiffusionLaneConfig& config, std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (payload == nullptr) return fail("the D5 closure is null");
  if (!payload->closure_verified) return fail("the D5 closure was not verified");
  if (!payload->contract.valid) return fail("the D5 contract was not parsed");
  if (!payload->bootstrap_vae.contract.valid) return fail("the D5 bootstrap VAE contract is invalid");
  // Exactly one measured-state source.  A hardware reader and a simulator snapshot path declared
  // together are refused: the lane would otherwise have to choose, and a silent choice is how a
  // robot launch could read simulator state.
  if (config.hardware_state_source && !config.hardware_state_reader) {
    return fail("the D5 lane hardware state source requires a complete measured-state reader");
  }
  if (config.hardware_state_source && !config.snapshot.snapshot_path.empty()) {
    return fail("the D5 lane cannot mix a hardware state source with a simulator snapshot path");
  }
  if (!config.hardware_state_source && config.snapshot.snapshot_path.empty()) {
    return fail("the D5 lane requires an explicit measured-state source: a simulation snapshot "
                "path or a hardware measured-state reader");
  }
  if (config.planner_worker_executable.empty()) {
    return fail("the D5 lane requires the planner worker executable path");
  }
  if (config.request_channel_path.empty()) {
    return fail("the D5 lane requires a private worker channel path");
  }
  if (payload->denoiser_bytes.empty()) {
    return fail("the D5 closure carries no verified denoiser bytes for the worker");
  }
  Impl& impl = *impl_;
  payload_ = payload;
  impl.payload = payload;
  config_ = config;

  x2::d5::StateLatentStats stats;
  std::string stats_error;
  if (!x2::d5::ParseStateLatentStats(
          std::string(payload->stats_bytes.begin(), payload->stats_bytes.end()), &stats, &stats_error)) {
    return fail("D5 statistics artifact rejected: " + stats_error);
  }
  if (!impl.packer.Init(stats, &stats_error)) return fail("D5 state packer rejected: " + stats_error);

  impl.motion = payload->bootstrap_vae.motion;
  std::string model_error;
  if (!impl.adapter.Init(payload->bootstrap_vae.contract, &impl.motion, &model_error)) {
    return fail("D5 reference adapter rejected: " + model_error);
  }
  configured_ = true;
  preloaded_ = false;
  faulted_ = false;
  fault_reason_.clear();
  reset_detected_ = false;
  reset_reason_.clear();
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionControllerLane::Preload(std::string* error)
{
  const auto fail = [this, error](const std::string& text) {
    if (error != nullptr) *error = text;
    faulted_ = true;
    fault_reason_ = text;
    return false;
  };
  if (!configured_) return fail("the D5 lane is not configured");
  if (preloaded_) {
    if (error != nullptr) error->clear();
    return true;
  }
  const OrtExecutionProviderConfig& provider = config_.denoiser_execution_provider;
  if (!IsKnownOrtExecutionProviderName(provider.name)) {
    return fail("D5 denoiser execution provider is unknown: " + provider.name);
  }
  if (provider.device_id < 0) return fail("D5 denoiser execution provider device_id must be >= 0");
  if (provider.name == "tensorrt" && !provider.trt_tf32_enable) {
    return fail("D5 denoiser TensorRT TF32 cannot be disabled through ONNX Runtime options");
  }
  if (provider.name == "tensorrt" && provider.trt_fp16_enable) {
    return fail("D5 denoiser TensorRT FP16 is disabled for the validated configuration");
  }

  Impl& impl = *impl_;
  std::string model_error;
  impl.encoder = x2::d5::BootstrapEncoderModel::CreateFromBytes(
      payload_->bootstrap_vae.encoder_bytes, payload_->bootstrap_vae.contract.reference_dim, &model_error);
  if (!impl.encoder) return fail("D5 bootstrap encoder preload failed: " + model_error);
  ++impl.preloaded_session_count;
  impl.decoder = x2::d5::DecoderModel::CreateFromBytes(
      payload_->bootstrap_vae.decoder_bytes, &model_error);
  if (!impl.decoder) return fail("D5 deployment decoder preload failed: " + model_error);
  ++impl.preloaded_session_count;

  x2::d5::PlannerWorkerBootParams params;
  params.executable_path = config_.planner_worker_executable;
  // The executor receives the EXACT denoiser bytes the bundle loader verified and transports
  // them through its sealed inherited descriptor.  No relative path is reopened by the child.
  params.verified_denoiser_bytes = payload_->denoiser_bytes;
  params.request_channel_path = config_.request_channel_path;
  params.denoiser_execution_provider = config_.denoiser_execution_provider;
  params.emulated_denoise_delay_ms = config_.denoise_delay_ms;
  params.ready_timeout_ms = config_.planner_ready_timeout_ms;
  params.shutdown_timeout_ms = config_.planner_shutdown_timeout_ms;
  params.create_denoiser_after_exec = true;
  impl.executor = std::make_unique<x2::d5::SpawnedPlannerExecutor>(params);
  if (!impl.executor->Start(&model_error)) {
    impl.executor.reset();
    return fail("D5 planner worker preload failed: " + model_error);
  }
  preloaded_ = true;
  faulted_ = false;
  fault_reason_.clear();
  if (error != nullptr) error->clear();
  return true;
}

int DiffusionControllerLane::preloaded_session_count() const
{
  return impl_->preloaded_session_count;
}

bool DiffusionControllerLane::Start(std::string* error)
{
  const auto fail = [this, error](const std::string& text) {
    if (error != nullptr) *error = text;
    faulted_ = true;
    fault_reason_ = text;
    return false;
  };
  if (!configured_) return fail("the D5 lane is not configured");
  if (!preloaded_) {
    std::string preload_error;
    if (!Preload(&preload_error)) return fail("D5 startup preload failed: " + preload_error);
  }
  Impl& impl = *impl_;

  if (!config_.hardware_state_source) {
    if (!impl.reader.Open(config_.snapshot, &fault_reason_)) {
      const std::string detail = "D5 simulator snapshot channel rejected: " + fault_reason_;
      std::string cleanup_error;
      (void)Release(&cleanup_error);
      return fail(detail + (cleanup_error.empty() ? "" : " (preload cleanup: " + cleanup_error + ")"));
    }
  }
  x2::d5::SimWorldSnapshot snapshot;
  std::string snapshot_error;
  // A liveness check, not a consumption: it must not take the sample identity that the warmup
  // read needs a moment later.
  if (!ReadSnapshotForLiveness(&snapshot, &snapshot_error)) {
    const std::string detail = "D5 measured state is not live: " + snapshot_error;
    std::string cleanup_error;
    (void)Release(&cleanup_error);
    return fail(detail + (cleanup_error.empty() ? "" : " (preload cleanup: " + cleanup_error + ")"));
  }
  last_snapshot_ = snapshot;
  impl.trial_generation = snapshot.trial_generation;

  x2::d5::DiffusionRuntimeConfig runtime_config;
  runtime_config.task = payload_->contract.task;
  runtime_config.policy_generation = impl.policy_generation;
  runtime_config.trial_generation = impl.trial_generation;
  runtime_config.initial_rng_state = config_.initial_rng_state;
  runtime_config.alpha_bars = payload_->contract.alpha_bars;
  // The bundle's frozen update rule and its description travel together: a schema-1 bundle selects
  // DDIM (and leaves alpha_bars as the schedule), a schema-2 bundle selects EULER_X0 (and leaves
  // alpha_bars zeroed, with the grid in `flow_grid`).  There is no config override of either the
  // method or the step count.
  runtime_config.sampler_method = payload_->contract.sampler_method;
  runtime_config.flow_grid = payload_->contract.flow_grid;
  runtime_config.max_fallback_ticks = payload_->contract.fallback_warning_ticks;
  runtime_config.max_source_age_seconds = payload_->contract.max_source_age_seconds;
  runtime_config.max_future_skew_seconds = payload_->contract.max_future_skew_seconds;
  runtime_config.control_period_seconds = payload_->contract.control_period_seconds;
  runtime_config.expected_source_frame = static_cast<x2::d5::SourceFrame>(snapshot.source_frame);
  runtime_config.zero_fill_history = config_.zero_fill_history;
  runtime_config.history_injection = config_.history_injection;
  runtime_config.current_state_from_reference = config_.current_state_from_reference;
  runtime_config.noise_fill_absent_history = config_.noise_fill_absent;
  // The injected history occupies `history_start_frame .. +7`, so the guidance timeline is shifted
  // onto the frame after it.  Without the shift the history names one region of the clip while the
  // current row and the keyframes name the clip's opening: three regions in one window, and a current
  // row that is not the successor of the history.
  runtime_config.reference_frame_base =
      config_.history_injection
          ? config_.history_start_frame + static_cast<int>(x2::d5::kBootstrapPairs)
          : 0;
  runtime_config.noise_fill_history = config_.noise_fill_history;
  runtime_config.plan_chaining = config_.plan_chaining;
  runtime_config.clamp_ratio = config_.clamp_ratio;
  runtime_config.plan_frame_frozen = config_.plan_frame_frozen;
  runtime_config.plan_frame_origin_specified = config_.plan_frame_origin_specified;
  runtime_config.cycle_trace_records = config_.cycle_trace_records;
  runtime_config.phase_selection = config_.phase_selection;
  runtime_config.emulated_denoise_delay_ms = config_.denoise_delay_ms;
  runtime_config.pose_error_body_weight = config_.pose_error_body_weight;
  runtime_config.pose_error_root_weight = config_.pose_error_root_weight;
  runtime_config.pose_error_orientation_weight = config_.pose_error_orientation_weight;
  runtime_config.phase_lead_rows = config_.phase_lead_rows;
  runtime_config.phase_search_back_rows = config_.phase_search_back_rows;
  runtime_config.phase_lock_break_ticks = config_.phase_lock_break_ticks;
  runtime_config.decode_extra_lead_rows = config_.decode_extra_lead_rows;
  // The root-velocity tuning the operator wrote, not the runtime defaults: without these copies a
  // configuration file that set a speed, a strength, a row range or a gradient clip had no effect.
  runtime_config.velocity_guidance_speed_mps = config_.velocity_guidance_speed_mps;
  runtime_config.velocity_guidance_strength = config_.velocity_guidance_strength;
  runtime_config.velocity_guidance_gradient_clip_norm = config_.velocity_guidance_gradient_clip_norm;
  runtime_config.velocity_guidance_first_row = config_.velocity_guidance_first_row;
  runtime_config.velocity_guidance_last_row = config_.velocity_guidance_last_row;

  const x2::d5::DecodeCall decode =
      [&impl](const x2::d5::RawLatent& latent, const x2::d5::Conditioning& conditioning,
              x2::d5::Action* action, std::string* decode_error) -> bool {
    std::lock_guard<std::mutex> lock(impl.decode_mutex);
    return impl.decoder->Run(latent, conditioning, action, decode_error);
  };
  const x2::d5::MonotonicClockUs clock = []() -> x2::d5::MonotonicTimeUs { return MonotonicNowUs(); };

  if (!impl.owner.Init(runtime_config, impl.executor.get(), &impl.packer, decode, clock,
                       &fault_reason_)) {
    const std::string detail = "D5 owner runtime rejected: " + fault_reason_;
    std::string cleanup_error;
    (void)Release(&cleanup_error);
    return fail(detail + (cleanup_error.empty() ? "" : " (preload cleanup: " + cleanup_error + ")"));
  }
  started_ = true;
  if (error != nullptr) error->clear();
  return true;
}

x2::d5::DiffusionLifecycle DiffusionControllerLane::lifecycle() const
{
  if (!started_) return x2::d5::DiffusionLifecycle::LOADING;
  return impl_->owner.lifecycle();
}

bool DiffusionControllerLane::ReadSnapshotForLiveness(x2::d5::SimWorldSnapshot* snapshot,
                                                     std::string* error)
{
  return ReadSnapshotInternal(snapshot, error, /*consume=*/false);
}

bool DiffusionControllerLane::ReadSnapshot(x2::d5::SimWorldSnapshot* snapshot, std::string* error)
{
  return ReadSnapshotInternal(snapshot, error, /*consume=*/true);
}

bool DiffusionControllerLane::ReadSnapshotInternal(x2::d5::SimWorldSnapshot* snapshot,
                                                  std::string* error, bool consume)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (snapshot == nullptr) return fail("snapshot output is null");
  Impl& impl = *impl_;
  if (impl.reset_detected) return fail(impl.reset_reason);  // dispatch stays suppressed

  if (config_.hardware_state_source) {
    return ReadMeasuredState(snapshot, error, consume);
  }

  std::string read_error;
  const bool read_ok = consume ? impl.reader.ReadLatest(snapshot, &read_error)
                               : impl.reader.ReadLiveness(snapshot, &read_error);
  if (!read_ok) {
    if (SnapshotErrorIsReset(read_error)) {
      impl.reset_detected = true;
      impl.reset_reason = "simulator reset: " + read_error;
      reset_detected_ = true;
      reset_reason_ = impl.reset_reason;
      return fail(impl.reset_reason);
    }
    // Transient staleness / torn read / duplicate sample: no action, keep the lane state.
    return fail(read_error);
  }
  if (!impl.identity_pinned) {
    // Pin the initial identity regardless of the optional provider guards.
    impl.pinned_model_identity = snapshot->model_identity;
    impl.pinned_trial_generation = snapshot->trial_generation;
    impl.identity_pinned = true;
  } else if (snapshot->model_identity != impl.pinned_model_identity ||
             snapshot->trial_generation != impl.pinned_trial_generation) {
    impl.reset_detected = true;
    impl.reset_reason = "simulator reset: model/trial identity changed (model " +
                        std::to_string(impl.pinned_model_identity) + "->" +
                        std::to_string(snapshot->model_identity) + ", trial " +
                        std::to_string(impl.pinned_trial_generation) + "->" +
                        std::to_string(snapshot->trial_generation) + ")";
    reset_detected_ = true;
    reset_reason_ = impl.reset_reason;
    return fail(impl.reset_reason);
  }
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionControllerLane::ReadMeasuredState(x2::d5::SimWorldSnapshot* snapshot,
                                                std::string* error, bool consume)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (!config_.hardware_state_reader) {
    return fail("the D5 lane hardware state source has no measured-state reader");
  }
  Impl& impl = *impl_;
  std::string read_error;
  if (!config_.hardware_state_reader(snapshot, &read_error)) {
    // An explicit measured-state failure (missing, stale, non-finite): the step returns before the
    // owner runtime is asked, so no D5 action is dispatched from a missing state, and the runtime
    // records the very same reason for its standing handover.
    return fail(read_error.empty() ? "hardware measured state is unavailable" : read_error);
  }
  // The hardware snapshot's body names are the frozen contract order the assembler wrote from the
  // kinematics table; a reader that returned a different contract is refused rather than packed.
  for (int index = 0; index < x2::d5::kBodyCount; ++index) {
    if (snapshot->body_names[static_cast<std::size_t>(index)].empty()) {
      return fail("hardware measured state omits a tracked body name at index " +
                  std::to_string(index));
    }
  }
  if (consume) {
    // The same strictly-newer rule the simulator reader applies internally: a repeated measurement
    // is a hold, not a second plan on the same data.
    if (impl.have_hardware_sample && snapshot->sample_id <= impl.last_hardware_sample_id) {
      return fail("no newer measured state (estimator sample " +
                  std::to_string(snapshot->sample_id) + " was already consumed)");
    }
    impl.have_hardware_sample = true;
    impl.last_hardware_sample_id = snapshot->sample_id;
  }
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionControllerLane::BeginBootstrapEpisode(const Eigen::Quaternionf& robot_anchor,
                                                    std::string* error)
{
  if (!started_) {
    if (error != nullptr) *error = "the D5 lane is not started";
    return false;
  }
  Impl& impl = *impl_;
  if (!impl.adapter.Begin(robot_anchor, error)) return false;
  // The reference motion clock is reset in both modes.  In zero-fill mode it is never advanced
  // and never read: nothing in the lane consumes the reference afterwards.
  impl.motion.Reset();
  impl.step_token = 0;
  impl.have_last_observation = false;
  // A new episode takes a fresh measured-state identity: the first consuming read of the episode
  // is accepted even when the estimator sample counter has not moved since the last episode.
  impl.have_hardware_sample = false;
  impl.last_committed_action = x2::d5::Action{};
  impl.have_last_committed_action = false;
  impl.warmup_done = false;
  impl.history_seeded = false;
  impl.entry_anchor = robot_anchor;
  impl.active_receipt = x2::d5::CommandReceipt{};
  impl.active_action = x2::d5::Action{};
  impl.has_active_receipt = false;
  {
    std::lock_guard<std::mutex> lock(impl.mail_mutex);
    impl.mail.clear();
  }
  impl.produced.clear();
  if (!impl.owner.BeginBootstrap(error)) return false;
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionControllerLane::BindReferenceMotion(const std::string& motion_json, int start_frame,
                                                 const Eigen::Quaternionf& robot_anchor,
                                                 std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (!started_) return fail("the D5 lane is not started");
  if (!config_.history_injection) {
    return fail("binding a reference motion needs the history-injection mode");
  }
  Impl& impl = *impl_;
  if (impl.owner.lifecycle() != x2::d5::DiffusionLifecycle::BOOTSTRAPPING) {
    return fail("binding a reference motion needs the bootstrapping state");
  }
  if (start_frame < 0) return fail("the injected history start frame must not be negative");
  if (!impl.motion.Load(motion_json, impl.adapter.contract().joint_names, error)) return false;
  // The eight history rows are `F..F+7` and the current row is `F+8`, so the motion must still have a
  // frame for the current row.  Refuse rather than clamp.
  if (start_frame + x2::d5::kBootstrapPairs + 1 > impl.motion.frame_count()) {
    return fail("the injected history start frame leaves no reference frame for the current row");
  }
  if (!impl.adapter.Init(impl.adapter.contract(), &impl.motion, error)) return false;
  return impl.adapter.Begin(robot_anchor, error, start_frame);
}

bool DiffusionControllerLane::SeedPreparedHistory(const x2::d5::WorldStatePrefix& states,
                                                 const x2::d5::RawLatentHistory& latents,
                                                 std::string* error)
{
  if (!started_) {
    if (error != nullptr) *error = "the D5 lane is not started";
    return false;
  }
  if (!config_.history_injection) {
    if (error != nullptr) *error = "seeding a prepared history needs the history-injection mode";
    return false;
  }
  Impl& impl = *impl_;
  return impl.owner.SeedHistory(states, latents, error);
}

void DiffusionControllerLane::SetMemberMotionBytes(const std::vector<unsigned char>& bytes)
{
  if (!impl_) return;
  impl_->member_motion_bytes = bytes;
}

bool DiffusionControllerLane::ConfigureGuidance(const x2::d5::GuidanceReference& reference,
                                                std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (!configured_) return fail("the D5 lane is not configured");
  if (!reference.valid ||
      reference.frames.size() < static_cast<std::size_t>(x2::d5::kGuidanceReferenceMinFrames)) {
    return fail("the guidance reference is not a validated table of at least 17 frames");
  }
  // A flow bundle may install a guidance reference: the engagement overlays future state rows on
  // the request and both samplers restore them, so the reference is not a sampler variant.  The
  // reference-driven history options remain gated at selection time by FlowEngagementRefusal.
  Impl& impl = *impl_;
  if (started_ && impl.owner.lifecycle() != x2::d5::DiffusionLifecycle::LOADING) {
    return fail("the guidance selection must be configured before an episode starts");
  }
  // One engagement mode at a time: the two selections would both want the first planner request.
  if (impl.velocity_guidance_selected) {
    return fail("a root-velocity engagement is selected: clear it before selecting a reference");
  }
  impl.selected_reference = reference;
  impl.selected_alignment = x2::d5::GuidanceAlignment{};
  impl.guidance_selected = true;
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionControllerLane::ClearGuidance(std::string* error)
{
  Impl& impl = *impl_;
  if (started_) impl.owner.EndGuidance(nullptr);
  impl.guidance_selected = false;
  impl.selected_reference = x2::d5::GuidanceReference{};
  impl.selected_alignment = x2::d5::GuidanceAlignment{};
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionControllerLane::guidance_selected() const
{
  return impl_->guidance_selected;
}

bool DiffusionControllerLane::ConfigureVelocityGuidance(x2::d5::VelocityGuidanceDirection direction,
                                                        std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  double unit[2];
  if (!x2::d5::VelocityGuidanceDirectionUnitVector(direction, unit)) {
    return fail("the velocity guidance direction is not a known direction");
  }
  if (!configured_) return fail("the D5 lane is not configured");
  Impl& impl = *impl_;
  // The same rule as the keyframe selection: the mode owns the first planner request of an
  // episode, so a selection that arrives after the episode started would condition only part of it.
  if (started_ && impl.owner.lifecycle() != x2::d5::DiffusionLifecycle::LOADING) {
    return fail("the velocity selection must be configured before an episode starts");
  }
  if (impl.guidance_selected) {
    return fail("a keyframe reference is selected: clear it before selecting the velocity mode");
  }
  impl.velocity_direction = direction;
  impl.velocity_guidance_selected = true;
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionControllerLane::ClearVelocityGuidance(std::string* error)
{
  Impl& impl = *impl_;
  if (started_) impl.owner.EndVelocityGuidance(nullptr);
  impl.velocity_guidance_selected = false;
  impl.velocity_direction = x2::d5::VelocityGuidanceDirection::FORWARD;
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionControllerLane::velocity_guidance_selected() const
{
  return impl_->velocity_guidance_selected;
}

bool DiffusionControllerLane::SetVelocityGuidanceDirection(
    x2::d5::VelocityGuidanceDirection direction, std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  double unit[2];
  if (!x2::d5::VelocityGuidanceDirectionUnitVector(direction, unit)) {
    return fail("the velocity guidance direction is not a known direction");
  }
  Impl& impl = *impl_;
  if (!impl.velocity_guidance_selected) return fail("no root-velocity engagement is selected");
  // The selection always holds the newest direction, so a byte that arrives before the engagement
  // is installed is not lost; the installed engagement is retargeted on the spot.
  impl.velocity_direction = direction;
  if (started_ && impl.owner.velocity_guidance_active()) {
    return impl.owner.SetVelocityGuidanceDirection(direction, error);
  }
  if (error != nullptr) error->clear();
  return true;
}

x2::d5::DiffusionOwnerRuntime::VelocityEvidence DiffusionControllerLane::velocity_guidance_evidence() const
{
  if (!started_) return x2::d5::DiffusionOwnerRuntime::VelocityEvidence{};
  return impl_->owner.velocity_guidance_evidence();
}

const x2::d5::GuidanceAlignment& DiffusionControllerLane::guidance_alignment() const
{
  return impl_->selected_alignment;
}

bool DiffusionControllerLane::guidance_endpoint_reached() const
{
  return started_ && impl_->owner.guidance_endpoint_reached();
}

bool DiffusionControllerLane::guidance_clock_started() const
{
  return started_ && impl_->owner.guidance_clock_started();
}

x2::d5::SourceTick DiffusionControllerLane::guidance_clock_origin() const
{
  if (!started_) return 0;
  return impl_->owner.guidance_clock_origin();
}

int DiffusionControllerLane::guidance_reference_frames() const
{
  if (!started_) return static_cast<int>(impl_->selected_reference.frames.size());
  return impl_->owner.guidance_reference_frames();
}

bool DiffusionControllerLane::BuildBootstrapCommand(const VaeSensorSnapshot& sensor,
                                                    x2::d5::SourceTick control_tick,
                                                    DiffusionBootstrapCommand* command,
                                                    std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (command == nullptr) return fail("the bootstrap command target is null");
  if (!started_) return fail("the D5 lane is not started");
  Impl& impl = *impl_;
  if (config_.zero_fill_history) {
    // Fail closed: a zero-filled lane has no reference roll-out, so no reference command may
    // ever reach the command path.
    return fail("the reference bootstrap is disabled: this lane zero-fills the absent history rows");
  }
  if (impl.reset_detected) {
    return fail(impl.reset_reason);
  }
  if (!reference_commanding()) {
    return fail("the reference command path is closed (the frozen eight-pair prefix is complete)");
  }
  const std::vector<float> previous_action(impl.last_committed_action.begin(),
                                           impl.last_committed_action.end());

  x2::d5::SimWorldSnapshot snapshot;
  std::string snapshot_error;
  if (!ReadSnapshot(&snapshot, &snapshot_error)) {
    return fail("D5 measured state rejected: " + snapshot_error);
  }

  VaeInferenceRequest request;
  std::string request_error;
  {
    std::lock_guard<std::mutex> lock(impl.config_mutex);
    if (!impl.adapter.BuildRequest(sensor, previous_action, impl.policy_generation, ++impl.step_token,
                                   static_cast<std::int64_t>(MonotonicNowUs()), &request, &request_error)) {
      return fail("D5 reference request rejected: " + request_error);
    }
  }
  // The width is the loaded contract's, and the encoder session was created for that same width.
  if (request.reference.size() != static_cast<std::size_t>(impl.adapter.contract().reference_dim) ||
      request.reference.size() > x2::d5::kBootstrapEncoderInputCapacity ||
      request.conditioning.size() != x2::d5::kConditioningDim) {
    return fail("D5 reference request width does not match the loaded bootstrap contract");
  }
  x2::d5::BootstrapEncoderInput reference{};  // staging capacity, not the width
  std::copy(request.reference.begin(), request.reference.end(), reference.begin());

  x2::d5::RawLatent latent{};
  x2::d5::Action action{};
  {
    std::lock_guard<std::mutex> lock(impl.decode_mutex);
    if (!impl.encoder->Encode(reference, request.reference.size(), &latent, &request_error)) {
      return fail("D5 bootstrap encoder failed: " + request_error);
    }
    if (!impl.decoder->Run(latent, ToConditioning(request.conditioning), &action, &request_error)) {
      return fail("D5 deployment decoder failed: " + request_error);
    }
  }

  command->action = action;
  command->raw_latent = latent;
  command->reference_frame = request.reference_frame;
  command->token = impl.next_token++;
  last_snapshot_ = snapshot;

  // The command path's receipt is the only thing that may record a pair or advance the
  // reference.  The produced command is retained here until its matching receipt arrives.
  Impl::ProducedBootstrapCommand produced;
  produced.token = command->token;
  produced.action = action;
  produced.receipt = x2::d5::CommandReceipt{};
  produced.receipt.policy_generation = impl.policy_generation;
  produced.receipt.trial_generation = snapshot.trial_generation;
  produced.receipt.sample_id = snapshot.sample_id;
  produced.receipt.capture_time_us = snapshot.capture_time_us;
  produced.receipt.source_frame = static_cast<x2::d5::SourceFrame>(snapshot.source_frame);
  produced.receipt.segment_id = config_.segment_id;
  produced.receipt.control_tick = control_tick;
  produced.receipt.raw_pre_action_state = snapshot.state;
  produced.receipt.raw_latent = latent;
  produced.receipt.accepted = true;
  produced.receipt.detail = "reference VAE action committed on the command path";
  impl.produced.push_back(produced);
  // Bounded: an uncommitted command is dropped (and counted), never silently kept forever.
  while (impl.produced.size() > 32) {
    impl.produced.pop_front();
    impl.Count(&impl.dropped_commands);
  }
  if (error != nullptr) error->clear();
  return true;
}

void DiffusionControllerLane::PostCommandReceipt(std::uint64_t token, bool accepted,
                                                 const std::string& detail)
{
  if (!started_) return;
  Impl& impl = *impl_;
  std::lock_guard<std::mutex> lock(impl.mail_mutex);
  if (impl.mail.size() >= 64) {
    // The 500 Hz loop must never block here; an overflow is a wiring bug and is counted.
    ++impl.mailbox_overflows;
    return;
  }
  Impl::MailItem item;
  item.token = token;
  item.accepted = accepted;
  item.detail = detail;
  impl.mail.push_back(std::move(item));
}

bool DiffusionControllerLane::RejectPreparedCommand(std::uint64_t execution_id,
                                                     std::string* error)
{
  if (!started_) {
    if (error != nullptr) *error = "the D5 lane is not started";
    return false;
  }
  Impl& impl = *impl_;
  if (!impl.has_active_receipt || impl.active_receipt.execution_id != execution_id) {
    if (error != nullptr) *error = "D5 prepared command receipt does not match";
    return false;
  }
  std::string reject_error;
  const bool rejected = impl.owner.RejectPending(impl.active_receipt, &reject_error);
  if (!rejected) {
    if (error != nullptr) *error = reject_error;
    return false;
  }
  impl.has_active_receipt = false;
  impl.active_receipt = x2::d5::CommandReceipt{};
  impl.active_action = x2::d5::Action{};
  if (error != nullptr) error->clear();
  return true;
}

int DiffusionControllerLane::bootstrap_pairs() const
{
  if (!started_) return 0;
  return impl_->owner.history_size();
}

bool DiffusionControllerLane::bootstrap_pairs_ready() const
{
  return started_ && impl_->owner.history_ready();
}

bool DiffusionControllerLane::reference_commanding() const
{
  // An injected history closes the reference roll-out from the start: the rows come from the frozen
  // encoder, never from a committed reference receipt, so no reference command may be emitted.
  return started_ && !config_.history_injection &&
         impl_->owner.lifecycle() == x2::d5::DiffusionLifecycle::BOOTSTRAPPING &&
         !impl_->owner.history_ready();
}

bool DiffusionControllerLane::warmup_pending() const
{
  if (!started_ || impl_->warmup_done) return false;
  if (impl_->owner.lifecycle() != x2::d5::DiffusionLifecycle::BOOTSTRAPPING) return false;
  if (impl_->owner.history_ready()) return true;
  // The zero-fill start seeds the absent rows at bootstrap, so a ready history is what makes the
  // warmup pending.  An injected history is the opposite order: the rows are built from the first
  // coherent sample *inside* Warmup(), so the pending warmup is the precondition for the history,
  // not a consequence of it.  Without this the bootstrap deadlocks before it can ever run.
  return config_.history_injection;
}

bool DiffusionControllerLane::ready() const
{
  return started_ && impl_->owner.lifecycle() == x2::d5::DiffusionLifecycle::READY;
}

std::uint64_t DiffusionControllerLane::applied_receipts() const { return impl_->applied_receipts; }
std::uint64_t DiffusionControllerLane::refused_receipts() const { return impl_->refused_receipts; }
std::uint64_t DiffusionControllerLane::unmatched_receipts() const { return impl_->unmatched_receipts; }
std::uint64_t DiffusionControllerLane::dropped_commands() const { return impl_->dropped_commands; }
std::uint64_t DiffusionControllerLane::mailbox_overflows() const { return impl_->mailbox_overflows; }

const x2::d5::Action& DiffusionControllerLane::previous_action() const
{
  return impl_->last_committed_action;
}

bool DiffusionControllerLane::Warmup(const VaeSensorSnapshot& sensor,
                                     x2::d5::SourceTick control_tick,
                                     x2::d5::WarmupReport* report, std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (!started_) return fail("the D5 lane is not started");
  Impl& impl = *impl_;
  if (impl.reset_detected) {
    return fail(impl.reset_reason);
  }
  const std::vector<float> previous_action(impl.last_committed_action.begin(),
                                           impl.last_committed_action.end());

  x2::d5::SimWorldSnapshot snapshot;
  std::string snapshot_error;
  if (!ReadSnapshot(&snapshot, &snapshot_error)) {
    return fail("D5 measured state rejected: " + snapshot_error);
  }
  // The injected history needs one coherent measured state and the reference encoder inputs, and this
  // is the first point where the lane has both a sensor and a fresh snapshot.  Doing it here keeps the
  // mode inside the lane: no runner, backend or runtime change, and no dependence on any other mode.
  if (config_.history_injection && !impl.history_seeded) {
    std::string seed_error;
    if (!SeedReferenceHistory(impl.entry_anchor, sensor, snapshot,
                              static_cast<std::int64_t>(MonotonicNowUs()), &seed_error)) {
      return fail("D5 history injection refused: " + seed_error);
    }
    impl.history_seeded = true;
  }
  VaeInferenceRequest request;
  std::string request_error;
  {
    std::lock_guard<std::mutex> lock(impl.config_mutex);
    if (!impl.adapter.BuildRequest(sensor, previous_action, impl.policy_generation, ++impl.step_token,
                                   static_cast<std::int64_t>(MonotonicNowUs()), &request, &request_error)) {
      return fail("D5 conditioning request rejected: " + request_error);
    }
  }
  const x2::d5::ObservationIdentity identity =
      MakeObservation(snapshot, control_tick, config_.segment_id);
  if (!impl.owner.Warmup(snapshot.state, ToConditioning(request.conditioning), identity, report,
                         &request_error)) {
    return fail("D5 warmup rejected: " + request_error);
  }
  last_snapshot_ = snapshot;
  impl.warmup_done = true;
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionControllerLane::Activate(std::string* error)
{
  if (!started_) {
    if (error != nullptr) *error = "the D5 lane is not started";
    return false;
  }
  if (!impl_->owner.Activate(error)) return false;
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionControllerLane::active() const
{
  return started_ && impl_->owner.lifecycle() == x2::d5::DiffusionLifecycle::ACTIVE;
}

x2::d5::DiffusionStepResult DiffusionControllerLane::RunStep(const VaeSensorSnapshot& sensor,
                                                              x2::d5::SourceTick control_tick,
                                                              bool preview, std::string* error)
{
  x2::d5::DiffusionStepResult result;
  if (!started_) {
    result.status = x2::d5::DiffusionStatus::INVALID_INPUT;
    result.detail = "the D5 lane is not started";
    if (error != nullptr) *error = result.detail;
    return result;
  }
  Impl& impl = *impl_;
  x2::d5::SimWorldSnapshot snapshot;
  std::string snapshot_error;
  if (!ReadSnapshot(&snapshot, &snapshot_error)) {
    result.status = impl.reset_detected ? x2::d5::DiffusionStatus::RESET
                                        : x2::d5::DiffusionStatus::SOURCE_TOO_OLD;
    result.detail = "D5 measured state rejected: " + snapshot_error;
    if (error != nullptr) *error = result.detail;
    return result;
  }
  const std::vector<float> previous_action(impl.last_committed_action.begin(),
                                           impl.last_committed_action.end());
  VaeInferenceRequest request;
  std::string request_error;
  {
    std::lock_guard<std::mutex> lock(impl.config_mutex);
    if (!impl.adapter.BuildRequest(sensor, previous_action, impl.policy_generation, ++impl.step_token,
                                   static_cast<std::int64_t>(MonotonicNowUs()), &request, &request_error)) {
      result.status = x2::d5::DiffusionStatus::INVALID_INPUT;
      result.detail = "D5 conditioning request rejected: " + request_error;
      if (error != nullptr) *error = result.detail;
      return result;
    }
  }
  const x2::d5::ObservationIdentity identity =
      MakeObservation(snapshot, control_tick, config_.segment_id);
  result = preview ? impl.owner.PrepareStep(snapshot.state, ToConditioning(request.conditioning), identity)
                   : impl.owner.Step(snapshot.state, ToConditioning(request.conditioning), identity);
  impl.last_observation = identity;
  impl.have_last_observation = true;
  impl.active_receipt = x2::d5::CommandReceipt{};
  impl.has_active_receipt = false;
  if (result.status == x2::d5::DiffusionStatus::ACTION &&
      result.execution_id != x2::d5::kNoExecutionId) {
    x2::d5::CommandReceipt& receipt = impl.active_receipt;
    receipt.execution_id = result.execution_id;
    // The owner bumps its policy generation on warmup and on activation, so the receipt must
    // carry the generation the dispatched plan actually belongs to (the result's provenance),
    // never the generation this lane configured at Start.
    receipt.policy_generation = result.provenance.policy_generation;
    receipt.trial_generation = result.provenance.trial_generation;
    receipt.sample_id = result.sample_id;
    receipt.control_tick = result.control_tick;
    receipt.capture_time_us = identity.capture_time_us;
    receipt.source_frame = identity.source_frame;
    receipt.segment_id = identity.segment_id;
    receipt.accepted = true;
    receipt.detail = "owner action committed on the command path";
    impl.has_active_receipt = true;
    impl.active_action = x2::d5::Action{};
    for (std::size_t i = 0; i < impl.active_action.size(); ++i) {
      impl.active_action[i] = result.action[i];
    }
  }
  last_snapshot_ = snapshot;
  last_phase_tick_ = result.phase_tick;
  last_selected_row_ = result.selected_row;
  last_decode_row_ = result.decode_row;
  last_selected_error_ = result.selected_error;
  last_phase_lead_ = result.phase_lead;
  last_control_frame_ = result.control_frame;
  last_reference_frame_ = result.reference_frame;
  last_measured_frame_ = result.measured_frame;
  last_matched_error_ = result.matched_error;
  last_open_loop_error_ = result.open_loop_error;
  last_phase_forced_advances_ = result.phase_forced_advances;
  last_row_errors_ = result.row_errors;
  for (int i = 0; i < 3; ++i) {
    last_selected_components_[i] = result.selected_components[i];
    last_next_components_[i] = result.next_components[i];
  }
  if (error != nullptr) *error = result.detail;
  return result;
}

x2::d5::DiffusionStepResult DiffusionControllerLane::PrepareStep(
    const VaeSensorSnapshot& sensor, x2::d5::SourceTick control_tick, std::string* error)
{
  if (!started_ || !ready()) {
    x2::d5::DiffusionStepResult result;
    result.status = x2::d5::DiffusionStatus::INVALID_INPUT;
    result.detail = "the D5 lane is not READY for planner preview";
    if (error != nullptr) *error = result.detail;
    return result;
  }
  return RunStep(sensor, control_tick, true, error);
}

x2::d5::DiffusionStepResult DiffusionControllerLane::ActiveStep(
    const VaeSensorSnapshot& sensor, x2::d5::SourceTick control_tick, std::string* error)
{
  return RunStep(sensor, control_tick, false, error);
}

bool DiffusionControllerLane::Standby(std::string* error)
{
  if (!started_) {
    if (error != nullptr) *error = "the D5 lane is not started";
    return false;
  }
  Impl& impl = *impl_;
  if (impl.reset_detected || impl.owner.faulted()) {
    if (error != nullptr) *error = impl.reset_reason.empty() ? impl.owner.fault_reason() : impl.reset_reason;
    return false;
  }
  if (!impl.owner.Standby(error)) return false;
  impl.guidance_selected = false;
  impl.selected_reference = x2::d5::GuidanceReference{};
  impl.selected_alignment = x2::d5::GuidanceAlignment{};
  impl.velocity_guidance_selected = false;
  impl.velocity_direction = x2::d5::VelocityGuidanceDirection::FORWARD;
  impl.motion.Reset();
  impl.step_token = 0;
  impl.have_last_observation = false;
  // A new episode takes a fresh measured-state identity: the first consuming read of the episode
  // is accepted even when the estimator sample counter has not moved since the last episode.
  impl.have_hardware_sample = false;
  impl.last_committed_action = x2::d5::Action{};
  impl.have_last_committed_action = false;
  impl.warmup_done = false;
  impl.history_seeded = false;
  impl.has_active_receipt = false;
  impl.active_receipt = x2::d5::CommandReceipt{};
  impl.active_action = x2::d5::Action{};
  impl.produced.clear();
  {
    std::lock_guard<std::mutex> lock(impl.mail_mutex);
    impl.mail.clear();
  }
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionControllerLane::SetPolicyGeneration(x2::d5::PolicyGeneration generation,
                                                   std::string* error)
{
  if (!started_) {
    if (error != nullptr) *error = "the D5 lane is not started";
    return false;
  }
  impl_->policy_generation = generation;
  return impl_->owner.SetPolicyGeneration(generation, error);
}

bool DiffusionControllerLane::worker_closed() const
{
  return impl_->executor == nullptr || impl_->executor->closed();
}

bool DiffusionControllerLane::worker_alive() const
{
  return impl_->executor != nullptr && impl_->executor->worker_alive();
}

bool DiffusionControllerLane::has_active_receipt() const { return impl_->has_active_receipt; }

x2::d5::ExecutionId DiffusionControllerLane::pending_execution_id() const
{
  if (!started_) return x2::d5::kNoExecutionId;
  return impl_->owner.pending_execution_id();
}

bool DiffusionControllerLane::Release(std::string* error)
{
  if (!started_ && !preloaded_) {
    if (error != nullptr) error->clear();
    return true;
  }
  Impl& impl = *impl_;
  bool released = true;
  if (started_) {
    released = impl.owner.Release(error);
  } else if (impl.executor != nullptr) {
    released = impl.executor->RequestShutdown(error);
  }
  impl.reader.Close();
  if (!released) return false;
  impl.guidance_selected = false;
  impl.selected_reference = x2::d5::GuidanceReference{};
  impl.selected_alignment = x2::d5::GuidanceAlignment{};
  impl.velocity_guidance_selected = false;
  impl.velocity_direction = x2::d5::VelocityGuidanceDirection::FORWARD;
  impl.executor.reset();
  impl.encoder.reset();
  impl.decoder.reset();
  preloaded_ = false;
  started_ = false;
  return true;
}
