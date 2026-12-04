// D5 owner runtime: lifecycle, the bounded latest-request-wins scheduler and the 50 Hz owner
// (measured history + current-tick decode).
//
// The seam is one translation unit per concern.  This file keeps the owner itself; the wire
// protocol, the request-local noise generator and request writing, the per-cycle window trace
// and the spawned planner executor are their own modules (see diffusion_runtime.h).  The two
// helpers that the owner shares with another module, the finiteness predicates and the bounded
// sleep, live in diffusion_internal.h.
//
// Behavior authority (read-only reference):
//   ../mjlab/src/mjlab/tasks/tracking/diffusion/scheduler.py
//   ../mjlab/src/mjlab/tasks/tracking/diffusion/async_latent_runtime.py
//   ../mjlab/src/mjlab/tasks/tracking/diffusion/controller.py
//   ../mjlab/src/mjlab/tasks/tracking/diffusion/planner_executor.py
// Frozen declarations: include/x2_rl_deploy_controller/diffusion_{types,runtime,numerics}.h
//
// Ownership notes that are not visible from the header alone:
//   - The owner (this file) owns history, the scheduler and the decoder call.  It never waits
//     for inference inside Step; only the explicit Warmup performs one bounded startup wait.
//   - The planner worker is a separate exec'd process that creates its denoiser after exec
//     (src/diffusion_planner_worker.cc).  No ONNX Runtime type appears in this translation
//     unit; the denoiser enters the worker through the numerics seam.
//   - History is appended exactly once per matching successful command receipt, using the raw
//     pre-action state/latent pair the owner retained for that execution id.  The receipt's own
//     raw pair fields are the record source only for bootstrap pairs, which have no owner-side
//     pending execution.
//   - Plan ids are minted by the owner because PlannerResult carries no plan id; they increase
//     strictly, so a result can never replace an older accepted plan with a lower id.

#include "x2_rl_deploy_controller/diffusion_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/detail/diffusion_plan_window.h"
#include "x2_rl_deploy_controller/diffusion_guidance.h"
#include "x2_rl_deploy_controller/diffusion_internal.h"
#include "x2_rl_deploy_controller/diffusion_numerics.h"
#include "x2_rl_deploy_controller/diffusion_velocity_guidance.h"

namespace x2::d5 {
namespace {

// ---------------------------------------------------------------------------
// Small bounded helpers
//
// Only the names that this translation unit alone uses stay here.  The finiteness predicates
// and the bounded sleep are shared with another D5 module and live in diffusion_internal.h; the
// wire constants and the little-endian payload writer live in diffusion_protocol.h.
// ---------------------------------------------------------------------------

/// Microseconds per second for the frozen 50 Hz period conversion.
constexpr double kMicrosecondsPerSecond = 1000000.0;

/// Structural schedule check only: finite, strictly positive values that never increase.
/// The real frozen-grid validation stays in the numerics lane (BuildFrozenSchedule), which
/// runs inside the planner worker on the request's own alpha_bars.
bool AlphaBarsAreStructurallyValid(const std::array<float, kScheduleLevels>& alpha_bars)
{
  float previous = std::numeric_limits<float>::infinity();
  for (float value : alpha_bars) {
    if (!IsFinite(value) || value <= 0.0f || value > previous) return false;
    previous = value;
  }
  return true;
}

/// Sampler-aware configuration check.  One update rule per runtime: the declared method selects
/// the description that must be present, and the other description must be absent, so a config
/// that carries both descriptions or neither one is refused.  The DDIM branch keeps the exact
/// pre-existing rule and the exact pre-existing message, so a diffusion config is refused exactly
/// as it was before the flow family existed.
bool SamplerDescriptionIsValid(const DiffusionRuntimeConfig& config, std::string* error)
{
  if (config.sampler_method == SamplerMethod::DDIM) {
    if (!AlphaBarsAreStructurallyValid(config.alpha_bars)) {
      if (error != nullptr) {
        *error = "alpha_bars must be finite, strictly positive and non-increasing";
      }
      return false;
    }
    if (config.flow_grid.valid) {
      if (error != nullptr) *error = "a DDIM runtime config must not carry a flow grid";
      return false;
    }
    return true;
  }
  if (config.sampler_method == SamplerMethod::EULER_X0) {
    if (!config.flow_grid.valid) {
      if (error != nullptr) *error = "an euler_x0 runtime config requires a valid flow grid";
      return false;
    }
    // The grid is a function of `(max_level, steps)`: the config must carry exactly the ladder
    // BuildFlowGrid derives, not a merely plausible one.
    FlowGrid derived;
    std::string grid_error;
    if (!BuildFlowGrid(config.flow_grid.max_level, config.flow_grid.steps, &derived, &grid_error)) {
      if (error != nullptr) {
        *error = grid_error.empty() ? std::string("the runtime config flow grid is invalid") : grid_error;
      }
      return false;
    }
    for (int level = 0; level <= derived.steps; ++level) {
      if (config.flow_grid.levels[static_cast<std::size_t>(level)] !=
          derived.levels[static_cast<std::size_t>(level)]) {
        if (error != nullptr) {
          *error = "the runtime config flow grid does not equal the grid derived from max_level and steps";
        }
        return false;
      }
    }
    // A flow config carries no diffusion schedule: a schema-2 descriptor parses no `schedule`
    // block, so its alpha array stays the zeroed one.  A valid schedule here would mean two rules
    // in one config.
    if (AlphaBarsAreStructurallyValid(config.alpha_bars)) {
      if (error != nullptr) *error = "an euler_x0 runtime config must not carry a diffusion schedule";
      return false;
    }
    return true;
  }
  if (error != nullptr) *error = "the runtime config declares an unknown sampler method";
  return false;
}

std::int64_t SecondsToMicros(double seconds)
{
  return static_cast<std::int64_t>(seconds * kMicrosecondsPerSecond);
}

/// The configured velocity-guidance tuning is inside the frozen bounds: speed in [0, 3] m/s,
/// a non-negative finite strength, and an inclusive row range inside the generated rows.  Checked
/// where the engagement is installed, so a bad configuration is refused before any request
/// carries it.  The strength has no upper bound on purpose: it is the tuning knob an operator
/// sweeps, and a value that is too large shows up as a non-finite token, which the update itself
/// refuses, rather than as a configuration error.
bool VelocityGuidanceConfigIsValid(const DiffusionRuntimeConfig& config, std::string* error)
{
  if (!std::isfinite(config.velocity_guidance_speed_mps) || config.velocity_guidance_speed_mps < 0.0 ||
      config.velocity_guidance_speed_mps > 3.0) {
    if (error != nullptr) *error = "velocity_guidance speed must be in [0, 3] m/s";
    return false;
  }
  if (!std::isfinite(config.velocity_guidance_strength) || config.velocity_guidance_strength < 0.0) {
    if (error != nullptr) *error = "velocity_guidance strength must be a non-negative finite value";
    return false;
  }
  if (!std::isfinite(config.velocity_guidance_gradient_clip_norm) ||
      !(config.velocity_guidance_gradient_clip_norm > 0.0) ||
      config.velocity_guidance_gradient_clip_norm > 100.0) {
    if (error != nullptr) *error = "velocity_guidance gradient clip norm must be in (0, 100]";
    return false;
  }
  if (config.velocity_guidance_first_row < kCurrentRow + 1 ||
      config.velocity_guidance_first_row > config.velocity_guidance_last_row ||
      config.velocity_guidance_last_row > kWindowRows - 1) {
    if (error != nullptr) *error = "velocity_guidance rows must lie inside the generated window rows";
    return false;
  }
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Owner runtime: lifecycle, bounded latest-request-wins scheduler, decoder owner
// ---------------------------------------------------------------------------

namespace {

/// Fixed bounded startup wait for the one warmup planner request.  The owner is the only
/// place that waits for inference, and only while the controller is in WARMING.
constexpr int kWarmupTimeoutMs = 10000;

/// Warmup decodes the newest bootstrap latent this many times, mirroring the reference
/// lifecycle default, and discards every output.
constexpr int kWarmupDecoderCalls = 3;

/// Result of one measured-input check.  `status` carries the explicit fail-closed value that
/// Step must report; Warmup turns the same rejection into a false return plus `detail`.
struct InputRejection
{
  bool rejected{false};
  DiffusionStatus status{DiffusionStatus::INVALID_INPUT};
  std::string detail;
};

InputRejection Reject(DiffusionStatus status, const char* detail)
{
  InputRejection rejection;
  rejection.rejected = true;
  rejection.status = status;
  rejection.detail = detail;
  return rejection;
}

/// One scheduler tick selection.  Only ACTION (first use or fallback suffix) yields a row.
struct ConsumeResult
{
  DiffusionStatus status{DiffusionStatus::INVALID_INPUT};
  int row{-1};
  PlanId plan_id{0};
  SourceTick fallback_ticks{0};
  bool warning{false};
  std::string detail;
};

}  // namespace

namespace
{
/// Microseconds between two steady-clock samples.  Diagnostic only: it never gates a decision.
std::uint64_t D5ElapsedUs(const std::chrono::steady_clock::time_point& begin)
{
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - begin)
          .count());
}
}  // namespace

struct DiffusionOwnerRuntime::Impl
{
  struct AcceptedPair
  {
    WorldState state;
    RawLatent latent;
    /// True for a zero-fill row: the pair is absent, so no measured state and no latent exist
    /// for it and no receipt produced it.  `BuildRequest` marks these rows for the packer and
    /// the exact raw-zero token is written there.
    bool synthetic{false};
    /// True for a row installed by SeedHistory(): it carries real content, but no command receipt
    /// produced it.  Tracked so evidence can report how long the prepared prefix survived.
    bool injected{false};
  };

  Impl() : rng(kFrozenFallbackRngState) {}

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;

  // --- lifecycle -------------------------------------------------------------------------

  bool initialized{false};
  bool released{false};
  bool shutdown{false};
  bool faulted{false};
  DiffusionStatus fault_status{DiffusionStatus::INVALID_INPUT};
  std::string fault_reason;
  DiffusionLifecycle lifecycle{DiffusionLifecycle::LOADING};

  DiffusionRuntimeConfig config;
  PlannerExecutor* executor{nullptr};
  const HybridStatePacker* packer{nullptr};
  DecodeCall decode;
  // Split timing of the owned path, written by Step/Consume/PollInternal and printed as one
  // `[d5step]` line when a step is slow or during the first ten owned steps.  The manager's frame
  // log carries only `mgr_owner`, which cannot separate the request build, the planner channel,
  // the row search and the decoder.
  std::uint64_t timing_submit_us = 0;
  std::uint64_t timing_poll_us = 0;
  // SelectRow alone: FillPlanWindowState runs before the clock starts, so its bundle copy is not timed.
  std::uint64_t timing_select_us = 0;
  std::uint64_t timing_owned_steps = 0;
  MonotonicClockUs clock;

  // --- owner history ---------------------------------------------------------------------

  std::deque<AcceptedPair> history;

  // --- bounded latest-request-wins scheduler ---------------------------------------------

  RequestId next_request_id{1};
  PolicyGeneration generation{0};
  bool has_pending{false};
  PlannerRequest pending;
  bool has_in_flight{false};
  RequestId in_flight_request_id{kPendingRequestId};
  PolicyGeneration in_flight_generation{0};
  SourceTick in_flight_source_tick{0};
  MonotonicTimeUs in_flight_source_time_us{0};
  SampleId in_flight_sample_id{0};
  SourceFrame in_flight_source_frame{0};

  bool has_accepted{false};
  AcceptedPlan accepted;
  PlanId next_plan_id{1};
  bool new_plan_since_consume{false};
  bool has_plan_first_use{false};
  SourceTick plan_first_use_tick{0};
  bool fallback_warning_emitted{false};
  bool has_last_control_tick{false};
  SourceTick last_control_tick{0};

  // --- pending command execution (retained until a matching receipt) ---------------------

  bool has_pending_execution{false};
  ExecutionId pending_execution_id{kNoExecutionId};
  ExecutionId next_execution_id{1};
  WorldState pending_state;
  RawLatent pending_latent{};
  SampleId pending_sample_id{0};
  SourceTick pending_control_tick{0};
  MonotonicTimeUs pending_capture_time_us{0};
  SourceFrame pending_source_frame{0};
  std::string pending_segment_id;
  ExecutionProvenance pending_provenance;

  // --- measured-input identity -----------------------------------------------------------

  bool has_last_sample_id{false};
  SampleId last_sample_id{0};
  bool has_last_execution_tick{false};
  SourceTick last_execution_tick{0};
  bool has_warmup_tick{false};
  SourceTick warmup_tick{0};
  bool has_warmup_end{false};
  MonotonicTimeUs warmup_end_time_us{0};
  bool has_segment{false};
  std::string segment_id;
  bool has_source_frame{false};
  SourceFrame source_frame{0};
  bool activated{false};

  // --- bootstrap-side receipt provenance --------------------------------------------------

  bool has_bootstrap_sample_id{false};
  SampleId last_bootstrap_sample_id{0};
  bool has_bootstrap_segment{false};
  std::string bootstrap_segment_id;

  // --- request-local randomness -----------------------------------------------------------

  RequestNoiseGenerator rng;
  RunId next_run_id{1};

  // --- keyframe guidance engagement -------------------------------------------------------
  //
  // The reference table and the alignment are borrowed for one engagement and must outlive it
  // (the lane owns the selected copy).  `guidance_clock_started` is false during preparation,
  // where the reference frame index is zero for every request; the first accepted guided action
  // records its control tick as the origin.  `guidance_endpoint_reached` latches when the near
  // keyframe went out of range and the owner stopped building new requests.

  bool guidance_active{false};
  const GuidanceReference* guidance_reference{nullptr};
  const GuidanceAlignment* guidance_alignment{nullptr};
  bool guidance_clock_started{false};
  SourceTick guidance_clock_origin{0};
  bool guidance_endpoint_reached{false};
  DiffusionTaskMode in_flight_guidance_mode{DiffusionTaskMode::UNGUIDED_CONTINUATION};

  // --- root-velocity guidance engagement ---------------------------------------------------
  //
  // The third engagement overlay and the reference-free one.  `velocity_guidance_active` is
  // mutually exclusive with `guidance_active`: the mode of one request is exactly one of three.
  // `velocity_yaw0` is the engagement frame, latched by the first request that carries a goal; a
  // direction key only moves the goal inside that frame.  `in_flight_velocity_guidance` is the
  // spec of the dispatched request, copied onto the accepted plan so a plan states the cost it was
  // denoised under.
  bool velocity_guidance_active{false};
  VelocityGuidanceDirection velocity_guidance_direction{VelocityGuidanceDirection::FORWARD};
  double velocity_yaw0{0.0};
  bool has_velocity_yaw0{false};
  VelocityGuidanceSpec in_flight_velocity_guidance{};
  // Evidence of this engagement: the world goal the first request carried and the clipped gradient
  // norm of every accepted plan, measured when the plan is accepted.  It belongs to the engagement
  // and is cleared by the same call, so a later episode never inherits it.
  std::array<double, 2> velocity_goal_world_xy{};
  bool has_velocity_goal_world{false};
  std::uint64_t velocity_plans{0};
  float velocity_grad_norm_last{0.0f};
  std::array<float, 2> velocity_plan_mean_ch{};
  float velocity_grad_norm_max{0.0f};

  /// Measure one accepted plan against the cost section it was denoised under.  The guided rows of
  /// a velocity request are never state-clean, so an all-clear mask is exactly the sampler's own
  /// gradient support, and the value is the clip's output on the plan the scheduler will execute.
  /// The sampler's own per-level diagnostics stay in the worker process (the worker channel
  /// carries no diagnostics), so this per-plan measurement is the quantity the host can report.
  void RecordVelocityGuidancePlan(const TokenWindow& tokens)
  {
    if (!velocity_guidance_active || !in_flight_velocity_guidance.active) return;
    // The warmup rehearsal is not a plan of this engagement: it is discarded before READY and its
    // state is thrown away.  Counting it would put an unexecuted plan into the run's evidence and
    // let a discarded plan set the maximum applied gradient norm.  `has_warmup_end` becomes true
    // only after the rehearsal was discarded.
    if (!has_warmup_end) return;
    const VelocityGuidanceSpec& spec = in_flight_velocity_guidance;
    const CleanMask mask{};
    VelocityGuidanceDiagnostics diagnostics;
    if (!MeasureVelocityGuidanceGradient(tokens, mask, spec, spec.gradient_clip_norm, &diagnostics,
                                         nullptr))
      return;
    velocity_grad_norm_last = diagnostics.gradient_norm_applied;
    // The plan's own mean guided velocity, in the same packed channel frame as `goal_ch`, so a run
    // record answers "did the plan reach the goal" without a window dump.  It is measured on the
    // same tokens as the gradient, so the two numbers always describe one plan.
    {
      double sum[2] = {0.0, 0.0};
      int count = 0;
      for (int row = spec.first_row; row <= spec.last_row; ++row) {
        for (int channel = 0; channel < kVelocityGuidanceChannelCount; ++channel) {
          const std::size_t token_channel =
              static_cast<std::size_t>(kVelocityGuidanceFirstChannel + channel);
          sum[channel] += static_cast<double>(spec.mean[channel]) +
                          static_cast<double>(spec.std[channel]) *
                              static_cast<double>(tokens[static_cast<std::size_t>(row)][token_channel]);
        }
        ++count;
      }
      if (count > 0) {
        velocity_plan_mean_ch[0] = static_cast<float>(sum[0] / count);
        velocity_plan_mean_ch[1] = static_cast<float>(sum[1] / count);
      }
    }
    if (velocity_plans == 0 || velocity_grad_norm_last > velocity_grad_norm_max)
      velocity_grad_norm_max = velocity_grad_norm_last;
    ++velocity_plans;
  }

  // --- closed-loop phase selection ---------------------------------------------------------
  //
  // The reference timeline (the tick labels of a plan and the guidance keyframe index) follows
  // the measured pose, not the wall clock.  `phase_tick` is the absolute tick of the row the
  // robot last executed.  A new plan is requested for `phase_tick + 1`, so its rows are anchored
  // to the reference frames the robot has actually reached, and the walk below is what advances
  // `phase_tick`: one frame per executed row, never one frame per wall tick.  `last_selected_row`
  // is the forward-only search start for the next tick of the same plan.
  SourceTick phase_tick{0};
  bool has_phase{false};
  int last_selected_row{-1};
  // Phase lock break (`phase_lock_break_ticks`).  `phase_lock_ticks` counts the consecutive
  // control ticks the executed frame did not advance, so the phase can be forced forward by one
  // frame after a bounded wait instead of parking while the robot moves.  Both members are
  // engagement-local and cleared with the phase itself.
  int phase_lock_ticks{0};
  std::uint64_t phase_forced_advances{0};

  // Last selection facts, reported through the step result.  In legacy mode only the open-loop
  // row is meaningful; `has_phase_trace` says whether the errors describe a real comparison.
  SelectionTrace last_phase_trace{};
  bool has_phase_trace{false};
  double last_phase_error{0.0};
  double last_open_loop_error{0.0};
  int last_open_loop_row{-1};
  SourceTick last_phase_choice{0};
  bool has_phase_choice{false};
  std::uint64_t selection_fallbacks{0};

  // Plan rows as physical hybrid states (metres and radians) in the accepted plan's own rebase
  // frame, plus that frame.  Filled once per accepted plan, dropped with it.
  std::array<HybridState, kPlanRows> plan_states{};
  bool has_plan_states{false};
  // Plan chaining (`history_init: plan_chain`).  The accepted plan's whole token window
  // (normalized state AND latent, all `kWindowRows` rows), held so a later request can copy the
  // rows around the executed one verbatim.  The rows are indexed by window row, so the eight
  // history rows `[r-8 .. r-1]` of the next request are exact predecessors for every executed
  // window row ``r`` in 8..40.  Storing the whole window, not only the generated rows 8..40, is
  // what carries a row that was itself chained: window rows 0..7 hold this plan's own request
  // history, which the sampler restores because they stay clean.  Filled once per accepted plan,
  // whether or not plan chaining is configured, so the per-cycle window trace is never vacuous;
  // the raw latents stay on the accepted plan for the decode.  `chain_row` is ``r``: the WINDOW
  // row the scheduler executed at the previous control tick.  Both are dropped with the plan.
  TokenWindow plan_token_rows{};
  bool has_plan_token_rows{false};
  int chain_row{-1};
  bool has_chain_row{false};
  // Diagnostics of the request built most recently, for the debug cycle trace: whether it chained
  // from the accepted plan, and the ``r`` it used (-1 when it did not chain).
  bool last_request_chained{false};
  int last_request_chain_row{-1};
  // Sampler semantics of the request built most recently: the clean mask and the explicit initial
  // noise.  Both are recorded in the window trace so a plan can be replayed offline at any step
  // count, and so the rows the sampler is free to change can be told apart from the fixed ones.
  CleanMask last_request_mask{};
  TokenWindow last_request_noise{};
  bool has_last_request_semantics{false};
  // Per-runtime window trace (`X2_DEBUG`): this runtime appends at most `cycle_trace_records`
  // fixed-size records to the process-wide file (see `ProcessWindowTraceSink`).  The count is
  // per runtime so a re-run of one engagement in one process starts from zero.
  std::int32_t window_trace_records{0};
  HybridRebaseFrame plan_rebase{};
  bool has_plan_rebase{false};
  HybridRebaseFrame pending_rebase{};
  HybridRebaseFrame in_flight_rebase{};
  bool has_pending_rebase{false};
  bool has_in_flight_rebase{false};
  // One rebase frame for the whole plan-chaining engagement (`plan_frame_origin: frozen`), taken
  // from its first request.  Every later request packs its measured rows against this frame, so a
  // plan row copied into the next request keeps the root block it was generated with.  Cleared
  // wherever the accepted plan is cleared (reset, switch, standby, warmup discard), so a new
  // engagement never inherits the origin of the previous one.
  HybridRebaseFrame engagement_rebase{};
  bool has_engagement_rebase{false};

  // --- cleanup ---------------------------------------------------------------------------

  bool cleanup_requested{false};
  std::string cleanup_error;

  // --- helpers ---------------------------------------------------------------------------

  bool CleanupConfirmed() const
  {
    if (!cleanup_requested || executor == nullptr) return false;
    return executor->closed() && !executor->worker_alive();
  }

  void ConsumeObservationIdentity(const ObservationIdentity& observation)
  {
    last_sample_id = observation.sample_id;
    has_last_sample_id = true;
    last_execution_tick = observation.control_tick;
    has_last_execution_tick = true;
    segment_id = observation.segment_id;
    has_segment = true;
    source_frame = observation.source_frame;
    has_source_frame = true;
  }

  /// Measured-input checks shared by Warmup and Step.  `require_new` adds the strictly new
  /// sample/tick rules and the requirement that the capture happened after warmup ended.
  /// `enforce_source_age` is cleared only by the discarded rehearsal: nothing it produces is
  /// used, so the age of the measurement must not decide whether the rehearsal may run.  The
  /// future-skew guard stays in both cases because it is a clock-domain sanity check, not an age
  /// judgement.  The real command path always enforces the age limit.
  InputRejection CheckMeasurement(const WorldState& state, const Conditioning& conditioning,
                                  const ObservationIdentity& observation, bool require_new,
                                  bool enforce_source_age = true) const
  {
    if (!IsFinite(state)) {
      return Reject(DiffusionStatus::INVALID_INPUT,
                    "measured world state contains a non-finite value");
    }
    if (!IsFinite(conditioning)) {
      return Reject(DiffusionStatus::INVALID_INPUT, "measured conditioning contains a non-finite value");
    }
    if (observation.segment_id.empty()) {
      return Reject(DiffusionStatus::INVALID_INPUT, "observation segment_id must not be empty");
    }
    if (observation.trial_generation != config.trial_generation) {
      return Reject(DiffusionStatus::INVALID_INPUT,
                    "observation trial generation does not match the loaded trial");
    }
    if (config.expected_source_frame >= 0 &&
        observation.source_frame != config.expected_source_frame) {
      return Reject(DiffusionStatus::INVALID_INPUT,
                    "observation source_frame differs from the expected frame");
    }
    if (has_segment && observation.segment_id != segment_id) {
      return Reject(DiffusionStatus::INVALID_INPUT,
                    "observation segment_id changed without a reset");
    }
    if (has_source_frame && observation.source_frame != source_frame) {
      return Reject(DiffusionStatus::INVALID_INPUT,
                    "observation source_frame changed without a reset");
    }
    const MonotonicTimeUs now = clock();
    const std::int64_t age_us = now - observation.capture_time_us;
    if (enforce_source_age && age_us > SecondsToMicros(config.max_source_age_seconds)) {
      return Reject(DiffusionStatus::SOURCE_TOO_OLD,
                    "observation is older than the configured source-age limit");
    }
    if (age_us < -SecondsToMicros(config.max_future_skew_seconds)) {
      return Reject(DiffusionStatus::SOURCE_IN_FUTURE,
                    "observation capture time is in the future");
    }
    if (!require_new) return InputRejection{};
    if (has_last_sample_id && observation.sample_id <= last_sample_id) {
      return Reject(DiffusionStatus::INVALID_INPUT,
                    "observation sample_id must be strictly new");
    }
    if (has_last_execution_tick && observation.control_tick <= last_execution_tick) {
      return Reject(DiffusionStatus::INVALID_INPUT, "execution tick must be strictly increasing");
    }
    if (!has_last_execution_tick && has_warmup_tick && observation.control_tick < warmup_tick) {
      return Reject(DiffusionStatus::INVALID_INPUT, "execution tick regressed relative to warmup");
    }
    if (has_warmup_end && observation.capture_time_us < warmup_end_time_us) {
      return Reject(DiffusionStatus::INVALID_INPUT,
                    "observation was captured before warmup ended");
    }
    return InputRejection{};
  }

  void ClearObservationIdentity()
  {
    has_last_sample_id = false;
    last_sample_id = 0;
    has_last_execution_tick = false;
    last_execution_tick = 0;
    has_warmup_tick = false;
    warmup_tick = 0;
    has_warmup_end = false;
    warmup_end_time_us = 0;
    has_segment = false;
    segment_id.clear();
    has_source_frame = false;
    source_frame = 0;
    activated = false;
    has_bootstrap_sample_id = false;
    last_bootstrap_sample_id = 0;
    has_bootstrap_segment = false;
    bootstrap_segment_id.clear();
  }

  void ClearPendingExecution()
  {
    has_pending_execution = false;
    pending_execution_id = kNoExecutionId;
    pending_state = WorldState{};
    pending_latent = RawLatent{};
    pending_sample_id = 0;
    pending_control_tick = 0;
    pending_capture_time_us = 0;
    pending_source_frame = 0;
    pending_segment_id.clear();
    pending_provenance = ExecutionProvenance{};
  }

  /// Cleanup of the guidance session itself (no scheduler change).  Every episode-ending path
  /// calls this, so a guided engagement can never leak into a later unguided episode.
  void ClearGuidanceSession()
  {
    guidance_active = false;
    guidance_reference = nullptr;
    guidance_alignment = nullptr;
    guidance_clock_started = false;
    guidance_clock_origin = 0;
    guidance_endpoint_reached = false;
    in_flight_guidance_mode = DiffusionTaskMode::UNGUIDED_CONTINUATION;
    // The root-velocity overlay belongs to the engagement that just ended: its spec, its latched
    // frame and the mode flag are cleared by the same call, so a later episode never inherits them.
    velocity_guidance_active = false;
    velocity_guidance_direction = VelocityGuidanceDirection::FORWARD;
    velocity_yaw0 = 0.0;
    has_velocity_yaw0 = false;
    in_flight_velocity_guidance = VelocityGuidanceSpec{};
    velocity_goal_world_xy = std::array<double, 2>{};
    has_velocity_goal_world = false;
    velocity_plans = 0;
    velocity_grad_norm_last = 0.0f;
    velocity_grad_norm_max = 0.0f;
    // The reference timeline restarts with the next episode: the first plan of that episode is
    // labelled with its own wall tick again.
    phase_tick = 0;
    has_phase = false;
    ClearPhaseLock();
  }

  /// Drop the phase-lock bookkeeping.  Every path that invalidates the phase calls this, so a new
  /// engagement cannot inherit a parked tick count or a forced-advance count from the previous one.
  void ClearPhaseLock()
  {
    phase_lock_ticks = 0;
    phase_forced_advances = 0;
  }

  /// The engagement mode every newly built request carries.  Exactly one of the three: the two
  /// engagement overlays are mutually exclusive, and neither is the loaded task identity.
  DiffusionTaskMode CurrentGuidanceMode() const
  {
    if (velocity_guidance_active) return DiffusionTaskMode::VELOCITY_GUIDANCE;
    return guidance_active ? DiffusionTaskMode::KEYFRAME_INPAINTING
                           : DiffusionTaskMode::UNGUIDED_CONTINUATION;
  }

  /// Reference frame index of one source tick.  Preparation (before the clock starts) always
  /// uses reference frame zero; afterwards `f = source_tick - origin`, never counting planner
  /// completions or evidence rows.
  int GuidanceFrameIndex(SourceTick source_tick) const
  {
    if (!guidance_active) return -1;
    // The base shifts the whole guidance timeline onto the region of the clip this episode belongs to,
    // so the current row, the keyframes and the phase search all name frames of one contiguous
    // region.  The shift is deliberately not clamped: passing the clip's end is what ends the
    // engagement.  Zero keeps the legacy mapping anchored on the clip's frame zero.
    if (!guidance_clock_started) return config.reference_frame_base;
    if (source_tick < guidance_clock_origin) return config.reference_frame_base;
    return config.reference_frame_base + static_cast<int>(source_tick - guidance_clock_origin);
  }

  /// True when the near keyframe of this source tick is already out of range.  Selection itself
  /// stays in the guidance module (`SelectKeyframeTargets`); the owner only freezes new
  /// planning on this predicate.
  bool GuidanceEndpoint(SourceTick source_tick) const
  {
    if (!guidance_active || guidance_reference == nullptr) return false;
    const int frame_count = static_cast<int>(guidance_reference->frames.size());
    return GuidanceFrameIndex(source_tick) + kKeyframeNearOffset >= frame_count;
  }

  // --- closed-loop phase selection ---------------------------------------------------------

  /// The tick of the reference timeline the robot is currently at.  Without a selection yet
  /// (or with the feature off) the wall control tick stands in for it, which is the legacy
  /// behaviour to the tick.
  SourceTick ReferenceTick(SourceTick control_tick) const
  {
    if (!config.phase_selection) return control_tick;
    return has_phase ? phase_tick : control_tick;
  }

  /// Tick label of the next planner request.  The request describes the row AFTER the last
  /// executed one, so the reference cannot replay a row the robot has already played, and the
  /// plan's rows are anchored one frame past the measured pose.
  SourceTick PlanSourceTick(SourceTick control_tick) const
  {
    if (!config.phase_selection || !has_phase) return control_tick;
    return phase_tick + 1;
  }

  /// Fill the plan-window bundle from the owner members the row math reads; the selection writes
  /// `last_phase_choice`, `has_phase_choice` and `last_selected_row` back through it.  Its own call
  /// keeps this bookkeeping outside the row-search timing.
  void FillPlanWindowState(PlanWindowState* state)
  {
    state->packer = packer;
    state->plan_rebase = plan_rebase;
    state->has_plan_states = has_plan_states;
    state->has_accepted = has_accepted;
    state->accepted_source_tick = accepted.source_tick;
    state->guidance_active = guidance_active;
    state->guidance_clock_started = guidance_clock_started;
    state->guidance_reference = guidance_reference;
    state->guidance_alignment = guidance_alignment;
    state->has_phase = has_phase;
    state->phase_tick = phase_tick;
    state->guidance_clock_origin = guidance_clock_origin;
    state->pose_error_root_weight = config.pose_error_root_weight;
    state->pose_error_orientation_weight = config.pose_error_orientation_weight;
    state->pose_error_body_weight = config.pose_error_body_weight;
    state->phase_lead_rows = config.phase_lead_rows;
    state->phase_search_back_rows = config.phase_search_back_rows;
    state->last_phase_choice = &last_phase_choice;
    state->has_phase_choice = &has_phase_choice;
    state->last_selected_row = &last_selected_row;
  }

  void ClearPlanStates()
  {
    has_plan_states = false;
    plan_rebase = HybridRebaseFrame{};
    has_plan_rebase = false;
    has_plan_token_rows = false;
    chain_row = -1;
    has_chain_row = false;
    last_selected_row = -1;
    has_phase_choice = false;
    for (HybridState& row : plan_states) row = HybridState{};
  }

  /// A new engagement starts with a new frozen frame: whatever the previous one froze is dropped.
  void ClearEngagementRebase()
  {
    has_engagement_rebase = false;
    engagement_rebase = HybridRebaseFrame{};
  }

  /// Append one window-trace record for this cycle.  Gated on the same `X2_DEBUG` switch and
  /// `cycle_trace_records` cap as the JSON cycle trace.  The decoder fields carry exactly what
  /// the decode callable returned (`facts.have_decoder`); on any other exit the status is set and
  /// the float fields stay zero.
  void WriteWindowTrace(const DiffusionStepResult& result, const WindowTraceFacts& facts)
  {
    if (!CycleTraceEnabled()) return;
    if (window_trace_records >= config.cycle_trace_records) return;
    WindowTraceSink& sink = ProcessWindowTraceSink();
    if (!sink.open && !OpenWindowTraceSink(&sink)) return;
    if (sink.bytes + kWindowTraceRecordBytes > kWindowTraceByteCeiling) return;

    WindowTraceRecord record;
    record.control_tick = static_cast<std::int64_t>(result.control_tick);
    record.step_sequence = window_trace_records + 1;
    record.step_status = static_cast<std::int32_t>(result.status);
    record.selected_window_row = facts.selected_window_row;
    record.chosen_row = facts.chosen_row;
    record.plan_source_tick = has_accepted ? static_cast<std::int32_t>(accepted.source_tick) : 0;
    record.plan_frame0 = has_accepted ? GuidanceFrameIndex(accepted.source_tick) : 0;
    record.flags = (has_accepted ? kWindowTraceAcceptedPlan : 0) |
                   (last_request_chained ? kWindowTraceChained : 0) |
                   (has_engagement_rebase ? kWindowTraceFrozenOrigin : 0) |
                   (has_last_request_semantics ? kWindowTraceHasSemantics : 0);
    // The record's own wall clock, so a reader joins this plan to its measured pose in
    // `samples_*.csv` by `t_wall` instead of assuming anything about tick bases.
    record.t_wall = std::chrono::duration<double>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    if (has_last_request_semantics) {
      record.state_clean = last_request_mask.state_clean;
      record.latent_clean = last_request_mask.latent_clean;
      for (int row = 0; row < kWindowRows; ++row) {
        for (int column = 0; column < kTokenDim; ++column) {
          record.initial_noise[static_cast<std::size_t>(row) * kTokenDim +
                               static_cast<std::size_t>(column)] =
              last_request_noise[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
        }
      }
    }
    record.clamp_ratio = static_cast<float>(config.clamp_ratio);
    // The rebase frame of the accepted plan is the frame its token window was packed against, so
    // a reader can reconstruct the physical rows of the logged window from these seven floats.
    if (has_plan_rebase) {
      record.rebase[0] = static_cast<float>(plan_rebase.position[0]);
      record.rebase[1] = static_cast<float>(plan_rebase.position[1]);
      record.rebase[2] = static_cast<float>(plan_rebase.position[2]);
      record.rebase[3] = static_cast<float>(plan_rebase.yaw);
      record.rebase[4] = static_cast<float>(plan_rebase.linear_velocity[0]);
      record.rebase[5] = static_cast<float>(plan_rebase.linear_velocity[1]);
      record.rebase[6] = static_cast<float>(plan_rebase.linear_velocity[2]);
    }
    if (has_plan_token_rows) {
      for (int row = 0; row < kWindowRows; ++row) {
        for (int column = 0; column < kTokenDim; ++column) {
          record.window[static_cast<std::size_t>(row) * kTokenDim + static_cast<std::size_t>(column)] =
              plan_token_rows[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
        }
      }
    }
    if (facts.have_decoder) {
      record.decoder_latent = facts.decoder_latent;
      record.decoder_conditioning = facts.decoder_conditioning;
      record.decoder_action = facts.decoder_action;
    }
    std::vector<unsigned char> bytes;
    AppendWindowTraceRecord(&bytes, record);
    sink.stream.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
    sink.bytes += bytes.size();
    ++window_trace_records;
  }

  /// Scheduler-level invalidation.  The in-flight request keeps its ownership tombstone until
  /// a matching completion drains it or the worker is closed; a reset claims no cancellation.
  void InvalidateScheduler()
  {
    has_pending = false;
    pending = PlannerRequest{};
    has_pending_rebase = false;
    pending_rebase = HybridRebaseFrame{};
    has_accepted = false;
    accepted = AcceptedPlan{};
    ClearEngagementRebase();
    ClearPlanStates();
    new_plan_since_consume = false;
    has_plan_first_use = false;
    plan_first_use_tick = 0;
    fallback_warning_emitted = false;
    has_last_control_tick = false;
    last_control_tick = 0;
    ++generation;
  }

  void Fault(DiffusionStatus status, const std::string& detail)
  {
    if (released || shutdown) return;
    faulted = true;
    fault_status = status;
    fault_reason = detail;
    lifecycle = DiffusionLifecycle::FAULT;
    activated = false;
    ClearPendingExecution();
    InvalidateScheduler();
    // A fault suppresses new dispatch before bounded worker cleanup.
    cleanup_requested = true;
    CloseWorker();
  }

  void ClearFault()
  {
    faulted = false;
    fault_status = DiffusionStatus::INVALID_INPUT;
    fault_reason.clear();
    cleanup_error.clear();
  }

  /// Bounded exact cleanup of the owned worker: shutdown frame, then terminate/kill/reap.
  bool CloseWorker()
  {
    if (executor == nullptr) {
      cleanup_error = "no planner executor is owned";
      return false;
    }
    std::string shutdown_error;
    executor->RequestShutdown(&shutdown_error);
    if (!CleanupConfirmed() && !shutdown_error.empty()) cleanup_error = shutdown_error;
    return CleanupConfirmed();
  }

  bool SubmitPendingIfIdle()
  {
    if (!has_pending || has_in_flight) return false;
    if (faulted || released || shutdown) return false;
    if (executor == nullptr) return false;
    const PlannerRequest request = pending;
    has_pending = false;
    // Ownership is retained before the submission attempt: a failed submit does not prove that
    // the worker did not start the work.
    has_in_flight = true;
    in_flight_request_id = request.request_id;
    in_flight_generation = request.policy_generation;
    in_flight_source_tick = request.source_tick;
    in_flight_source_time_us = request.source_time_us;
    in_flight_sample_id = request.source_sample_id;
    in_flight_source_frame = request.source_frame;
    in_flight_guidance_mode = request.guidance_mode;
    in_flight_velocity_guidance = request.velocity_guidance;
    in_flight_rebase = pending_rebase;
    has_in_flight_rebase = has_pending_rebase;
    has_pending_rebase = false;
    std::string error;
    const auto submit_begin = std::chrono::steady_clock::now();
    const bool submitted = executor->Submit(request, &error);
    timing_submit_us = D5ElapsedUs(submit_begin);
    if (!submitted) {
      Fault(DiffusionStatus::PLANNER_FAILURE,
            error.empty() ? std::string("planner executor submit failed") : error);
      return false;
    }
    return true;
  }

  void ReleaseInFlight()
  {
    has_in_flight = false;
    in_flight_request_id = kPendingRequestId;
    in_flight_generation = 0;
    in_flight_source_tick = 0;
    in_flight_source_time_us = 0;
    in_flight_sample_id = 0;
    in_flight_source_frame = 0;
    has_in_flight_rebase = false;
    in_flight_rebase = HybridRebaseFrame{};
  }

  void HandleResult(const PlannerResult& result)
  {
    if (!result.success) {
      Fault(DiffusionStatus::PLANNER_FAILURE,
            result.error.empty() ? std::string("planner reported a failure")
                                 : ("planner failed: " + result.error));
      return;
    }
    if (result.source_tick != in_flight_source_tick) {
      Fault(DiffusionStatus::INVALID_PLAN,
            "planner result source tick differs from its request");
      return;
    }
    if (result.source_sample_id != in_flight_sample_id) {
      Fault(DiffusionStatus::INVALID_PLAN,
            "planner result source sample differs from its request");
      return;
    }
    if (result.valid_until_tick != in_flight_source_tick + static_cast<SourceTick>(kFutureSteps)) {
      Fault(DiffusionStatus::INVALID_PLAN,
            "planner result horizon is not the fixed 33-row suffix");
      return;
    }
    if (!IsFinite(result.tokens)) {
      Fault(DiffusionStatus::INVALID_PLAN, "planner result contains a non-finite token value");
      return;
    }
    if (packer == nullptr) {
      Fault(DiffusionStatus::INVALID_PLAN, "the owner runtime has no state packer");
      return;
    }
    AcceptedPlan plan;
    plan.plan_id = next_plan_id++;
    plan.request_id = result.request_id;
    plan.policy_generation = result.policy_generation;
    plan.trial_generation = result.trial_generation;
    plan.source_sample_id = result.source_sample_id;
    plan.source_tick = result.source_tick;
    plan.valid_until_tick = result.valid_until_tick;
    plan.source_time_us = in_flight_source_time_us;
    plan.source_frame = in_flight_source_frame;
    plan.task = config.task;
    plan.guidance_mode = in_flight_guidance_mode;
    plan.velocity_guidance = in_flight_velocity_guidance;
    for (int row = kCurrentRow; row < kWindowRows; ++row) {
      RawLatent normalized{};
      for (int column = 0; column < kLatentDim; ++column) {
        normalized[static_cast<std::size_t>(column)] =
            result.tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(kStateDim + column)];
      }
      RawLatent raw{};
      std::string error;
      if (!packer->DenormalizeLatent(normalized, &raw, &error)) {
        Fault(DiffusionStatus::INVALID_PLAN,
              error.empty() ? std::string("planner result latent rows could not be denormalized")
                            : ("planner result latent rows could not be denormalized: " + error));
        return;
      }
      if (!IsFinite(raw)) {
        Fault(DiffusionStatus::INVALID_PLAN, "planner result latent row is not finite");
        return;
      }
      plan.raw_latents[static_cast<std::size_t>(row - kCurrentRow)] = raw;
    }
    // Closed-loop phase selection needs the SAME rows as physical states in the plan's own
    // frame, so the pose walk scores metres and radians instead of normalized units.  The state
    // columns are already in the result; they are denormalized here and dropped with the plan.
    ClearPlanStates();
    // The plan's own frame is retained with the plan: the plan-chaining stage transforms a row
    // copied out of this plan into the frame of the request it is copied into.  The pose walk is
    // the other reader, and it is guarded by `has_plan_states`.
    plan_rebase = in_flight_rebase;
    has_plan_rebase = has_in_flight_rebase;
    if (config.phase_selection && has_in_flight_rebase) {
      std::array<HybridState, kPlanRows> states{};
      for (int row = kCurrentRow; row < kWindowRows; ++row) {
        HybridState normalized_state{};
        for (int column = 0; column < kStateDim; ++column) {
          normalized_state[static_cast<std::size_t>(column)] =
              result.tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
        }
        HybridState hybrid{};
        std::string state_error;
        if (!packer->DenormalizeState(normalized_state, &hybrid, &state_error)) {
          Fault(DiffusionStatus::INVALID_PLAN,
                state_error.empty() ? std::string("planner result state rows could not be denormalized")
                                    : ("planner result state rows could not be denormalized: " + state_error));
          return;
        }
        states[static_cast<std::size_t>(row - kCurrentRow)] = hybrid;
      }
      plan_states = states;
      has_plan_states = true;
    }
    // Every accepted plan retains its whole token window (states AND latents, all `kWindowRows`
    // rows).  Plan chaining is the first reader: it copies the rows around the executed one
    // verbatim, including the history rows the sampler restored as clean.  The per-cycle window
    // trace is the second reader, and it must log a real window for every arm, not only a chaining
    // arm, so the retention is unconditional and is not coupled to the debug switch.  The phase
    // walk above denormalizes the generated rows into `plan_states`; this keeps the normalized
    // token, which is what a request's window holds, so a frozen-frame copy is exact.  Dropped
    // with the plan by `ClearPlanStates`.
    for (int row = 0; row < kWindowRows; ++row) {
      plan_token_rows[static_cast<std::size_t>(row)] =
          result.tokens[static_cast<std::size_t>(row)];
    }
    has_plan_token_rows = true;
    RecordVelocityGuidancePlan(result.tokens);
    accepted = plan;
    has_accepted = true;
    new_plan_since_consume = true;
    has_plan_first_use = false;
    fallback_warning_emitted = false;
  }

  void PollInternal(std::vector<PlannerResult>* sink)
  {
    if (released || shutdown) return;
    if (faulted) return;
    SubmitPendingIfIdle();
    if (faulted) return;
    std::vector<PlannerResult> results;
    std::string error;
    if (executor == nullptr) {
      Fault(DiffusionStatus::PLANNER_FAILURE, "no planner executor is owned");
      return;
    }
    const auto poll_begin = std::chrono::steady_clock::now();
    const bool poll_ok = executor->Poll(&results, &error);
    timing_poll_us = D5ElapsedUs(poll_begin);
    if (!poll_ok) {
      Fault(DiffusionStatus::PLANNER_FAILURE,
            error.empty() ? std::string("planner executor poll failed") : error);
      return;
    }
    for (const PlannerResult& result : results) {
      const bool matches_active = has_in_flight && result.request_id == in_flight_request_id &&
                                  result.policy_generation == in_flight_generation;
      if (matches_active) {
        // Only a completion from the current generation and trial is a candidate plan.  A
        // stale completion still proves that the active work drained, so the tombstone clears.
        if (result.policy_generation == generation &&
            result.trial_generation == config.trial_generation) {
          HandleResult(result);
        }
        ReleaseInFlight();
      }
      if (sink != nullptr) sink->push_back(result);
      if (faulted) return;
    }
    SubmitPendingIfIdle();
  }

  ConsumeResult Consume(SourceTick control_tick, const WorldState& current_state)
  {
    ConsumeResult result;
    if (has_last_control_tick && control_tick <= last_control_tick) {
      result.status = DiffusionStatus::INVALID_INPUT;
      result.detail = "control_tick must increase strictly";
      return result;
    }
    has_last_control_tick = true;
    last_control_tick = control_tick;
    PollInternal(nullptr);
    if (faulted) {
      result.status = fault_status;
      result.detail = fault_reason;
      return result;
    }
    if (!has_accepted) {
      ClearPlanStates();
      result.status = DiffusionStatus::WAITING_FOR_PLAN;
      result.detail = "no accepted latent plan is ready";
      return result;
    }
    int row = -1;
    if (config.phase_selection) {
      // Closed loop: the row is chosen from the measured pose, forward-only, from the plan's
      // first row on a new plan and from the previous tick's row afterwards.  No wall clock
      // enters the choice, so a plan that is several ticks old still selects the row that
      // describes where the robot actually is.
      SelectionTrace trace;
      PlanWindowState window;
      FillPlanWindowState(&window);
      const auto select_begin = std::chrono::steady_clock::now();
      row = SelectRow(window, current_state, control_tick, &trace);
      timing_select_us = D5ElapsedUs(select_begin);
      if (row < 0 || row >= kPlanRows) {
        // No scorable plan (no rebase frame, or no state rows): take the plan's own source row.
        // That is the row the plan was requested for, so the phase still advances exactly one
        // step, and the counter shows how often the pose walk could not decide.
        row = 0;
        ++selection_fallbacks;
      }
      new_plan_since_consume = false;
      result.fallback_ticks = 0;
      const SourceTick candidate = has_phase_choice
                                       ? last_phase_choice
                                       : accepted.source_tick + static_cast<SourceTick>(row);
      has_phase_choice = false;
      // The executed frame the previous tick reached.  `has_phase` is false after every
      // invalidation and `phase_tick` is zeroed with it, so a new engagement can never inherit a
      // parked count: it starts at "no previous phase" here.
      const bool has_previous_phase = has_phase;
      const SourceTick previous_phase = phase_tick;
      // Monotone by construction: a plan that was requested before the last selection, or a
      // reference frame that matches an earlier pose, must never pull the timeline back.
      phase_tick = has_phase ? std::max(phase_tick, candidate) : candidate;
      has_phase = true;
      // Bounded lock break (`phase_lock_break_ticks`).  The pose-matched selection advances only
      // when the walk finds a later frame, so a pose that no longer matches a later frame parks
      // the reference while the robot keeps moving (measured on the robot: frame 120 of 340 held
      // for 209 control ticks, 4.58 s).  After N parked ticks the executed frame is forced forward
      // by exactly one, which keeps the reference timeline moving at the configured bound.
      if (!has_previous_phase || phase_tick > previous_phase) {
        phase_lock_ticks = 0;
      } else {
        ++phase_lock_ticks;
      }
      if (config.phase_lock_break_ticks > 0 && phase_lock_ticks >= config.phase_lock_break_ticks) {
        // The last reference frame this engagement can reach.  Before the clock starts, without a
        // reference or with an empty one there is no timeline to stay inside, so the forced step
        // is only bounded by the monotone rule above.
        const bool has_timeline = guidance_active && guidance_clock_started &&
                                  guidance_reference != nullptr &&
                                  !guidance_reference->frames.empty();
        const SourceTick last_frame =
            has_timeline ? guidance_clock_origin +
                               static_cast<SourceTick>(guidance_reference->frames.size() - 1)
                         : 0;
        if (!has_timeline || phase_tick < last_frame) {
          ++phase_tick;
          ++phase_forced_advances;
        }
        phase_lock_ticks = 0;
      }
      last_phase_trace = trace;
      last_phase_error = trace.error;
      last_open_loop_error = trace.open_loop_error;
      last_open_loop_row = trace.open_loop_row;
      has_phase_trace = true;
    } else {
      if (control_tick < accepted.source_tick) {
        result.status = DiffusionStatus::PLAN_NOT_YET_VALID;
        result.detail = "accepted latent plan starts after the execution tick";
        result.plan_id = accepted.plan_id;
        return result;
      }
      if (control_tick > accepted.valid_until_tick) {
        result.status = DiffusionStatus::PLAN_EXHAUSTED;
        result.detail = "accepted latent plan has no execution-tick suffix";
        result.plan_id = accepted.plan_id;
        has_accepted = false;
        ClearPlanStates();
        return result;
      }
      row = static_cast<int>(control_tick - accepted.source_tick);
      const int open_loop = std::min(kPlanRows - 1, row + 1);
      last_open_loop_row = open_loop;
      last_open_loop_error = 0.0;
      last_phase_error = 0.0;
      has_phase_trace = false;
      last_selected_row = row;
      if (new_plan_since_consume) {
        new_plan_since_consume = false;
        has_plan_first_use = true;
        plan_first_use_tick = control_tick;
        result.fallback_ticks = 0;
      } else {
        if (!has_plan_first_use) {
          has_plan_first_use = true;
          plan_first_use_tick = control_tick;
          result.fallback_ticks = 0;
        } else {
          result.fallback_ticks = control_tick - plan_first_use_tick;
        }
        if (result.fallback_ticks >= static_cast<SourceTick>(config.max_fallback_ticks) &&
            !fallback_warning_emitted) {
          fallback_warning_emitted = true;
          result.warning = true;
        }
      }
    }
    // Record r: the WINDOW row the scheduler executed at this control tick.  `chain_row` and the
    // stored plan token window share one convention, the window row, so a plan-chaining request
    // built on a later tick seeds its history rows 0..7 and its current row from the accepted plan
    // window rows around r.
    chain_row = row + kCurrentRow;
    has_chain_row = true;
    result.status = DiffusionStatus::ACTION;
    result.row = row;
    result.plan_id = accepted.plan_id;
    return result;
  }

  InputRejection ValidateAcceptedPlan(MonotonicTimeUs now, SourceFrame observation_frame,
                                      bool enforce_source_age = true) const
  {
    if (!TaskIdentityMatches(accepted.task, config.task)) {
      return Reject(DiffusionStatus::INVALID_PLAN, "plan task identity is incompatible");
    }
    // The engagement mode is bound to the plan: a plan denoised under another guidance mode
    // (a previous engagement) can never become a command.
    if (accepted.guidance_mode != CurrentGuidanceMode()) {
      return Reject(DiffusionStatus::INVALID_PLAN, "plan guidance mode is incompatible");
    }
    if (accepted.policy_generation != generation) {
      return Reject(DiffusionStatus::INVALID_PLAN, "plan policy generation is stale");
    }
    if (accepted.trial_generation != config.trial_generation) {
      return Reject(DiffusionStatus::INVALID_PLAN, "plan trial generation is incompatible");
    }
    if (accepted.valid_until_tick < accepted.source_tick) {
      return Reject(DiffusionStatus::INVALID_PLAN, "plan valid ticks precede the source tick");
    }
    if (accepted.valid_until_tick != accepted.source_tick + static_cast<SourceTick>(kFutureSteps)) {
      return Reject(DiffusionStatus::INVALID_PLAN, "plan horizon is not the fixed 33-row suffix");
    }
    if (accepted.source_frame != observation_frame) {
      return Reject(DiffusionStatus::INVALID_PLAN,
                    "plan source frame is incompatible with the current observation");
    }
    if (!IsFinite(accepted.raw_latents)) {
      return Reject(DiffusionStatus::INVALID_PLAN, "plan contains a non-finite raw latent");
    }
    const std::int64_t age_us = now - accepted.source_time_us;
    if (enforce_source_age && age_us > SecondsToMicros(config.max_source_age_seconds)) {
      return Reject(DiffusionStatus::SOURCE_TOO_OLD,
                    "plan source timestamp exceeded its age limit");
    }
    if (age_us < -SecondsToMicros(config.max_future_skew_seconds)) {
      return Reject(DiffusionStatus::SOURCE_IN_FUTURE,
                    "plan source timestamp is in the future");
    }
    return InputRejection{};
  }

  ExecutionProvenance BuildProvenance(SourceTick execution_tick) const
  {
    ExecutionProvenance provenance;
    provenance.plan_id = accepted.plan_id;
    provenance.request_id = accepted.request_id;
    provenance.policy_generation = accepted.policy_generation;
    provenance.trial_generation = accepted.trial_generation;
    provenance.source_sample_id = accepted.source_sample_id;
    provenance.source_tick = accepted.source_tick;
    provenance.execution_tick = execution_tick;
    provenance.valid_until_tick = accepted.valid_until_tick;
    provenance.source_time_us = accepted.source_time_us;
    provenance.source_frame = accepted.source_frame;
    provenance.task = accepted.task;
    return provenance;
  }

  /// The accepted plan WINDOW row `source` as a physical hybrid in the frame `to`: denormalized,
  /// then retargeted with `per_plan`.  Used for the current-row blend, which is a rigid motion.
  bool ChainedPlanRowPhysical(int source, const HybridRebaseFrame& to, HybridState* physical,
                              std::string* error) const
  {
    HybridState token{};
    for (int column = 0; column < kStateDim; ++column)
      token[static_cast<std::size_t>(column)] =
          plan_token_rows[static_cast<std::size_t>(source)][static_cast<std::size_t>(column)];
    if (!packer->DenormalizeState(token, physical, error)) return false;
    if (!config.plan_frame_frozen) RetargetRootBlock(plan_rebase, to, physical);
    return true;
  }

  /// Plan chaining (`history_init: plan_chain`): continue the accepted plan instead of rebuilding
  /// the past eight rows from measurements.  `r` is the WINDOW row the scheduler executed and the
  /// stored plan window is indexed by window row, so rows 0..7 copy the accepted plan's window
  /// rows `[r-8 .. r-1]` exactly and row 8 blends the row at `r` with the measurement.  The plan
  /// window covers every row of that range, including its own history rows, so no source falls
  /// back to the packer's row; only the engagement's first request, which has no accepted plan,
  /// keeps the zero-fill start.  The plan rows are held against the plan's rebase frame; with
  /// `plan_frame_frozen` that is this window's frame, so the copy is verbatim, and with `per_plan`
  /// only the 15 root dims are retargeted into this window's frame.  The chained rows are PRESENT,
  /// not synthetic, so the zero-fill token the packer wrote for an absent history row never stands
  /// in for one, and they stay clean in the mask.
  ///
  /// The step runs unconditionally: when the guard is false the window keeps the rows the packer
  /// wrote and the two request diagnostics are cleared.  `rebase` is the frame `Pack` reported for
  /// this request and `synthetic` is the mask that same call wrote.
  bool ApplyPlanChaining(const HybridRebaseFrame& rebase, HybridWindow& window,
                         SyntheticRowMask& synthetic, std::string* error)
  {
    std::string pack_error;
    last_request_chained = false;
    last_request_chain_row = -1;
    if (config.plan_chaining && has_accepted && has_chain_row && has_plan_token_rows &&
        chain_row >= kCurrentRow && chain_row < kWindowRows &&
        (config.plan_frame_frozen || has_plan_rebase)) {
      const int r = chain_row;
      // Plan-window bundle of the row copy: the stored window, the plan's frame and the
      // frozen/per-plan switch are the owner state it reads.
      PlanWindowState state;
      state.packer = packer;
      state.plan_rebase = plan_rebase;
      state.plan_token_rows = &plan_token_rows;
      state.plan_frame_frozen = config.plan_frame_frozen;
      for (int row = 0; row < kCurrentRow; ++row) {
        const int source = r - kCurrentRow + row;
        if (source < 0 || source >= kWindowRows) continue;
        DiffusionTokenRow chained;
        if (!ChainedPlanRow(state, source, rebase, &chained, &pack_error)) {
          if (error != nullptr) {
            *error = pack_error.empty() ? std::string("a chained history row could not be retargeted")
                                        : pack_error;
          }
          return false;
        }
        for (int column = 0; column < kTokenDim; ++column)
          window.tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] =
              chained[static_cast<std::size_t>(column)];
        window.mask.state_clean[static_cast<std::size_t>(row)] = 1u;
        window.mask.latent_clean[static_cast<std::size_t>(row)] = 1u;
        synthetic[static_cast<std::size_t>(row)] = 0;
      }
      // Current row: the plan row the scheduler executed, blended with this measurement.  The
      // blend is physical, so a per_plan retarget stays a rigid motion; the sample level and the
      // initial noise of the row 8 latent are untouched, so the sampler still generates it.
      HybridState plan_physical{};
      HybridState measured_token{};
      for (int column = 0; column < kStateDim; ++column)
        measured_token[static_cast<std::size_t>(column)] =
            window.tokens[static_cast<std::size_t>(kCurrentRow)][static_cast<std::size_t>(column)];
      HybridState measured_physical{};
      if (!ChainedPlanRowPhysical(r, rebase, &plan_physical, &pack_error) ||
          !packer->DenormalizeState(measured_token, &measured_physical, &pack_error)) {
        if (error != nullptr) {
          *error = pack_error.empty() ? std::string("the chained current row could not be retargeted")
                                      : pack_error;
        }
        return false;
      }
      HybridState blended{};
      for (int column = 0; column < kStateDim; ++column) {
        blended[static_cast<std::size_t>(column)] = static_cast<float>(
            config.clamp_ratio *
                static_cast<double>(plan_physical[static_cast<std::size_t>(column)]) +
            (1.0 - config.clamp_ratio) *
                static_cast<double>(measured_physical[static_cast<std::size_t>(column)]));
      }
      HybridState blended_token{};
      if (!packer->NormalizeState(blended, &blended_token, &pack_error)) {
        if (error != nullptr) {
          *error = pack_error.empty() ? std::string("the chained current row could not be normalized")
                                      : pack_error;
        }
        return false;
      }
      for (int column = 0; column < kStateDim; ++column)
        window.tokens[static_cast<std::size_t>(kCurrentRow)][static_cast<std::size_t>(column)] =
            blended_token[static_cast<std::size_t>(column)];
      last_request_chained = true;
      last_request_chain_row = r;
    }
    return true;
  }

  /// Fill one request's velocity-guidance overlay and latch the engagement frame on the first
  /// request that carries a goal.  The world goal is `speed * R_z(velocity_yaw0) * d0` and stays
  /// fixed for the whole engagement; this request expresses it in the channel frame it was packed
  /// against, `g_ch = R_z(rebase.yaw)^T (g_w - rebase.linear_velocity)`, which inverts the packer's
  /// own root-velocity equation.  `mean` and `std` come from the statistics of the same packer that
  /// produced the window, so the cost and the token normalization cannot disagree.
  bool WriteVelocityGuidance(const HybridRebaseFrame& rebase, PlannerRequest* request,
                             std::string* error)
  {
    if (request->guidance_mode != DiffusionTaskMode::VELOCITY_GUIDANCE) return true;
    const StateLatentStats& stats = packer->Statistics();
    if (!stats.valid || !stats.state.valid ||
        stats.state.mean.size() != static_cast<std::size_t>(kStateDim) ||
        stats.state.std.size() != static_cast<std::size_t>(kStateDim)) {
      if (error != nullptr) *error = "the packer statistics do not describe the 135-state block";
      return false;
    }
    double unit[2];
    if (!VelocityGuidanceDirectionUnitVector(velocity_guidance_direction, unit)) {
      if (error != nullptr) *error = "the velocity guidance direction is not a known direction";
      return false;
    }
    if (!has_velocity_yaw0) {
      velocity_yaw0 = rebase.yaw;
      has_velocity_yaw0 = true;
    }
    const double speed = config.velocity_guidance_speed_mps;
    const double cos_latched = std::cos(velocity_yaw0), sin_latched = std::sin(velocity_yaw0);
    const double goal_world[2] = {speed * (cos_latched * unit[0] - sin_latched * unit[1]),
                                  speed * (sin_latched * unit[0] + cos_latched * unit[1])};
    velocity_goal_world_xy = {goal_world[0], goal_world[1]};
    has_velocity_goal_world = true;
    const double cos_yaw = std::cos(rebase.yaw), sin_yaw = std::sin(rebase.yaw);
    const double dx = goal_world[0] - rebase.linear_velocity[0];
    const double dy = goal_world[1] - rebase.linear_velocity[1];
    VelocityGuidanceSpec spec;
    spec.goal_ch[0] = static_cast<float>(cos_yaw * dx + sin_yaw * dy);
    spec.goal_ch[1] = static_cast<float>(-sin_yaw * dx + cos_yaw * dy);
    for (int channel = 0; channel < kVelocityGuidanceChannelCount; ++channel) {
      const std::size_t index = static_cast<std::size_t>(kVelocityGuidanceFirstChannel + channel);
      spec.mean[channel] = static_cast<float>(stats.state.mean[index]);
      spec.std[channel] = static_cast<float>(stats.state.std[index]);
    }
    spec.strength = static_cast<float>(config.velocity_guidance_strength);
    spec.gradient_clip_norm = static_cast<float>(config.velocity_guidance_gradient_clip_norm);
    spec.first_row = config.velocity_guidance_first_row;
    spec.last_row = config.velocity_guidance_last_row;
    spec.active = true;
    request->velocity_guidance = spec;
    return true;
  }

  /// Build one owned planner request: packed measured prefix, explicit initial noise from
  /// `noise_source`, and the frozen bundle schedule copied from the configuration.
  bool BuildRequest(const WorldState& current_state, const Conditioning& conditioning,
                    const ObservationIdentity& observation, MonotonicTimeUs now,
                    RequestNoiseGenerator* noise_source, PlannerRequest* request,
                    HybridRebaseFrame* rebase_out, std::string* error)
  {
    (void)now;  // Request assembly must not refresh the measured capture timestamp.
    if (history.size() != static_cast<std::size_t>(kBootstrapPairs)) {
      if (error != nullptr) *error = "eight measured bootstrap pairs are required to build a request";
      return false;
    }
    if (packer == nullptr) {
      if (error != nullptr) *error = "the owner runtime has no state packer";
      return false;
    }
    WorldStateHistory measured{};
    RawLatentHistory latents{};
    SyntheticRowMask synthetic = NoSyntheticRows();
    int index = 0;
    for (const AcceptedPair& pair : history) {
      // An absent row contributes a mask bit instead of a state: the placeholder value below
      // is never read, because the packer writes that row from its zero-fill rule.
      measured[static_cast<std::size_t>(index)] = pair.synthetic ? WorldState{} : pair.state;
      latents[static_cast<std::size_t>(index)] = pair.latent;
      synthetic[static_cast<std::size_t>(index)] = pair.synthetic ? 1 : 0;
      ++index;
    }
    measured[static_cast<std::size_t>(kCurrentRow)] = current_state;
    HybridWindow window;
    HybridRebaseFrame rebase;
    // Frozen engagement frame: the frame is frozen when the key names `frozen`, and when the key
    // is absent (the behaviour before the key existed) only while plan chaining is on.  Every
    // request of the engagement is then packed against the frame taken at its first request, so a
    // plan row copied into the next request keeps the root block it was generated with.  `per_plan`
    // never freezes, and the chaining stage transforms a copied row into each request's frame.
    const bool freeze_frame =
        config.plan_frame_frozen && (config.plan_chaining || config.plan_frame_origin_specified);
    const HybridRebaseFrame* frozen =
        (freeze_frame && has_engagement_rebase) ? &engagement_rebase : nullptr;
    std::string pack_error;
    if (!packer->Pack(measured, latents, conditioning, &window, &pack_error, &synthetic, &rebase,
                      frozen)) {
      if (error != nullptr) {
        *error = pack_error.empty() ? std::string("the measured prefix could not be packed")
                                    : pack_error;
      }
      return false;
    }
    // The first request of the engagement captures the frame; `Pack` reports the frozen frame back
    // once one is passed, so this stays the engagement frame and never the current row's.
    if (freeze_frame && !has_engagement_rebase) {
      engagement_rebase = rebase;
      has_engagement_rebase = true;
    }
    if (rebase_out != nullptr) *rebase_out = rebase;
    // Plan chaining step: continue the accepted plan's rows where the plan covers them.
    if (!ApplyPlanChaining(rebase, window, synthetic, error)) return false;
    if (config.noise_fill_history) {
      // Training history fill: the eight absent past rows are noise at the highest diffusion
      // level, not the exact raw-zero token the packer wrote.  Clearing their clean bit is what
      // produces that, because the sampler takes every row outside the mask from the request's
      // initial noise and gives it the sampling level as its step id.  The current measured row
      // and the future rows keep the mask the packer built.  The rows are cleared here, not
      // through a numerics helper, so this translation unit keeps the exact link dependencies it
      // had before (the numeric test double substitutes that seam).
      for (int row = 0; row < kCurrentRow; ++row) window.mask.state_clean[row] = 0u;
      for (int row = 0; row < kLatentHistoryRows; ++row) window.mask.latent_clean[row] = 0u;
    } else if (config.noise_fill_absent_history) {
      // Absent-row noise fill: only a row the lane has not yet replaced with a committed pair is
      // turned into noise.  A row a real receipt filled keeps the clean bit the packer built, so the
      // history starts as noise and becomes the real history one frame at a time.  `synthetic[row]`
      // is set exactly for the rows without a pair, which is the same predicate the packer used to
      // decide whether a row carried a state at all.
      for (int row = 0; row < kCurrentRow; ++row) {
        if (synthetic[static_cast<std::size_t>(row)] == 0) continue;
        window.mask.state_clean[static_cast<std::size_t>(row)] = 0u;
      }
      for (int row = 0; row < kLatentHistoryRows; ++row) {
        if (synthetic[static_cast<std::size_t>(row)] == 0) continue;
        window.mask.latent_clean[static_cast<std::size_t>(row)] = 0u;
      }
    }
    PlannerRequest built;
    built.request_id = next_request_id++;
    built.policy_generation = generation;
    built.trial_generation = config.trial_generation;
    built.source_sample_id = observation.sample_id;
    // Closed-loop phase selection: the request describes the row after the last executed one, so
    // its tick label (and the guidance keyframe index derived from it) follows the measured pose
    // instead of the wall clock.  With the feature off this is the observation's own tick.
    built.source_tick = PlanSourceTick(observation.control_tick);
    built.source_time_us = observation.capture_time_us;
    built.source_frame = observation.source_frame;
    built.task = config.task;
    built.guidance_mode = CurrentGuidanceMode();
    built.clean_tokens = window.tokens;
    built.clean_mask = window.mask;
    built.conditioning = conditioning;
    built.alpha_bars = config.alpha_bars;
    built.sampler_method = config.sampler_method;
    built.flow_grid = config.flow_grid;
    built.valid_from_tick = built.source_tick;
    built.valid_until_tick = built.source_tick + static_cast<SourceTick>(kFutureSteps);
    if (!WriteVelocityGuidance(rebase, &built, error)) return false;
    if (guidance_active) {
      // One reference frame index for this request, then both targets are selected and packed
      // in the same immutable request.  The targets reuse the measured rows' rebase frame, so
      // the measured prefix and the fixed future rows share one packing convention.
      if (guidance_reference == nullptr || guidance_alignment == nullptr) {
        if (error != nullptr) *error = "the guidance engagement has no reference or alignment";
        return false;
      }
      const int frame_index = GuidanceFrameIndex(built.source_tick);
      if (frame_index < 0) {
        if (error != nullptr) *error = "the guidance frame index is negative";
        return false;
      }
      KeyframeSelection selection;
      std::string selection_error;
      if (!SelectKeyframeTargets(*guidance_reference, *guidance_alignment, frame_index, &selection,
                                &selection_error)) {
        if (error != nullptr) {
          *error = selection_error.empty() ? std::string("the keyframe targets could not be selected")
                                           : selection_error;
        }
        return false;
      }
      if (selection.phase == KeyframePhase::FINISHED) {
        // The caller checks the endpoint before building; a request must never carry an
        // out-of-range keyframe index.
        if (error != nullptr) *error = "the guidance endpoint is reached: no new request is built";
        return false;
      }
      if (!WriteKeyframeRow(*packer, rebase, selection.near, &built, &pack_error)) {
        if (error != nullptr) {
          *error = pack_error.empty() ? std::string("the near keyframe row could not be packed")
                                      : pack_error;
        }
        return false;
      }
      if (selection.phase == KeyframePhase::BOTH &&
          !WriteKeyframeRow(*packer, rebase, selection.far, &built, &pack_error)) {
        if (error != nullptr) {
          *error = pack_error.empty() ? std::string("the far keyframe row could not be packed")
                                      : pack_error;
        }
        return false;
      }
      // Reference-sourced current row: written last, so it overrides the measured pose the packer
      // placed there, and it does not touch the keyframe rows.  The row the scheduler executes is the
      // plan's row 0, which is this row, so this is what makes the executed command follow the
      // reference motion instead of asking the robot to hold the pose it already has.
      if (config.current_state_from_reference &&
          !WriteCurrentRowState(*packer, rebase, frame_index, *guidance_reference,
                                *guidance_alignment, &built, &pack_error)) {
        if (error != nullptr) {
          *error = pack_error.empty() ? std::string("the reference current row could not be packed")
                                      : pack_error;
        }
        return false;
      }
    }
    std::string noise_error;
    if (!noise_source->FillInitialNoise(&built.initial_noise, &noise_error)) {
      if (error != nullptr) {
        *error = noise_error.empty() ? std::string("initial request noise could not be drawn")
                                     : noise_error;
      }
      return false;
    }
    // Keep the semantics for the window trace; the request itself moves to the worker.
    last_request_mask = built.clean_mask;
    last_request_noise = built.initial_noise;
    has_last_request_semantics = true;
    *request = built;
    return true;
  }

  bool AcceptBootstrapReceipt(const CommandReceipt& receipt, std::string* error)
  {
    if (receipt.trial_generation != config.trial_generation) {
      if (error != nullptr) *error = "bootstrap receipt trial generation does not match the loaded trial";
      return false;
    }
    if (has_bootstrap_sample_id && receipt.sample_id <= last_bootstrap_sample_id) {
      if (error != nullptr) *error = "bootstrap receipt sample_id must be strictly new";
      return false;
    }
    if (!receipt.segment_id.empty()) {
      if (has_bootstrap_segment && receipt.segment_id != bootstrap_segment_id) {
        if (error != nullptr) *error = "bootstrap receipt segment_id changed without a reset";
        return false;
      }
    } else {
      if (error != nullptr) *error = "bootstrap receipt segment_id must not be empty";
      return false;
    }
    if (config.expected_source_frame >= 0 && receipt.source_frame != config.expected_source_frame) {
      if (error != nullptr) *error = "bootstrap receipt source_frame differs from the expected frame";
      return false;
    }
    const std::int64_t age_us = clock() - receipt.capture_time_us;
    if (age_us > SecondsToMicros(config.max_source_age_seconds)) {
      if (error != nullptr) *error = "bootstrap receipt is older than the configured source-age limit";
      return false;
    }
    if (age_us < -SecondsToMicros(config.max_future_skew_seconds)) {
      if (error != nullptr) *error = "bootstrap receipt capture time is in the future";
      return false;
    }
    if (!IsFinite(receipt.raw_latent)) {
      if (error != nullptr) *error = "bootstrap receipt raw latent is not finite";
      return false;
    }
    if (!IsFinite(receipt.raw_pre_action_state)) {
      if (error != nullptr) *error = "bootstrap receipt pre-action state is not finite";
      return false;
    }
    AcceptedPair pair;
    pair.state = receipt.raw_pre_action_state;
    pair.latent = receipt.raw_latent;
    history.push_back(pair);
    while (history.size() > static_cast<std::size_t>(kBootstrapPairs)) history.pop_front();
    has_bootstrap_sample_id = true;
    last_bootstrap_sample_id = receipt.sample_id;
    has_bootstrap_segment = true;
    bootstrap_segment_id = receipt.segment_id;
    return true;
  }
};

DiffusionOwnerRuntime::DiffusionOwnerRuntime() : impl_(new Impl()) {}

DiffusionOwnerRuntime::~DiffusionOwnerRuntime()
{
  if (!impl_) return;
  Impl& state = *impl_;
  // Non-commanding cleanup on destruction: suppress dispatch, then bounded terminate/kill/reap.
  if (state.initialized && !state.released && !state.shutdown) {
    state.released = true;
    state.cleanup_requested = true;
    state.CloseWorker();
  }
}

DiffusionOwnerRuntime::DiffusionOwnerRuntime(DiffusionOwnerRuntime&&) noexcept = default;

DiffusionOwnerRuntime& DiffusionOwnerRuntime::operator=(DiffusionOwnerRuntime&&) noexcept = default;

bool DiffusionOwnerRuntime::Init(const DiffusionRuntimeConfig& config, PlannerExecutor* executor,
                                 const HybridStatePacker* packer, const DecodeCall& decode,
                                 const MonotonicClockUs& clock, std::string* error)
{
  Impl& state = *impl_;
  if (state.released || state.shutdown) {
    if (error != nullptr) *error = "the diffusion runtime is terminal; create a new runtime";
    return false;
  }
  if (state.initialized && state.lifecycle != DiffusionLifecycle::LOADING) {
    if (error != nullptr) {
      *error = std::string("init is invalid in state ") + DiffusionLifecycleName(state.lifecycle) +
               "; reset or switch policy before a new load";
    }
    return false;
  }
  if (executor == nullptr) {
    if (error != nullptr) *error = "a started planner executor is required";
    return false;
  }
  if (packer == nullptr) {
    if (error != nullptr) *error = "a state packer is required";
    return false;
  }
  if (!decode) {
    if (error != nullptr) *error = "an owner decoder call is required";
    return false;
  }
  if (!clock) {
    if (error != nullptr) *error = "a monotonic clock is required";
    return false;
  }
  if (!TaskIdentityIsUnguided(config.task)) {
    if (error != nullptr) {
      *error = "the D5 runtime supports only unguided continuation; guided task modes are rejected";
    }
    return false;
  }
  if (executor->closed()) {
    if (error != nullptr) *error = "the planner executor is already closed";
    return false;
  }
  if (std::abs(config.control_period_seconds - kControlPeriodSeconds) > 1.0e-12) {
    if (error != nullptr) *error = "control_period_seconds must be the frozen 50 Hz period";
    return false;
  }
  if (config.max_fallback_ticks < 0) {
    if (error != nullptr) *error = "max_fallback_ticks must be a non-negative integer";
    return false;
  }
  if (config.max_source_age_seconds < 0.0 || config.max_future_skew_seconds < 0.0) {
    if (error != nullptr) *error = "source-age and future-skew limits must be non-negative";
    return false;
  }
  if (!SamplerDescriptionIsValid(config, error)) return false;

  state.config = config;
  state.executor = executor;
  state.packer = packer;
  state.decode = decode;
  state.clock = clock;
  state.initialized = true;
  state.released = false;
  state.shutdown = false;
  state.lifecycle = DiffusionLifecycle::LOADING;
  state.history.clear();
  state.next_request_id = 1;
  state.next_plan_id = 1;
  state.next_execution_id = 1;
  state.next_run_id = 1;
  state.generation = config.policy_generation;
  state.has_pending = false;
  state.pending = PlannerRequest{};
  state.ReleaseInFlight();
  state.has_accepted = false;
  state.accepted = AcceptedPlan{};
  state.ClearEngagementRebase();
  state.ClearPlanStates();
  state.phase_tick = 0;
  state.has_phase = false;
  state.ClearPhaseLock();
  state.new_plan_since_consume = false;
  state.has_plan_first_use = false;
  state.plan_first_use_tick = 0;
  state.fallback_warning_emitted = false;
  state.has_last_control_tick = false;
  state.last_control_tick = 0;
  state.ClearPendingExecution();
  state.ClearObservationIdentity();
  state.ClearGuidanceSession();
  state.ClearFault();
  state.rng = RequestNoiseGenerator(config.initial_rng_state);
  state.cleanup_requested = false;
  return true;
}

DiffusionLifecycle DiffusionOwnerRuntime::lifecycle() const
{
  return impl_->lifecycle;
}

bool DiffusionOwnerRuntime::faulted() const
{
  return impl_->faulted;
}

const std::string& DiffusionOwnerRuntime::fault_reason() const
{
  return impl_->fault_reason;
}

bool DiffusionOwnerRuntime::history_ready() const
{
  return impl_->history.size() == static_cast<std::size_t>(kBootstrapPairs);
}

int DiffusionOwnerRuntime::history_size() const
{
  return static_cast<int>(impl_->history.size());
}

int DiffusionOwnerRuntime::absent_history_rows() const
{
  int count = 0;
  for (const Impl::AcceptedPair& pair : impl_->history) {
    if (pair.synthetic) ++count;
  }
  return count;
}

ExecutionId DiffusionOwnerRuntime::pending_execution_id() const
{
  return impl_->pending_execution_id;
}

bool DiffusionOwnerRuntime::cleanup_confirmed() const
{
  return impl_->CleanupConfirmed();
}

bool DiffusionOwnerRuntime::BeginBootstrap(std::string* error)
{
  Impl& state = *impl_;
  if (!state.initialized) {
    if (error != nullptr) *error = "the diffusion runtime is not initialized";
    return false;
  }
  if (state.released || state.shutdown) {
    if (error != nullptr) *error = "the diffusion runtime is released or shut down";
    return false;
  }
  if (state.faulted) {
    if (error != nullptr) *error = "the diffusion runtime is faulted: " + state.fault_reason;
    return false;
  }
  if (state.lifecycle != DiffusionLifecycle::LOADING) {
    if (error != nullptr) {
      *error = std::string("begin_bootstrap is invalid in state ") +
               DiffusionLifecycleName(state.lifecycle);
    }
    return false;
  }
  if (state.executor == nullptr || state.executor->closed()) {
    if (error != nullptr) {
      *error = "the planner executor is closed; a new init/load is required before bootstrap";
    }
    return false;
  }
  state.history.clear();
  if (state.config.zero_fill_history) {
    // Zero-fill start: the past rows of the first window are absent, not measured.  The
    // placeholder state is never read, because the packer writes the raw-zero token for every
    // row this mask marks (see SyntheticRowMask).
    for (int row = 0; row < kBootstrapPairs; ++row) {
      Impl::AcceptedPair absent;
      absent.state = WorldState{};
      absent.latent = RawLatent{};
      absent.synthetic = true;
      state.history.push_back(absent);
    }
  }
  state.has_pending = false;
  state.pending = PlannerRequest{};
  state.has_accepted = false;
  state.accepted = AcceptedPlan{};
  state.ClearEngagementRebase();
  state.ClearPlanStates();
  state.phase_tick = 0;
  state.has_phase = false;
  state.ClearPhaseLock();
  state.new_plan_since_consume = false;
  state.has_plan_first_use = false;
  state.fallback_warning_emitted = false;
  state.has_last_control_tick = false;
  state.ClearPendingExecution();
  state.ClearObservationIdentity();
  state.lifecycle = DiffusionLifecycle::BOOTSTRAPPING;
  return true;
}

bool DiffusionOwnerRuntime::SeedHistory(const WorldStatePrefix& states,
                                        const RawLatentHistory& latents, std::string* error)
{
  Impl& state = *impl_;
  if (!state.initialized || state.released || state.shutdown) {
    if (error != nullptr) *error = "the diffusion runtime is not initialized for a history seed";
    return false;
  }
  if (state.faulted) {
    if (error != nullptr) *error = "the diffusion runtime is faulted: " + state.fault_reason;
    return false;
  }
  if (state.lifecycle != DiffusionLifecycle::BOOTSTRAPPING) {
    if (error != nullptr) {
      *error = std::string("a history seed requires the bootstrapping state, not ") +
               DiffusionLifecycleName(state.lifecycle);
    }
    return false;
  }
  if (!state.history.empty()) {
    if (error != nullptr) {
      *error = "a history seed requires an empty history, so no measured pair is overwritten";
    }
    return false;
  }
  for (int row = 0; row < kBootstrapPairs; ++row) {
    Impl::AcceptedPair pair;
    pair.state = states[static_cast<std::size_t>(row)];
    pair.latent = latents[static_cast<std::size_t>(row)];
    pair.synthetic = false;
    pair.injected = true;
    state.history.push_back(pair);
  }
  if (error != nullptr) error->clear();
  return true;
}

int DiffusionOwnerRuntime::injected_history_rows() const
{
  if (!impl_) return 0;
  int injected = 0;
  for (const Impl::AcceptedPair& pair : impl_->history) {
    if (pair.injected) ++injected;
  }
  return injected;
}

bool DiffusionOwnerRuntime::AcceptBootstrapPair(const CommandReceipt& receipt, std::string* error)
{
  Impl& state = *impl_;
  if (!state.initialized) {
    if (error != nullptr) *error = "the diffusion runtime is not initialized";
    return false;
  }
  if (state.released || state.shutdown) {
    if (error != nullptr) *error = "the diffusion runtime is released or shut down";
    return false;
  }
  if (state.faulted) {
    if (error != nullptr) *error = "the diffusion runtime is faulted: " + state.fault_reason;
    return false;
  }
  if (state.config.zero_fill_history) {
    // Fail closed: a zero-filled history has no reference roll-out, so a reference receipt must
    // never append a row.
    if (error != nullptr) {
      *error = "this runtime zero-fills the absent history rows: no reference pair may be recorded";
    }
    return false;
  }
  if (state.lifecycle != DiffusionLifecycle::BOOTSTRAPPING) {
    if (error != nullptr) {
      *error = std::string("bootstrap pairs are only accepted while bootstrapping (state ") +
               DiffusionLifecycleName(state.lifecycle) + ")";
    }
    return false;
  }
  if (!receipt.accepted) {
    if (error != nullptr) {
      *error = "the reference-VAE action was not accepted by the command path; no history pair "
               "is recorded";
    }
    return false;
  }
  return state.AcceptBootstrapReceipt(receipt, error);
}

bool DiffusionOwnerRuntime::Warmup(const WorldState& current_state, const Conditioning& conditioning,
                                   const ObservationIdentity& observation, WarmupReport* report,
                                   std::string* error)
{
  Impl& state = *impl_;
  if (report == nullptr) {
    if (error != nullptr) *error = "the warmup report target is null";
    return false;
  }
  if (!state.initialized) {
    if (error != nullptr) *error = "the diffusion runtime is not initialized";
    return false;
  }
  if (state.released || state.shutdown) {
    if (error != nullptr) *error = "the diffusion runtime is released or shut down";
    return false;
  }
  if (state.faulted) {
    if (error != nullptr) *error = "the diffusion runtime is faulted: " + state.fault_reason;
    return false;
  }
  if (state.lifecycle != DiffusionLifecycle::BOOTSTRAPPING) {
    if (error != nullptr) {
      *error = std::string("warmup is invalid in state ") +
               DiffusionLifecycleName(state.lifecycle);
    }
    return false;
  }
  // The discarded rehearsal does not judge how old the measurement is.  A stale rehearsal would
  // only waste work; it can never reach a command, because the plan is discarded and the
  // post-warmup boundary rejects any later sample captured before warmup ended.  Structure,
  // identity and frame consistency below stay enforced.
  const InputRejection check =
      state.CheckMeasurement(current_state, conditioning, observation, false, false);
  if (check.rejected) {
    if (error != nullptr) *error = check.detail;
    return false;
  }
  if (state.has_pending_execution) {
    if (error != nullptr) *error = "warmup cannot run while an action awaits a command receipt";
    return false;
  }
  if (state.history.size() != static_cast<std::size_t>(kBootstrapPairs)) {
    if (error != nullptr) {
      *error = "warmup requires eight acknowledged bootstrap pairs; got " +
               std::to_string(state.history.size());
    }
    return false;
  }

  const MonotonicTimeUs started_us = state.clock();
  const MonotonicTimeUs now = started_us;
  state.lifecycle = DiffusionLifecycle::WARMING;
  state.InvalidateScheduler();

  // Owner-decoder warmup on the newest bootstrap latent.  Every output is discarded and no
  // history row is appended.
  const RawLatent seed = state.history.back().latent;
  int decoder_calls = 0;
  for (int call = 0; call < kWarmupDecoderCalls; ++call) {
    Action discarded{};
    std::string decode_error;
    if (!state.decode || !state.decode(seed, conditioning, &discarded, &decode_error) ||
        !IsFinite(discarded)) {
      const std::string detail =
          decode_error.empty() ? std::string("the owner decoder failed during warmup")
                               : ("the owner decoder failed during warmup: " + decode_error);
      state.Fault(DiffusionStatus::DECODE_FAILURE, detail);
      if (error != nullptr) *error = detail;
      return false;
    }
    ++decoder_calls;
  }

  // One bounded planner request on a cloned request-local RNG: production randomness is never
  // consumed by warmup.
  RequestNoiseGenerator warmup_noise(state.rng.state());
  PlannerRequest request;
  HybridRebaseFrame warmup_rebase;
  std::string build_error;
  if (!state.BuildRequest(current_state, conditioning, observation, now, &warmup_noise, &request,
                          &warmup_rebase, &build_error)) {
    const std::string detail = build_error.empty() ? std::string("warmup request failed")
                                                  : ("warmup request failed: " + build_error);
    state.Fault(DiffusionStatus::INVALID_INPUT, detail);
    if (error != nullptr) *error = detail;
    return false;
  }
  state.pending = request;
  state.has_pending = true;
  state.pending_rebase = warmup_rebase;
  state.has_pending_rebase = true;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kWarmupTimeoutMs);
  while (!state.has_accepted && !state.faulted) {
    state.PollInternal(nullptr);
    if (state.has_accepted || state.faulted) break;
    if (std::chrono::steady_clock::now() >= deadline) {
      const std::string detail = "planner warmup timed out after " +
                                 std::to_string(kWarmupTimeoutMs / 1000) + "s";
      state.Fault(DiffusionStatus::PLANNER_FAILURE, detail);
      if (error != nullptr) *error = detail;
      return false;
    }
    SleepMillis(1);
  }
  if (state.faulted) {
    const std::string detail = "planner warmup failed: " + state.fault_reason;
    if (error != nullptr) *error = detail;
    return false;
  }
  if (!state.has_accepted) {
    const std::string detail = "planner warmup returned no accepted plan";
    state.Fault(DiffusionStatus::PLANNER_FAILURE, detail);
    if (error != nullptr) *error = detail;
    return false;
  }
  // Any rejection is fatal here except the age limit: the warmup plan is discarded, so a plan
  // that merely arrived late is not a lane failure.  Every structural, identity and frame check
  // in ValidateAcceptedPlan still fails the rehearsal, and the real command path keeps the age
  // limit unchanged.
  const InputRejection invalid =
      state.ValidateAcceptedPlan(state.clock(), observation.source_frame, false);
  if (invalid.rejected) {
    const std::string detail = "planner warmup returned an invalid plan: " + invalid.detail;
    state.Fault(invalid.status, detail);
    if (error != nullptr) *error = detail;
    return false;
  }

  const MonotonicTimeUs finished_us = state.clock();
  WarmupReport built;
  built.warmup_run_id = state.next_run_id++;
  built.decoder_calls = decoder_calls;
  built.planner_request_id = state.accepted.request_id;
  built.planner_plan_id = state.accepted.plan_id;
  built.elapsed_seconds =
      static_cast<double>(finished_us - started_us) / kMicrosecondsPerSecond;
  *report = built;

  // Discard the warmup plan, then record the fresh post-warmup boundary.
  state.InvalidateScheduler();
  state.pending = PlannerRequest{};
  state.has_pending = false;
  state.ClearPendingExecution();
  state.last_sample_id = observation.sample_id;
  state.has_last_sample_id = true;
  state.has_last_execution_tick = false;
  state.warmup_tick = observation.control_tick;
  state.has_warmup_tick = true;
  state.warmup_end_time_us = finished_us;
  state.has_warmup_end = true;
  state.segment_id = observation.segment_id;
  state.has_segment = true;
  state.source_frame = observation.source_frame;
  state.has_source_frame = true;
  state.activated = false;
  state.lifecycle = DiffusionLifecycle::READY;
  return true;
}

bool DiffusionOwnerRuntime::Standby(std::string* error)
{
  Impl& state = *impl_;
  if (!state.initialized) {
    if (error != nullptr) *error = "the diffusion runtime is not initialized";
    return false;
  }
  if (state.released || state.shutdown) {
    if (error != nullptr) {
      *error = std::string("standby is invalid in state ") + DiffusionLifecycleName(state.lifecycle);
    }
    return false;
  }
  if (state.faulted) {
    if (error != nullptr) *error = "the diffusion runtime is faulted: " + state.fault_reason;
    return false;
  }
  // Standby is a fresh episode, not a continuation.  In-flight planner work remains owned by
  // the worker and is drained as a stale completion after the generation bump; it can never
  // become a plan for the next episode.
  state.history.clear();
  state.has_pending = false;
  state.pending = PlannerRequest{};
  state.InvalidateScheduler();
  state.ClearPendingExecution();
  state.ClearObservationIdentity();
  state.next_request_id = 1;
  state.next_plan_id = 1;
  state.next_execution_id = 1;
  state.next_run_id = 1;
  state.rng = RequestNoiseGenerator(state.config.initial_rng_state);
  // A standby episode keeps no guidance: the reference, its alignment and the clock belong to
  // the engagement that just ended.
  state.ClearGuidanceSession();
  state.lifecycle = DiffusionLifecycle::LOADING;
  state.activated = false;
  state.cleanup_requested = false;
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionOwnerRuntime::SetPolicyGeneration(PolicyGeneration generation, std::string* error)
{
  Impl& state = *impl_;
  if (!state.initialized) {
    if (error != nullptr) *error = "the diffusion runtime is not initialized";
    return false;
  }
  if (state.released || state.shutdown || state.lifecycle != DiffusionLifecycle::LOADING) {
    if (error != nullptr) {
      *error = "policy generation can change only for a loaded standby runtime";
    }
    return false;
  }
  if (generation == 0) {
    if (error != nullptr) *error = "policy generation must be non-zero";
    return false;
  }
  state.config.policy_generation = generation;
  state.generation = generation;
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionOwnerRuntime::RejectPending(const CommandReceipt& receipt, std::string* error)
{
  Impl& state = *impl_;
  if (!state.initialized) {
    if (error != nullptr) *error = "the diffusion runtime is not initialized";
    return false;
  }
  if (state.released || state.shutdown || state.faulted) {
    if (error != nullptr) *error = "the diffusion runtime cannot reject a command in its current state";
    return false;
  }
  if (!state.has_pending_execution) {
    if (error != nullptr) *error = "no dispatched action awaits a command receipt";
    return false;
  }
  const bool matches = receipt.execution_id == state.pending_execution_id &&
                       receipt.policy_generation == state.pending_provenance.policy_generation &&
                       receipt.policy_generation == state.generation &&
                       receipt.trial_generation == state.config.trial_generation &&
                       receipt.sample_id == state.pending_sample_id &&
                       receipt.control_tick == state.pending_control_tick;
  if (!matches) {
    if (error != nullptr) *error = "command rejection does not match the pending execution";
    return false;
  }
  state.ClearPendingExecution();
  // The current plan remains an internal source of future candidates.  The rejected action did
  // not become history, and no command-path failure is inferred from an output-path refusal.
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionOwnerRuntime::worker_closed() const
{
  return impl_->executor == nullptr || impl_->executor->closed();
}

bool DiffusionOwnerRuntime::worker_alive() const
{
  return impl_->executor != nullptr && impl_->executor->worker_alive();
}

bool DiffusionOwnerRuntime::HasPlanHorizon(SourceTick current_tick, SourceTick minimum_ticks) const
{
  const Impl& state = *impl_;
  if (!state.has_accepted || state.faulted || state.released || state.shutdown) return false;
  if (state.accepted.valid_until_tick < current_tick) return false;
  return state.accepted.valid_until_tick - current_tick >= minimum_ticks;
}

bool DiffusionOwnerRuntime::engagement_rebase_frame(HybridRebaseFrame* frame) const
{
  const Impl& state = *impl_;
  if (!state.has_engagement_rebase) return false;
  if (frame != nullptr) *frame = state.engagement_rebase;
  return true;
}

bool DiffusionOwnerRuntime::plan_rebase_frame(HybridRebaseFrame* frame) const
{
  const Impl& state = *impl_;
  if (!state.has_plan_rebase) return false;
  if (frame != nullptr) *frame = state.plan_rebase;
  return true;
}

const std::string& DiffusionOwnerRuntime::window_trace_path() const
{
  return ProcessWindowTraceSink().path;
}

bool DiffusionOwnerRuntime::BeginGuidance(const GuidanceReference* reference,
                                          const GuidanceAlignment* alignment, std::string* error)
{
  Impl& state = *impl_;
  if (!state.initialized) {
    if (error != nullptr) *error = "the diffusion runtime is not initialized";
    return false;
  }
  if (state.released || state.shutdown) {
    if (error != nullptr) *error = "the diffusion runtime is released or shut down";
    return false;
  }
  if (state.faulted) {
    if (error != nullptr) *error = "the diffusion runtime is faulted: " + state.fault_reason;
    return false;
  }
  if (reference == nullptr || alignment == nullptr) {
    if (error != nullptr) *error = "the guidance engagement needs an owned reference and alignment";
    return false;
  }
  // One engagement mode at a time: a request carries one overlay, so a keyframe engagement cannot
  // be installed over a root-velocity one.
  if (state.velocity_guidance_active) {
    if (error != nullptr) *error = "a root-velocity guidance engagement is already installed";
    return false;
  }
  if (!reference->valid || !alignment->valid) {
    if (error != nullptr) *error = "the guidance reference or alignment is not loaded";
    return false;
  }
  if (reference->frames.size() < static_cast<std::size_t>(kGuidanceReferenceMinFrames)) {
    if (error != nullptr) *error = "the guidance reference is shorter than the frozen minimum";
    return false;
  }
  if (reference->body_names.size() != static_cast<std::size_t>(kBodyCount)) {
    if (error != nullptr) *error = "the guidance reference body list is not the frozen 20 bodies";
    return false;
  }
  if (!state.config.zero_fill_history && !state.config.history_injection) {
    if (error != nullptr) {
      *error = "a guided engagement requires a history that exists before the first plan: the "
               "zero-filled start or an injected reference history";
    }
    return false;
  }
  // The engagement must own the first planner request of the episode.  After warmup or any
  // preparation request the conditioning is already fixed, so a later install is refused rather
  // than silently applied to only part of the episode.
  if (state.lifecycle != DiffusionLifecycle::LOADING &&
      state.lifecycle != DiffusionLifecycle::BOOTSTRAPPING) {
    if (error != nullptr) {
      *error = std::string("the guidance engagement must be installed before warmup (state ") +
               DiffusionLifecycleName(state.lifecycle) + ")";
    }
    return false;
  }
  // A new engagement owns the scheduler: every plan, pending request and receipt from the
  // previous engagement is dropped, and the generation moves on.
  state.InvalidateScheduler();
  state.ClearPendingExecution();
  state.ClearGuidanceSession();
  state.guidance_active = true;
  state.guidance_reference = reference;
  state.guidance_alignment = alignment;
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionOwnerRuntime::EndGuidance(std::string* error)
{
  Impl& state = *impl_;
  // Clearing is idempotent and always allowed: a teardown must never be blocked by guidance
  // bookkeeping.  The plans and pending work of the engagement are dropped with it, so a late
  // result or a stale receipt can never become a command of the next episode.
  state.InvalidateScheduler();
  state.ClearPendingExecution();
  state.ClearGuidanceSession();
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionOwnerRuntime::guidance_active() const
{
  return impl_->guidance_active;
}

bool DiffusionOwnerRuntime::BeginVelocityGuidance(VelocityGuidanceDirection direction,
                                                  std::string* error)
{
  Impl& state = *impl_;
  if (!state.initialized) {
    if (error != nullptr) *error = "the diffusion runtime is not initialized";
    return false;
  }
  if (state.released || state.shutdown) {
    if (error != nullptr) *error = "the diffusion runtime is released or shut down";
    return false;
  }
  if (state.faulted) {
    if (error != nullptr) *error = "the diffusion runtime is faulted: " + state.fault_reason;
    return false;
  }
  double unit[2];
  if (!VelocityGuidanceDirectionUnitVector(direction, unit)) {
    if (error != nullptr) *error = "the velocity guidance direction is not a known direction";
    return false;
  }
  if (!VelocityGuidanceConfigIsValid(state.config, error)) return false;
  // The engagement mode is one of three, never two at once.
  if (state.guidance_active) {
    if (error != nullptr) *error = "a keyframe guidance engagement is already installed";
    return false;
  }
  // As with the keyframe engagement, the mode must own the first planner request of the episode:
  // after warmup or any preparation request the conditioning is already fixed.
  if (state.lifecycle != DiffusionLifecycle::LOADING &&
      state.lifecycle != DiffusionLifecycle::BOOTSTRAPPING) {
    if (error != nullptr) {
      *error = std::string("the velocity guidance engagement must be installed before warmup (state ") +
               DiffusionLifecycleName(state.lifecycle) + ")";
    }
    return false;
  }
  // A new engagement owns the scheduler: every plan, pending request and receipt from the previous
  // engagement is dropped, the generation moves on, and the frame latch starts empty again.
  state.InvalidateScheduler();
  state.ClearPendingExecution();
  state.ClearGuidanceSession();
  state.velocity_guidance_active = true;
  state.velocity_guidance_direction = direction;
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionOwnerRuntime::SetVelocityGuidanceDirection(VelocityGuidanceDirection direction,
                                                         std::string* error)
{
  Impl& state = *impl_;
  if (!state.velocity_guidance_active) {
    if (error != nullptr) *error = "no root-velocity guidance engagement is installed";
    return false;
  }
  double unit[2];
  if (!VelocityGuidanceDirectionUnitVector(direction, unit)) {
    if (error != nullptr) *error = "the velocity guidance direction is not a known direction";
    return false;
  }
  // Only the goal moves: the latched frame stays what the engagement's first request captured, so
  // the next request's `goal_ch` follows the new direction inside that same frame.
  state.velocity_guidance_direction = direction;
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionOwnerRuntime::EndVelocityGuidance(std::string* error)
{
  Impl& state = *impl_;
  // Idempotent and always allowed, exactly like `EndGuidance`: a teardown must never be blocked by
  // engagement bookkeeping.
  state.InvalidateScheduler();
  state.ClearPendingExecution();
  state.ClearGuidanceSession();
  if (error != nullptr) error->clear();
  return true;
}

bool DiffusionOwnerRuntime::velocity_guidance_active() const
{
  return impl_->velocity_guidance_active;
}

DiffusionOwnerRuntime::VelocityEvidence DiffusionOwnerRuntime::velocity_guidance_evidence() const
{
  const Impl& state = *impl_;
  VelocityEvidence evidence;
  evidence.latched = state.has_velocity_yaw0;
  evidence.yaw0 = state.velocity_yaw0;
  evidence.goal_valid = state.has_velocity_goal_world;
  evidence.goal_world_xy = state.velocity_goal_world_xy;
  evidence.plans = state.velocity_plans;
  evidence.gradient_norm_last = state.velocity_grad_norm_last;
  evidence.gradient_norm_max = state.velocity_grad_norm_max;
  evidence.plan_mean_ch = state.velocity_plan_mean_ch;
  return evidence;
}

bool DiffusionOwnerRuntime::guidance_clock_started() const
{
  return impl_->guidance_clock_started;
}

SourceTick DiffusionOwnerRuntime::guidance_clock_origin() const
{
  return impl_->guidance_clock_origin;
}

int DiffusionOwnerRuntime::guidance_frame_index(SourceTick source_tick) const
{
  return impl_->GuidanceFrameIndex(source_tick);
}

bool DiffusionOwnerRuntime::guidance_endpoint_reached() const
{
  return impl_->guidance_endpoint_reached;
}

int DiffusionOwnerRuntime::guidance_reference_frames() const
{
  if (!impl_->guidance_active || impl_->guidance_reference == nullptr) return 0;
  return static_cast<int>(impl_->guidance_reference->frames.size());
}

DiffusionStepResult DiffusionOwnerRuntime::PrepareStep(const WorldState& current_state,
                                                       const Conditioning& conditioning,
                                                       const ObservationIdentity& observation)
{
  Impl& state = *impl_;
  DiffusionStepResult result;
  result.control_tick = observation.control_tick;
  result.sample_id = observation.sample_id;
  if (state.lifecycle != DiffusionLifecycle::READY || state.activated) {
    result.status = DiffusionStatus::INVALID_INPUT;
    result.detail = "planner preview requires READY and inactive runtime";
    return result;
  }
  // Reuse the production Step path.  The temporary ACTIVE state enables scheduler admission and
  // decoding, then returns to READY unless Step latched a fault.  No action is published here;
  // the runner still waits for the manager's ownership commit and command receipt.
  state.lifecycle = DiffusionLifecycle::ACTIVE;
  state.activated = true;
  result = Step(current_state, conditioning, observation);
  if (!state.faulted && state.lifecycle == DiffusionLifecycle::ACTIVE) {
    state.lifecycle = DiffusionLifecycle::READY;
    state.activated = false;
  }
  return result;
}

bool DiffusionOwnerRuntime::Activate(std::string* error)
{
  Impl& state = *impl_;
  if (!state.initialized) {
    if (error != nullptr) *error = "the diffusion runtime is not initialized";
    return false;
  }
  if (state.released || state.shutdown) {
    if (error != nullptr) *error = "the diffusion runtime is released or shut down";
    return false;
  }
  if (state.faulted) {
    if (error != nullptr) *error = "the diffusion runtime is faulted: " + state.fault_reason;
    return false;
  }
  if (state.lifecycle != DiffusionLifecycle::READY) {
    if (error != nullptr) {
      *error = std::string("activate is invalid in state ") +
               DiffusionLifecycleName(state.lifecycle);
    }
    return false;
  }
  state.activated = true;
  state.lifecycle = DiffusionLifecycle::ACTIVE;
  return true;
}

DiffusionStepResult DiffusionOwnerRuntime::Step(const WorldState& current_state,
                                                const Conditioning& conditioning,
                                                const ObservationIdentity& observation)
{
  Impl& state = *impl_;
  DiffusionStepResult result;
  result.control_tick = observation.control_tick;
  result.sample_id = observation.sample_id;
  if (!state.initialized) {
    result.status = DiffusionStatus::INVALID_INPUT;
    result.detail = "the diffusion runtime is not initialized";
    return result;
  }
  if (state.released) {
    result.status = DiffusionStatus::RELEASED;
    result.detail = "the diffusion runtime is released";
    return result;
  }
  if (state.shutdown) {
    result.status = DiffusionStatus::SHUTDOWN;
    result.detail = "the diffusion runtime is shut down";
    return result;
  }
  if (state.faulted) {
    result.status = state.fault_status;
    result.detail = state.fault_reason;
    return result;
  }
  const InputRejection check = state.CheckMeasurement(current_state, conditioning, observation, true);
  if (check.rejected) {
    result.status = check.status;
    result.detail = check.detail;
    return result;
  }
  if (state.lifecycle == DiffusionLifecycle::LOADING ||
      state.lifecycle == DiffusionLifecycle::BOOTSTRAPPING) {
    result.status = DiffusionStatus::BOOTSTRAP_REQUIRED;
    result.detail = "eight measured bootstrap pairs are required; got " +
                    std::to_string(state.history.size());
    return result;
  }
  if (state.lifecycle == DiffusionLifecycle::WARMING) {
    result.status = DiffusionStatus::INVALID_INPUT;
    result.detail = "the diffusion runtime is warming up";
    return result;
  }
  if (state.lifecycle == DiffusionLifecycle::READY || !state.activated) {
    result.status = DiffusionStatus::INVALID_INPUT;
    result.detail = "explicit activation is required before step";
    return result;
  }
  state.ConsumeObservationIdentity(observation);
  if (state.has_pending_execution) {
    result.status = DiffusionStatus::AWAITING_EXECUTION_ACK;
    result.detail = "previous action is awaiting a command receipt";
    return result;
  }
  if (state.history.size() != static_cast<std::size_t>(kBootstrapPairs)) {
    result.status = DiffusionStatus::BOOTSTRAP_REQUIRED;
    result.detail = "eight measured bootstrap pairs are required; got " +
                    std::to_string(state.history.size());
    return result;
  }

  const auto step_begin = std::chrono::steady_clock::now();
  state.timing_owned_steps += 1;
  std::uint64_t build_us = 0;
  std::uint64_t consume_us = 0;
  std::uint64_t decode_us = 0;
  // Reports every exit of this step, not only the ones that reach the end.  The first instrumented
  // run showed a 229 ms owned frame that printed nothing at all, so the cost sat on a path that
  // returned early: an early return is a step with no action, which is exactly what the safety
  // supervisor latches on.  Declared after `result` so it destroys first and can name the status.
  struct StepReport
  {
    const std::chrono::steady_clock::time_point begin;
    Impl& state;
    const DiffusionStepResult& result;
    const std::uint64_t& build_us;
    const std::uint64_t& consume_us;
    const std::uint64_t& decode_us;
    ~StepReport()
    {
      const std::uint64_t total_us = D5ElapsedUs(begin);
      if (total_us < 30000 && state.timing_owned_steps > 10) return;
      std::fprintf(stderr,
                   "[d5step] tick=%llu n=%llu total_ms=%.1f build_ms=%.1f consume_ms=%.1f "
                   "submit_ms=%.1f poll_ms=%.1f select_ms=%.1f decode_ms=%.1f status=%s detail=%.70s\n",
                   static_cast<unsigned long long>(result.control_tick),
                   static_cast<unsigned long long>(state.timing_owned_steps), total_us / 1000.0,
                   build_us / 1000.0, consume_us / 1000.0, state.timing_submit_us / 1000.0,
                   state.timing_poll_us / 1000.0, state.timing_select_us / 1000.0,
                   decode_us / 1000.0, DiffusionStatusName(result.status), result.detail.c_str());
    }
  } step_report{step_begin, state, result, build_us, consume_us, decode_us};
  const MonotonicTimeUs now = state.clock();
  // This cycle's chaining diagnostics: reset here so an endpoint cycle that builds no request
  // does not report the previous build's facts.
  state.last_request_chained = false;
  state.last_request_chain_row = -1;
  // Per-cycle window trace: one fixed-size binary record per owned cycle while `X2_DEBUG` is set.
  // The guard's destructor runs on every exit of this step, so an early return such as
  // WAITING_FOR_PLAN still writes a full-size record with `step_status` set and the float fields
  // left at zero.  The decoder fields are filled only when a decode call succeeded.
  WindowTraceFacts window_trace_facts;
  struct WindowTraceGuard
  {
    Impl& state;
    const DiffusionStepResult& result;
    const WindowTraceFacts& facts;
    ~WindowTraceGuard() { state.WriteWindowTrace(result, facts); }
  } window_trace_guard{state, result, window_trace_facts};
  if (state.GuidanceEndpoint(state.ReferenceTick(observation.control_tick))) {
    // Endpoint: the near keyframe f+16 is already out of range.  New planning stops here and
    // the already-accepted guided plan stays the only candidate until standing takes ownership;
    // not building a request is what keeps the fallback valid, and it adds no worker wait.
    state.guidance_endpoint_reached = true;
    state.has_pending = false;  // Do not submit a request queued before the endpoint latch.
  } else {
    PlannerRequest request;
    HybridRebaseFrame rebase;
    std::string build_error;
    const auto build_begin = std::chrono::steady_clock::now();
    const bool built = state.BuildRequest(current_state, conditioning, observation, now, &state.rng,
                                          &request, &rebase, &build_error);
    build_us = D5ElapsedUs(build_begin);
    if (!built) {
      result.status = DiffusionStatus::INVALID_INPUT;
      result.detail = build_error.empty() ? std::string("the planner request could not be built")
                                          : build_error;
      return result;
    }
    // Latest-request-wins: the new request replaces any unsubmitted pending request, and a newer
    // pending request never invalidates the request that is already in flight.
    state.pending = request;
    state.has_pending = true;
    state.pending_rebase = rebase;
    state.has_pending_rebase = true;
  }

  const auto consume_begin = std::chrono::steady_clock::now();
  const ConsumeResult consumed = state.Consume(observation.control_tick, current_state);
  consume_us = D5ElapsedUs(consume_begin);
  if (state.has_accepted) {
    const InputRejection invalid =
        state.ValidateAcceptedPlan(now, observation.source_frame);
    if (invalid.rejected) {
      state.InvalidateScheduler();
      if (invalid.status == DiffusionStatus::INVALID_PLAN) {
        state.Fault(DiffusionStatus::INVALID_PLAN, invalid.detail);
      }
      result.status = invalid.status;
      result.detail = invalid.detail;
      return result;
    }
  }
  if (consumed.status != DiffusionStatus::ACTION) {
    result.status = consumed.status;
    result.detail = consumed.detail.empty() ? std::string(DiffusionStatusName(consumed.status))
                                            : consumed.detail;
    return result;
  }
  if (!state.has_accepted || consumed.row < 0 || consumed.row >= kPlanRows) {
    state.InvalidateScheduler();
    state.Fault(DiffusionStatus::INVALID_PLAN,
                "the scheduler selected an action without an accepted latent plan");
    result.status = DiffusionStatus::INVALID_PLAN;
    result.detail = state.fault_reason;
    return result;
  }
  // The scheduler chose a row, so the trace records it even if the decode below fails.
  window_trace_facts.chosen_row = static_cast<std::int32_t>(consumed.row);
  window_trace_facts.selected_window_row =
      static_cast<std::int32_t>(consumed.row + kCurrentRow);

  // Decode-only look-ahead (`decode_extra_lead_rows`).  Only the latent the decoder is handed
  // moves: the pose selection, the phase bookkeeping and every field that names the scheduled row
  // keep `consumed.row`.  The row is clamped to the plan horizon, so a large lead still names a
  // latent this plan holds.
  const int decode_row =
      std::min(consumed.row + state.config.decode_extra_lead_rows, kPlanRows - 1);

  const RawLatent selected =
      state.accepted.raw_latents[static_cast<std::size_t>(decode_row)];
  Action action{};
  std::string decode_error;
  const auto decode_begin = std::chrono::steady_clock::now();
  const bool decoded =
      state.decode && state.decode(selected, conditioning, &action, &decode_error);
  decode_us = D5ElapsedUs(decode_begin);
  if (!decoded || !IsFinite(action)) {
    state.InvalidateScheduler();
    state.Fault(DiffusionStatus::DECODE_FAILURE,
                decode_error.empty() ? std::string("the owner decoder returned a non-finite action")
                                     : ("the owner decoder failed: " + decode_error));
    result.status = DiffusionStatus::DECODE_FAILURE;
    result.detail = state.fault_reason;
    return result;
  }
  // The decoder contract is (latent -> action): record exactly the two inputs it was handed and
  // exactly the action it returned, before any downstream scaling or clamping.
  window_trace_facts.have_decoder = true;
  window_trace_facts.decoder_latent = selected;
  window_trace_facts.decoder_conditioning = conditioning;
  window_trace_facts.decoder_action = action;

  state.has_pending_execution = true;
  state.pending_execution_id = state.next_execution_id++;
  state.pending_state = current_state;
  state.pending_latent = selected;
  state.pending_sample_id = observation.sample_id;
  state.pending_control_tick = observation.control_tick;
  state.pending_capture_time_us = observation.capture_time_us;
  state.pending_source_frame = observation.source_frame;
  state.pending_segment_id = observation.segment_id;
  state.pending_provenance = state.BuildProvenance(observation.control_tick);

  result.status = DiffusionStatus::ACTION;
  result.action = action;
  // One record per executed cycle for the first `cycle_trace_records` executions, gated on X2_DEBUG.
  // The decoder's contract is (latent -> action), so this records the latent it was handed, the whole
  // denoised plan that latent came from, the row the scheduler chose on that plan, and the action
  // that came out.  A static action while the plan's latents move names the bottleneck; so does a
  // moving action that the command path never accepts.  The frame fields name the row's place in the
  // guidance clip: `plan_frame0` is the clip frame of the plan's own row 0 and `chosen_clip_frame` is
  // the clip frame of the row the scheduler chose, which is the frame the command was asked for.
  if (CycleTraceEnabled()) {
    static int traced = 0;
    if (traced < state.config.cycle_trace_records) {
      ++traced;
      const int plan_frame0 = state.GuidanceFrameIndex(state.accepted.source_tick);
      std::ofstream trace("logs/hardware_runs/d5-cycle-trace.jsonl", std::ios::app);
      if (trace) {
        trace << "{\"cycle\":" << traced << ",\"control_tick\":" << observation.control_tick
              << ",\"plan_source_tick\":" << state.accepted.source_tick
              << ",\"chosen_row\":" << consumed.row
              << ",\"plan_rows\":" << state.accepted.raw_latents.size()
              << ",\"reference_frame_base\":" << state.config.reference_frame_base
              << ",\"plan_frame0\":" << plan_frame0
              << ",\"chained\":" << (state.last_request_chained ? "true" : "false")
              << ",\"chain_row\":" << state.last_request_chain_row
              << ",\"clamp_ratio\":" << state.config.clamp_ratio
              << ",\"plan_frame_origin\":\""
              << (state.config.plan_frame_frozen ? "frozen" : "per_plan") << "\""
              << ",\"chosen_clip_frame\":" << (plan_frame0 + consumed.row) << ",\"action\":[";
        for (int i = 0; i < kActionDim; ++i) {
          if (i != 0) trace << ',';
          trace << action[static_cast<std::size_t>(i)];
        }
        trace << "],\"chosen_latent\":[";
        for (int i = 0; i < kLatentDim; ++i) {
          if (i != 0) trace << ',';
          trace << state.accepted.raw_latents[static_cast<std::size_t>(decode_row)]
                                [static_cast<std::size_t>(i)];
        }
        trace << "],\"conditioning\":[";
        for (int i = 0; i < kConditioningDim; ++i) {
          if (i != 0) trace << ',';
          trace << conditioning[static_cast<std::size_t>(i)];
        }
        trace << "],\"plan_latents\":[";
        for (std::size_t row = 0; row < state.accepted.raw_latents.size(); ++row) {
          if (row != 0) trace << ',';
          trace << '[';
          for (int i = 0; i < kLatentDim; ++i) {
            if (i != 0) trace << ',';
            trace << state.accepted.raw_latents[row][static_cast<std::size_t>(i)];
          }
          trace << ']';
        }
        trace << "]}\n";
      }
    }
  }
  result.raw_latent = selected;
  result.execution_id = state.pending_execution_id;
  result.provenance = state.pending_provenance;
  result.phase_tick = state.phase_tick;
  result.phase_forced_advances = state.phase_forced_advances;
  if (state.guidance_active && state.guidance_clock_started) {
    const SourceTick played = state.ReferenceTick(observation.control_tick);
    result.reference_frame = played > state.guidance_clock_origin
                                 ? played - state.guidance_clock_origin
                                 : 0;
    result.control_frame = observation.control_tick > state.guidance_clock_origin
                               ? observation.control_tick - state.guidance_clock_origin
                               : 0;
  }
  result.selected_row = consumed.row;
  result.decode_row = decode_row;
  result.search_start_frame = state.has_phase_trace ? state.last_phase_trace.start : -1;
  result.selected_error = state.last_phase_error;
  // `start >= 0` means the pose walk actually ran: on a fallback tick the trace is empty and a
  // lead would be meaningless.
  if (state.has_phase_trace && state.last_phase_trace.start >= 0) {
    const SourceTick matched = state.last_phase_trace.matched_frame;
    result.phase_lead = state.phase_tick >= matched
                            ? static_cast<int>(state.phase_tick - matched)
                            : -static_cast<int>(matched - state.phase_tick);
    result.measured_frame = matched >= state.guidance_clock_origin
                                ? static_cast<int>(matched - state.guidance_clock_origin)
                                : 0;
    result.matched_error = state.last_phase_trace.matched_error;
  }
  result.open_loop_error = state.last_open_loop_error;
  if (state.has_phase_trace) {
    result.row_errors = state.last_phase_trace.curve;
    for (int i = 0; i < 3; ++i) {
      result.selected_components[i] = state.last_phase_trace.selected_components[i];
      result.next_components[i] = state.last_phase_trace.next_components[i];
    }
  }
  if (consumed.warning) {
    result.detail = "fallback warning: plan " + std::to_string(state.accepted.plan_id) +
                    " has been used for " + std::to_string(consumed.fallback_ticks) +
                    " fallback ticks; threshold " + std::to_string(state.config.max_fallback_ticks) +
                    " reached; continuing until trajectory end";
  } else {
    result.detail = "raw latent decoded at the execution tick";
  }
  return result;
}

bool DiffusionOwnerRuntime::Acknowledge(const CommandReceipt& receipt, std::string* error)
{
  Impl& state = *impl_;
  if (!state.initialized) {
    if (error != nullptr) *error = "the diffusion runtime is not initialized";
    return false;
  }
  if (state.released || state.shutdown) {
    if (error != nullptr) *error = "the diffusion runtime is released or shut down";
    return false;
  }
  if (state.faulted) {
    if (error != nullptr) *error = "the diffusion runtime is faulted: " + state.fault_reason;
    return false;
  }
  if (!state.has_pending_execution) {
    if (error != nullptr) {
      *error = "no dispatched action awaits a command receipt (stale or duplicate receipt)";
    }
    return false;
  }
  const bool matches = receipt.execution_id == state.pending_execution_id &&
                       receipt.policy_generation == state.pending_provenance.policy_generation &&
                       receipt.policy_generation == state.generation &&
                       receipt.trial_generation == state.config.trial_generation &&
                       receipt.sample_id == state.pending_sample_id &&
                       receipt.control_tick == state.pending_control_tick;
  if (!matches) {
    if (error != nullptr) {
      *error = "command receipt does not match the pending execution id/generation/sample";
    }
    return false;
  }
  // Append the pair the owner retained for this execution id: the 50 Hz pre-action measured
  // state paired with the raw latent that was decoded on it.
  const WorldState executed_state = state.pending_state;
  const RawLatent executed_latent = state.pending_latent;
  const SourceTick executed_control_tick = state.pending_control_tick;
  state.ClearPendingExecution();
  if (!receipt.accepted) {
    state.Fault(DiffusionStatus::INVALID_INPUT,
                receipt.detail.empty()
                    ? std::string("the command path rejected the dispatched action")
                    : ("the command path rejected the dispatched action: " + receipt.detail));
    if (error != nullptr) *error = state.fault_reason;
    return false;
  }
  // The manager accepted the first guided action: its own control tick is the reference-clock
  // origin t0, and every later request uses f = source_tick - t0.  A rejected action never
  // starts the clock.
  if (state.guidance_active && !state.guidance_clock_started) {
    state.guidance_clock_started = true;
    state.guidance_clock_origin = executed_control_tick;
  }
  Impl::AcceptedPair pair;
  pair.state = executed_state;
  pair.latent = executed_latent;
  state.history.push_back(pair);
  while (state.history.size() > static_cast<std::size_t>(kBootstrapPairs)) {
    state.history.pop_front();
  }
  return true;
}

bool DiffusionOwnerRuntime::Reset(std::string* error)
{
  Impl& state = *impl_;
  if (state.released || state.shutdown) {
    if (error != nullptr) {
      *error = std::string("reset is invalid in state ") + DiffusionLifecycleName(state.lifecycle);
    }
    return false;
  }
  // Suppress dispatch and invalidate local work first; the exact owned worker is then closed.
  state.history.clear();
  state.has_pending = false;
  state.pending = PlannerRequest{};
  state.InvalidateScheduler();
  state.ClearPendingExecution();
  state.ClearObservationIdentity();
  state.ClearGuidanceSession();
  state.lifecycle = DiffusionLifecycle::LOADING;
  state.ClearFault();
  state.cleanup_requested = true;
  const bool confirmed = state.CloseWorker();
  if (!confirmed) {
    state.faulted = true;
    state.fault_status = DiffusionStatus::INVALID_INPUT;
    state.fault_reason = state.cleanup_error.empty()
                             ? std::string("worker cleanup is not confirmed after reset")
                             : ("worker cleanup is not confirmed after reset: " + state.cleanup_error);
    state.lifecycle = DiffusionLifecycle::FAULT;
    if (error != nullptr) *error = state.fault_reason;
    return false;
  }
  // The old runtime is closed; a later explicit Init/load must bootstrap again.
  state.initialized = true;
  return true;
}

bool DiffusionOwnerRuntime::SwitchPolicy(const std::string& policy_id, std::string* error)
{
  Impl& state = *impl_;
  if (state.released || state.shutdown) {
    if (error != nullptr) {
      *error = std::string("switch_policy is invalid in state ") +
               DiffusionLifecycleName(state.lifecycle);
    }
    return false;
  }
  if (policy_id.empty()) {
    if (error != nullptr) *error = "policy_id must be a non-empty string";
    return false;
  }
  state.history.clear();
  state.has_pending = false;
  state.pending = PlannerRequest{};
  state.InvalidateScheduler();
  state.ClearPendingExecution();
  state.ClearObservationIdentity();
  state.ClearGuidanceSession();
  state.lifecycle = DiffusionLifecycle::LOADING;
  state.ClearFault();
  state.cleanup_requested = true;
  const bool confirmed = state.CloseWorker();
  if (!confirmed) {
    state.faulted = true;
    state.fault_status = DiffusionStatus::INVALID_INPUT;
    state.fault_reason =
        state.cleanup_error.empty()
            ? std::string("worker cleanup is not confirmed after policy switch")
            : ("worker cleanup is not confirmed after policy switch: " + state.cleanup_error);
    state.lifecycle = DiffusionLifecycle::FAULT;
    if (error != nullptr) *error = state.fault_reason;
    return false;
  }
  state.initialized = true;
  return true;
}

bool DiffusionOwnerRuntime::Release(std::string* error)
{
  Impl& state = *impl_;
  if (state.released) {
    if (!state.CleanupConfirmed() && error != nullptr) *error = state.fault_reason;
    return state.CleanupConfirmed();
  }
  state.released = true;
  state.activated = false;
  state.history.clear();
  state.has_pending = false;
  state.pending = PlannerRequest{};
  state.InvalidateScheduler();
  state.ClearPendingExecution();
  state.ClearObservationIdentity();
  state.ClearGuidanceSession();
  state.lifecycle = DiffusionLifecycle::RELEASED;
  state.cleanup_requested = true;
  state.CloseWorker();
  if (!state.CleanupConfirmed()) {
    // Dispatch is suppressed either way, but the exact exit+reap could not be confirmed: report
    // the real cleanup outcome and latch the failure without leaving the terminal lifecycle.
    state.faulted = true;
    state.fault_status = DiffusionStatus::INVALID_INPUT;
    state.fault_reason = state.cleanup_error.empty()
                             ? std::string("worker cleanup is not confirmed after release")
                             : ("worker cleanup is not confirmed after release: " + state.cleanup_error);
    if (error != nullptr) *error = state.fault_reason;
    return false;
  }
  return true;
}

bool DiffusionOwnerRuntime::Shutdown(std::string* error)
{
  Impl& state = *impl_;
  if (state.shutdown) {
    if (!state.CleanupConfirmed() && error != nullptr) *error = state.fault_reason;
    return state.CleanupConfirmed();
  }
  state.shutdown = true;
  state.activated = false;
  state.history.clear();
  state.has_pending = false;
  state.pending = PlannerRequest{};
  state.InvalidateScheduler();
  state.ClearPendingExecution();
  state.ClearObservationIdentity();
  state.ClearGuidanceSession();
  state.lifecycle = DiffusionLifecycle::SHUTDOWN;
  state.cleanup_requested = true;
  state.CloseWorker();
  if (!state.CleanupConfirmed()) {
    state.faulted = true;
    state.fault_status = DiffusionStatus::INVALID_INPUT;
    state.fault_reason = state.cleanup_error.empty()
                             ? std::string("worker cleanup is not confirmed after shutdown")
                             : ("worker cleanup is not confirmed after shutdown: " + state.cleanup_error);
    if (error != nullptr) *error = state.fault_reason;
    return false;
  }
  return true;
}

bool DiffusionOwnerRuntime::Poll(std::vector<PlannerResult>* results, std::string* error)
{
  if (results == nullptr) {
    if (error != nullptr) *error = "the planner result vector is null";
    return false;
  }
  Impl& state = *impl_;
  results->clear();
  if (!state.initialized) {
    if (error != nullptr) *error = "the diffusion runtime is not initialized";
    return false;
  }
  if (state.released || state.shutdown) return true;
  if (state.faulted) {
    if (error != nullptr) *error = state.fault_reason;
    return false;
  }
  state.PollInternal(results);
  if (state.faulted) {
    if (error != nullptr) *error = state.fault_reason;
    return false;
  }
  return true;
}

}  // namespace x2::d5
