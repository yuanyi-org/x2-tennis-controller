#pragma once

// D5 command lane: it connects the verified D5 closure to the EXISTING command conversion /
// gains / safety shell and owns the persistent planner worker.
//
// The measured world state has exactly two declared sources, and a launch selects one of them
// before any policy is prepared:
//   SIMULATION  the coherent read-only shim packet (`DiffusionLaneConfig::snapshot`);
//   HARDWARE    `DiffusionLaneConfig::hardware_state_reader`, the runtime's complete measured
//               world state assembled from the estimator topic, the pelvis IMU and the measured
//               hinges.  The lane never assembles or estimates it, and it never falls back from
//               one source to the other.
//
// Layout of one D5 run:
//   BOOTSTRAPPING (a+7)  the frozen reference motion drives the command path.  The 68-dim
//                        reference window and the 99-dim measured conditioning come from the
//                        one existing VAE request builder, so there is exactly one spelling of
//                        each measured vector.  The bootstrap encoder turns the reference into
//                        a raw latent, the deployment decoder turns latent + conditioning into
//                        the 31-dim action, and the command path commits it.  Only a receipt
//                        from an actual command commit records a pair (8 required).
//   WARMING/READY (a+8)  owner warmup: three discarded owner decodes on the newest bootstrap
//                        latent plus one bounded planner request on a cloned RNG.  These
//                        publish nothing.
//   ACTIVE               the owner runs the planner; every further 50 Hz step decodes the
//                        CURRENT row with fresh measured conditioning.  The reference encoder
//                        is no longer used.
//
// Keyframe guidance (a+8) overlays the same layout: `ConfigureGuidance` selects one loaded
// reference and its fixed alignment, `BeginGuidedBootstrap` installs it before warmup, and
// every request then carries the reference keyframes.  The unguided entry refuses a lane that
// still carries a selection, so `a+7` can never inherit guided conditioning.
//
// This class is ROS-free on purpose: measured HAL data arrives as a VaeSensorSnapshot and
// measured world state arrives through the configured state source (the shim snapshot for a
// simulation launch, the runtime's measured-state reader for a hardware launch).  It never reads
// the legacy ~20 Hz harness state file and never estimates state.
//
// Every method is called from one thread at a time except where noted; the lane serializes
// its own decoder use so the 50 Hz owner call and the 50 Hz reference command cannot run the
// same ONNX session concurrently.
//
// The class is defined by two translation units: src/diffusion_controller_lane.cc owns
// configuration, preload, start, the measured-state reads, warmup and the whole active control
// path, and src/diffusion_controller_lane_reference.cc owns the two bootstrap entries, the
// injected reference history and the receipt drain.  The private `Impl` layout is all that both
// units need, so it lives in detail/diffusion_controller_lane_internal.h; the class declaration
// and the member set stay here.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_bundle.h"
#include "x2_rl_deploy_controller/diffusion_guidance.h"
#include "x2_rl_deploy_controller/diffusion_runtime.h"
#include "x2_rl_deploy_controller/diffusion_sim_provider.h"
#include "x2_rl_deploy_controller/vae_tracking_adapter.h"

/// Factual predicate declared in this D5 seam because the ROS-free integration test target links
/// this translation unit (not main.cc).  `PreparedLaunch` is defined in policy_loader.h.  It only
/// reports that the prepared launch selects a D5 plan bundle (either diffusion_tracking or
/// flow_tracking); whether that selection
/// is admissible is decided by the shared measured-state rules in runtime_policy_logic.h (see
/// main.cc's launch-mode gate), which are applied BEFORE rclcpp::init.
struct PreparedLaunch;
bool PreparedLaunchSelectsDiffusion(const PreparedLaunch *prepared);

/// One complete measured world state read for the HARDWARE state source.  The runtime owns this
/// callback because it owns the estimator subscription and the HAL sensor snapshot the assembly
/// needs; the lane only consumes the result.  Returning false with an empty error means "no new
/// coherent measurement yet"; returning false with a non-empty error is an explicit measured-state
/// failure (missing, stale or non-finite), and the lane then dispatches nothing.
using DiffusionHardwareStateReader =
    std::function<bool(x2::d5::SimWorldSnapshot* snapshot, std::string* error)>;

struct DiffusionLaneConfig
{
  /// Absolute path of the planner worker executable (persistent child process).
  std::string planner_worker_executable;
  /// Private unix-socket path for the worker channel.
  std::string request_channel_path;
  /// Explicit SIMULATION state-provider settings: the coherent shim snapshot packet.  Required
  /// for the simulation source and unused for the hardware source.
  x2::d5::SimSnapshotReadConfig snapshot;
  /// True: the measured world state comes from `hardware_state_reader` instead of the simulator
  /// snapshot.  This is set ONLY by a launch whose configuration declares the explicit
  /// `hardware.root_state` state source; a `sim.diffusion` snapshot can never select it.
  bool hardware_state_source{false};
  /// The hardware measured-state reader.  Required when `hardware_state_source` is true and never
  /// called otherwise.
  DiffusionHardwareStateReader hardware_state_reader;
  /// Request-local noise seed for the production planner requests.
  x2::d5::RequestRngState initial_rng_state{};
  /// Stable engagement segment identity recorded in every bootstrap receipt.
  std::string segment_id{"d5_sim"};
  /// Zero-fill the absent past rows instead of collecting eight committed reference pairs.
  /// The lane then never builds a reference command and never needs command ownership before
  /// its first planned action.  See `DiffusionRuntimeConfig::zero_fill_history`.
  bool zero_fill_history{false};
  /// Training history fill for the eight absent past rows.  False writes the exact raw-zero
  /// token; true clears their clean bit so they reach the model as noise at the highest
  /// diffusion level, the condition mjlab's history dropout trains.  See
  /// `DiffusionRuntimeConfig::noise_fill_history`.
  bool noise_fill_history{false};
  /// History injection: seed the owner's eight past rows from the reference motion at engagement
  /// instead of collecting eight committed reference pairs.  Guided engagement only, and independent
  /// of every other option in this struct.  See `DiffusionRuntimeConfig::SeedHistory`.
  bool history_injection{false};
  /// Which 135-dim state the injected rows carry.  False (default) repeats the measured engagement
  /// state, so only the latent channels report the motion; true takes the guidance clip's own frames
  /// `F..F+7`, which puts the motion in the state channels too.
  bool injection_state_from_reference{false};
  /// The current row fed to the sampler: false (default) is the measured pose, true is the guidance
  /// clip's own state at the request's reference frame, rewritten on every control frame.  The past
  /// rows, the rebase anchor, the world context and the phase search are unaffected.
  bool current_state_from_reference{false};
  /// Absent-row noise fill (`history_init: init_noise_k1000`): a past row the lane has not yet
  /// replaced with a committed pair is noise at the highest diffusion level, and a row a real receipt
  /// filled stays the real history.
  bool noise_fill_absent{false};
  /// Plan chaining (`history_init: plan_chain`): rows 0..7 of a request after the first come from the
  /// previous accepted plan.  It also sets `zero_fill_history`, because the first request of an
  /// engagement has no previous plan and carries the zero-fill history.  See
  /// `DiffusionRuntimeConfig::plan_chaining`.
  bool plan_chaining{false};
  /// Blend weight of the chained current row (`clamp_ratio`).  Row 8 is `clamp_ratio * plan row +
  /// (1 - clamp_ratio) * measured`.  Valid range [0, 1).  See `DiffusionRuntimeConfig::clamp_ratio`.
  double clamp_ratio{0.9};
  /// Rebase frame origin (`plan_frame_origin: frozen`): one frame per engagement, captured from the
  /// first request.  False is `per_plan`: the origin stays at row 8 of every request.  See
  /// `DiffusionRuntimeConfig::plan_frame_frozen`.
  bool plan_frame_frozen{true};
  /// Whether the config file named `plan_frame_origin`.  See
  /// `DiffusionRuntimeConfig::plan_frame_origin_specified`.
  bool plan_frame_origin_specified{false};
  /// Length in records of the `X2_DEBUG` cycle trace (`cycle_trace_records`).  See
  /// `DiffusionRuntimeConfig::cycle_trace_records`.
  /// Default: 512 entries.  At 50 Hz that is 10.2 s of owned cycles and 28.5 MB of window
  /// record, which covers one engagement; the writer stops at a 512 MiB ceiling.
  int cycle_trace_records{512};
  /// Root-velocity guidance tuning (`diffusion.velocity_guidance`), copied to the owner runtime
  /// through `DiffusionRuntimeConfig` so the configuration file, not a default, decides the goal
  /// magnitude, the step size, the guided rows and the gradient clip.  Mirrors the four runtime
  /// fields and their defaults one for one.  See `DiffusionRuntimeConfig`.
  double velocity_guidance_speed_mps{0.5};
  double velocity_guidance_strength{0.0};
  double velocity_guidance_gradient_clip_norm{x2::d5::kVelocityGuidanceGradientClipNorm};
  int velocity_guidance_first_row{x2::d5::kCurrentRow + 1};
  int velocity_guidance_last_row{x2::d5::kWindowRows - 1};
  /// First reference frame of the injected history.  Frames `F..F+7` are the history and the plan
  /// starts at `F+8`.  The console prompt overrides this per engagement; the default lets the mode
  /// run without one.
  int history_start_frame{0};
  /// Closed-loop phase selection.  False keeps the legacy open-loop tick mapping: the row for a
  /// control tick is `control_tick - source_tick`, and the reference follows the wall clock.
  /// True chooses the row from the measured pose and lets the reference follow the selected
  /// phase.  See `DiffusionRuntimeConfig::phase_selection`.
  bool phase_selection{false};
  /// Emulated denoiser latency per plan request; -1 keeps the worker's environment in charge.
  int denoise_delay_ms{-1};
  /// Weights of the pose distance the phase selection minimizes: mean body offset (metres),
  /// root displacement (metres) and root orientation difference (radians).
  double pose_error_body_weight{10.0};
  double pose_error_root_weight{1.0};
  double pose_error_orientation_weight{1.0};
  /// Frames the executed frame leads the matched frame, and frames the pose walk starts before
  /// the phase reached.  See `DiffusionRuntimeConfig::phase_lead_rows`.
  int phase_lead_rows{1};
  int phase_search_back_rows{1};
  /// Control ticks the phase may stay parked before it is forced forward by one frame; 0 disables
  /// the lock break.  See `DiffusionRuntimeConfig::phase_lock_break_ticks`.
  int phase_lock_break_ticks{0};
  /// Decode-only look-ahead in plan rows; 0 keeps the scheduled row.  See
  /// `DiffusionRuntimeConfig::decode_extra_lead_rows`.
  int decode_extra_lead_rows{0};
  /// The controller-selected provider used only by the spawned D5 denoiser worker.
  OrtExecutionProviderConfig denoiser_execution_provider;
  int planner_ready_timeout_ms{10000};
  int planner_shutdown_timeout_ms{2000};
};

/// One reference-driven bootstrap command: the action to command plus the lane-local token the
/// command path returns once (and only once) that action is committed.  The token, not the
/// action, is what travels back: the lane owns the receipt identity.
struct DiffusionBootstrapCommand
{
  x2::d5::Action action{};
  x2::d5::RawLatent raw_latent{};
  std::uint64_t token{0};
  int reference_frame{0};
};

class DiffusionControllerLane
{
 public:
  DiffusionControllerLane();
  ~DiffusionControllerLane();
  DiffusionControllerLane(DiffusionControllerLane&&) noexcept;
  DiffusionControllerLane& operator=(DiffusionControllerLane&&) noexcept;
  DiffusionControllerLane(const DiffusionControllerLane&) = delete;
  DiffusionControllerLane& operator=(const DiffusionControllerLane&) = delete;

  /// Adopt the verified closure (owned by the caller and outliving this lane), parse its frozen
  /// numerical contract and store the explicit measured-state and worker settings.  Exactly one
  /// state source must be declared.  No model session or worker is built here; call Preload
  /// during controller startup before any engagement request.
  bool Configure(const x2::d5::DiffusionBundlePayload* payload, const DiffusionLaneConfig& config,
                 std::string* error);

  /// Load the encoder/decoder in the owner process and start the persistent worker.  This is
  /// called during controller startup, before any engagement request.  It does not read the
  /// simulator snapshot or initialize the owner lifecycle.
  bool Preload(std::string* error);

  /// Spawn the already-preloaded planner worker's owner runtime after a live snapshot exists.
  /// Start performs no model/session construction.
  bool Start(std::string* error);

  /// Bind the member reference motion that the injected history is encoded from, and align it on
  /// `start_frame` rather than on frame zero.  Legal only in the history-injection mode and only while
  /// the owner is bootstrapping, so it can never retarget a running engagement.  The lane's own motion
  /// copy is replaced; nothing consumes it in this mode because the seed makes the history ready.
  bool BindReferenceMotion(const std::string& motion_json, int start_frame,
                           const Eigen::Quaternionf& robot_anchor, std::string* error);
  /// Encode frames `start_frame .. start_frame+7` through the existing VAE builder and encoder, in the
  /// order the training window uses, without touching the owner's history.
  bool EncodeReferenceHistory(const VaeSensorSnapshot& sensor, int start_frame,
                              x2::d5::RawLatentHistory* latents, std::int64_t source_time_us,
                              std::string* error);
  /// Install a prepared prefix in the owner's history.  Refuses in every lifecycle state except
  /// bootstrapping, and refuses a non-empty history, so measured pairs are never overwritten.
  bool SeedPreparedHistory(const x2::d5::WorldStatePrefix& states,
                           const x2::d5::RawLatentHistory& latents, std::string* error);

  /// True when this lane injects a reference history at engagement.  Exchangeable with the zero-fill
  /// and training-fill starts: the three are separate `history_init` modes and never combine.
  bool history_injection() const { return config_.history_injection; }
  /// Supply the selected member's VAE motion table bytes, which the injected history is encoded from.
  /// Called when the operator selects a reference; a mode that needs them refuses without them.
  void SetMemberMotionBytes(const std::vector<unsigned char>& bytes);
  /// Set the first reference frame of the injected history for the next episode.  The console
  /// supplies it from the selected token; the configuration value is only the default.
  void SetHistoryStartFrame(int start_frame) { config_.history_start_frame = start_frame; }
  /// One call that installs an injected history: binds the member motion at the start frame, encodes
  /// frames `F..F+7`, and seeds the owner with the measured state repeated.  Called once per guided
  /// episode from Warmup, which is the first place the lane holds a sensor and a fresh snapshot.
  bool SeedReferenceHistory(const Eigen::Quaternionf& robot_anchor, const VaeSensorSnapshot& sensor,
                            const x2::d5::SimWorldSnapshot& snapshot, std::int64_t source_time_us,
                            std::string* error);

  bool configured() const { return configured_; }
  bool preloaded() const { return preloaded_; }
  bool started() const { return started_; }
  /// Number of owner-process D5 sessions built by Preload.  Tests use this to prove Start does
  /// not load a model after startup preload.
  int preloaded_session_count() const;

  /// True when a snapshot read detected a simulator reset: an invalidated/reset packet or a
  /// changed model/trial identity since Start.  Dispatch is suppressed from this point; the
  /// owner path must close/reap the worker (Release) and require a fresh explicit prepare.
  /// Transient unchanged-identity staleness does NOT set this.
  bool reset_detected() const { return reset_detected_; }
  const std::string &reset_reason() const { return reset_reason_; }

  /// True when this lane reads its world state from the hardware measured-state reader.
  bool hardware_state_source() const { return config_.hardware_state_source; }

  const x2::d5::DiffusionBundleContract& contract() const;
  const VaeDeploymentContract& reference_contract() const;
  int reference_frame_count() const;
  x2::d5::DiffusionLifecycle lifecycle() const;
  bool faulted() const { return faulted_; }
  const std::string& fault_reason() const { return fault_reason_; }
  const std::string& planner_worker_executable() const { return config_.planner_worker_executable; }

  // --- bootstrap (a+7) ---------------------------------------------------------------

  /// Enter BOOTSTRAPPING and align the reference motion against the measured anchor.
  /// This is the UNGUIDED entry: it refuses a lane that still carries a guidance selection and
  /// ends any guidance engagement on the owner, so an unguided episode can never inherit
  /// keyframe conditioning.
  bool BeginBootstrap(const Eigen::Quaternionf& robot_anchor, std::string* error);

  // --- keyframe guidance selection ----------------------------------------------------

  /// Install the selected world-state reference for the NEXT guided preparation.  The lane
  /// copies it, so the caller's table need not outlive the call, and `ParseGuidanceReference`
  /// must already have validated it.  The fixed alignment is not a host input: the lane
  /// measures one coherent engagement snapshot from its own simulator state provider when the
  /// guided preparation starts (after `Start`, before warmup) and keeps that alignment for the
  /// whole engagement.  The host calls this after the standing owner and the coherent snapshot
  /// exist and before it requests preparation.  Refused while an episode is in progress.
  bool ConfigureGuidance(const x2::d5::GuidanceReference& reference, std::string* error);
  /// Drop the selection and end any guidance engagement on the owner.  The host calls this on a
  /// menu cancel, a stop/reset, and before an unguided preparation.
  bool ClearGuidance(std::string* error);
  bool guidance_selected() const;
  /// The fixed engagement alignment, measured inside `BeginGuidedBootstrap`.  Invalid until that
  /// call succeeded (and after the engagement ends).
  const x2::d5::GuidanceAlignment& guidance_alignment() const;
  /// Enter BOOTSTRAPPING for a guided episode.  Requires a configured selection: it captures the
  /// one coherent engagement snapshot, computes the fixed alignment, installs both on the owner
  /// before any planner request exists, and then starts the episode, so the whole preparation
  /// (including the discarded warmup) is conditioned on reference frame zero.
  bool BeginGuidedBootstrap(const Eigen::Quaternionf& robot_anchor, std::string* error);
  /// True once the owner has seen `f+16` out of range and stopped issuing new plans.  The host
  /// requests the standing handover then; the already-accepted guided plan remains the only
  /// fallback until standing takes ownership.
  bool guidance_endpoint_reached() const;
  bool guidance_clock_started() const;
  /// Reference-clock origin `t0`: the control tick of the first accepted guided action.  Zero
  /// before the manager accepts it.
  x2::d5::SourceTick guidance_clock_origin() const;
  int guidance_reference_frames() const;

  // --- root-velocity guidance selection (a+9) ------------------------------------------

  /// Install the root-velocity engagement for the NEXT preparation, with its first direction.
  /// Legal only before an episode starts and while no keyframe reference is selected, so the two
  /// engagement modes can never be installed together.  The lane keeps the direction and hands it
  /// to the owner in `BeginVelocityBootstrap`; nothing here reaches a running engagement.
  bool ConfigureVelocityGuidance(x2::d5::VelocityGuidanceDirection direction, std::string* error);
  /// Drop the selection and end any root-velocity engagement on the owner.  Mirrors
  /// `ClearGuidance`: the host calls it on a stop/reset, before an unguided preparation, and when
  /// the preparation is refused.
  bool ClearVelocityGuidance(std::string* error);
  bool velocity_guidance_selected() const;
  /// Enter BOOTSTRAPPING for a root-velocity episode.  Requires a configured selection: it
  /// installs the engagement on the owner BEFORE the episode starts, exactly as
  /// `BeginGuidedBootstrap` installs its reference, so the whole preparation (including the
  /// discarded warmup) already carries the cost section and the first planner request of the
  /// engagement is a velocity request.
  bool BeginVelocityBootstrap(const Eigen::Quaternionf& robot_anchor, std::string* error);
  /// Forward the armed direction to the installed engagement.  The owner runtime is not thread
  /// safe, so the host calls this only from its owner-side control path, never from the console
  /// thread; without an installed engagement the lane only records the next direction.
  bool SetVelocityGuidanceDirection(x2::d5::VelocityGuidanceDirection direction, std::string* error);
  /// The engagement's own evidence (latched frame, world goal, applied gradient norms).  Before
  /// the first request every presence flag is false, so the caller writes a state word instead of
  /// a number.
  x2::d5::DiffusionOwnerRuntime::VelocityEvidence velocity_guidance_evidence() const;

  /// Produce one reference-driven command for the CURRENT reference frame.  The reference clock
  /// is NOT advanced here: it advances only inside `DrainCommandReceipts`, after the matching
  /// command-path commit arrives, so a command that is never committed leaves the reference where
  /// it is.  The conditioning uses the lane's own last committed action.
  bool BuildBootstrapCommand(const VaeSensorSnapshot& sensor, x2::d5::SourceTick control_tick,
                             DiffusionBootstrapCommand* command, std::string* error);

  /// The command path's ONLY D5 duty: hand back the receipt for one committed (or rejected)
  /// command.  Non-blocking and bounded; the 50 Hz owner thread drains it.
  void PostCommandReceipt(std::uint64_t token, bool accepted, const std::string& detail);

  /// 50 Hz owner duty: apply every posted receipt to the owner runtime.  A matching accepted
  /// receipt appends exactly one history row, advances the reference motion and becomes the
  /// previous action; anything else mutates nothing.  Returns true when at least one receipt was
  /// applied and sets `applied`/`rejected` counters for evidence.
  bool DrainCommandReceipts(std::string* error);

  /// Reject a runner candidate before command-path ownership.  It clears the pending
  /// execution without appending history; command-path false receipts still use the faulting
  /// DrainCommandReceipts path.
  bool RejectPreparedCommand(std::uint64_t execution_id, std::string* error);

  int bootstrap_pairs() const;
  bool bootstrap_pairs_ready() const;
  /// True only while the reference may still command: BOOTSTRAPPING with fewer than the frozen
  /// eight recorded pairs.  Past that prefix no VAE command is produced, recorded or implied.
  bool reference_commanding() const;
  /// True once the eight pairs exist and the discarded warmup has not run yet.
  bool warmup_pending() const;

  // --- discarded warmup, then explicit activation -------------------------------------

  /// BOOTSTRAPPING -> WARMING -> READY: three discarded owner decodes on the newest bootstrap
  /// latent plus one bounded planner request on a cloned RNG.  Blocking, and only ever called by
  /// the 50 Hz owner thread.  Publishes nothing and records nothing.
  bool Warmup(const VaeSensorSnapshot& sensor, x2::d5::SourceTick control_tick,
              x2::d5::WarmupReport* report, std::string* error);

  /// Preview one accepted-plan action while READY.  It never changes READY to ACTIVE; the
  /// runner calls Activate only from the manager ownership commit.
  x2::d5::DiffusionStepResult PrepareStep(const VaeSensorSnapshot& sensor,
                                          x2::d5::SourceTick control_tick, std::string* error);

  /// Reset a healthy episode to LOADING while retaining the preloaded owner sessions and
  /// planner worker.  The next bootstrap starts with fresh zero-filled history.
  bool Standby(std::string* error);
  bool SetPolicyGeneration(x2::d5::PolicyGeneration generation, std::string* error);
  bool zero_fill_history() const { return config_.zero_fill_history; }
  /// True when the absent past rows use the training history fill instead of the raw-zero
  /// token.  Only meaningful while `zero_fill_history()` is true.
  bool noise_fill_history() const { return config_.noise_fill_history; }
  /// True when the executed row is chosen from the measured pose and the reference timeline
  /// follows it instead of the wall clock.
  bool phase_selection() const { return config_.phase_selection; }
  int denoise_delay_ms() const { return config_.denoise_delay_ms; }
  bool worker_closed() const;
  bool worker_alive() const;

  /// Explicit READY -> ACTIVE (operator a+8).  Fast: no inference, no worker work.
  bool Activate(std::string* error);

  bool ready() const;
  bool active() const;

  // --- active continuation -----------------------------------------------------------

  /// One 50 Hz owner step.  The measured world state comes from the newest coherent simulator
  /// snapshot; the conditioning is the fresh measured 99-vector and the lane's own last committed
  /// action.  Never blocks on inference.
  x2::d5::DiffusionStepResult ActiveStep(const VaeSensorSnapshot& sensor,
                                         x2::d5::SourceTick control_tick, std::string* error);

  /// True while a dispatched owner action still awaits its command-path receipt (the owner refuses
  /// a new action until then, so this identity cannot be superseded before it is acknowledged).
  bool has_active_receipt() const;

  /// Evidence counters for the receipt mailbox.
  std::uint64_t applied_receipts() const;
  std::uint64_t refused_receipts() const;
  std::uint64_t unmatched_receipts() const;
  std::uint64_t dropped_commands() const;
  std::uint64_t mailbox_overflows() const;

  // --- lifecycle ---------------------------------------------------------------------

  /// Close and reap the exact worker (suppresses dispatch first).
  bool Release(std::string* error);
  /// Read access to the last measured simulator snapshot identity for the evidence record.
  x2::d5::SampleId last_sample_id() const { return last_snapshot_.sample_id; }
  /// Execution id of the action awaiting a command receipt (kNoExecutionId when none).
  x2::d5::ExecutionId pending_execution_id() const;
  /// The last COMMITTED action in the bundle joint order (zeros before the first commit).  This is
  /// the previous-action input of the next conditioning on both paths.
  const x2::d5::Action& previous_action() const;

  /// Closed-loop phase-selection facts of the last ACTION step (all -1/0 before it).  Diagnostics
  /// only: they are read by the frame debug line, and the lane branches on none of them.
  x2::d5::SourceTick phase_tick() const { return last_phase_tick_; }
  int selected_row() const { return last_selected_row_; }
  /// The plan row of the last ACTION step that was actually decoded: the selected row plus the
  /// configured `decode_extra_lead_rows`, clamped to the plan horizon.  -1 before the first step.
  int decode_row() const { return last_decode_row_; }
  /// Frames between the executed frame and the frame the measured pose matched: the lead the
  /// command carries.  One for a normal selection; -1 while the selection is off.
  int phase_lead() const { return last_phase_lead_; }
  /// Control frame count since the engagement, from the same origin as `reference_frame()`.
  x2::d5::SourceTick control_frame() const { return last_control_frame_; }
  /// Reference frame this tick plays, counted from the engagement's clock origin (0 = first frame).
  x2::d5::SourceTick reference_frame() const { return last_reference_frame_; }
  /// Reference frame the measured pose matches, from the same origin, or -1 when the pose walk did
  /// not run.  The lead is `reference_frame() - measured_frame()`.
  int measured_frame() const { return last_measured_frame_; }
  double matched_error() const { return last_matched_error_; }
  double selected_error() const { return last_selected_error_; }
  double open_loop_error() const { return last_open_loop_error_; }
  /// Forced forward steps of the phase lock break in this engagement; 0 while the key is 0.
  std::uint64_t phase_forced_advances() const { return last_phase_forced_advances_; }
  const std::array<double, x2::d5::kPlanRows>& row_errors() const { return last_row_errors_; }
  const double* selected_components() const { return last_selected_components_; }
  const double* next_components() const { return last_next_components_; }

 private:
  /// Shared active/READY preview path.  `preview` selects the non-activating owner method.
  x2::d5::DiffusionStepResult RunStep(const VaeSensorSnapshot& sensor,
                                      x2::d5::SourceTick control_tick, bool preview,
                                      std::string* error);
  /// Reset the lane's episode state and enter BOOTSTRAPPING on the owner.  Both bootstrap
  /// entries share it; only the guidance installation before it differs.
  bool BeginBootstrapEpisode(const Eigen::Quaternionf& robot_anchor, std::string* error);
  bool ReadSnapshot(x2::d5::SimWorldSnapshot* snapshot, std::string* error);
  /// Liveness/identity read for lane start: it validates the channel exactly as ReadSnapshot does,
  /// but it consumes no sample identity, so the warmup read that follows immediately is not
  /// rejected just because the simulator did not step between the two reads.
  bool ReadSnapshotForLiveness(x2::d5::SimWorldSnapshot* snapshot, std::string* error);
  bool ReadSnapshotInternal(x2::d5::SimWorldSnapshot* snapshot, std::string* error, bool consume);
  /// Shared measured-state read: the simulator reader or the hardware reader.  `consume` selects
  /// the strictly-newer sample rule on both sources.
  bool ReadMeasuredState(x2::d5::SimWorldSnapshot* snapshot, std::string* error, bool consume);

  struct Impl;
  std::unique_ptr<Impl> impl_;
  const x2::d5::DiffusionBundlePayload* payload_{nullptr};
  DiffusionLaneConfig config_;
  x2::d5::SimWorldSnapshot last_snapshot_{};
  x2::d5::SourceTick last_phase_tick_{0};
  int last_selected_row_{-1};
  int last_decode_row_{-1};
  int last_phase_lead_{-1};
  x2::d5::SourceTick last_control_frame_{0};
  x2::d5::SourceTick last_reference_frame_{0};
  int last_measured_frame_{-1};
  double last_matched_error_{0.0};
  double last_selected_error_{0.0};
  double last_open_loop_error_{0.0};
  std::uint64_t last_phase_forced_advances_{0};
  std::array<double, x2::d5::kPlanRows> last_row_errors_{};
  double last_selected_components_[3]{0.0, 0.0, 0.0};
  double last_next_components_[3]{0.0, 0.0, 0.0};
  bool configured_{false};
  bool preloaded_{false};
  bool started_{false};
  bool faulted_{false};
  bool reset_detected_{false};
  std::string fault_reason_;
  std::string reset_reason_;
};