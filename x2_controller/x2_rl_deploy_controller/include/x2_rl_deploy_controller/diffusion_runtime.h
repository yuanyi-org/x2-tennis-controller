#pragma once

// P0 frozen declarations for the D5 runtime seam: lifecycle, bounded latest-request-wins
// scheduler, the 50 Hz owner (history + decoder) and the persistent spawned planner worker.
//
// This header is the umbrella of the seam.  The declarations live in one header per concern and
// this file includes all of them, so a user of the seam includes only this header:
//   diffusion_protocol.h          lifecycle and status names, task identity, worker framing
//   diffusion_noise.h             request-local noise generator and request writing
//   diffusion_window_trace.h      per-cycle window trace record
//   diffusion_planner_executor.h  planner worker boundary and boot parameters
// One further header is deliberately NOT included here: `diffusion_internal.h` holds the small
// helpers this package shares between the modules above, and it is package-private.
// The definitions of the owner itself stay declared here.
//
// No ROS type is exposed here.  The planner worker is a child process, not a thread and not a
// forked live ONNX Runtime session: the worker creates its denoiser session after exec.
//
// Frozen lifecycle (meaning is fixed; do not rename or merge states):
//   LOADING -> BOOTSTRAPPING -> WARMING -> READY -> ACTIVE;  FAULT latches;
//   RELEASED and SHUTDOWN are terminal.  A reset or policy switch closes the old runtime and
//   a later explicit load must bootstrap again.
//
// Frozen scheduling rules: one in-flight request, one latest pending request; replacing the
// pending request creates no extra worker and no unbounded queue.  The warning threshold
// (default 4 ticks) emits a warning only and is never an action cutoff; the source-age limit
// (default 0.5 s), the future-skew limit (default 0 s) and the plan horizon are hard guards.
// History is updated exactly once, on a matching successful command receipt, and the raw
// pre-action state / raw latent pair is retained until that receipt.  The one exception is the
// optional zero-fill start (`DiffusionRuntimeConfig::zero_fill_history`): the absent rows hold
// no state and no latent, so no receipt is involved and no reference roll-out is needed.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/ort_provider_config.h"

#include "x2_rl_deploy_controller/diffusion_types.h"

#include "x2_rl_deploy_controller/diffusion_noise.h"
#include "x2_rl_deploy_controller/diffusion_planner_executor.h"
#include "x2_rl_deploy_controller/diffusion_protocol.h"
#include "x2_rl_deploy_controller/diffusion_window_trace.h"

namespace x2::d5 {

class HybridStatePacker;  // defined in diffusion_numerics.h; owner stores a borrowed pointer
struct HybridRebaseFrame;  // defined in diffusion_numerics.h; reported by an accessor, never held here

struct GuidanceReference;  // defined in diffusion_guidance.h; the owner borrows one per engagement
struct GuidanceAlignment;  // defined in diffusion_guidance.h

/// Immutable identity and timing facts for the one latent decoded at an execution tick.
struct ExecutionProvenance
{
  PlanId plan_id{0};
  RequestId request_id{kPendingRequestId};
  PolicyGeneration policy_generation{0};
  TrialGeneration trial_generation{0};
  SampleId source_sample_id{0};
  SourceTick source_tick{0};
  SourceTick execution_tick{0};
  SourceTick valid_until_tick{0};
  MonotonicTimeUs source_time_us{0};
  SourceFrame source_frame{-1};
  TaskIdentity task;
};

/// One owner tick result.  `raw_latent` is the selected denormalized latent; the action is
/// pending until `Acknowledge` reports a matching successful receipt.
struct DiffusionStepResult
{
  DiffusionStatus status{DiffusionStatus::INVALID_INPUT};
  SourceTick control_tick{0};
  SampleId sample_id{0};  ///< current measured input; NOT provenance.source_sample_id
  Action action{};
  RawLatent raw_latent{};
  ExecutionId execution_id{kNoExecutionId};
  ExecutionProvenance provenance;
  std::string detail;

  /// Closed-loop phase-selection facts for this tick.  Diagnostics only: nothing downstream
  /// branches on these values.
  /// - `phase_tick`: absolute tick of the EXECUTED frame in the reference timeline.
  /// - `selected_row`: the plan row that frame maps to (the legacy tick-aligned row when the
  ///   selection is off).
  /// - `phase_lead`: `phase_tick` minus the frame the measured pose matched.  One for a normal
  ///   selection, `-1` when the walk did not run.
  /// - `search_start_frame`: the reference frame index the walk started at, `-1` when it did not
  ///   run.  It is the phase reached on the previous tick minus one, or the first frame of the
  ///   motion on the first selection of an engagement.
  /// - `selected_error`: the distance from the measurement to the executed frame; `matched_error`
  ///   the same for the matched frame.
  /// - `open_loop_error`: the distance to the frame the tick-aligned (wall-clock) mapping would
  ///   have taken for the same measurement, so each run carries its own on-schedule comparison.
  /// - `control_frame`: the control frame count since the engagement, counted from the same origin
  ///   as `reference_frame`, so a plot of one against the other needs no offset.  A count that
  ///   restarts is impossible: it is the control tick minus the origin.  It stays 0 before the
  ///   guidance clock starts, which is also when the lane has no engagement.
  /// - `reference_frame`: the index of the reference frame this tick plays, counted from the
  ///   engagement's clock origin, so 0 is the first frame of the engagement.  It is the
  ///   phase-selected frame when the selection is on and the tick-aligned frame when it is off, so
  ///   one column family plots both arms.  It stays 0 before the guidance clock starts and for a
  ///   run without a guidance reference.
  /// - `measured_frame`: the index of the reference frame the measured pose matches, counted from
  ///   the same origin.  `reference_frame - measured_frame` is the lead, so the two columns show
  ///   the push directly.  It is `-1` when the pose walk did not run: a tick-aligned run measures
  ///   no phase at all.
  /// - `phase_forced_advances`: how many times the phase lock break forced the executed frame
  ///   forward by one in this engagement.  Always 0 while `phase_lock_break_ticks` is 0.  The
  ///   counter is engagement-local: it restarts at 0 with every new engagement.
  SourceTick phase_tick{0};
  int selected_row{-1};
  /// The plan row this tick actually decoded.  It is the scheduled row plus the configured
  /// `decode_extra_lead_rows`, clamped to `kPlanRows - 1`; `raw_latent` is that row's latent.
  int decode_row{-1};
  int phase_lead{-1};
  SourceTick control_frame{0};
  SourceTick reference_frame{0};
  int measured_frame{-1};
  double matched_error{0.0};
  int search_start_frame{-1};
  double selected_error{0.0};
  double open_loop_error{0.0};
  std::uint64_t phase_forced_advances{0};
  /// Every candidate row's weighted distance to the current measurement (33 values), and the
  /// component split of the selected row and of the row after it: root displacement (m), root
  /// orientation difference (rad), mean body offset (m).  Filled only when the pose walk ran.
  std::array<double, kPlanRows> row_errors{};
  double selected_components[3]{0.0, 0.0, 0.0};
  double next_components[3]{0.0, 0.0, 0.0};
};

struct WarmupReport
{
  RunId warmup_run_id{0};
  int decoder_calls{0};
  RequestId planner_request_id{kPendingRequestId};
  PlanId planner_plan_id{0};
  double elapsed_seconds{0.0};
};

// ---------------------------------------------------------------------------
// Opt-in simulation startup mapping
//
// New keys only; the existing '0', '1', arm+'3', arm+'4' and arm+'6' mappings are unchanged.
//   arm modifier + '7' -> PREPARE_BOOTSTRAP: prepare unguided diffusion.
//   arm modifier + '8' -> reference menu: select guided preparation directly from standing.
// Both paths use the manager's first accepted action to transfer ownership. Standing remains
// the predecessor during guided preparation. Warmup output is discarded.
// ---------------------------------------------------------------------------

enum class DiffusionStartupRequest
{
  NONE = 0,
  PREPARE_BOOTSTRAP,
};

inline constexpr char kDiffusionPrepareBootstrapKey = '7';

// ---------------------------------------------------------------------------
// Owner runtime
// ---------------------------------------------------------------------------

struct DiffusionRuntimeConfig
{
  TaskIdentity task;  ///< frozen identities; task_mode must be UNGUIDED_CONTINUATION
  PolicyGeneration policy_generation{0};
  TrialGeneration trial_generation{0};
  RequestRngState initial_rng_state{};
  std::array<float, kScheduleLevels> alpha_bars{};  ///< frozen bundle schedule, copied into each request
  /// Frozen update rule of the loaded bundle and the description that rule needs.  A DDIM config
  /// carries a structurally valid `alpha_bars` schedule and no flow grid; an EULER_X0 config
  /// carries the descriptor's `sampler` grid and the zeroed alpha array a schema-2 descriptor
  /// leaves behind.  `Init` refuses a config that declares a rule without its description, and a
  /// config that carries both descriptions.  There is no runtime step-count override: the frozen
  /// count is `flow_grid.steps`.
  SamplerMethod sampler_method{SamplerMethod::DDIM};
  FlowGrid flow_grid{};  ///< copied into every request beside `alpha_bars`
  int max_fallback_ticks{kFallbackWarningTicks};
  double max_source_age_seconds{kMaxSourceAgeSeconds};
  double max_future_skew_seconds{kMaxFutureSkewSeconds};
  double control_period_seconds{kControlPeriodSeconds};
  SourceFrame expected_source_frame{-1};  ///< -1 disables the frame check

  /// How the past rows of the first window are obtained (frozen history contract, two modes):
  ///   false (default)  reference pairs: the frozen reference VAE drives the command path and
  ///                    only a matching command commit records one of eight (state, latent)
  ///                    pairs.  ``reference_commanding`` is true until all eight exist.
  ///   true             zero fill: the past rows hold no measured state and no latent at all.
  ///                    ``BeginBootstrap`` seeds exactly ``kBootstrapPairs`` absent rows, so
  ///                    the history is ready immediately, no reference command is ever built,
  ///                    and each window row carries the exact raw-zero token.  Used by the
  ///                    simulation lane: it needs neither a reference roll-out nor command
  ///                    ownership before the first planned action.
  /// Only the past rows differ.  The current row, the clean mask, the scheduler, the warmup,
  /// the action path and every guard are identical in both modes.
  bool zero_fill_history{false};
  /// Injected reference history (`history_init: encode_reference`).  Like the zero-fill start it means
  /// the past rows exist before the first plan, so the reference roll-out stays closed; the rows are
  /// installed by `SeedHistory` instead of being left absent.
  bool history_injection{false};

  /// History fill rule for the eight absent past rows, read only when ``zero_fill_history`` is
  /// set.  False keeps the exact raw-zero token.  True sends the training fill instead: the
  /// eight rows lose their clean bit, so the sampler takes their content from the request's
  /// initial noise at the highest diffusion level (1000).  mjlab trains its history dropout
  /// this way (``k_state`` and ``k_latent`` set to ``training_k`` for the first
  /// ``current_index`` rows, then the forward diffusion applied), so a dropped history row is
  /// independent noise at level 1000 and never an exact zero token.  Both values keep the
  /// same absent-row bookkeeping: no reference roll-out, no command ownership before the
  /// first planned action.
  bool noise_fill_history{false};

  /// Absent-row noise fill (`history_init: init_noise_k1000`).  A past row the lane has not yet
  /// replaced with a committed pair is noise at the highest diffusion level instead of the raw-zero
  /// token, and a row a real receipt filled keeps the real history.  So the history starts as noise
  /// and becomes real one frame at a time.  Distinct from ``noise_fill_history``, which masks every
  /// past row on every request whatever it holds.
  bool noise_fill_absent_history{false};

  /// Plan chaining (`history_init: plan_chain`).  Rows 0..7 of a request after the first come from
  /// the previous accepted plan rows ``[r-8 .. r-1]`` verbatim instead of a start mode.  The first
  /// request of an engagement has no previous plan, so ``zero_fill_history`` is set as well and that
  /// window carries the zero-fill history; ``noise_fill_history``, ``noise_fill_absent_history`` and
  /// ``history_injection`` stay clear.  A stage that writes the chained rows must mark them PRESENT,
  /// not synthetic, so the zero-fill token path leaves them alone.
  bool plan_chaining{false};

  /// Blend weight of the chained current row (`clamp_ratio`).  Row 8 is ``clamp_ratio * plan[r] +
  /// (1 - clamp_ratio) * measured``; the row 8 latent stays unknown, so the sampler generates it.
  /// Valid range [0, 1).  1.0 is refused because a stalled phase match would then hold the previous
  /// plan as a fixed point.  Read only when ``plan_chaining`` is set.
  double clamp_ratio{0.9};

  /// Rebase frame origin of a chained engagement (`plan_frame_origin: frozen`).  True uses one
  /// rebase frame for the whole engagement, taken from the first request's current row, so a copied
  /// plan row keeps the same root block.  False is ``per_plan``: the origin stays at row 8 of every
  /// request and the copied rows are transformed into it.
  bool plan_frame_frozen{true};

  /// Whether the config file named ``plan_frame_origin``.  It separates an omitted key from an
  /// explicit ``frozen``: with the key absent the frame is frozen only while ``plan_chaining`` is
  /// set, which is the behaviour before the key existed, and an explicit ``frozen`` freezes it
  /// whether or not chaining is on.  ``per_plan`` leaves ``plan_frame_frozen`` false and never
  /// freezes.  ``plan_frame_frozen`` keeps its meaning, "freeze when applicable".
  bool plan_frame_origin_specified{false};

  /// Length in records of the ``X2_DEBUG`` cycle trace (`cycle_trace_records`).  It only lengthens
  /// an already opt-in debug writer, so a whole run can be measured from one file.
  /// Default: 512 entries.  At 50 Hz that is 10.2 s of owned cycles and 28.5 MB of window
  /// record, which covers one engagement; the writer stops at a 512 MiB ceiling.
  int cycle_trace_records{512};

  /// Reference-sourced current row.  When set, the guidance branch rewrites the window's current row
  /// from the guidance clip's own state at the request's reference frame, so the sampler, and with it
  /// the plan row the scheduler executes, continues the reference motion instead of the measured pose.
  /// The past rows, the rebase anchor, the world context, the mask and the phase search keep the
  /// measured state's values, so nothing else about the request changes.  Guided engagement only.
  bool current_state_from_reference{false};

  /// Absolute clip frame that frame zero of the guidance timeline maps to.  The guidance clock counts
  /// ticks from the first guided action, so without this the frame index is a frames-since-engagement
  /// number anchored on the clip's own frame zero.  An injected history seeds the past rows from
  /// `history_start_frame .. +7`, whose successor is `history_start_frame + 8`; using that as the base
  /// puts the current row, the keyframes and the phase search on one contiguous region of the clip
  /// instead of three different ones.  Zero keeps the legacy mapping.
  int reference_frame_base{0};

  /// Root-velocity guidance engagement (`a+9`).  `speed_mps` is the goal magnitude of every
  /// direction key, `strength` is the guidance step size applied at each denoiser level,
  /// `gradient_clip_norm` is the L2 bound of every guidance gradient, and the two row keys are
  /// the inclusive guided window rows.  The mode has no reference clip, so these values are the
  /// whole tuning contract of the engagement apart from the direction.  The frame is latched by
  /// the engagement's first request; none of these values rotates it.  A strength of 0 keeps both
  /// samplers bit-identical to the unguided sampler, so a configuration that never engages the
  /// mode is unaffected.
  double velocity_guidance_speed_mps{0.5};
  double velocity_guidance_strength{0.0};
  double velocity_guidance_gradient_clip_norm{kVelocityGuidanceGradientClipNorm};
  int velocity_guidance_first_row{kCurrentRow + 1};
  int velocity_guidance_last_row{kWindowRows - 1};

  /// Closed-loop phase selection (default off: the legacy open-loop tick mapping).
  ///
  /// When true, the plan row to execute is chosen from the measured pose instead of from the
  /// wall clock.  The owner walks forward from the plan's first row (or from the previous
  /// tick's row while the same plan is in use) and stops at the first local minimum of a
  /// weighted pose distance, so a robot that lags or leads selects the row that describes where
  /// it actually is.  The reference timeline follows the same selection: a new plan is
  /// requested for the tick after the last executed row, and the guidance keyframe index is
  /// taken from that tick, so the reference advances one frame per EXECUTED row and never runs
  /// ahead of the robot.  The weights are physical: metres for the root displacement and the
  /// mean body offset, radians for the root orientation difference.
  bool phase_selection{false};
  /// Emulated denoiser latency per plan request, in milliseconds, from the configuration.  -1 means
  /// the configuration does not declare it, so the worker's own environment
  /// (`X2_D5_DENOISE_DELAY_MS`) applies; 0 is the real path with no emulation.  The value is passed
  /// to the worker on its command line, so one file states the latency of a run.
  int emulated_denoise_delay_ms{-1};
  double pose_error_body_weight{10.0};
  double pose_error_root_weight{1.0};
  double pose_error_orientation_weight{1.0};
  /// Frames the EXECUTED frame leads the frame the measurement matched (1 = historical), and
  /// frames the pose walk starts before the phase reached (1 = historical).  The lead is what
  /// drives tracking: executing the matched frame commands "stay where you are".
  int phase_lead_rows{1};
  int phase_search_back_rows{1};
  /// Control ticks the phase may stay parked before it is forced forward by exactly one frame.  0
  /// disables the lock break, so every configuration that does not declare it keeps the previous
  /// behaviour.  The forced step never leaves the reference timeline and never moves it back.
  int phase_lock_break_ticks{0};
  /// Decode-only look-ahead in plan rows.  The owner decodes the plan row the scheduler chose plus
  /// this many rows, clamped to `kPlanRows - 1`, so 0 keeps the historical behaviour exactly.  The
  /// pose selection, the phase bookkeeping and every reported row keep the scheduled row, so this
  /// key moves the decoded latent forward without moving the timeline.
  int decode_extra_lead_rows{0};
};

/// The single non-ROS D5 owner.  It owns the measured history, the latest-request-wins
/// scheduler and the decoder call.  It never waits for inference, and it never publishes a
/// raw latent or a predecoded future action.  All methods return false only for an
/// unrecoverable contract violation (a latched FAULT); expected rejection is an explicit
/// DiffusionStatus value.
class DiffusionOwnerRuntime
{
 public:
  DiffusionOwnerRuntime();
  ~DiffusionOwnerRuntime();
  DiffusionOwnerRuntime(DiffusionOwnerRuntime&&) noexcept;
  DiffusionOwnerRuntime& operator=(DiffusionOwnerRuntime&&) noexcept;
  DiffusionOwnerRuntime(const DiffusionOwnerRuntime&) = delete;
  DiffusionOwnerRuntime& operator=(const DiffusionOwnerRuntime&) = delete;

  bool Init(const DiffusionRuntimeConfig& config, PlannerExecutor* executor,
            const HybridStatePacker* packer, const DecodeCall& decode, const MonotonicClockUs& clock,
            std::string* error);

  DiffusionLifecycle lifecycle() const;
  bool faulted() const;
  const std::string& fault_reason() const;
  bool history_ready() const;      ///< the frozen history depth is present (8 pairs, or 8 absent rows)
  /// Install a prepared eight-row prefix instead of the absent rows, without any command receipt.
  /// Legal only in BOOTSTRAPPING with an empty history, so it can never overwrite measured pairs or
  /// displace a running engagement.  The rows are ordinary (not absent) rows, so they are clean and
  /// the packer writes their content; `history_ready()` becomes true as a consequence, which is what
  /// stops the reference roll-out.  Rows are marked so `injected_history_rows()` can report how long
  /// the prepared prefix survived before real receipts displaced it.
  bool SeedHistory(const WorldStatePrefix& states, const RawLatentHistory& latents,
                   std::string* error);
  /// Rows of the current history that came from SeedHistory() and have not yet been displaced by a
  /// matching command receipt.  Evidence only.
  int injected_history_rows() const;
  int history_size() const;         ///< rows in the rolling history; equals kBootstrapPairs once ready
  /// Rows of the current history that carry no state and no latent (zero-fill mode).  Evidence
  /// and tests only; it falls to zero as real acknowledged pairs displace the absent rows.
  int absent_history_rows() const;
  ExecutionId pending_execution_id() const;  ///< kNoExecutionId when none
  /// True only after exact worker exit+reap (closed && !worker_alive) on reset/switch/release/shutdown.
  bool cleanup_confirmed() const;

  /// LOADING -> BOOTSTRAPPING.  Requires a started executor and a loaded bundle.  In
  /// reference-pair mode the history starts empty and stays unready until eight accepted
  /// pairs exist; in zero-fill mode it is seeded with eight absent rows and is ready at once.
  bool BeginBootstrap(std::string* error);
  /// Record one reference-VAE pair after a matching successful command-path receipt.  Only
  /// the receipt's raw pre-action state and raw latent enter history; standing output,
  /// generated state, padded rows and rejected actions do not.
  bool AcceptBootstrapPair(const CommandReceipt& receipt, std::string* error);
  /// BOOTSTRAPPING -> WARMING -> READY.  Calls the owner decoder and one bounded planner
  /// request with valid bootstrap inputs, validates and discards the output, and restores the
  /// RNG state.  READY never publishes diffusion commands.
  bool Warmup(const WorldState& current_state, const Conditioning& conditioning,
              const ObservationIdentity& observation, WarmupReport* report, std::string* error);
  /// READY-only planner/decoder preview used by the runner admission path.  It accepts a
  /// fresh plan and may return a pending action without changing the lifecycle to ACTIVE;
  /// `Activate()` remains the explicit ownership-commit transition.  History still changes
  /// only after `Acknowledge()` reports a matching successful receipt.
  DiffusionStepResult PrepareStep(const WorldState& current_state, const Conditioning& conditioning,
                                  const ObservationIdentity& observation);
  /// Clear one standby episode without closing the preloaded owner sessions or planner worker.
  /// The next explicit bootstrap starts with a fresh history.  Faulted or terminal runtimes
  /// refuse this operation; their exact cleanup remains a Retire/Release concern.
  bool Standby(std::string* error);
  /// Update the manager-owned policy generation while the runtime is in LOADING.  This is a
  /// re-engagement identity change; it does not carry history across the new episode.
  bool SetPolicyGeneration(PolicyGeneration generation, std::string* error);
  /// Discard one pending action without recording history.  Runner output-path rejection uses
  /// this path; a command-path rejection continues to use Acknowledge(false), which faults.
  bool RejectPending(const CommandReceipt& receipt, std::string* error);
  /// The worker status is exposed for exact cleanup evidence.  A null executor is closed and
  /// not alive after Release.
  bool worker_closed() const;
  bool worker_alive() const;
  /// True when an accepted plan exists with at least `minimum_ticks` of inclusive horizon
  /// remaining at `current_tick`.
  bool HasPlanHorizon(SourceTick current_tick, SourceTick minimum_ticks) const;

  // --- rebase frames of an engagement ------------------------------------------------------
  //
  // A window's 15 root dims are packed against one frame, and `Pack` reports that frame.  These
  // two accessors name the frames a plan-chaining request needs besides the frame of the request
  // it is building: the engagement's frozen frame, and the frame the accepted plan's rows are
  // expressed in, which a copied row must leave when the origin moves with the plan.

  /// Rebase frame frozen for the whole plan-chaining engagement (`plan_frame_origin: frozen`).
  /// True when one is frozen: it was taken from the first request of the engagement and every
  /// request since has been packed against it.  False with `per_plan`, with the feature off, and
  /// after a reset until the next request of the new engagement.
  bool engagement_rebase_frame(HybridRebaseFrame* frame) const;
  /// Rebase frame of the accepted plan: the frame that plan's rows are expressed in.  False while
  /// no plan frame is retained.
  bool plan_rebase_frame(HybridRebaseFrame* frame) const;

  // --- per-cycle window trace -----------------------------------------------------------------
  //
  // While `X2_DEBUG` is set, one fixed-size binary record is appended per owned controller cycle,
  // capped by `cycle_trace_records`.  The record carries the accepted plan's whole token window,
  // the selected row, the decoder's inputs and output, and the frame the window was packed
  // against.  The process opens one file on the first traced cycle and truncates it then.  The
  // byte layout is documented in `tools/diffusion_d5/read_window_trace.py`.

  /// Path of the per-cycle window trace file, relative to the process working directory, shared by
  /// every runtime in the process.  Empty until the first traced cycle opens it.  Diagnostics and
  /// tests only.
  const std::string& window_trace_path() const;

  // --- keyframe guidance engagement ------------------------------------------------------
  //
  // The loaded `TaskIdentity` never carries the engagement mode.  `BeginGuidance` installs the
  // fixed reference and its one-time alignment BEFORE warmup or preparation can issue a planner
  // request; every request built afterwards carries the selected complete future state rows and
  // the separate `KEYFRAME_INPAINTING` engagement mode.  The reference clock stays at frame zero
  // (preparation) until the manager accepts the first guided action: `Acknowledge` then records
  // that action's control tick as the origin `t0`, and every later request uses
  // `f = source_tick - t0`.  Once `f+16` is out of range the owner stops issuing new requests
  // (`guidance_endpoint_reached`) and keeps serving the already-accepted guided plan until
  // standing takes ownership and the episode is cleared.

  /// Install the fixed guidance engagement.  The reference table and the alignment are borrowed
  /// and must outlive the engagement.  Requires a valid reference and alignment, the zero-filled
  /// history start (a guided engagement never runs the reference VAE roll-out) and the
  /// LOADING/BOOTSTRAPPING lifecycle.  Every plan and pending/in-flight request of a previous
  /// engagement is cleared.
  bool BeginGuidance(const GuidanceReference* reference, const GuidanceAlignment* alignment,
                     std::string* error);
  /// End the engagement and clear its plans and pending work.  Idempotent.  Call it when the
  /// episode really ends (standby, reset, release, policy switch), not at the endpoint tick: the
  /// endpoint keeps the accepted guided plan as the only valid fallback.
  bool EndGuidance(std::string* error);
  bool guidance_active() const;
  bool guidance_clock_started() const;
  SourceTick guidance_clock_origin() const;
  /// Reference frame index of one source tick: 0 before the clock starts, then `tick - origin`.
  /// -1 while no guidance engagement is installed.
  int guidance_frame_index(SourceTick source_tick) const;
  /// Latched once the owner has seen `f+16` out of range and stopped issuing new requests.
  bool guidance_endpoint_reached() const;
  /// Frame count of the installed reference (0 when none).
  int guidance_reference_frames() const;

  // --- root-velocity guidance engagement -------------------------------------------------
  //
  // The third engagement overlay, and the only reference-free one: no clip, no alignment, one
  // reconstruction-guidance cost on the planar root linear velocity.  `BeginVelocityGuidance`
  // installs it before the first planner request of the episode, exactly as `BeginGuidance` does,
  // and the first request latches the frame (`rebase.yaw`), so retargeting the goal never rotates
  // it under the robot.  A keyframe engagement and a velocity engagement are mutually exclusive,
  // and every episode-ending path clears both with one call.

  /// Install the root-velocity engagement with its first direction.  Requires the
  /// LOADING/BOOTSTRAPPING lifecycle, so the engagement owns the first planner request, and is
  /// refused while a keyframe engagement is installed or while the configured tuning values are
  /// outside their bounds.  Every plan, pending request and receipt of a previous engagement is
  /// dropped.
  bool BeginVelocityGuidance(VelocityGuidanceDirection direction, std::string* error);
  /// Retarget an installed engagement.  The latched frame does not move: only the goal's direction
  /// inside that frame changes.  Refused without an engagement and for an unknown direction.
  bool SetVelocityGuidanceDirection(VelocityGuidanceDirection direction, std::string* error);
  /// End the engagement and clear its plans and pending work.  Idempotent.
  bool EndVelocityGuidance(std::string* error);
  bool velocity_guidance_active() const;
  /// Evidence of the installed engagement, for the host's manifest writer.  Every value is this
  /// runtime's own measurement: the frame the first request latched, the world goal that request
  /// carried, and the clipped gradient norm of each accepted plan.  The presence flags say
  /// whether the value exists, so a caller never formats a number it does not have.
  struct VelocityEvidence
  {
    bool latched{false};                    ///< false until the first request captured the frame
    double yaw0{0.0};                       ///< the engagement frame, radians
    bool goal_valid{false};                 ///< false until the first request carried a goal
    std::array<double, 2> goal_world_xy{};  ///< the world-frame planar goal, m/s
    std::uint64_t plans{0};                 ///< accepted velocity plans measured
    float gradient_norm_last{0.0f};          ///< applied (post-clip) norm of the last plan
    float gradient_norm_max{0.0f};           ///< largest applied norm of this engagement
    /// Mean guided channel over the guided rows of the last plan, in the packed channel frame
    /// `(v - v_center) * R_z(yaw)^T`.  It is measured on the same tokens as `gradient_norm_last`,
    /// and it compares directly against the request's own `goal_ch`.
    std::array<float, 2> plan_mean_ch{};
  };
  VelocityEvidence velocity_guidance_evidence() const;

  /// READY -> ACTIVE on an explicit operator request.  The first production observation is
  /// captured after warmup ends; no standing-policy history is reused.
  bool Activate(std::string* error);

  /// One 50 Hz owner tick: snapshot the current state/task, replace any pending request (at
  /// most one in flight), poll bounded results, select only the current-row latent, decode it
  /// with fresh conditioning, and return a pending action.  Never blocks on inference.
  DiffusionStepResult Step(const WorldState& current_state, const Conditioning& conditioning,
                           const ObservationIdentity& observation);

  /// Apply one command-loop receipt.  Returns true only when the receipt matches the pending
  /// execution id/generation/sample; a matching success appends exactly one history row.
  /// A rejected receipt leaves history unchanged and faults the D5 lifecycle.
  bool Acknowledge(const CommandReceipt& receipt, std::string* error);

  /// Invalidate all outstanding work, suppress dispatch, then close/reap the exact worker.
  /// Internal scheduler invalidation retains active ownership until drain/closure and claims
  /// no cancellation. Controller reset then returns to LOADING and requires a new Init/load.
  bool Reset(std::string* error);
  /// Close the old runtime for a policy switch; a later explicit load bootstraps again.
  bool SwitchPolicy(const std::string& policy_id, std::string* error);
  /// Suppress new dispatch, then perform exact bounded worker cleanup (terminate/kill/reap).
  bool Release(std::string* error);
  /// Terminal shutdown; no automatic restart and no latched-fault clearing.
  bool Shutdown(std::string* error);

  /// Poll the executor without selecting or decoding an action.
  bool Poll(std::vector<PlannerResult>* results, std::string* error);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace x2::d5
