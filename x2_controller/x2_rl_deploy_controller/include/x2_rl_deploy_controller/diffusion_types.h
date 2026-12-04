#pragma once

// P0 frozen declarations for the X2 D5 simulation-only diffusion controller.
//
// This header owns the shared value types, dimensions and identities used by every D5
// component.  It contains no algorithm, no ONNX Runtime type and no ROS type: the ONNX
// and ROS boundaries are PImpl/callback seams in the numerics and runtime headers.
//
// Frozen invariants (do not change without a new approved contract revision):
//   state135, raw latent32, token167, conditioning99, action31;
//   window41 = 8 past + current + 32 future; current row index 8;
//   50 Hz; 20 DDIM updates at eta 0; statistics only, no projection;
//   frozen VAE/cohort/gains/actions; unguided continuation or the keyframe-inpainting
//   engagement overlay (which only fixes complete future state rows in the request window).

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "x2_rl_deploy_controller/diffusion_flow_grid.h"

namespace x2::d5 {

// ---------------------------------------------------------------------------
// Frozen dimensions
// ---------------------------------------------------------------------------

inline constexpr int kStateDim = 135;          ///< physical hybrid state width
inline constexpr int kLatentDim = 32;          ///< raw VAE latent width
inline constexpr int kTokenDim = 167;          ///< 135 state + 32 latent
inline constexpr int kConditioningDim = 99;    ///< decoder conditioning width
inline constexpr int kActionDim = 31;          ///< joint action width
inline constexpr int kBodyCount = 20;          ///< frozen contract body order
inline constexpr int kPastSteps = 8;           ///< fixed past rows in the window
inline constexpr int kCurrentRow = 8;          ///< index of the current row
inline constexpr int kFutureSteps = 32;        ///< generated future rows
inline constexpr int kWindowRows = kPastSteps + 1 + kFutureSteps;  ///< 41
inline constexpr int kStateHistoryRows = kPastSteps + 1;           ///< 9 measured states
inline constexpr int kLatentHistoryRows = kPastSteps;              ///< 8 raw latents
inline constexpr int kPlanRows = kFutureSteps + 1;                 ///< 33 = source tick..+32

inline constexpr int kBootstrapPairs = 8;      ///< accepted reference-VAE pairs before warmup

/// Stack storage for one encoder reference vector.  It is a CAPACITY, not a width: the loaded
/// VAE contract declares the actual `reference_dim` (68 for a schema-version-1 bundle, 130 for a
/// schema-version-2 bundle that appends `motion_lookahead`), and every reference tensor is sized
/// from that declared value.  This constant only bounds what may be staged on the stack.
inline constexpr int kBootstrapEncoderInputCapacity = 130;  ///< widest supported reference

inline constexpr double kControlPeriodSeconds = 0.02;  ///< 50 Hz
inline constexpr int kDdimUpdates = 20;
inline constexpr int kScheduleLevels = 1001;   ///< alpha_bar[0..1000]
inline constexpr float kDdimEta = 0.0f;

// The flow grid ceiling (`kMaxFlowLevel` in `diffusion_flow_grid.h`) is the highest schedule
// level.  The two constants live in different headers: the ORT-free lower layer states its own
// bound.  Tie them together here so a change to the schedule level count cannot let the
// duplicated ceiling drift silently.
static_assert(kMaxFlowLevel == kScheduleLevels - 1,
              "kMaxFlowLevel must equal kScheduleLevels - 1 (the highest alpha_bar index)");

inline constexpr int kFallbackWarningTicks = 4;        ///< warning only, never a cutoff
inline constexpr double kMaxSourceAgeSeconds = 0.5;    ///< source/observation age limit
inline constexpr double kMaxFutureSkewSeconds = 0.0;   ///< future clock skew limit
inline constexpr int kTrajectoryFutureSpan = kFutureSteps;  ///< inclusive horizon span

inline constexpr std::size_t kMaxWorkerMessageBytes = 8u * 1024u * 1024u;  ///< 8 MiB

// ---------------------------------------------------------------------------
// Distinct identifiers
//
// Each counter below is an independent monotonically increasing unsigned value.  Do not
// use one counter kind where another is required:
//   - RequestId:      planner request sequence, assigned by the scheduler.
//   - PlanId:         planner plan sequence, strictly newer than the accepted plan.
//   - ExecutionId:    action execution id carried with one dispatched action.
//   - RunId:          run-scoped bootstrap/warmup counter (never a schedule identity).
//   - PolicyGeneration: changes on reset and policy switch.
//   - TrialGeneration:  changes on simulator reset / model reload.
//   - SampleId:         measured-state sample identity, separate from tick counters.
//   - SourceTick:       control tick the plan is anchored to.
//   - SourceFrame:      stable captured-state coordinate-frame identity, NOT sample/motion index.
// ---------------------------------------------------------------------------

using RequestId = std::uint64_t;
using PlanId = std::uint64_t;
using ExecutionId = std::uint64_t;
using RunId = std::uint64_t;
using PolicyGeneration = std::uint64_t;
using TrialGeneration = std::uint64_t;
using SampleId = std::uint64_t;
using SourceTick = std::uint64_t;
using SourceFrame = std::int64_t;
using MonotonicTimeUs = std::int64_t;

/// Identity of an actual captured measurement, not a timestamp invented at Step entry.
/// source_frame is a stable coordinate-frame identity within the engagement, not a sample
/// counter or reference-motion index. sample_id identifies the fresh measurement.
struct ObservationIdentity
{
  SampleId sample_id{0};
  MonotonicTimeUs capture_time_us{0};
  SourceTick control_tick{0};
  SourceFrame source_frame{0};
  TrialGeneration trial_generation{0};
  std::string segment_id;
};

inline constexpr RequestId kPendingRequestId = 0;  ///< no in-flight request owns this id
inline constexpr ExecutionId kNoExecutionId = 0;   ///< nothing awaiting a receipt

// ---------------------------------------------------------------------------
// Bounded world and token values
// ---------------------------------------------------------------------------

using Vector3 = std::array<float, 3>;
using QuaternionWxyz = std::array<float, 4>;  ///< w, x, y, z
using Rot6D = std::array<float, 6>;           ///< first matrix column, then second column

/// One world-frame state row: root pose/twist plus the frozen 20 body link origins and
/// their world linear velocities.  Positions and velocities are world frame here; the
/// hybrid packer applies the per-row root subtraction and yaw rotation.
struct WorldState
{
  Vector3 root_position{};
  QuaternionWxyz root_quaternion_wxyz{1.0f, 0.0f, 0.0f, 0.0f};
  Vector3 root_linear_velocity{};
  Vector3 root_angular_velocity{};  ///< world-frame angular velocity
  std::array<Vector3, kBodyCount> body_positions{};
  std::array<Vector3, kBodyCount> body_linear_velocities{};
};

using WorldStateHistory = std::array<WorldState, kStateHistoryRows>;  ///< 9 rows, row 8 current
/// The eight past rows of one window, without the current row.  Used when a caller supplies a
/// prepared prefix instead of one assembled from command receipts (the reference-history seed).
using WorldStatePrefix = std::array<WorldState, kBootstrapPairs>;
using RawLatent = std::array<float, kLatentDim>;
using RawLatentHistory = std::array<RawLatent, kLatentHistoryRows>;  ///< 8 rows, oldest first
using HybridState = std::array<float, kStateDim>;
using DiffusionTokenRow = std::array<float, kTokenDim>;
using TokenWindow = std::array<DiffusionTokenRow, kWindowRows>;  ///< 41 x 167
using LatentPlan = std::array<RawLatent, kPlanRows>;             ///< 33 x 32 raw latents
using StepIds = std::array<std::array<std::int64_t, 2>, kWindowRows>;  ///< [row][state,latent]
using Conditioning = std::array<float, kConditioningDim>;
using Action = std::array<float, kActionDim>;
using BootstrapEncoderInput = std::array<float, kBootstrapEncoderInputCapacity>;  ///< staging capacity

/// Per-row clean-entry mask for the window.  Rows 0..7 are clean for both blocks, row 8 is
/// clean for the state block only; rows 9..40 are generated for both blocks.  A clean entry
/// is restored from the clean tokens after every DDIM update and uses step id zero.
struct CleanMask
{
  std::array<std::uint8_t, kWindowRows> state_clean{};   ///< 1 for rows 0..8
  std::array<std::uint8_t, kWindowRows> latent_clean{};  ///< 1 for rows 0..7
};

/// World context retained so a hybrid window can be inverted for physical costs.  Not used
/// to build observations and never carried into the planner worker.
struct WorldFrameContext
{
  Vector3 center_position{};
  float center_yaw{0.0f};
  Vector3 center_linear_velocity{};
  std::array<Vector3, kWindowRows> root_positions{};
  std::array<Vector3, kWindowRows> root_linear_velocities{};
  std::array<float, kWindowRows> root_yaws{};
};

// ---------------------------------------------------------------------------
// Immutable task identity
// ---------------------------------------------------------------------------

/// The loaded model identity of this release is an unguided, reference-free continuation.  A
/// keyframe-inpainting *engagement* (a fixed reference clip whose complete future state rows
/// are fixed in the request window) and a root-velocity *engagement* (a reconstruction-guidance
/// cost on the planar root linear velocity) are separate overlays: neither changes the loaded
/// `TaskIdentity`, and each rides one request as `PlannerRequest::guidance_mode`.  Every other
/// mode is unsupported and must be rejected explicitly.
enum class DiffusionTaskMode
{
  UNGUIDED_CONTINUATION = 0,
  KEYFRAME_INPAINTING = 1,
  VELOCITY_GUIDANCE = 2,
};

inline constexpr DiffusionTaskMode kFrozenTaskMode = DiffusionTaskMode::UNGUIDED_CONTINUATION;

/// True only for the three implemented request modes.  An unknown mode is never accepted: the
/// protocol, the request validation and the sampler all reject it explicitly.
inline constexpr bool IsSupportedGuidanceMode(DiffusionTaskMode mode)
{
  switch (mode) {
    case DiffusionTaskMode::UNGUIDED_CONTINUATION:
    case DiffusionTaskMode::KEYFRAME_INPAINTING:
    case DiffusionTaskMode::VELOCITY_GUIDANCE:
      return true;
  }
  return false;
}

/// Direction of the root-velocity goal, expressed in the engagement frame the first request of
/// the engagement latches (ROS REP-103: x forward, y left, z up).  The operator selects it with
/// `w`, `a`, `s` or `d` while the mode is engaged.  It lives beside the spec, not in the owner
/// header, so the ROS-free console and policy-logic seams can share one spelling.
enum class VelocityGuidanceDirection
{
  FORWARD = 0,   ///< unit (1, 0) in the latched frame
  BACKWARD = 1,  ///< unit (-1, 0)
  LEFT = 2,      ///< unit (0, 1)
  RIGHT = 3,     ///< unit (0, -1)
};

/// Frozen default L2 bound of one guidance gradient.  The controller config carries the tuning
/// value, the spec carries it to the samplers, and this constant is the default that leaves an
/// absent value unchanged.
inline constexpr float kVelocityGuidanceGradientClipNorm = 1.0f;

/// One root-velocity guidance overlay.  The cost is evaluated in the packed hybrid channel: the
/// planar root linear velocity is `mean[c] + std[c] * u`, so `goal_ch`, `mean` and `std` are the
/// whole closed-form cost section of the spec.  `first_row` and `last_row` are inclusive window
/// rows and may only cover generated rows (`kCurrentRow + 1` .. `kWindowRows - 1`).  `active` is
/// the presence flag: a non-velocity request must carry an inactive spec, and a velocity request
/// must carry an active one.
struct VelocityGuidanceSpec
{
  std::array<float, 2> goal_ch{};  ///< goal planar root velocity in the packed hybrid frame
  std::array<float, 2> mean{};     ///< state statistics mean of channels x and y
  std::array<float, 2> std{};      ///< state statistics std of channels x and y
  float strength{0.0f};            ///< guidance step size, zero is the exact unguided sampler
  /// L2 bound of one guidance gradient.  It binds often, so it is a first-class tuning knob and
  /// travels with the request: the samplers read this value, never a constant.
  float gradient_clip_norm{kVelocityGuidanceGradientClipNorm};
  int first_row{kCurrentRow + 1};  ///< first guided window row, inclusive
  int last_row{kWindowRows - 1};   ///< last guided window row, inclusive
  bool active{false};              ///< false for every non-velocity request
};

/// Immutable identity of the loaded behavior.  Runtime and bundle compare the full content,
/// not a revision string alone.  `task_mode` stays UNGUIDED_CONTINUATION for this release: the
/// loaded model identity is never the engagement mode.
struct TaskIdentity
{
  std::string contract_identity;
  std::string vae_identity;
  std::string projection_identity;
  std::string model_identity;
  std::string source_revision_x2;
  std::string source_revision_mjlab;
  DiffusionTaskMode task_mode{kFrozenTaskMode};
  bool unguided{true};
};

bool TaskIdentityMatches(const TaskIdentity& a, const TaskIdentity& b);
bool TaskIdentityIsUnguided(const TaskIdentity& identity);

// ---------------------------------------------------------------------------
// Requests, results and receipts
// ---------------------------------------------------------------------------

/// One owned planner input.  The owner packs the measured prefix into `clean_tokens` and
/// copies the conditioning and the explicit initial noise; the request never references live
/// controller or simulator objects.  The worker owns the request until it returns a result.
struct PlannerRequest
{
  RequestId request_id{kPendingRequestId};
  PolicyGeneration policy_generation{0};
  TrialGeneration trial_generation{0};
  SampleId source_sample_id{0};
  SourceTick source_tick{0};
  MonotonicTimeUs source_time_us{0};
  SourceFrame source_frame{-1};
  TaskIdentity task;

  /// Engagement overlay of THIS request, separate from `task`.  UNGUIDED_CONTINUATION carries
  /// exactly `FrozenCleanMask()`; KEYFRAME_INPAINTING carries that mask plus the selected
  /// complete future state rows (near row 24, and far row 38 when it is in range) already
  /// written into `clean_tokens`; VELOCITY_GUIDANCE carries the frozen measured mask like the
  /// unguided mode.  The future latent slices stay unknown in all three modes.
  DiffusionTaskMode guidance_mode{DiffusionTaskMode::UNGUIDED_CONTINUATION};
  VelocityGuidanceSpec velocity_guidance;  ///< active only for VELOCITY_GUIDANCE

  TokenWindow clean_tokens{};  ///< normalized 41x167: state rows 0..8, latent rows 0..7
  CleanMask clean_mask{};
  Conditioning conditioning{};  ///< current 99 conditioning
  TokenWindow initial_noise{};  ///< explicit 41x167 initial noise, owned by this request
  std::array<float, kScheduleLevels> alpha_bars{};  ///< frozen 1001-value schedule, owned

  /// Selected update rule for THIS request.  The worker dispatches on it and never substitutes
  /// one rule for the other: the DDIM path reads `alpha_bars`, the Euler x0 path reads
  /// `flow_grid`.  The producer copies both fields from the runtime config, so one request always
  /// names exactly one rule and its own description.
  SamplerMethod sampler_method{SamplerMethod::DDIM};

  /// Frozen flow ladder, present only for `EULER_X0`.  The payload carries the step count and
  /// the `steps + 1` levels; by contract `levels[0]` is the process maximum and `levels[steps]`
  /// is zero.  A DDIM request carries the default (empty, invalid) grid.  `valid` is not part of
  /// the payload: the worker derives the ladder from the pair and requires exact equality.
  FlowGrid flow_grid{};

  /// Inclusive action horizon: source_tick through source_tick + 32.
  SourceTick valid_from_tick{0};
  SourceTick valid_until_tick{0};
};

/// One completed planner inference.  `tokens` is the final normalized 41x167 window; the
/// owner extracts and denormalizes the latent rows before decoding.
struct PlannerResult
{
  RequestId request_id{kPendingRequestId};
  PolicyGeneration policy_generation{0};
  TrialGeneration trial_generation{0};
  SampleId source_sample_id{0};
  SourceTick source_tick{0};
  SourceTick valid_until_tick{0};
  MonotonicTimeUs produced_time_us{0};
  TokenWindow tokens{};
  bool success{false};
  std::string error;
};

/// One accepted plan with its source provenance.  `raw_latents` holds 33 denormalized rows:
/// the source row plus 32 generated future rows.  The owner selects only the row for the
/// current execution tick; it never predecodes or publishes future actions.
struct AcceptedPlan
{
  PlanId plan_id{0};
  RequestId request_id{kPendingRequestId};
  PolicyGeneration policy_generation{0};
  TrialGeneration trial_generation{0};
  SampleId source_sample_id{0};
  SourceTick source_tick{0};
  SourceTick valid_until_tick{0};
  MonotonicTimeUs source_time_us{0};
  SourceFrame source_frame{-1};
  TaskIdentity task;
  /// Engagement mode and velocity spec the accepted plan was denoised under.  A plan whose mode
  /// is not the current engagement mode is rejected, so a plan from a previous engagement can
  /// never become a command.
  DiffusionTaskMode guidance_mode{DiffusionTaskMode::UNGUIDED_CONTINUATION};
  VelocityGuidanceSpec velocity_guidance;
  LatentPlan raw_latents{};
};

/// One owner decode input: the selected raw latent row and the freshest measured
/// conditioning.  The decoder graph applies its learned conditioning normalizer itself.
struct DecodeRequest
{
  ExecutionId execution_id{kNoExecutionId};
  PolicyGeneration policy_generation{0};
  SampleId sample_id{0};
  SourceTick control_tick{0};
  RawLatent raw_latent{};       ///< selected row, exactly once denormalized upstream
  Conditioning conditioning{};  ///< fresh 99 measured conditioning
};

struct DecodeResult
{
  ExecutionId execution_id{kNoExecutionId};
  PolicyGeneration policy_generation{0};
  Action action{};
  bool success{false};
  std::string error;
};

/// Action-path acceptance receipt, returned by the command loop to the owner.  It retains
/// the exact execution id, generation, measurement sample and the raw (pre-action) state /
/// raw latent pair so history can be appended once on a matching success.
struct CommandReceipt
{
  ExecutionId execution_id{kNoExecutionId};
  PolicyGeneration policy_generation{0};
  TrialGeneration trial_generation{0};
  SampleId sample_id{0};
  MonotonicTimeUs capture_time_us{0};
  SourceFrame source_frame{0};
  std::string segment_id;
  SourceTick control_tick{0};
  WorldState raw_pre_action_state{};  ///< measured state before the action was committed
  RawLatent raw_latent{};             ///< raw latent that was decoded for this action
  bool accepted{false};
  std::string detail;
};

// ---------------------------------------------------------------------------
// Callback seams (keep ORT out of these common types)
// ---------------------------------------------------------------------------

/// Owner decoder call: raw latent + measured conditioning -> 31 actions.  Production binds
/// the real CPU ORT decoder; deterministic runtime tests bind a pure function.
using DecodeCall = std::function<bool(const RawLatent& latent, const Conditioning& conditioning,
                                      Action* action, std::string* error)>;

/// Denoiser call: noisy tokens + per-row step ids -> x0 prediction.  Production binds the
/// real CPU ORT denoiser inside the planner worker; tests bind a deterministic function.
using DenoiserCall = std::function<bool(const TokenWindow& tokens, const StepIds& step_ids,
                                        TokenWindow* x0_hat, std::string* error)>;

/// Monotonic clock seam.  `source_time_us` and this clock share one monotonic domain.
using MonotonicClockUs = std::function<MonotonicTimeUs()>;

}  // namespace x2::d5
