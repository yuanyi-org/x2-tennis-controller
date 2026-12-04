#pragma once

// P0 frozen declarations for the D5 numerical seam: hybrid packing, statistics-only
// normalization, clean masking, the 20-update DDIM sampler, the bounded Euler x0 flow sampler
// and the CPU ONNX Runtime model wrappers.
//
// No ONNX Runtime header is exposed here: every model wrapper is a PImpl.  The numerics
// implementation (src/diffusion_numerics.cc) opens the strict named float32/int64
// signatures; tests may bind the DenoiserCall / DecodeCall seams directly.
//
// Frozen conventions this header encodes (never re-derive them):
//   - world_to_hybrid rebases around the current row's root yaw, or around one frozen frame for a
//     whole plan-chaining engagement (see `Pack`, `HybridRebaseFrame`);
//   - body positions/velocities subtract the SAME row's root before that row's yaw
//     rotation; root linear position/velocity subtract the current row then rotate;
//   - root angular velocity rotates without subtraction;
//   - root Rot6D is the first matrix column then the second column (do NOT reuse the VAE
//     anchor-error Rot6D field order, which is different);
//   - root quaternion is wxyz, finite and non-degenerate;
//   - state and latent normalize separately with frozen statistics and no matrix.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_flow_grid.h"
#include "x2_rl_deploy_controller/diffusion_types.h"
#include "x2_rl_deploy_controller/ort_provider_config.h"

namespace x2::d5 {

// ---------------------------------------------------------------------------
// Statistics-only normalization
// ---------------------------------------------------------------------------

/// Population feature statistics loaded from the bundle's bounded stats artifact.
/// Means are finite; standard deviations are finite and at least the frozen 1e-6 floor.
/// Keep source statistics in float64 and cast only normalized graph tensors to float32.
struct FeatureStats
{
  std::vector<double> mean;
  std::vector<double> std;
  bool valid{false};
};

/// Separate state (135) and latent (32) statistics.  There is no projection matrix and no
/// pseudoinverse: any persisted matrix field is checked for identity only and never applied.
struct StateLatentStats
{
  FeatureStats state;
  FeatureStats latent;
  std::string statistics_sha256;
  bool valid{false};
};

bool ParseStateLatentStats(const std::string& stats_json_bytes, StateLatentStats* stats, std::string* error);

// ---------------------------------------------------------------------------
// Hybrid window packing
// ---------------------------------------------------------------------------

/// Normalized token window plus its clean mask and retained world context.
struct HybridWindow
{
  TokenWindow tokens{};  ///< normalized state135 then normalized latent32 per row
  CleanMask mask{};
  WorldFrameContext context{};
};

/// The single frozen clean mask: rows 0..8 state clean, rows 0..7 latent clean.
CleanMask FrozenCleanMask();

/// The frozen clean mask with the eight past rows treated as absent: state rows 0..7 and
/// latent rows 0..7 lose the clean bit, so their content comes from the request's initial
/// noise at the highest diffusion level instead of from a packed token.  The current measured
/// state row stays clean.
///
/// This is the training history fill.  mjlab's history dropout sets both `k_state` and
/// `k_latent` to `training_k` (1000) for the first `current_index` rows and then applies the
/// forward diffusion there, so a dropped history row reaches the model as independent noise at
/// level 1000, not as an exact zero token.  See `mjlab.tasks.tracking.diffusion.trainer`
/// (`history_state_dropout_probability`).
CleanMask FrozenUnknownHistoryCleanMask();

/// Validate one request's clean mask against the frozen block rules, for one request mode:
///   - every required measured row stays clean (state rows 0..8, latent rows 0..7);
///   - no future latent row may be fixed (rows 8..40 stay generated);
///   - an UNGUIDED_CONTINUATION request must carry exactly `FrozenCleanMask()`;
///   - a VELOCITY_GUIDANCE request must carry exactly `FrozenCleanMask()` as well: the cost
///     guides generated rows, so no future state row may be fixed;
///   - a KEYFRAME_INPAINTING request may additionally fix complete future STATE rows.
/// An unsupported mode is rejected.  The mask is per row and per block, so a fixed future
/// state row is always a complete 135-value slice.  The sampler and the planner worker call
/// this single implementation; neither of them knows the 16/30 offsets.
///
/// `allow_unknown_history` additionally accepts exactly `FrozenUnknownHistoryCleanMask()`,
/// the training history fill.  It is off by default, so every existing caller keeps the
/// measured history rule.  A partly cleared history prefix is accepted: no training window held a
/// mixed prefix, but refusing it would make the mixed condition impossible to run and therefore
/// impossible to measure.  A cleared current row and a fixed generated future latent row stay
/// refused.
bool ValidateRequestCleanMask(const CleanMask& mask, DiffusionTaskMode mode, std::string* error,
                              bool allow_unknown_history = false);

/// The rebase frame of one packed window: the current row's root position, yaw and linear
/// velocity at the float64 precision the packer uses internally.  `Pack` writes it, and the
/// guidance request conditions its keyframe target rows with the same frame, so the measured
/// prefix and the fixed future rows can never disagree about the world-to-hybrid convention.
/// A caller that passes a frozen frame gets that same struct back instead of the current row's
/// frame: it is then the one frame every row of the window was packed against.
struct HybridRebaseFrame
{
  double position[3]{0.0, 0.0, 0.0};
  double yaw{0.0};
  double linear_velocity[3]{0.0, 0.0, 0.0};
};

/// One flag per measured-history row.  A set entry marks an ABSENT pair: the past row has no
/// measured state and no latent.  `Pack` skips that row's validation (including the
/// non-degenerate quaternion rule, which an absent row cannot satisfy) and writes the exact
/// raw-zero token instead of deriving one from a placeholder state:
///   state part  = (0 - state_mean) / state_std
///   latent part = (0 - latent_mean) / latent_std
/// This is the closed-loop reference behaviour: the unavailable prefix of the window carries
/// zeros, and the frozen clean mask already treats rows 0..8 as observed.  Only rows 0..7 may
/// be marked; row kCurrentRow is always the live measured state.
using SyntheticRowMask = std::array<std::uint8_t, kStateHistoryRows>;

/// A mask with no absent rows: every measured row is real.  The default for `Pack`.
inline SyntheticRowMask NoSyntheticRows() { return SyntheticRowMask{}; }

/// True when the mask marks at least one absent row.  Evidence and tests only.
inline bool HasSyntheticRows(const SyntheticRowMask& mask)
{
  for (std::uint8_t flag : mask) {
    if (flag != 0) return true;
  }
  return false;
}

/// Statistics-only packer.  `Pack` validates the 9 measured rows and 8 raw latents, builds
/// the 135-D hybrid state per row (current-row yaw rebase), normalizes state and latent
/// separately, and writes the 41x167 window.  Row 8 latent and rows 9..40 stay unknown.
/// Fixed (unknown) entries start at zero and use step id zero.
///
/// `synthetic_rows` (optional) names absent past rows; see `SyntheticRowMask`.  It changes
/// nothing else: the current row still supplies the world-frame context, the clean mask is
/// unchanged, and rows 9..40 stay unknown.
///
/// `frozen_rebase` (optional) replaces the frame the rows are packed against: every measured row
/// is then expressed in that one frame instead of the current row's, `rebase_frame` reports it,
/// and the retained world context is that frame too, so the window still inverts to the world rows
/// it was built from.  A plan-chaining engagement passes the frame captured at its first request,
/// so a row copied from one plan into the next keeps the same root block.  The 135-D convention
/// itself does not change: the same 15 root dims are expressed against another origin and yaw, and
/// the 120 body dims are frame-free, because each row is packed against its own root and yaw.
/// The null default keeps the current-row frame, which is the behaviour of every other caller.
class HybridStatePacker
{
 public:
  HybridStatePacker();
  ~HybridStatePacker();
  HybridStatePacker(HybridStatePacker&&) noexcept;
  HybridStatePacker& operator=(HybridStatePacker&&) noexcept;
  HybridStatePacker(const HybridStatePacker&) = delete;
  HybridStatePacker& operator=(const HybridStatePacker&) = delete;

  bool Init(const StateLatentStats& stats, std::string* error);

  bool Pack(const WorldStateHistory& measured_states, const RawLatentHistory& latent_history,
            const Conditioning& conditioning, HybridWindow* window, std::string* error,
            const SyntheticRowMask* synthetic_rows = nullptr,
            HybridRebaseFrame* rebase_frame = nullptr,
            const HybridRebaseFrame* frozen_rebase = nullptr) const;

  /// Normalize ONE world-frame state row against a packed window's rebase frame and return the
  /// exact normalized 135-state slice `Pack` would write for it (float64 hybrid, one final
  /// float32 cast).  The guidance request conditions its keyframe target rows with this, so
  /// there is exactly one implementation of the world-to-hybrid convention for measured and
  /// target rows.
  bool NormalizeWorldStateRow(const WorldState& row, const HybridRebaseFrame& rebase,
                              HybridState* normalized, std::string* error) const;

  bool NormalizeState(const HybridState& state, HybridState* normalized, std::string* error) const;
  bool NormalizeLatent(const RawLatent& latent, RawLatent* normalized, std::string* error) const;
  /// Denormalize the selected latent exactly once before decoding.  Never apply it twice.
  bool DenormalizeLatent(const RawLatent& normalized, RawLatent* latent, std::string* error) const;

  /// Inverse of `NormalizeState`: one 135-D normalized token row back to physical hybrid units.
  /// Used by the closed-loop pose comparison, which must score in metres and radians: a distance
  /// in normalized space is weighted by 1/std and the root channels have a std near the floor.
  bool DenormalizeState(const HybridState& normalized, HybridState* state, std::string* error) const;

  /// Inverse of the current-row yaw rebase, using the context retained by `Pack`.
  bool HybridToWorld(const HybridState& hybrid, const WorldFrameContext& context,
                     WorldState* out, std::string* error) const;

  /// The frozen statistics this packer was initialized with.  The velocity-guidance request
  /// reads the mean/std of the planar root channels from the same packer that produced the
  /// window, so the cost and the token normalization cannot disagree.  A packer that has not
  /// been initialized returns an invalid statistics object.
  const StateLatentStats& Statistics() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// Frozen schedule and DDIM sampler
// ---------------------------------------------------------------------------

/// Frozen sampler grid.  `alpha_bar` holds exactly 1001 values indexed 0..1000.  The update
/// grid is 1000 -> 950 -> ... -> 50 -> 0: 20 deterministic updates with eta 0 and no
/// denoiser call at level zero.
struct DiffusionSchedule
{
  std::array<float, kScheduleLevels> alpha_bar{};
  std::array<int, kDdimUpdates> source_levels{};
  std::array<int, kDdimUpdates> destination_levels{};
  bool valid{false};
};

bool BuildFrozenSchedule(const std::array<float, kScheduleLevels>& alpha_bar, DiffusionSchedule* schedule,
                         std::string* error);

struct SamplerConditions
{
  TokenWindow clean_tokens{};  ///< measured state rows plus the 8 clean latent rows
  CleanMask clean_mask{};
  /// Mode the request was conditioned under.  It selects the mask rule only: the sampler
  /// contains no menu ids and no 16/30 offsets.
  DiffusionTaskMode task_mode{DiffusionTaskMode::UNGUIDED_CONTINUATION};
  /// Root-velocity reconstruction-guidance overlay of this request.  Active only for
  /// `VELOCITY_GUIDANCE`; both samplers then apply one closed-form update between the x0
  /// prediction and the frozen jump.  An inactive spec is an exact no-op and a zero strength
  /// writes no token, so the unguided sampler stays bit-identical.
  VelocityGuidanceSpec velocity_guidance{};
};

struct DdimDiagnostics
{
  int denoiser_calls{0};
  int jumps{0};
  std::array<int, kDdimUpdates> source_ids_seen{};
  int final_index{0};
};

/// Exactly 20 DDIM x0 jumps.  `initial_noise` is owned by the caller and supplied explicitly
/// for cross-language parity (never reinterpret a Torch generator state).  The request's own
/// validated `clean_mask` drives the step ids, the per-update clamps and the final restore:
/// a fixed entry keeps step id zero and is restored from `conditions.clean_tokens` after every
/// update, including the final one.  A future latent row is never fixed.
bool RunDdimSampler(const DenoiserCall& denoiser, const DiffusionSchedule& schedule,
                    const SamplerConditions& conditions, const TokenWindow& initial_noise,
                    TokenWindow* tokens_out, DdimDiagnostics* diagnostics, std::string* error);

/// One discarded denoiser call on an all-zero window and all-zero step ids, used to pay the
/// device-side kernel compilation the first time the graph runs on an accelerator.  A CUDA
/// execution provider that has no entry for the local device compiles the graph's embedded PTX
/// to SASS during the first execution and stores the result in the driver's compute cache; on a
/// machine that has never run the graph this costs tens of seconds.  The planner worker calls
/// this while the controller starts, before any policy is engaged, so that cost is never charged
/// to the D5 warmup bound.  The prediction is discarded and the output is checked for finiteness
/// only.  It runs exactly one real inference: nothing here fabricates planner or history state.
bool RunDenoiserWarmCall(const DenoiserCall& denoiser, std::string* error);

// ---------------------------------------------------------------------------
// Flow-matching (x0 Euler) sampler
// ---------------------------------------------------------------------------
//
// The sampler selector (`SamplerMethod`, `SamplerMethodName`), the frozen step bound
// (`kMaxFlowUpdates`) and the uniform grid (`FlowGrid`, `BuildFlowGrid`) live in
// `diffusion_flow_grid.h`: they are pure, ORT-free value types shared with the descriptor and the
// request payload.  This header owns only the sampler that runs the grid.

/// Observable result of one flow sampling run.  `source_ids_seen[i]` is the source level of
/// update `i`; the array is sized `kMaxFlowUpdates` because there is one denoiser call per
/// update.  A completed run reports `denoiser_calls == updates == grid.steps` and
/// `final_level == 0`.
struct FlowDiagnostics
{
  SamplerMethod method{SamplerMethod::EULER_X0};
  int denoiser_calls{0};
  int updates{0};
  std::array<int, kMaxFlowUpdates> source_ids_seen{};
  int final_level{0};
};

/// Bounded Euler x0 loop over a validated `grid`.  `initial_noise` is owned by the caller and
/// supplied explicitly for cross-language parity.  The request's own validated `clean_mask`
/// drives the step ids and the per-update restore: a fixed entry keeps step id zero and is
/// restored from `conditions.clean_tokens` after the initial mask application and after EVERY
/// update, exactly as the DDIM sampler does, including after the final one.  A generated future
/// latent row is never fixed.
///
/// The update is evaluated in float32 in the mjlab order,
/// `ratio = (destination / scale) / (source / scale)` and then
/// `stepped = ratio * sample + (1 - ratio) * x0_hat`, with `scale = (float) grid.max_level`.
/// The two divisions by the same scale are required: the single division `destination / source`
/// rounds differently for some level pairs.  There is no `destination == 0` special case; the
/// general expression returns `x0_hat` exactly there because the ratio is exactly zero.
///
/// Fail closed: an invalid or malformed grid, an empty denoiser, a null output, non-finite
/// clean tokens or initial noise, an invalid request mask, a denoiser failure, non-finite
/// predicted tokens, `source <= 0` or `destination >= source` all leave the output untouched
/// and set `error`.  The denoiser is therefore never called at source level zero.
bool RunEulerFlowSampler(const DenoiserCall& denoiser, const FlowGrid& grid,
                         const SamplerConditions& conditions, const TokenWindow& initial_noise,
                         TokenWindow* tokens_out, FlowDiagnostics* diagnostics, std::string* error);

// ---------------------------------------------------------------------------
// CPU ONNX Runtime model wrappers (the D5 denoiser may select the controller-configured
// TensorRT/CUDA provider through the factory; the encoder and decoder remain CPU).
// ---------------------------------------------------------------------------

/// Denoiser: float32 noisy_tokens[1,41,167] and int64 step_ids[1,41,2] -> x0_hat.
/// Production constructs this only inside the planner worker process, after exec.
class DenoiserModel
{
 public:
  ~DenoiserModel();
  DenoiserModel(DenoiserModel&&) noexcept;
  DenoiserModel& operator=(DenoiserModel&&) noexcept;
  DenoiserModel(const DenoiserModel&) = delete;
  DenoiserModel& operator=(const DenoiserModel&) = delete;

  static std::unique_ptr<DenoiserModel> CreateFromBytes(const std::vector<unsigned char>& onnx_bytes,
                                                        const OrtExecutionProviderConfig& provider,
                                                        std::string* error);
  static std::unique_ptr<DenoiserModel> CreateFromBytes(const std::vector<unsigned char>& onnx_bytes,
                                                        std::string* error);
  bool Run(const TokenWindow& tokens, const StepIds& step_ids, TokenWindow* x0_hat, std::string* error) const;

 private:
  DenoiserModel();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Deployment decoder: raw latent[1,32] + conditioning[1,99] -> output named `action`.
/// The graph applies its own learned conditioning normalizer; add no second normalizer.
class DecoderModel
{
 public:
  ~DecoderModel();
  DecoderModel(DecoderModel&&) noexcept;
  DecoderModel& operator=(DecoderModel&&) noexcept;
  DecoderModel(const DecoderModel&) = delete;
  DecoderModel& operator=(const DecoderModel&) = delete;

  static std::unique_ptr<DecoderModel> CreateFromBytes(const std::vector<unsigned char>& onnx_bytes,
                                                      std::string* error);
  bool Run(const RawLatent& latent, const Conditioning& conditioning, Action* action, std::string* error) const;

 private:
  DecoderModel();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Bootstrap encoder from the SAME frozen mixed-10k VAE: reference[1,reference_dim] ->
/// deterministic mean latent[1,32].  Used only while the reference motion is active.  The
/// reference width is the loaded VAE contract's `reference_dim`, never a constant: this is the
/// one place that binds the encoder graph's declared input width to it, and `Encode` refuses a
/// buffer whose width disagrees with that graph.
class BootstrapEncoderModel
{
 public:
  ~BootstrapEncoderModel();
  BootstrapEncoderModel(BootstrapEncoderModel&&) noexcept;
  BootstrapEncoderModel& operator=(BootstrapEncoderModel&&) noexcept;
  BootstrapEncoderModel(const BootstrapEncoderModel&) = delete;
  BootstrapEncoderModel& operator=(const BootstrapEncoderModel&) = delete;

  /// `reference_dim` is the loaded contract's declared encoder reference width.  The graph's own
  /// declared input width must equal it, or no session is created.
  static std::unique_ptr<BootstrapEncoderModel> CreateFromBytes(const std::vector<unsigned char>& onnx_bytes,
                                                               int reference_dim, std::string* error);
  /// `reference` is `reference_width` floats staged in a `BootstrapEncoderInput`; the width must
  /// be the one this model was created for, so a short buffer is refused, never read.
  bool Encode(const BootstrapEncoderInput& reference, std::size_t reference_width, RawLatent* latent,
              std::string* error) const;

 private:
  BootstrapEncoderModel();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Factory seam used by the planner worker.  Production builds the real ORT denoiser from the
/// bundle bytes; deterministic tests supply a synthetic DenoiserCall.  There is no production
/// fallback: a failing factory faults the lifecycle.
using DenoiserFactory = std::function<bool(const std::vector<unsigned char>& onnx_bytes, DenoiserCall* out,
                                           std::string* error)>;

/// Real-ORT factory.  Concrete callers may pass the controller-selected provider for the
/// denoiser.  The no-argument overload remains the CPU default used by numerical tests.
DenoiserFactory MakeOrtDenoiserFactory(const OrtExecutionProviderConfig& provider);
DenoiserFactory MakeOrtDenoiserFactory();

}  // namespace x2::d5
