// Scaffolding shared by the bounded, ROS-free D5 runtime tests: lifecycle, bounded
// latest-request-wins scheduling, current-tick decoding, receipt-controlled history, reset/switch
// semantics, the one framing protocol and exact spawned-worker cleanup.  Each of the six
// translation units of the suite includes this header; every helper below is `inline`, so the
// suite links one copy of each.
//
// Determinism: every scheduler and lifecycle assertion is driven by an in-process fake executor
// whose completion order the test controls.  Only the spawned-worker cases fork the real fixture
// process (tests/diffusion_planner_fixture.cc) to prove real fork/exec framing and exact cleanup.
//
// The suite deliberately does NOT link src/diffusion_numerics.cc: the numerics lane arrives
// later, so this header provides the test-only stub of the frozen HybridStatePacker that the
// runtime seam calls (Pack and DenormalizeLatent), plus minimal deterministic implementations of
// the remaining frozen methods so the binary links.

#ifndef X2_RL_DEPLOY_CONTROLLER_TESTS_DIFFUSION_RUNTIME_HARNESS_H
#define X2_RL_DEPLOY_CONTROLLER_TESTS_DIFFUSION_RUNTIME_HARNESS_H

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <poll.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_guidance.h"
#include "x2_rl_deploy_controller/diffusion_numerics.h"
#include "x2_rl_deploy_controller/diffusion_runtime.h"

#include "test_support.h"

// ---------------------------------------------------------------------------
// Test-only state packer (frozen numerics interface, implemented only in this test)
// ---------------------------------------------------------------------------
namespace x2::d5 {

/// Test-only record of the frame the runtime hands this stub packer.  A case cannot see the
/// owner's engagement frame directly, so `Pack` reports it here: `had_frozen` says the runtime
/// passed a frozen frame, `frozen` is that frame, and `reported` is the frame `Pack` reported
/// back, which is the frame the request's measured rows, its guidance target rows and its world
/// context are packed against.
struct StubPackTrace
{
  int calls{0};
  bool had_frozen{false};
  HybridRebaseFrame frozen{};
  HybridRebaseFrame reported{};
};
inline StubPackTrace stub_pack_trace;

// ---------------------------------------------------------------------------
//
// Documented stub convention used by these tests (the numerics implementation is a separate
// lane and is not linked here):
//   Pack:            state block channel c of row r = (row_value(r, c) - state_mean[c]) /
//                    state_std[c], where row_value(r, c) is root_position[c] for c < 3 and 0
//                    otherwise; latent block rows 0..7 = (latent - latent_mean)/latent_std.
//                    A row marked in the synthetic mask holds no state and no latent, so its
//                    token is the raw-zero token (0 - mean)/std instead, and it is neither
//                    validated nor read.  The current row can never be marked.
//   NormalizeRow:    the same single-row rule Pack applies to a measured row, with the frame
//                    ignored (this stub has no yaw rebase).  A guided keyframe target row is
//                    therefore packed exactly like a measured row here, and the rebase frame is
//                    still reported so the runtime path is identical.
//   Denormalize:     raw = normalized * latent_std + latent_mean.
// With the statistics used in MakeStats() (state 0/1, latent 1/2) the packed state markers are
// the raw root positions and the denormalized latent is `2 * normalized + 1`.
// The remaining frozen methods are minimal deterministic implementations so the test binary
// links without src/diffusion_numerics.cc; the runtime seam never calls them.
//
// These definitions cannot be `inline`: the only caller of `Pack` is the production translation
// unit (src/diffusion_runtime.cc), which does not include this header, so no test translation unit
// would emit them.  Exactly one test translation unit compiles them, and that unit defines
// X2_DIFFUSION_RUNTIME_TEST_STUB_PACKER before including this header
// (tests/diffusion_runtime_tests_main.cc).

#ifdef X2_DIFFUSION_RUNTIME_TEST_STUB_PACKER

struct HybridStatePacker::Impl
{
  bool initialized{false};
  x2::d5::StateLatentStats stats;
};

HybridStatePacker::HybridStatePacker() : impl_(new Impl()) {}

HybridStatePacker::~HybridStatePacker() = default;

HybridStatePacker::HybridStatePacker(HybridStatePacker&&) noexcept = default;

HybridStatePacker& HybridStatePacker::operator=(HybridStatePacker&&) noexcept = default;

bool HybridStatePacker::Init(const x2::d5::StateLatentStats& stats, std::string* error)
{
  const bool shapes_ok = stats.valid && stats.state.mean.size() == static_cast<std::size_t>(kStateDim) &&
                         stats.state.std.size() == static_cast<std::size_t>(kStateDim) &&
                         stats.latent.mean.size() == static_cast<std::size_t>(kLatentDim) &&
                         stats.latent.std.size() == static_cast<std::size_t>(kLatentDim);
  if (!shapes_ok) {
    if (error != nullptr) *error = "the test packer requires valid 135/32 statistics";
    return false;
  }
  impl_->stats = stats;
  impl_->initialized = true;
  return true;
}

const x2::d5::StateLatentStats& HybridStatePacker::Statistics() const
{
  // The stub always owns an Impl; the static default keeps the reference well-formed for an
  // uninitialized packer, exactly like the numerics lane.
  static const x2::d5::StateLatentStats kUninitialized;
  return impl_ ? impl_->stats : kUninitialized;
}

bool HybridStatePacker::Pack(const WorldStateHistory& measured_states,
                             const RawLatentHistory& latent_history, const Conditioning&,
                             HybridWindow* window, std::string* error,
                             const SyntheticRowMask* synthetic_rows,
                             HybridRebaseFrame* rebase_frame,
                             const HybridRebaseFrame* frozen_rebase) const
{
  ++stub_pack_trace.calls;
  stub_pack_trace.had_frozen = frozen_rebase != nullptr;
  if (frozen_rebase != nullptr) stub_pack_trace.frozen = *frozen_rebase;
  if (window == nullptr) {
    if (error != nullptr) *error = "the test packer needs a window target";
    return false;
  }
  if (!impl_->initialized) {
    if (error != nullptr) *error = "the test packer is not initialized";
    return false;
  }
  const SyntheticRowMask no_synthetic = NoSyntheticRows();
  const SyntheticRowMask& synthetic = synthetic_rows != nullptr ? *synthetic_rows : no_synthetic;
  if (synthetic[kCurrentRow] != 0) {
    if (error != nullptr) *error = "the current row cannot be absent: it is the live measured state";
    return false;
  }
  const x2::d5::FeatureStats& state_stats = impl_->stats.state;
  const x2::d5::FeatureStats& latent_stats = impl_->stats.latent;
  HybridWindow built;
  built.mask = CleanMask{};
  for (int row = 0; row < kWindowRows; ++row) {
    built.mask.state_clean[static_cast<std::size_t>(row)] =
        (row <= kCurrentRow) ? std::uint8_t{1} : std::uint8_t{0};
    built.mask.latent_clean[static_cast<std::size_t>(row)] =
        (row < kPastSteps) ? std::uint8_t{1} : std::uint8_t{0};
  }
  for (int row = 0; row <= kCurrentRow; ++row) {
    if (synthetic[static_cast<std::size_t>(row)] != 0) {
      for (int column = 0; column < kStateDim; ++column) {
        built.tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] =
            (0.0f - state_stats.mean[static_cast<std::size_t>(column)]) /
            state_stats.std[static_cast<std::size_t>(column)];
      }
      continue;
    }
    const WorldState& state = measured_states[static_cast<std::size_t>(row)];
    for (int column = 0; column < kStateDim; ++column) {
      const float raw = (column < 3) ? state.root_position[static_cast<std::size_t>(column)] : 0.0f;
      built.tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] =
          (raw - state_stats.mean[static_cast<std::size_t>(column)]) /
          state_stats.std[static_cast<std::size_t>(column)];
    }
  }
  for (int row = 0; row < kPastSteps; ++row) {
    if (synthetic[static_cast<std::size_t>(row)] != 0) {
      for (int column = 0; column < kLatentDim; ++column) {
        built.tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(kStateDim + column)] =
            (0.0f - latent_stats.mean[static_cast<std::size_t>(column)]) /
            latent_stats.std[static_cast<std::size_t>(column)];
      }
      continue;
    }
    for (int column = 0; column < kLatentDim; ++column) {
      const float raw = latent_history[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
      built.tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(kStateDim + column)] =
          (raw - latent_stats.mean[static_cast<std::size_t>(column)]) /
          latent_stats.std[static_cast<std::size_t>(column)];
    }
  }
  if (rebase_frame != nullptr) {
    // The stub packs no yaw into the tokens (see `NormalizeWorldStateRow`), but it reports the
    // measured row's real root yaw, so a per_plan plan-chaining retarget exercises the same
    // rotation the real packer applies.  A frozen frame is reported back unchanged, as the real
    // packer does: every row of the request was then packed against that one frame.
    if (frozen_rebase != nullptr) {
      *rebase_frame = *frozen_rebase;
    } else {
      const auto& q = measured_states[kCurrentRow].root_quaternion_wxyz;
      const double r10 = 2.0 * (static_cast<double>(q[1]) * static_cast<double>(q[2]) +
                                static_cast<double>(q[3]) * static_cast<double>(q[0]));
      const double r00 =
          1.0 - 2.0 * (static_cast<double>(q[2]) * static_cast<double>(q[2]) +
                       static_cast<double>(q[3]) * static_cast<double>(q[3]));
      rebase_frame->yaw = std::atan2(r10, r00);
      for (int axis = 0; axis < 3; ++axis) {
        rebase_frame->position[axis] = measured_states[kCurrentRow].root_position[static_cast<std::size_t>(axis)];
        rebase_frame->linear_velocity[axis] =
            measured_states[kCurrentRow].root_linear_velocity[static_cast<std::size_t>(axis)];
      }
    }
    stub_pack_trace.reported = *rebase_frame;
  }
  *window = built;
  return true;
}

bool HybridStatePacker::NormalizeWorldStateRow(const WorldState& row, const HybridRebaseFrame&,
                                               HybridState* normalized, std::string* error) const
{
  // Stub convention (see the file header): the raw root position, no rebase and no yaw.  The
  // real numerics lane owns the world-to-hybrid equations; this stub only has to be
  // deterministic and to match the Pack convention above, so a guided target row and a measured
  // row are packed the same way here.
  if (normalized == nullptr) {
    if (error != nullptr) *error = "the test packer needs a normalized row target";
    return false;
  }
  if (!impl_->initialized) {
    if (error != nullptr) *error = "the test packer is not initialized";
    return false;
  }
  for (int column = 0; column < kStateDim; ++column) {
    const float raw = (column < 3) ? row.root_position[static_cast<std::size_t>(column)] : 0.0f;
    (*normalized)[static_cast<std::size_t>(column)] =
        (raw - impl_->stats.state.mean[static_cast<std::size_t>(column)]) /
        impl_->stats.state.std[static_cast<std::size_t>(column)];
  }
  return true;
}

bool HybridStatePacker::NormalizeState(const x2::d5::HybridState& state,
                                       x2::d5::HybridState* normalized, std::string* error) const
{
  if (normalized == nullptr) {
    if (error != nullptr) *error = "the test packer needs a normalization target";
    return false;
  }
  for (int index = 0; index < kStateDim; ++index) {
    (*normalized)[static_cast<std::size_t>(index)] =
        (state[static_cast<std::size_t>(index)] - impl_->stats.state.mean[static_cast<std::size_t>(index)]) /
        impl_->stats.state.std[static_cast<std::size_t>(index)];
  }
  return true;
}

bool HybridStatePacker::DenormalizeState(const x2::d5::HybridState& normalized,
                                         x2::d5::HybridState* state, std::string* error) const
{
  if (state == nullptr) {
    if (error != nullptr) *error = "the test packer needs a state denormalization target";
    return false;
  }
  for (int index = 0; index < kStateDim; ++index) {
    (*state)[static_cast<std::size_t>(index)] =
        normalized[static_cast<std::size_t>(index)] *
            impl_->stats.state.std[static_cast<std::size_t>(index)] +
        impl_->stats.state.mean[static_cast<std::size_t>(index)];
  }
  return true;
}

bool HybridStatePacker::NormalizeLatent(const RawLatent& latent, RawLatent* normalized,
                                        std::string* error) const
{
  if (normalized == nullptr) {
    if (error != nullptr) *error = "the test packer needs a normalization target";
    return false;
  }
  for (int index = 0; index < kLatentDim; ++index) {
    (*normalized)[static_cast<std::size_t>(index)] =
        (latent[static_cast<std::size_t>(index)] - impl_->stats.latent.mean[static_cast<std::size_t>(index)]) /
        impl_->stats.latent.std[static_cast<std::size_t>(index)];
  }
  return true;
}

bool HybridStatePacker::DenormalizeLatent(const RawLatent& normalized, RawLatent* latent,
                                          std::string* error) const
{
  if (latent == nullptr) {
    if (error != nullptr) *error = "the test packer needs a denormalization target";
    return false;
  }
  for (int index = 0; index < kLatentDim; ++index) {
    const float value = normalized[static_cast<std::size_t>(index)];
    if (!std::isfinite(value)) {
      if (error != nullptr) *error = "the test packer refuses a non-finite normalized latent";
      return false;
    }
    (*latent)[static_cast<std::size_t>(index)] =
        value * impl_->stats.latent.std[static_cast<std::size_t>(index)] +
        impl_->stats.latent.mean[static_cast<std::size_t>(index)];
  }
  return true;
}

bool HybridStatePacker::HybridToWorld(const x2::d5::HybridState&, const x2::d5::WorldFrameContext&,
                                      WorldState* out, std::string* error) const
{
  if (out == nullptr) {
    if (error != nullptr) *error = "the test packer needs a world-state target";
    return false;
  }
  *out = WorldState{};
  return true;
}

#endif  // X2_DIFFUSION_RUNTIME_TEST_STUB_PACKER

}  // namespace x2::d5

namespace {

using x2_test::failures;

// The two assertion forms this suite adds to the shared CHECK: an integer equality that prints
// both values, and a status equality that names the observed status.
#define CHECK_EQ(actual, expected) X2_TEST_CHECK_EQ_AS_LONG_LONG(actual, expected)

#define CHECK_STATUS(actual_status, expected_status)                                     \
  do {                                                                                  \
    const x2::d5::DiffusionStatus actual_value = (actual_status);                        \
    if (actual_value != (expected_status)) {                                             \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": status "                 \
                << x2::d5::DiffusionStatusName(actual_value) << " != " #expected_status  \
                << "\n";                                                                 \
      ++x2_test::failure_count;                                                          \
    }                                                                                   \
  } while (false)

using x2::d5::AcceptedPlan;
using x2::d5::Action;
using x2::d5::CleanMask;
using x2::d5::CommandReceipt;
using x2::d5::Conditioning;
using x2::d5::DecodeCall;
using x2::d5::DiffusionLifecycle;
using x2::d5::DiffusionOwnerRuntime;
using x2::d5::DiffusionRuntimeConfig;
using x2::d5::DiffusionStatus;
using x2::d5::DiffusionStepResult;
using x2::d5::ExecutionId;
using x2::d5::HybridRebaseFrame;
using x2::d5::HybridStatePacker;
using x2::d5::HybridWindow;
using x2::d5::kActionDim;
using x2::d5::kConditioningDim;
using x2::d5::kCurrentRow;
using x2::d5::kFutureSteps;
using x2::d5::kLatentDim;
using x2::d5::kPastSteps;
using x2::d5::kPlanRows;
using x2::d5::kScheduleLevels;
using x2::d5::kStateDim;
using x2::d5::kTokenDim;
using x2::d5::kWindowRows;
using x2::d5::FlowGrid;
using x2::d5::MonotonicTimeUs;
using x2::d5::ObservationIdentity;
using x2::d5::PlannerExecutor;
using x2::d5::PlannerRequest;
using x2::d5::PlannerResult;
using x2::d5::PolicyGeneration;
using x2::d5::RawLatent;
using x2::d5::RawLatentHistory;
using x2::d5::RequestNoiseGenerator;
using x2::d5::RequestRngState;
using x2::d5::SampleId;
using x2::d5::SourceFrame;
using x2::d5::SourceTick;
using x2::d5::SpawnedPlannerExecutor;
using x2::d5::TokenWindow;
using x2::d5::TrialGeneration;
using x2::d5::WarmupReport;
using x2::d5::WorkerMessageKind;
using x2::d5::WorldState;
using x2::d5::WorldStateHistory;

// ---------------------------------------------------------------------------
// Deterministic fake executor
// ---------------------------------------------------------------------------

class FakeExecutor : public PlannerExecutor
{
 public:
  bool auto_complete{true};
  bool fail_submit{false};
  bool fail_poll{false};
  bool report_closed{false};
  bool report_alive{false};
  bool confirm_shutdown{true};
  std::vector<PlannerRequest> submitted;
  std::vector<PlannerResult> queued;
  int shutdown_calls{0};

  /// Default planner behaviour: one valid 33-row plan derived from the request.
  bool Submit(const PlannerRequest& request, std::string* error) override
  {
    if (fail_submit) {
      if (error != nullptr) *error = "synthetic planner submit failure";
      return false;
    }
    submitted.push_back(request);
    if (auto_complete) queued.push_back(MakePlannerResult(request));
    return true;
  }

  bool Poll(std::vector<PlannerResult>* results, std::string* error) override
  {
    if (fail_poll) {
      if (error != nullptr) *error = "synthetic planner poll failure";
      return false;
    }
    if (results != nullptr) {
      for (const PlannerResult& result : queued) results->push_back(result);
    }
    queued.clear();
    return true;
  }

  bool RequestShutdown(std::string* error) override
  {
    (void)error;
    ++shutdown_calls;
    if (confirm_shutdown) {
      report_closed = true;
      report_alive = false;
      return true;
    }
    // Simulates a worker that did not exit: the owner must report the real fields.
    report_closed = false;
    report_alive = true;
    return false;
  }

  bool closed() const override { return report_closed; }

  bool worker_alive() const override { return report_alive; }

  void Complete(const PlannerRequest& request, const PlannerResult& result)
  {
    (void)request;
    queued.push_back(result);
  }

  static float NormalizedLatentValue(SourceTick source_tick, int row, int column)
  {
    return 0.5f * static_cast<float>(row) + 0.125f * static_cast<float>(column) +
           0.001f * static_cast<float>(source_tick);
  }

  static PlannerResult MakePlannerResult(const PlannerRequest& request)
  {
    PlannerResult result;
    result.request_id = request.request_id;
    result.policy_generation = request.policy_generation;
    result.trial_generation = request.trial_generation;
    result.source_sample_id = request.source_sample_id;
    result.source_tick = request.source_tick;
    result.valid_until_tick = request.valid_until_tick;
    result.success = true;
    result.tokens = TokenWindow{};
    for (int row = kCurrentRow; row < kWindowRows; ++row) {
      for (int column = 0; column < kLatentDim; ++column) {
        result.tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(kStateDim + column)] =
            NormalizedLatentValue(request.source_tick, row, column);
      }
    }
    return result;
  }
};

// ---------------------------------------------------------------------------
// Harness helpers
// ---------------------------------------------------------------------------

inline constexpr TrialGeneration kTrial = 7;
inline const char* const kSegment = "segment-a";

struct TestClock
{
  MonotonicTimeUs micros{0};
};

inline x2::d5::StateLatentStats MakeStats()
{
  x2::d5::StateLatentStats stats;
  stats.valid = true;
  stats.statistics_sha256 = "stats-d5-test";
  stats.state.valid = true;
  stats.state.mean.assign(static_cast<std::size_t>(kStateDim), 0.0f);
  stats.state.std.assign(static_cast<std::size_t>(kStateDim), 1.0f);
  stats.latent.valid = true;
  stats.latent.mean.assign(static_cast<std::size_t>(kLatentDim), 1.0f);
  stats.latent.std.assign(static_cast<std::size_t>(kLatentDim), 2.0f);
  return stats;
}

inline DiffusionRuntimeConfig MakeConfig()
{
  DiffusionRuntimeConfig config;
  config.task.contract_identity = "contract-d5-test";
  config.task.vae_identity = "vae-d5-test";
  config.task.projection_identity = "stats-d5-test";
  config.task.model_identity = "model-d5-test";
  config.task.source_revision_x2 = "eee71d8093b43898feb5f0417c1a932d3d765178";
  config.task.source_revision_mjlab = "f237f30c19704d9b7799cdf0752cfdb1a119ffe7";
  config.task.task_mode = x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION;
  config.task.unguided = true;
  config.trial_generation = kTrial;
  config.initial_rng_state = RequestRngState{0x0123456789ABCDEFull, 0xFEDCBA9876543210ull,
                                             0x1111222233334444ull, 0x5555666677778888ull};
  for (int index = 0; index < kScheduleLevels; ++index) {
    config.alpha_bars[static_cast<std::size_t>(index)] = 1.0f - 0.0005f * static_cast<float>(index);
  }
  config.max_fallback_ticks = 4;
  config.expected_source_frame = 0;
  return config;
}

inline WorldState MakeState(float marker)
{
  WorldState state;
  state.root_position = {marker, marker + 100.0f, marker + 200.0f};
  state.root_quaternion_wxyz = {1.0f, 0.0f, 0.0f, 0.0f};
  state.root_linear_velocity = {0.1f * marker, 0.0f, 0.0f};
  state.root_angular_velocity = {0.0f, 0.01f * marker, 0.0f};
  for (int index = 0; index < x2::d5::kBodyCount; ++index) {
    state.body_positions[static_cast<std::size_t>(index)] = {marker + static_cast<float>(index), 0.0f, 0.0f};
    state.body_linear_velocities[static_cast<std::size_t>(index)] = {0.0f, 0.0f, 0.0f};
  }
  return state;
}

inline RawLatent MakeLatent(float marker)
{
  RawLatent latent{};
  for (int index = 0; index < kLatentDim; ++index) {
    latent[static_cast<std::size_t>(index)] = marker + 0.25f * static_cast<float>(index);
  }
  return latent;
}

inline Conditioning MakeConditioning(float marker)
{
  Conditioning conditioning{};
  for (int index = 0; index < kConditioningDim; ++index) {
    conditioning[static_cast<std::size_t>(index)] = marker + 0.01f * static_cast<float>(index);
  }
  return conditioning;
}

inline ObservationIdentity MakeObservation(SampleId sample_id, SourceTick tick, MonotonicTimeUs capture_us,
                                    SourceFrame frame = 0, TrialGeneration trial = kTrial,
                                    const std::string& segment = kSegment)
{
  ObservationIdentity identity;
  identity.sample_id = sample_id;
  identity.capture_time_us = capture_us;
  identity.control_tick = tick;
  identity.source_frame = frame;
  identity.trial_generation = trial;
  identity.segment_id = segment;
  return identity;
}

inline CommandReceipt MakeBootstrapReceipt(SampleId sample_id, MonotonicTimeUs capture_us, float state_marker,
                                    float latent_marker)
{
  CommandReceipt receipt;
  receipt.accepted = true;
  receipt.trial_generation = kTrial;
  receipt.sample_id = sample_id;
  receipt.capture_time_us = capture_us;
  receipt.source_frame = 0;
  receipt.segment_id = kSegment;
  receipt.raw_pre_action_state = MakeState(state_marker);
  receipt.raw_latent = MakeLatent(latent_marker);
  receipt.detail = "reference VAE action accepted";
  return receipt;
}

/// One assembled owner runtime with a deterministic decoder and fake executor.
struct Harness
{
  Harness()
  {
    packer.Init(MakeStats(), &init_error);
    config = MakeConfig();
  }

  void BindCalls()
  {
    decode_call = [this](const RawLatent& latent, const Conditioning& conditioning, Action* action,
                         std::string* decode_error) -> bool {
      (void)decode_error;
      decoded_latents.push_back(latent);
      decoded_conditionings.push_back(conditioning);
      for (int index = 0; index < kActionDim; ++index) {
        (*action)[static_cast<std::size_t>(index)] =
            latent[static_cast<std::size_t>(index)] + 0.001f * conditioning[static_cast<std::size_t>(index)];
      }
      return true;
    };
    clock_call = [this]() -> MonotonicTimeUs { return clock.micros; };
  }

  bool Init(std::string* error)
  {
    BindCalls();
    return runtime.Init(config, &executor, &packer, decode_call, clock_call, error);
  }

  bool Bootstrap(int count, SampleId first_sample_id)
  {
    std::string error;
    if (!runtime.BeginBootstrap(&error)) return false;
    for (int index = 0; index < count; ++index) {
      const SampleId sample_id = first_sample_id + static_cast<SampleId>(index);
      const CommandReceipt receipt = MakeBootstrapReceipt(
          sample_id, clock.micros, 1.0f + static_cast<float>(index), 0.5f + 0.25f * static_cast<float>(index));
      if (!runtime.AcceptBootstrapPair(receipt, &error)) return false;
    }
    return true;
  }

  TestClock clock;
  FakeExecutor executor;
  HybridStatePacker packer;
  DiffusionRuntimeConfig config;
  DiffusionOwnerRuntime runtime;
  DecodeCall decode_call;
  x2::d5::MonotonicClockUs clock_call;
  std::string init_error;
  std::vector<RawLatent> decoded_latents;
  std::vector<Conditioning> decoded_conditionings;
};

/// First production observation after warmup: fresh sample id, capture at the current clock.
inline ObservationIdentity ProductionObservation(const Harness& harness, SampleId sample_id, SourceTick tick)
{
  return MakeObservation(sample_id, tick, harness.clock.micros);
}

/// Expected denormalized latent for one PLAN row (plan row 0 is token row kCurrentRow).
inline float ExpectedRawLatent(SourceTick source_tick, int plan_row, int column)
{
  const int token_row = kCurrentRow + plan_row;
  return 2.0f * FakeExecutor::NormalizedLatentValue(source_tick, token_row, column) + 1.0f;
}

// ---------------------------------------------------------------------------
// Keyframe-guidance helpers
// ---------------------------------------------------------------------------

/// One directly built guidance reference.  Frame `index` carries the marker `index`, so the
/// stub packer (raw root position, mean 0 / std 1) makes a packed keyframe row name its own
/// reference index exactly.  The table below is not re-validated here: `ParseGuidanceReference`
/// owns the schema, and these tests exercise the runtime conditioning only.
inline x2::d5::GuidanceReference MakeGuidanceReference(int frames)
{
  x2::d5::GuidanceReference reference;
  reference.schema_version = 1;
  reference.member_id = "member-d5-test";
  reference.source_motion_sha256 = std::string(64, 'a');
  reference.control_hz = x2::d5::kGuidanceReferenceControlHz;
  reference.body_names.assign(static_cast<std::size_t>(x2::d5::kBodyCount), "link");
  reference.body_names[0] = "pelvis";
  for (int index = 0; index < frames; ++index) {
    reference.frames.push_back(MakeState(static_cast<float>(index)));
  }
  reference.valid = true;
  return reference;
}

/// Identity engagement alignment: zero yaw delta and no horizontal offset, so an aligned frame
/// equals its reference frame and a packed keyframe row still names its reference index.
inline x2::d5::GuidanceAlignment MakeGuidanceAlignment()
{
  x2::d5::GuidanceAlignment alignment;
  alignment.yaw_rotation = 0.0f;
  alignment.origin_position = {0.0f, 0.0f, 0.0f};
  alignment.target_position = {0.0f, 0.0f, 0.0f};
  alignment.valid = true;
  return alignment;
}

/// The command-path receipt for one dispatched owner action, exactly as the lane builds it.
inline CommandReceipt MakeActionReceipt(const DiffusionStepResult& result,
                                 const ObservationIdentity& identity)
{
  CommandReceipt receipt;
  receipt.accepted = true;
  receipt.execution_id = result.execution_id;
  receipt.policy_generation = result.provenance.policy_generation;
  receipt.trial_generation = result.provenance.trial_generation;
  receipt.sample_id = result.sample_id;
  receipt.control_tick = result.control_tick;
  receipt.capture_time_us = identity.capture_time_us;
  receipt.source_frame = identity.source_frame;
  receipt.segment_id = identity.segment_id;
  receipt.detail = "manager accepted the guided action";
  return receipt;
}

// ---------------------------------------------------------------------------
// Plan-chaining helpers
// ---------------------------------------------------------------------------

/// One planner result whose state columns carry a distinct value per row and column, so a chained
/// window's rows name the plan row they came from exactly.  The integers and 0.25 are exact in
/// binary, and the value carries the request's source tick, so a plan of another engagement is
/// distinguishable from it as well.  The latent columns keep the default pattern, so a chained
/// latent still names its plan row through `ExpectedRawLatent`.  A real sampler restores the
/// request's clean rows after every update, so the result also carries the request's own history:
/// rows 0..7 in both blocks and row 8 in the state block come from the request.  That is what lets
/// a history row that was itself chained survive into the plan built from this result.
inline PlannerResult MakeChainPlannerResult(const PlannerRequest& request)
{
  PlannerResult result = FakeExecutor::MakePlannerResult(request);
  for (int row = 0; row < kCurrentRow; ++row) {
    for (int column = 0; column < kTokenDim; ++column) {
      result.tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] =
          request.clean_tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
    }
  }
  for (int column = 0; column < kStateDim; ++column) {
    result.tokens[static_cast<std::size_t>(kCurrentRow)][static_cast<std::size_t>(column)] =
        request.clean_tokens[static_cast<std::size_t>(kCurrentRow)][static_cast<std::size_t>(column)];
  }
  for (int row = kCurrentRow + 1; row < kWindowRows; ++row) {
    for (int column = 0; column < kStateDim; ++column) {
      result.tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] =
          static_cast<float>(request.source_tick) + static_cast<float>(row) +
          0.25f * static_cast<float>(column);
    }
  }
  return result;
}

/// One plan-row state token produced by `MakeChainPlannerResult` (plan row `plan_row` is window row
/// `kCurrentRow + plan_row`).
inline float ChainPlanState(SourceTick source_tick, int plan_row, int column)
{
  const int window_row = kCurrentRow + plan_row;
  return static_cast<float>(source_tick) + static_cast<float>(window_row) +
         0.25f * static_cast<float>(column);
}

/// A measured state with a known root yaw, so a per_plan plan-chaining retarget has a known
/// rotation as well as a known translation.  The stub packer reports this yaw in the rebase frame.
inline WorldState MakeYawState(float marker, float yaw)
{
  WorldState state = MakeState(marker);
  const float half = 0.5f * yaw;
  state.root_quaternion_wxyz = {std::cos(half), 0.0f, 0.0f, std::sin(half)};
  return state;
}

/// Enter one plan-chaining engagement on an initialized harness: a zero-filled history, one warmup
/// rehearsal, and manual plan completion.  `base_tick` anchors the engagement's first request.
inline bool EnterPlanChainEngagement(Harness* harness, SourceTick base_tick)
{
  std::string error;
  if (!harness->runtime.BeginBootstrap(&error)) return false;
  // The warmup rehearsal needs a completed plan; the production ticks below complete manually.
  harness->executor.auto_complete = true;
  WarmupReport report;
  if (!harness->runtime.Warmup(MakeState(5.0f), MakeConditioning(5.0f),
                               MakeObservation(20, base_tick - 1, harness->clock.micros), &report,
                               &error)) {
    return false;
  }
  if (!harness->runtime.Activate(&error)) return false;
  harness->executor.auto_complete = false;
  return true;
}

/// From an entered engagement, drive until the scheduler executed row `r` of the accepted plan and
/// the following tick built the next request.  `first` receives the engagement's first request,
/// which chains nothing; `chained` receives the request built the tick after row `r` was executed,
/// whose rows 0..7 and row 8 carry the chain.  `measured_state` is the state of the chained build,
/// so a `per_plan` retarget has a known frame delta.  `chained_step_out`, when given, receives the
/// action the chained tick produced: it is still awaiting its command receipt, so a caller that
/// continues the engagement acknowledges it first.  Returns false if a step is not as expected.
inline bool DrivePlanChainRow(Harness* harness, SourceTick base_tick, int r, const WorldState& measured_state,
                       PlannerRequest* first, PlannerRequest* chained,
                       DiffusionStepResult* chained_step_out = nullptr)
{
  Harness& h = *harness;
  const auto sample_at = [&](SourceTick tick) -> SampleId {
    return 21 + static_cast<SampleId>(tick - base_tick);
  };
  const DiffusionStepResult submitted = h.runtime.Step(
      MakeState(5.0f), MakeConditioning(6.0f),
      ProductionObservation(h, sample_at(base_tick), base_tick));
  if (submitted.status != DiffusionStatus::WAITING_FOR_PLAN) return false;
  *first = h.executor.submitted.back();
  if (first->source_tick != base_tick) return false;

  // Advance without completing the plan: the in-flight plan stands and is consumed at row r when
  // the control tick reaches base_tick + r.  Newer ticks replace the single pending request.
  for (SourceTick tick = base_tick + 1; tick < base_tick + static_cast<SourceTick>(r); ++tick) {
    const DiffusionStepResult waiting = h.runtime.Step(
        MakeState(5.0f), MakeConditioning(6.0f), ProductionObservation(h, sample_at(tick), tick));
    if (waiting.status != DiffusionStatus::WAITING_FOR_PLAN) return false;
  }
  h.executor.Complete(*first, MakeChainPlannerResult(*first));

  const SourceTick action_tick = base_tick + static_cast<SourceTick>(r);
  const ObservationIdentity action_identity =
      ProductionObservation(h, sample_at(action_tick), action_tick);
  const DiffusionStepResult action =
      h.runtime.Step(MakeState(5.0f), MakeConditioning(6.0f), action_identity);
  if (action.status != DiffusionStatus::ACTION) return false;
  if (action.selected_row != r) return false;
  std::string ack_error;
  if (!h.runtime.Acknowledge(MakeActionReceipt(action, action_identity), &ack_error)) {
    return false;
  }
  // Release the request the action tick submitted, so the chained request built on the next tick is
  // submitted within that step instead of staying the single pending one.
  if (!h.executor.submitted.empty()) {
    const PlannerRequest in_flight = h.executor.submitted.back();
    h.executor.Complete(in_flight, MakeChainPlannerResult(in_flight));
  }

  const SourceTick chained_tick = base_tick + static_cast<SourceTick>(r) + 1;
  const DiffusionStepResult chained_step = h.runtime.Step(
      measured_state, MakeConditioning(6.0f),
      ProductionObservation(h, sample_at(chained_tick), chained_tick));
  if (chained_step.status != DiffusionStatus::ACTION) return false;
  if (chained_step_out != nullptr) *chained_step_out = chained_step;
  *chained = h.executor.submitted.back();
  return true;
}

// ---------------------------------------------------------------------------
// Spawned-worker helpers: sealed asset descriptor and exact descriptor accounting
// ---------------------------------------------------------------------------

/// The fixture worker validates this prefix in place of real ONNX content, so a valid test
/// payload is the four magic bytes plus a bounded body.  Corrupt bytes reuse the same length with
/// a wrong prefix, exactly like a substituted model file would.
inline std::vector<unsigned char> FixtureAssetBytes()
{
  return std::vector<unsigned char>{static_cast<unsigned char>('F'), static_cast<unsigned char>('X'),
                                    static_cast<unsigned char>('D'), static_cast<unsigned char>('1'),
                                    0x00u, 0x01u, 0x02u, 0x03u};
}

inline std::vector<unsigned char> CorruptFixtureAssetBytes()
{
  std::vector<unsigned char> bytes = FixtureAssetBytes();
  bytes[0] = static_cast<unsigned char>('X');
  return bytes;
}

/// Count the descriptors this process has open, so a start/stop cycle can prove that neither the
/// asset descriptor nor the IPC descriptor leaked.
inline int CountOpenFds()
{
  int open_count = 0;
  for (int descriptor = 0; descriptor < 4096; ++descriptor) {
    errno = 0;
    if (::fcntl(descriptor, F_GETFD) != -1 || errno != EBADF) ++open_count;
  }
  return open_count;
}

inline std::string CurrentWorkingDirectory()
{
  char buffer[4096];
  if (::getcwd(buffer, sizeof(buffer)) == nullptr) return std::string();
  return std::string(buffer);
}

/// One valid planner request for the direct executor-level cases.
inline PlannerRequest MakeExecutorRequest(x2::d5::RequestId request_id, SourceTick source_tick)
{
  PlannerRequest request;
  request.request_id = request_id;
  request.policy_generation = 1;
  request.trial_generation = kTrial;
  request.source_sample_id = 100 + request_id;
  request.source_tick = source_tick;
  request.source_time_us = 1000000;
  request.source_frame = 0;
  request.task = MakeConfig().task;
  request.valid_from_tick = source_tick;
  request.valid_until_tick = source_tick + static_cast<SourceTick>(kFutureSteps);
  return request;
}

/// Create one inheritable memfd holding exactly `bytes`, optionally sealed the way the executor
/// seals the verified closure.  Returns -1 on failure.
inline int MakeAssetMemFd(const std::vector<unsigned char>& bytes, bool sealed)
{
  const int memfd = ::memfd_create("x2-d5-test-asset", MFD_ALLOW_SEALING);
  if (memfd < 0) return -1;
  if (::write(memfd, bytes.data(), bytes.size()) != static_cast<ssize_t>(bytes.size())) {
    ::close(memfd);
    return -1;
  }
  if (sealed) {
    const int seal_mask = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL;
    if (::fcntl(memfd, F_ADD_SEALS, seal_mask) != 0) {
      ::close(memfd);
      return -1;
    }
  }
  return memfd;
}

/// Run the worker executable directly with explicit arguments and return its exit status, or -1
/// when it was signalled.  This reaches the worker's own argument and asset-descriptor refusals,
/// which the executor never sends.
inline int RunWorkerDirectly(const std::string& executable, const std::vector<std::string>& arguments)
{
  std::vector<std::string> argv_strings;
  argv_strings.push_back(executable);
  for (const std::string& argument : arguments) argv_strings.push_back(argument);
  std::vector<char*> argv;
  for (std::string& value : argv_strings) argv.push_back(const_cast<char*>(value.c_str()));
  argv.push_back(nullptr);
  const pid_t child = ::fork();
  if (child < 0) return -1;
  if (child == 0) {
    ::execv(executable.c_str(), argv.data());
    ::_exit(127);
  }
  int status = 0;
  if (::waitpid(child, &status, 0) != child) return -1;
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return -1;
}

/// Run the worker executable with a listening channel, so an accepted-and-then-refused asset
/// reaches the worker's own session factory instead of failing to connect.
inline int RunWorkerWithChannel(const std::string& executable, const std::string& channel_path,
                         const std::vector<std::string>& arguments)
{
  ::unlink(channel_path.c_str());
  const int listening = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (listening < 0) return -1;
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  if (channel_path.size() >= sizeof(address.sun_path)) {
    ::close(listening);
    return -1;
  }
  std::memcpy(address.sun_path, channel_path.c_str(), channel_path.size() + 1);
  if (::bind(listening, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 ||
      ::listen(listening, 1) != 0) {
    ::close(listening);
    ::unlink(channel_path.c_str());
    return -1;
  }
  std::vector<std::string> argv_strings;
  argv_strings.push_back(executable);
  argv_strings.push_back(channel_path);
  for (const std::string& argument : arguments) argv_strings.push_back(argument);
  std::vector<char*> argv;
  for (std::string& value : argv_strings) argv.push_back(const_cast<char*>(value.c_str()));
  argv.push_back(nullptr);
  const pid_t child = ::fork();
  if (child < 0) {
    ::close(listening);
    ::unlink(channel_path.c_str());
    return -1;
  }
  if (child == 0) {
    ::execv(executable.c_str(), argv.data());
    ::_exit(127);
  }
  int connection = -1;
  int status = 0;
  bool reaped = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (connection < 0 && std::chrono::steady_clock::now() < deadline) {
    struct pollfd descriptor {
      listening, POLLIN, 0
    };
    const int ready = ::poll(&descriptor, 1, 20);
    if (ready > 0) connection = ::accept(listening, nullptr, nullptr);
    if (connection < 0 && ::waitpid(child, &status, WNOHANG) == child) {
      reaped = true;
      break;
    }
  }
  if (!reaped) ::waitpid(child, &status, 0);
  if (connection >= 0) ::close(connection);
  ::close(listening);
  ::unlink(channel_path.c_str());
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return -1;
}

}  // namespace

// The suite's case entry points, in the order the one main() calls them.  Each is defined in one
// of the five subject translation units; this list is the only seam between main() and the cases.
void FramingAndPayloadCodecs();
void SamplerRequestPayloadRoundTrip();
void VelocityGuidanceRequestCodec();
void SamplerConfigRefusals();
void FlowRequestCarriesTheSamplerConfig();
void RequestNoiseGeneratorDeterminism();
void BootstrapReceiptRules();
void WarmupActivateAndCurrentTickDecode();
void ReceiptMatchAndRejectionRules();
void LatestPendingSupersessionFallbackAndExhaustion();
void ResetAndSwitchCloseTheWorkerAndDrainOldWork();
void SourceAndIdentityGuards();
void WarmupFailuresFaultAndPreventRestart();
void WarmupIgnoresSourceAgeWhileTheCommandPathEnforcesIt();
void ExecutorFailuresAndCleanupReporting();
void SpawnedWorkerSealedAssetTransport(const std::string& fixture_path,
                                       const std::string& channel_path);
void SpawnedWorkerNonblockingPartialSubmit(const std::string& fixture_path,
                                           const std::string& channel_path);
void RealSpawnedWorkerRoundTripAndExactCleanup(const std::string& fixture_path,
                                               const std::string& channel_path);
void FlowSamplerThroughSpawnedWorker(const std::string& fixture_path,
                                     const std::string& channel_path);
void FlowRequestGridIsRederivedByTheWorker(const std::string& fixture_path,
                                           const std::string& channel_path);
void RealStuckWorkerCleanupEscalates(const std::string& fixture_path,
                                     const std::string& stuck_channel_path);
void ZeroFillHistoryStart();
void GuidedRequestProtocol();
void PhaseSelectionLeadsTheMatchedFrameByOne();
void PhaseSelectionHonoursTheConfiguredLeadAndSearchBack();
void PhaseLockBreakForcesOneFrameAfterTheConfiguredTicks();
void DecodeExtraLeadRowsMovesOnlyTheDecodedLatent();
void ReferenceCurrentRowReplacesTheMeasuredPose();
void AbsentRowNoiseFillSparesFilledRows();
void PhaseSelectionSearchesTheWholeWindow();
void GuidedEngagementConditionsClockAndEndpoint();
void GuidedRequestThroughSpawnedWorker(const std::string& fixture_path,
                                       const std::string& channel_path);
void VelocityCleanMaskParityThroughSpawnedWorker(const std::string& fixture_path,
                                                 const std::string& channel_path);
void GuidedEngagementRejectsAStaleCompletion();
void VelocityGuidanceEngagement();
void VelocityGuidanceSpecRefusals();
void VelocityGuidanceDirectionChangeKeepsTheLatchedFrame();
void VelocityGuidanceTuningReachesTheFirstRequest();
void VelocityGuidanceAdmissionRefusals();
void GuidanceModeTransitions();
void VelocityGuidanceRejectsAPlanFromThePreviousEngagement();
void PreparePreviewKeepsActivationExplicitAndStandbyResetsHistory();
void PlanChainingFrozenFrameIsCapturedOnce();
void PlanChainingPerPlanFrameFollowsTheCurrentRow();
void PlanChainingFrozenFrameIsClearedByANewEpisode();
void FrozenFrameStaysUnusedWithoutTheKey();
void FrozenFrameAppliesWithoutChainingWhenTheKeyNamesFrozen();
void FrozenFrameIsNeverUsedWhenTheKeyNamesPerPlan();
void PlanChainingCopiesTheEightPrecedingRowsExactly();
void PlanChainingClampRatioZeroKeepsTheMeasuredCurrentRow();
void PlanChainingClampRatioBlendsAtEveryDim();
void PlanChainingFirstRequestCarriesTheZeroFillHistory();
void PlanChainingResetDropsTheChainSource();
void PlanChainingBelowEightCopiesThePreviousWindowRows();
void PlanChainingSecondReplanCopiesTheChainedRows();
void PlanChainingPerPlanRetargetsTheRootBlockOnly();
void WindowTraceRoundTrip();
void WindowTraceRecordsACycleWithNoAcceptedPlan();
void WindowTraceRespectsCycleTraceRecords();
void RetainedWindowIsLoggedWithoutPlanChaining();
#endif  // X2_RL_DEPLOY_CONTROLLER_TESTS_DIFFUSION_RUNTIME_HARNESS_H
