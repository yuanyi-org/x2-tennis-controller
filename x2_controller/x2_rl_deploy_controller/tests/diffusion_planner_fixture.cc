// Deterministic planner-worker fixture for the D5 runtime lane.
//
// This executable is the synthetic worker that the runtime test spawns through
// SpawnedPlannerExecutor.  It implements the numerics-lane entry points that
// src/diffusion_planner_worker.cc calls — the denoiser factory, the frozen schedule builder, the
// DDIM sampler and the Euler x0 flow sampler — with bounded, deterministic, test-only
// implementations.  It links no ONNX Runtime and no numerics source, so no synthetic behaviour
// exists in production code: the production worker binary links the numerics lane instead.
//
// The fixture never decodes an action and never publishes a raw latent.

#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_numerics.h"
#include "x2_rl_deploy_controller/diffusion_runtime.h"

namespace {

bool IsFinite(float value)
{
  return std::isfinite(value);
}

}  // namespace

namespace x2::d5 {

// ---------------------------------------------------------------------------
// Link-only stub of the numerics state packer
// ---------------------------------------------------------------------------
//
// This executable links src/diffusion_runtime.cc for the shared worker framing codec.  It never
// constructs a DiffusionOwnerRuntime, so the packer symbols must resolve at link time but are
// never called in this process.  The runtime test executable links its own working stub.

struct HybridStatePacker::Impl
{
  bool initialized{false};
};

HybridStatePacker::HybridStatePacker() : impl_(new Impl()) {}

HybridStatePacker::~HybridStatePacker() = default;

HybridStatePacker::HybridStatePacker(HybridStatePacker&&) noexcept = default;

HybridStatePacker& HybridStatePacker::operator=(HybridStatePacker&&) noexcept = default;

bool HybridStatePacker::Init(const StateLatentStats&, std::string* error)
{
  if (error != nullptr) *error = "the planner fixture does not own a state packer";
  return false;
}

bool HybridStatePacker::Pack(const WorldStateHistory&, const RawLatentHistory&,
                             const Conditioning&, HybridWindow*, std::string* error,
                             const SyntheticRowMask*, HybridRebaseFrame*,
                             const HybridRebaseFrame*) const
{
  if (error != nullptr) *error = "the planner fixture does not own a state packer";
  return false;
}

const StateLatentStats& HybridStatePacker::Statistics() const
{
  // Link-only: the fixture never constructs a packer, so there are no statistics to report.
  static const StateLatentStats kUninitialized;
  return kUninitialized;
}

bool HybridStatePacker::NormalizeWorldStateRow(const WorldState&, const HybridRebaseFrame&,
                                               HybridState*, std::string* error) const
{
  if (error != nullptr) *error = "the planner fixture does not own a state packer";
  return false;
}

bool HybridStatePacker::NormalizeState(const HybridState&, HybridState*, std::string* error) const
{
  if (error != nullptr) *error = "the planner fixture does not own a state packer";
  return false;
}

bool HybridStatePacker::NormalizeLatent(const RawLatent&, RawLatent*, std::string* error) const
{
  if (error != nullptr) *error = "the planner fixture does not own a state packer";
  return false;
}

bool HybridStatePacker::DenormalizeLatent(const RawLatent&, RawLatent*, std::string* error) const
{
  if (error != nullptr) *error = "the planner fixture does not own a state packer";
  return false;
}

bool HybridStatePacker::DenormalizeState(const HybridState&, HybridState*, std::string* error) const
{
  if (error != nullptr) *error = "the planner fixture does not own a state packer";
  return false;
}

bool HybridStatePacker::HybridToWorld(const HybridState&, const WorldFrameContext&, WorldState*,
                                      std::string* error) const
{
  if (error != nullptr) *error = "the planner fixture does not own a state packer";
  return false;
}

bool ValidateRequestCleanMask(const CleanMask& mask, DiffusionTaskMode mode, std::string* error,
                              bool allow_unknown_history)
{
  // Test double of the frozen numerics rule (src/diffusion_numerics.cc owns the real one and
  // x2_diffusion_numerics_tests covers it).  The worker validates every request with it, so the
  // fixture must keep the same rules and the same messages to stay a faithful worker partner:
  // required measured rows stay clean, no future latent row is fixed, the unguided and the
  // velocity masks are exactly the frozen mask, and only the keyframe mode may fix complete
  // future state rows.  `allow_unknown_history` also accepts the training history fill: both
  // blocks' eight past rows cleared together, which is one frozen shape and never a
  // caller-invented subset.  tests/diffusion_clean_mask_cases.h drives the same cases through
  // both this copy and the production rule.
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (!IsSupportedGuidanceMode(mode)) return fail("request guidance mode is not supported");
  for (int row = 0; row < kWindowRows; ++row) {
    if (mask.state_clean[row] > 1u || mask.latent_clean[row] > 1u)
      return fail("request clean mask is not a 0/1 mask");
  }
  bool unknown_history = true;
  for (int row = 0; row < kCurrentRow; ++row)
    if (mask.state_clean[row] != 0u || mask.latent_clean[row] != 0u) unknown_history = false;
  // A partly cleared prefix is accepted here exactly as in the numerics seam: the fixture mirrors
  // the validator, so keeping a refusal the validator no longer makes would test a rule that does
  // not exist.
  if (unknown_history && !allow_unknown_history)
    return fail(
        "request clean mask clears the measured history rows; enable the history fill to send the "
        "training K=1000 level instead of packed rows");
  if (mask.state_clean[kCurrentRow] == 0u)
    return fail("request clean mask clears a required measured state row");
  for (int row = kLatentHistoryRows; row < kWindowRows; ++row)
    if (mask.latent_clean[row] != 0u) return fail("request clean mask fixes a generated future latent row");
  if (mode == DiffusionTaskMode::UNGUIDED_CONTINUATION || mode == DiffusionTaskMode::VELOCITY_GUIDANCE) {
    for (int row = kCurrentRow + 1; row < kWindowRows; ++row)
      if (mask.state_clean[row] != 0u)
        return fail(mode == DiffusionTaskMode::UNGUIDED_CONTINUATION
                        ? "the unguided request clean mask must be the frozen clean mask"
                        : "the velocity guidance request clean mask must be the frozen clean mask");
    return true;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Synthetic numerics seam used by the worker process
// ---------------------------------------------------------------------------

/// Test-only denoiser asset magic.  The fixture factory substitutes for the real CPU-ORT session
/// factory, so it validates a fixed prefix instead of ONNX content: corrupt or substituted
/// asset bytes must fail the worker startup exactly as the real factory would.
constexpr unsigned char kFixtureAssetMagic[4] = {'F', 'X', 'D', '1'};

/// Test-only denoiser factory.  It validates the fixture asset prefix, ignores the remaining
/// bytes and returns one bounded deterministic call so the worker still creates its model after
/// exec and exercises the sampling loop.
DenoiserFactory MakeOrtDenoiserFactory()
{
  return [](const std::vector<unsigned char>& asset, DenoiserCall* out,
            std::string* error) -> bool {
    if (out == nullptr) {
      if (error != nullptr) *error = "the fixture denoiser target is null";
      return false;
    }
    if (asset.size() < sizeof(kFixtureAssetMagic) ||
        std::memcmp(asset.data(), kFixtureAssetMagic, sizeof(kFixtureAssetMagic)) != 0) {
      if (error != nullptr) *error = "the fixture denoiser requires the FXD1 asset prefix";
      return false;
    }
    *out = [](const TokenWindow& tokens, const StepIds&, TokenWindow* x0_hat,
              std::string* call_error) -> bool {
      if (x0_hat == nullptr) {
        if (call_error != nullptr) *call_error = "the fixture denoiser output is null";
        return false;
      }
      TokenWindow prediction{};
      for (int row = 0; row < kWindowRows; ++row) {
        for (int column = 0; column < kTokenDim; ++column) {
          prediction[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] =
              0.5f * tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
        }
      }
      *x0_hat = prediction;
      return true;
    };
    return true;
  };
}

DenoiserFactory MakeOrtDenoiserFactory(const OrtExecutionProviderConfig&)
{
  return MakeOrtDenoiserFactory();
}

/// (1000 -> 950 -> ... -> 50 -> 0) over the request's own alpha values.
bool BuildFrozenSchedule(const std::array<float, kScheduleLevels>& alpha_bar,
                         DiffusionSchedule* schedule, std::string* error)
{
  if (schedule == nullptr) {
    if (error != nullptr) *error = "the fixture schedule target is null";
    return false;
  }
  float previous = alpha_bar[0];
  if (!IsFinite(previous) || previous <= 0.0f || previous > 1.0f) {
    if (error != nullptr) *error = "the fixture schedule requires finite alpha values in (0, 1]";
    return false;
  }
  for (float value : alpha_bar) {
    if (!IsFinite(value) || value <= 0.0f || value > previous) {
      if (error != nullptr) *error = "the fixture schedule requires a finite non-increasing alpha array";
      return false;
    }
    previous = value;
  }
  DiffusionSchedule built;
  built.alpha_bar = alpha_bar;
  for (int jump = 0; jump < kDdimUpdates; ++jump) {
    built.source_levels[static_cast<std::size_t>(jump)] = 1000 - 50 * jump;
    built.destination_levels[static_cast<std::size_t>(jump)] = 950 - 50 * jump;
  }
  built.valid = true;
  *schedule = built;
  return true;
}

/// Test-only launch-time warm call.  The production worker pays the accelerator kernel
/// compilation here; the fixture has no accelerator, so it reports success and nothing else.
/// The real behaviour is covered by x2_diffusion_numerics_tests, which links the real numerics
/// translation unit.
bool RunDenoiserWarmCall(const DenoiserCall& denoiser, std::string* error)
{
  if (!denoiser) {
    if (error != nullptr) *error = "the fixture warm call needs a denoiser call";
    return false;
  }
  if (error != nullptr) error->clear();
  return true;
}

/// Test-only sampler.  It calls the denoiser exactly kDdimUpdates times (so the spawned worker
/// really exercises the model it created after exec) and then writes a row-encoded window.  The
/// generated latent block of row `r` (r >= kCurrentRow) is
///   clean_latent_row(kPastSteps - 1)[c] + 0.25 * r + 0.5 * c
/// which lets the runtime test verify the newest-history content round trip and the
/// execution-tick row selection.  Fixed entries are restored from the clean window exactly as
/// the request's own clean mask marks them, so a guided request keeps its keyframe state rows
/// while every generated latent row stays generated.
bool RunDdimSampler(const DenoiserCall& denoiser, const DiffusionSchedule& schedule,
                    const SamplerConditions& conditions, const TokenWindow& initial_noise,
                    TokenWindow* tokens_out, DdimDiagnostics* diagnostics, std::string* error)
{
  if (tokens_out == nullptr) {
    if (error != nullptr) *error = "the fixture sampler target is null";
    return false;
  }
  if (!denoiser) {
    if (error != nullptr) *error = "the fixture sampler needs a denoiser call";
    return false;
  }
  if (!schedule.valid) {
    if (error != nullptr) *error = "the fixture sampler needs a valid schedule";
    return false;
  }
  TokenWindow work = initial_noise;
  TokenWindow prediction{};
  for (int jump = 0; jump < kDdimUpdates; ++jump) {
    StepIds step_ids{};
    step_ids[0][0] = schedule.source_levels[static_cast<std::size_t>(jump)];
    std::string call_error;
    if (!denoiser(work, step_ids, &prediction, &call_error)) {
      if (error != nullptr) {
        *error = call_error.empty() ? std::string("the fixture denoiser failed") : call_error;
      }
      return false;
    }
    work = prediction;
    if (diagnostics != nullptr) {
      diagnostics->source_ids_seen[static_cast<std::size_t>(jump)] =
          schedule.source_levels[static_cast<std::size_t>(jump)];
    }
  }

  TokenWindow sampled{};
  for (int row = 0; row < kWindowRows; ++row) {
    for (int column = 0; column < kTokenDim; ++column) {
      const bool fixed_state = conditions.clean_mask.state_clean[static_cast<std::size_t>(row)] != 0 &&
                               column < kStateDim;
      const bool fixed_latent =
          conditions.clean_mask.latent_clean[static_cast<std::size_t>(row)] != 0 && column >= kStateDim;
      if (fixed_state || fixed_latent) {
        sampled[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] =
            conditions.clean_tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
      }
    }
  }
  for (int row = kCurrentRow; row < kWindowRows; ++row) {
    for (int column = 0; column < kLatentDim; ++column) {
      sampled[static_cast<std::size_t>(row)][static_cast<std::size_t>(kStateDim + column)] =
          conditions.clean_tokens[static_cast<std::size_t>(kPastSteps - 1)]
                                 [static_cast<std::size_t>(kStateDim + column)] +
          0.25f * static_cast<float>(row) + 0.5f * static_cast<float>(column);
    }
  }
  *tokens_out = sampled;
  if (diagnostics != nullptr) {
    diagnostics->denoiser_calls = kDdimUpdates;
    diagnostics->jumps = kDdimUpdates;
    diagnostics->final_index = kDdimUpdates;
  }
  return true;
}

/// Test-only flow sampler double.  It calls the denoiser exactly `grid.steps` times — the
/// accounting the production Euler x0 sampler has — and then writes a row-encoded window.  The
/// generated latent block of row `r` (r >= kCurrentRow) is
///   clean_latent_row(kPastSteps - 1)[c] + 0.25 * r + 0.5 * c    for the first kLatentDim - 1
///   columns, and the LAST column carries the exact number of denoiser calls.
/// The fixture cannot report a counter to its parent, so that one column is how the runtime test
/// observes both the dispatch (the DDIM double would write the row pattern there) and the call
/// accounting.  Fixed entries are restored from the clean window exactly as the request's own
/// clean mask marks them, so a guided request keeps its keyframe state rows.
bool RunEulerFlowSampler(const DenoiserCall& denoiser, const FlowGrid& grid,
                         const SamplerConditions& conditions, const TokenWindow& initial_noise,
                         TokenWindow* tokens_out, FlowDiagnostics* diagnostics, std::string* error)
{
  if (tokens_out == nullptr) {
    if (error != nullptr) *error = "the fixture sampler target is null";
    return false;
  }
  if (!denoiser) {
    if (error != nullptr) *error = "the fixture sampler needs a denoiser call";
    return false;
  }
  if (!grid.valid) {
    if (error != nullptr) *error = "the fixture sampler needs a valid flow grid";
    return false;
  }
  TokenWindow work = initial_noise;
  TokenWindow prediction{};
  int calls = 0;
  for (int step = 0; step < grid.steps; ++step) {
    const int source_level = grid.levels[static_cast<std::size_t>(step)];
    if (source_level <= 0) {
      if (error != nullptr) *error = "the fixture sampler refuses a source level of zero";
      return false;
    }
    StepIds step_ids{};
    step_ids[0][0] = source_level;
    std::string call_error;
    if (!denoiser(work, step_ids, &prediction, &call_error)) {
      if (error != nullptr) {
        *error = call_error.empty() ? std::string("the fixture denoiser failed") : call_error;
      }
      return false;
    }
    work = prediction;
    ++calls;
    if (diagnostics != nullptr) {
      diagnostics->source_ids_seen[static_cast<std::size_t>(step)] = source_level;
    }
  }

  TokenWindow sampled{};
  for (int row = 0; row < kWindowRows; ++row) {
    for (int column = 0; column < kTokenDim; ++column) {
      const bool fixed_state = conditions.clean_mask.state_clean[static_cast<std::size_t>(row)] != 0 &&
                               column < kStateDim;
      const bool fixed_latent =
          conditions.clean_mask.latent_clean[static_cast<std::size_t>(row)] != 0 && column >= kStateDim;
      if (fixed_state || fixed_latent) {
        sampled[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] =
            conditions.clean_tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
      }
    }
  }
  for (int row = kCurrentRow; row < kWindowRows; ++row) {
    for (int column = 0; column < kLatentDim - 1; ++column) {
      sampled[static_cast<std::size_t>(row)][static_cast<std::size_t>(kStateDim + column)] =
          conditions.clean_tokens[static_cast<std::size_t>(kPastSteps - 1)]
                                 [static_cast<std::size_t>(kStateDim + column)] +
          0.25f * static_cast<float>(row) + 0.5f * static_cast<float>(column);
    }
    sampled[static_cast<std::size_t>(row)][static_cast<std::size_t>(kStateDim + kLatentDim - 1)] =
        static_cast<float>(calls);
  }
  *tokens_out = sampled;
  if (diagnostics != nullptr) {
    diagnostics->method = SamplerMethod::EULER_X0;
    diagnostics->denoiser_calls = calls;
    diagnostics->updates = calls;
    diagnostics->final_level = grid.levels[static_cast<std::size_t>(grid.steps)];
  }
  return true;
}

}  // namespace x2::d5

namespace {

/// Blocking write of one complete frame.  The delayed reader is a test fixture, so a blocking
/// write is acceptable here; the owner-side transport under test is the one that must not wait.
bool SendFrameBlocking(int fd, const std::vector<unsigned char>& frame)
{
  std::size_t sent = 0;
  while (sent < frame.size()) {
    const ssize_t written = ::send(fd, frame.data() + sent, frame.size() - sent, MSG_NOSIGNAL);
    if (written > 0) {
      sent += static_cast<std::size_t>(written);
      continue;
    }
    if (written < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

/// Blocking read of the next complete frame.  Returns false on EOF, on a short read or on a
/// header that declares more than the frozen 8 MiB message cap.
bool ReadFrameBlocking(int fd, std::vector<unsigned char>* frame)
{
  unsigned char header[16];
  std::size_t header_bytes = 0;
  while (header_bytes < sizeof(header)) {
    const ssize_t read_bytes = ::recv(fd, header + header_bytes, sizeof(header) - header_bytes, 0);
    if (read_bytes > 0) {
      header_bytes += static_cast<std::size_t>(read_bytes);
      continue;
    }
    if (read_bytes < 0 && errno == EINTR) continue;
    return false;
  }
  std::uint32_t payload_bytes = 0;
  for (int index = 0; index < 4; ++index) {
    payload_bytes |= static_cast<std::uint32_t>(header[12 + index]) << (8 * index);
  }
  if (payload_bytes > x2::d5::kMaxWorkerMessageBytes) return false;
  frame->assign(header, header + sizeof(header));
  frame->resize(sizeof(header) + payload_bytes);
  std::size_t body_bytes = 0;
  while (body_bytes < payload_bytes) {
    const ssize_t read_bytes = ::recv(fd, frame->data() + sizeof(header) + body_bytes,
                                      payload_bytes - body_bytes, 0);
    if (read_bytes > 0) {
      body_bytes += static_cast<std::size_t>(read_bytes);
      continue;
    }
    if (read_bytes < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

/// Read the fixed identity prefix of a serialized planner request.  The delayed-reader regression
/// deliberately sends an oversized bounded request (one large identity string) so its frame
/// exceeds the host's default AF_UNIX stream send buffer; such a payload is not decodable by the
/// frozen request decoder, whose identity bound is 4096 bytes.  Only the fixed little-endian
/// fields at the start of the payload are read, and only the fields the executor checks are
/// echoed back into the result.
bool ReadRequestPrefix(const std::vector<unsigned char>& payload, x2::d5::PlannerResult* result)
{
  constexpr std::size_t kFixedPrefixBytes = 60;  // version(4) + 7 64-bit fields
  if (payload.size() < kFixedPrefixBytes) return false;
  const auto read_u64 = [&payload](std::size_t offset) {
    std::uint64_t value = 0;
    for (int index = 0; index < 8; ++index) {
      value |= static_cast<std::uint64_t>(payload[offset + static_cast<std::size_t>(index)])
               << (8 * index);
    }
    return value;
  };
  result->request_id = read_u64(4);
  result->policy_generation = read_u64(12);
  result->trial_generation = read_u64(20);
  result->source_sample_id = read_u64(28);
  result->source_tick = read_u64(36);
  result->valid_until_tick =
      result->source_tick + static_cast<x2::d5::SourceTick>(x2::d5::kFutureSteps);
  result->produced_time_us = 0;
  result->success = true;
  return true;
}

/// Test-only delayed reader: it completes the ready handshake and then holds its request channel
/// unread for `delay_ms`.  During that hold the owner's nonblocking submit can only write a
/// partial request frame, which the owner must complete on a later poll instead of waiting for
/// writability.  After the hold the reader serves requests with a finite zero token window and
/// exits on a shutdown frame or channel EOF.  It is reachable only through this fixture.
int RunDelayedReaderWorker(const std::string& channel_path, int delay_ms)
{
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  if (channel_path.size() >= sizeof(address.sun_path)) return 2;
  std::memcpy(address.sun_path, channel_path.c_str(), channel_path.size() + 1);
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) return 2;
  if (::connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
    ::close(fd);
    return 2;
  }
  std::vector<unsigned char> ready;
  std::string error;
  if (!x2::d5::EncodeWorkerFrame(x2::d5::WorkerMessageKind::READY, std::vector<unsigned char>(),
                                 &ready, &error) ||
      !SendFrameBlocking(fd, ready)) {
    ::close(fd);
    return 2;
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
  for (;;) {
    std::vector<unsigned char> frame;
    if (!ReadFrameBlocking(fd, &frame)) {
      ::close(fd);
      return 0;
    }
    x2::d5::WorkerMessageKind kind = x2::d5::WorkerMessageKind::READY;
    std::vector<unsigned char> payload;
    if (!x2::d5::DecodeWorkerFrame(frame.data(), frame.size(), &kind, &payload, &error)) {
      ::close(fd);
      return 4;
    }
    if (kind == x2::d5::WorkerMessageKind::SHUTDOWN) {
      ::close(fd);
      return 0;
    }
    if (kind != x2::d5::WorkerMessageKind::PLANNER_REQUEST) {
      ::close(fd);
      return 4;
    }
    x2::d5::PlannerResult result;
    if (!ReadRequestPrefix(payload, &result)) {
      ::close(fd);
      return 4;
    }
    std::vector<unsigned char> result_payload;
    std::vector<unsigned char> reply;
    if (!x2::d5::EncodePlannerResultPayload(result, &result_payload, &error) ||
        !x2::d5::EncodeWorkerFrame(x2::d5::WorkerMessageKind::PLANNER_RESULT, result_payload,
                                   &reply, &error) ||
        !SendFrameBlocking(fd, reply)) {
      ::close(fd);
      return 4;
    }
  }
}

/// Test-only "stuck worker": it speaks the real ready handshake and then ignores its channel and
/// SIGTERM so the owner-side bounded terminate/kill/reap escalation is exercised for real.  It
/// is reachable only through this fixture, never through production code.
int RunStuckWorker(const std::string& channel_path)
{
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  if (channel_path.size() >= sizeof(address.sun_path)) return 2;
  std::memcpy(address.sun_path, channel_path.c_str(), channel_path.size() + 1);
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) return 2;
  if (::connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
    ::close(fd);
    return 2;
  }
  std::vector<unsigned char> frame;
  std::string error;
  if (!x2::d5::EncodeWorkerFrame(x2::d5::WorkerMessageKind::READY, std::vector<unsigned char>(), &frame,
                                 &error)) {
    ::close(fd);
    return 2;
  }
  if (::send(fd, frame.data(), frame.size(), MSG_NOSIGNAL) != static_cast<ssize_t>(frame.size())) {
    ::close(fd);
    return 2;
  }
  std::signal(SIGTERM, SIG_IGN);
  for (;;) std::this_thread::sleep_for(std::chrono::milliseconds(50));
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc > 2 && std::strcmp(argv[2], "--stuck") == 0) {
    return RunStuckWorker(argv[1]);
  }
  if (argc > 3 && std::strcmp(argv[2], "--delayed-read") == 0) {
    return RunDelayedReaderWorker(argv[1], std::atoi(argv[3]));
  }
  return x2::d5::RunDiffusionPlannerWorkerMain(argc, argv);
}
