// D5 planner worker entry point: the persistent child process that owns the denoiser session.
//
// The worker is exec'd by SpawnedPlannerExecutor (src/diffusion_runtime.cc) and receives its
// bounded private channel path in argv[1].  It creates its denoiser only after exec — there is
// no inherited ONNX Runtime session — serves one request at a time and never decodes an action.
//
// Worker executable contract (integration wires this into a binary):
//   argv[0] = worker executable
//   argv[1] = request channel path (the parent's private unix socket)
//   argv[2:] = explicit arguments; the required argument is
//              "--denoiser-fd <n>": the number of the sealed, immutable memfd the executor
//              created before fork/exec from the exact bytes the bundle loader verified.
// The worker never reopens a model pathname, so the verified bytes cannot be replaced by a
// different file.  A missing, unsealed or non-regular descriptor is refused; there is no
// pathname fallback.
// The process exits 0 on a shutdown frame or channel EOF, 2 on a usage error, 3 when the asset
// descriptor or the denoiser session is rejected, and 4 on a protocol breach.
//
// Denoiser injection is a link seam: this file calls the frozen
// `DenoiserFactory MakeOrtDenoiserFactory()` declared in diffusion_numerics.h.  Production links
// the numerics lane (real CPU ONNX Runtime).  The deterministic runtime test fixture links its
// own synthetic definition instead, so no synthetic path exists in production code.

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <system_error>
#include "x2_rl_deploy_controller/diffusion_runtime.h"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_numerics.h"
#include "x2_rl_deploy_controller/diffusion_velocity_guidance.h"

namespace x2::d5 {
namespace {

/// Wire layout of the frozen worker frame header: magic/version/reserved/kind/payload_bytes.
constexpr std::size_t kFrameHeaderBytes = 16;
constexpr std::size_t kPayloadBytesOffset = 12;

constexpr int kWorkerExitOk = 0;
constexpr int kWorkerExitUsage = 2;
constexpr int kWorkerExitStartup = 3;
constexpr int kWorkerExitProtocol = 4;

void Report(const std::string& text)
{
  std::fprintf(stderr, "diffusion planner worker: %s\n", text.c_str());
  std::fflush(stderr);
}

/// The descriptor number argument range: stdio is never a valid asset and the number must be a
/// plausible inherited descriptor.
constexpr long kMinInheritedAssetFd = 3;
constexpr long kMaxInheritedAssetFd = 65535;

/// Seals the executor must have applied to the asset memfd: no shrink, no grow, no further
/// write, and no later seal change.  Together they make the consumed bytes immutable.
constexpr int kRequiredAssetSeals =
    F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL;

/// Read the exact verified denoiser bytes from the sealed descriptor the executor created before
/// fork/exec.  The descriptor must be a sealed regular memfd: a reopened pathname, a pipe, an
/// unsealed or writable descriptor and an empty asset are all refused here.
bool ReadSealedAssetFd(int fd, std::vector<unsigned char>* bytes, std::string* error)
{
  if (fd < kMinInheritedAssetFd) {
    if (error != nullptr) *error = "denoiser asset descriptor is not an inherited descriptor";
    return false;
  }
  struct stat status {};
  if (::fstat(fd, &status) != 0) {
    if (error != nullptr) {
      *error = std::string("denoiser asset descriptor could not be inspected: ") +
               std::strerror(errno);
    }
    return false;
  }
  if (!S_ISREG(status.st_mode)) {
    if (error != nullptr) *error = "denoiser asset descriptor is not a regular file";
    return false;
  }
  const int seals = ::fcntl(fd, F_GET_SEALS);
  if (seals < 0 || (seals & kRequiredAssetSeals) != kRequiredAssetSeals) {
    if (error != nullptr) *error = "denoiser asset descriptor is not a sealed immutable asset";
    return false;
  }
  if (status.st_size <= 0) {
    if (error != nullptr) *error = "denoiser asset descriptor carries no bytes";
    return false;
  }
  std::vector<unsigned char> read_back(static_cast<std::size_t>(status.st_size));
  std::size_t total = 0;
  while (total < read_back.size()) {
    // Positioned reads: the descriptor offset is shared with the parent's writer, so the read
    // must not depend on a seekable stream position.
    const ssize_t read_bytes =
        ::pread(fd, read_back.data() + total, read_back.size() - total,
                static_cast<off_t>(total));
    if (read_bytes > 0) {
      total += static_cast<std::size_t>(read_bytes);
      continue;
    }
    if (read_bytes < 0 && errno == EINTR) continue;
    if (error != nullptr) {
      *error = read_bytes == 0
                   ? std::string("denoiser asset descriptor ended before its recorded size")
                   : std::string("denoiser asset descriptor could not be read: ") +
                         std::strerror(errno);
    }
    return false;
  }
  *bytes = std::move(read_back);
  return true;
}

/// Connect to the parent's private channel.  The parent binds and listens before it forks, so
/// this normally succeeds immediately; the bounded retry only covers a busy accept queue.
bool ConnectToChannel(const std::string& path, int* fd, std::string* error)
{
  if (path.size() >= sizeof(sockaddr_un::sun_path)) {
    if (error != nullptr) *error = "request channel path is longer than the unix socket limit";
    return false;
  }
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  for (;;) {
    const int socket_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (socket_fd < 0) {
      if (error != nullptr) {
        *error = std::string("request channel socket could not be created: ") + std::strerror(errno);
      }
      return false;
    }
    if (::connect(socket_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0) {
      *fd = socket_fd;
      return true;
    }
    const int connect_errno = errno;
    ::close(socket_fd);
    if (connect_errno == EINTR) continue;
    if (std::chrono::steady_clock::now() >= deadline) {
      if (error != nullptr) {
        *error = std::string("request channel could not be reached: ") + std::strerror(connect_errno);
      }
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

/// Bounded channel write so a parent that stopped reading cannot block the worker forever.
constexpr int kChannelWriteTimeoutMs = 1000;

bool SendAllBounded(int fd, const unsigned char* data, std::size_t size, std::string* error)
{
  std::size_t sent = 0;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(kChannelWriteTimeoutMs);
  while (sent < size) {
    const ssize_t written = ::send(fd, data + sent, size - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
    if (written > 0) {
      sent += static_cast<std::size_t>(written);
      continue;
    }
    if (written < 0 && errno == EINTR) continue;
    if (written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        if (error != nullptr) *error = "request channel write timed out";
        return false;
      }
      const auto remaining_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      struct pollfd descriptor {
        fd, POLLOUT, 0
      };
      const int ready =
          ::poll(&descriptor, 1, static_cast<int>(std::min<std::int64_t>(remaining_ms, 20)));
      if (ready < 0 && errno != EINTR) {
        if (error != nullptr) {
          *error = std::string("request channel poll failed: ") + std::strerror(errno);
        }
        return false;
      }
      continue;
    }
    if (error != nullptr) {
      *error = std::string("request channel write failed: ") + std::strerror(errno);
    }
    return false;
  }
  return true;
}

bool SendFrame(int fd, WorkerMessageKind kind, const std::vector<unsigned char>& payload,
               std::string* error)
{
  std::vector<unsigned char> frame;
  std::string encode_error;
  if (!EncodeWorkerFrame(kind, payload, &frame, &encode_error)) {
    if (error != nullptr) *error = encode_error;
    return false;
  }
  return SendAllBounded(fd, frame.data(), frame.size(), error);
}

/// Incremental frame reader.  Bytes that arrive after a complete frame stay buffered, so a
/// request frame and a shutdown frame that coalesce in one read are both served.
class WorkerChannel
{
 public:
  enum class Status
  {
    kFrame,
    kEof,
    kError,
  };

  explicit WorkerChannel(int fd) : fd_(fd) {}

  Status ReadNextFrame(WorkerMessageKind* kind, std::vector<unsigned char>* payload,
                       std::string* error)
  {
    for (;;) {
      if (inbox_.size() >= kFrameHeaderBytes) {
        std::uint32_t payload_bytes = 0;
        for (int index = 0; index < 4; ++index) {
          payload_bytes |=
              static_cast<std::uint32_t>(inbox_[kPayloadBytesOffset + static_cast<std::size_t>(index)])
              << (8 * index);
        }
        if (payload_bytes > kMaxWorkerMessageBytes) {
          if (error != nullptr) *error = "parent frame exceeds the 8 MiB message cap";
          return Status::kError;
        }
        const std::size_t frame_bytes = kFrameHeaderBytes + payload_bytes;
        if (inbox_.size() >= frame_bytes) {
          std::string decode_error;
          if (!DecodeWorkerFrame(inbox_.data(), frame_bytes, kind, payload, &decode_error)) {
            if (error != nullptr) *error = std::string("malformed parent frame: ") + decode_error;
            return Status::kError;
          }
          inbox_.erase(inbox_.begin(), inbox_.begin() + static_cast<std::ptrdiff_t>(frame_bytes));
          return Status::kFrame;
        }
      }
      unsigned char buffer[65536];
      const ssize_t read_bytes = ::recv(fd_, buffer, sizeof(buffer), 0);
      if (read_bytes > 0) {
        inbox_.insert(inbox_.end(), buffer, buffer + read_bytes);
        if (inbox_.size() > kMaxWorkerMessageBytes + kFrameHeaderBytes) {
          if (error != nullptr) *error = "request stream exceeded the 8 MiB message cap";
          return Status::kError;
        }
        continue;
      }
      if (read_bytes == 0) return Status::kEof;
      if (errno == EINTR) continue;
      if (error != nullptr) {
        *error = std::string("request channel read failed: ") + std::strerror(errno);
      }
      return Status::kError;
    }
  }

 private:
  int fd_{-1};
  std::vector<unsigned char> inbox_;
};

/// Validate the semantic request fields the worker needs before it samples.
bool ValidateRequest(const PlannerRequest& request, std::string* error)
{
  if (request.request_id == kPendingRequestId) {
    if (error != nullptr) *error = "planner request has no request id";
    return false;
  }
  if (!TaskIdentityIsUnguided(request.task)) {
    if (error != nullptr) *error = "planner request task mode is not unguided continuation";
    return false;
  }
  // The engagement overlay is validated here before any sampling: an unknown mode and a mask
  // that breaks the measured/future rules are both refused, using the single mask rule that the
  // sampler applies again.
  if (!IsSupportedGuidanceMode(request.guidance_mode)) {
    if (error != nullptr) *error = "planner request guidance mode is not supported";
    return false;
  }
  // The velocity overlay is part of the same contract: it must be active on the velocity mode and
  // absent on every other one, and its cost section must be usable before any sampling starts.
  // The codec checks the same function on the wire, so the worker cannot accept a spec the owner
  // would refuse to encode, or the reverse.
  if (!ValidateVelocityGuidanceSpec(request.guidance_mode, request.velocity_guidance, error))
    return false;
  // The worker accepts both frozen mask shapes: the measured-history mask and the training
  // history fill.  The controller decides which one it sends; the worker only refuses a mask
  // that is neither.
  if (!ValidateRequestCleanMask(request.clean_mask, request.guidance_mode, error,
                                /*allow_unknown_history=*/true))
    return false;
  if (request.valid_until_tick != request.source_tick + static_cast<SourceTick>(kFutureSteps)) {
    if (error != nullptr) *error = "planner request horizon is not the fixed 33-row suffix";
    return false;
  }
  return true;
}

PlannerResult FailureResult(const PlannerRequest& request, const std::string& detail)
{
  PlannerResult result;
  result.request_id = request.request_id;
  result.policy_generation = request.policy_generation;
  result.trial_generation = request.trial_generation;
  result.source_sample_id = request.source_sample_id;
  result.source_tick = request.source_tick;
  result.valid_until_tick = request.valid_until_tick;
  result.success = false;
  result.error = detail;
  return result;
}

/// Worker-local monotonic microseconds, used only as bounded telemetry for produced_time_us.
/// The owner never compares this value with its own clock: the two processes have independent
/// monotonic epochs.
MonotonicTimeUs WorkerMonotonicMicros()
{
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/// Emulated denoiser latency for simulation studies.
///
/// A simulation host finishes a 20-pass plan in well under 20 ms.  The Orin robot needs 73-83 ms
/// for the same plan (measured 2026-10-13).  A bounded sleep inside the denoising step lets one
/// built worker reproduce the robot's plan latency in the simulator, and the same lane can be
/// repeated with the switch off.  The delay is applied once per plan request, which is the latency
/// the controller observes on hardware.
///
/// The value comes from the controller's configuration, which passes it on this worker's command
/// line (`--emulated-denoise-delay-ms`).  When the configuration does not declare it, the
/// environment variable `X2_D5_DENOISE_DELAY_MS` applies instead, so a hand-run worker keeps
/// working.  Unset, empty or zero leaves the denoising path unchanged.  An invalid environment
/// value is reported and treated as zero rather than failing the worker, and a valid value is
/// clamped so that a typo cannot stall the lane; a bad command-line value is refused, because the
/// controller wrote it.
constexpr long kMaxEmulatedDenoiseDelayMs = 5000;

/// -1 while no command-line value was given, which leaves the environment in charge.
int emulated_denoise_delay_arg = -1;

/// Parse the command-line value.  Returns false with a report when the value is unusable.
bool SetEmulatedDenoiseDelayArg(const std::string& value)
{
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(value.c_str(), &end, 10);
  if (end == value.c_str() || *end != '\0' || errno != 0 || parsed < 0 ||
      parsed > kMaxEmulatedDenoiseDelayMs) {
    Report("--emulated-denoise-delay-ms must be an integer between 0 and " +
           std::to_string(kMaxEmulatedDenoiseDelayMs) + " (got '" + value + "')");
    return false;
  }
  emulated_denoise_delay_arg = static_cast<int>(parsed);
  return true;
}

int EmulatedDenoiseDelayMs()
{
  static const int delay_ms = [] {
    long requested = 0;
    std::string source = "the environment (X2_D5_DENOISE_DELAY_MS)";
    if (emulated_denoise_delay_arg >= 0) {
      requested = emulated_denoise_delay_arg;
      source = "the configuration";
    } else {
      const char* raw = std::getenv("X2_D5_DENOISE_DELAY_MS");
      if (raw != nullptr && *raw != '\0') {
        char* end = nullptr;
        errno = 0;
        const long parsed = std::strtol(raw, &end, 10);
        if (end == raw || *end != '\0' || errno != 0 || parsed < 0) {
          Report(std::string("X2_D5_DENOISE_DELAY_MS must be a non-negative integer (got '") + raw +
                 "'); emulated denoiser delay is 0 ms");
        } else {
          requested = parsed > kMaxEmulatedDenoiseDelayMs ? kMaxEmulatedDenoiseDelayMs : parsed;
          if (requested != parsed) {
            Report("X2_D5_DENOISE_DELAY_MS " + std::to_string(parsed) + " exceeds the " +
                   std::to_string(kMaxEmulatedDenoiseDelayMs) +
                   " ms emulation bound; emulated denoiser delay is " + std::to_string(requested) +
                   " ms");
          }
        }
      }
    }
    // Always report the effective value, including zero, so a comparison run states whether the
    // emulation was active instead of leaving the reader to infer it from a missing line.
    Report("emulated denoiser delay: " + std::to_string(requested) + " ms per plan (" +
           (requested > 0 ? "switch on" : "switch off") + "), from " + source);
    return static_cast<int>(requested);
  }();
  return delay_ms;
}

// ---------------------------------------------------------------------------
// Optional final-trajectory dump (X2_DEBUG=1)
// ---------------------------------------------------------------------------
//
// The sampler returns the whole 41x167 window.  Rows 9..40 are the generated future; the latent
// slice of rows 8..40 is the plan the controller decodes and executes, one row per control tick.
// Dumping it separates "what the model intends" from "what the robot then did", which is the
// question a still-standing robot cannot answer from the command stream alone.
//
// The worker runs off the control thread and owns no command, so this costs the controller nothing.
// Records stay bounded: the first plans cover startup, then a sparse sample, with a hard cap.
// Writes are best-effort and never fail a plan.

/// One record only: the plan built on the injected encoder history.  A population of candidates was
/// useful while the question was what the model does over a run; the question now is what it does
/// with the injected history, and one record answers that without a candidate set to explain.
constexpr int kPlanDumpMaxRecords = 1;
constexpr int kPlanDumpStateRecords = 1;

/// The injected encoder history writes ordinary rows with content.  The zero-fill start leaves the
/// eight past rows holding the exact raw-zero token.  Content in row 0 therefore identifies the plan
/// built on the injected history, which is the only one this dump keeps.
bool HistoryRowsCarryContent(const PlannerRequest &request)
{
  for (int col = 0; col < kStateDim; ++col) {
    if (request.clean_tokens[0][static_cast<std::size_t>(col)] != 0.0f) return true;
  }
  for (int col = 0; col < kLatentDim; ++col) {
    if (request.clean_tokens[0][static_cast<std::size_t>(kStateDim + col)] != 0.0f) return true;
  }
  return false;
}

bool PlanDumpEnabled()
{
  static const bool enabled = (std::getenv("X2_DEBUG") != nullptr);
  return enabled;
}

void MaybeDumpPlanTrajectory(const PlannerRequest &request, const TokenWindow &tokens)
{
  if (!PlanDumpEnabled()) return;
  static int written = 0;
  if (written >= kPlanDumpMaxRecords) return;
  if (!HistoryRowsCarryContent(request)) return;
  const int index = 0;  // one record, so the state rows are always written
  static std::ofstream out;
  if (!out.is_open()) {
    std::error_code ec;
    std::filesystem::create_directories("logs/hardware_runs", ec);
    out.open("logs/hardware_runs/d5-plan.jsonl", std::ios::out | std::ios::trunc);
    if (!out.is_open()) return;
  }
  out << "{\"request_id\":" << request.request_id << ",\"source_tick\":" << request.source_tick
      << ",\"source_frame\":" << request.source_frame
      << ",\"guidance_mode\":" << static_cast<int>(request.guidance_mode)
      << ",\"state_clean_rows\":" << static_cast<int>(request.clean_mask.state_clean[8])
      << ",\"conditioning\":[";
  for (std::size_t i = 0; i < request.conditioning.size(); ++i) {
    if (i != 0) out << ',';
    out << request.conditioning[i];
  }
  // The plan rows: the source row 8 followed by the 32 generated future rows.
  // All 41 rows are written: the eight history rows are the injected encoder history, row 8 is the
  // current row and rows 9..40 are the generated future.  The history is what identifies the record,
  // so it belongs in the dump rather than being inferred.
  out << "],\"plan_latents\":[";
  for (int row = 0; row < kWindowRows; ++row) {
    if (row != 0) out << ',';
    out << '[';
    for (int col = 0; col < kLatentDim; ++col) {
      if (col != 0) out << ',';
      out << tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(kStateDim + col)];
    }
    out << ']';
  }
  out << ']';
  if (index < kPlanDumpStateRecords) {
    // The normalized 135-dim state rows: root position (3), root rot6d (6), root linear and
    // angular velocity (3+3), then the twenty body positions (60) and body linear velocities (60).
    out << ",\"plan_states\":[";
    for (int row = 0; row < kWindowRows; ++row) {
      if (row != 0) out << ',';
      out << '[';
      for (int col = 0; col < kStateDim; ++col) {
        if (col != 0) out << ',';
        out << tokens[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)];
      }
      out << ']';
    }
    out << ']';
    out << ",\"state_clean\":[";
    for (int row = 0; row < kWindowRows; ++row) {
      if (row != 0) out << ',';
      out << (request.clean_mask.state_clean[static_cast<std::size_t>(row)] ? 1 : 0);
    }
    out << ']';
    // The latent clean bits are printed beside the state bits: the current row's latent is not
    // fixed, so the sampler generates it against whatever state the current row carries.
    out << ",\"latent_clean\":[";
    for (int row = 0; row < kWindowRows; ++row) {
      if (row != 0) out << ',';
      out << (request.clean_mask.latent_clean[static_cast<std::size_t>(row)] ? 1 : 0);
    }
    out << ']';
  }
  out << "}\n";
  out.flush();
  ++written;
}

/// Run one planner inference: the update rule the request names.  A DDIM request runs the frozen
/// schedule and exactly the DDIM sampler from numerics; an Euler x0 request runs the bounded flow
/// sampler over the request's own ladder.  The worker never decodes an action and never publishes a
/// raw latent.
bool RunPlannerRequest(const PlannerRequest& request, const DenoiserCall& denoiser,
                       PlannerResult* result, std::string* error)
{
  // The sampler description is selected and validated BEFORE the emulated latency is paid, which
  // is the order the DDIM-only version had: the frozen schedule was built, the sleep ran, and only
  // then did the sampler run.  A malformed request therefore still fails without sleeping, and the
  // DDIM branch keeps its exact schedule error text.
  DiffusionSchedule schedule;
  FlowGrid grid;
  switch (request.sampler_method) {
    case SamplerMethod::DDIM: {
      std::string schedule_error;
      if (!BuildFrozenSchedule(request.alpha_bars, &schedule, &schedule_error)) {
        if (error != nullptr) {
          *error = schedule_error.empty() ? std::string("the frozen schedule is invalid")
                                          : schedule_error;
        }
        return false;
      }
      break;
    }
    case SamplerMethod::EULER_X0: {
      // The payload carries the ladder, not the pair.  `levels[0]` is the process maximum by
      // contract, and the ladder must be exactly the one BuildFlowGrid derives from it: a merely
      // plausible ladder is refused here too, so the worker never samples a grid a descriptor
      // could not have declared.
      std::string grid_error;
      if (!BuildFlowGrid(request.flow_grid.max_level, request.flow_grid.steps, &grid, &grid_error)) {
        if (error != nullptr) {
          *error = grid_error.empty() ? std::string("the request flow grid is invalid") : grid_error;
        }
        return false;
      }
      for (int level = 0; level <= grid.steps; ++level) {
        if (request.flow_grid.levels[static_cast<std::size_t>(level)] !=
            grid.levels[static_cast<std::size_t>(level)]) {
          if (error != nullptr) {
            *error = "the request flow grid does not equal the grid derived from its levels";
          }
          return false;
        }
      }
      break;
    }
    default:
      // Unreachable through the codec, which refuses an unknown method; kept so a request built
      // in-process can never fall through to a sampler that was not selected.
      if (error != nullptr) *error = "the planner request declares an unknown sampler method";
      return false;
  }
  SamplerConditions conditions;
  conditions.clean_tokens = request.clean_tokens;
  conditions.clean_mask = request.clean_mask;
  conditions.task_mode = request.guidance_mode;
  conditions.velocity_guidance = request.velocity_guidance;
  TokenWindow tokens;
  std::string sampler_error;
  // Emulated robot-side denoiser latency, inside the denoising step and before the sampler.  The
  // switch is read once per process, so a lane comparison needs no rebuild.
  if (const int emulated_delay_ms = EmulatedDenoiseDelayMs(); emulated_delay_ms > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(emulated_delay_ms));
  }
  if (request.sampler_method == SamplerMethod::EULER_X0) {
    FlowDiagnostics diagnostics;
    if (!RunEulerFlowSampler(denoiser, grid, conditions, request.initial_noise, &tokens, &diagnostics,
                             &sampler_error)) {
      if (error != nullptr) {
        *error = sampler_error.empty() ? std::string("the Euler flow sampler failed") : sampler_error;
      }
      return false;
    }
  } else {
    DdimDiagnostics diagnostics;
    if (!RunDdimSampler(denoiser, schedule, conditions, request.initial_noise, &tokens, &diagnostics,
                        &sampler_error)) {
      if (error != nullptr) {
        *error = sampler_error.empty() ? std::string("the DDIM sampler failed") : sampler_error;
      }
      return false;
    }
  }
  MaybeDumpPlanTrajectory(request, tokens);
  PlannerResult built;
  built.request_id = request.request_id;
  built.policy_generation = request.policy_generation;
  built.trial_generation = request.trial_generation;
  built.source_sample_id = request.source_sample_id;
  built.source_tick = request.source_tick;
  built.valid_until_tick = request.valid_until_tick;
  built.produced_time_us = WorkerMonotonicMicros();
  built.tokens = tokens;
  built.success = true;
  *result = built;
  return true;
}

}  // namespace

int RunDiffusionPlannerWorkerMain(int argc, char** argv)
{
  if (argc < 2) {
    Report("usage: <worker> <request_channel_path> --denoiser-fd <inherited descriptor>");
    return kWorkerExitUsage;
  }
  const std::string channel_path = argv[1];
  long asset_fd = -1;
  OrtExecutionProviderConfig denoiser_provider;
  for (int index = 2; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--denoiser-fd") {
      if (asset_fd >= 0) {
        Report("--denoiser-fd was given more than once");
        return kWorkerExitUsage;
      }
      if (index + 1 >= argc) {
        Report("--denoiser-fd requires an inherited descriptor number");
        return kWorkerExitUsage;
      }
      const std::string value = argv[++index];
      char* end = nullptr;
      errno = 0;
      const long parsed = std::strtol(value.c_str(), &end, 10);
      if (value.empty() || end == value.c_str() || *end != '\0' || errno != 0 ||
          parsed < kMinInheritedAssetFd || parsed > kMaxInheritedAssetFd) {
        Report("--denoiser-fd requires a descriptor number between 3 and 65535");
        return kWorkerExitUsage;
      }
      asset_fd = parsed;
      continue;
    }
    if (argument == "--execution-provider") {
      if (index + 1 >= argc) {
        Report("--execution-provider requires a name");
        return kWorkerExitUsage;
      }
      denoiser_provider.name = argv[++index];
      continue;
    }
    if (argument == "--execution-provider-device") {
      if (index + 1 >= argc) {
        Report("--execution-provider-device requires a number");
        return kWorkerExitUsage;
      }
      char* end = nullptr;
      errno = 0;
      const long parsed = std::strtol(argv[++index], &end, 10);
      if (end == argv[index] || *end != '\0' || errno != 0 || parsed < 0 || parsed > 65535) {
        Report("--execution-provider-device requires a number between 0 and 65535");
        return kWorkerExitUsage;
      }
      denoiser_provider.device_id = static_cast<int>(parsed);
      continue;
    }
    if (argument == "--emulated-denoise-delay-ms") {
      if (index + 1 >= argc) {
        Report("--emulated-denoise-delay-ms requires a value");
        return kWorkerExitUsage;
      }
      if (!SetEmulatedDenoiseDelayArg(argv[++index])) return kWorkerExitUsage;
      continue;
    }
    if (argument == "--trt-tf32-enable" || argument == "--trt-fp16-enable") {
      if (index + 1 >= argc) {
        Report(argument + " requires 0 or 1");
        return kWorkerExitUsage;
      }
      const std::string value = argv[++index];
      if (value != "0" && value != "1") {
        Report(argument + " requires 0 or 1");
        return kWorkerExitUsage;
      }
      if (argument == "--trt-tf32-enable") denoiser_provider.trt_tf32_enable = value == "1";
      else denoiser_provider.trt_fp16_enable = value == "1";
      continue;
    }
    Report("unsupported worker argument: " + argument);
    return kWorkerExitUsage;
  }
  if (asset_fd < 0) {
    Report("the sealed denoiser descriptor argument --denoiser-fd is required");
    return kWorkerExitUsage;
  }

  // Report the emulation setting once, before any channel or session work, so every run's worker
  // log carries the provenance of its denoiser latency.
  EmulatedDenoiseDelayMs();

  // The verified bytes are captured from the sealed inherited descriptor before any channel or
  // session work: the worker never reopens a model pathname.
  std::string error;
  std::vector<unsigned char> model_bytes;
  if (!ReadSealedAssetFd(static_cast<int>(asset_fd), &model_bytes, &error)) {
    Report(error);
    ::close(static_cast<int>(asset_fd));
    return kWorkerExitStartup;
  }
  ::close(static_cast<int>(asset_fd));

  int channel_fd = -1;
  if (!ConnectToChannel(channel_path, &channel_fd, &error)) {
    Report(error);
    return kWorkerExitStartup;
  }

  // The denoiser session is created here, after exec, in this process only.
  const DenoiserFactory factory = MakeOrtDenoiserFactory(denoiser_provider);
  if (!factory) {
    Report("no denoiser factory is available in this worker build");
    ::close(channel_fd);
    return kWorkerExitStartup;
  }
  DenoiserCall denoiser;
  if (!factory(model_bytes, &denoiser, &error)) {
    Report(error.empty() ? std::string("the denoiser session could not be created") : error);
    ::close(channel_fd);
    return kWorkerExitStartup;
  }

  // Accelerator kernel compilation happens on the first real execution, not at session creation.
  // A device with no shipped binary for its architecture makes the driver compile the graph's
  // PTX to SASS, which takes tens of seconds, and the result is cached by the driver afterwards.
  // Pay it here, before the worker reports READY, so it lands during controller startup and never
  // inside the D5 warmup bound.  The CPU provider compiles nothing and keeps its path unchanged.
  if (denoiser_provider.name != "cpu") {
    const auto warm_start = std::chrono::steady_clock::now();
    Report("denoiser warm call starting (" + denoiser_provider.name + ")");
    std::string warm_error;
    if (!x2::d5::RunDenoiserWarmCall(denoiser, &warm_error)) {
      Report("denoiser warm call failed: " + warm_error);
      ::close(channel_fd);
      return kWorkerExitStartup;
    }
    const double warm_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - warm_start)
                               .count();
    Report("denoiser warm call (" + denoiser_provider.name + "): " + std::to_string(warm_ms) +
           " ms");
  }

  const std::vector<unsigned char> empty_payload;
  if (!SendFrame(channel_fd, WorkerMessageKind::READY, empty_payload, &error)) {
    Report(error);
    ::close(channel_fd);
    return kWorkerExitProtocol;
  }

  WorkerChannel channel(channel_fd);
  for (;;) {
    WorkerMessageKind kind = WorkerMessageKind::READY;
    std::vector<unsigned char> payload;
    std::string read_error;
    const WorkerChannel::Status status = channel.ReadNextFrame(&kind, &payload, &read_error);
    if (status == WorkerChannel::Status::kEof) {
      ::close(channel_fd);
      return kWorkerExitOk;
    }
    if (status == WorkerChannel::Status::kError) {
      Report(read_error);
      ::close(channel_fd);
      return kWorkerExitProtocol;
    }
    if (kind == WorkerMessageKind::SHUTDOWN) {
      ::close(channel_fd);
      return kWorkerExitOk;
    }
    if (kind != WorkerMessageKind::PLANNER_REQUEST) {
      Report("received a message kind the worker does not accept");
      ::close(channel_fd);
      return kWorkerExitProtocol;
    }
    PlannerRequest request;
    std::string decode_error;
    if (!DecodePlannerRequestPayload(payload.data(), payload.size(), &request, &decode_error)) {
      Report("malformed planner request: " + decode_error);
      ::close(channel_fd);
      return kWorkerExitProtocol;
    }
    PlannerResult result;
    std::string work_error;
    if (!ValidateRequest(request, &work_error)) {
      result = FailureResult(request, work_error);
    } else if (!RunPlannerRequest(request, denoiser, &result, &work_error)) {
      result = FailureResult(request, work_error);
    }
    std::vector<unsigned char> result_payload;
    std::string encode_error;
    if (!EncodePlannerResultPayload(result, &result_payload, &encode_error)) {
      Report("planner result could not be encoded: " + encode_error);
      ::close(channel_fd);
      return kWorkerExitProtocol;
    }
    if (!SendFrame(channel_fd, WorkerMessageKind::PLANNER_RESULT, result_payload, &error)) {
      Report(error);
      ::close(channel_fd);
      return kWorkerExitProtocol;
    }
  }
}

}  // namespace x2::d5
