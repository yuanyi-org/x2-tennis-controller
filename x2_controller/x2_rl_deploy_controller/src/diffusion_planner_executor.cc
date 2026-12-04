// D5 spawned planner executor.
//
// The executor launches the worker executable, waits for its ready frame, hands it one request
// at a time over a bounded private socket and reaps the exact child on shutdown.  The worker
// creates its denoiser session after exec; the executor only passes the verified bytes through
// a sealed inherited descriptor.
//
// Behavior authority (read-only reference):
//   ../mjlab/src/mjlab/tasks/tracking/diffusion/planner_executor.py

#include "x2_rl_deploy_controller/diffusion_planner_executor.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_internal.h"
#include "x2_rl_deploy_controller/diffusion_protocol.h"

namespace x2::d5 {

// ---------------------------------------------------------------------------
// Spawned planner executor
// ---------------------------------------------------------------------------

namespace {

/// Validate the explicit boot parameters before any socket or process is created.
bool ValidateBootParams(const PlannerWorkerBootParams& params, std::string* error)
{
  if (params.executable_path.empty() || params.executable_path[0] != '/') {
    if (error != nullptr) *error = "worker executable_path must be a non-empty absolute path";
    return false;
  }
  if (params.request_channel_path.empty() || params.request_channel_path[0] != '/') {
    if (error != nullptr) *error = "worker request_channel_path must be a non-empty absolute path";
    return false;
  }
  if (params.request_channel_path.size() >= sizeof(sockaddr_un::sun_path)) {
    if (error != nullptr) *error = "worker request_channel_path is longer than the unix socket limit";
    return false;
  }
  if (!params.create_denoiser_after_exec) {
    if (error != nullptr) *error = "the planner worker must create its denoiser after exec";
    return false;
  }
  if (params.max_message_bytes == 0 || params.max_message_bytes > kMaxWorkerMessageBytes) {
    if (error != nullptr) *error = "worker max_message_bytes must be within the 8 MiB message cap";
    return false;
  }
  if (params.ready_timeout_ms <= 0 || params.shutdown_timeout_ms < 0 ||
      params.terminate_grace_ms < 0) {
    if (error != nullptr) *error = "worker timeouts must be bounded and non-negative";
    return false;
  }
  if (params.verified_denoiser_bytes.empty()) {
    if (error != nullptr) {
      *error = "the verified denoiser bytes are required to boot the planner worker";
    }
    return false;
  }
  if (!IsKnownOrtExecutionProviderName(params.denoiser_execution_provider.name)) {
    if (error != nullptr) {
      *error = "unknown D5 denoiser execution provider '" + params.denoiser_execution_provider.name + "'";
    }
    return false;
  }
  if (params.denoiser_execution_provider.device_id < 0) {
    if (error != nullptr) *error = "D5 denoiser execution provider device_id must be >= 0";
    return false;
  }
  if (params.denoiser_execution_provider.name == "tensorrt" &&
      !params.denoiser_execution_provider.trt_tf32_enable) {
    if (error != nullptr) {
      *error = "D5 denoiser TensorRT TF32 cannot be disabled through ONNX Runtime options";
    }
    return false;
  }
  if (params.denoiser_execution_provider.name == "tensorrt" &&
      params.denoiser_execution_provider.trt_fp16_enable) {
    if (error != nullptr) *error = "D5 denoiser TensorRT FP16 is disabled";
    return false;
  }
  for (const std::string& argument : params.arguments) {
    if (argument == "--denoiser" || argument == "--denoiser-fd" ||
        argument == "--execution-provider" || argument == "--execution-provider-device" ||
        argument == "--trt-tf32-enable" || argument == "--trt-fp16-enable" ||
        argument == "--emulated-denoise-delay-ms") {
      if (error != nullptr) {
        *error = "the denoiser asset and execution provider are passed only by the worker boot contract";
      }
      return false;
    }
  }
  return true;
}

/// Seals the executor applies to the asset memfd before fork/exec: the child can read the exact
/// verified bytes but can never shrink, grow or rewrite them.
constexpr int kAssetSealMask = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL;

/// Create the one sealed, inheritable memfd that carries the exact bytes the bundle loader
/// consumed and hashed.  It is created before fork/exec, so the worker creates its session from
/// this immutable descriptor and never reopens a relative bundle path.  Returns the inherited
/// descriptor number, or -1 with an explicit error.
int CreateSealedAssetDescriptor(const std::vector<unsigned char>& bytes, std::string* error)
{
  // MFD_ALLOW_SEALING is required before the file can be sealed, and MFD_CLOEXEC keeps the
  // sealing descriptor out of the child: only the F_DUPFD copy below survives exec.
  const int memfd = ::memfd_create("x2-d5-denoiser", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  if (memfd < 0) {
    if (error != nullptr) {
      *error = std::string("denoiser asset memfd could not be created: ") + std::strerror(errno);
    }
    return -1;
  }
  std::size_t written = 0;
  while (written < bytes.size()) {
    const ssize_t write_bytes = ::write(memfd, bytes.data() + written, bytes.size() - written);
    if (write_bytes > 0) {
      written += static_cast<std::size_t>(write_bytes);
      continue;
    }
    if (write_bytes < 0 && errno == EINTR) continue;
    if (error != nullptr) {
      *error = std::string("denoiser asset memfd could not be written: ") + std::strerror(errno);
    }
    ::close(memfd);
    return -1;
  }
  if (::fcntl(memfd, F_ADD_SEALS, kAssetSealMask) != 0) {
    if (error != nullptr) {
      *error = std::string("denoiser asset memfd could not be sealed: ") + std::strerror(errno);
    }
    ::close(memfd);
    return -1;
  }
  // F_DUPFD returns a descriptor above the standard streams with FD_CLOEXEC cleared, so the
  // worker inherits exactly this one asset descriptor across exec.
  const int inherited = ::fcntl(memfd, F_DUPFD, 3);
  if (inherited < 0) {
    if (error != nullptr) {
      *error = std::string("denoiser asset descriptor could not be inherited: ") +
               std::strerror(errno);
    }
    ::close(memfd);
    return -1;
  }
  ::close(memfd);
  return inherited;
}

/// Bounded channel write, used only on the close path (completing a pending frame and sending the
/// shutdown frame).  The owner submit/poll path never calls it: a resistant worker must not stall
/// the 50 Hz owner thread, so the owner advances its own offset without waiting for writability.
constexpr int kChannelWriteTimeoutMs = 1000;

bool SendAllBounded(int fd, const unsigned char* data, std::size_t size, int timeout_ms,
                    std::string* error)
{
  std::size_t sent = 0;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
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
        if (error != nullptr) *error = "worker channel write timed out";
        return false;
      }
      const auto remaining_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      struct pollfd descriptor {
        fd, POLLOUT, 0
      };
      const int ready = ::poll(&descriptor, 1, static_cast<int>(std::min<std::int64_t>(remaining_ms, 20)));
      if (ready < 0 && errno != EINTR) {
        if (error != nullptr) {
          *error = std::string("worker channel poll failed: ") + std::strerror(errno);
        }
        return false;
      }
      continue;
    }
    if (error != nullptr) {
      *error = std::string("worker channel write failed: ") + std::strerror(errno);
    }
    return false;
  }
  return true;
}

/// Read every byte that is currently available without blocking on inference.
bool DrainInbox(int fd, std::vector<unsigned char>* inbox, bool* eof, std::string* error)
{
  *eof = false;
  unsigned char buffer[65536];
  for (;;) {
    const ssize_t read_bytes = ::recv(fd, buffer, sizeof(buffer), MSG_DONTWAIT);
    if (read_bytes > 0) {
      inbox->insert(inbox->end(), buffer, buffer + read_bytes);
      if (inbox->size() > kMaxWorkerMessageBytes + kWorkerFrameHeaderBytes) {
        if (error != nullptr) *error = "worker result stream exceeded the 8 MiB message cap";
        return false;
      }
      continue;
    }
    if (read_bytes == 0) {
      *eof = true;
      return true;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) return true;
    if (error != nullptr) {
      *error = std::string("worker channel read failed: ") + std::strerror(errno);
    }
    return false;
  }
}

enum class FrameParseStatus
{
  kComplete,
  kIncomplete,
  kInvalid,
};

/// Parse one complete frame off the front of `inbox` and consume its bytes.
FrameParseStatus ParseFrameFromInbox(std::vector<unsigned char>* inbox, WorkerMessageKind* kind,
                                     std::vector<unsigned char>* payload, std::string* error)
{
  if (inbox->size() < kWorkerFrameHeaderBytes) return FrameParseStatus::kIncomplete;
  std::uint32_t payload_bytes = 0;
  for (int index = 0; index < 4; ++index) {
    payload_bytes |= static_cast<std::uint32_t>((*inbox)[12 + static_cast<std::size_t>(index)])
                     << (8 * index);
  }
  if (payload_bytes > kMaxWorkerMessageBytes) {
    if (error != nullptr) *error = "worker frame declared a payload above the 8 MiB message cap";
    return FrameParseStatus::kInvalid;
  }
  const std::size_t frame_bytes = kWorkerFrameHeaderBytes + payload_bytes;
  if (inbox->size() < frame_bytes) return FrameParseStatus::kIncomplete;
  std::string decode_error;
  if (!DecodeWorkerFrame(inbox->data(), frame_bytes, kind, payload, &decode_error)) {
    if (error != nullptr) *error = "malformed worker frame: " + decode_error;
    return FrameParseStatus::kInvalid;
  }
  inbox->erase(inbox->begin(), inbox->begin() + static_cast<std::ptrdiff_t>(frame_bytes));
  return FrameParseStatus::kComplete;
}

}  // namespace

struct SpawnedPlannerExecutor::Impl
{
  explicit Impl(PlannerWorkerBootParams boot_params) : params(std::move(boot_params)) {}

  ~Impl() { CloseOwnedChild(); }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;

  void RecordFatal(const std::string& detail)
  {
    fatal = true;
    if (fatal_error.empty()) fatal_error = detail.substr(0, kMaxErrorTextBytes);
  }

  void ReleaseChannels()
  {
    if (conn_fd >= 0) {
      ::close(conn_fd);
      conn_fd = -1;
    }
    if (listen_fd >= 0) {
      ::close(listen_fd);
      listen_fd = -1;
    }
    if (channel_bound) {
      ::unlink(params.request_channel_path.c_str());
      channel_bound = false;
    }
  }

  /// Advance the one pending outbound frame without ever waiting for socket writability.  A full
  /// socket buffer leaves the unsent suffix owned here and pending: the offset advances on a
  /// later owner Poll, and the frame is never truncated or replaced by a newer request.  Only a
  /// real channel error fails.
  bool FlushOutbound(std::string* error)
  {
    if (outbound_offset >= outbound.size()) {
      outbound.clear();
      outbound_offset = 0;
      return true;
    }
    if (conn_fd < 0) {
      if (error != nullptr) *error = "planner worker channel is not open";
      return false;
    }
    while (outbound_offset < outbound.size()) {
      const ssize_t written =
          ::send(conn_fd, outbound.data() + outbound_offset, outbound.size() - outbound_offset,
                 MSG_NOSIGNAL | MSG_DONTWAIT);
      if (written > 0) {
        outbound_offset += static_cast<std::size_t>(written);
        continue;
      }
      if (written < 0 && errno == EINTR) continue;
      if (written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return true;
      if (error != nullptr) {
        *error = std::string("worker channel write failed: ") + std::strerror(errno);
      }
      return false;
    }
    outbound.clear();
    outbound_offset = 0;
    return true;
  }

  /// Read the single startup frame with a bounded deadline.  Bytes that arrive after the frame
  /// stay buffered in `inbox` for the control path; they are never dropped.
  bool ReadStartupFrame(WorkerMessageKind* kind, std::vector<unsigned char>* payload,
                        std::string* error)
  {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(params.ready_timeout_ms);
    for (;;) {
      std::string frame_error;
      const FrameParseStatus status = ParseFrameFromInbox(&inbox, kind, payload, &frame_error);
      if (status == FrameParseStatus::kComplete) return true;
      if (status == FrameParseStatus::kInvalid) {
        if (error != nullptr) *error = frame_error;
        return false;
      }
      if (PollChildExit()) {
        if (error != nullptr) {
          *error = "planner worker exited during initialization (exit code " +
                   std::to_string(exit_code) + ")";
        }
        return false;
      }
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        if (error != nullptr) *error = "worker initialization timed out before its ready frame";
        return false;
      }
      const auto remaining_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      struct pollfd descriptor {
        conn_fd, POLLIN, 0
      };
      const int ready =
          ::poll(&descriptor, 1, static_cast<int>(std::min<std::int64_t>(remaining_ms, 20)));
      if (ready < 0) {
        if (errno == EINTR) continue;
        if (error != nullptr) {
          *error = std::string("worker channel poll failed: ") + std::strerror(errno);
        }
        return false;
      }
      if (ready == 0) continue;
      unsigned char buffer[65536];
      const ssize_t read_bytes = ::recv(conn_fd, buffer, sizeof(buffer), 0);
      if (read_bytes > 0) {
        inbox.insert(inbox.end(), buffer, buffer + read_bytes);
        if (inbox.size() > kMaxWorkerMessageBytes + kWorkerFrameHeaderBytes) {
          if (error != nullptr) *error = "worker startup stream exceeded the 8 MiB message cap";
          return false;
        }
        continue;
      }
      if (read_bytes == 0) {
        if (error != nullptr) *error = "worker channel closed before its ready frame";
        return false;
      }
      if (errno == EINTR) continue;
      if (error != nullptr) {
        *error = std::string("worker channel read failed: ") + std::strerror(errno);
      }
      return false;
    }
  }

  /// Check the exact owned process without blocking, reaping it exactly once.
  bool PollChildExit()
  {
    if (reaped || child <= 0) return reaped;
    int status = 0;
    const pid_t waited = ::waitpid(child, &status, WNOHANG);
    if (waited == child) {
      reaped = true;
      have_exit_code = true;
      exit_code = WIFEXITED(status) ? WEXITSTATUS(status)
                                    : (WIFSIGNALED(status) ? -WTERMSIG(status) : -1);
    } else if (waited < 0 && errno == ECHILD) {
      reaped = true;
    }
    return reaped;
  }

  /// Bounded terminate/kill escalation for the exact child, then release the channel.
  bool CloseOwnedChild()
  {
    submission_closed = true;
    if (!reaped && child > 0) {
      if (conn_fd >= 0) {
        // A partially written request frame is completed here, never truncated: the shutdown
        // frame is only sent when the stream is byte-exact.  This wait is outside the owner
        // action loop, unlike the owner-path submit, which never waits.
        bool stream_intact = true;
        if (outbound_offset < outbound.size()) {
          std::string flush_error;
          stream_intact = SendAllBounded(conn_fd, outbound.data() + outbound_offset,
                                         outbound.size() - outbound_offset,
                                         kChannelWriteTimeoutMs, &flush_error);
        }
        outbound.clear();
        outbound_offset = 0;
        if (stream_intact) {
          std::vector<unsigned char> frame;
          std::string encode_error;
          const std::vector<unsigned char> empty_payload;
          if (EncodeWorkerFrame(WorkerMessageKind::SHUTDOWN, empty_payload, &frame, &encode_error)) {
            std::string send_error;
            SendAllBounded(conn_fd, frame.data(), frame.size(), kChannelWriteTimeoutMs, &send_error);
          }
        }
      }
      const auto graceful_deadline = std::chrono::steady_clock::now() +
                                     std::chrono::milliseconds(params.shutdown_timeout_ms);
      while (!PollChildExit() && std::chrono::steady_clock::now() < graceful_deadline) {
        bool eof = false;
        std::string drain_error;
        if (conn_fd >= 0) DrainInbox(conn_fd, &inbox, &eof, &drain_error);
        inbox.clear();
        SleepMillis(2);
      }
      if (!PollChildExit()) {
        if (params.terminate_grace_ms > 0) ::kill(child, SIGTERM);
        const auto terminate_deadline = std::chrono::steady_clock::now() +
                                        std::chrono::milliseconds(params.terminate_grace_ms);
        while (!PollChildExit() && std::chrono::steady_clock::now() < terminate_deadline) {
          SleepMillis(2);
        }
      }
      if (!PollChildExit()) {
        ::kill(child, SIGKILL);
        const auto kill_deadline = std::chrono::steady_clock::now() +
                                   std::chrono::milliseconds(params.terminate_grace_ms);
        while (!PollChildExit() && std::chrono::steady_clock::now() < kill_deadline) {
          SleepMillis(2);
        }
      }
    }
    outbound.clear();
    outbound_offset = 0;
    ReleaseChannels();
    return reaped;
  }

  PlannerWorkerBootParams params;
  int listen_fd{-1};
  int conn_fd{-1};
  pid_t child{-1};
  bool started{false};
  bool submission_closed{false};
  bool reaped{false};
  bool have_exit_code{false};
  int exit_code{-1};
  bool fatal{false};
  std::string fatal_error;
  bool has_active{false};
  RequestId active_request_id{kPendingRequestId};
  PolicyGeneration active_generation{0};
  bool channel_bound{false};
  std::vector<unsigned char> inbox;
  /// At most one bounded outbound frame plus the number of bytes already written.  The owner
  /// never waits for writability: a full buffer leaves the suffix here for a later Poll.
  std::vector<unsigned char> outbound;
  std::size_t outbound_offset{0};
};

SpawnedPlannerExecutor::SpawnedPlannerExecutor(PlannerWorkerBootParams params)
    : impl_(new Impl(std::move(params)))
{
}

SpawnedPlannerExecutor::~SpawnedPlannerExecutor() = default;

SpawnedPlannerExecutor::SpawnedPlannerExecutor(SpawnedPlannerExecutor&&) noexcept = default;

SpawnedPlannerExecutor& SpawnedPlannerExecutor::operator=(SpawnedPlannerExecutor&&) noexcept = default;

bool SpawnedPlannerExecutor::Start(std::string* error)
{
  Impl& state = *impl_;
  if (state.started) {
    if (error != nullptr) *error = "planner executor is already started";
    return false;
  }
  if (state.submission_closed) {
    if (error != nullptr) *error = "planner executor is closed";
    return false;
  }
  std::string detail;
  if (!ValidateBootParams(state.params, &detail)) {
    state.RecordFatal(detail);
    if (error != nullptr) *error = detail;
    return false;
  }

  // The sealed asset descriptor is created before the fork, so the worker inherits the exact
  // closure-verified bytes and never reopens a bundle-relative path after exec.
  const int asset_fd = CreateSealedAssetDescriptor(state.params.verified_denoiser_bytes, &detail);
  if (asset_fd < 0) {
    state.RecordFatal(detail);
    if (error != nullptr) *error = detail;
    return false;
  }

  // The child argv is built before the fork so the child performs no allocation between
  // fork and exec: [executable, request_channel_path, explicit arguments..., --denoiser-fd N].
  std::vector<std::string> argv_strings;
  argv_strings.push_back(state.params.executable_path);
  argv_strings.push_back(state.params.request_channel_path);
  for (const std::string& argument : state.params.arguments) argv_strings.push_back(argument);
  if (state.params.denoiser_execution_provider.name != "cpu") {
    argv_strings.push_back("--execution-provider");
    argv_strings.push_back(state.params.denoiser_execution_provider.name);
    argv_strings.push_back("--execution-provider-device");
    argv_strings.push_back(std::to_string(state.params.denoiser_execution_provider.device_id));
    argv_strings.push_back("--trt-tf32-enable");
    argv_strings.push_back(state.params.denoiser_execution_provider.trt_tf32_enable ? "1" : "0");
    argv_strings.push_back("--trt-fp16-enable");
    argv_strings.push_back(state.params.denoiser_execution_provider.trt_fp16_enable ? "1" : "0");
  }
  if (state.params.emulated_denoise_delay_ms >= 0) {
    // The configuration owns the emulated latency; the worker reports the effective value.
    argv_strings.push_back("--emulated-denoise-delay-ms");
    argv_strings.push_back(std::to_string(state.params.emulated_denoise_delay_ms));
  }
  argv_strings.push_back("--denoiser-fd");
  argv_strings.push_back(std::to_string(asset_fd));
  std::vector<char*> argv;
  argv.reserve(argv_strings.size() + 1);
  for (std::string& value : argv_strings) argv.push_back(const_cast<char*>(value.c_str()));
  argv.push_back(nullptr);

  const int listening = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (listening < 0) {
    detail = std::string("worker channel socket could not be created: ") + std::strerror(errno);
    ::close(asset_fd);
    state.RecordFatal(detail);
    if (error != nullptr) *error = detail;
    return false;
  }
  state.listen_fd = listening;
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  std::memcpy(address.sun_path, state.params.request_channel_path.c_str(),
              state.params.request_channel_path.size() + 1);
  if (::bind(listening, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
    detail = std::string("worker channel path could not be bound: ") + std::strerror(errno);
    ::close(asset_fd);
    state.RecordFatal(detail);
    state.ReleaseChannels();
    if (error != nullptr) *error = detail;
    return false;
  }
  state.channel_bound = true;
  if (::listen(listening, 1) != 0) {
    detail = std::string("worker channel could not listen: ") + std::strerror(errno);
    ::close(asset_fd);
    state.RecordFatal(detail);
    state.ReleaseChannels();
    if (error != nullptr) *error = detail;
    return false;
  }

  const pid_t child = ::fork();
  if (child < 0) {
    detail = std::string("planner worker could not be forked: ") + std::strerror(errno);
    ::close(asset_fd);
    state.RecordFatal(detail);
    state.ReleaseChannels();
    if (error != nullptr) *error = detail;
    return false;
  }
  if (child == 0) {
    ::close(listening);
    ::execv(state.params.executable_path.c_str(), argv.data());
    ::_exit(127);
  }
  // The child owns the inherited asset descriptor; the parent closes its copy exactly once.
  ::close(asset_fd);
  state.child = child;

  const auto connect_deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(state.params.ready_timeout_ms);
  for (;;) {
    struct pollfd descriptor {
      listening, POLLIN, 0
    };
    const auto now = std::chrono::steady_clock::now();
    if (now >= connect_deadline) {
      detail = "planner worker did not connect its request channel in time";
      break;
    }
    const auto remaining_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(connect_deadline - now).count();
    const int ready = ::poll(&descriptor, 1,
                             static_cast<int>(std::min<std::int64_t>(remaining_ms, 20)));
    if (ready < 0) {
      if (errno == EINTR) continue;
      detail = std::string("worker channel poll failed: ") + std::strerror(errno);
      break;
    }
    if (ready == 0) {
      if (state.PollChildExit()) {
        detail = "planner worker exited during initialization (exit code " +
                 std::to_string(state.exit_code) + ")";
        break;
      }
      continue;
    }
    const int connection = ::accept(listening, nullptr, nullptr);
    if (connection < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      detail = std::string("worker channel accept failed: ") + std::strerror(errno);
      break;
    }
    state.conn_fd = connection;
    // The kernel default send buffer is left exactly as configured by the system: the owner
    // transport never waits for writability, and backpressure is exercised by the lane's
    // test-only oversized request instead of by production socket tuning.
    break;
  }
  if (state.conn_fd < 0) {
    state.RecordFatal(detail);
    state.CloseOwnedChild();
    if (error != nullptr) *error = detail;
    return false;
  }

  // The ready frame is sent only after the worker created its denoiser session.
  WorkerMessageKind kind = WorkerMessageKind::READY;
  std::vector<unsigned char> payload;
  std::string handshake_error;
  if (!state.ReadStartupFrame(&kind, &payload, &handshake_error)) {
    this->impl_->RecordFatal(handshake_error);
    state.CloseOwnedChild();
    if (error != nullptr) *error = handshake_error;
    return false;
  }
  if (kind != WorkerMessageKind::READY || !payload.empty()) {
    detail = "planner worker did not report ready on its initialization frame";
    state.RecordFatal(detail);
    state.CloseOwnedChild();
    if (error != nullptr) *error = detail;
    return false;
  }
  state.started = true;
  return true;
}

bool SpawnedPlannerExecutor::Submit(const PlannerRequest& request, std::string* error)
{
  Impl& state = *impl_;
  if (state.submission_closed || state.reaped) {
    if (error != nullptr) *error = "planner executor is closed";
    return false;
  }
  if (state.fatal) {
    if (error != nullptr) *error = "planner executor is unusable: " + state.fatal_error;
    return false;
  }
  if (!state.started) {
    if (error != nullptr) *error = "planner executor is not started";
    return false;
  }
  if (state.has_active) {
    if (error != nullptr) *error = "one planner request is already active";
    return false;
  }
  if (state.PollChildExit()) {
    const std::string detail = "planner worker exited before submit (exit code " +
                               std::to_string(state.exit_code) + ")";
    state.RecordFatal(detail);
    if (error != nullptr) *error = detail;
    return false;
  }

  std::vector<unsigned char> payload;
  std::string encode_error;
  if (!EncodePlannerRequestPayload(request, &payload, &encode_error)) {
    if (error != nullptr) *error = encode_error;
    return false;
  }
  if (payload.size() > state.params.max_message_bytes) {
    if (error != nullptr) *error = "encoded planner request exceeds the configured message bound";
    return false;
  }
  std::vector<unsigned char> frame;
  if (!EncodeWorkerFrame(WorkerMessageKind::PLANNER_REQUEST, payload, &frame, &encode_error)) {
    if (error != nullptr) *error = encode_error;
    return false;
  }

  // The active tombstone is retained from before the write: a failed send does not prove that
  // the worker did not start the work, so only a matching completion or an explicit bounded
  // close releases ownership.
  state.has_active = true;
  state.active_request_id = request.request_id;
  state.active_generation = request.policy_generation;
  // The frame is owned here until it is completely written.  EAGAIN is not a failure and does
  // not release ownership: the unsent suffix stays pending for the next owner Poll.
  state.outbound = std::move(frame);
  state.outbound_offset = 0;
  std::string send_error;
  if (!state.FlushOutbound(&send_error)) {
    state.RecordFatal(send_error);
    if (error != nullptr) *error = send_error;
    return false;
  }
  return true;
}

bool SpawnedPlannerExecutor::Poll(std::vector<PlannerResult>* results, std::string* error)
{
  Impl& state = *impl_;
  if (results == nullptr) {
    if (error != nullptr) *error = "planner result vector is null";
    return false;
  }
  if (state.submission_closed) return true;
  if (state.conn_fd < 0) {
    const std::string detail = "planner worker channel is not open";
    state.RecordFatal(detail);
    if (error != nullptr) *error = detail;
    return false;
  }

  // Advance any partially written request frame before reading results.  The owner never waits
  // for writability here either.
  std::string flush_error;
  if (!state.FlushOutbound(&flush_error)) {
    state.RecordFatal(flush_error);
    if (error != nullptr) *error = flush_error;
    return false;
  }

  bool eof = false;
  std::string drain_error;
  if (!DrainInbox(state.conn_fd, &state.inbox, &eof, &drain_error)) {
    state.RecordFatal(drain_error);
    if (error != nullptr) *error = drain_error;
    return false;
  }

  int delivered = 0;
  for (;;) {
    WorkerMessageKind kind = WorkerMessageKind::READY;
    std::vector<unsigned char> payload;
    std::string frame_error;
    const FrameParseStatus status =
        ParseFrameFromInbox(&state.inbox, &kind, &payload, &frame_error);
    if (status == FrameParseStatus::kIncomplete) break;
    if (status == FrameParseStatus::kInvalid) {
      state.RecordFatal(frame_error);
      if (error != nullptr) *error = frame_error;
      return false;
    }
    if (kind != WorkerMessageKind::PLANNER_RESULT) {
      const std::string detail = "planner worker sent an unexpected message kind";
      state.RecordFatal(detail);
      if (error != nullptr) *error = detail;
      return false;
    }
    if (!state.has_active) {
      const std::string detail = "planner worker returned a result with no active request";
      state.RecordFatal(detail);
      if (error != nullptr) *error = detail;
      return false;
    }
    PlannerResult result;
    std::string decode_error;
    if (!DecodePlannerResultPayload(payload.data(), payload.size(), &result, &decode_error)) {
      const std::string detail = "malformed planner result: " + decode_error;
      state.RecordFatal(detail);
      if (error != nullptr) *error = detail;
      return false;
    }
    if (result.request_id != state.active_request_id ||
        result.policy_generation != state.active_generation) {
      const std::string detail = "planner result identity does not match the active request";
      state.RecordFatal(detail);
      if (error != nullptr) *error = detail;
      return false;
    }
    state.has_active = false;
    results->push_back(result);
    ++delivered;
    if (delivered > 1) {
      const std::string detail = "planner worker produced more than one completed result";
      state.RecordFatal(detail);
      if (error != nullptr) *error = detail;
      return false;
    }
  }

  if (state.PollChildExit()) {
    if (state.has_active) {
      PlannerResult failure;
      failure.request_id = state.active_request_id;
      failure.policy_generation = state.active_generation;
      failure.success = false;
      failure.error = "planner worker exited before completion (exit code " +
                      std::to_string(state.exit_code) + ")";
      state.has_active = false;
      results->push_back(failure);
    }
    // A dead worker is fatal: submission stays refused until the owner closes the runtime.  No
    // automatic restart happens here.
    state.RecordFatal("planner worker exited with code " + std::to_string(state.exit_code));
    return true;
  }
  if (eof) {
    const std::string detail = "planner result channel closed while the worker was alive";
    state.RecordFatal(detail);
    if (error != nullptr) *error = detail;
    return false;
  }
  return true;
}

bool SpawnedPlannerExecutor::RequestShutdown(std::string* error)
{
  Impl& state = *impl_;
  const bool reaped = state.CloseOwnedChild();
  if (!reaped && state.child > 0) {
    if (error != nullptr) *error = "planner worker did not exit after terminate/kill escalation";
    return false;
  }
  return true;
}

bool SpawnedPlannerExecutor::closed() const
{
  if (!impl_) return true;
  return impl_->submission_closed && impl_->reaped;
}

bool SpawnedPlannerExecutor::worker_alive() const
{
  if (!impl_) return false;
  const Impl& state = *impl_;
  if (state.reaped || state.child <= 0) return false;
  return ::kill(state.child, 0) == 0 || errno != ESRCH;
}

}  // namespace x2::d5
