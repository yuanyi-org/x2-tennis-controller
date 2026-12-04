#pragma once

#include <chrono>
#include <cstdlib>
#include <string>
#include <thread>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

/// Per-frame timing for the controller's 50 Hz inference frame.
///
/// Every stage is a clock read plus an accumulate.  No text is produced while a stage is being
/// timed: the whole frame is measured first, and one summary line is emitted at the END of the
/// frame, so the cost of writing that line can never land inside a measured interval.  The print
/// cost of the previous frame is reported as its own field (`prev_print_us`) so a reader can
/// subtract it from the unaccounted time.
///
/// The accumulator is per-thread.  Only the inference thread marks stages, so the 500 Hz control
/// thread and the estimator process neither read nor write it.  Stage order is temporal and the
/// intervals do not overlap: each `mark` closes the interval opened by the previous mark.
///
/// Stage names match the code seams they measure:
///   service    ServiceDiffusionStartupRequest
///   feed       FeedManagerObservations (adaptor observation build for every lane)
///   mgr_enter  PolicyManager::Tick entry (manager lock, snapshot load)
///   mgr_settick runner SetCurrentTick broadcast
///   mgr_succ   warming successor Produce (adaptor + runner)
///   mgr_owner  owning runner Produce (adaptor + runner inference)
///   mgr_tail   candidate commit, acknowledge, snapshot publish
///   mgr_after  return path through TickManager (evidence capture, diagnostics)
///   post       ServiceHardwareStateLoss + guidance endpoint handover
///
/// A manager tick that commits a handover returns early, so the owner and tail marks are not
/// reached on that tick.  Nothing is lost: the caller's `mgr_after` mark closes the still-open
/// interval, which then carries the handover commit instead.  Read the fields as intervals, not
/// as fixed buckets.
namespace x2::frame_timing
{

enum Stage : int
{
  kService = 0,
  kFeed,
  kManagerEnter,
  kManagerSetTick,
  kManagerSuccessor,
  kManagerOwner,
  kManagerTail,
  kManagerAfter,
  kPost,
  kStageCount
};

inline const char* StageName(int stage)
{
  static const char* const names[kStageCount] = {
      "service", "feed", "mgr_enter", "mgr_settick", "mgr_succ",
      "mgr_owner", "mgr_tail", "mgr_after", "post"};
  return (stage >= 0 && stage < kStageCount) ? names[stage] : "?";
}

inline long long NowUs()
{
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/// One loop iteration's own deadline, and the only rate policy either loop has.
///
/// Construct it FIRST in the iteration: the deadline is this instant plus `period_s`, exactly as
/// a plain `current_time = now(); work; next_time = current_time + period; sleep_until(next_time)`
/// reads.  It holds no state across iterations, so a long cycle cannot leave a deadline behind for
/// the next one to chase: a late cycle starts late, and no cycle ever fires back to back.
///
/// The destructor sleeps, so every exit path of the iteration waits its own remainder - including
/// `continue`, which a sleep written at the end of the body would skip and turn into a spin.
/// A cycle that overruns is not slept at all; the loop then runs at the rate its work allows.
class CycleDeadline
{
 public:
  explicit CycleDeadline(double period_s)
      : at_(std::chrono::steady_clock::now() +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(period_s)))
  {
  }
  ~CycleDeadline()
  {
    const auto woke = std::chrono::steady_clock::now();
    if (at_ > woke) std::this_thread::sleep_until(at_);
  }
  CycleDeadline(const CycleDeadline&)            = delete;
  CycleDeadline& operator=(const CycleDeadline&) = delete;

 private:
  std::chrono::steady_clock::time_point at_;
};

struct Frame
{
  double ms[kStageCount] = {0.0};
  unsigned long long hits[kStageCount] = {0};
  long long last_us = 0;
  long long begin_us = 0;
  long long previous_begin_us = 0;
  double previous_print_ms = 0.0;
  unsigned long long frame_index = 0;

  /// Start a frame: clear the accumulators and open the first interval.  `previous_begin_us` is
  /// carried over so the frame period covers the sleep, the scheduling delay and the previous
  /// frame's print, all of which stay visible in the unaccounted field.
  void Begin()
  {
    for (int i = 0; i < kStageCount; ++i) {
      ms[i] = 0.0;
      hits[i] = 0;
    }
    previous_begin_us = begin_us;
    const long long now = NowUs();
    begin_us = now;
    last_us = now;
    ++frame_index;
  }

  /// Close the interval opened by the previous mark and add it to `stage`.
  void Mark(Stage stage)
  {
    const long long now = NowUs();
    ms[stage] += static_cast<double>(now - last_us) / 1000.0;
    ++hits[stage];
    last_us = now;
  }

  double WorkMs() const
  {
    double total = 0.0;
    for (int i = 0; i < kStageCount; ++i) total += ms[i];
    return total;
  }

  double PeriodMs() const
  {
    return previous_begin_us == 0 ? 0.0
                                  : static_cast<double>(begin_us - previous_begin_us) / 1000.0;
  }
};

/// The inference thread's accumulator.  A no-op for every other thread.
inline Frame& frame()
{
  static thread_local Frame instance;
  return instance;
}

/// One switch for every controller debug writer: `X2_DEBUG=1` turns on the per-frame timing line,
/// the receive debug logger and the D5 ownership counter line.  The older single-purpose
/// variables still work and are unchanged: `X2_RECEIVE_DEBUG=1` and `X2_FRAME_TIMING=1`.
inline bool DebugEnabled()
{
  static const bool enabled = []() {
    const char* value = std::getenv("X2_DEBUG");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
  }();
  return enabled;
}

/// Bounded append-only debug file.  One file per run, mode 0600, never overwriting an existing
/// file, closed when the writer reaches the byte limit.  It keeps the debug lines off the
/// operator console, so a run does not need shell redirection to preserve them.
struct DebugFile
{
  static constexpr unsigned long long kLimit = 16ULL << 20;
  int fd{-1};
  std::string path;
  unsigned long long bytes{0};

  bool Open(const std::string& directory, const char* prefix, const char* extension = ".log")
  {
    if (fd >= 0) return true;
    ::mkdir(directory.c_str(), 0755);  // EEXIST is fine; the caller owns the directory
    path = directory + "/" + prefix + "-" + std::to_string(::getpid()) + "-" +
           std::to_string(NowUs()) + extension;
    fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    return fd >= 0;
  }

  bool Writable() const { return fd >= 0 && bytes < kLimit; }

  void Write(const char* text, int length)
  {
    if (!Writable() || length <= 0) return;
    const ssize_t written = ::write(fd, text, static_cast<size_t>(length));
    if (written > 0) bytes += static_cast<unsigned long long>(written);
  }

  void Close()
  {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
};

/// The process-wide debug file.  Written only by the inference thread.
inline DebugFile& debug_file()
{
  static DebugFile instance;
  return instance;
}

/// Three-column trace for the closed-loop phase question: one line per control frame the diffusion
/// runner owns,
///   `<control frames since the engagement>,<reference frame this tick plays>,<frame the measured
///    pose matches>`.
/// A plot of the second and third columns against the first shows at a glance whether the reference
/// moves one frame per control frame, and how far the command leads the measured pose.  The third
/// column is -1 in a tick-aligned run, which measures no phase.  Same switch, same directory and
/// same 16 MiB bound as the debug file.
inline DebugFile& phase_trace_file()
{
  static DebugFile instance;
  return instance;
}

}  // namespace x2::frame_timing
