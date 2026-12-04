#include "x2_rl_deploy_controller/receive_debug.h"

#include <rclcpp/rclcpp.hpp>
#include <rclcpp/any_executable.hpp>
#include <rcpputils/scope_exit.hpp>
#include <rmw/rmw.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>

namespace x2_rl_deploy_controller
{
namespace
{
long long SteadyUs()
{
  return std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr std::size_t kMaxBytes = 16 * 1024 * 1024;
constexpr std::size_t kMaxRecords = 3600;
const char *const kPhases[] = {"idle", "query", "select", "execute", "cycle", "diagnostic_entry",
                              "sensor_lock", "update", "diagnostic_commit", "exit", "exception"};

std::string ProcLine(const std::filesystem::path &path)
{
  std::ifstream input(path);
  std::string line;
  if (!std::getline(input, line)) return "unavailable";
  for (char &c : line) if (c == '\t' || c == '\r') c = ' ';
  if (line.size() > 1024) line.resize(1024);
  return line;
}

int TopicId(const char *name)
{
  const std::string topic(name);
  if (topic == "/aima/hal/joint/arm/state") return 0;
  if (topic == "/aima/hal/joint/head/state") return 1;
  if (topic == "/aima/hal/joint/leg/state") return 2;
  if (topic == "/aima/hal/joint/waist/state") return 3;
  if (topic == "/aima/hal/imu/torso/state") return 4;
  if (topic == "/aima/hal/imu/chest/state") return 5;
  if (topic == "/joy") return 6;
  return -1;  // root-state or other subscription; this is not a HAL topic
}

class DebugExecutor : public rclcpp::executors::SingleThreadedExecutor
{
 public:
  explicit DebugExecutor(ReceiveDebug &debug) : debug_(debug) {}
  void spin() override
  {
    // Preserve Humble 16.0.19's loop, including default indefinite wait, cancellation,
    // callback-group release, and scope-exit reset. No timer or extra ROS entity is added.
    if (spinning.exchange(true)) throw std::runtime_error("spin() called while already spinning");
    RCPPUTILS_SCOPE_EXIT(this->spinning.store(false); );
    try {
      while (rclcpp::ok(this->context_) && spinning.load()) {
        rclcpp::AnyExecutable executable;
        debug_.Mark(ReceiveDebug::Executor, ReceiveDebug::Select);
        if (get_next_executable(executable)) {
          ReceiveDebug::Work work = ReceiveDebug::None;
          int topic = -1;
          if (executable.subscription) {
            work = ReceiveDebug::Subscription;
            topic = TopicId(executable.subscription->get_topic_name());
          } else if (executable.timer) work = ReceiveDebug::Timer;
          else if (executable.service) work = ReceiveDebug::Service;
          else if (executable.client) work = ReceiveDebug::Client;
          else if (executable.waitable) work = ReceiveDebug::Waitable;
          debug_.Mark(ReceiveDebug::Executor, ReceiveDebug::Execute, work, topic);
          execute_any_executable(executable);
          debug_.Finish(ReceiveDebug::Executor);
        }
      }
      debug_.Mark(ReceiveDebug::Executor, ReceiveDebug::Exit);
    } catch (...) {
      debug_.Mark(ReceiveDebug::Executor, ReceiveDebug::Exception);
      throw;
    }
  }
 private:
  ReceiveDebug &debug_;
};
}  // namespace

std::shared_ptr<ReceiveDebug> ReceiveDebug::Create(const ReceiveDiagnostics &receive,
                                                  const std::string &evidence_dir)
{
  // `X2_DEBUG=1` is the single switch that turns this logger on together with the other
  // controller debug writers.  `X2_RECEIVE_DEBUG=1` keeps working unchanged.
  const char *legacy = std::getenv("X2_RECEIVE_DEBUG");
  const char *umbrella = std::getenv("X2_DEBUG");
  const bool legacy_on = legacy != nullptr && std::strcmp(legacy, "1") == 0;
  const bool umbrella_on = umbrella != nullptr && umbrella[0] != '\0' && umbrella[0] != '0';
  if (!legacy_on && !umbrella_on) return nullptr;
  try {
    auto debug = std::shared_ptr<ReceiveDebug>(new ReceiveDebug(receive));
    std::filesystem::create_directories(evidence_dir);
    const auto path = std::filesystem::path(evidence_dir) /
        ("receive-debug-" + std::to_string(getpid()) + "-" + std::to_string(SteadyUs()) + ".log");
    debug->fd_ = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NONBLOCK, 0600);
    if (debug->fd_ < 0) throw std::runtime_error(std::strerror(errno));
    debug->thread_ = std::thread(&ReceiveDebug::Run, debug.get());
    std::fprintf(stderr, "receive debug: %s (1 Hz plus bounded stall transitions; 16 MiB/3600 snapshots maximum)\n", path.c_str());
    return debug;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "receive debug disabled: %s\n", e.what());
    return nullptr;
  }
}

ReceiveDebug::~ReceiveDebug()
{
  Stop();
  if (fd_ >= 0) close(fd_);
}

void ReceiveDebug::Stop()
{
  stopping_.store(true);
  wake_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void ReceiveDebug::Mark(unsigned slot, Phase phase, Work work, int topic)
{
  auto &p = probes_[slot];
  p.version.fetch_add(1);
  if (p.tid.load() == 0) p.tid.store(static_cast<int>(syscall(SYS_gettid)));
  p.phase.store(phase);
  p.work.store(work);
  p.topic.store(topic);
  p.changed_us.store(SteadyUs());
  p.count.fetch_add(1);
  p.version.fetch_add(1);
}

void ReceiveDebug::Finish(unsigned slot, bool failed)
{
  auto &p = probes_[slot];
  p.version.fetch_add(1);
  p.finished_us.store(SteadyUs());
  p.phase.store(failed ? Exception : Idle);
  p.version.fetch_add(1);
}

bool ReceiveDebug::Write(const std::string &line)
{
  if (bytes_ + line.size() > kMaxBytes) {
    std::fprintf(stderr, "receive debug stopped: 16 MiB byte limit\n");
    return false;
  }
  std::size_t offset = 0;
  while (offset < line.size()) {
    const auto written = write(fd_, line.data() + offset, line.size() - offset);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) {
      std::fprintf(stderr, "receive debug write stopped: %s\n", written < 0 ? std::strerror(errno) : "zero write");
      return false;
    }
    offset += static_cast<std::size_t>(written);
    bytes_ += static_cast<std::size_t>(written);
  }
  return true;
}

void ReceiveDebug::Run() noexcept
{
  try {
    std::ostringstream header;
    header << "schema=1 pid=" << getpid() << " start_mono_us=" << SteadyUs()
           << " start_system_us=" << std::chrono::duration_cast<std::chrono::microseconds>(
                 std::chrono::system_clock::now().time_since_epoch()).count()
           << " diagnostic_only=1 select_includes_wait=1 proc_samples_not_atomic=1 rmw="
           << rmw_get_implementation_identifier() << '\n';
    for (const char *name : {"RMW_IMPLEMENTATION", "ROS_DOMAIN_ID", "FASTRTPS_DEFAULT_PROFILES_FILE",
                             "FASTDDS_DEFAULT_PROFILES_FILE", "RMW_FASTRTPS_USE_QOS_FROM_XML", "ROS_LOCALHOST_ONLY"}) {
      const char *value = std::getenv(name);
      header << "env " << name << '=' << (value ? std::string(value).substr(0, 1024) : "unset") << '\n';
    }
    if (!Write(header.str())) return;
    long long last_snapshot_us = -1;
    unsigned long long last_mask = 0;
    while (true) {
      const auto now = SteadyUs();
      ReceiveSnapshot receive;
      const bool captured = receive_.TryCapture(now, -1, &receive);
      unsigned long long mask = captured ? 0 : (1ULL << 63);
      if (captured) {
        for (std::size_t i = 0; i < kReceiveTopicCount; ++i) {
          const auto &topic = receive.topics[i];
          // Diagnostic markers only, not the configured safety threshold. No-sample topics
          // stay explicit in the periodic record; inactive /joy does not create stall alerts.
          const auto age = std::max(topic.entry_age_us, topic.receipt_age_us);
          if (age >= 50000) mask |= 1ULL << (2 * i);
          if (age >= 100000) mask |= 1ULL << (2 * i + 1);
        }
      }
      const bool periodic = last_snapshot_us < 0 || now - last_snapshot_us >= 1000000;
      const bool transition = mask != last_mask && now - last_snapshot_us >= 50000;
      if (!periodic && !transition && !stopping_.load()) {
        std::unique_lock<std::mutex> lock(wait_mutex_);
        wake_.wait_for(lock, std::chrono::milliseconds(10), [this] { return stopping_.load(); });
        continue;
      }
      std::ostringstream line;
      line << "snapshot mono_us=" << now << " interval_us="
           << (last_snapshot_us < 0 ? -1 : now - last_snapshot_us)
           << " reason=" << (stopping_.load() ? "shutdown" : transition ? "receive_transition" : "periodic")
           << " stall_mask=" << mask << " previous_stall_mask=" << last_mask
           << " stopping=" << stopping_.load() << '\n';
      last_snapshot_us = now;
      last_mask = mask;
      for (unsigned i = 0; i < SlotCount; ++i) {
        auto &p = probes_[i];
        const auto before = p.version.load();
        const int tid = p.tid.load(), phase = p.phase.load(), work = p.work.load(), topic = p.topic.load();
        const auto changed = p.changed_us.load(), finished = p.finished_us.load();
        const auto count = p.count.load(), after = p.version.load();
        line << "probe slot=" << i << " tid=" << tid << " phase=" << kPhases[phase]
             << " work=" << work << " topic=" << topic << " phase_at_us=" << changed
             << " phase_age_us=" << (changed < 0 ? -1 : std::max(0LL, now - changed))
             << " finished_us=" << finished << " marks=" << count
             << " coherent=" << (before == after && !(before & 1)) << '\n';
      }
      // The independent reader already tried once. It never blocks on the diagnostic mutex.
      if (captured) {
        for (std::size_t i = 0; i < kReceiveTopicCount; ++i) {
          const auto &p = receive.topics[i];
          line << "receive topic=" << ReceiveTopicName(static_cast<ReceiveTopic>(i))
               << " entries=" << p.callback_count << " completed=" << p.completion_count
               << " in_flight=" << p.in_flight << " entry_at_us=" << p.last_entry_mono_us
               << " completion_at_us=" << p.last_completion_mono_us
               << " receipt_age_us=" << p.receipt_age_us
               << " lock_last_max_us=" << p.last_lock_wait_us << '/' << p.max_lock_wait_us
               << " duration_last_max_us=" << p.last_callback_duration_us << '/' << p.max_callback_duration_us
               << " gap_last_max_us=" << p.last_callback_gap_us << '/' << p.max_callback_gap_us
               << " source_stamp_us=" << p.last_source_stamp_us << '\n';
        }
      } else line << "receive diagnostic_mutex_busy=1\n";
      std::error_code error;
      std::filesystem::directory_iterator tasks("/proc/self/task", error);
      unsigned threads = 0;
      for (auto end = std::filesystem::directory_iterator(); !error && tasks != end && threads < 128;
           tasks.increment(error), ++threads) {
        const auto path = tasks->path();
        line << "thread tid=" << path.filename().string() << " comm=" << ProcLine(path / "comm")
             << " stat=" << ProcLine(path / "stat") << " schedstat=" << ProcLine(path / "schedstat")
             << " wchan=" << ProcLine(path / "wchan") << " syscall=" << ProcLine(path / "syscall") << '\n';
      }
      line << "snapshot_end mono_us=" << SteadyUs() << " threads=" << threads
           << " proc_error=" << error.value() << '\n';
      if (!Write(line.str())) break;
      ++records_;
      if (stopping_.load()) { Write("end reason=shutdown\n"); break; }
      if (records_ >= kMaxRecords) { Write("end reason=record_limit\n"); break; }
      std::unique_lock<std::mutex> lock(wait_mutex_);
      wake_.wait_for(lock, std::chrono::milliseconds(10), [this] { return stopping_.load(); });
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "receive debug logger stopped: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "receive debug logger stopped: unknown exception\n");
  }
}

ReceiveCallbackProbe::ReceiveCallbackProbe(ReceiveDebug *debug, ReceiveTopic topic)
    : debug_(debug), slot_(ReceiveDebug::CallbackBase + ReceiveTopicIndex(topic)),
      exceptions_(std::uncaught_exceptions())
{
  Mark(ReceiveDebug::DiagnosticEntry);
}
ReceiveCallbackProbe::~ReceiveCallbackProbe()
{
  if (debug_) debug_->Finish(slot_, std::uncaught_exceptions() > exceptions_);
}
void ReceiveCallbackProbe::Mark(ReceiveDebug::Phase phase)
{
  if (debug_) debug_->Mark(slot_, phase);
}

void SpinReceiveDebug(const std::shared_ptr<rclcpp::Node> &node, ReceiveDebug &debug)
{
  DebugExecutor executor(debug);
  executor.add_node(node);
  executor.spin();
  executor.remove_node(node);
}
}  // namespace x2_rl_deploy_controller
