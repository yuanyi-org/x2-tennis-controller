#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "x2_rl_deploy_controller/receive_diagnostics.h"

namespace rclcpp { class Node; }
namespace x2_rl_deploy_controller
{

// Debug-only probes. No probe feeds the watchdog or changes callback selection.
class ReceiveDebug
{
 public:
  enum Slot : unsigned { Executor, Control, Inference, Keyboard, CallbackBase, SlotCount = CallbackBase + kReceiveTopicCount };
  enum Phase : int { Idle, Query, Select, Execute, Cycle, DiagnosticEntry, SensorLock, Update, DiagnosticCommit, Exit, Exception };
  enum Work : int { None, Subscription, Timer, Service, Client, Waitable };

  static std::shared_ptr<ReceiveDebug> Create(const ReceiveDiagnostics &receive, const std::string &evidence_dir);
  ~ReceiveDebug();
  void Stop();
  void Mark(unsigned slot, Phase phase, Work work = None, int topic = -1);
  void Finish(unsigned slot, bool failed = false);

 private:
  explicit ReceiveDebug(const ReceiveDiagnostics &receive) : receive_(receive) {}
  struct Probe {
    // One writer per slot. The reader never waits for a writer and never reads non-atomic state.
    std::atomic<unsigned long long> version{0}, count{0};
    std::atomic<int> tid{0}, phase{Idle}, work{None}, topic{-1};
    std::atomic<long long> changed_us{-1}, finished_us{-1};
  };
  void Run() noexcept;
  bool Write(const std::string &line);
  const ReceiveDiagnostics &receive_;
  std::array<Probe, SlotCount> probes_{};
  std::atomic<bool> stopping_{false};
  std::thread thread_;
  std::mutex wait_mutex_;
  std::condition_variable wake_;
  int fd_{-1};
  std::size_t bytes_{0}, records_{0};
};

// Starts before the existing diagnostic mutex is acquired. This exposes a wait in that
// mutex as well as a wait in the callback's own sensor-stream lock. Destruction also records
// exception unwinding.
class ReceiveCallbackProbe
{
 public:
  ReceiveCallbackProbe(ReceiveDebug *debug, ReceiveTopic topic);
  ~ReceiveCallbackProbe();
  void Mark(ReceiveDebug::Phase phase);
 private:
  ReceiveDebug *debug_;
  unsigned slot_;
  int exceptions_;
};

// Same Humble single-threaded spin loop, with phase marks around selection/execution.
// Used only when the debug log was opened. Normal launches retain rclcpp::spin().
void SpinReceiveDebug(const std::shared_ptr<rclcpp::Node> &node, ReceiveDebug &debug);

}  // namespace x2_rl_deploy_controller
