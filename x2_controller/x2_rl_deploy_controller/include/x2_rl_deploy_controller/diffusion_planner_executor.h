#pragma once

// D5 planner worker boundary: the polling executor interface, the explicit boot parameters of
// the spawned worker executable and the entry point of that executable.
//
// The worker is a persistent child process, not a thread and not a forked live ONNX Runtime
// session: it creates its denoiser session after exec.

#include <memory>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_types.h"
#include "x2_rl_deploy_controller/ort_provider_config.h"

namespace x2::d5 {

// ---------------------------------------------------------------------------
// Planner worker: executor boundary and explicit boot parameters
// ---------------------------------------------------------------------------

/// Polling boundary for the planner worker.  `Submit` retains or sends the owned request
/// without mutating it; `Poll` returns completed results without blocking.
class PlannerExecutor
{
 public:
  virtual ~PlannerExecutor() = default;
  virtual bool Submit(const PlannerRequest& request, std::string* error) = 0;
  virtual bool Poll(std::vector<PlannerResult>* results, std::string* error) = 0;
  virtual bool RequestShutdown(std::string* error) = 0;
  /// True only after the owned worker process exited AND was reaped.
  virtual bool closed() const = 0;
  virtual bool worker_alive() const = 0;
};

/// Explicit boot parameters for the spawned worker executable.  The worker creates its
/// denoiser session after exec; do not inherit a live session across fork and do not use a
/// thread-only planner.
struct PlannerWorkerBootParams
{
  std::string executable_path;           ///< absolute path to the worker executable
  std::vector<std::string> arguments;    ///< explicit argv tail; no inherited sessions
  /// Controller configuration for the D5 denoiser. The worker receives it as explicit argv
  /// fields after exec; no provider is read from the bundle descriptor.
  OrtExecutionProviderConfig denoiser_execution_provider;
  /// Emulated denoiser latency per plan, in milliseconds, passed to the worker on its command
  /// line.  -1 leaves the worker's own environment in charge.
  int emulated_denoise_delay_ms{-1};
  /// Exact denoiser bytes verified by the bundle loader. The executor passes them through a
  /// sealed inherited asset descriptor; the child creates its model only after exec.
  std::vector<unsigned char> verified_denoiser_bytes;
  std::string request_channel_path;      ///< bounded private framing channel
  std::size_t max_message_bytes{kMaxWorkerMessageBytes};
  int ready_timeout_ms{10000};
  int shutdown_timeout_ms{2000};
  int terminate_grace_ms{500};
  bool create_denoiser_after_exec{true};  ///< must stay true
};

/// Real spawned-worker executor.  `Start` launches the executable and waits for its ready
/// frame; `RequestShutdown` sends the shutdown frame and then terminates and reaps the exact
/// child.  `closed()`/`worker_alive()` report the real process outcome.
class SpawnedPlannerExecutor : public PlannerExecutor
{
 public:
  explicit SpawnedPlannerExecutor(PlannerWorkerBootParams params);
  ~SpawnedPlannerExecutor() override;
  SpawnedPlannerExecutor(SpawnedPlannerExecutor&&) noexcept;
  SpawnedPlannerExecutor& operator=(SpawnedPlannerExecutor&&) noexcept;
  SpawnedPlannerExecutor(const SpawnedPlannerExecutor&) = delete;
  SpawnedPlannerExecutor& operator=(const SpawnedPlannerExecutor&) = delete;

  bool Start(std::string* error);
  bool Submit(const PlannerRequest& request, std::string* error) override;
  bool Poll(std::vector<PlannerResult>* results, std::string* error) override;
  bool RequestShutdown(std::string* error) override;
  bool closed() const override;
  bool worker_alive() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Entry point of the planner worker executable.  It creates the denoiser session after
/// exec, serves bounded request frames and never decodes an action.
int RunDiffusionPlannerWorkerMain(int argc, char** argv);

}  // namespace x2::d5
