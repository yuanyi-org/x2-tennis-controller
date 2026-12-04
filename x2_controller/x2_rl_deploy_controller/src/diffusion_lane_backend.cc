#include "x2_rl_deploy_controller/diffusion_runner.h"

#include "x2_rl_deploy_controller/diffusion_controller_lane.h"

#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>
#include <utility>

namespace
{

/// Bounded one-second trace of the D5 preparation loop.  The prepare thread owns the lane, so
/// these reads need no lock and cannot stall the 50 Hz manager thread.
void TracePrepare(const char* stage, int polls, int samples, const DiffusionControllerLane& lane)
{
  std::fprintf(stderr,
               "[D5-prepare] stage=%s polls=%d samples=%d lifecycle=%s ready=%d "
               "warmup_pending=%d pairs=%d faulted=%d reset=%d\n",
               stage, polls, samples, x2::d5::DiffusionLifecycleName(lane.lifecycle()),
               lane.ready() ? 1 : 0, lane.warmup_pending() ? 1 : 0, lane.bootstrap_pairs(),
               lane.faulted() ? 1 : 0, lane.reset_detected() ? 1 : 0);
}

/// The lane's selection decides the episode mode: velocity first, then keyframe, then unguided.
/// Each entry refuses a missing selection and the unguided one refuses any selection, so a mode can
/// never leak silently into a preparation of another.  Two selections is a lane bug in this seam,
/// never a preference between them.
bool BeginEpisodeBootstrap(DiffusionControllerLane& lane, const Eigen::Quaternionf& robot_anchor,
                           bool* velocity, bool* guided, std::string* error)
{
  *velocity = lane.velocity_guidance_selected();
  *guided = lane.guidance_selected();
  if (*velocity && *guided) {
    if (error != nullptr) *error = "D5 lane carries both a keyframe and a root-velocity selection";
    return false;
  }
  std::string bootstrap_error;
  const bool began = *velocity ? lane.BeginVelocityBootstrap(robot_anchor, &bootstrap_error)
                     : *guided  ? lane.BeginGuidedBootstrap(robot_anchor, &bootstrap_error)
                                : lane.BeginBootstrap(robot_anchor, &bootstrap_error);
  if (!began) {
    if (error != nullptr) {
      *error = bootstrap_error.empty() ? "D5 bootstrap failed" : bootstrap_error;
    }
    return false;
  }
  return true;
}

bool TerminalStatus(x2::d5::DiffusionStatus status)
{
  switch (status) {
    case x2::d5::DiffusionStatus::PLANNER_FAILURE:
    case x2::d5::DiffusionStatus::DECODE_FAILURE:
    case x2::d5::DiffusionStatus::INVALID_PLAN:
    case x2::d5::DiffusionStatus::RESET:
    case x2::d5::DiffusionStatus::RELEASED:
    case x2::d5::DiffusionStatus::SHUTDOWN:
      return true;
    default:
      return false;
  }
}

class DiffusionControllerLaneBackend final : public DiffusionRunnerBackend
{
 public:
  explicit DiffusionControllerLaneBackend(std::unique_ptr<DiffusionControllerLane> lane)
  : owned_lane_(std::move(lane)), lane_(owned_lane_.get())
  {
  }

  explicit DiffusionControllerLaneBackend(DiffusionControllerLane* lane) : lane_(lane)
  {
  }

  bool Prepare(const Eigen::Quaternionf& robot_anchor, const DiffusionRunnerInputSource& source,
               DiffusionStepResult* first_action, DiffusionRunnerInput* action_input,
               std::string* error) override
  {
    if (lane_ == nullptr) return Fail(error, "D5 lane backend is null");
    if (!lane_->preloaded()) {
      return Fail(error, "D5 runner requires a lane preloaded during startup");
    }
    if (!source) return Fail(error, "D5 runner has no coherent prepare input source");
    RecordPreparation("generation");
    if (pending_generation_ != 0 && lane_->started()) {
      std::string generation_error;
      if (!lane_->SetPolicyGeneration(pending_generation_, &generation_error)) {
        return Fail(error, generation_error.empty() ? "D5 lane rejected its generation" : generation_error);
      }
      pending_generation_ = 0;
    }
    if (!lane_->started()) {
      RecordPreparation("start");
      std::string start_error;
      if (!lane_->Start(&start_error)) {
        return Fail(error, start_error.empty() ? "D5 lane start failed" : start_error);
      }
    }
    if (pending_generation_ != 0) {
      std::string generation_error;
      if (!lane_->SetPolicyGeneration(pending_generation_, &generation_error)) {
        return Fail(error, generation_error.empty() ? "D5 lane rejected its generation" : generation_error);
      }
      pending_generation_ = 0;
    }
    // Two starts satisfy this seam: the absent-row zero fill, and the injected reference history.
    // Both mean the lane needs no command receipt before its first planned action, because the eight
    // past rows exist either way.
    if (!lane_->zero_fill_history() && !lane_->history_injection()) {
      return Fail(error,
                  "D5 runner requires a zero-filled or injected history until the G4 reference "
                  "bootstrap");
    }
    RecordPreparation("begin_bootstrap");
    bool velocity = false;
    bool guided = false;
    if (!BeginEpisodeBootstrap(*lane_, robot_anchor, &velocity, &guided, error)) return false;
    std::fprintf(stderr, "[D5-prepare] bootstrap entered velocity=%d guided=%d pairs=%d warmup_pending=%d\n",
                 velocity ? 1 : 0, guided ? 1 : 0, lane_->bootstrap_pairs(),
                 lane_->warmup_pending() ? 1 : 0);

    RecordPreparation("bootstrap_entered");
    bool warmed = false;
    int polls = 0;
    int samples = 0;
    std::chrono::steady_clock::time_point trace_next{};
    bool have_result = false;
    x2::d5::DiffusionStepResult last_result;
    const auto trace_due = [&](const char* stage) {
      const auto now = std::chrono::steady_clock::now();
      if (trace_next == std::chrono::steady_clock::time_point{} || now >= trace_next) {
        trace_next = now + std::chrono::seconds(1);
        RecordPreparation(stage, polls, samples, have_result ? &last_result : nullptr);
        TracePrepare(stage, polls, samples, *lane_);
      }
    };
    for (;;) {
      DiffusionRunnerInput input;
      std::string source_error;
      if (!source(&input, &source_error)) {
        if (!source_error.empty()) return Fail(error, source_error);
        ++polls;
        trace_due("source_wait");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      ++samples;
      if (!warmed) {
        if (!lane_->warmup_pending()) {
          return Fail(error, "D5 zero-fill bootstrap did not enter discarded warmup");
        }
        x2::d5::WarmupReport report;
        std::string warmup_error;
        trace_due("warmup");
        if (!lane_->Warmup(input.sensor, input.tick, &report, &warmup_error)) {
          return Fail(error, warmup_error.empty() ? "D5 discarded warmup failed" : warmup_error);
        }
        warmed = true;
        RecordPreparation("warmup_done elapsed_s=" + std::to_string(report.elapsed_seconds),
                          polls, samples);
        // The warmup sample is consumed by the warmup boundary.  Ask the provider for a fresh
        // sample before planner admission; do not reuse a captured row as synthetic history.
        continue;
      }
      trace_due("planner_poll");
      if (!lane_->ready()) {
        return Fail(error, "D5 lane did not report READY after discarded warmup");
      }
      std::string step_error;
      DiffusionStepResult result = lane_->PrepareStep(input.sensor, input.tick, &step_error);
      last_result = result;
      have_result = true;
      if (result.status == x2::d5::DiffusionStatus::ACTION &&
          result.execution_id != x2::d5::kNoExecutionId) {
        if (first_action == nullptr || action_input == nullptr) {
          return Fail(error, "D5 prepare output target is null");
        }
        RecordPreparation("first_action", polls, samples, &result);
        *first_action = result;
        *action_input = input;
        if (error != nullptr) error->clear();
        return true;
      }
      if (lane_->reset_detected() || TerminalStatus(result.status) || lane_->faulted()) {
        const std::string detail = lane_->reset_reason().empty()
                                       ? (result.detail.empty() ? "D5 planner preview failed" : result.detail)
                                       : lane_->reset_reason();
        return Fail(error, detail);
      }
      // WAITING_FOR_PLAN and other non-terminal guards are explicit no-command outcomes.  The
      // source provider must produce a newer coherent sample for the next bounded poll.
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  bool Step(const DiffusionRunnerInput& input, DiffusionStepResult* result,
            std::string* error) override
  {
    if (lane_ == nullptr || result == nullptr) return Fail(error, "D5 step input is invalid");
    if (lane_->active()) {
      *result = lane_->ActiveStep(input.sensor, input.tick, error);
    } else if (lane_->ready()) {
      *result = lane_->PrepareStep(input.sensor, input.tick, error);
    } else {
      return Fail(error, "D5 lane is neither READY nor ACTIVE");
    }
    if (lane_->reset_detected() || lane_->faulted()) {
      if (error != nullptr && error->empty()) {
        *error = lane_->reset_reason().empty() ? lane_->fault_reason() : lane_->reset_reason();
      }
    }
    return true;
  }

  bool Acknowledge(const DiffusionStepResult& result, bool accepted,
                   std::string* error) override
  {
    if (lane_ == nullptr) return Fail(error, "D5 lane backend is null");
    if (!lane_->has_active_receipt() || lane_->pending_execution_id() != result.execution_id) {
      return Fail(error, "D5 command receipt does not match the pending execution");
    }
    if (!accepted) {
      return lane_->RejectPreparedCommand(result.execution_id, error);
    }
    lane_->PostCommandReceipt(result.execution_id, true, "PolicyManager accepted D5 candidate");
    if (!lane_->DrainCommandReceipts(error)) {
      return false;
    }
    if (lane_->has_active_receipt()) {
      return Fail(error, "D5 receipt remained pending after acknowledgement");
    }
    if (error != nullptr) error->clear();
    return true;
  }

  bool Activate(std::string* error) override
  {
    if (lane_ == nullptr) return Fail(error, "D5 lane backend is null");
    if (lane_->active()) {
      if (error != nullptr) error->clear();
      return true;
    }
    return lane_->Activate(error);
  }

  bool Standby(std::string* error) override
  {
    if (lane_ == nullptr) return Fail(error, "D5 lane backend is null");
    if (!lane_->started()) {
      if (error != nullptr) error->clear();
      return true;
    }
    return lane_->Standby(error);
  }

  bool SetGeneration(Generation generation, std::string* error) override
  {
    pending_generation_ = generation;
    if (lane_ == nullptr || !lane_->started()) {
      if (error != nullptr) error->clear();
      return true;
    }
    const bool ok = lane_->SetPolicyGeneration(generation, error);
    if (ok) pending_generation_ = 0;
    return ok;
  }

  bool IsFaulted(std::string* why) const override
  {
    if (lane_ == nullptr) {
      if (why != nullptr) *why = "D5 lane backend is null";
      return true;
    }
    if (lane_->reset_detected()) {
      if (why != nullptr) *why = lane_->reset_reason();
      return true;
    }
    if (lane_->faulted()) {
      if (why != nullptr) *why = lane_->fault_reason();
      return true;
    }
    if (why != nullptr) why->clear();
    return false;
  }

  bool Retire(std::string* error) override
  {
    if (lane_ == nullptr) {
      if (error != nullptr) error->clear();
      return true;
    }
    const bool ok = lane_->Release(error);
    if (!ok) return false;
    return lane_->worker_closed() && !lane_->worker_alive();
  }

  bool worker_closed() const override { return lane_ == nullptr || lane_->worker_closed(); }
  bool worker_alive() const override { return lane_ != nullptr && lane_->worker_alive(); }

  std::string PreparationDiagnostic() const override
  {
    std::lock_guard<std::mutex> lock(preparation_diagnostic_mutex_);
    return preparation_diagnostic_;
  }

 private:
  void RecordPreparation(const std::string& stage, int polls = 0, int samples = 0,
                         const DiffusionStepResult* result = nullptr)
  {
    // Only the preparation thread reads the lane. The manager reads this copied string.
    std::string text = "stage=" + stage + " polls=" + std::to_string(polls) +
                       " samples=" + std::to_string(samples) +
                       " lifecycle=" + x2::d5::DiffusionLifecycleName(lane_->lifecycle());
    if (result != nullptr) {
      text += " status=" + std::string(x2::d5::DiffusionStatusName(result->status));
      text += " tick=" + std::to_string(result->control_tick);
      text += " sample=" + std::to_string(result->sample_id);
      text += " detail=\"" + result->detail.substr(0, 320) + "\"";
    }
    std::lock_guard<std::mutex> lock(preparation_diagnostic_mutex_);
    preparation_diagnostic_ = std::move(text);
  }

  mutable std::mutex preparation_diagnostic_mutex_;
  std::string preparation_diagnostic_{"stage=idle"};
  static bool Fail(std::string* error, const std::string& text)
  {
    if (error != nullptr) *error = text;
    return false;
  }

  std::unique_ptr<DiffusionControllerLane> owned_lane_;
  DiffusionControllerLane* lane_{nullptr};
  Generation pending_generation_{0};
};

}  // namespace

std::unique_ptr<DiffusionRunnerBackend> MakeDiffusionRunnerBackend(
    std::unique_ptr<DiffusionControllerLane> lane)
{
  return std::make_unique<DiffusionControllerLaneBackend>(std::move(lane));
}

std::unique_ptr<DiffusionRunnerBackend> MakeDiffusionRunnerBackend(
    DiffusionControllerLane* lane)
{
  return std::make_unique<DiffusionControllerLaneBackend>(lane);
}
