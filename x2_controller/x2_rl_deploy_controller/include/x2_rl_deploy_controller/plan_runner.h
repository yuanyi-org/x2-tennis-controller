#pragma once

// ROS-free plan-engine lifecycle behind the PolicyRunner seam.  A runner-owned thread performs
// the one-time preparation (the discarded warmup plus the first accepted-plan action) only;
// once it finishes, the calling manager thread owns the backend and runs the per-tick step,
// the command conversion, the receipt and the lifecycle calls directly.

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>

#include "x2_rl_deploy_controller/diffusion_runtime.h"
#include "x2_rl_deploy_controller/joint_command_pipeline.h"
#include "x2_rl_deploy_controller/policy_engine.h"
#include "x2_rl_deploy_controller/policy_family_owner.h"
#include "x2_rl_deploy_controller/policy_runner.h"
#include "x2_rl_deploy_controller/vae_tracking_adapter.h"

class DiffusionControllerLane;
using x2::d5::DiffusionStepResult;

/// One coherent sensor/input sample supplied to the D5 lane.  The lane obtains its world state
/// from its retained simulation snapshot provider; this value carries the corresponding HAL
/// sensor and the manager tick used for the D5 source identity.
struct DiffusionRunnerInput
{
  Observation observation;
  VaeSensorSnapshot sensor;
  Tick tick{0};
};

/// The runner calls this source only on its private preparation thread.  Returning false with an
/// empty error means that no new coherent sample is available yet.  Returning false with an
/// error is an explicit input/provider failure; the runner never fabricates a sensor sample.
using DiffusionRunnerInputSource =
    std::function<bool(DiffusionRunnerInput* input, std::string* error)>;

/// The manager-facing observation builder.  Produce() calls it on the manager thread, in the
/// same tick that consumes the result, so the input is always the current observation.
using DiffusionRunnerInputBuilder =
    std::function<bool(const Observation& observation, Tick tick, DiffusionRunnerInput* input,
                       std::string* error)>;

/// Narrow, ROS-free adapter around the existing D5 lane.  Tests inject a deterministic fake
/// backend; production uses MakeDiffusionRunnerBackend(), which retains the preloaded lane.
/// Prepare() includes the discarded warmup and waits asynchronously-owned work until it has one
/// accepted-plan action.  It blocks only on the runner preparation thread, never on the manager
/// thread.
class PlanRunnerBackend
{
 public:
  virtual ~PlanRunnerBackend() = default;

  virtual bool Prepare(const Eigen::Quaternionf& robot_anchor,
                       const DiffusionRunnerInputSource& source,
                       DiffusionStepResult* first_action, DiffusionRunnerInput* action_input,
                       std::string* error) = 0;
  /// One bounded poll/step.  It must not wait for planner inference.
  virtual bool Step(const DiffusionRunnerInput& input, DiffusionStepResult* result,
                    std::string* error) = 0;
  /// `accepted` is the command-path receipt.  A successful receipt is the only event that may
  /// move D5 history.  Output-path rejection uses the backend's non-history rejection path.
  virtual bool Acknowledge(const DiffusionStepResult& result, bool accepted,
                           std::string* error) = 0;
  /// Explicit READY -> ACTIVE.  The runner calls this only after the manager commits ownership.
  virtual bool Activate(std::string* error) = 0;
  /// Healthy standby retains preloaded sessions but clears the episode history.
  virtual bool Standby(std::string* error) = 0;
  virtual bool SetGeneration(Generation generation, std::string* error) = 0;
  virtual bool IsFaulted(std::string* why) const = 0;
  /// Exact cleanup.  A successful return means the backend can report closed and not alive.
  virtual bool Retire(std::string* error) = 0;
  virtual bool worker_closed() const = 0;
  virtual bool worker_alive() const = 0;
  /// A copied preparation diagnostic. Implementations must not read live lane state here.
  virtual std::string PreparationDiagnostic() const { return {}; }
};

struct PlanRunnerOptions
{
  std::string runner_id{PolicyFamilyOwnerName(PolicyFamilyId::DIFFUSION_TRACKING)};
  std::string adaptor_name{PolicyFamilyOwnerName(PolicyFamilyId::DIFFUSION_TRACKING)};
  Generation generation{1};
  std::size_t observation_size{0};
  Cadence cadence{50.0, true, 1};

  PolicyMetadata metadata;
  JointCommandPipeline::Params pipeline_params;
  double gain_multiplier{1.0};
  double inference_dt_s{0.02};
  Eigen::Quaternionf robot_anchor{Eigen::Quaternionf::Identity()};

  DiffusionRunnerInputBuilder input_builder;
  DiffusionRunnerInputSource prepare_source;
};

/// Shared plan-engine runner.  It keeps the background preparation thread but no longer runs an
/// inference request loop: once Prepare() has produced an action, the per-tick backend calls run
/// on the calling manager thread.
///
///   - Warm() starts preparation on the runner preparation thread and returns immediately;
///   - the first Produce() converts the prepared action and returns it in the same call;
///   - later Produce() calls build the current input, step the backend and convert the action in
///     the same manager tick, or report no candidate while the planner is not ready;
///   - a candidate does not move history until Acknowledge(true) reaches the backend, and
///     Acknowledge() and BeginOwnership() call the backend directly;
///   - standby clears the episode, so a later Warm() starts with eight fresh absent rows.
class PlanRunner : public PolicyRunner
{
 public:
  PlanRunner(PlanRunnerOptions options, std::unique_ptr<PlanRunnerBackend> backend);
  ~PlanRunner() override;

  PlanRunner(const PlanRunner&) = delete;
  PlanRunner& operator=(const PlanRunner&) = delete;

  bool Warm(std::string* error) override;
  bool IsReady() const override;
  bool IsFaulted(std::string* why) const override;
  std::size_t observation_size() const override;
  Cadence cadence() const override;
  void SetCurrentTick(Tick tick) override;
  void SetGeneration(Generation generation) override;
  ProduceResult Produce(const Observation& observation, Tick tick) override;
  bool Acknowledge(const CommandTag& tag, bool accepted, std::string* error) override;
  void BeginOwnership(const HandoverContext& context) override;
  void EndOwnership(StandbyReason reason) override;
  bool Retire(std::string* error) override;

  /// Diagnostics used by the offline lifecycle tests and exact-cleanup handoff.
  bool prepared() const;
  bool candidate_pending() const;
  bool worker_closed() const;
  bool worker_alive() const;
  const std::vector<JointCommand>& last_published_joints() const { return last_published_joints_; }

  /// One-line read-only diagnostic of the runner-owned preparation state.  The runtime prints it
  /// once per second while a D5 handover is pending, so a silent stall that never faults becomes
  /// visible.  It reads runner state only and never calls the backend, so it cannot disturb
  /// preparation and cannot block the manager tick.
  std::string Diagnostic() const;

 private:
  void ServiceLoop();
  void SetError(std::string* error, const std::string& text) const;
  void Fault(const std::string& why);
  bool ValidateObservation(const Observation& observation, std::string* error) const;
  bool BuildCandidate(const DiffusionRunnerInput& input, const DiffusionStepResult& result,
                      CommandCandidate* candidate, std::string* error);
  bool PreparePipeline(const Observation& observation, std::string* error);
  void ResetEpisodeState();

  PlanRunnerOptions options_;
  std::unique_ptr<PlanRunnerBackend> backend_;
  JointCommandPipeline pipeline_;

  mutable std::mutex mutex_;
  std::condition_variable condition_;
  std::thread service_thread_;
  bool stop_requested_{false};
  /// One pending, not yet started preparation request.  Every access is under `mutex_`.  An
  /// explicit Warm() retains it while a superseded preparation is in flight and it survives the
  /// backend standby's episode reset, so a request that arrives during either blocked operation
  /// still starts exactly one fresh preparation.  Idempotent repeats do not queue a second one.
  bool warm_requested_{false};
  bool prepared_{false};
  /// True while the service thread owns one backend Prepare() call.  Reads and writes are under
  /// `mutex_`; the call itself runs outside the lock, so the flag is the only mutual exclusion the
  /// service loop needs for it.
  bool preparation_running_{false};
  /// Cancellation tombstone of the current preparation.  It advances when a preparation is
  /// cancelled (EndOwnership) and when a new one is requested (Warm), so a Prepare that was still
  /// in flight when the cancel arrived is discarded instead of becoming ready.  Without it a
  /// cancelled preparation could promote a stale action after the measured state recovered, with
  /// no new operator request.
  ///
  /// The discard is checked BEFORE a superseded completion is validated or reported, so a late
  /// result that still carries the old generation's observation tag can neither become ready nor
  /// fault the current generation.  A Warm() that supersedes an in-flight preparation retains its
  /// request, so the discard is always followed by exactly one fresh preparation.
  std::uint64_t preparation_epoch_{0};
  bool internal_faulted_{false};
  std::string internal_fault_reason_;
  bool retired_{false};
  bool owning_{false};
  bool standby_requested_{false};
  bool generation_requested_{false};
  Generation generation_{1};
  Generation requested_generation_{1};
  Tick current_tick_{0};

  // The background Prepare produces exactly one action and stops.  The manager thread converts
  // it on the first Produce call; stepping the backend again before that command receipt would
  // discard the unreceipted lane execution, so the held action must be consumed first.
  DiffusionStepResult prepared_result_;
  DiffusionRunnerInput prepared_input_;
  bool prepared_action_pending_{false};
  Tick ready_valid_until_tick_{0};

  bool candidate_pending_{false};
  bool candidate_delivered_{false};
  CommandCandidate candidate_;
  DiffusionStepResult pending_result_;
  std::vector<JointCommand> last_published_joints_;
  std::vector<double> previous_action_;
  bool pipeline_started_{false};
};
