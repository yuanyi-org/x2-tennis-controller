#include "x2_rl_deploy_controller/plan_runner.h"

#include <cmath>
#include <cstdio>
#include <map>
#include <utility>

#include "x2_rl_deploy_controller/detail/numeric_checks.h"

namespace
{

using x2::detail::Finite;

bool Finite(const x2::d5::Action& action)
{
  for (float value : action) {
    if (!std::isfinite(value)) return false;
  }
  return true;
}

bool TerminalBackendStatus(x2::d5::DiffusionStatus status)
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

}  // namespace

PlanRunner::PlanRunner(PlanRunnerOptions options, std::unique_ptr<PlanRunnerBackend> backend)
: options_(std::move(options)), backend_(std::move(backend)), generation_(options_.generation),
  requested_generation_(options_.generation)
{
  pipeline_.Init(options_.metadata, options_.pipeline_params, nullptr);
  previous_action_.assign(options_.metadata.joint_names.size(), 0.0);
  if (backend_ == nullptr) {
    internal_faulted_ = true;
    internal_fault_reason_ = "D5 runner backend is null";
  } else if (options_.runner_id.empty() || options_.adaptor_name.empty()) {
    internal_faulted_ = true;
    internal_fault_reason_ = "D5 runner id and adaptor name are required";
  } else if (options_.metadata.joint_names.size() != static_cast<std::size_t>(x2::d5::kActionDim) ||
             options_.metadata.default_joint_pos.size() != options_.metadata.joint_names.size() ||
             options_.metadata.action_scale.size() != options_.metadata.joint_names.size() ||
             options_.metadata.joint_stiffness.size() != options_.metadata.joint_names.size() ||
             options_.metadata.joint_damping.size() != options_.metadata.joint_names.size()) {
    internal_faulted_ = true;
    internal_fault_reason_ = "D5 runner metadata widths are incompatible";
  } else if (!options_.input_builder) {
    internal_faulted_ = true;
    internal_fault_reason_ = "D5 runner input builder is not configured";
  } else if (!options_.prepare_source) {
    internal_faulted_ = true;
    internal_fault_reason_ = "D5 runner prepare input source is not configured";
  } else if (!Finite(options_.inference_dt_s) ||
             std::abs(options_.inference_dt_s - x2::d5::kControlPeriodSeconds) > 1.0e-12) {
    internal_faulted_ = true;
    internal_fault_reason_ = "D5 runner inference period is not the frozen 50 Hz period";
  } else if (options_.cadence.hz != 50.0 || !options_.cadence.reference_family ||
             options_.cadence.minimum_ready_window_ticks == 0) {
    internal_faulted_ = true;
    internal_fault_reason_ = "D5 runner cadence is not the frozen 50 Hz reference cadence";
  }
}

PlanRunner::~PlanRunner()
{
  std::string error;
  (void)Retire(&error);
}

void PlanRunner::SetError(std::string* error, const std::string& text) const
{
  if (error != nullptr) *error = text;
}

void PlanRunner::Fault(const std::string& why)
{
  std::string fault_reason;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (internal_faulted_ || retired_) return;
    internal_faulted_ = true;
    internal_fault_reason_ = why.empty() ? "D5 runner faulted" : why;
    fault_reason = internal_fault_reason_;
    prepared_ = false;
    preparation_running_ = false;
    prepared_action_pending_ = false;
    candidate_pending_ = false;
    candidate_delivered_ = false;
    warm_requested_ = false;
    standby_requested_ = false;
    condition_.notify_all();
  }
  // The quarantine is silent by design in the manager (the predecessor keeps owning).  Print the
  // one-line reason here so a live run can name the fault without new telemetry.
  std::fprintf(stderr, "[D5-runner] fault: %s\n", fault_reason.c_str());
  // A fault suppresses dispatch before cleanup.  The cleanup may run on the manager thread when
  // a manager-tick backend call faults; that stays a one-off latch, not a per-tick cost.
  if (backend_ != nullptr && !backend_->worker_closed()) {
    std::string cleanup_error;
    if (!backend_->Retire(&cleanup_error) && !cleanup_error.empty()) {
      std::lock_guard<std::mutex> lock(mutex_);
      internal_fault_reason_ = fault_reason + "; cleanup: " + cleanup_error;
    }
  }
}

bool PlanRunner::ValidateObservation(const Observation& observation, std::string* error) const
{
  if (observation.tag.adaptor != options_.adaptor_name) {
    SetError(error, "D5 observation adaptor tag mismatch");
    return false;
  }
  Generation generation = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    generation = generation_;
  }
  if (observation.tag.generation != generation) {
    SetError(error, "D5 observation generation tag mismatch");
    return false;
  }
  if (options_.observation_size != 0 && observation.values.size() != options_.observation_size) {
    SetError(error, "D5 observation width does not match the runner contract");
    return false;
  }
  for (const JointObservation& joint : observation.joints) {
    if (!Finite(joint.position) || !Finite(joint.velocity)) {
      SetError(error, "D5 observation contains a non-finite joint value");
      return false;
    }
  }
  for (const ImuObservation& imu : observation.imus) {
    for (double value : imu.angular_velocity) {
      if (!Finite(value)) {
        SetError(error, "D5 observation contains a non-finite IMU value");
        return false;
      }
    }
    for (double value : imu.projected_gravity) {
      if (!Finite(value)) {
        SetError(error, "D5 observation contains a non-finite gravity value");
        return false;
      }
    }
  }
  if (!Finite(observation.values)) {
    SetError(error, "D5 observation contains a non-finite flat value");
    return false;
  }
  SetError(error, std::string());
  return true;
}

bool PlanRunner::PreparePipeline(const Observation& observation, std::string* error)
{
  if (pipeline_started_) return true;
  const std::size_t n = options_.metadata.joint_names.size();
  std::map<std::string, double> measured_by_name;
  for (const JointObservation& joint : observation.joints) {
    if (!measured_by_name.emplace(joint.name, joint.position).second) {
      SetError(error, "D5 observation contains duplicate joint: " + joint.name);
      return false;
    }
  }
  Eigen::VectorXd measured = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));
  Eigen::VectorXd stiffness = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));
  Eigen::VectorXd damping = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));
  for (std::size_t index = 0; index < n; ++index) {
    const auto measured_it = measured_by_name.find(options_.metadata.joint_names[index]);
    if (measured_it == measured_by_name.end() || !Finite(measured_it->second)) {
      SetError(error, "D5 observation omits measured joint: " + options_.metadata.joint_names[index]);
      return false;
    }
    measured(static_cast<Eigen::Index>(index)) = measured_it->second;
    stiffness(static_cast<Eigen::Index>(index)) =
        options_.metadata.joint_stiffness[index] * options_.gain_multiplier;
    damping(static_cast<Eigen::Index>(index)) =
        options_.metadata.joint_damping[index] * options_.gain_multiplier;
  }
  pipeline_.BeginEngagement(measured, stiffness, damping);
  pipeline_started_ = true;
  SetError(error, std::string());
  return true;
}

bool PlanRunner::BuildCandidate(const DiffusionRunnerInput& input,
                                const DiffusionStepResult& result,
                                CommandCandidate* candidate, std::string* error)
{
  if (candidate == nullptr) {
    SetError(error, "D5 candidate output is null");
    return false;
  }
  if (result.status != x2::d5::DiffusionStatus::ACTION ||
      result.execution_id == x2::d5::kNoExecutionId) {
    SetError(error, "D5 backend did not return an executable action");
    return false;
  }
  const std::size_t n = options_.metadata.joint_names.size();
  if (result.action.size() != n || !Finite(result.action)) {
    SetError(error, "D5 action width or finiteness does not match the frozen contract");
    return false;
  }
  if (!PreparePipeline(input.observation, error)) return false;

  Eigen::VectorXf action(static_cast<Eigen::Index>(n));
  for (std::size_t index = 0; index < n; ++index) {
    action(static_cast<Eigen::Index>(index)) = result.action[index];
  }
  std::map<std::string, double> measured_by_name;
  for (const JointObservation& joint : input.observation.joints) measured_by_name[joint.name] = joint.position;
  Eigen::VectorXd measured = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));
  for (std::size_t index = 0; index < n; ++index) {
    const auto measured_it = measured_by_name.find(options_.metadata.joint_names[index]);
    if (measured_it == measured_by_name.end() || !Finite(measured_it->second)) {
      SetError(error, "D5 observation omits measured joint: " + options_.metadata.joint_names[index]);
      return false;
    }
    measured(static_cast<Eigen::Index>(index)) = measured_it->second;
  }
  std::map<std::string, double> position;
  std::map<std::string, double> stiffness;
  std::map<std::string, double> damping;
  if (!pipeline_.Step(action, measured, options_.inference_dt_s, options_.gain_multiplier, {},
                      &position, &stiffness, &damping, error)) {
    return false;
  }

  CommandCandidate built;
  built.tag.runner = options_.runner_id;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    built.tag.generation = generation_;
  }
  built.tag.created_us = 0;
  built.tag.plan_id = result.provenance.plan_id;
  built.tag.step_id = result.execution_id;
  built.raw_action.reserve(n);
  for (float value : result.action) built.raw_action.push_back(static_cast<double>(value));
  for (const std::string& name : options_.metadata.joint_names) {
    const auto p = position.find(name);
    const auto k = stiffness.find(name);
    const auto d = damping.find(name);
    if (p == position.end() || k == stiffness.end() || d == damping.end() ||
        !Finite(p->second) || !Finite(k->second) || !Finite(d->second)) {
      SetError(error, "D5 pipeline omitted or produced an invalid joint command: " + name);
      return false;
    }
    JointCommand command;
    command.name = name;
    command.position = p->second;
    command.stiffness = k->second;
    command.damping = d->second;
    command.velocity = {0.0};
    command.effort = {0.0};
    built.joints.push_back(std::move(command));
  }
  *candidate = std::move(built);
  SetError(error, std::string());
  return true;
}

void PlanRunner::ResetEpisodeState()
{
  prepared_ = false;
  preparation_running_ = false;
  prepared_action_pending_ = false;
  ready_valid_until_tick_ = 0;
  candidate_pending_ = false;
  candidate_delivered_ = false;
  warm_requested_ = false;
  pipeline_started_ = false;
  candidate_ = CommandCandidate{};
  pending_result_ = DiffusionStepResult{};
  prepared_result_ = DiffusionStepResult{};
  prepared_input_ = DiffusionRunnerInput{};
  previous_action_.assign(options_.metadata.joint_names.size(), 0.0);
  pipeline_.Reset();
}

bool PlanRunner::Warm(std::string* error)
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (retired_) {
    SetError(error, "D5 runner is retired");
    return false;
  }
  if (internal_faulted_) {
    SetError(error, internal_fault_reason_.empty() ? "D5 runner is faulted" : internal_fault_reason_);
    return false;
  }
  if (!service_thread_.joinable()) {
    stop_requested_ = false;
    service_thread_ = std::thread(&PlanRunner::ServiceLoop, this);
  }
  // An explicit request re-arms preparation.  The epoch advances first: every preparation that
  // started before this call is superseded, and its completion is discarded as a tombstone.
  ++preparation_epoch_;
  if (preparation_running_) {
    // A preparation is in flight and now belongs to the superseded epoch.  Its completion will be
    // discarded, so THIS request must be retained: the service loop then starts exactly one fresh
    // preparation instead of going idle while the manager still holds the runner in Warming.
    warm_requested_ = true;
    condition_.notify_all();
    SetError(error, std::string());
    return true;
  }
  if (prepared_ || warm_requested_) {
    // Already prepared, or a preparation is already queued: this call is idempotent and must not
    // queue a second preparation.
    SetError(error, std::string());
    return true;
  }
  warm_requested_ = true;
  condition_.notify_all();
  SetError(error, std::string());
  return true;
}

bool PlanRunner::IsReady() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (retired_ || internal_faulted_ || !prepared_ || preparation_running_ || candidate_pending_ ||
      candidate_delivered_) {
    return false;
  }
  const Tick minimum = options_.cadence.minimum_ready_window_ticks;
  const Tick now = current_tick_;
  const Tick valid_until = ready_valid_until_tick_;
  if (valid_until == 0 || valid_until < now) return false;
  return valid_until - now >= minimum;
}

bool PlanRunner::IsFaulted(std::string* why) const
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (retired_) {
      SetError(why, "D5 runner is retired");
      return true;
    }
    if (internal_faulted_) {
      SetError(why, internal_fault_reason_.empty() ? "D5 runner is faulted" : internal_fault_reason_);
      return true;
    }
  }
  if (backend_ != nullptr) {
    std::string backend_why;
    if (backend_->IsFaulted(&backend_why)) {
      SetError(why, backend_why.empty() ? "D5 backend is faulted" : backend_why);
      return true;
    }
  }
  SetError(why, std::string());
  return false;
}

std::size_t PlanRunner::observation_size() const { return options_.observation_size; }

Cadence PlanRunner::cadence() const { return options_.cadence; }

void PlanRunner::SetCurrentTick(Tick tick)
{
  std::lock_guard<std::mutex> lock(mutex_);
  current_tick_ = tick;
}

void PlanRunner::SetGeneration(Generation generation)
{
  std::lock_guard<std::mutex> lock(mutex_);
  generation_ = generation;
  requested_generation_ = generation;
  prepared_ = false;
  prepared_action_pending_ = false;
  ready_valid_until_tick_ = 0;
  candidate_pending_ = false;
  candidate_delivered_ = false;
  warm_requested_ = false;
  generation_requested_ = true;
  condition_.notify_all();
}

ProduceResult PlanRunner::Produce(const Observation& observation, Tick tick)
{
  std::string validation_error;
  if (!ValidateObservation(observation, &validation_error)) {
    return ProduceResult::Fault(validation_error);
  }

  DiffusionRunnerInput input;
  DiffusionStepResult result;
  bool prepared_action = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (retired_) return ProduceResult::Fault("D5 runner is retired");
    if (internal_faulted_) return ProduceResult::Fault(internal_fault_reason_);
    // Preparation owns the backend until it completes, and an outstanding candidate keeps the
    // one-in-flight contract.  Produce enters the backend only for a prepared runner that has no
    // command awaiting a receipt.
    if (!prepared_ || preparation_running_) return ProduceResult::NoCandidate();
    if (candidate_pending_ || candidate_delivered_) return ProduceResult::NoCandidate();
    if (prepared_action_pending_) {
      prepared_action = true;
      input = prepared_input_;
      result = prepared_result_;
      prepared_action_pending_ = false;
    }
  }

  if (!prepared_action) {
    std::string builder_error;
    if (!options_.input_builder(observation, tick, &input, &builder_error)) {
      Fault(builder_error.empty() ? "D5 input builder refused an observation" : builder_error);
      return ProduceResult::NoCandidate();
    }
    if (!ValidateObservation(input.observation, &builder_error)) {
      Fault(builder_error.empty() ? "D5 input builder returned an invalid observation" : builder_error);
      return ProduceResult::NoCandidate();
    }
    std::string step_error;
    if (!backend_->Step(input, &result, &step_error)) {
      Fault(step_error.empty() ? "D5 backend step failed" : step_error);
      return ProduceResult::NoCandidate();
    }
    if (TerminalBackendStatus(result.status)) {
      Fault(result.detail.empty() ? "D5 backend returned a terminal status" : result.detail);
      return ProduceResult::NoCandidate();
    }
  }

  if (result.status != x2::d5::DiffusionStatus::ACTION ||
      result.execution_id == x2::d5::kNoExecutionId) {
    return ProduceResult::NoCandidate();
  }

  CommandCandidate candidate;
  std::string candidate_error;
  if (!BuildCandidate(input, result, &candidate, &candidate_error)) {
    Fault(candidate_error.empty() ? "D5 step candidate build failed" : candidate_error);
    return ProduceResult::NoCandidate();
  }

  {
    std::lock_guard<std::mutex> lock(mutex_);
    candidate_ = candidate;
    pending_result_ = result;
    candidate_pending_ = true;
    candidate_delivered_ = true;
    ready_valid_until_tick_ = result.provenance.valid_until_tick;
  }
  return ProduceResult::Candidate(candidate);
}

bool PlanRunner::Acknowledge(const CommandTag& tag, bool accepted, std::string* error)
{
  DiffusionStepResult result;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (tag.runner != options_.runner_id || tag.generation != generation_ || !candidate_pending_ ||
        candidate_.tag.runner != tag.runner || candidate_.tag.generation != tag.generation ||
        candidate_.tag.step_id != tag.step_id) {
      SetError(error, "D5 command acknowledgement has no matching candidate");
      return false;
    }
    result = pending_result_;
  }
  std::string receipt_error;
  if (!backend_->Acknowledge(result, accepted, &receipt_error)) {
    Fault(receipt_error.empty() ? "D5 backend rejected the command receipt" : receipt_error);
    SetError(error, receipt_error.empty() ? "D5 backend rejected the command receipt" : receipt_error);
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (accepted) {
      last_published_joints_ = candidate_.joints;
      previous_action_ = candidate_.raw_action;
    }
    candidate_pending_ = false;
    candidate_delivered_ = false;
    pending_result_ = DiffusionStepResult{};
  }
  SetError(error, std::string());
  return true;
}

void PlanRunner::BeginOwnership(const HandoverContext& /*context*/)
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (retired_ || internal_faulted_) return;
  }
  std::string error;
  if (!backend_->Activate(&error)) {
    Fault(error.empty() ? "D5 backend activation failed" : error);
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  owning_ = true;
}

void PlanRunner::EndOwnership(StandbyReason /*reason*/)
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (retired_) return;
  owning_ = false;
  standby_requested_ = true;
  warm_requested_ = false;
  // A preparation that was cancelled must not be able to promote later.  The epoch invalidates an
  // in-flight Prepare completion, and the prepared state is cleared here so IsReady() cannot
  // report a stale action even before the backend standby runs on the service thread.
  ++preparation_epoch_;
  prepared_ = false;
  prepared_action_pending_ = false;
  ready_valid_until_tick_ = 0;
  candidate_pending_ = false;
  candidate_delivered_ = false;
  condition_.notify_all();
}

bool PlanRunner::Retire(std::string* error)
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (retired_) {
      const bool closed = backend_ == nullptr || backend_->worker_closed();
      const bool alive = backend_ != nullptr && backend_->worker_alive();
      if (!closed || alive) {
        SetError(error, "D5 runner cleanup is not confirmed");
        return false;
      }
      SetError(error, std::string());
      return true;
    }
    stop_requested_ = true;
    condition_.notify_all();
  }
  if (service_thread_.joinable()) service_thread_.join();
  bool cleaned = backend_ == nullptr;
  std::string cleanup_error;
  if (backend_ != nullptr) cleaned = backend_->Retire(&cleanup_error);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    retired_ = cleaned;
    if (!cleaned) {
      internal_faulted_ = true;
      internal_fault_reason_ = cleanup_error.empty() ? "D5 runner cleanup is not confirmed" : cleanup_error;
    }
  }
  if (!cleaned) {
    SetError(error, cleanup_error.empty() ? "D5 runner cleanup is not confirmed" : cleanup_error);
    return false;
  }
  if (backend_ != nullptr && (backend_->worker_alive() || !backend_->worker_closed())) {
    std::lock_guard<std::mutex> lock(mutex_);
    retired_ = false;
    internal_faulted_ = true;
    internal_fault_reason_ = "D5 runner backend did not confirm closed and not alive";
    SetError(error, internal_fault_reason_);
    return false;
  }
  SetError(error, std::string());
  return true;
}

bool PlanRunner::prepared() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return prepared_;
}

bool PlanRunner::candidate_pending() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return candidate_pending_;
}

std::string PlanRunner::Diagnostic() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  std::string text = "prepared=" + std::to_string(prepared_ ? 1 : 0);
  text += " prep_running=" + std::to_string(preparation_running_ ? 1 : 0);
  text += " warm_requested=" + std::to_string(warm_requested_ ? 1 : 0);
  text += " action_pending=" + std::to_string(prepared_action_pending_ ? 1 : 0);
  text += " candidate_pending=" + std::to_string(candidate_pending_ ? 1 : 0);
  text += " owning=" + std::to_string(owning_ ? 1 : 0);
  text += " tick=" + std::to_string(static_cast<long long>(current_tick_));
  text += " ready_until=" + std::to_string(static_cast<long long>(ready_valid_until_tick_));
  text += " gen=" + std::to_string(static_cast<long long>(generation_));
  text += " faulted=" + std::to_string(internal_faulted_ ? 1 : 0);
  if (internal_faulted_ && !internal_fault_reason_.empty()) text += " reason=\"" + internal_fault_reason_ + "\"";
  if (backend_ != nullptr) text += " prepare[" + backend_->PreparationDiagnostic() + "]";
  return text;
}

bool PlanRunner::worker_closed() const
{
  return backend_ == nullptr || backend_->worker_closed();
}

bool PlanRunner::worker_alive() const
{
  return backend_ != nullptr && backend_->worker_alive();
}

void PlanRunner::ServiceLoop()
{
  for (;;) {
    enum class Work
    {
      NONE,
      GENERATION,
      STANDBY,
      PREPARE,
    };
    Work work = Work::NONE;
    Generation requested_generation = 0;
    Generation preparation_generation = 0;
    std::uint64_t preparation_epoch = 0;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      condition_.wait(lock, [this] {
        return stop_requested_ || generation_requested_ || standby_requested_ ||
               (warm_requested_ && !prepared_ && !preparation_running_);
      });
      if (stop_requested_) return;
      if (standby_requested_) {
        work = Work::STANDBY;
        standby_requested_ = false;
      } else if (generation_requested_) {
        work = Work::GENERATION;
        generation_requested_ = false;
        requested_generation = requested_generation_;
      } else if (warm_requested_ && !prepared_ && !preparation_running_) {
        work = Work::PREPARE;
        warm_requested_ = false;
        preparation_running_ = true;
        preparation_generation = generation_;
        preparation_epoch = preparation_epoch_;
      }
    }

    if (work == Work::GENERATION) {
      std::string error;
      if (!backend_->SetGeneration(requested_generation, &error)) {
        Fault(error.empty() ? "D5 backend rejected the new generation" : error);
      }
      continue;
    }
    if (work == Work::STANDBY) {
      std::string error;
      const bool ok = backend_->Standby(&error);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!ok) {
          internal_faulted_ = true;
          internal_fault_reason_ = error.empty() ? "D5 backend standby failed" : error;
        } else {
          // A Warm() that arrived while the standby was running is a NEW explicit request: the
          // episode reset clears the episode, not the operator's request.  The flag is read here,
          // under the mutex and after the call, so a request that arrived during the standby is
          // retained and the caller's flag access is serialized with Warm().
          const bool warm_pending = warm_requested_;
          ResetEpisodeState();
          if (warm_pending) warm_requested_ = true;
        }
      }
      if (!ok) Fault(error.empty() ? "D5 backend standby failed" : error);
      continue;
    }
    if (work == Work::PREPARE) {
      // The only slow backend call still owned by the service thread.  It returns the one action
      // the manager thread is allowed to convert before the first command receipt.
      DiffusionStepResult first_action;
      DiffusionRunnerInput action_input;
      std::string error;
      const bool ok = backend_->Prepare(options_.robot_anchor, options_.prepare_source,
                                        &first_action, &action_input, &error);
      // A preparation superseded while this call was in flight is a tombstone.  Its outcome can be
      // a failure, or an observation that still carries the superseded generation tag; neither may
      // become ready nor fault the CURRENT generation, so the supersession is checked before the
      // result is validated or reported.  The new epoch's own attempt reports its own outcome.
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (generation_ != preparation_generation || preparation_epoch_ != preparation_epoch ||
            retired_ || internal_faulted_) {
          preparation_running_ = false;
          continue;
        }
      }
      if (!ok) {
        {
          std::lock_guard<std::mutex> lock(mutex_);
          preparation_running_ = false;
        }
        Fault(error.empty() ? "D5 prepare failed" : error);
        continue;
      }
      std::string input_error;
      if (!ValidateObservation(action_input.observation, &input_error)) {
        {
          std::lock_guard<std::mutex> lock(mutex_);
          preparation_running_ = false;
        }
        Fault(input_error.empty() ? "D5 prepare source returned an invalid observation" : input_error);
        continue;
      }
      std::lock_guard<std::mutex> lock(mutex_);
      if (generation_ != preparation_generation || preparation_epoch_ != preparation_epoch ||
          retired_ || internal_faulted_) {
        // The same tombstone as above, for a cancel or a new request that landed between the check
        // and this acceptance.
        preparation_running_ = false;
        continue;
      }
      // Hand the backend to the manager thread.  The prepared action is not converted here: the
      // manager converts it on its first Produce call and only then may step the backend again.
      prepared_result_ = first_action;
      prepared_input_ = action_input;
      prepared_action_pending_ = true;
      ready_valid_until_tick_ = first_action.provenance.valid_until_tick;
      prepared_ = true;
      preparation_running_ = false;
      condition_.notify_all();
      continue;
    }
  }
}
