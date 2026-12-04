#include "x2_rl_deploy_controller/source_runners.h"

#include <cmath>
#include <exception>
#include <map>
#include <utility>

#include "x2_rl_deploy_controller/detail/numeric_checks.h"

namespace
{

using x2::detail::Finite;

bool ValidVector(const Eigen::VectorXd& value, Eigen::Index size)
{
  return value.size() == size && value.allFinite();
}

std::unique_ptr<PolicyAdapter> TakeAdapter(std::unique_ptr<TrackingAdapter>& adapter)
{
  return std::unique_ptr<PolicyAdapter>(adapter.release());
}

}  // namespace

SourceRunnerBase::SourceRunnerBase(SourceRunnerOptions options,
                                   std::unique_ptr<PolicyAdapter> adapter,
                                   std::unique_ptr<PolicyEngine> engine)
: options_(std::move(options)), adapter_(std::move(adapter)), engine_(std::move(engine)),
  command_source_(options_.command_source), generation_(options_.generation)
{
  pipeline_.Init(options_.metadata, options_.pipeline_params, nullptr);
  // The history is the raw action, so its width is the export's action width and not the joint
  // count: 29 for the 112-wide tennis layout, `joint_names.size()` otherwise.
  previous_action_.assign(static_cast<std::size_t>(PolicyActionWidth(options_.metadata)), 0.0);
  if (ValidVector(options_.initial_measured, static_cast<Eigen::Index>(options_.metadata.joint_names.size())) &&
      ValidVector(options_.initial_stiffness, static_cast<Eigen::Index>(options_.metadata.joint_names.size())) &&
      ValidVector(options_.initial_damping, static_cast<Eigen::Index>(options_.metadata.joint_names.size()))) {
    PrepareInitialPipeline(options_.initial_measured, options_.initial_stiffness, options_.initial_damping);
  }
}

SourceRunnerBase::~SourceRunnerBase()
{
  StopPreparationThread();
}

void SourceRunnerBase::SetError(std::string* error, const std::string& text) const
{
  if (error != nullptr) *error = text;
}

bool SourceRunnerBase::Warm(std::string* error)
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (retired_) {
    SetError(error, "runner is retired");
    return false;
  }
  if (internal_faulted_) {
    SetError(error, internal_fault_reason_.empty() ? "runner preparation faulted" : internal_fault_reason_);
    return false;
  }
  if (!preparation_thread_.joinable()) {
    stop_requested_ = false;
    preparation_thread_ = std::thread(&SourceRunnerBase::PrepareLoop, this);
  }
  if (!engine_) {
    // The JOINT_DEFAULT hold has no preparation work.  Its preparation thread still belongs to
    // the runner, which keeps its lifecycle shape identical to the policy sources.
    preparation_complete_ = true;
    prepared_ = true;
    condition_.notify_all();
    SetError(error, std::string());
    return true;
  }
  if (preparation_complete_ && prepared_) {
    SetError(error, std::string());
    return true;
  }
  preparation_requested_ = true;
  condition_.notify_all();
  SetError(error, std::string());
  return true;
}

bool SourceRunnerBase::IsReady() const
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (retired_ || internal_faulted_ || !preparation_complete_ || !prepared_) return false;
  }
  std::string why;
  return !IsFaulted(&why);
}

bool SourceRunnerBase::IsFaulted(std::string* why) const
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (retired_) {
      SetError(why, "runner is retired");
      return true;
    }
    if (internal_faulted_) {
      SetError(why, internal_fault_reason_.empty() ? "runner faulted" : internal_fault_reason_);
      return true;
    }
  }
  if (options_.fault_probe) {
    std::string external_why;
    if (options_.fault_probe(&external_why)) {
      SetError(why, external_why.empty() ? "global safety latch is set" : external_why);
      return true;
    }
  }
  SetError(why, std::string());
  return false;
}

std::size_t SourceRunnerBase::observation_size() const
{
  return options_.observation_size;
}

Cadence SourceRunnerBase::cadence() const
{
  return options_.cadence;
}

void SourceRunnerBase::SetCurrentTick(Tick tick)
{
  std::lock_guard<std::mutex> lock(mutex_);
  current_tick_ = tick;
}

void SourceRunnerBase::SetGeneration(Generation generation)
{
  std::lock_guard<std::mutex> lock(mutex_);
  generation_ = generation;
  previous_action_.assign(static_cast<std::size_t>(PolicyActionWidth(options_.metadata)), 0.0);
  pending_candidate_ = false;
  pending_joints_.clear();
  pending_raw_action_.clear();
  prepared_ = false;
  preparation_complete_ = false;
  preparation_requested_ = false;
  internal_faulted_ = false;
  internal_fault_reason_.clear();
}

Generation SourceRunnerBase::current_generation() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return generation_;
}

std::vector<double> SourceRunnerBase::PreviousActionCopy() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return previous_action_;
}

void SourceRunnerBase::ResetHistoryForStandby()
{
  std::lock_guard<std::mutex> lock(mutex_);
  previous_action_.assign(static_cast<std::size_t>(PolicyActionWidth(options_.metadata)), 0.0);
  last_published_joints_.clear();
  pending_candidate_ = false;
  pending_joints_.clear();
  pending_raw_action_.clear();
  pipeline_.Reset();
}

bool SourceRunnerBase::BuildObservation(const AdapterObsContext& context, Eigen::VectorXf* observation,
                                         std::string* error)
{
  if (adapter_ == nullptr) {
    SetError(error, "policy observation adapter is null");
    return false;
  }
  // A runner without a source passes the caller's context straight through: the copy below exists
  // only where a source was injected, so the seam costs nothing in the default configuration.
  AdapterObsContext commanded;
  const AdapterObsContext* effective = &context;
  if (command_source_) {
    commanded = context;
    commanded.command = command_source_->Latest(x2::detail::MonotonicNowUs() * 1000).twist;
    effective = &commanded;
  }
  return adapter_->BuildObservation(*effective, observation, error);
}

bool SourceRunnerBase::preparation_complete() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return preparation_complete_;
}

bool SourceRunnerBase::preparation_started() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return preparation_complete_ || preparation_requested_;
}

bool SourceRunnerBase::preparation_cancelled() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return stop_requested_;
}

bool SourceRunnerBase::PrepareLane(std::string*)
{
  return true;
}

void SourceRunnerBase::SetInitialEngagement(const Eigen::VectorXd& measured,
                                            const Eigen::VectorXd& stiffness,
                                            const Eigen::VectorXd& damping)
{
  if (!PrepareInitialPipeline(measured, stiffness, damping)) return;
  options_.initial_measured = measured;
  options_.initial_stiffness = stiffness;
  options_.initial_damping = damping;
}

bool SourceRunnerBase::PrepareInitialPipeline(const Eigen::VectorXd& measured,
                                               const Eigen::VectorXd& stiffness,
                                               const Eigen::VectorXd& damping)
{
  const Eigen::Index n = static_cast<Eigen::Index>(options_.metadata.joint_names.size());
  if (!ValidVector(measured, n) || !ValidVector(stiffness, n) || !ValidVector(damping, n)) return false;
  pipeline_.BeginEngagement(measured, stiffness, damping);
  return true;
}

void SourceRunnerBase::BeginPipelineFromContext(const HandoverContext& context)
{
  const Eigen::Index n = static_cast<Eigen::Index>(options_.metadata.joint_names.size());
  if (context.measured_positions.empty() || context.predecessor_last_published.empty()) return;

  std::map<std::string, double> measured;
  for (const MeasuredJoint& joint : context.measured_positions) measured[joint.name] = joint.position;
  std::map<std::string, JointCommand> previous;
  for (const JointCommand& joint : context.predecessor_last_published) previous[joint.name] = joint;

  Eigen::VectorXd measured_vector = Eigen::VectorXd::Zero(n);
  Eigen::VectorXd stiffness = Eigen::VectorXd::Zero(n);
  Eigen::VectorXd damping = Eigen::VectorXd::Zero(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    const std::string& name = options_.metadata.joint_names[static_cast<std::size_t>(i)];
    const auto measured_it = measured.find(name);
    if (measured_it == measured.end() || !std::isfinite(measured_it->second)) return;
    measured_vector(i) = measured_it->second;
    const auto previous_it = previous.find(name);
    if (previous_it != previous.end() && std::isfinite(previous_it->second.stiffness) &&
        std::isfinite(previous_it->second.damping)) {
      stiffness(i) = previous_it->second.stiffness;
      damping(i) = previous_it->second.damping;
    } else {
      stiffness(i) = options_.metadata.joint_stiffness[static_cast<std::size_t>(i)] * options_.gain_multiplier;
      damping(i) = options_.metadata.joint_damping[static_cast<std::size_t>(i)] * options_.gain_multiplier;
    }
  }
  pipeline_.BeginEngagement(measured_vector, stiffness, damping);
}

bool SourceRunnerBase::ValidateObservation(const Observation& observation, std::string* error) const
{
  const Generation generation = current_generation();
  if (!ObservationTagMatches(observation, options_.adaptor_name, generation,
                             observation.tag.captured_us, -1, error)) {
    return false;
  }
  if (options_.observation_size != 0 && observation.values.size() != options_.observation_size) {
    SetError(error, "observation width does not match runner");
    return false;
  }
  for (double value : observation.values) {
    if (!std::isfinite(value)) {
      SetError(error, "observation contains a non-finite value");
      return false;
    }
  }
  return true;
}

bool SourceRunnerBase::RunEngine(const Observation& observation, Tick tick,
                                  EngineOutput* output, std::string* error)
{
  return RunEngineAtTime(observation, tick, 0.0F, output, error);
}

bool SourceRunnerBase::RunEngineAtTime(const Observation& observation, Tick tick, float time_step,
                                       EngineOutput* output, std::string* error)
{
  EngineInput input;
  input.observation.assign(observation.values.begin(), observation.values.end());
  input.time_step = time_step;
  return RunEngineInput(observation, tick, std::move(input), output, error);
}

bool SourceRunnerBase::RunEngineInput(const Observation& observation, Tick tick, EngineInput input,
                                      EngineOutput* output, std::string* error)
{
  if (output == nullptr) {
    SetError(error, "engine output is null");
    return false;
  }
  if (!ValidateObservation(observation, error)) return false;

  PolicyEngine* engine = nullptr;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (retired_ || internal_faulted_) {
      SetError(error, "runner is not ready");
      return false;
    }
    // The engine is entered only from Produce() on the manager thread; the preparation thread
    // runs Prepare() and never runs the engine.
    if (engine_ == nullptr || !prepared_ || !preparation_complete_) {
      // Preparation is still running or refused; the manager keeps the current owner.  This is
      // not a fault, so the message is only a diagnostic.
      SetError(error, "runner preparation is not complete");
      return false;
    }
    engine = engine_.get();
    input.tick = tick;
    input.generation = generation_;
  }

  EngineOutput produced;
  std::string run_error;
  bool ok = false;
  try {
    ok = engine->Run(input, &produced, &run_error);
  } catch (const std::exception& exception) {
    run_error = exception.what();
    ok = false;
  } catch (...) {
    run_error = "engine threw during Run";
    ok = false;
  }
  if (ok && (!Finite(produced.action) || !Finite(produced.reference_position) ||
             !Finite(produced.reference_velocity) || !Finite(produced.reference_body_quaternion))) {
    run_error = "engine returned a non-finite value";
    ok = false;
  }
  if (!ok) {
    std::lock_guard<std::mutex> lock(mutex_);
    internal_faulted_ = true;
    internal_fault_reason_ = run_error.empty() ? "engine rejected the request" : run_error;
    SetError(error, internal_fault_reason_);
    return false;
  }
  if (produced.step_token == 0) produced.step_token = input.step_token;
  *output = std::move(produced);
  SetError(error, std::string());
  return true;
}

void SourceRunnerBase::PrepareLoop()
{
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      condition_.wait(lock, [this] { return stop_requested_ || preparation_requested_; });
      if (stop_requested_) return;
      preparation_requested_ = false;
    }

    std::string prepare_error;
    bool prepared = false;
    try {
      prepared = engine_ != nullptr && engine_->Prepare(&prepare_error);
    } catch (const std::exception& exception) {
      prepare_error = exception.what();
      prepared = false;
    } catch (...) {
      prepare_error = "engine threw during Prepare";
      prepared = false;
    }
    if (prepared) {
      try {
        prepared = PrepareLane(&prepare_error);
      } catch (const std::exception& exception) {
        prepare_error = exception.what();
        prepared = false;
      } catch (...) {
        prepare_error = "runner threw during lane preparation";
        prepared = false;
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    preparation_complete_ = true;
    prepared_ = prepared;
    if (!prepared) {
      internal_faulted_ = true;
      internal_fault_reason_ = prepare_error.empty() ? "engine preparation failed" : prepare_error;
    }
    condition_.notify_all();
  }
}

void SourceRunnerBase::StopPreparationThread()
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!preparation_thread_.joinable()) {
      retired_ = true;
      return;
    }
    stop_requested_ = true;
    condition_.notify_all();
  }
  if (preparation_thread_.joinable()) preparation_thread_.join();
  std::lock_guard<std::mutex> lock(mutex_);
  preparation_thread_ = std::thread();
  retired_ = true;
  prepared_ = false;
  preparation_complete_ = false;
}

bool SourceRunnerBase::Acknowledge(const CommandTag& tag, bool accepted, std::string* error)
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (tag.runner != options_.runner_id || tag.generation != generation_) {
    SetError(error, "command acknowledgement tag mismatch");
    return false;
  }
  if (!pending_candidate_ || pending_tag_.runner != tag.runner ||
      pending_tag_.generation != tag.generation || pending_tag_.step_id != tag.step_id) {
    SetError(error, "command acknowledgement has no matching candidate");
    return false;
  }
  if (accepted) {
    last_published_joints_ = pending_joints_;
    previous_action_ = pending_raw_action_;
  }
  pending_candidate_ = false;
  pending_joints_.clear();
  pending_raw_action_.clear();
  SetError(error, std::string());
  return true;
}

void SourceRunnerBase::PrepareHandover(const HandoverContext& context, Observation* observation)
{
  // Entry setup, not ownership.  Seed the previous-action history and the entry blend before the
  // successor's first pipeline step, then refresh the adapter-built observation term that carries
  // that history, so the first inference sees the seed rather than the pre-seed observation.
  const std::size_t n = static_cast<std::size_t>(PolicyActionWidth(options_.metadata));
  bool seeded = false;
  if (context.predecessor_last_accepted_raw_action.size() == n) {
    std::lock_guard<std::mutex> lock(mutex_);
    previous_action_ = context.predecessor_last_accepted_raw_action;
    seeded = true;
  }
  if (!context.measured_positions.empty()) BeginPipelineFromContext(context);
  if (observation != nullptr && seeded) RefreshObservationPreviousAction(observation);
}

void SourceRunnerBase::RefreshObservationPreviousAction(Observation* observation) const
{
  // Only an adapter-built observation carries a previous-action term.  A raw sensor payload
  // declares observation_size 0 and is never touched.
  if (observation == nullptr || options_.observation_size == 0 ||
      observation->values.size() != options_.observation_size) {
    return;
  }
  const PolicyMetadata& metadata = options_.metadata;
  const int joint_count = static_cast<int>(metadata.joint_names.size());
  // The `actions` term is the raw action, so its width is the declared action width.  Reading it as
  // the joint count would write past the term into `command` and the ball term on the 112-wide
  // tennis layout, whose 29 actions span 31 joints.
  const int action_count = PolicyActionWidth(metadata);
  int offset = 0;
  for (std::size_t i = 0; i < metadata.observation_names.size(); ++i) {
    const std::string& term = metadata.observation_names[i];
    const int width = RecognizedTermSize(term, joint_count, metadata.command_names,
                                         metadata.motion_lookahead_steps, action_count);
    if (width < 0) return;  // unknown layout: never guess a term offset
    if (term == "actions") {
      if (i >= metadata.observation_terms_scale.size() || action_count <= 0 ||
          offset + action_count > static_cast<int>(observation->values.size())) {
        return;
      }
      std::vector<double> seed;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        seed = previous_action_;
      }
      if (seed.size() != static_cast<std::size_t>(action_count)) return;
      const double scale = metadata.observation_terms_scale[i];
      for (int k = 0; k < action_count; ++k) {
        observation->values[static_cast<std::size_t>(offset + k)] = seed[static_cast<std::size_t>(k)] * scale;
      }
      return;
    }
    offset += width;
  }
}

void SourceRunnerBase::BeginOwnership(const HandoverContext& /*context*/)
{
  // Ownership only.  The handover entry (previous-action seed and pipeline engagement) is applied
  // once by PrepareHandover, before the successor's first command conversion, so this call must
  // not disturb the action history that Acknowledge(true) just accepted.
  std::lock_guard<std::mutex> lock(mutex_);
  owning_ = true;
}

void SourceRunnerBase::EndOwnership(StandbyReason /*reason*/)
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    owning_ = false;
  }
  // Decision 31: standby never carries inference history into a later engagement.
  ResetHistoryForStandby();
}

bool SourceRunnerBase::Retire(std::string* error)
{
  StopPreparationThread();
  SetError(error, std::string());
  return true;
}

bool SourceRunnerBase::BuildPolicyCandidate(const Observation& observation, Tick tick,
                                            const EngineOutput& output,
                                            CommandCandidate* candidate, std::string* error)
{
  if (candidate == nullptr) {
    SetError(error, "command candidate is null");
    return false;
  }
  // The raw action is `PolicyActionWidth` values wide: 29 for the 112-wide tennis layout, whose 29
  // actions span 31 joints, and the joint count for every export that drives all of them.
  const std::size_t n = static_cast<std::size_t>(PolicyActionWidth(options_.metadata));
  if (output.action.size() != n) {
    SetError(error, "engine action width does not match policy metadata");
    return false;
  }
  // The action reaches the joints through the pipeline, which converts it itself.  Converting it
  // here first as well proved nothing: the pipeline converts the same action with the same
  // metadata, so its own BuildAdapterTarget is the only validation this candidate needs.
  Eigen::VectorXf action(static_cast<Eigen::Index>(n));
  for (std::size_t i = 0; i < n; ++i) action(static_cast<Eigen::Index>(i)) = output.action[i];

  // `measured` is indexed by ACTION order, like `action`: action i's joint is the i-th named action
  // joint (`joint_names[i]` when the export names no action order).  Indexing it by joint order
  // would pair action i with the wrong joint whenever the action order is not a prefix of the joint
  // order - which it is not for the 112-wide tennis layout.  JointCommandPipeline::Step does not
  // read the vector today (its signature takes it and ignores it); the order still has to be the
  // action's, because a joint-ordered vector of the action width is not the argument it names.
  std::map<std::string, double> measured_by_name;
  for (const JointObservation& joint : observation.joints) measured_by_name[joint.name] = joint.position;
  Eigen::VectorXd measured = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));
  for (std::size_t i = 0; i < n; ++i) {
    const std::string& name = options_.metadata.action_joint_names.empty()
                                 ? options_.metadata.joint_names[i]
                                 : options_.metadata.action_joint_names[i];
    const auto it = measured_by_name.find(name);
    if (it != measured_by_name.end()) measured(static_cast<Eigen::Index>(i)) = it->second;
  }

  std::map<std::string, double> position;
  std::map<std::string, double> stiffness;
  std::map<std::string, double> damping;
  if (!pipeline_.Step(action, measured, options_.inference_dt_s, options_.gain_multiplier, {},
                      &position, &stiffness, &damping, error)) {
    return false;
  }
  return BuildCandidateFromMaps(position, stiffness, damping, tick, candidate, error);
}

bool SourceRunnerBase::BuildCandidateFromMaps(const std::map<std::string, double>& position,
                                               const std::map<std::string, double>& stiffness,
                                               const std::map<std::string, double>& damping,
                                               Tick tick, CommandCandidate* candidate,
                                               std::string* error)
{
  if (candidate == nullptr) {
    SetError(error, "command candidate is null");
    return false;
  }
  CommandCandidate built;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    built.tag.runner = options_.runner_id;
    built.tag.generation = generation_;
    built.tag.created_us = 0;
    built.tag.plan_id = 0;
    built.tag.step_id = tick;
  }
  for (const std::string& name : options_.metadata.joint_names) {
    const auto p = position.find(name);
    const auto k = stiffness.find(name);
    const auto d = damping.find(name);
    if (p == position.end() || k == stiffness.end() || d == damping.end() ||
        !std::isfinite(p->second) || !std::isfinite(k->second) || !std::isfinite(d->second)) {
      SetError(error, "pipeline omitted or invalid joint command: " + name);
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
  *candidate = built;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_candidate_ = true;
    pending_tag_ = built.tag;
    pending_joints_ = built.joints;
    pending_raw_action_ = built.raw_action;
  }
  SetError(error, std::string());
  return true;
}

void SourceRunnerBase::SetCandidateRawAction(const std::vector<double>& raw_action)
{
  std::lock_guard<std::mutex> lock(mutex_);
  pending_raw_action_ = raw_action;
  pending_candidate_ = true;
}

void SourceRunnerBase::SetCandidateStepId(CommandCandidate* candidate, StepId step_id)
{
  if (candidate != nullptr) candidate->tag.step_id = step_id;
  std::lock_guard<std::mutex> lock(mutex_);
  if (pending_candidate_) pending_tag_.step_id = step_id;
}

StandingRunner::StandingRunner(SourceRunnerOptions options,
                               std::unique_ptr<VelocityAdapter> adapter,
                               std::unique_ptr<PolicyEngine> engine)
: SourceRunnerBase(std::move(options), std::move(adapter), std::move(engine))
{
}

bool StandingRunner::NeedsTwistCommand() const
{
  return true;
}

ProduceResult StandingRunner::Produce(const Observation& observation, Tick tick)
{
  EngineOutput output;
  std::string error;
  if (!RunEngine(observation, tick, &output, &error)) {
    std::string fault;
    if (IsFaulted(&fault)) return ProduceResult::Fault(fault);
    return ProduceResult::NoCandidate();
  }
  CommandCandidate candidate;
  if (!BuildPolicyCandidate(observation, tick, output, &candidate, &error)) {
    return ProduceResult::Fault(error.empty() ? "standing command build failed" : error);
  }
  candidate.raw_action.reserve(output.action.size());
  for (float value : output.action) candidate.raw_action.push_back(static_cast<double>(value));
  SetCandidateRawAction(candidate.raw_action);
  return ProduceResult::Candidate(std::move(candidate));
}

TrackingRunner::TrackingRunner(SourceRunnerOptions options,
                               std::unique_ptr<TrackingAdapter> adapter,
                               std::unique_ptr<PolicyEngine> engine)
: SourceRunnerBase(std::move(options), TakeAdapter(adapter), std::move(engine))
{
  tracking_adapter_ = dynamic_cast<TrackingAdapter*>(this->adapter());
}

bool TrackingRunner::BeginReference(const Eigen::Quaternionf& robot_anchor_quat_w,
                                    const Eigen::VectorXf& probe_ref_pos,
                                    const Eigen::VectorXf& probe_ref_vel,
                                    const Eigen::Quaternionf& probe_anchor_quat_w,
                                    double start_frame, double frames_per_tick,
                                    std::string* error)
{
  // tracking_adapter_ is set by the corrected constructor in the implementation below.
  if (tracking_adapter_ == nullptr ||
      !tracking_adapter_->BeginTracking(robot_anchor_quat_w, probe_ref_pos, probe_ref_vel,
                                        probe_anchor_quat_w, start_frame, frames_per_tick)) {
    SetError(error, tracking_adapter_ == nullptr ? "tracking adapter is null"
                                                 : tracking_adapter_->begin_tracking_error());
    return false;
  }
  reference_seeded_ = true;
  frames_per_tick_ = frames_per_tick;
  source_time_step_ = start_frame;
  SetError(error, std::string());
  return true;
}

void TrackingRunner::HoldReference(bool hold)
{
  if (tracking_adapter_ != nullptr) tracking_adapter_->HoldReference(hold);
}

ProduceResult TrackingRunner::Produce(const Observation& observation, Tick tick)
{
  EngineOutput output;
  std::string error;
  if (!RunEngineAtTime(observation, tick, static_cast<float>(source_time_step_), &output, &error)) {
    std::string fault;
    if (IsFaulted(&fault)) return ProduceResult::Fault(fault);
    return ProduceResult::NoCandidate();
  }
  if (tracking_adapter_ == nullptr) return ProduceResult::Fault("tracking adapter is null");
  const std::size_t n = options().metadata.joint_names.size();
  if (output.reference_position.size() != n || output.reference_velocity.size() != n) {
    return ProduceResult::Fault("tracking engine did not return a complete reference");
  }
  const std::size_t expected_quaternions = output.body_count * 4;
  if (expected_quaternions != output.reference_body_quaternion.size()) {
    return ProduceResult::Fault("tracking engine body quaternion width mismatch");
  }
  Eigen::VectorXf position(static_cast<Eigen::Index>(n));
  Eigen::VectorXf velocity(static_cast<Eigen::Index>(n));
  for (std::size_t i = 0; i < n; ++i) {
    position(static_cast<Eigen::Index>(i)) = output.reference_position[i];
    velocity(static_cast<Eigen::Index>(i)) = output.reference_velocity[i];
  }
  Eigen::MatrixXf quaternions(static_cast<Eigen::Index>(output.body_count), 4);
  for (std::size_t r = 0; r < output.body_count; ++r) {
    for (int c = 0; c < 4; ++c) {
      quaternions(static_cast<Eigen::Index>(r), c) =
          output.reference_body_quaternion[r * 4 + static_cast<std::size_t>(c)];
    }
  }
  if (!reference_seeded_ || !tracking_adapter_->UpdateReference(position, velocity, quaternions,
                                                                  source_time_step_)) {
    return ProduceResult::Fault(reference_seeded_ ? tracking_adapter_->reference_update_error()
                                                  : "tracking reference has not been seeded");
  }
  source_time_step_ = tracking_adapter_->time_step();

  CommandCandidate candidate;
  if (!BuildPolicyCandidate(observation, tick, output, &candidate, &error)) {
    return ProduceResult::Fault(error.empty() ? "tracking command build failed" : error);
  }
  candidate.raw_action.reserve(output.action.size());
  for (float value : output.action) candidate.raw_action.push_back(static_cast<double>(value));
  SetCandidateRawAction(candidate.raw_action);
  return ProduceResult::Candidate(std::move(candidate));
}

void TrackingRunner::EndOwnership(StandbyReason reason)
{
  SourceRunnerBase::EndOwnership(reason);
  if (tracking_adapter_ != nullptr) tracking_adapter_->HoldReference(false);
  reference_seeded_ = false;
}

void TrackingRunner::SetGeneration(Generation generation)
{
  SourceRunnerBase::SetGeneration(generation);
  if (tracking_adapter_ != nullptr) tracking_adapter_->HoldReference(false);
  reference_seeded_ = false;
}

VendorRunner::VendorRunner(SourceRunnerOptions options,
                           std::unique_ptr<VendorTrackingAdapter> adapter,
                           std::unique_ptr<PolicyEngine> engine)
: SourceRunnerBase(std::move(options), std::move(adapter), std::move(engine))
{
}

bool VendorRunner::BeginReference(const Eigen::VectorXf& probe_ref_pos,
                                  const Eigen::VectorXf& probe_ref_vel,
                                  double start_frame, double frames_per_tick,
                                  std::string* error)
{
  vendor_adapter_ = dynamic_cast<VendorTrackingAdapter*>(adapter());
  if (vendor_adapter_ == nullptr) {
    SetError(error, "vendor adapter is null");
    return false;
  }
  vendor_adapter_->BeginTracking(probe_ref_pos, probe_ref_vel, start_frame, frames_per_tick);
  reference_seeded_ = vendor_adapter_->diagnostic_reference().valid;
  if (!reference_seeded_) {
    SetError(error, "vendor reference seed is invalid");
    return false;
  }
  frames_per_tick_ = frames_per_tick;
  source_time_step_ = start_frame;
  SetError(error, std::string());
  return true;
}

void VendorRunner::HoldReference(bool hold)
{
  if (vendor_adapter_ != nullptr) vendor_adapter_->HoldReference(hold);
}

ProduceResult VendorRunner::Produce(const Observation& observation, Tick tick)
{
  EngineOutput output;
  std::string error;
  if (!RunEngineAtTime(observation, tick, static_cast<float>(source_time_step_), &output, &error)) {
    std::string fault;
    if (IsFaulted(&fault)) return ProduceResult::Fault(fault);
    return ProduceResult::NoCandidate();
  }
  vendor_adapter_ = dynamic_cast<VendorTrackingAdapter*>(adapter());
  if (vendor_adapter_ == nullptr) return ProduceResult::Fault("vendor adapter is null");
  const std::size_t n = options().metadata.joint_names.size();
  if (output.reference_position.size() != n || output.reference_velocity.size() != n) {
    return ProduceResult::Fault("vendor engine did not return a complete reference");
  }
  Eigen::VectorXf position(static_cast<Eigen::Index>(n));
  Eigen::VectorXf velocity(static_cast<Eigen::Index>(n));
  for (std::size_t i = 0; i < n; ++i) {
    position(static_cast<Eigen::Index>(i)) = output.reference_position[i];
    velocity(static_cast<Eigen::Index>(i)) = output.reference_velocity[i];
  }
  if (!reference_seeded_) return ProduceResult::Fault("vendor reference has not been seeded");
  vendor_adapter_->UpdateReference(position, velocity, source_time_step_);
  source_time_step_ = vendor_adapter_->time_step();

  CommandCandidate candidate;
  if (!BuildPolicyCandidate(observation, tick, output, &candidate, &error)) {
    return ProduceResult::Fault(error.empty() ? "vendor command build failed" : error);
  }
  candidate.raw_action.reserve(output.action.size());
  for (float value : output.action) candidate.raw_action.push_back(static_cast<double>(value));
  SetCandidateRawAction(candidate.raw_action);
  return ProduceResult::Candidate(std::move(candidate));
}

void VendorRunner::EndOwnership(StandbyReason reason)
{
  SourceRunnerBase::EndOwnership(reason);
  if (vendor_adapter_ != nullptr) vendor_adapter_->HoldReference(false);
  reference_seeded_ = false;
}

void VendorRunner::SetGeneration(Generation generation)
{
  SourceRunnerBase::SetGeneration(generation);
  if (vendor_adapter_ != nullptr) vendor_adapter_->HoldReference(false);
  reference_seeded_ = false;
}

JointDefaultRunner::JointDefaultRunner(HoldRunnerOptions options)
: SourceRunnerBase(
      SourceRunnerOptions{options.runner_id,
                           options.adaptor_name,
                           options.generation,
                           options.metadata,
                           options.pipeline_params,
                           options.gain_multiplier,
                           0.02,
                           options.observation_size,
                           options.cadence,
                           options.fault_probe,
                           Eigen::VectorXd(),
                           Eigen::VectorXd(),
                           Eigen::VectorXd(),
                           // The JOINT_DEFAULT hold is not a velocity consumer: no source.
                           std::shared_ptr<x2::d5::TwistCommandSource>()},
      nullptr, nullptr),
  hold_options_(std::move(options))
{
}

void JointDefaultRunner::EndOwnership(StandbyReason reason)
{
  std::lock_guard<std::mutex> lock(hold_mutex_);
  SourceRunnerBase::EndOwnership(reason);
  has_command_ = false;
  position_.clear();
  stiffness_.clear();
  damping_.clear();
}

void JointDefaultRunner::SetGeneration(Generation generation)
{
  std::lock_guard<std::mutex> lock(hold_mutex_);
  SourceRunnerBase::SetGeneration(generation);
  has_command_ = false;
  position_.clear();
  stiffness_.clear();
  damping_.clear();
}

bool JointDefaultRunner::AdvanceControlStep(const Eigen::VectorXd& measured, double dt_s,
                                            std::string* error)
{
  std::lock_guard<std::mutex> lock(hold_mutex_);
  if (!pipeline().JointDefaultStep(measured, dt_s, hold_options_.minimum_duration_s,
                                   hold_options_.gain_multiplier, {}, &position_, &stiffness_,
                                   &damping_, error)) {
    return false;
  }
  has_command_ = true;
  return true;
}

ProduceResult JointDefaultRunner::Produce(const Observation& observation, Tick tick)
{
  std::map<std::string, double> position;
  std::map<std::string, double> stiffness;
  std::map<std::string, double> damping;
  {
    std::lock_guard<std::mutex> lock(hold_mutex_);
    if (!has_command_) {
      std::map<std::string, double> measured_by_name;
      for (const JointObservation& joint : observation.joints) measured_by_name[joint.name] = joint.position;
      Eigen::VectorXd measured(static_cast<Eigen::Index>(hold_options_.metadata.joint_names.size()));
      measured.setZero();
      for (Eigen::Index i = 0; i < measured.size(); ++i) {
        const auto it = measured_by_name.find(hold_options_.metadata.joint_names[static_cast<std::size_t>(i)]);
        if (it != measured_by_name.end()) measured(i) = it->second;
      }
      std::string advance_error;
      if (!pipeline().JointDefaultStep(measured, 0.0, hold_options_.minimum_duration_s,
                                       hold_options_.gain_multiplier, {}, &position_, &stiffness_,
                                       &damping_, &advance_error)) {
        return ProduceResult::Fault(advance_error.empty() ? "JOINT_DEFAULT command build failed" : advance_error);
      }
      has_command_ = true;
    }
    position = position_;
    stiffness = stiffness_;
    damping = damping_;
  }
  CommandCandidate candidate;
  std::string error;
  if (!BuildCandidateFromMaps(position, stiffness, damping, tick, &candidate, &error)) {
    return ProduceResult::Fault(error.empty() ? "JOINT_DEFAULT command build failed" : error);
  }
  return ProduceResult::Candidate(std::move(candidate));
}
