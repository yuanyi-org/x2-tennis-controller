#include "x2_rl_deploy_controller/vae_runner.h"

#include <cmath>
#include <utility>

namespace
{

class VaePolicyAdapterShim final : public PolicyAdapter
{
 public:
  explicit VaePolicyAdapterShim(std::shared_ptr<VaeTrackingAdapter> adapter)
  : adapter_(std::move(adapter))
  {
  }

  bool Validate(std::string* error) override
  {
    const bool valid = adapter_ != nullptr && adapter_->contract().valid;
    if (error != nullptr) *error = valid ? std::string() : "VAE adapter is not initialized";
    return valid;
  }

  bool BuildObservation(const AdapterObsContext&, Eigen::VectorXf*, std::string* error) override
  {
    if (error != nullptr) *error = "VAE observations are built by VaeRunner";
    return false;
  }

  bool BuildTarget(const Eigen::VectorXf& raw_action, double gain_multiplier,
                   AdapterTarget* target, std::string* error) override
  {
    if (adapter_ == nullptr) {
      if (error != nullptr) *error = "VAE adapter is null";
      return false;
    }
    std::vector<float> action;
    action.reserve(static_cast<std::size_t>(raw_action.size()));
    for (Eigen::Index i = 0; i < raw_action.size(); ++i) action.push_back(raw_action(i));
    return adapter_->BuildTarget(action, gain_multiplier, target, error);
  }

 private:
  std::shared_ptr<VaeTrackingAdapter> adapter_;
};

std::unique_ptr<PolicyAdapter> MakeVaePolicyAdapter(const std::shared_ptr<VaeTrackingAdapter>& adapter)
{
  return std::make_unique<VaePolicyAdapterShim>(adapter);
}

}  // namespace

VaeRunner::VaeRunner(VaeRunnerOptions options, std::unique_ptr<MotionReference> motion,
                     std::unique_ptr<VaeTrackingAdapter> adapter,
                     std::unique_ptr<PolicyEngine> engine)
: VaeRunner(std::move(options), std::move(motion),
            std::shared_ptr<VaeTrackingAdapter>(std::move(adapter)), std::move(engine))
{
}

VaeRunner::VaeRunner(VaeRunnerOptions options, std::unique_ptr<MotionReference> motion,
                     std::shared_ptr<VaeTrackingAdapter> adapter,
                     std::unique_ptr<PolicyEngine> engine)
: SourceRunnerBase(std::move(options.source), MakeVaePolicyAdapter(adapter), std::move(engine)),
  options_(std::move(options)), vae_adapter_(std::move(adapter)), motion_(std::move(motion))
{
  if (motion_ == nullptr) {
    construction_error_ = "VAE runner motion reference is null";
    return;
  }
  if (vae_adapter_ == nullptr) {
    construction_error_ = "VAE runner adapter is null";
    return;
  }
  std::string error;
  if (!vae_adapter_->Init(options_.contract, motion_.get(), &error) || !BeginReference(&error)) {
    construction_error_ = error.empty() ? "VAE runner reference initialization failed" : error;
  }
}

bool VaeRunner::BeginReference(std::string* error)
{
  std::lock_guard<std::mutex> lock(vae_mutex_);
  if (motion_ == nullptr || vae_adapter_ == nullptr) {
    if (error != nullptr) *error = "VAE runner reference is not initialized";
    return false;
  }
  if (!vae_adapter_->Begin(options_.robot_anchor, error)) return false;
  next_step_token_ = 0;
  reference_held_ = false;
  if (error != nullptr) error->clear();
  return true;
}

bool VaeRunner::Warm(std::string* error)
{
  if (!construction_error_.empty()) {
    if (error != nullptr) *error = construction_error_;
    return false;
  }
  // A warm request starts a fresh reference episode.  The manager admits at most one warm
  // request, so this reset cannot race another ownership attempt.
  std::string begin_error;
  if (!BeginReference(&begin_error)) {
    if (error != nullptr) *error = begin_error;
    return false;
  }
  return SourceRunnerBase::Warm(error);
}

bool VaeRunner::IsFaulted(std::string* why) const
{
  if (!construction_error_.empty()) {
    if (why != nullptr) *why = construction_error_;
    return true;
  }
  return SourceRunnerBase::IsFaulted(why);
}

ProduceResult VaeRunner::Produce(const Observation& observation, Tick tick)
{
  if (!options_.sensor_builder) return ProduceResult::Fault("VAE sensor builder is not configured");

  // Preparation runs on the runner-owned thread.  Until it completes the runner cannot run the
  // engine, so report no candidate and let the manager keep the current owner.
  if (!preparation_started()) return ProduceResult::NoCandidate();

  std::string error;
  std::string fault;
  if (IsFaulted(&fault)) return ProduceResult::Fault(fault);

  VaeSensorSnapshot sensor;
  if (!options_.sensor_builder(observation, &sensor, &error)) {
    return ProduceResult::Fault(error.empty() ? "VAE sensor builder refused observation" : error);
  }

  const std::vector<double> previous = PreviousActionCopy();
  std::vector<float> previous_action;
  previous_action.reserve(previous.size());
  for (double value : previous) {
    if (!std::isfinite(value)) return ProduceResult::Fault("VAE previous action is non-finite");
    previous_action.push_back(static_cast<float>(value));
  }

  VaeInferenceRequest request;
  {
    std::lock_guard<std::mutex> lock(vae_mutex_);
    if (motion_ == nullptr || vae_adapter_ == nullptr) {
      return ProduceResult::Fault("VAE runner reference is not initialized");
    }
    if (!vae_adapter_->BuildRequest(sensor, previous_action, current_generation(),
                                    next_step_token_ + 1, observation.tag.captured_us, &request,
                                    &error)) {
      return ProduceResult::Fault(error.empty() ? "VAE request build failed" : error);
    }
  }

  EngineInput input;
  input.observation = request.conditioning;
  input.reference = request.reference;
  input.conditioning = request.conditioning;
  input.previous_action = request.previous_action;
  input.generation = request.engagement_generation;
  input.step_token = request.policy_step_token;

  // Run the engine once on the manager thread and return its action in this same call.
  EngineOutput output;
  if (!RunEngineInput(observation, tick, std::move(input), &output, &error)) {
    if (IsFaulted(&fault)) return ProduceResult::Fault(fault);
    return ProduceResult::NoCandidate();
  }
  // The request token is consumed only after the engine produced a current action, so a tick
  // that runs before preparation is complete cannot skip a reference frame.
  {
    std::lock_guard<std::mutex> lock(vae_mutex_);
    next_step_token_ = output.step_token;
  }

  CommandCandidate candidate;
  if (!BuildPolicyCandidate(observation, tick, output, &candidate, &error)) {
    return ProduceResult::Fault(error.empty() ? "VAE command build failed" : error);
  }
  candidate.raw_action.reserve(output.action.size());
  for (float value : output.action) {
    if (!std::isfinite(value)) return ProduceResult::Fault("VAE action contains a non-finite value");
    candidate.raw_action.push_back(static_cast<double>(value));
  }
  SetCandidateRawAction(candidate.raw_action);
  SetCandidateStepId(&candidate, output.step_token);
  return ProduceResult::Candidate(std::move(candidate));
}

bool VaeRunner::Acknowledge(const CommandTag& tag, bool accepted, std::string* error)
{
  if (!SourceRunnerBase::Acknowledge(tag, accepted, error)) return false;
  if (!accepted) return true;

  std::lock_guard<std::mutex> lock(vae_mutex_);
  if (motion_ == nullptr) {
    if (error != nullptr) *error = "VAE runner motion reference is null";
    return false;
  }
  if (!reference_held_) motion_->AcceptStep();
  if (error != nullptr) error->clear();
  return true;
}

void VaeRunner::SetRobotAnchor(const Eigen::Quaternionf& robot_anchor)
{
  std::lock_guard<std::mutex> lock(vae_mutex_);
  options_.robot_anchor = robot_anchor;
  reference_held_ = false;
}

void VaeRunner::SetReferenceHeld(bool held)
{
  std::lock_guard<std::mutex> lock(vae_mutex_);
  reference_held_ = held;
}

bool VaeRunner::RebindMotion(const MotionReference& motion, std::string* error)
{
  std::lock_guard<std::mutex> lock(vae_mutex_);
  motion_ = std::make_unique<MotionReference>(motion);
  if (!vae_adapter_ || !vae_adapter_->Init(options_.contract, motion_.get(), error)) {
    if (error != nullptr && error->empty()) *error = "VAE runner motion rebind failed";
    return false;
  }
  next_step_token_ = 0;
  if (error != nullptr) error->clear();
  return true;
}

void VaeRunner::ResetReferenceAndHistory()
{
  {
    std::lock_guard<std::mutex> lock(vae_mutex_);
    if (motion_ != nullptr) motion_->Reset();
    next_step_token_ = 0;
  }
  // SourceRunnerBase resets the action and pipeline history on a generation change.  Standby
  // also starts a new VAE episode, so use the same reset path without changing the generation.
  ResetHistoryForStandby();
}

void VaeRunner::EndOwnership(StandbyReason reason)
{
  SourceRunnerBase::EndOwnership(reason);
  ResetReferenceAndHistory();
}

void VaeRunner::SetGeneration(Generation generation)
{
  SourceRunnerBase::SetGeneration(generation);
  std::string error;
  if (!BeginReference(&error) && construction_error_.empty()) construction_error_ = error;
}

std::uint64_t VaeRunner::next_step_token() const
{
  std::lock_guard<std::mutex> lock(vae_mutex_);
  return next_step_token_;
}
