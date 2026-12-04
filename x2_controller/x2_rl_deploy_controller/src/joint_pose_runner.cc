#include "x2_rl_deploy_controller/joint_pose_runner.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <utility>

namespace
{

std::unique_ptr<PolicyAdapter> TakeAdapter(std::unique_ptr<JointPoseReferenceAdapter> &adapter)
{
  return std::unique_ptr<PolicyAdapter>(adapter.release());
}

bool Fail(std::string *error, const std::string &text)
{
  if (error != nullptr) *error = text;
  return false;
}

constexpr double kRadiansToDegrees = 57.295779513082320876;

/// A clean window's rows 8..40 are the generated block.  The bundle carries no RNG authority, so
/// the sampler starts that block from the frozen zero window and the denoiser supplies the state.
const x2::joint_pose::JointPoseWindow &ZeroInitialNoise()
{
  static const x2::joint_pose::JointPoseWindow kZero{};
  return kZero;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// JointPoseGenerator
// ---------------------------------------------------------------------------------------------

JointPoseGenerator::JointPoseGenerator(std::unique_ptr<x2::joint_pose::JointPoseDenoiserModel> denoiser,
                                       JointPoseGeneratorConfig config,
                                       x2::joint_pose::GeneratedReference *reference)
: denoiser_(std::move(denoiser)), config_(std::move(config)), reference_(reference)
{
  thread_ = std::thread(&JointPoseGenerator::Loop, this);
}

JointPoseGenerator::~JointPoseGenerator()
{
  Stop();
}

bool JointPoseGenerator::Install(const RequestSlot &request, float *yaw_delta_rad, std::string *error)
{
  if (denoiser_ == nullptr) return Fail(error, "joint-pose denoiser model is null");
  if (reference_ == nullptr) return Fail(error, "joint-pose generated reference is null");
  const x2::joint_pose::JointPoseDenoiserCall denoiser =
      [this](const x2::joint_pose::JointPoseWindow &tokens,
             const x2::joint_pose::JointPoseStepIds &step_ids,
             x2::joint_pose::JointPoseWindow *x0_hat, std::string *call_error) {
        return denoiser_->Run(tokens, step_ids, x0_hat, call_error);
      };
  x2::joint_pose::JointPoseWindow sampled;
  if (!x2::joint_pose::RunJointPoseEuler(denoiser, config_.grid, request.clean_history,
                                         ZeroInitialNoise(), &sampled, error)) {
    return false;
  }
  float delta = 0.0F;
  if (!reference_->InstallWindow(sampled, config_.stats, config_.joint_names, config_.waist,
                                 request.centre_heading, request.generation_index, &delta, error)) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    last_installed_index_ = request.generation_index;
    last_error_.clear();
  }
  std::fprintf(stderr,
               "[joint-pose] generated reference installed at index %lld (yaw delta %.2f deg)\n",
               request.generation_index, static_cast<double>(delta) * kRadiansToDegrees);
  if (config_.yaw_jump_warn_deg > 0.0 &&
      std::abs(static_cast<double>(delta) * kRadiansToDegrees) > config_.yaw_jump_warn_deg) {
    std::fprintf(stderr,
                 "[joint-pose] warning: yaw delta %.2f deg exceeds the bundle warning limit %.2f deg\n",
                 static_cast<double>(delta) * kRadiansToDegrees, config_.yaw_jump_warn_deg);
  }
  if (yaw_delta_rad != nullptr) *yaw_delta_rad = delta;
  if (error != nullptr) error->clear();
  return true;
}

bool JointPoseGenerator::RunOnce(const x2::joint_pose::JointPoseWindow &clean_history,
                                 const Eigen::Quaternionf &centre_heading, long long generation_index,
                                 float *yaw_delta_rad, std::string *error)
{
  RequestSlot request;
  request.clean_history = clean_history;
  request.centre_heading = centre_heading;
  request.generation_index = generation_index;
  std::lock_guard<std::mutex> run_lock(run_mutex_);
  if (Install(request, yaw_delta_rad, error)) return true;
  std::lock_guard<std::mutex> lock(mutex_);
  last_error_ = error != nullptr ? *error : std::string("joint-pose regeneration failed");
  return false;
}

void JointPoseGenerator::Request(const x2::joint_pose::JointPoseWindow &clean_history,
                                 const Eigen::Quaternionf &centre_heading, long long generation_index)
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    RequestSlot request;
    request.clean_history = clean_history;
    request.centre_heading = centre_heading;
    request.generation_index = generation_index;
    pending_ = std::move(request);
  }
  condition_.notify_one();
}

void JointPoseGenerator::Cancel()
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.reset();
  }
  // Wait for an in-flight install: a cancelled episode must not install after the next
  // engagement has cleared the table.
  std::lock_guard<std::mutex> run_lock(run_mutex_);
}

void JointPoseGenerator::Stop()
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_requested_) return;
    stop_requested_ = true;
  }
  condition_.notify_all();
  if (thread_.joinable()) thread_.join();
}

long long JointPoseGenerator::last_installed_index() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return last_installed_index_;
}

std::string JointPoseGenerator::last_error() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return last_error_;
}

void JointPoseGenerator::ReportFailureOnce(const std::string &error)
{
  bool report = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error.empty()) {
      last_error_.clear();
      last_reported_error_.clear();
      return;
    }
    last_error_ = error;
    report = last_reported_error_ != error;
    last_reported_error_ = error;
  }
  if (report) {
    std::fprintf(stderr,
                 "[joint-pose] regeneration failed: %s (the previous reference keeps serving)\n",
                 error.c_str());
  }
}

void JointPoseGenerator::Loop()
{
  for (;;) {
    RequestSlot request;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      condition_.wait(lock, [this] { return stop_requested_ || pending_.has_value(); });
      if (stop_requested_) return;
      request = std::move(*pending_);
      pending_.reset();
    }
    std::string error;
    {
      std::lock_guard<std::mutex> run_lock(run_mutex_);
      bool installed = false;
      try {
        installed = Install(request, nullptr, &error);
      } catch (const std::exception &exception) {
        error = exception.what();
        installed = false;
      } catch (...) {
        error = "joint-pose regeneration threw";
        installed = false;
      }
      if (!installed) {
        ReportFailureOnce(error.empty() ? std::string("joint-pose regeneration failed") : error);
      } else {
        ReportFailureOnce(std::string());
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// JointPoseRunner
// ---------------------------------------------------------------------------------------------

JointPoseRunner::JointPoseRunner(SourceRunnerOptions options,
                                 std::unique_ptr<JointPoseReferenceAdapter> adapter,
                                 std::unique_ptr<x2::joint_pose::JointPoseReferenceSource> reference,
                                 std::unique_ptr<PolicyEngine> engine,
                                 std::unique_ptr<JointPoseGenerator> generator,
                                 JointPoseRunnerOptions joint_pose)
: SourceRunnerBase(std::move(options), TakeAdapter(adapter), std::move(engine)),
  reference_(std::move(reference)), generator_(std::move(generator)),
  joint_pose_options_(joint_pose)
{
  joint_pose_adapter_ = dynamic_cast<JointPoseReferenceAdapter *>(this->adapter());
  if (joint_pose_adapter_ != nullptr && reference_ != nullptr) {
    std::string attach_error;
    joint_pose_adapter_->AttachReference(reference_.get(), &attach_error);
  }
}

JointPoseRunner::~JointPoseRunner()
{
  // Stop the preparation thread before this class's members are destroyed: the preparation lane
  // calls the adapter, the reference and the generator, which are derived members.
  JointPoseRunner::Retire(nullptr);
}

bool JointPoseRunner::PrepareLane(std::string *error)
{
  if (joint_pose_adapter_ == nullptr) return Fail(error, "joint-pose adapter is null");
  if (reference_ == nullptr) return Fail(error, "joint-pose reference source is null");
  if (joint_pose_options_.period_ticks < 1) {
    return Fail(error, "joint-pose regeneration period must be at least one tick");
  }
  constexpr auto kWaitStep = std::chrono::milliseconds(20);
  constexpr int kWaitSteps = 50;  // one second, one control period per poll
  for (int step = 0; step < kWaitSteps && !joint_pose_adapter_->HistoryComplete(); ++step) {
    if (preparation_cancelled()) return Fail(error, "joint-pose preparation was cancelled");
    std::this_thread::sleep_for(kWaitStep);
  }
  if (preparation_cancelled()) return Fail(error, "joint-pose preparation was cancelled");
  if (!joint_pose_adapter_->HistoryComplete()) {
    return Fail(error, "joint-pose preparation timed out after 1 s waiting for 9 gap-free measured rows");
  }
  const Eigen::Quaternionf robot_anchor = joint_pose_adapter_->measured_anchor();
  const std::string kind(reference_->kind());
  if (kind == "recorded") {
    // Record the entry yaw alignment against reference frame 0 before the source applies it, then
    // let the source's own Begin recompute the identical value from the robot anchor.
    std::string alignment_error;
    joint_pose_adapter_->SetEntryAlignment(robot_anchor, &alignment_error);
    if (!alignment_error.empty()) return Fail(error, alignment_error);
    if (!joint_pose_adapter_->BeginReference(robot_anchor, error)) return false;
    x2::joint_pose::JointPoseFrame frame0;
    bool clamped = false;
    if (!reference_->FrameAt(0, &frame0, &clamped, error)) return false;
    std::fprintf(stderr,
                 "[joint-pose] recorded reference armed at index 0 (frames %lld, entry alignment %.2f deg)\n",
                 reference_->installed_tail() + 1,
                 std::abs(Eigen::AngleAxisf(joint_pose_adapter_->entry_alignment()).angle()) *
                     kRadiansToDegrees);
    lane_prepared_ = true;
    if (error != nullptr) error->clear();
    return true;
  }
  if (kind != "generated") {
    return Fail(error, "unsupported joint-pose reference source '" + kind + "'");
  }
  if (generator_ == nullptr) return Fail(error, "generated reference requires a denoiser generator");
  if (!joint_pose_adapter_->BeginReference(robot_anchor, error)) return false;
  x2::joint_pose::JointPoseWindow window;
  Eigen::Quaternionf centre_heading = Eigen::Quaternionf::Identity();
  if (!joint_pose_adapter_->BuildHistoryWindow(&window, &centre_heading, error)) return false;
  const long long generation_index = joint_pose_adapter_->reference_index();
  float yaw_delta = 0.0F;
  if (!generator_->RunOnce(window, centre_heading, generation_index, &yaw_delta, error)) return false;
  std::string alignment_error;
  joint_pose_adapter_->SetEntryAlignment(robot_anchor, &alignment_error);
  if (!alignment_error.empty()) return Fail(error, alignment_error);
  // The installed row must be readable at the index the runner is about to serve.
  x2::joint_pose::JointPoseFrame frame;
  bool clamped = false;
  if (!reference_->FrameAt(generation_index, &frame, &clamped, error)) return false;
  std::fprintf(stderr,
               "[joint-pose] generated reference installed at index %lld (frames %lld, yaw delta %.2f deg, "
               "entry alignment %.2f deg)\n",
               generation_index, reference_->installed_tail() + 1,
               static_cast<double>(yaw_delta) * kRadiansToDegrees,
               std::abs(Eigen::AngleAxisf(joint_pose_adapter_->entry_alignment()).angle()) *
                   kRadiansToDegrees);
  lane_prepared_ = true;
  if (error != nullptr) error->clear();
  return true;
}

ProduceResult JointPoseRunner::Produce(const Observation &observation, Tick tick)
{
  const long long index = joint_pose_adapter_ != nullptr ? joint_pose_adapter_->reference_index() : 0;
  if (!lane_prepared_ || joint_pose_adapter_ == nullptr || reference_ == nullptr ||
      !joint_pose_adapter_->ready()) {
    return ProduceResult::NoCandidate();
  }
  const long long tail = reference_->installed_tail();
  if (index + joint_pose_adapter_->lookahead_steps() >
      tail + joint_pose_options_.exhaustion_fallback_ticks) {
    // The reference ran out and the regeneration did not land in time.  Keep the predecessor; a
    // stale row is never held forever.
    return ProduceResult::NoCandidate();
  }
  if (generator_ != nullptr && std::string(reference_->kind()) == "generated" &&
      index - generator_->last_installed_index() >= joint_pose_options_.period_ticks) {
    // The request is one history copy on this thread; the denoise runs on the generator thread and
    // a pending request is replaced, never queued.  A ring that is not encodable is retried next
    // tick rather than sent as a partial history.
    x2::joint_pose::JointPoseWindow window;
    Eigen::Quaternionf centre_heading = Eigen::Quaternionf::Identity();
    std::string history_error;
    if (joint_pose_adapter_->BuildHistoryWindow(&window, &centre_heading, &history_error)) {
      generator_->Request(window, centre_heading, index);
    }
  }
  EngineOutput output;
  std::string error;
  if (!RunEngine(observation, tick, &output, &error)) {
    std::string fault;
    if (IsFaulted(&fault)) return ProduceResult::Fault(fault);
    return ProduceResult::NoCandidate();
  }
  CommandCandidate candidate;
  if (!BuildPolicyCandidate(observation, tick, output, &candidate, &error)) {
    return ProduceResult::Fault(error.empty() ? "joint-pose command build failed" : error);
  }
  candidate.raw_action.reserve(output.action.size());
  for (float value : output.action) candidate.raw_action.push_back(static_cast<double>(value));
  SetCandidateRawAction(candidate.raw_action);
  SetCandidateStepId(&candidate, static_cast<StepId>(index));
  return ProduceResult::Candidate(std::move(candidate));
}

bool JointPoseRunner::Acknowledge(const CommandTag &tag, bool accepted, std::string *error)
{
  if (!SourceRunnerBase::Acknowledge(tag, accepted, error)) return false;
  if (accepted && joint_pose_adapter_ != nullptr) joint_pose_adapter_->AdvanceIndex();
  return true;
}

void JointPoseRunner::EndOwnership(StandbyReason reason)
{
  SourceRunnerBase::EndOwnership(reason);
  if (joint_pose_adapter_ != nullptr) joint_pose_adapter_->ResetEpisode();
  if (generator_ != nullptr) generator_->Cancel();
  lane_prepared_ = false;
}

bool JointPoseRunner::Retire(std::string *error)
{
  if (generator_ != nullptr) generator_->Stop();
  return SourceRunnerBase::Retire(error);
}
