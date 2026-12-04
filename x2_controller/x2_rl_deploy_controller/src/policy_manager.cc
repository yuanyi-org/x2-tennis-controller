#include "x2_rl_deploy_controller/policy_manager.h"
#include "x2_rl_deploy_controller/frame_timing.h"

#include <atomic>
#include <cmath>
#include <limits>
#include <set>
#include <utility>

#include "x2_rl_deploy_controller/detail/numeric_checks.h"

namespace
{

using x2::detail::Finite;

bool ValidCadence(const Cadence& cadence)
{
  return Finite(cadence.hz) && cadence.hz > 0.0 && cadence.minimum_ready_window_ticks > 0;
}

bool ObservationPayloadFinite(const Observation& observation)
{
  for (const JointObservation& joint : observation.joints) {
    if (!Finite(joint.position) || !Finite(joint.velocity)) return false;
  }
  for (const ImuObservation& imu : observation.imus) {
    if (!Finite(imu.angular_velocity) || !Finite(imu.projected_gravity)) return false;
  }
  return Finite(observation.values);
}

}  // namespace

PolicyManager::PolicyManager(PolicyManagerConfig config) : config_(std::move(config))
{
  PublishSnapshot(std::string(), 0, nullptr, false, std::string());

  if (!Finite(config_.manager_hz) || config_.manager_hz <= 0.0) {
    configuration_error_ = "manager_hz must be finite and positive";
  } else if (config_.max_handover_attempts == 0) {
    configuration_error_ = "max_handover_attempts must be positive";
  } else if (config_.robot_model.groups.empty()) {
    configuration_error_ = "robot model has no dispatch groups";
  } else {
    std::set<std::string> group_names;
    std::set<std::string> joint_names;
    for (const RobotJointGroup& group : config_.robot_model.groups) {
      if (group.name.empty() || !group_names.insert(group.name).second) {
        configuration_error_ = "robot model group names must be non-empty and unique";
        break;
      }
      if (group.joint_names.empty()) {
        configuration_error_ = "robot model groups must contain joints";
        break;
      }
      for (const std::string& joint : group.joint_names) {
        if (joint.empty() || !joint_names.insert(joint).second) {
          configuration_error_ = "robot model joint names must be non-empty and unique";
          break;
        }
      }
      if (!configuration_error_.empty()) break;
    }
  }
}

PolicyManager::~PolicyManager() = default;

std::shared_ptr<const PolicyManager::ManagerSnapshot> PolicyManager::LoadSnapshot() const
{
  return std::atomic_load_explicit(&state_, std::memory_order_acquire);
}

void PolicyManager::SetError(std::string* error, const std::string& text) const
{
  if (error != nullptr) *error = text;
}

PolicyManager::RunnerSlot* PolicyManager::FindRunner(const std::string& runner_id)
{
  const auto it = runners_.find(runner_id);
  return it == runners_.end() ? nullptr : it->second.get();
}

const PolicyManager::RunnerSlot* PolicyManager::FindRunner(const std::string& runner_id) const
{
  const auto it = runners_.find(runner_id);
  return it == runners_.end() ? nullptr : it->second.get();
}

bool PolicyManager::RegisterAdaptor(std::unique_ptr<PolicyObservationAdapter> adapter,
                                    std::string* error)
{
  if (!adapter) {
    SetError(error, "observation adapter is null");
    return false;
  }
  const std::string& name = adapter->name();
  if (name.empty()) {
    SetError(error, "observation adapter name is empty");
    return false;
  }
  if (adapters_.find(name) != adapters_.end()) {
    SetError(error, "observation adapter is already registered: " + name);
    return false;
  }
  adapters_.emplace(name, std::move(adapter));
  SetError(error, std::string());
  return true;
}

bool PolicyManager::RegisterRunner(const RunnerRegistration& registration,
                                   std::unique_ptr<PolicyRunner> runner, std::string* error)
{
  if (!configuration_error_.empty()) {
    SetError(error, configuration_error_);
    return false;
  }
  if (registration.id.empty() || registration.adaptor.empty()) {
    SetError(error, "runner id and observation adapter name are required");
    return false;
  }
  if (registration.generation == std::numeric_limits<Generation>::max()) {
    SetError(error, "runner generation is exhausted");
    return false;
  }
  if (!runner) {
    SetError(error, "runner is null");
    return false;
  }
  if (runners_.find(registration.id) != runners_.end()) {
    SetError(error, "runner is already registered: " + registration.id);
    return false;
  }

  Cadence cadence;
  std::size_t observation_size = 0;
  try {
    cadence = runner->cadence();
    observation_size = runner->observation_size();
  } catch (...) {
    SetError(error, "runner threw while reporting its seam contract");
    return false;
  }
  if (!ValidCadence(cadence)) {
    SetError(error, "runner cadence is invalid: hz and minimum_ready_window_ticks are required");
    return false;
  }

  if (registration.generation >= next_generation_) {
    next_generation_ = registration.generation + 1;
  }

  auto slot = std::make_unique<RunnerSlot>();
  slot->registration = registration;
  slot->runner = std::move(runner);
  slot->cadence = cadence;
  slot->observation_size = observation_size;
  runners_.emplace(registration.id, std::move(slot));
  SetError(error, std::string());
  return true;
}

bool PolicyManager::Reengage(const std::string& runner_id, std::string* error)
{
  const std::shared_ptr<const ManagerSnapshot> current = LoadSnapshot();
  RunnerSlot* slot = FindRunner(runner_id);
  if (slot == nullptr) {
    SetError(error, "unknown runner: " + runner_id);
    return false;
  }
  if (slot->retired) {
    SetError(error, "retired runner cannot be re-engaged: " + runner_id);
    return false;
  }
  if ((current && current->owner == runner_id) || slot->state == OwnershipState::kOwning) {
    SetError(error, "an owning runner cannot be re-engaged in G0");
    return false;
  }
  if (slot->state == OwnershipState::kWarming || slot->state == OwnershipState::kReady ||
      warming_id_ == runner_id) {
    SetError(error, "a warming runner cannot be re-engaged in G0");
    return false;
  }
  if (slot->local_faulted && !slot->fault_cleanup_confirmed) {
    SetError(error, "faulted runner cleanup is not confirmed: " + runner_id);
    return false;
  }
  if (next_generation_ == std::numeric_limits<Generation>::max()) {
    SetError(error, "manager generation is exhausted");
    return false;
  }

  const Generation generation = next_generation_++;
  slot->registration.generation = generation;
  try {
    slot->runner->SetGeneration(generation);
  } catch (...) {
    SetError(error, "runner threw from SetGeneration");
    return false;
  }
  slot->fault_cleanup_confirmed = false;
  slot->state = OwnershipState::kStandby;
  slot->successor_output_rejections = 0;
  slot->owner_output_rejections = 0;
  slot->handover_commit_failures = 0;
  slot->entry_prepared = false;
  observations_.erase(runner_id);
  if (current && current->owner.empty()) {
    PublishSnapshot(std::string(), generation, nullptr, false, std::string());
  } else {
    RepublishSnapshot();
  }
  SetError(error, std::string());
  return true;
}

bool PolicyManager::Warm(const std::string& runner_id, std::string* error)
{
  const std::shared_ptr<const ManagerSnapshot> current = LoadSnapshot();
  if (!configuration_error_.empty()) {
    ++refused_warm_requests_;
    SetError(error, configuration_error_);
    return false;
  }
  if (current && current->latched) {
    ++refused_warm_requests_;
    SetError(error, "manager is latched; explicit Reengage is required");
    return false;
  }
  RunnerSlot* slot = FindRunner(runner_id);
  if (slot == nullptr) {
    ++refused_warm_requests_;
    SetError(error, "unknown runner: " + runner_id);
    return false;
  }
  if (slot->retired || slot->local_faulted || slot->state == OwnershipState::kFaulted) {
    ++refused_warm_requests_;
    SetError(error, "runner is faulted or retired: " + runner_id);
    return false;
  }
  if ((current && current->owner == runner_id) || slot->state == OwnershipState::kOwning) {
    ++refused_warm_requests_;
    SetError(error, "runner already owns command output: " + runner_id);
    return false;
  }
  if (!warming_id_.empty()) {
    ++refused_warm_requests_;
    SetError(error, "another runner is already warming: " + warming_id_);
    return false;
  }
  if (slot->state != OwnershipState::kStandby) {
    ++refused_warm_requests_;
    SetError(error, "runner is not in Standby: " + runner_id);
    return false;
  }

  std::string warm_error;
  bool warmed = false;
  try {
    warmed = slot->runner->Warm(&warm_error);
  } catch (...) {
    warm_error = "runner threw from Warm";
    warmed = false;
  }
  if (!warmed) {
    ++refused_warm_requests_;
    MarkFault(*slot, warm_error.empty() ? "runner refused Warm" : warm_error);
    SetError(error, warm_error.empty() ? "runner refused Warm" : warm_error);
    return false;
  }
  slot->successor_output_rejections = 0;
  slot->owner_output_rejections = 0;
  slot->handover_commit_failures = 0;
  slot->entry_prepared = false;
  slot->state = OwnershipState::kWarming;
  warming_id_ = runner_id;
  SetError(error, std::string());
  return true;
}

bool PolicyManager::CancelWarming(const std::string& runner_id, StandbyReason reason,
                                  std::string* error)
{
  // A preparation that must not promote.  The owner is never touched, so the predecessor keeps
  // producing commands while the cancelled successor leaves the warming slot.  Clearing the
  // warming identity is what removes the runner from every later promotion attempt in Tick();
  // ClearWarming() additionally asks the runner to leave the preparation, which is what drops an
  // already prepared action and resets its backend episode.
  const std::shared_ptr<const ManagerSnapshot> current = LoadSnapshot();
  RunnerSlot* slot = FindRunner(runner_id);
  if (slot == nullptr) {
    SetError(error, "unknown runner: " + runner_id);
    return false;
  }
  if ((current && current->owner == runner_id) || slot->state == OwnershipState::kOwning) {
    SetError(error, "an owning runner has no preparation to cancel: " + runner_id);
    return false;
  }
  if (slot->retired || slot->local_faulted || slot->state == OwnershipState::kFaulted) {
    SetError(error, "a faulted or retired runner has no preparation to cancel: " + runner_id);
    return false;
  }
  if (warming_id_ != runner_id && slot->state != OwnershipState::kWarming &&
      slot->state != OwnershipState::kReady) {
    SetError(error, "runner is not preparing: " + runner_id);
    return false;
  }
  ClearWarming(*slot, reason);
  SetError(error, std::string());
  return true;
}

bool PolicyManager::Retire(const std::string& runner_id, std::string* error)
{
  const std::shared_ptr<const ManagerSnapshot> current = LoadSnapshot();
  RunnerSlot* slot = FindRunner(runner_id);
  if (slot == nullptr) {
    SetError(error, "unknown runner: " + runner_id);
    return false;
  }
  if ((current && current->owner == runner_id) || slot->state == OwnershipState::kOwning) {
    SetError(error, "an owning runner cannot be retired in G0");
    return false;
  }
  if (slot->retired) {
    SetError(error, "runner is already retired: " + runner_id);
    return false;
  }

  if (slot->state == OwnershipState::kWarming || slot->state == OwnershipState::kReady) {
    try {
      slot->runner->EndOwnership(StandbyReason::kRetired);
    } catch (...) {
      if (warming_id_ == runner_id) warming_id_.clear();
      MarkFault(*slot, "runner threw while leaving ownership for retirement");
      SetError(error, "runner threw while leaving ownership for retirement");
      return false;
    }
  }
  if (warming_id_ == runner_id) warming_id_.clear();

  std::string retire_error;
  bool confirmed = false;
  try {
    confirmed = slot->runner->Retire(&retire_error);
  } catch (...) {
    retire_error = "runner threw from Retire";
    confirmed = false;
  }
  if (!confirmed) {
    MarkFault(*slot, retire_error.empty() ? "runner did not confirm exact cleanup" : retire_error);
    SetError(error, retire_error.empty() ? "runner did not confirm exact cleanup" : retire_error);
    return false;
  }

  slot->retired = true;
  slot->state = OwnershipState::kStandby;
  slot->entry_prepared = false;
  // Retirement is a state transition even when it does not change the current owner.  Publish
  // the complete immutable object once rather than changing any ownership field separately.
  RepublishSnapshot();
  SetError(error, std::string());
  return true;
}

bool PolicyManager::SetObservation(const std::string& runner_id, const Observation& observation,
                                    std::string* error)
{
  const RunnerSlot* slot = FindRunner(runner_id);
  if (slot == nullptr) {
    SetError(error, "unknown runner: " + runner_id);
    return false;
  }
  if (observation.tag.adaptor != slot->registration.adaptor) {
    SetError(error, "observation adapter tag mismatch");
    return false;
  }
  if (observation.tag.generation != slot->registration.generation) {
    SetError(error, "observation generation tag mismatch");
    return false;
  }
  if (!ObservationPayloadFinite(observation)) {
    SetError(error, "observation contains a non-finite value");
    return false;
  }
  observations_[runner_id] = observation;
  SetError(error, std::string());
  return true;
}

bool PolicyManager::SubmitObservation(const std::string& runner_id,
                                      const ObservationAdapterInput& input,
                                      MonotonicTimeUs captured_us, std::string* error,
                                      Observation* submitted)
{
  const RunnerSlot* slot = FindRunner(runner_id);
  if (slot == nullptr) {
    SetError(error, "unknown runner: " + runner_id);
    return false;
  }
  const auto it = adapters_.find(slot->registration.adaptor);
  if (it == adapters_.end()) {
    SetError(error, "unknown observation adapter: " + slot->registration.adaptor);
    return false;
  }
  Observation observation;
  std::string adapter_error;
  bool built = false;
  try {
    built = it->second->BuildObservation(input, captured_us, slot->registration.generation,
                                         &observation, &adapter_error);
  } catch (...) {
    adapter_error = "observation adapter threw while building an observation";
    built = false;
  }
  if (!built) {
    SetError(error, adapter_error.empty() ? "observation adapter refused observation" : adapter_error);
    return false;
  }
  if (observation.tag.adaptor != slot->registration.adaptor ||
      observation.tag.generation != slot->registration.generation ||
      observation.tag.captured_us != captured_us) {
    SetError(error, "observation adapter returned a mismatched tag");
    return false;
  }
  if (!SetObservation(runner_id, observation, error)) return false;
  if (submitted != nullptr) *submitted = std::move(observation);
  return true;
}

bool PolicyManager::SetMeasuredPositions(const std::vector<MeasuredJoint>& measured,
                                         std::string* error)
{
  std::set<std::string> seen;
  for (const MeasuredJoint& joint : measured) {
    if (joint.name.empty() || !seen.insert(joint.name).second || !Finite(joint.position)) {
      SetError(error, "measured positions contain an invalid or duplicate joint");
      return false;
    }
  }
  measured_positions_ = measured;
  SetError(error, std::string());
  return true;
}

bool PolicyManager::ValidateObservation(const RunnerSlot& slot, const Observation& observation,
                                        std::string* error) const
{
  if (observation.tag.adaptor != slot.registration.adaptor) {
    SetError(error, "observation adapter tag mismatch");
    return false;
  }
  if (observation.tag.generation != slot.registration.generation) {
    SetError(error, "observation generation tag mismatch");
    return false;
  }
  if (!ObservationPayloadFinite(observation)) {
    SetError(error, "observation contains a non-finite value");
    return false;
  }
  if (slot.observation_size != 0 && observation.values.size() != slot.observation_size) {
    SetError(error, "observation width does not match the runner contract");
    return false;
  }
  SetError(error, std::string());
  return true;
}

bool PolicyManager::EvaluateCandidate(RunnerSlot& slot, const ProduceResult& result,
                                       const PublishedCommand* fallback,
                                       CandidateEvaluation* evaluation, std::string* error)
{
  if (evaluation == nullptr) {
    SetError(error, "candidate evaluation output is null");
    return false;
  }
  *evaluation = CandidateEvaluation{};
  if (result.status != ProduceStatus::kCandidate) {
    SetError(error, result.error);
    return false;
  }
  std::string build_error;
  if (!BuildPublished(slot, result.candidate, fallback, &evaluation->published, &build_error)) {
    evaluation->error = build_error;
    SetError(error, build_error);
    return false;
  }
  evaluation->raw_action = result.candidate.raw_action;
  evaluation->valid = true;
  SetError(error, std::string());
  return true;
}

bool PolicyManager::CheckFault(RunnerSlot& slot, std::string* why)
{
  if (slot.local_faulted || slot.retired || slot.state == OwnershipState::kFaulted) {
    if (why != nullptr) *why = "runner is already faulted or retired";
    return true;
  }
  std::string fault_reason;
  bool faulted = false;
  try {
    faulted = slot.runner->IsFaulted(&fault_reason);
  } catch (...) {
    fault_reason = "runner threw from IsFaulted";
    faulted = true;
  }
  if (!faulted) return false;
  if (fault_reason.empty()) fault_reason = "runner reported a fault";
  MarkFault(slot, fault_reason);
  if (why != nullptr) *why = fault_reason;
  return true;
}

bool PolicyManager::NotifyAccepted(TickResult* result, std::string* error)
{
  try {
    if (config_.mark_action) config_.mark_action();
  } catch (...) {
    SetError(error, "safety MarkAction callback threw");
    return false;
  }
  ++accepted_action_ticks_;
  if (result != nullptr) result->command_accepted = true;
  SetError(error, std::string());
  return true;
}

void PolicyManager::NotifyOwnershipChanged(const RunnerSlot* predecessor,
                                           const RunnerSlot& successor, ::Tick tick)
{
  if (!config_.ownership_change_listener) return;
  OwnershipChangeEvent event;
  event.from_runner = predecessor == nullptr ? std::string() : predecessor->registration.id;
  event.to_runner = successor.registration.id;
  event.tick = tick;
  event.generation = successor.registration.generation;
  event.reference_family = successor.cadence.reference_family;
  // The VAE/D5 branch of SimHarnessReleaseDue waits for a genuinely accepted unique step.  A
  // source runner candidate is unique when it commits; for all other lanes the predicate must
  // receive false so release remains due on the first evaluation without an accepted-step guard.
  event.unique_step_accepted = event.reference_family;
  try {
    config_.ownership_change_listener(event);
  } catch (...) {
    // The listener owns an optional side effect.  Its failure must not roll back the already
    // committed owner snapshot or create a second ownership path.
  }
}

void PolicyManager::NotifyOwnershipEvaluation(const RunnerSlot& runner, ::Tick tick)
{
  if (!config_.ownership_change_listener || runner.cadence.reference_family) return;
  OwnershipChangeEvent event;
  event.to_runner = runner.registration.id;
  event.tick = tick;
  event.generation = runner.registration.generation;
  event.reference_family = false;
  event.unique_step_accepted = false;
  try {
    // This is the live non-reference branch: release is due on the first evaluation, even when
    // that evaluation returns no accepted command.  The listener's one-shot guard owns retries.
    config_.ownership_change_listener(event);
  } catch (...) {
    // An optional harness side effect cannot roll back manager arbitration.
  }
}

void PolicyManager::EndAsStandby(RunnerSlot& slot, StandbyReason reason)
{
  slot.entry_prepared = false;
  try {
    slot.runner->EndOwnership(reason);
  } catch (...) {
    slot.local_faulted = true;
    slot.state = OwnershipState::kFaulted;
    slot.fault_cleanup_confirmed = false;
    fault_records_.push_back({slot.registration.id, "runner threw from EndOwnership", false});
  }
}

void PolicyManager::RecordDisplacedFault(RunnerSlot& slot, const std::string& why)
{
  if (!slot.local_faulted) {
    slot.local_faulted = true;
    slot.state = OwnershipState::kFaulted;
    slot.fault_cleanup_confirmed = false;
    slot.entry_prepared = false;
    fault_records_.push_back({slot.registration.id, why, false});
  }
  // The existing successor-owned snapshot already contains the complete post-swap state.  Do
  // not publish a second ownership object for the predecessor-only fault.
}

void PolicyManager::MarkFault(RunnerSlot& slot, const std::string& why)
{
  if (slot.local_faulted) return;
  const std::shared_ptr<const ManagerSnapshot> current = LoadSnapshot();
  const bool is_owner = current && current->owner == slot.registration.id;
  const bool no_owner = !current || current->owner.empty();
  const bool must_stop = is_owner || slot.state == OwnershipState::kOwning ||
                         slot.state == OwnershipState::kWarming ||
                         slot.state == OwnershipState::kReady ||
                         warming_id_ == slot.registration.id;

  bool cleanup_confirmed = true;
  if (must_stop) {
    try {
      slot.runner->EndOwnership(StandbyReason::kFault);
    } catch (...) {
      cleanup_confirmed = false;
    }
  }

  slot.local_faulted = true;
  slot.state = OwnershipState::kFaulted;
  slot.fault_cleanup_confirmed = cleanup_confirmed;
  slot.entry_prepared = false;
  fault_records_.push_back({slot.registration.id, why, cleanup_confirmed});
  if (warming_id_ == slot.registration.id) warming_id_.clear();

  if (is_owner || no_owner) {
    // A callback or owner fault can leave a predecessor slot marked Owning after the atomic
    // snapshot has been cleared. Quarantine every such orphan before publishing the ownerless
    // latched snapshot.
    for (auto& item : runners_) {
      RunnerSlot& orphan = *item.second;
      if (&orphan == &slot || orphan.state != OwnershipState::kOwning) continue;
      bool orphan_cleanup = true;
      try {
        orphan.runner->EndOwnership(StandbyReason::kFault);
      } catch (...) {
        orphan_cleanup = false;
      }
      orphan.local_faulted = true;
      orphan.state = OwnershipState::kFaulted;
      orphan.fault_cleanup_confirmed = orphan_cleanup;
      orphan.entry_prepared = false;
      fault_records_.push_back({orphan.registration.id,
                                 "orphaned owning slot cleared by manager fault",
                                 orphan_cleanup});
    }
    const Generation generation = current ? current->generation : slot.registration.generation;
    PublishSnapshot(std::string(), generation, nullptr, true, why);
  } else {
    // A warming successor fault must not release a healthy predecessor.  It is quarantined and
    // never auto-promoted. The atomic store still republishes one complete ownership object.
    RepublishSnapshot();
  }
}

void PolicyManager::ClearWarming(RunnerSlot& slot, StandbyReason reason)
{
  if (warming_id_ == slot.registration.id) warming_id_.clear();
  if (!slot.local_faulted && !slot.retired) {
    EndAsStandby(slot, reason);
    if (!slot.local_faulted) slot.state = OwnershipState::kStandby;
  }
}

TickResult PolicyManager::Tick()
{
  return Tick(next_tick_++);
}

TickResult PolicyManager::Tick(::Tick tick)
{
  TickResult result;
  // Frame-timing seam: entry closes the caller's interval and opens the lock/snapshot interval.
  x2::frame_timing::frame().Mark(x2::frame_timing::kManagerEnter);
  std::shared_ptr<const ManagerSnapshot> snapshot = LoadSnapshot();
  if (!snapshot) {
    PublishSnapshot(std::string(), 0, nullptr, true, "manager snapshot was absent");
    result.refusal = "manager snapshot was absent";
    return result;
  }
  if (snapshot->latched) {
    result.owner = snapshot->owner;
    result.refusal = "manager is latched";
    return result;
  }

  // SetCurrentTick is a manager-tick seam, not a wall-clock seam.  A thrown owner fault releases
  // the atomic snapshot.  A thrown standby/successor is quarantined and never auto-promoted.
  for (auto& item : runners_) {
    RunnerSlot& slot = *item.second;
    if (slot.local_faulted || slot.retired) continue;
    try {
      slot.runner->SetCurrentTick(tick);
    } catch (...) {
      MarkFault(slot, "runner threw from SetCurrentTick");
    }
  }
  x2::frame_timing::frame().Mark(x2::frame_timing::kManagerSetTick);
  snapshot = LoadSnapshot();
  if (!snapshot || snapshot->latched) {
    RunnerSlot* warm = FindRunner(warming_id_);
    if (warm != nullptr) ClearWarming(*warm, StandbyReason::kFault);
    if (snapshot) result.owner = snapshot->owner;
    result.refusal = "manager faulted";
    return result;
  }

  // One tick runs the four steps declared in policy_manager.h, in that order.  Each step
  // returns whether the tick continues; a step never decides to skip a later one.
  RunnerSlot* owner_slot = nullptr;
  if (!ResolveOwnerSlot(*snapshot, &owner_slot, &result)) return result;

  if (!TrySuccessorHandover(owner_slot, tick, &result)) return result;

  x2::frame_timing::frame().Mark(x2::frame_timing::kManagerSuccessor);
  CandidateEvaluation owner_candidate;
  bool owner_candidate_valid = false;
  if (!ProduceOwnerCandidate(owner_slot, tick, &owner_candidate, &owner_candidate_valid,
                             &result)) {
    return result;
  }

  // Closes the owning-runner interval: this mark sits after the owner Produce and its candidate
  // evaluation, so the interval it ends is the owner's adaptor-plus-runner inference.
  x2::frame_timing::frame().Mark(x2::frame_timing::kManagerOwner);
  if (!NotifyWatchdog(owner_slot, owner_candidate, owner_candidate_valid, &result)) return result;

  result.owner = LoadSnapshot()->owner;
  x2::frame_timing::frame().Mark(x2::frame_timing::kManagerTail);
  return result;
}

// Tick step 1: read the owner from the immutable snapshot and the runner registry, then check
// that owner for a fault.  Returns false when the tick must stop: a snapshot/registry mismatch
// latches the manager, and an owner fault releases ownership and latches it.
bool PolicyManager::ResolveOwnerSlot(const ManagerSnapshot& snapshot, RunnerSlot** owner_slot,
                                     TickResult* result)
{
  *owner_slot = nullptr;
  RunnerSlot* resolved = nullptr;
  if (!snapshot.owner.empty()) {
    resolved = FindRunner(snapshot.owner);
    if (resolved == nullptr || resolved->state != OwnershipState::kOwning ||
        resolved->local_faulted || resolved->retired) {
      PublishSnapshot(std::string(), snapshot.generation, nullptr, true,
                      "owner registry state did not match atomic ownership snapshot");
      result->refusal = "owner registry state did not match atomic ownership snapshot";
      return false;
    }
  }
  *owner_slot = resolved;

  if (resolved != nullptr) {
    std::string owner_fault;
    if (CheckFault(*resolved, &owner_fault)) {
      RunnerSlot* warm = FindRunner(warming_id_);
      if (warm != nullptr) ClearWarming(*warm, StandbyReason::kFault);
      result->refusal = owner_fault;
      result->owner = LoadSnapshot()->owner;
      return false;
    }
  }
  return true;
}

bool PolicyManager::TrySuccessorHandover(RunnerSlot* owner_slot, ::Tick tick,
                                         TickResult* result)
{
  // G6 synchronous cycle: attempt the eligible successor FIRST.  A successful transfer commits
  // one successor command in this tick and returns before the owner is asked to produce, so an
  // owner action is never computed and then discarded.  The predecessor handover context is
  // resolved before the successor converts its first command.  An ordinary tick has no warming
  // successor and evaluates the owner exactly once, below.
  HandoverContext handover_context;
  bool handover_context_valid = true;
  RunnerSlot* successor = FindRunner(warming_id_);
  CandidateEvaluation successor_candidate;
  bool successor_candidate_valid = false;
  bool successor_attempted = false;
  if (successor != nullptr && !successor->local_faulted && !successor->retired) {
    std::string successor_fault;
    if (CheckFault(*successor, &successor_fault)) {
      successor = nullptr;
    } else {
      bool ready = false;
      try {
        ready = successor->runner->IsReady();
      } catch (...) {
        successor_fault = "runner threw from IsReady";
        MarkFault(*successor, successor_fault);
        successor = nullptr;
      }
      if (successor != nullptr && ready) {
        successor->state = OwnershipState::kReady;
        if (CheckFault(*successor, &successor_fault)) {
          successor = nullptr;
        }
      } else if (successor != nullptr) {
        // READY is a transient observation of the current plan horizon.  A later false result
        // returns the slot to Warming and keeps the warming slot occupied.
        successor->state = OwnershipState::kWarming;
      }
      if (successor != nullptr && ready) {
        if (owner_slot != nullptr) {
          // Resolve the predecessor handover context (previous-action seed, measured pose and
          // last published gains) before the successor's first command conversion.  A successor
          // whose predecessor cannot supply that context is not eligible this tick; the healthy
          // predecessor keeps owning and produces below.
          std::string context_error;
          handover_context_valid =
              CurrentHandoverContext(*owner_slot, &handover_context, &context_error);
          if (!handover_context_valid) {
            result->refusal = context_error;
            ++successor->handover_commit_failures;
            if (successor->handover_commit_failures >= config_.max_handover_attempts) {
              ClearWarming(*successor, StandbyReason::kRequested);
            }
            successor = nullptr;
          }
        }
      }
      if (successor != nullptr && ready && handover_context_valid) {
        const auto observation_it = observations_.find(successor->registration.id);
        if (observation_it != observations_.end()) {
          std::string observation_error;
          if (ValidateObservation(*successor, observation_it->second, &observation_error)) {
            // G6 entry setup, applied once per warming attempt and before the first command
            // conversion: seed the successor's previous action and entry blend and refresh the
            // observation term that carries the seed.  A thrown setup quarantines the successor
            // and leaves the healthy predecessor owning.
            if (!successor->entry_prepared) {
              try {
                successor->runner->PrepareHandover(handover_context, &observation_it->second);
                successor->entry_prepared = true;
              } catch (...) {
                MarkFault(*successor, "runner threw from PrepareHandover");
                successor = nullptr;
              }
            }
            // Apply the validated observation to the runner only through this same guard: an
            // observation the manager refused must reach neither the entry setup nor Produce().
            if (successor != nullptr) {
              ProduceResult produced;
              try {
                produced = successor->runner->Produce(observation_it->second, tick);
              } catch (...) {
                produced = ProduceResult::Fault("runner threw from Produce");
              }
              if (owner_slot == nullptr) NotifyOwnershipEvaluation(*successor, tick);
              if (CheckFault(*successor, &successor_fault)) {
                successor = nullptr;
              } else if (produced.status == ProduceStatus::kFault) {
                MarkFault(*successor, produced.error.empty() ? "successor Produce faulted" : produced.error);
                successor = nullptr;
              } else if (produced.status == ProduceStatus::kCandidate) {
                successor_attempted = true;
                std::string candidate_error;
                const PublishedCommand* fallback =
                    owner_slot != nullptr && owner_slot->has_last_published
                        ? &owner_slot->last_published
                        : nullptr;
                successor_candidate_valid = EvaluateCandidate(*successor, produced, fallback,
                                                               &successor_candidate, &candidate_error);
                if (!successor_candidate_valid) {
                  if (RejectCandidate(*successor, produced.candidate, candidate_error, result)) {
                    ++successor->successor_output_rejections;
                  } else {
                    successor = nullptr;
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  if (successor != nullptr && successor_candidate_valid) {
    std::string successor_fault;
    if (CheckFault(*successor, &successor_fault)) {
      successor = nullptr;
    }
  }

  if (successor != nullptr && successor_candidate_valid) {
    if (owner_slot != nullptr) {
      std::string handover_error;
      if (CommitHandover(*owner_slot, *successor, successor_candidate, handover_context, tick,
                         result, &handover_error)) {
        result->owner = LoadSnapshot()->owner;
        return false;
      }
      result->refusal = handover_error;
      if (!successor->local_faulted) {
        ++successor->handover_commit_failures;
        if (successor->handover_commit_failures >= config_.max_handover_attempts) {
          ClearWarming(*successor, StandbyReason::kRequested);
        }
      }
      if (latched()) {
        result->owner = LoadSnapshot()->owner;
        return false;
      }
    } else {
      if (CommitInitialOwnership(*successor, successor_candidate, tick, result)) {
        result->owner = LoadSnapshot()->owner;
        return false;
      }
      if (!successor->local_faulted) {
        ++successor->handover_commit_failures;
        if (successor->handover_commit_failures >= config_.max_handover_attempts) {
          ClearWarming(*successor, StandbyReason::kRequested);
        }
      }
      if (latched()) {
        result->owner = LoadSnapshot()->owner;
        return false;
      }
    }
  } else if (successor != nullptr && successor_attempted && !successor_candidate_valid &&
             successor->successor_output_rejections >= config_.max_handover_attempts) {
    ClearWarming(*successor, StandbyReason::kRequested);
  }
  return true;
}

// Tick step 3 (G6 cycle step 4): when the successor did not take over this tick, compute and
// validate the predecessor (owner) action in this tick.  A failed or not-ready successor
// therefore leaves a healthy predecessor running with a fresh accepted command and no invented
// action.  A successful transfer stopped the tick in TrySuccessorHandover, so the owner is
// evaluated only once.
bool PolicyManager::ProduceOwnerCandidate(RunnerSlot* owner_slot, ::Tick tick,
                                          CandidateEvaluation* candidate, bool* candidate_valid,
                                          TickResult* result)
{
  *candidate = CandidateEvaluation{};
  *candidate_valid = false;
  if (owner_slot != nullptr) {
    const auto observation_it = observations_.find(owner_slot->registration.id);
    if (observation_it != observations_.end()) {
      std::string observation_error;
      if (ValidateObservation(*owner_slot, observation_it->second, &observation_error)) {
        ProduceResult produced;
        try {
          produced = owner_slot->runner->Produce(observation_it->second, tick);
        } catch (...) {
          produced = ProduceResult::Fault("runner threw from Produce");
        }
        NotifyOwnershipEvaluation(*owner_slot, tick);
        if (produced.status == ProduceStatus::kFault) {
          MarkFault(*owner_slot, produced.error.empty() ? "owner Produce faulted" : produced.error);
          result->refusal = produced.error.empty() ? "owner Produce faulted" : produced.error;
          RunnerSlot* warm = FindRunner(warming_id_);
          if (warm != nullptr) ClearWarming(*warm, StandbyReason::kFault);
          result->owner = LoadSnapshot()->owner;
          return false;
        }
        if (produced.status == ProduceStatus::kCandidate) {
          std::string candidate_error;
          *candidate_valid = EvaluateCandidate(
              *owner_slot, produced, owner_slot->has_last_published ? &owner_slot->last_published : nullptr,
              candidate, &candidate_error);
          if (!*candidate_valid) {
            RejectCandidate(*owner_slot, produced.candidate, candidate_error, result);
            if (!owner_slot->local_faulted) MarkFault(*owner_slot, candidate_error);
            RunnerSlot* warm = FindRunner(warming_id_);
            if (warm != nullptr) ClearWarming(*warm, StandbyReason::kFault);
            result->owner = LoadSnapshot()->owner;
            return false;
          }
        }
      }
    }
  }
  return true;
}

// Tick step 4: the accepted owner command is the only command that reaches the watchdog.  The
// runner Acknowledge(true) call and the mark_action call are one step, and the acknowledge
// always comes first: NotifyAccepted fires mark_action only after the runner confirmed.
bool PolicyManager::NotifyWatchdog(RunnerSlot* owner_slot, const CandidateEvaluation& candidate,
                                   bool candidate_valid, TickResult* result)
{
  if (owner_slot != nullptr && candidate_valid) {
    if (!AcceptOwnerCandidate(*owner_slot, candidate, result)) {
      RunnerSlot* warm = FindRunner(warming_id_);
      if (warm != nullptr) ClearWarming(*warm, StandbyReason::kFault);
      if (latched()) {
        result->owner = LoadSnapshot()->owner;
        return false;
      }
    }
  }
  return true;
}

bool PolicyManager::ReadPublishable(PublishedCommand* command) const
{
  if (command == nullptr) return false;
  const std::shared_ptr<const ManagerSnapshot> snapshot = LoadSnapshot();
  if (!snapshot || snapshot->latched || !snapshot->has_command) return false;
  *command = snapshot->command;
  return true;
}

std::string PolicyManager::owner() const
{
  const std::shared_ptr<const ManagerSnapshot> snapshot = LoadSnapshot();
  return snapshot ? snapshot->owner : std::string();
}

Generation PolicyManager::generation() const
{
  const std::shared_ptr<const ManagerSnapshot> snapshot = LoadSnapshot();
  return snapshot ? snapshot->generation : 0;
}

bool PolicyManager::latched() const
{
  const std::shared_ptr<const ManagerSnapshot> snapshot = LoadSnapshot();
  return snapshot != nullptr && snapshot->latched;
}

OwnershipState PolicyManager::state(const std::string& runner_id) const
{
  const RunnerSlot* slot = FindRunner(runner_id);
  return slot == nullptr ? OwnershipState::kUnknown : slot->state;
}

bool PolicyManager::runner_faulted(const std::string& runner_id) const
{
  const RunnerSlot* slot = FindRunner(runner_id);
  return slot != nullptr && (slot->local_faulted || slot->state == OwnershipState::kFaulted);
}

std::size_t PolicyManager::successor_output_rejections(const std::string& runner_id) const
{
  const RunnerSlot* slot = FindRunner(runner_id);
  return slot == nullptr ? 0 : slot->successor_output_rejections;
}

std::size_t PolicyManager::owner_output_rejections(const std::string& runner_id) const
{
  const RunnerSlot* slot = FindRunner(runner_id);
  return slot == nullptr ? 0 : slot->owner_output_rejections;
}

std::size_t PolicyManager::handover_commit_failures(const std::string& runner_id) const
{
  const RunnerSlot* slot = FindRunner(runner_id);
  return slot == nullptr ? 0 : slot->handover_commit_failures;
}
