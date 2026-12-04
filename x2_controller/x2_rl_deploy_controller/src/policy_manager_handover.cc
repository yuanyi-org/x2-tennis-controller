// Handover and publication machinery of PolicyManager.  The class is defined by two
// translation units: src/policy_manager.cc owns registration, ownership requests, the fault
// record and Tick with its four steps, and this file owns the predecessor-to-successor handover
// commit, the initial-ownership commit, candidate acceptance and rejection, the build of one
// published command, and the one immutable snapshot store that ReadPublishable() reads.
//
// The bodies below are the ones src/policy_manager.cc had; this file only moved them.
#include "x2_rl_deploy_controller/policy_manager.h"

#include <atomic>
#include <map>
#include <set>
#include <utility>

#include "x2_rl_deploy_controller/detail/numeric_checks.h"

namespace
{

using x2::detail::Finite;


bool JointCommandFinite(const JointCommand& joint)
{
  return Finite(joint.position) && Finite(joint.stiffness) && Finite(joint.damping) &&
         Finite(joint.velocity) && Finite(joint.effort);
}

}  // namespace

void PolicyManager::PublishSnapshot(const std::string& owner, Generation generation,
                                    const PublishedCommand* command, bool latched,
                                    const std::string& fault_reason)
{
  auto next = std::make_shared<ManagerSnapshot>();
  next->owner = owner;
  next->generation = generation;
  next->latched = latched;
  next->fault_reason = fault_reason;
  if (command != nullptr) {
    next->has_command = true;
    next->command = *command;
  }
  std::shared_ptr<const ManagerSnapshot> immutable = std::move(next);
  std::atomic_store_explicit(&state_, std::move(immutable), std::memory_order_release);
}

void PolicyManager::RepublishSnapshot()
{
  const std::shared_ptr<const ManagerSnapshot> current = LoadSnapshot();
  if (!current) {
    PublishSnapshot(std::string(), 0, nullptr, true, "manager snapshot was absent");
    return;
  }
  PublishSnapshot(current->owner, current->generation,
                  current->has_command ? &current->command : nullptr,
                  current->latched, current->fault_reason);
}

bool PolicyManager::BuildPublished(const RunnerSlot& slot, const CommandCandidate& candidate,
                                   const PublishedCommand* fallback,
                                   PublishedCommand* published, std::string* error) const
{
  if (published == nullptr) {
    SetError(error, "published command output is null");
    return false;
  }
  if (candidate.tag.runner != slot.registration.id) {
    SetError(error, "candidate runner tag mismatch");
    return false;
  }
  if (candidate.tag.generation != slot.registration.generation) {
    SetError(error, "candidate generation tag mismatch");
    return false;
  }
  if (!Finite(candidate.raw_action)) {
    SetError(error, "candidate raw action contains a non-finite value");
    return false;
  }

  std::set<std::string> model_joints;
  for (const RobotJointGroup& group : config_.robot_model.groups) {
    model_joints.insert(group.joint_names.begin(), group.joint_names.end());
  }

  std::map<std::string, JointCommand> candidate_by_name;
  for (const JointCommand& joint : candidate.joints) {
    if (model_joints.find(joint.name) == model_joints.end()) {
      SetError(error, "candidate contains unknown robot-model joint: " + joint.name);
      return false;
    }
    if (!JointCommandFinite(joint)) {
      SetError(error, "candidate contains a non-finite joint command");
      return false;
    }
    if (!candidate_by_name.emplace(joint.name, joint).second) {
      SetError(error, "candidate contains a duplicate joint: " + joint.name);
      return false;
    }
  }

  std::map<std::string, JointCommand> fallback_by_name;
  if (fallback != nullptr) {
    for (const JointCommand& joint : fallback->joints) {
      fallback_by_name.emplace(joint.name, joint);
    }
  }

  PublishedCommand built;
  built.tag = candidate.tag;
  for (const RobotJointGroup& model_group : config_.robot_model.groups) {
    DispatchGroup group;
    group.name = model_group.name;
    for (const std::string& name : model_group.joint_names) {
      const auto candidate_it = candidate_by_name.find(name);
      if (candidate_it != candidate_by_name.end()) {
        group.joints.push_back(candidate_it->second);
      } else {
        const auto fallback_it = fallback_by_name.find(name);
        if (fallback_it == fallback_by_name.end() || !JointCommandFinite(fallback_it->second)) {
          SetError(error, "candidate omits joint without a last published value: " + name);
          return false;
        }
        group.joints.push_back(fallback_it->second);
      }
      built.joints.push_back(group.joints.back());
    }
    built.groups.push_back(std::move(group));
  }
  if (built.joints.size() != model_joints.size()) {
    SetError(error, "output path did not build the full robot-model joint set");
    return false;
  }
  *published = std::move(built);
  SetError(error, std::string());
  return true;
}

bool PolicyManager::CurrentHandoverContext(const RunnerSlot& predecessor,
                                           HandoverContext* context, std::string* error) const
{
  if (context == nullptr) {
    SetError(error, "handover context output is null");
    return false;
  }
  if (!predecessor.has_last_published || !predecessor.has_last_accepted_raw_action) {
    SetError(error, "predecessor has no accepted command context");
    return false;
  }

  std::vector<MeasuredJoint> measured = measured_positions_;
  if (measured.empty()) {
    const auto observation_it = observations_.find(predecessor.registration.id);
    if (observation_it == observations_.end()) {
      SetError(error, "handover has no current measured observation");
      return false;
    }
    std::string observation_error;
    if (!ValidateObservation(predecessor, observation_it->second, &observation_error)) {
      SetError(error, "handover measured observation refused: " + observation_error);
      return false;
    }
    std::set<std::string> seen;
    for (const JointObservation& joint : observation_it->second.joints) {
      if (seen.insert(joint.name).second && Finite(joint.position)) {
        measured.push_back(MeasuredJoint{joint.name, joint.position});
      }
    }
  }

  std::map<std::string, double> measured_by_name;
  for (const MeasuredJoint& joint : measured) {
    if (joint.name.empty() || !Finite(joint.position) ||
        !measured_by_name.emplace(joint.name, joint.position).second) {
      SetError(error, "handover measured positions are invalid");
      return false;
    }
  }

  HandoverContext built;
  for (const RobotJointGroup& group : config_.robot_model.groups) {
    for (const std::string& name : group.joint_names) {
      const auto it = measured_by_name.find(name);
      if (it == measured_by_name.end()) {
        SetError(error, "handover lacks measured position for joint: " + name);
        return false;
      }
      built.measured_positions.push_back(MeasuredJoint{name, it->second});
    }
  }
  if (measured_by_name.size() != built.measured_positions.size()) {
    SetError(error, "handover measured positions contain an unknown joint");
    return false;
  }
  built.predecessor_last_published = predecessor.last_published.joints;
  built.predecessor_last_accepted_raw_action = predecessor.last_accepted_raw_action;
  *context = std::move(built);
  SetError(error, std::string());
  return true;
}

bool PolicyManager::RejectCandidate(RunnerSlot& slot, const CommandCandidate& candidate,
                                     const std::string& reason, TickResult* result)
{
  std::string acknowledge_error;
  bool acknowledged = false;
  try {
    acknowledged = slot.runner->Acknowledge(candidate.tag, false, &acknowledge_error);
  } catch (...) {
    acknowledge_error = "runner threw while acknowledging a rejected candidate";
    acknowledged = false;
  }
  if (result != nullptr) {
    result->refusal = reason;
    if (!acknowledge_error.empty()) result->refusal += ": " + acknowledge_error;
  }
  if (!acknowledged) {
    MarkFault(slot, acknowledge_error.empty() ? "runner refused candidate rejection" : acknowledge_error);
    return false;
  }
  return true;
}

bool PolicyManager::AcceptOwnerCandidate(RunnerSlot& owner,
                                         const CandidateEvaluation& candidate,
                                         TickResult* result)
{
  std::string acknowledge_error;
  bool acknowledged = false;
  try {
    acknowledged = owner.runner->Acknowledge(candidate.published.tag, true, &acknowledge_error);
  } catch (...) {
    acknowledge_error = "runner threw from Acknowledge";
    acknowledged = false;
  }
  if (!acknowledged) {
    ++owner.owner_output_rejections;
    MarkFault(owner, acknowledge_error.empty() ? "runner refused accepted command" : acknowledge_error);
    if (result != nullptr) result->refusal = acknowledge_error;
    return false;
  }

  std::string fault_reason;
  if (CheckFault(owner, &fault_reason)) {
    ++owner.owner_output_rejections;
    if (result != nullptr) result->refusal = fault_reason;
    return false;
  }

  owner.last_published = candidate.published;
  owner.has_last_published = true;
  owner.last_accepted_raw_action = candidate.raw_action;
  owner.has_last_accepted_raw_action = true;
  PublishSnapshot(owner.registration.id, candidate.published.tag.generation,
                  &candidate.published, false, std::string());

  std::string notify_error;
  if (!NotifyAccepted(result, &notify_error)) {
    MarkFault(owner, notify_error);
    if (result != nullptr) result->refusal = notify_error;
    return false;
  }
  return true;
}

bool PolicyManager::CommitInitialOwnership(RunnerSlot& successor,
                                           const CandidateEvaluation& candidate, ::Tick tick,
                                           TickResult* result)
{
  std::string acknowledge_error;
  bool acknowledged = false;
  try {
    acknowledged = successor.runner->Acknowledge(candidate.published.tag, true, &acknowledge_error);
  } catch (...) {
    acknowledge_error = "runner threw from Acknowledge";
    acknowledged = false;
  }
  if (!acknowledged) {
    ++successor.handover_commit_failures;
    MarkFault(successor, acknowledge_error.empty() ? "runner refused accepted command" : acknowledge_error);
    if (result != nullptr) result->refusal = acknowledge_error;
    return false;
  }

  std::string post_ack_fault;
  if (CheckFault(successor, &post_ack_fault)) {
    ++successor.handover_commit_failures;
    if (result != nullptr) result->refusal = post_ack_fault;
    return false;
  }

  try {
    // The initial context is deliberately empty.  BeginOwnership must not erase the accepted
    // previous action that Acknowledge(true) stored above, and it must not re-seed a pipeline
    // from absent measured positions; the empty context keeps both intact.
    successor.runner->BeginOwnership(HandoverContext{});
  } catch (...) {
    ++successor.handover_commit_failures;
    MarkFault(successor, "runner threw from BeginOwnership");
    if (result != nullptr) result->refusal = "runner threw from BeginOwnership";
    return false;
  }

  std::string post_begin_fault;
  if (CheckFault(successor, &post_begin_fault)) {
    ++successor.handover_commit_failures;
    if (result != nullptr) result->refusal = post_begin_fault;
    return false;
  }

  successor.state = OwnershipState::kOwning;
  if (warming_id_ == successor.registration.id) warming_id_.clear();
  successor.last_published = candidate.published;
  successor.has_last_published = true;
  successor.last_accepted_raw_action = candidate.raw_action;
  successor.has_last_accepted_raw_action = true;
  std::string pre_store_fault;
  if (CheckFault(successor, &pre_store_fault)) {
    ++successor.handover_commit_failures;
    if (result != nullptr) result->refusal = pre_store_fault;
    return false;
  }
  PublishSnapshot(successor.registration.id, candidate.published.tag.generation,
                  &candidate.published, false, std::string());

  std::string notify_error;
  if (!NotifyAccepted(result, &notify_error)) {
    MarkFault(successor, notify_error);
    if (result != nullptr) result->refusal = notify_error;
    return false;
  }
  NotifyOwnershipChanged(nullptr, successor, tick);
  return true;
}

bool PolicyManager::CommitHandover(RunnerSlot& predecessor, RunnerSlot& successor,
                                   const CandidateEvaluation& candidate,
                                   const HandoverContext& context, ::Tick tick,
                                   TickResult* result, std::string* error)
{
  std::string fault_reason;
  if (CheckFault(successor, &fault_reason)) {
    SetError(error, fault_reason);
    return false;
  }

  std::string acknowledge_error;
  bool acknowledged = false;
  try {
    acknowledged = successor.runner->Acknowledge(candidate.published.tag, true, &acknowledge_error);
  } catch (...) {
    acknowledge_error = "runner threw from Acknowledge";
    acknowledged = false;
  }
  if (!acknowledged) {
    ++successor.handover_commit_failures;
    MarkFault(successor, acknowledge_error.empty() ? "runner refused accepted command" : acknowledge_error);
    SetError(error, acknowledge_error);
    return false;
  }

  std::string post_ack_fault;
  if (CheckFault(successor, &post_ack_fault)) {
    ++successor.handover_commit_failures;
    SetError(error, post_ack_fault);
    return false;
  }

  try {
    successor.runner->BeginOwnership(context);
  } catch (...) {
    ++successor.handover_commit_failures;
    MarkFault(successor, "runner threw from BeginOwnership");
    SetError(error, "runner threw from BeginOwnership");
    return false;
  }

  std::string post_begin_fault;
  if (CheckFault(successor, &post_begin_fault)) {
    ++successor.handover_commit_failures;
    SetError(error, post_begin_fault);
    return false;
  }

  // This is the ownership commit.  The command, owner, generation and latch are one immutable
  // object.  Predecessor cleanup is strictly after this single atomic store.
  successor.state = OwnershipState::kOwning;
  if (warming_id_ == successor.registration.id) warming_id_.clear();
  successor.last_published = candidate.published;
  successor.has_last_published = true;
  successor.last_accepted_raw_action = candidate.raw_action;
  successor.has_last_accepted_raw_action = true;
  std::string pre_store_fault;
  if (CheckFault(successor, &pre_store_fault)) {
    ++successor.handover_commit_failures;
    SetError(error, pre_store_fault);
    return false;
  }
  PublishSnapshot(successor.registration.id, candidate.published.tag.generation,
                  &candidate.published, false, std::string());

  OwnershipIntervalRecord record;
  record.from_runner = predecessor.registration.id;
  record.to_runner = successor.registration.id;
  record.tick = tick;
  record.reason = "successor candidate passed the full output path";

  std::string notify_error;
  if (!NotifyAccepted(result, &notify_error)) {
    MarkFault(successor, notify_error);
    SetError(error, notify_error);
    return false;
  }

  if (result != nullptr) result->ownership_transferred = true;
  ownership_intervals_.push_back(std::move(record));
  NotifyOwnershipChanged(&predecessor, successor, tick);

  try {
    predecessor.runner->EndOwnership(StandbyReason::kStandby);
    predecessor.state = OwnershipState::kStandby;
  } catch (...) {
    // The successor already owns the atomic snapshot.  Keep it as owner, fault only the
    // predecessor, and do not emit another acceptance signal or clear the successor command.
    RecordDisplacedFault(predecessor, "predecessor EndOwnership failed after swap");
    if (result != nullptr) result->refusal = "predecessor EndOwnership failed after swap";
    SetError(error, "predecessor EndOwnership failed after swap");
    return true;
  }

  SetError(error, std::string());
  return true;
}
