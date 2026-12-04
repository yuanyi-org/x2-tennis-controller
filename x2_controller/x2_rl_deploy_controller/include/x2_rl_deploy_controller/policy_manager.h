#pragma once

// ROS-free ownership manager for PolicyRunner instances.  The manager is driven by one owner
// thread; the 500 Hz publisher reads only the atomic ownership/command/generation snapshot.
// The G0 protocol has two critical rules.  The acceptance callback fires only for a genuinely
// new command and never for a republish.  A fault releases ownership and the command atomically
// and latches the manager; a warming successor is never auto-promoted.

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/policy_observation_adapter.h"
#include "x2_rl_deploy_controller/policy_runner.h"

struct RunnerRegistration
{
  std::string id;
  std::string adaptor;
  Generation generation{1};
};

/// Emitted after the manager commits one accepted owner candidate.  The event is the seam for
/// ownership-scoped side effects, such as the simulation harness release.  `unique_step_accepted`
/// is true only for a reference-family successor; non-reference lanes intentionally report false
/// because their release predicate fires on the first evaluation without an accepted-step guard.
struct OwnershipChangeEvent
{
  std::string from_runner;
  std::string to_runner;
  Tick tick{0};
  Generation generation{0};
  bool reference_family{false};
  bool unique_step_accepted{false};
};

struct PolicyManagerConfig
{
  using MarkAction = std::function<void()>;
  using OwnershipChangeListener = std::function<void(const OwnershipChangeEvent&)>;

  RobotModel robot_model;
  double manager_hz{50.0};
  std::size_t max_handover_attempts{3};

  // The manager declares this safety seam but does not own the watchdog.  The callback fires
  // only for a genuinely new accepted command.  A republish never calls it.
  MarkAction mark_action;

  // Called once after an accepted candidate commits a new owner snapshot.  The callback is a
  // listener, not an ownership authority: it cannot alter the committed owner or command.
  OwnershipChangeListener ownership_change_listener;
};

enum class OwnershipState
{
  kUnknown,
  kStandby,
  kWarming,
  kReady,
  kOwning,
  kFaulted,
};

struct OwnershipIntervalRecord
{
  std::string from_runner;
  std::string to_runner;
  Tick tick{0};
  MonotonicTimeUs timestamp_us{0};  // evidence field; the time-free G0 manager leaves zero
  std::string reason;
};

struct FaultRecord
{
  std::string runner;
  std::string reason;
  bool cleanup_confirmed{false};
};

struct TickResult
{
  bool command_accepted{false};
  bool ownership_transferred{false};
  std::string refusal;
  std::string owner;
};

class PolicyManager
{
 public:
  explicit PolicyManager(PolicyManagerConfig config = {});
  ~PolicyManager();

  PolicyManager(const PolicyManager&) = delete;
  PolicyManager& operator=(const PolicyManager&) = delete;

  bool RegisterAdaptor(std::unique_ptr<PolicyObservationAdapter> adapter,
                       std::string* error = nullptr);
  bool RegisterRunner(const RunnerRegistration& registration, std::unique_ptr<PolicyRunner> runner,
                     std::string* error = nullptr);

  /// Update the engagement epoch.  Old observations and candidate generations are refused after
  /// this call.  The operator must explicitly Warm() the runner again.
  bool Reengage(const std::string& runner_id, std::string* error = nullptr);

  /// Admit one runner to WARMING.  Only one runner can be warming at a time.
  bool Warm(const std::string& runner_id, std::string* error = nullptr);

  /// Cancel a PREPARATION in fact: clear the warming successor, ask its runner to leave the
  /// preparation (which drops any prepared action and asks its backend for a standby), and remove
  /// it from every later promotion attempt.  The current owner is untouched, so a standing
  /// predecessor keeps command output and a cancelled preparation needs a fresh explicit
  /// Reengage()+Warm() before it can promote.  Refused for the owner, for a faulted runner, and
  /// when the runner is not preparing; the reason names which.
  bool CancelWarming(const std::string& runner_id, StandbyReason reason,
                     std::string* error = nullptr);

  /// Retire a non-owner runner after exact cleanup.  A false runner response faults that runner
  /// and removes it from all future ownership attempts; it never transfers ownership.
  bool Retire(const std::string& runner_id, std::string* error = nullptr);

  /// Store a tagged observation for one runner and its current epoch.  The manager keeps one
  /// latest observation per runner, not one per adapter.
  bool SetObservation(const std::string& runner_id, const Observation& observation,
                      std::string* error = nullptr);

  /// Build and store an observation through the registered adapter seam for one runner.  The
  /// manager supplies that runner's current generation to the adapter.
  /// When requested, return the exact accepted tagged observation for a preparation cache.
  bool SubmitObservation(const std::string& runner_id, const ObservationAdapterInput& input,
                         MonotonicTimeUs captured_us, std::string* error = nullptr,
                         Observation* submitted = nullptr);

  /// Supply measured positions used in a handover.  If not supplied, the manager uses the
  /// owning runner's latest complete observation joint positions.
  bool SetMeasuredPositions(const std::vector<MeasuredJoint>& measured,
                            std::string* error = nullptr);

  /// Advance one manager tick.  This overload is convenient for a manually driven test.
  TickResult Tick();
  TickResult Tick(::Tick tick);

  /// Lock-free atomic snapshot read for the 500 Hz publisher.  False means there is no command.
  /// There is no clock or freshness test here.  The action watchdog is the single timing authority.
  bool ReadPublishable(PublishedCommand* command) const;

  /// These values are loaded from the same immutable object as ReadPublishable.  The publisher
  /// can never observe a command from one owner while this method reports another owner.
  std::string owner() const;
  Generation generation() const;
  bool latched() const;

  OwnershipState state(const std::string& runner_id) const;
  bool runner_faulted(const std::string& runner_id) const;
  const std::string& warming_runner() const { return warming_id_; }
  std::size_t successor_output_rejections(const std::string& runner_id) const;
  std::size_t owner_output_rejections(const std::string& runner_id) const;
  std::size_t handover_commit_failures(const std::string& runner_id) const;
  std::size_t accepted_action_ticks() const { return accepted_action_ticks_; }
  std::size_t refused_warm_requests() const { return refused_warm_requests_; }
  const std::vector<OwnershipIntervalRecord>& ownership_intervals() const
  {
    return ownership_intervals_;
  }
  const std::vector<FaultRecord>& fault_records() const { return fault_records_; }
  const std::string& configuration_error() const { return configuration_error_; }

 private:
  // The manager is defined by two translation units: src/policy_manager.cc owns registration,
  // ownership requests, the fault record and Tick, and src/policy_manager_handover.cc owns the
  // handover and publication machinery.  The three private types below are defined here because
  // both files must see the same state layout.
  struct ManagerSnapshot
  {
    std::string owner;
    Generation generation{0};
    bool has_command{false};
    bool latched{false};
    std::string fault_reason;
    PublishedCommand command;
  };

  struct RunnerSlot
  {
    RunnerRegistration registration;
    std::unique_ptr<PolicyRunner> runner;
    Cadence cadence;
    std::size_t observation_size{0};
    OwnershipState state{OwnershipState::kStandby};
    bool local_faulted{false};
    bool retired{false};
    std::size_t successor_output_rejections{0};
    std::size_t owner_output_rejections{0};
    std::size_t handover_commit_failures{0};
    bool fault_cleanup_confirmed{false};

    // True once the runner's handover entry setup (previous-action seed, entry blend and the
    // observation refresh that carries the seed) has been applied for this warming attempt.  The
    // manager applies PrepareHandover exactly once, before the successor's first command
    // conversion, so a retried handover never re-enters or re-seeds a running successor.
    bool entry_prepared{false};

    bool has_last_published{false};
    PublishedCommand last_published;
    bool has_last_accepted_raw_action{false};
    std::vector<double> last_accepted_raw_action;
  };

  struct CandidateEvaluation
  {
    bool valid{false};
    PublishedCommand published;
    std::vector<double> raw_action;
    std::string error;
  };

  // One Tick is these four steps in this order, after the snapshot read and the latch return:
  //   1 ResolveOwnerSlot        snapshot/registry consistency, then the owner fault check;
  //   2 TrySuccessorHandover    readiness, the predecessor handover context, one PrepareHandover,
  //                             the successor Produce, and the handover commit;
  //   3 ProduceOwnerCandidate   the owner Produce and its candidate evaluation;
  //   4 NotifyWatchdog          Acknowledge(true) for the accepted owner candidate, publish the
  //                             accepted command, then mark_action for the safety watchdog.
  // The order is a safety property.  A ready successor is asked first, so a successful transfer
  // commits one successor command and the owner never computes an action that is then discarded.
  // A step stops the tick only by returning false, and only Tick sequences the steps: a step
  // never calls another step and never reorders them.
  bool ResolveOwnerSlot(const ManagerSnapshot& snapshot, RunnerSlot** owner_slot,
                        TickResult* result);
  bool TrySuccessorHandover(RunnerSlot* owner_slot, ::Tick tick, TickResult* result);
  bool ProduceOwnerCandidate(RunnerSlot* owner_slot, ::Tick tick, CandidateEvaluation* candidate,
                             bool* candidate_valid, TickResult* result);
  bool NotifyWatchdog(RunnerSlot* owner_slot, const CandidateEvaluation& candidate,
                      bool candidate_valid, TickResult* result);

  std::shared_ptr<const ManagerSnapshot> LoadSnapshot() const;
  void PublishSnapshot(const std::string& owner, Generation generation,
                       const PublishedCommand* command, bool latched,
                       const std::string& fault_reason);
  void RepublishSnapshot();

  RunnerSlot* FindRunner(const std::string& runner_id);
  const RunnerSlot* FindRunner(const std::string& runner_id) const;

  bool ValidateObservation(const RunnerSlot& slot, const Observation& observation,
                           std::string* error) const;
  bool BuildPublished(const RunnerSlot& slot, const CommandCandidate& candidate,
                      const PublishedCommand* fallback, PublishedCommand* published,
                      std::string* error) const;
  bool EvaluateCandidate(RunnerSlot& slot, const ProduceResult& result,
                         const PublishedCommand* fallback, CandidateEvaluation* evaluation,
                         std::string* error);

  bool CheckFault(RunnerSlot& slot, std::string* why);
  bool CommitInitialOwnership(RunnerSlot& successor, const CandidateEvaluation& candidate,
                              ::Tick tick, TickResult* result);
  bool CommitHandover(RunnerSlot& predecessor, RunnerSlot& successor,
                      const CandidateEvaluation& candidate, const HandoverContext& context,
                      ::Tick tick, TickResult* result, std::string* error);
  bool AcceptOwnerCandidate(RunnerSlot& owner, const CandidateEvaluation& candidate,
                            TickResult* result);
  bool RejectCandidate(RunnerSlot& slot, const CommandCandidate& candidate,
                       const std::string& reason, TickResult* result);

  void MarkFault(RunnerSlot& slot, const std::string& why);
  void RecordDisplacedFault(RunnerSlot& slot, const std::string& why);
  void EndAsStandby(RunnerSlot& slot, StandbyReason reason);
  void ClearWarming(RunnerSlot& slot, StandbyReason reason);
  bool CurrentHandoverContext(const RunnerSlot& predecessor, HandoverContext* context,
                              std::string* error) const;
  bool NotifyAccepted(TickResult* result, std::string* error);
  void NotifyOwnershipChanged(const RunnerSlot* predecessor, const RunnerSlot& successor,
                              ::Tick tick);
  void NotifyOwnershipEvaluation(const RunnerSlot& runner, ::Tick tick);
  void SetError(std::string* error, const std::string& text) const;

  PolicyManagerConfig config_;
  ::Tick next_tick_{1};
  Generation next_generation_{1};
  std::string configuration_error_;

  std::map<std::string, std::unique_ptr<PolicyObservationAdapter>> adapters_;
  std::map<std::string, std::unique_ptr<RunnerSlot>> runners_;
  std::map<std::string, Observation> observations_;  // keyed by runner id and checked by epoch
  std::vector<MeasuredJoint> measured_positions_;

  std::string warming_id_;
  std::vector<OwnershipIntervalRecord> ownership_intervals_;
  std::vector<FaultRecord> fault_records_;
  std::size_t accepted_action_ticks_{0};
  std::size_t refused_warm_requests_{0};

  // Ownership, command, generation and manager latch are one immutable state object.  Every
  // ownership, fault, and retirement transition publishes this object with one atomic store.
  std::shared_ptr<const ManagerSnapshot> state_;
};
