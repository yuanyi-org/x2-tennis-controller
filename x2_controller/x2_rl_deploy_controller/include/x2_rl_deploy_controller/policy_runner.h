#pragma once

// ROS-free, model-free seams for the controller runner ownership protocol.
//
// This header deliberately contains value types only.  It does not include a transport,
// inference runtime, robot message type, or model library.  A runner owns its own preparation
// and inference resources.  The manager owns arbitration and one immutable ownership snapshot.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using MonotonicTimeUs = std::int64_t;
using Generation = std::uint64_t;
using Tick = std::uint64_t;
using SegmentId = std::string;
using SampleId = std::uint64_t;
using SourceFrame = std::int64_t;
using PlanId = std::uint64_t;
using StepId = std::uint64_t;

/// A named joint sample in an observation or command.
struct JointObservation
{
  std::string name;
  double position{0.0};
  double velocity{0.0};
};

/// A named inertial sample.  The vectors use the sensor's declared frame.
struct ImuObservation
{
  std::string name;
  std::array<double, 3> angular_velocity{};
  std::array<double, 3> projected_gravity{};
};

/// An observation identity is part of the data.  An implementation must not replace it with
/// the manager's current identity.  `frame == -1` means that the source supplied no frame tag.
struct ObservationTag
{
  std::string adaptor;       // adaptor that produced the observation
  MonotonicTimeUs captured_us{0};
  Generation generation{0};  // epoch, bumped on reset or re-engage
  SegmentId segment{};       // optional captured-segment identity
  SampleId sample_id{0};     // optional sample identity
  SourceFrame frame{-1};     // -1 when absent
};

/// Named sensor payload plus an optional flat payload for adapters with a fixed width.
struct Observation
{
  ObservationTag tag;
  std::vector<JointObservation> joints;
  std::vector<ImuObservation> imus;
  std::vector<double> values;
};

/// The command representation accepted by the output path.  Vector fields carry the values the
/// live publisher emits for each named joint.  G0 does not interpret their vector element order.
struct JointCommand
{
  std::string name;
  double position{0.0};
  double stiffness{0.0};
  double damping{0.0};
  std::vector<double> velocity;
  std::vector<double> effort;
};

struct CommandTag
{
  std::string runner;
  MonotonicTimeUs created_us{0};  // provenance and diagnostics only; never a manager time test
  Generation generation{0};
  PlanId plan_id{0};
  StepId step_id{0};
};

/// A runner's output before the manager builds the grouped robot-model target.
struct CommandCandidate
{
  CommandTag tag;
  std::vector<JointCommand> joints;
  std::vector<double> raw_action;  // exact accepted action, when the runner has one
};

struct DispatchGroup
{
  std::string name;
  std::vector<JointCommand> joints;
};

/// The immutable command snapshot read by the 500 Hz publisher.  The manager composes the full
/// robot-model joint set in dispatch order.  A runner may omit a known joint; the manager fills
/// that joint from the runner's last published value.  Unknown joint names are refused.  G0
/// never invents a value when no prior value exists.
struct PublishedCommand
{
  CommandTag tag;
  std::vector<JointCommand> joints;
  std::vector<DispatchGroup> groups;
};

struct MeasuredJoint
{
  std::string name;
  double position{0.0};
};

/// Context passed to the successor before ownership changes.  Empty raw-action data is a real
/// absence, not permission to synthesize a zero action; the manager refuses a transfer when a
/// predecessor has no accepted command and therefore cannot provide this context.
struct HandoverContext
{
  std::vector<MeasuredJoint> measured_positions;
  std::vector<JointCommand> predecessor_last_published;
  std::vector<double> predecessor_last_accepted_raw_action;
  MonotonicTimeUs swap_timestamp_us{0};  // provenance slot; the time-free G0 manager leaves zero
};

/// Robot dispatch order.  Group names and joint names must be unique in one model.
struct RobotJointGroup
{
  std::string name;
  std::vector<std::string> joint_names;
};

struct RobotModel
{
  std::vector<RobotJointGroup> groups;
};

/// `minimum_ready_window_ticks` is W in the readiness contract.  A reference-family runner
/// normally uses the accepted plan's remaining horizon for this check.
struct Cadence
{
  double hz{0.0};
  bool reference_family{false};
  Tick minimum_ready_window_ticks{1};
};

enum class StandbyReason
{
  kStandby,
  kRequested,
  kReplaced,
  kFault,
  kRetired,
};

enum class ProduceStatus
{
  kNoCandidate,
  kCandidate,
  kFault,
};

struct ProduceResult
{
  ProduceStatus status{ProduceStatus::kNoCandidate};
  CommandCandidate candidate;
  std::string error;

  static ProduceResult NoCandidate() { return ProduceResult{}; }

  static ProduceResult Candidate(CommandCandidate value)
  {
    ProduceResult result;
    result.status = ProduceStatus::kCandidate;
    result.candidate = std::move(value);
    return result;
  }

  static ProduceResult Fault(std::string why)
  {
    ProduceResult result;
    result.status = ProduceStatus::kFault;
    result.error = std::move(why);
    return result;
  }
};

/// The runner is an inference/adaptation consumer behind the manager seam.
class PolicyRunner
{
 public:
  virtual ~PolicyRunner() = default;

  // These methods are called from the manager thread.  Warm() starts preparation on a
  // runner-owned thread and returns only an admission/refusal result; IsReady(), IsFaulted(),
  // observation_size() and cadence() do not wait for that preparation.  Produce() is a
  // synchronous call: a source runner runs its engine in that call, and a diffusion runner
  // performs one bounded, non-waiting step, so its cost belongs to the calling manager tick.
  virtual bool Warm(std::string* error) = 0;

  // `IsReady()` returns true only when the runner can publish a fresh command at its declared
  // cadence with no new external event, for at least `minimum_ready_window_ticks` manager ticks.
  // It is not a warmup flag: a runner whose model build finished but whose first plan does not yet
  // exist MUST return false.  For a D5-style runner the intended implementation is an accepted
  // plan with at least W of horizon remaining (`valid_until_tick - current_tick >= W`).
  virtual bool IsReady() const = 0;
  virtual bool IsFaulted(std::string* why) const = 0;
  virtual std::size_t observation_size() const = 0;
  virtual Cadence cadence() const = 0;

  /// The manager supplies the current manager tick and generation.  These are not wall-clock
  /// values.  A runner must reset its own plan/epoch state on SetGeneration.
  virtual void SetCurrentTick(Tick tick) { (void)tick; }
  virtual void SetGeneration(Generation generation) { (void)generation; }

  /// True when this runner consumes operator velocity intent.  A runner that returns false is
  /// never handed a twist source and must behave exactly as before one existed.
  virtual bool NeedsTwistCommand() const { return false; }

  /// Entry setup for a successor's first command conversion.  The manager calls this once per
  /// handover, after it resolves the predecessor context and before the successor's first
  /// Produce(), and then never again for that warming attempt.  A runner uses it to seed its
  /// previous-action history and its entry blend, and to refresh the parts of the observation
  /// that depend on that seed.  Ownership is still committed only through Acknowledge() and
  /// BeginOwnership(); this call grants the runner nothing.  The default is a no-op, so a runner
  /// that needs no entry setup (the D5 lane) is unaffected.
  virtual void PrepareHandover(const HandoverContext& context, Observation* observation)
  {
    (void)context;
    (void)observation;
  }

  virtual ProduceResult Produce(const Observation& observation, Tick tick) = 0;

  /// accepted=true is the command-path receipt.  A false result is a refusal and is fail-closed.
  virtual bool Acknowledge(const CommandTag& tag, bool accepted, std::string* error) = 0;

  virtual void BeginOwnership(const HandoverContext& context) = 0;
  /// Standby keeps runner sessions but stops inference.  Retiring is a separate exact-cleanup
  /// operation and must not be confused with standby.
  virtual void EndOwnership(StandbyReason reason) = 0;

  /// True means exact cleanup is confirmed.  It must include all runner threads, sessions,
  /// child processes, channels and handles owned by the runner.  False faults the runner; the
  /// manager must not swap to or publish from an unconfirmed runner.
  virtual bool Retire(std::string* error) = 0;
};

/// Common tag check for runner implementations and tests.  A negative age, an unknown adaptor,
/// a stale generation, and an observation older than max_age_us are all refusals.  This helper is
/// for runner/adaptor code; the manager does not own this timing check.
inline bool ObservationTagMatches(const Observation& observation, const std::string& adaptor,
                                  Generation generation, MonotonicTimeUs now_us,
                                  MonotonicTimeUs max_age_us, std::string* error)
{
  const auto refuse = [error](const std::string& why) {
    if (error != nullptr) *error = why;
    return false;
  };
  if (observation.tag.adaptor != adaptor) return refuse("observation adaptor tag mismatch");
  if (observation.tag.generation != generation) return refuse("observation generation tag mismatch");
  if (observation.tag.captured_us > now_us) return refuse("observation timestamp is from the future");
  const MonotonicTimeUs age_us = now_us - observation.tag.captured_us;
  if (max_age_us >= 0 && age_us > max_age_us) return refuse("observation is too old");
  if (error != nullptr) error->clear();
  return true;
}
