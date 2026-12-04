#pragma once

#include <string>
#include <vector>

#include "x2_rl_deploy_controller/policy_adapter.h"
#include "x2_rl_deploy_controller/policy_family_owner.h"

// ---------------------------------------------------------------------------------------
// Policy-family host seam (plan R7).
//
// One family's host rules lived in a branch ladder spread over the runtime: adoption
// (`Adopt*Policy`), engagement (`Request*Policy`), the operator key inside
// `HardwareRuntime::HandleKey`, and the evidence name inside `ActivePolicyName`.  This header
// moves those four decisions behind one object per family, so a family's rules are one file.
//
// The seam is ROS-free on purpose, which is R7's precondition.  `hardware_runtime.h` includes
// rclcpp, the aimdk messages and ONNX Runtime, so a family file that included it could only be
// tested by constructing a node; this header names plain facts and plain verdicts only.  The
// runtime keeps every effect - member installation, manager ownership requests, runner calls,
// operator logging, evidence writes - and acts on the verdicts, so the ROS path keeps its
// decision order and its log text verbatim.
//
// The family id enum, each family's policy-manager owner name and the owner-name conversion live
// in `policy_family_owner.h`, which this header includes; that header needs no ROS header and no
// Eigen, so a translation unit that only names a family does not take this one.
//
// Registration: `src/policy_family_registry.cc` holds the one table that maps a family id to
// its host.  A family with no host returns nullptr and the runtime keeps its existing
// hand-written path for it, so a family migrates one file at a time.  VENDOR_TRACKING,
// TRACKING, STANDING, FLOW_TRACKING, JOINT_POSE_TRACKING and TENNIS are registered;
// VAE_TRACKING and DIFFUSION_TRACKING are still on the hand-written path by design (see the
// header of `src/policy_family_registry.cc` for why).
// ---------------------------------------------------------------------------------------

/// The names one family contributes to the host's records.  They are string literals, so a
/// caller may hold the pointers without owning a copy.
struct PolicyFamilyIdentity
{
  PolicyFamilyId family{PolicyFamilyId::STANDING};
  /// The name the evidence and the console call this policy ("vendor_tracking").
  const char *active_policy_name{""};
  /// The policy manager's runner and adaptor id for this family: PolicyFamilyOwnerName(family).
  const char *manager_runner_id{""};
  /// The evidence event detail written when the operator engages this family.
  const char *request_event{""};
};

/// One loaded policy as its family's adoption contract sees it.
struct PolicyFamilyAdoptFacts
{
  const PolicyMetadata *metadata{nullptr};
  /// The export's anchor body selection and its full body-name table (the ONNX custom keys
  /// `anchor_body_name` and `body_names`).  TRACKING's contract resolves its anchor frame and its
  /// physical IMU source from them, so an adoption that ignored them would accept a policy the
  /// runtime cannot serve.  A family whose contract does not use the anchor leaves them null.
  const char *anchor_body_name{nullptr};
  const std::vector<std::string> *body_names{nullptr};
};

/// The adoption verdict: a refusal always carries the reason the runtime reports.
struct PolicyFamilyAdoptVerdict
{
  bool accepted{false};
  std::string refusal;
};

/// Why an engagement request was refused, in the order the host evaluates it, or ENGAGE.
enum class PolicyFamilyEngageAction
{
  REFUSE_OBSERVE_ONLY,
  REFUSE_LATCHED,
  REFUSE_NOT_CONFIGURED,
  REFUSE_NOT_FROM_HOLD,
  REFUSE_JOINT_DEFAULT_INCOMPLETE,
  /// A mid-RL request while the vendor lane owns command output.  The vendor lane is a
  /// fresh-run-only baseline, so no family can be engaged from it: the operator restarts.
  REFUSE_VENDOR_ACTIVE,
  /// A mid-RL request for the family that already owns command output.
  REFUSE_ALREADY_ACTIVE,
  /// The tennis family's own gate: it consumes the ball estimate, so it refuses to engage until
  /// the perception process has delivered at least one valid estimate.
  REFUSE_NO_BALL_OBSERVATION,
  ENGAGE,
};

/// What the runtime knows when the operator asks to engage this family.
struct PolicyFamilyEngageFacts
{
  bool observe_only{false};
  bool latched{false};
  bool configured{false};
  bool rl_active{false};    ///< the run mode is RL_ACTIVE
  bool blending{false};     ///< the run mode is RL_BLEND
  bool joint_default_complete{false};
  /// The safety supervisor's winning latch reason, for a refusal whose operator line names it.
  /// The caller owns the storage; it is read only when `latched` is true.
  const char *latch_reason{nullptr};
  /// The policy that owns command output, as the numeric `ActivePolicy` value (0 standing,
  /// 1 tracking, 2 vendor, 3 vae, 4 diffusion, 5 flow, 6 joint pose, 7 tennis).  This is the
  /// convention `runtime_policy_logic.h` already uses, and `hardware_runtime.h` static_asserts
  /// that it equals `PolicyFamilyId`, so a family compares it against its own enumerators.  It
  /// decides the mid-RL refusals; a family that has none ignores it.
  int active_policy{0};
  /// True once the ball source has accepted at least one valid estimate, i.e.
  /// `BallSource::HasValue()`.  It is a readiness flag only: the estimate is reused
  /// indefinitely, so there is no age or stamp comparison behind it.  The tennis family is the
  /// only family that reads it.
  bool ball_observation_ready{false};
  /// True when the runtime already ran its mid-RL near-stillness gate for this request and the
  /// robot passed it.  The gate value is sampled once, in the runtime, next to the standing and
  /// tracking switches; a family that accepts a mid-RL switch reads this flag and never samples
  /// the sensors itself.  False for every request that is not a mid-RL switch, so a family that
  /// refuses mid-RL requests keeps refusing them.
  bool switch_gate_ok{false};
};

/// The engagement verdict.  `detail` is the complete operator line for a refusal, so the host
/// prints this text unchanged and moving the decision cannot change a log line.
struct PolicyFamilyEngageVerdict
{
  PolicyFamilyEngageAction action{PolicyFamilyEngageAction::ENGAGE};
  std::string detail;
};

/// What one keyboard byte means for a family, once the 'a' arm window is satisfied.
enum class PolicyFamilyKeyAction
{
  IGNORE,                      ///< not this family's byte
  WARN_NAMED_EXPERIMENT_ONLY,  ///< a named experiment reserves this byte; warn and do nothing
  /// The family refuses this byte for the selected bundle; the operator line is `detail`.
  REFUSE_UNSUPPORTED,
  REQUEST_ENGAGE,              ///< the host engages this family
};

struct PolicyFamilyKeyFacts
{
  char key{0};
  bool arm_satisfied{false};
  bool named_policy_mode{false};
  /// The selected named policy, for the warning line of a reserved byte.  Null in a legacy run.
  const char *selected_policy_name{nullptr};
  /// Family of the selected bundle, so a shared arm key reaches only the host that owns that
  /// bundle.  Null when the caller has no resolved bundle family.  The caller owns the storage.
  const PolicyFamilyId *selected_bundle_family{nullptr};
};

/// The key verdict.  `detail` is the complete operator line for WARN_NAMED_EXPERIMENT_ONLY and
/// REFUSE_UNSUPPORTED.
struct PolicyFamilyKeyVerdict
{
  PolicyFamilyKeyAction action{PolicyFamilyKeyAction::IGNORE};
  std::string detail;
};

/// The four host operations one family supplies.  Each operation is a decision over plain
/// facts; every effect stays in HardwareRuntime, which is the only place that can log, request
/// manager ownership or call a runner.
class PolicyFamilyHost
{
 public:
  virtual ~PolicyFamilyHost() = default;
  virtual PolicyFamilyIdentity EvidenceIdentity() const = 0;
  virtual PolicyFamilyAdoptVerdict Adopt(const PolicyFamilyAdoptFacts &facts) const = 0;
  virtual PolicyFamilyEngageVerdict RequestEngage(const PolicyFamilyEngageFacts &facts) const = 0;
  virtual PolicyFamilyKeyVerdict OnKey(const PolicyFamilyKeyFacts &facts) const = 0;
};

/// The registration lookup by family.  Returns nullptr for a family that has no host yet.
const PolicyFamilyHost *FindPolicyFamilyHost(PolicyFamilyId family);

/// The registered hosts in registration order, for a site whose target is "whichever family
/// owns this input" - the keyboard is the only such site.  Iterating this list is what keeps a
/// new family's key out of the console's branch ladder.
const std::vector<const PolicyFamilyHost *> &RegisteredPolicyFamilyHosts();
