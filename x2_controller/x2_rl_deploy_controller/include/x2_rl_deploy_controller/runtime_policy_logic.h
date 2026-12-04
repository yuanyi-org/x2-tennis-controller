#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_types.h"
#include "x2_rl_deploy_controller/vae_tracking_adapter.h"

/// Pure gain-selection helper for the pipeline path. `named_experiment_gain` is consulted
/// only for the selected named experimental lane; legacy local tracking intentionally keeps
/// standing_gain for historical safety behavior.
double ResolveRuntimeGainMultiplier(bool named_policy_mode, int active_policy,
                                   double standing_gain, double named_experiment_gain,
                                   double legacy_vendor_gain);

// ---------------------------------------------------------------------------------------
// VAE lane step and reference-clock bookkeeping.
//
// These are the realtime acceptance rules of the vae_tracking lane, kept ROS-free so they
// are exercised by bounded tests instead of only by the 500 Hz control loop. The runtime
// owns one VaeStepClock per engagement (guarded by its adapter mutex) and never commands an
// action that this file did not accept.
// ---------------------------------------------------------------------------------------

/// Per-engagement VAE policy-step bookkeeping. `next_token` is the last token handed to a
/// request, `accepted_token` the last token the control path accepted; the two are equal
/// exactly when no request is outstanding, which is what keeps one accepted step per request
/// so the reference clock advances in lockstep with the 50 Hz policy period.
struct VaeStepClock
{
  uint64_t next_token{0};
  uint64_t accepted_token{0};
  bool endpoint_event_emitted{false};
  void Reset();
};

/// Worker-result fields the control path re-verifies before commanding an action. The
/// identity fields are copied from the immutable request that produced the result, so a
/// result produced for another bundle, engagement or reference frame can never be commanded.
struct VaeStepResult
{
  std::string policy_id, model_id, contract_id;
  uint64_t engagement_generation{0};
  uint64_t policy_step_token{0};
  int reference_frame{-1};
  int64_t source_time_us{0};
  std::vector<float> action;
};

enum class VaeStepOutcome
{
  ACCEPTED_UNIQUE_STEP,        ///< new step: the reference clock advances exactly once
  ACCEPTED_DUPLICATE_STEP,     ///< last accepted step repeated at 500 Hz: same action, no advance
  REJECTED_IDENTITY_MISMATCH,  ///< result belongs to another policy/model/contract
  REJECTED_STALE_GENERATION,   ///< result from an engagement that was switched or stopped
  REJECTED_INVALID_TOKEN,      ///< zero token, or a token this engagement never allocated
  REJECTED_STALE_TOKEN,        ///< token older than the last accepted one
  REJECTED_FRAME_MISMATCH,     ///< request was built on a reference frame the clock has left
  REJECTED_INVALID_ACTION,     ///< wrong action width or non-finite action
};

const char *VaeStepOutcomeName(VaeStepOutcome outcome);

/// True when the action may be converted and commanded (a fresh step, or the 500 Hz repeat of
/// the step that is already in force).
inline bool VaeStepOutcomeCommandsAction(VaeStepOutcome outcome)
{
  return outcome == VaeStepOutcome::ACCEPTED_UNIQUE_STEP || outcome == VaeStepOutcome::ACCEPTED_DUPLICATE_STEP;
}

struct VaeStepVerdict
{
  VaeStepOutcome outcome{VaeStepOutcome::REJECTED_INVALID_ACTION};
  bool clock_advanced{false};
  bool endpoint_event{false};  ///< first acceptance at the authored final reference frame
  int clock_before{-1};
  int clock_after{-1};
};

/// Allocate the next unique policy-step token for one request. Tokens are per engagement and
/// never reused, so a delayed result can always be attributed to the request that produced it.
uint64_t AllocateVaeStepToken(VaeStepClock *clock);

/// The token the next request would receive. Request construction uses it so a failed build
/// (an invalid sensor snapshot) leaves the allocator untouched: committing a token only after
/// a successful build keeps the one-accepted-step-per-request invariant, which the reference
/// clock's lockstep depends on.
uint64_t NextVaeStepToken(const VaeStepClock &clock);

/// Request-cadence gate: nothing in flight, the previously allocated step accepted, and at
/// least `period_us` since the last request. There is deliberately no wall-clock catch-up: a
/// late result delays the next step instead of skipping reference frames.
bool VaeRequestDue(bool request_pending, const VaeStepClock &clock, long long last_request_us,
                   long long now_us, long long period_us);

/// Re-verify one worker result and update the clock. MotionReference::AcceptStep() is called
/// exactly once for an accepted unique step when `advance_reference` is true; the control path
/// passes false only while the simulation settle hold pins the reference, where the held frame
/// must still produce fresh distinct steps. Duplicate and rejected results never advance it.
VaeStepVerdict AcceptVaeStepResult(VaeStepClock *clock, MotionReference *motion,
                                   const VaeDeploymentContract &contract, uint64_t active_generation,
                                   const VaeStepResult &result, bool advance_reference);

/// Operator-surface classification for engaging the selected VAE bundle (keyboard a+4/a+6).
/// The runtime acts only on this verdict, so the refusal rules are testable and the a+6
/// auto-recovery request can never half-engage the lane.
enum class VaeEngagement
{
  ENGAGE_FRESH_ENGAGEMENT,        ///< after JOINT_DEFAULT: probe/begin/blend from the held pose
  ENGAGE_STANDING_SWITCH,         ///< mid-RL from standing: the runtime still applies the near-stillness gate
  ENGAGE_VAE_RESTART,             ///< endpoint-held VAE: re-engage a fresh member with the switch blend
  REFUSE_AUTO_RECOVERY,           ///< a+6 when no handover can be honoured (no clip length / no standing policy)
  REFUSE_OBSERVE_ONLY,
  REFUSE_NOT_CONFIGURED,
  REFUSE_LATCHED,
  REFUSE_DURING_BLEND,
  REFUSE_POLICY_SWITCH,           ///< mid-RL switch from another motion policy, or already engaged
  REFUSE_JOINT_DEFAULT_INCOMPLETE,
};

const char *VaeEngagementName(VaeEngagement engagement);

/// A VAE member replacement while the VAE runner owns command output has no manager successor
/// path in this gate. Callers must refuse before changing the member, generation, or pipeline.
bool RefuseSameOwnerVaeRestart(bool vae_owns_command, VaeEngagement engagement);

/// `active_policy` uses the ActivePolicy numeric values (0 standing, 1 tracking, 2 vendor,
/// 3 vae) so this stays independent of the runtime's ROS-typed enum.
///
/// `recovery_available` reports whether an a+6 request can actually be honoured: a loaded
/// bundle with a known clip length plus a configured standing policy to hand over to. When it
/// is false the request is refused before any state is touched, exactly as the v1 lane did for
/// every a+6 request. When it is true the request engages on the same terms as a+4 and the
/// runtime arms the shadow handover afterwards.
VaeEngagement ClassifyVaeEngagement(bool observe_only, bool configured, bool latched, bool blending,
                                    bool mid_rl_switch, int active_policy, bool joint_default_complete,
                                    bool auto_recovery_requested, bool recovery_available,
                                    bool vae_clip_midplay);

/// Classify whether opening the operator member menu can lead to a valid commit. The verdict uses
/// the same refusal order and active-policy rules as ClassifyVaeEngagement, without recovery
/// request availability because both a+4 and a+6 open the menu first.
VaeEngagement ClassifyVaeMenuOpen(bool observe_only, bool configured, bool latched, bool blending,
                                  bool mid_rl_switch, int active_policy, bool joint_default_complete,
                                  bool vae_clip_midplay);

/// Operator-surface classification of one byte received while the VAE member menu is open. The
/// runtime executes the returned action; keeping the table pure makes the stop-key and
/// commit/cancel rules unit-testable so they cannot silently drift from the operator contract.
enum class VaeMenuAction
{
  IGNORE,     ///< unrecognized byte: nothing happens
  APPEND,     ///< append this byte to the id buffer ('r', or a digit 3..9 after a leading 'r')
  BACKSPACE,  ///< drop the last buffered byte
  CANCEL,     ///< Enter with an empty buffer: dismiss without engaging
  COMMIT,     ///< Enter with a non-empty buffer: the runtime parses and engages
  REPRINT,    ///< '?' redraw the menu
  STOP,       ///< '0'/'1': latch damping and dismiss the menu
  MODE_KEY,   ///< '2'/'h'/'s'/'a': dismiss the menu and process the key normally
};
VaeMenuAction ClassifyVaeMenuByte(const std::string &buffer, char key);

// ---------------------------------------------------------------------------------------
// D5 guidance reference menu (keyboard a+8).
//
// a+8 starts guided diffusion directly from the standing policy: no unconditional a+7 is
// required, the standing policy keeps command ownership through the whole preparation, and
// opening the menu mutates nothing until the operator commits one reference id. The verdicts
// below are the admission rules the runtime acts on, and the byte table is the same menu
// surface the VAE member picker uses.
// ---------------------------------------------------------------------------------------

enum class GuidanceMenuVerdict
{
  OPEN = 0,                 ///< list the verified references and wait for one id + Enter
  REFUSE_NOT_CONFIGURED,    ///< the selected bundle declares no verified guidance reference
  REFUSE_OBSERVE_ONLY,
  REFUSE_LATCHED,
  REFUSE_DURING_BLEND,      ///< another handover is in progress
  REFUSE_NOT_STANDING,      ///< the standing policy does not own the command path
};

/// Operator-facing sentence for a guidance menu verdict, used for the operator log line and the
/// evidence event detail.
const char *GuidanceMenuVerdictText(GuidanceMenuVerdict verdict);

/// Classify the a+8 menu request. `standing_owns_commands` is true only when the owner tick has
/// committed the standing policy (RL_ACTIVE) and the manager's owner is standing, so the menu can
/// never open before standing exists, while another policy commands, or from the JOINT_DEFAULT
/// hold. The same rule is re-applied on the owner thread when the queued preparation is
/// serviced, because the owner may have changed while the menu was open.
GuidanceMenuVerdict ClassifyGuidanceMenuOpen(bool observe_only, bool references_installed,
                                            bool latched, bool handover_in_progress,
                                            bool standing_owns_commands);

/// Reuse the VAE picker's r<id> byte rules for a+8. Display names are not keyboard tokens.
/// '0'/'1' retain stop priority; mode keys retain their existing behaviour.
VaeMenuAction ClassifyGuidanceReferenceMenuByte(const std::string &buffer, char key);

// ---------------------------------------------------------------------------------------
// D5 root-velocity guidance console (a+9).
//
// The admission rules mirror the unguided a+7 request: a bundle must be selected, the operator
// must have admitted the mode in the configuration, the launch must command, safety must be
// clear, the lane must not already be engaged and no lifecycle request may be queued.  The mode
// is reference-free, so there is no equivalent of a+8's reference-list gate.  While the mode is
// armed, w/a/s/d are modal direction keys and never reach the arm modifier or the help/status
// switch; 0/1/2 stay outside the guard, so the stop and the JOINT_DEFAULT reset are never
// blocked.
// ---------------------------------------------------------------------------------------

enum class VelocityGuidanceRequestVerdict
{
  QUEUE = 0,              ///< admit the request
  REFUSE_NOT_CONFIGURED,  ///< no D5 bundle is selected
  REFUSE_NOT_ENABLED,     ///< diffusion.velocity_guidance.enabled is not true
  REFUSE_OBSERVE_ONLY,
  REFUSE_LATCHED,
  REFUSE_ALREADY_ENGAGED,  ///< a D5 plan lane already owns the command path
  REFUSE_REQUEST_QUEUED,   ///< an a+7/a+8 lifecycle request is already queued
};

/// Operator-facing sentence for a root-velocity guidance verdict.
const char *VelocityGuidanceRequestVerdictText(VelocityGuidanceRequestVerdict verdict);

/// Classify the a+9 request in the order above.  Pure, so the keyboard thread can run the whole
/// admission before it changes any state.
VelocityGuidanceRequestVerdict ClassifyVelocityGuidanceRequest(bool configured, bool enabled,
                                                               bool observe_only, bool latched,
                                                               bool lane_engaged,
                                                               bool request_queued);

/// One console byte of the armed root-velocity mode.
enum class VelocityGuidanceConsoleRoute
{
  NORMAL = 0,           ///< the existing arm-modifier / help / status switch handles the byte
  SET_DIRECTION,        ///< the modal guard consumes the byte and writes `direction`
  ARM_SET_DIRECTION,    ///< as above, and 'a' also opens the arm-modifier window
};

/// Route one console byte while the mode is armed.  w/a/s/d (either case) set the direction and
/// are consumed; every other byte - in particular 0/1 (stop), 2 (JOINT_DEFAULT), h and s - stays
/// NORMAL.  Not armed: every byte is NORMAL.  'a' is the arm prefix as well as the left key, so it
/// reports ARM_SET_DIRECTION: the console then opens the arm window too and a+3..a+8 stay
/// reachable while the mode is armed.
VelocityGuidanceConsoleRoute RouteVelocityGuidanceConsoleKey(bool armed, char key,
                                                             x2::d5::VelocityGuidanceDirection *direction);

/// Operator-facing name of one direction, used by the status line and the evidence manifest.
const char *VelocityGuidanceDirectionName(x2::d5::VelocityGuidanceDirection direction);

/// D5 guided handover: the standing policy is given the command path, so the plan family stops
/// owning it.  Two triggers reach this: the guided clip ran out (the lane reported its `f+16`
/// keyframe out of range), or the posture rescue fired (see `PostureRescueDue`), which can happen
/// anywhere in the clip.  `manager_active` is true while a committed owner is publishing
/// (RL_ACTIVE). The request has no velocity gate, fires exactly once per engagement, and never
/// fires from another policy or a latched stop; `trigger` is computed by the runtime and is
/// family-independent: both D5 families share the guided reference timeline.
/// `active_policy` uses the ActivePolicy numeric values (0 standing, 1 tracking, 2 vendor, 3 vae,
/// 4 diffusion, 5 flow), so this stays independent of the runtime's ROS-typed enum.  Only the two
/// plan families (4 and 5) are accepted.
bool GuidanceHandoverDue(bool latched, bool manager_active, int active_policy, bool trigger,
                         bool already_requested);

/// Posture rescue trigger.  `tilt_deg` is the measured pelvis tilt (negative when no sample has
/// been marked yet); `limit_deg` is the configured limit, where 180 or more disables the trigger.
/// A robot whose pelvis is already past the limit is handed to the standing policy IMMEDIATELY,
/// because holding the lane's final reference row cannot recover it and the standing policy is the
/// only controller that can still act.  MEASURED 2026-10-22: an endpoint reached with 90.0 deg of
/// tilt deferred the handover and the run ended on the 60 deg tilt latch instead.
bool PostureRescueDue(double tilt_deg, double limit_deg);

// ---------------------------------------------------------------------------------------
// D5 measured-state declaration.
//
// The diffusion family needs one explicit measured-state declaration, and the declaration decides
// which provider the launch may use.  These rules are shared by the config resolver, the loader
// gate and the launch-mode preflight, so one launch cannot be accepted by one gate and refused by
// another.
// ---------------------------------------------------------------------------------------

enum class DiffusionStateSource
{
  NONE = 0,        ///< no measured-state declaration at all
  SIMULATION = 1,  ///< a sim.diffusion snapshot path
  HARDWARE = 2,    ///< hardware.root_state (the measurement the hardware lane assembles)
  CONFLICT = 3,    ///< both declared: refused, because the lane would have to choose silently
};

/// Classify the measured-state declaration from the two configuration facts alone.
DiffusionStateSource ClassifyDiffusionStateSource(bool sim_snapshot_declared,
                                                 bool hardware_root_state_declared);

/// Refusal for a `diffusion_tracking` selection, from the declaration alone: independent of the
/// launch mode, so the resolver, the loader and the runtime report the same reason.  Empty means
/// the declaration is usable.  `hardware_lane_configured` is the `hardware.diffusion` block the
/// hardware lane needs for its lane and worker settings.
std::string DiffusionStateDeclarationRefusal(DiffusionStateSource source,
                                             bool hardware_lane_configured);

/// Launch-mode agreement for a `diffusion_tracking` selection.  `launch_mode` is 0 for `--hardware`
/// and 1 for `--simulation`; any other value accepts.  A simulation snapshot can never authorise a
/// hardware launch.  A hardware measured-state declaration is refused as a simulation launch
/// UNLESS the configuration opts in explicitly with `sim.measured_state: estimator`, which is the
/// simulated-plant + measured-state rehearsal: the vendor simulator still provides the plant and
/// the harness, while the D5 world state is measured.
std::string DiffusionLaunchModeRefusal(int launch_mode, DiffusionStateSource source,
                                       bool simulation_measured_state = false);

// ---------------------------------------------------------------------------------------
// Hardware measured-state loss (D5 hardware source).
//
// The D5 world state of a hardware launch has exactly one source: the measured estimator state
// plus the HAL sensors.  When that source stops, the lane refuses its state read and therefore
// dispatches no action, but the manager would otherwise keep the accepted plan.  The runtime
// acts on the verdict below from the 50 Hz owner thread.
// ---------------------------------------------------------------------------------------

enum class HardwareStateLossAction
{
  NONE = 0,             ///< nothing to do
  CANCEL_PREPARATION,   ///< the D5 preparation must not continue; the standing owner is unchanged
  HANDOVER_STANDING,    ///< the D5 owner must be replaced by the standing policy
};

/// Classify the hardware measured-state loss of one owner tick.  A latched safety stop owns the
/// path and is never re-requested.  `already_requested` makes the action one-shot per engagement,
/// like the guidance endpoint handover.  `d5_owns_commands` means the D5 runner currently owns
/// command output; `d5_preparing` means a D5 preparation is warming while the standing policy
/// still owns.  A loss with neither is not this predicate's business.
HardwareStateLossAction ClassifyHardwareStateLoss(bool latched, bool d5_owns_commands,
                                                  bool d5_preparing, bool state_failed,
                                                  bool already_requested);

//// Bounded-retry bookkeeping for one hardware-state action: the standing handover or the
/// preparation cancel.  `attempts` and `refusals` make a stuck action visible in the evidence, and
/// `last_attempt_us` bounds the retry rate.  `accepted` is written ONLY by an accepted manager
/// request, so a refused request leaves the gate open for a later attempt; a caller that uses the
/// gate as a one-shot (the standing handover) reads it, and a caller that only needs the bounded
/// retry (the preparation cancel) ignores it.
struct HardwareStateHandoverGate
{
  long long last_attempt_us{0};  ///< monotonic time of the last attempt, 0 = none yet
  int  attempts{0};              ///< attempts made
  int  refusals{0};              ///< attempts the manager refused
  bool accepted{false};          ///< set only by an ACCEPTED request
};

/// True when another STANDING-HANDOVER attempt is due.  `min_interval_us` bounds the retry rate so
/// a stuck action does not spin; 0 makes every tick due.  A consumed one-shot (an accepted
/// request) is never retried.
bool HardwareStateRetryDue(const HardwareStateHandoverGate &gate, long long now_us,
                           long long min_interval_us);

/// True when another PREPARATION-CANCEL attempt is due.  A cancel is not a one-shot: it is
/// repeatable, and only its retry rate is bounded, so an accepted cancel does not block the cancel
/// of a later preparation.
bool HardwareStateCancelRetryDue(const HardwareStateHandoverGate &gate, long long now_us,
                                 long long min_interval_us);

/// Record one attempt and its outcome; returns true when this attempt was accepted, which is the
/// only event that may consume a one-shot.
bool RecordHardwareStateAttempt(HardwareStateHandoverGate *gate, long long now_us, bool accepted);

// Frame index at which the VAE handover fires: the clip's last progressive frame minus the
/// early window (`early_s * fps`, rounded), clamped to >= 0. Derived from the bundle's KNOWN
/// frame count, so no ONNX probe is involved and simulation and hardware agree by construction.
long long VaeHandoverFrame(int frame_count, double fps, double early_s);

/// VAE handover readiness depends only on the accepted-step clip clock. The standing policy
/// starts after the switch, not during tracking.
bool VaeHandoverDue(long long clip_frame, long long handover_frame);

/// Which lane (if any) may hand over right now, given the active policy and the two lane-specific
/// arm flags. Pure on purpose: the runtime's control-loop hook is the one place no unit test can
/// execute, so the wiring rule itself is pinned here. Arming one lane can never select the other
/// lane's handover, and an armed lane that is not the ACTIVE lane never fires.
/// `active_policy` uses the ActivePolicy numeric values (0 standing, 1 tracking, 2 vendor, 3 vae).
enum class HandoverArmed
{
  NONE,
  PPO_TRACKING,
  VAE_TRACKING,
};
HandoverArmed ArmedHandoverLane(int active_policy, bool ppo_armed, bool vae_armed);

/// One-shot simulation harness-release gate (the bandhook control-file write). Inert for a
/// robot config, never fires in observe-only, and for the VAE lane fires only after a
/// current-generation finite action was accepted - the 500 Hz repeat of an already accepted
/// step is not "the first action".
bool SimHarnessReleaseDue(bool sim_configured, bool observe_only, bool already_released,
                          bool vae_active, bool unique_step_accepted);

// ---------------------------------------------------------------------------------------
// Per-member evidence identity.
//
// The run manifest names the reference motion the run plays. That identity belongs to the
// committed bundle MEMBER, not to the bundle: a v3 bundle shares one student, but every member
// has its own contract_id, contract.json, motion.json and parity.json bytes. One mapping keeps
// startup (member 0) and every operator commit on the same fields instead of letting the
// manifest drift to whatever identity the startup alias happened to hold.
// ---------------------------------------------------------------------------------------

/// The manifest fields that follow the engaged member. Bundle-wide identity (descriptor sha,
/// encoder/decoder sha, model_id, policy name, gains) is deliberately absent: it is the same
/// for every member and stays with the bundle.
struct VaeMemberEvidence
{
  std::string contract_id, contract_sha256, motion_sha256, parity_sha256;
  std::string endpoint, anchor_name, anchor_source, deployment_measurement_requirement;
  int motion_frames{0};
  double motion_fps{0.0};
};

/// Map one bundle member to its manifest identity. Called with member 0 at startup and with the
/// member the operator committed at every engagement.
VaeMemberEvidence VaeMemberEvidenceOf(const VaeMemberPayload &member);
