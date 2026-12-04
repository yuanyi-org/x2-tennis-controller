#include "x2_rl_deploy_controller/runtime_policy_logic.h"

#include <cmath>

// ActivePolicy numeric values are deliberately mirrored here to keep this helper ROS-free:
// standing=0, tracking=1, vendor_tracking=2, vae_tracking=3.
double ResolveRuntimeGainMultiplier(bool named_policy_mode, int active_policy,
                                   double standing_gain, double named_experiment_gain,
                                   double legacy_vendor_gain)
{
  if (named_policy_mode && active_policy != 0) return named_experiment_gain;
  if (active_policy == 2) return legacy_vendor_gain;
  return standing_gain;
}

void VaeStepClock::Reset()
{
  next_token = 0;
  accepted_token = 0;
  endpoint_event_emitted = false;
}

const char *VaeStepOutcomeName(VaeStepOutcome outcome)
{
  switch (outcome) {
    case VaeStepOutcome::ACCEPTED_UNIQUE_STEP:       return "accepted_unique_step";
    case VaeStepOutcome::ACCEPTED_DUPLICATE_STEP:    return "accepted_duplicate_step";
    case VaeStepOutcome::REJECTED_IDENTITY_MISMATCH: return "rejected_identity_mismatch";
    case VaeStepOutcome::REJECTED_STALE_GENERATION:  return "rejected_stale_generation";
    case VaeStepOutcome::REJECTED_INVALID_TOKEN:     return "rejected_invalid_token";
    case VaeStepOutcome::REJECTED_STALE_TOKEN:       return "rejected_stale_token";
    case VaeStepOutcome::REJECTED_FRAME_MISMATCH:    return "rejected_frame_mismatch";
    case VaeStepOutcome::REJECTED_INVALID_ACTION:    return "rejected_invalid_action";
  }
  return "rejected_unknown";
}

const char *VaeEngagementName(VaeEngagement engagement)
{
  switch (engagement) {
    case VaeEngagement::ENGAGE_FRESH_ENGAGEMENT:      return "engage_fresh_engagement";
    case VaeEngagement::ENGAGE_STANDING_SWITCH:       return "engage_standing_switch";
    case VaeEngagement::ENGAGE_VAE_RESTART:           return "engage_vae_restart";
    case VaeEngagement::REFUSE_AUTO_RECOVERY:         return "refused_vae_auto_recovery";
    case VaeEngagement::REFUSE_OBSERVE_ONLY:          return "refused_observe_only";
    case VaeEngagement::REFUSE_NOT_CONFIGURED:        return "refused_not_configured";
    case VaeEngagement::REFUSE_LATCHED:               return "refused_latched";
    case VaeEngagement::REFUSE_DURING_BLEND:          return "refused_during_blend";
    case VaeEngagement::REFUSE_POLICY_SWITCH:         return "refused_policy_switch";
    case VaeEngagement::REFUSE_JOINT_DEFAULT_INCOMPLETE: return "refused_joint_default_incomplete";
  }
  return "refused_unknown";
}

bool RefuseSameOwnerVaeRestart(bool vae_owns_command, VaeEngagement engagement)
{
  return vae_owns_command && engagement == VaeEngagement::ENGAGE_VAE_RESTART;
}

uint64_t AllocateVaeStepToken(VaeStepClock *clock)
{
  if (clock == nullptr) return 0;
  ++clock->next_token;
  return clock->next_token;
}

uint64_t NextVaeStepToken(const VaeStepClock &clock) { return clock.next_token + 1; }

bool VaeRequestDue(bool request_pending, const VaeStepClock &clock, long long last_request_us,
                   long long now_us, long long period_us)
{
  if (request_pending) return false;
  // One accepted step per request: an allocated token that has not been accepted yet means the
  // previous request is still outstanding, so a new one would race the same reference frame.
  if (clock.next_token != clock.accepted_token) return false;
  if (last_request_us != 0 && now_us - last_request_us < period_us) return false;
  return true;
}

VaeStepVerdict AcceptVaeStepResult(VaeStepClock *clock, MotionReference *motion,
                                   const VaeDeploymentContract &contract, uint64_t active_generation,
                                   const VaeStepResult &result, bool advance_reference)
{
  VaeStepVerdict verdict;
  if (clock == nullptr || motion == nullptr) {
    verdict.outcome = VaeStepOutcome::REJECTED_INVALID_ACTION;
    return verdict;
  }
  verdict.clock_before = motion->current_frame();
  verdict.clock_after = verdict.clock_before;

  if (result.policy_id != contract.policy_id || result.model_id != contract.model_id ||
      result.contract_id != contract.contract_id) {
    verdict.outcome = VaeStepOutcome::REJECTED_IDENTITY_MISMATCH;
    return verdict;
  }
  if (result.engagement_generation != active_generation) {
    verdict.outcome = VaeStepOutcome::REJECTED_STALE_GENERATION;
    return verdict;
  }
  if (result.policy_step_token == 0 || result.policy_step_token > clock->next_token) {
    verdict.outcome = VaeStepOutcome::REJECTED_INVALID_TOKEN;
    return verdict;
  }
  if (result.action.size() != static_cast<size_t>(contract.action_dim)) {
    verdict.outcome = VaeStepOutcome::REJECTED_INVALID_ACTION;
    return verdict;
  }
  for (float value : result.action) {
    if (!std::isfinite(value)) {
      verdict.outcome = VaeStepOutcome::REJECTED_INVALID_ACTION;
      return verdict;
    }
  }
  if (result.policy_step_token < clock->accepted_token) {
    verdict.outcome = VaeStepOutcome::REJECTED_STALE_TOKEN;
    return verdict;
  }
  if (result.policy_step_token == clock->accepted_token) {
    // The control loop re-reads the same inference result at 500 Hz; repeating the step that
    // is already in force is the normal steady state, not a duplicate to be discarded.
    verdict.outcome = VaeStepOutcome::ACCEPTED_DUPLICATE_STEP;
    return verdict;
  }

  // A unique new step. It must belong to the reference frame the clock is on: a request built
  // before an accepted advance describes a reference the policy no longer tracks.
  if (result.reference_frame != motion->current_frame()) {
    verdict.outcome = VaeStepOutcome::REJECTED_FRAME_MISMATCH;
    return verdict;
  }

  clock->accepted_token = result.policy_step_token;
  verdict.outcome = VaeStepOutcome::ACCEPTED_UNIQUE_STEP;
  if (advance_reference) {
    motion->AcceptStep();
    verdict.clock_advanced = true;
    verdict.clock_after = motion->current_frame();
    if (motion->endpoint_emitted() && !clock->endpoint_event_emitted) {
      // Exactly one endpoint event per engagement; later steps keep inferring on the authored
      // final q/dq/anchor without wrapping, freezing the action or zeroing velocities.
      clock->endpoint_event_emitted = true;
      verdict.endpoint_event = true;
    }
  }
  return verdict;
}

VaeEngagement ClassifyVaeEngagement(bool observe_only, bool configured, bool latched, bool blending,
                                    bool mid_rl_switch, int active_policy, bool joint_default_complete,
                                    bool auto_recovery_requested, bool recovery_available,
                                    bool vae_clip_midplay)
{
  // a+6 first. When no handover can be honoured the refusal is about the request itself, so it
  // must not depend on - or touch - the current engagement state in any way. When the selected
  // bundle has a known clip length and a standing policy is configured, the request proceeds
  // exactly as a+4 and the runtime arms the shadow handover after engaging.
  if (auto_recovery_requested && !recovery_available) return VaeEngagement::REFUSE_AUTO_RECOVERY;
  if (observe_only) return VaeEngagement::REFUSE_OBSERVE_ONLY;
  if (!configured) return VaeEngagement::REFUSE_NOT_CONFIGURED;
  if (latched) return VaeEngagement::REFUSE_LATCHED;
  if (mid_rl_switch) {
    // standing (0) -> VAE is the supported mid-RL switch. An endpoint-held VAE (3) can
    // restart with a fresh member; a VAE clip still in progress and every other motion source
    // needs a restart through JOINT_DEFAULT.
    if (active_policy == 0) return VaeEngagement::ENGAGE_STANDING_SWITCH;
    if (active_policy == 3 && !vae_clip_midplay) return VaeEngagement::ENGAGE_VAE_RESTART;
    return VaeEngagement::REFUSE_POLICY_SWITCH;
  }
  if (blending) return VaeEngagement::REFUSE_DURING_BLEND;
  if (active_policy == 3 && vae_clip_midplay) return VaeEngagement::REFUSE_POLICY_SWITCH;
  if (!joint_default_complete) return VaeEngagement::REFUSE_JOINT_DEFAULT_INCOMPLETE;
  return VaeEngagement::ENGAGE_FRESH_ENGAGEMENT;
}

VaeEngagement ClassifyVaeMenuOpen(bool observe_only, bool configured, bool latched, bool blending,
                                  bool mid_rl_switch, int active_policy, bool joint_default_complete,
                                  bool vae_clip_midplay)
{
  if (observe_only) return VaeEngagement::REFUSE_OBSERVE_ONLY;
  if (!configured) return VaeEngagement::REFUSE_NOT_CONFIGURED;
  if (latched) return VaeEngagement::REFUSE_LATCHED;
  if (mid_rl_switch) {
    if (active_policy == 0) return VaeEngagement::ENGAGE_STANDING_SWITCH;
    if (active_policy == 3 && !vae_clip_midplay) return VaeEngagement::ENGAGE_VAE_RESTART;
    return VaeEngagement::REFUSE_POLICY_SWITCH;
  }
  if (blending) return VaeEngagement::REFUSE_DURING_BLEND;
  if (active_policy == 3 && vae_clip_midplay) return VaeEngagement::REFUSE_POLICY_SWITCH;
  if (!joint_default_complete) return VaeEngagement::REFUSE_JOINT_DEFAULT_INCOMPLETE;
  return VaeEngagement::ENGAGE_FRESH_ENGAGEMENT;
}

VaeMenuAction ClassifyVaeMenuByte(const std::string &buffer, char key)
{
  // Stop and mode keys win before any buffering: 0/1 must latch damping even mid-id, and a
  // digit inside an id may only be 3..9 (the rid alphabet), so those bytes can never be
  // confused with a mode key. Everything else is either an id byte or ignored.
  const unsigned char byte = static_cast<unsigned char>(key);
  if (key == '0' || key == '1') return VaeMenuAction::STOP;
  if (byte == '\n' || byte == '\r') return buffer.empty() ? VaeMenuAction::CANCEL : VaeMenuAction::COMMIT;
  if (byte == 0x7fU || byte == 0x08U) return VaeMenuAction::BACKSPACE;
  if (key == 'r') return VaeMenuAction::APPEND;
  if (key >= '3' && key <= '9' && !buffer.empty() && buffer.front() == 'r') return VaeMenuAction::APPEND;
  if (key == '?') return VaeMenuAction::REPRINT;
  if (key == '2' || key == 'h' || key == 'H' || key == 's' || key == 'S' || key == 'a' || key == 'A')
    return VaeMenuAction::MODE_KEY;
  return VaeMenuAction::IGNORE;
}

const char *GuidanceMenuVerdictText(GuidanceMenuVerdict verdict)
{
  switch (verdict) {
    case GuidanceMenuVerdict::OPEN:
      return "open";
    case GuidanceMenuVerdict::REFUSE_NOT_CONFIGURED:
      return "the selected diffusion bundle declares no verified guidance references";
    case GuidanceMenuVerdict::REFUSE_OBSERVE_ONLY:
      return "observe-only cannot enter command-producing states";
    case GuidanceMenuVerdict::REFUSE_LATCHED:
      return "safety is latched; restart the controller for a fresh session";
    case GuidanceMenuVerdict::REFUSE_DURING_BLEND:
      return "an engagement blend is in progress";
    case GuidanceMenuVerdict::REFUSE_NOT_STANDING:
      return "the standing policy must be the current owner (engage standing with a+3 first)";
  }
  return "unknown guidance menu verdict";
}

GuidanceMenuVerdict ClassifyGuidanceMenuOpen(bool observe_only, bool references_installed,
                                            bool latched, bool handover_in_progress,
                                            bool standing_owns_commands)
{
  if (observe_only) return GuidanceMenuVerdict::REFUSE_OBSERVE_ONLY;
  if (!references_installed) return GuidanceMenuVerdict::REFUSE_NOT_CONFIGURED;
  if (latched) return GuidanceMenuVerdict::REFUSE_LATCHED;
  if (handover_in_progress) return GuidanceMenuVerdict::REFUSE_DURING_BLEND;
  if (!standing_owns_commands) return GuidanceMenuVerdict::REFUSE_NOT_STANDING;
  return GuidanceMenuVerdict::OPEN;
}

VaeMenuAction ClassifyGuidanceReferenceMenuByte(const std::string &buffer, char key)
{
  // Reuse the VAE picker byte rules and generated r<id> tokens. Display names may contain
  // 0/1 without making those names keyboard input; the stop keys retain their priority.
  return ClassifyVaeMenuByte(buffer, key);
}

const char *VelocityGuidanceRequestVerdictText(VelocityGuidanceRequestVerdict verdict)
{
  switch (verdict) {
    case VelocityGuidanceRequestVerdict::QUEUE:
      return "admitted";
    case VelocityGuidanceRequestVerdict::REFUSE_NOT_CONFIGURED:
      return "no diffusion bundle selected (--tracking-policy <name>)";
    case VelocityGuidanceRequestVerdict::REFUSE_NOT_ENABLED:
      return "velocity guidance is not enabled in this configuration "
             "(diffusion.velocity_guidance.enabled)";
    case VelocityGuidanceRequestVerdict::REFUSE_OBSERVE_ONLY:
      return "the D5 lane never runs in observe-only";
    case VelocityGuidanceRequestVerdict::REFUSE_LATCHED:
      return "safety is latched; restart the controller for a fresh session";
    case VelocityGuidanceRequestVerdict::REFUSE_ALREADY_ENGAGED:
      return "the D5 lane is already engaged";
    case VelocityGuidanceRequestVerdict::REFUSE_REQUEST_QUEUED:
      return "a D5 lifecycle request is already queued";
  }
  return "unknown velocity guidance verdict";
}

VelocityGuidanceRequestVerdict ClassifyVelocityGuidanceRequest(bool configured, bool enabled,
                                                               bool observe_only, bool latched,
                                                               bool lane_engaged,
                                                               bool request_queued)
{
  if (!configured) return VelocityGuidanceRequestVerdict::REFUSE_NOT_CONFIGURED;
  if (!enabled) return VelocityGuidanceRequestVerdict::REFUSE_NOT_ENABLED;
  if (observe_only) return VelocityGuidanceRequestVerdict::REFUSE_OBSERVE_ONLY;
  if (latched) return VelocityGuidanceRequestVerdict::REFUSE_LATCHED;
  if (lane_engaged) return VelocityGuidanceRequestVerdict::REFUSE_ALREADY_ENGAGED;
  if (request_queued) return VelocityGuidanceRequestVerdict::REFUSE_REQUEST_QUEUED;
  return VelocityGuidanceRequestVerdict::QUEUE;
}

VelocityGuidanceConsoleRoute RouteVelocityGuidanceConsoleKey(bool armed, char key,
                                                             x2::d5::VelocityGuidanceDirection *direction)
{
  if (!armed) return VelocityGuidanceConsoleRoute::NORMAL;
  x2::d5::VelocityGuidanceDirection selected;
  switch (key) {
    case 'w':
    case 'W':
      selected = x2::d5::VelocityGuidanceDirection::FORWARD;
      break;
    case 's':
    case 'S':
      selected = x2::d5::VelocityGuidanceDirection::BACKWARD;
      break;
    case 'a':
    case 'A':
      // 'a' is also the arm prefix.  It sets the left goal AND opens the arm window, so a+3..a+8
      // stay reachable while the mode is armed; consuming it alone would take them away.
      if (direction != nullptr) *direction = x2::d5::VelocityGuidanceDirection::LEFT;
      return VelocityGuidanceConsoleRoute::ARM_SET_DIRECTION;
    case 'd':
    case 'D':
      selected = x2::d5::VelocityGuidanceDirection::RIGHT;
      break;
    default:
      return VelocityGuidanceConsoleRoute::NORMAL;
  }
  if (direction != nullptr) *direction = selected;
  return VelocityGuidanceConsoleRoute::SET_DIRECTION;
}

const char *VelocityGuidanceDirectionName(x2::d5::VelocityGuidanceDirection direction)
{
  switch (direction) {
    case x2::d5::VelocityGuidanceDirection::FORWARD:
      return "forward";
    case x2::d5::VelocityGuidanceDirection::BACKWARD:
      return "backward";
    case x2::d5::VelocityGuidanceDirection::LEFT:
      return "left";
    case x2::d5::VelocityGuidanceDirection::RIGHT:
      return "right";
  }
  return "invalid";
}

bool GuidanceHandoverDue(bool latched, bool manager_active, int active_policy, bool trigger,
                         bool already_requested)
{
  // The endpoint is an automatic handover, not an operator switch: no velocity gate, exactly one
  // request per engagement, and only while the committed owner is a guided plan family.
  //
  // Both D5 families own the same lane and therefore reach the same endpoint: the guided reference
  // timeline is shared, so a flow engagement runs out of clip exactly when a diffusion engagement
  // does.  Before this gate named the flow family too, a flow episode kept the owner after its last
  // plan drained and the 100 ms action watchdog latched.  MEASURED 2026-10-21: a guided flow
  // engagement served its last action 9.18 s after handover (453-frame clip) and then latched
  // `action_stale (101 ms)` with no handover request in the log.
  if (latched || !manager_active) return false;
  // 4 = ActivePolicy::DIFFUSION_TRACKING, 5 = ActivePolicy::FLOW_TRACKING.  The literals keep this
  // helper ROS-free; hardware_runtime.h static_asserts that both match the ActivePolicy values.
  if (active_policy != 4 && active_policy != 5) return false;
  if (already_requested) return false;
  return trigger;
}

bool PostureRescueDue(double tilt_deg, double limit_deg)
{
  // 180 is the code default and means "no rescue trigger", so a configuration that never set the
  // key keeps the endpoint-only handover.
  if (!(limit_deg < 180.0)) return false;
  // A negative value means no tilt has been measured yet.  A rescue must never fire blind, and the
  // endpoint handover no longer depends on the tilt, so this cannot deadlock either.
  if (tilt_deg < 0.0) return false;
  return tilt_deg > limit_deg;
}

long long VaeHandoverFrame(int frame_count, double fps, double early_s)
{
  if (frame_count <= 0) return 0;
  const long long end_frame = static_cast<long long>(frame_count) - 1;  // last progressive frame
  long long early_frames = 0;
  if (early_s > 0.0 && fps > 0.0) early_frames = static_cast<long long>(early_s * fps + 0.5);
  const long long handover = end_frame - early_frames;
  return handover > 0 ? handover : 0;
}

bool VaeHandoverDue(long long clip_frame, long long handover_frame)
{
  return clip_frame >= handover_frame;
}

HandoverArmed ArmedHandoverLane(int active_policy, bool ppo_armed, bool vae_armed)
{
  if (active_policy == 1 && ppo_armed) return HandoverArmed::PPO_TRACKING;
  if (active_policy == 3 && vae_armed) return HandoverArmed::VAE_TRACKING;
  return HandoverArmed::NONE;
}

bool SimHarnessReleaseDue(bool sim_configured, bool observe_only, bool already_released,
                          bool vae_active, bool unique_step_accepted)
{
  if (!sim_configured) return false;   // robot configs never write the sim control file
  if (observe_only) return false;      // observe-only never releases the harness
  if (already_released) return false;  // one-shot per process
  if (vae_active && !unique_step_accepted) return false;
  return true;
}

DiffusionStateSource ClassifyDiffusionStateSource(bool sim_snapshot_declared,
                                                 bool hardware_root_state_declared)
{
  if (sim_snapshot_declared && hardware_root_state_declared) return DiffusionStateSource::CONFLICT;
  if (hardware_root_state_declared) return DiffusionStateSource::HARDWARE;
  if (sim_snapshot_declared) return DiffusionStateSource::SIMULATION;
  return DiffusionStateSource::NONE;
}

std::string DiffusionStateDeclarationRefusal(DiffusionStateSource source,
                                             bool hardware_lane_configured)
{
  switch (source) {
    case DiffusionStateSource::CONFLICT:
      return "diffusion_tracking cannot declare both a sim.diffusion snapshot and a "
             "hardware.root_state measured-state source";
    case DiffusionStateSource::NONE:
      return "diffusion_tracking requires an explicit measured-state declaration: "
             "hardware.root_state for a hardware launch, or a sim.diffusion snapshot for a "
             "simulation launch";
    case DiffusionStateSource::HARDWARE:
      if (!hardware_lane_configured) {
        return "diffusion_tracking on hardware requires the hardware.diffusion "
               "lane-configuration block";
      }
      return std::string();
    case DiffusionStateSource::SIMULATION:
      return std::string();
  }
  return "diffusion_tracking has an unknown measured-state declaration";
}

std::string DiffusionLaunchModeRefusal(int launch_mode, DiffusionStateSource source,
                                       bool simulation_measured_state)
{
  if (launch_mode == 0 && source == DiffusionStateSource::SIMULATION) {
    return "diffusion_tracking is refused in --hardware mode with only a sim.diffusion snapshot: "
           "a simulation state source can never authorise a hardware launch, declare "
           "hardware.root_state instead";
  }
  if (launch_mode == 1 && source == DiffusionStateSource::HARDWARE) {
    if (simulation_measured_state) {
      // Explicitly declared simulated-plant + measured-state rehearsal.
      return std::string();
    }
    return "diffusion_tracking with a hardware.root_state source is refused in --simulation mode: "
           "declare a sim.diffusion snapshot for a simulation launch, or declare "
           "sim.measured_state 'estimator' to run the simulator against the measured state";
  }
  return std::string();
}

bool HardwareStateRetryDue(const HardwareStateHandoverGate &gate, long long now_us,
                           long long min_interval_us)
{
  if (gate.accepted) return false;  // a consumed one-shot is never retried
  return HardwareStateCancelRetryDue(gate, now_us, min_interval_us);
}

bool HardwareStateCancelRetryDue(const HardwareStateHandoverGate &gate, long long now_us,
                                 long long min_interval_us)
{
  if (gate.last_attempt_us == 0) return true;
  return now_us - gate.last_attempt_us >= min_interval_us;
}

bool RecordHardwareStateAttempt(HardwareStateHandoverGate *gate, long long now_us, bool accepted)
{
  if (gate == nullptr) return false;
  gate->last_attempt_us = now_us;
  ++gate->attempts;
  if (!accepted) ++gate->refusals;
  gate->accepted = accepted;
  return accepted;
}

HardwareStateLossAction ClassifyHardwareStateLoss(bool latched, bool d5_owns_commands,
                                                  bool d5_preparing, bool state_failed,
                                                  bool already_requested)
{
  if (latched) return HardwareStateLossAction::NONE;
  if (already_requested) return HardwareStateLossAction::NONE;
  if (!state_failed) return HardwareStateLossAction::NONE;
  if (d5_owns_commands) return HardwareStateLossAction::HANDOVER_STANDING;
  if (d5_preparing) return HardwareStateLossAction::CANCEL_PREPARATION;
  return HardwareStateLossAction::NONE;
}

VaeMemberEvidence VaeMemberEvidenceOf(const VaeMemberPayload &member)
{
  // The motion identity is read from the member's own table, so a caller that binds a member's
  // reference cannot publish a different member's frame count or hash.
  VaeMemberEvidence evidence;
  evidence.contract_id = member.contract.contract_id;
  evidence.contract_sha256 = member.contract_sha256;
  evidence.motion_sha256 = member.motion_sha256;
  evidence.parity_sha256 = member.parity_sha256;
  evidence.endpoint = member.contract.endpoint;
  evidence.anchor_name = member.contract.anchor_name;
  evidence.anchor_source = member.contract.anchor_contract.orientation_source;
  evidence.deployment_measurement_requirement = member.contract.deployment_measurement_requirement;
  evidence.motion_frames = member.motion.frame_count();
  evidence.motion_fps = member.motion.fps();
  return evidence;
}
