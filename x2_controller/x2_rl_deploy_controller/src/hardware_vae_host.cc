// HardwareRuntime: the VAE lane as the host drives it.
//
// The member menu and manifest, recovery arming and handover, the observe-only session and the
// result evaluation.
//
// This is a partial-class split: every hardware_*.cc file in this package defines members of
// the one class declared in hardware_runtime.h.

#include "x2_rl_deploy_controller/hardware_runtime.h"
#include "x2_rl_deploy_controller/anchor_contract.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"
#include "x2_rl_deploy_controller/ort_value_guard.h"
#include "x2_rl_deploy_controller/runtime_policy_logic.h"
#include "x2_rl_deploy_controller/ort_policy_engine.h"
#include "x2_rl_deploy_controller/x2_kinematics.h"
#include "x2_rl_deploy_controller/frame_timing.h"
#include "x2_rl_deploy_controller/detail/hardware_runtime_internal.h"

#include <onnxruntime_cxx_api.h>

#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <sstream>
#include <thread>

// The receive diagnostics live in their own namespace; this translation unit names them
// directly.  These using-declarations are file-local.
using x2_rl_deploy_controller::CallbackTicket;
using x2_rl_deploy_controller::ReceiveDebug;
using x2_rl_deploy_controller::ReceiveCallbackProbe;
using x2_rl_deploy_controller::ReceiveSnapshot;
using x2_rl_deploy_controller::ReceiveTopic;
using x2_rl_deploy_controller::ReceiveTopicName;
using x2_rl_deploy_controller::SourceStampState;
using x2_rl_deploy_controller::TopicDiagnostics;
using x2_rl_deploy_controller::kReceiveTopicCount;

void HardwareRuntime::ArmRecovery()
{
  if (recovery_end_frame_ <= 0.0) {
    RCLCPP_WARN(this->get_logger(), "[recovery] cannot arm: no probed endpoint");
    return;
  }
  recovery_configured_ = true;
  recovery_triggered_ = false;
  // Reset handover state for this fresh tracking session.
  evidence_.Event("recovery_arm", "handover at frame " + std::to_string(recovery_early_frame_) +
                                      " blend=" + std::to_string(recovery_blend_s_));
}

bool HardwareRuntime::VaeRecoveryAvailable() const
{
  // The endpoint is the bundle's KNOWN clip length, so availability never depends on a probe
  // succeeding. A standing policy must exist to hand command ownership to.
  if (!vae_configured_ || cfg_.policy.path.empty()) return false;
  std::lock_guard<std::mutex> alock(vae_adapter_mutex_);
  return vae_active_motion_.frame_count() > 0;
}

void HardwareRuntime::ArmVaeRecovery()
{
  int frames = 0; double fps = 0.0;
  {
    std::lock_guard<std::mutex> alock(vae_adapter_mutex_);
    frames = vae_active_motion_.frame_count();
    fps = vae_active_motion_.fps();
  }
  if (frames <= 0) {
    RCLCPP_WARN(this->get_logger(), "[vae-recovery] cannot arm: the bundle has no motion frames");
    return;
  }
  const long long end_frame = static_cast<long long>(frames) - 1;  // last progressive frame index
  // Known-clip-length derivation (no ONNX probe): the same call the logic tests cover.
  vae_handover_frame_ = VaeHandoverFrame(frames, fps, cfg_.recovery.early_s);
  const long long early_frames = end_frame - vae_handover_frame_;
  vae_recovery_blend_s_ = cfg_.recovery.blend_s;
  vae_recovery_armed_ = true;
  recovery_triggered_ = false;
  // Reset handover state for this fresh VAE session.
  evidence_.Event("vae_recovery_arm", "handover at frame " + std::to_string(vae_handover_frame_) + " of " +
                                           std::to_string(frames) + " (early " + std::to_string(early_frames) +
                                           " frames) blend=" + std::to_string(vae_recovery_blend_s_));
  RCLCPP_INFO(this->get_logger(), "[vae-recovery] armed: handover at frame %lld of %d (%.2f s early), blend %.2f s",
              static_cast<long long>(vae_handover_frame_), frames, cfg_.recovery.early_s, vae_recovery_blend_s_);
}

bool HardwareRuntime::VaeRecoveryHandoverReady()
{
  if (!vae_recovery_armed_ || recovery_triggered_.load()) return false;
  long long frame = 0;
  if (vae_runner_ != nullptr && vae_runner_->motion() != nullptr) {
    frame = static_cast<long long>(vae_runner_->motion()->current_frame());
  } else {
    std::lock_guard<std::mutex> alock(vae_adapter_mutex_);
    frame = static_cast<long long>(vae_active_motion_.current_frame());
  }
  return VaeHandoverDue(frame, vae_handover_frame_);
}

bool HardwareRuntime::ExecuteVaeRecoveryHandover()
{
  if (!vae_recovery_armed_) return false;
  if (recovery_triggered_.exchange(true)) return false;  // exactly-once
  // The manager builds the handover context from the accepted VAE command and commits the
  // standing candidate before the predecessor is placed in standby.
  InvalidateVaeRequests();
  vae_reference_hold_ = false;
  std::string manager_error;
  if (!RequestManagerOwnership(policy_family_owner::kStandingPolicy, ActivePolicy::STANDING, &manager_error)) {
    RCLCPP_ERROR(this->get_logger(), "VAE recovery manager handover refused: %s", manager_error.c_str());
    return false;
  }
  tracking_ref_seq_ = -1;
  recovery_switch_seq_ = accepted_action_seq_.load();
  recovery_switch_us_ = NowUs();
  mode_ = Mode::RL_BLEND;
  vae_recovery_armed_ = false;
  evidence_.Event("vae_recovery_handover",
                  "vae->standing frame=" + std::to_string(vae_handover_frame_) +
                      " blend=" + std::to_string(vae_recovery_blend_s_));
  RCLCPP_INFO(this->get_logger(), "[vae-recovery] handover to the standing policy at frame %lld (blend %.2f s)",
              static_cast<long long>(vae_handover_frame_), vae_recovery_blend_s_);
  return true;
}

void HardwareRuntime::OpenVaeMemberMenu(bool with_recovery)
{
  bool vae_clip_midplay = false;
  {
    std::lock_guard<std::mutex> alock(vae_adapter_mutex_);
    vae_clip_midplay = active_policy_.load() == ActivePolicy::VAE_TRACKING &&
                       !vae_active_motion_.at_endpoint();
  }
  const VaeEngagement verdict = ClassifyVaeMenuOpen(
      observe_only_, vae_configured_ && vae_encoder_session_ && vae_decoder_session_, safety_.latched(),
      mode_ == Mode::RL_BLEND, mode_ == Mode::RL_ACTIVE, static_cast<int>(active_policy_.load()),
      (joint_default_runner_ != nullptr && joint_default_runner_->joint_default_complete()), vae_clip_midplay);
  if (verdict != VaeEngagement::ENGAGE_FRESH_ENGAGEMENT &&
      verdict != VaeEngagement::ENGAGE_STANDING_SWITCH &&
      verdict != VaeEngagement::ENGAGE_VAE_RESTART) {
    RCLCPP_WARN(this->get_logger(), "VAE member menu refused: %s", VaeEngagementName(verdict));
    return;
  }
  if (vae_bundle_.member_count() <= 0) {
    RCLCPP_WARN(this->get_logger(), "VAE member menu refused: bundle has no members");
    return;
  }
  menu_open_ = true;
  menu_with_recovery_ = with_recovery;
  menu_buffer_.clear();
  PrintVaeMemberMenu();
  evidence_.Event("vae_menu_open",
                  "policy_id=" + vae_bundle_.contract.policy_id +
                      " policy=" + vae_policy_name_ +
                      " members=" + std::to_string(vae_bundle_.member_count()) +
                      " request=" + (with_recovery ? "a+6" : "a+4"));
}

void HardwareRuntime::EchoMenuInput()
{
  // Shared by the VAE member picker and the D5 guidance reference picker.
  // '\r' returns to column 0 and ESC[K erases the line, so editing the buffer (backspace) or
  // redrawing can never leave stale trailing characters on screen.
  std::fprintf(stdout, "\r\x1b[K> %s", menu_buffer_.c_str());
  std::fflush(stdout);
}

void HardwareRuntime::PrintVaeMemberMenu()
{
  // Orphan the active prompt line before a redraw so '?' never appends to the input line.
  std::fprintf(stdout, "\r\x1b[K");
  const std::string policy_name = vae_policy_name_.empty() ? vae_bundle_.contract.policy_id : vae_policy_name_;
  std::fprintf(stdout, "reference motions: %s  (a+4 = hold at end, a+6 = hand over)\n", policy_name.c_str());
  for (int index = 0; index < vae_bundle_.member_count(); ++index) {
    const VaeMemberPayload *member = vae_bundle_.SelectedMember(index);
    if (member == nullptr) continue;
    const double fps = member->motion.fps();
    const double seconds = fps > 0.0 ? static_cast<double>(member->motion.frame_count()) / fps : 0.0;
    std::fprintf(stdout, "  %s: %s (%.1f s)\n", VaeMemberRid(index).c_str(),
                 member->teacher_id.c_str(), seconds);
  }
  std::fprintf(stdout, "select r<id> + Enter  |  empty Enter cancels  |  0/1 stop  |  ? redraw\n");
  EchoMenuInput();
}

void HardwareRuntime::RequestVaePolicy(int member_index, bool with_recovery)
{
  bool vae_clip_midplay = false;
  {
    std::lock_guard<std::mutex> alock(vae_adapter_mutex_);
    vae_clip_midplay = active_policy_.load() == ActivePolicy::VAE_TRACKING &&
                       !vae_active_motion_.at_endpoint();
  }
  const VaeEngagement engagement = ClassifyVaeEngagement(
      observe_only_, vae_configured_ && vae_encoder_session_ && vae_decoder_session_, safety_.latched(),
      mode_ == Mode::RL_BLEND, mode_ == Mode::RL_ACTIVE, static_cast<int>(active_policy_.load()),
      (joint_default_runner_ != nullptr && joint_default_runner_->joint_default_complete()), with_recovery, VaeRecoveryAvailable(), vae_clip_midplay);
  if (engagement != VaeEngagement::ENGAGE_FRESH_ENGAGEMENT &&
      engagement != VaeEngagement::ENGAGE_STANDING_SWITCH &&
      engagement != VaeEngagement::ENGAGE_VAE_RESTART) {
    // Nothing below this point runs: the menu is already closed and the operator can re-arm
    // after a commit-time refusal.
    std::string detail = VaeEngagementName(engagement);
    if (engagement == VaeEngagement::REFUSE_AUTO_RECOVERY) {
      int refused_clip_frames = 0;
      {
        std::lock_guard<std::mutex> alock(vae_adapter_mutex_);
        refused_clip_frames = vae_active_motion_.frame_count();
      }
      detail += " (handover unavailable: bundle=" + std::string(vae_configured_ ? "loaded" : "not loaded") +
                ", clip_frames=" + std::to_string(refused_clip_frames) +
                ", standing_policy=" + (cfg_.policy.path.empty() ? std::string("not configured") : cfg_.policy.path) +
                ")";
    }
    RCLCPP_WARN(this->get_logger(), "VAE policy request refused: %s", detail.c_str());
    evidence_.Event("vae_engagement_refused", detail + (with_recovery ? " (a+6)" : " (a+4)"));
    return;
  }
  if (RefuseSameOwnerVaeRestart(policy_manager_ != nullptr && PolicyFamilyIdFromOwner(policy_manager_->owner()) == PolicyFamilyId::VAE_TRACKING,
                                engagement)) {
    const std::string detail =
        "same-owner VAE member restart refused before mutation; leave VAE for standing, then re-engage";
    RCLCPP_ERROR(this->get_logger(), "[VAE] %s", detail.c_str());
    evidence_.Event("vae_engagement_refused", detail);
    return;
  }
  // Mid-RL switch from standing keeps the same near-stillness gate (and generation
  // invalidation) the PPO lanes use; a refusal changes nothing.
  double ang = 0.0, leg = 0.0;
  if ((engagement == VaeEngagement::ENGAGE_STANDING_SWITCH ||
       engagement == VaeEngagement::ENGAGE_VAE_RESTART) && !SwitchVelocityGateOk(&ang, &leg)) {
    RCLCPP_WARN(this->get_logger(),
                "VAE switch refused: robot not near-still (gyro %.3f rad/s > %.3f or leg joint vel %.3f rad/s > "
                "%.3f) - the standing policy keeps running",
                ang, cfg_.safety.switch_ang_vel_max, leg, cfg_.safety.switch_joint_vel_max);
    evidence_.Event("policy_switch_refused",
                    std::string(engagement == VaeEngagement::ENGAGE_VAE_RESTART ? "vae_tracking->vae_tracking" :
                                                                           "standing->vae_tracking") +
                        " gyro=" + std::to_string(ang) + " leg_vel=" + std::to_string(leg));
    return;
  }
  // The pre-RL JOINT_DEFAULT preparation must hold the bundle's nominal pose; the check is
  // explicit rather than silently reusing the standing defaults.
  std::string compatibility_error;
  if (!ValidateVaeJointDefaultCompatibility(&compatibility_error)) {
    RCLCPP_ERROR(this->get_logger(), "VAE engagement refused: %s", compatibility_error.c_str());
    evidence_.Event("vae_engagement_refused", compatibility_error);
    return;
  }
  // Measured pose and last published gains for the engagement blend, in the bundle's own
  // joint order. The bundle's action scales and PD gains are applied by the pipeline from
  // vae_metadata_ x ActiveGainMultiplier; the standing policy's gains are never substituted.
  Eigen::Quaternionf robot_anchor = Eigen::Quaternionf::Identity();
  {
    std::string anchor_error;
    if (!ReadTrackingAnchorOrientation(vae_bundle_.contract.anchor_contract, &robot_anchor, &anchor_error)) {
      RCLCPP_WARN(this->get_logger(), "VAE engagement refused: %s", anchor_error.c_str());
      return;
    }
  }
  // Entry: bind the operator's committed member to a fresh active-motion copy, then capture
  // one yaw-only alignment between the robot's anchor and the authored first frame and reset
  // the reference clock and the per-engagement step tokens.
  int engaged_frames = 0; double engaged_fps = 0.0;
  if (member_index < 0 || member_index >= vae_bundle_.member_count()) {
    RCLCPP_ERROR(this->get_logger(), "VAE engagement refused: member index %d is out of range", member_index);
    evidence_.Event("vae_engagement_refused", "member index out of range: " + std::to_string(member_index));
    return;
  }
  const VaeMemberPayload *selected_member = vae_bundle_.SelectedMember(member_index);
  if (selected_member == nullptr) {
    RCLCPP_ERROR(this->get_logger(), "VAE engagement refused: bundle has no members");
    evidence_.Event("vae_engagement_refused", "bundle has no members");
    return;
  }
  {
    std::lock_guard<std::mutex> alock(vae_adapter_mutex_);
    vae_active_motion_ = selected_member->motion;
    engaged_frames = vae_active_motion_.frame_count();
    engaged_fps = vae_active_motion_.fps();
    if (!vae_adapter_.Begin(robot_anchor, &compatibility_error)) {
      RCLCPP_ERROR(this->get_logger(), "VAE engagement refused: %s", compatibility_error.c_str());
      return;
    }
    vae_step_clock_.Reset();
    vae_last_request_us_ = 0;
  }
  // The committed member is now the one this run plays, so the manifest names it: the evidence
  // files must agree with the vae_menu_select event for the same commit.
  PublishVaeMemberManifest(*selected_member);
  // A new pick replaces any previous VAE session, including an arm that was waiting for a
  // shadow result at the endpoint. The selected request re-arms it below only when requested.
  vae_recovery_armed_ = false;
  {
    std::lock_guard<std::mutex> lock(obs_mutex_);
    vae_request_pending_ = false;
    vae_duplicate_trace_pending_ = false;
  }
  if (vae_runner_ == nullptr || !vae_runner_->RebindMotion(selected_member->motion, &compatibility_error)) {
    RCLCPP_ERROR(this->get_logger(), "VAE manager motion rebind refused: %s", compatibility_error.c_str());
    return;
  }
  vae_runner_->SetRobotAnchor(robot_anchor);
  std::string manager_error;
  if (!RequestManagerOwnership(PolicyFamilyOwnerName(PolicyFamilyId::VAE_TRACKING), ActivePolicy::VAE_TRACKING, &manager_error)) {
    RCLCPP_WARN(this->get_logger(), "VAE policy manager request refused: %s", manager_error.c_str());
    return;
  }
  prev_action_.setZero();
  prev_action_valid_ = false;
  accepted_action_seq_ = -1;
  // Simulation wrapper: pin the authored start frame before the first action can be accepted.
  vae_reference_hold_ = sim_configured_ && cfg_.sim.settle_s > 0.0 && !sim_harness_released_.load();
  vae_runner_->SetReferenceHeld(vae_reference_hold_);
  mode_ = Mode::RL_BLEND;
  const std::string engaged_member = " member " + std::to_string(member_index) + " rid=" +
                                     VaeMemberRid(member_index) + " (" + selected_member->teacher_id + ")";
  evidence_.Event("request", "vae_tracking_policy" + engaged_member);
  RCLCPP_INFO(this->get_logger(),
              "[RL] VAE tracking policy engaged: %s%s, %d frames at %.0f fps, final-reference hold%s",
              vae_policy_name_.c_str(), engaged_member.c_str(), engaged_frames, engaged_fps,
              (engagement == VaeEngagement::ENGAGE_STANDING_SWITCH ||
               engagement == VaeEngagement::ENGAGE_VAE_RESTART) ? ", short switch blend" : "");
  // a+6 (or `recovery.enabled`) arms the shadow handover for this engagement. Armed only after
  // the engagement is live, so a refused or failed engagement never leaves a handover armed.
  if (with_recovery || cfg_.recovery.enabled) ArmVaeRecovery();
}

bool HardwareRuntime::VaeReferenceHeld() const { return vae_reference_hold_.load(); }

void HardwareRuntime::InvalidateVaeRequests()
{
  // No outstanding request implies no handover arming: every path that invalidates the lane's
  // requests (operator stop, latch, policy switch, handover) also drops the VAE arm flag, so a
  // stale arming can never survive into the next engagement.
  vae_recovery_armed_ = false;
  {
    std::lock_guard<std::mutex> alock(vae_adapter_mutex_);
    vae_step_clock_.Reset();
    vae_last_request_us_ = 0;
  }
  std::lock_guard<std::mutex> lock(obs_mutex_);
  vae_request_pending_ = false;
  vae_pending_request_ = VaeInferenceRequest{};
  vae_duplicate_trace_pending_ = false;
}

void HardwareRuntime::PublishVaeMemberManifest(const VaeMemberPayload &member)
{
  const VaeMemberEvidence member_evidence = VaeMemberEvidenceOf(member);
  evidence_.SetManifestField("vae_contract_id", member_evidence.contract_id);
  evidence_.SetManifestField("vae_contract_sha256", member_evidence.contract_sha256);
  evidence_.SetManifestField("vae_motion_sha256", member_evidence.motion_sha256);
  evidence_.SetManifestField("vae_parity_sha256", member_evidence.parity_sha256);
  evidence_.SetManifestField("vae_motion_frames", std::to_string(member_evidence.motion_frames));
  evidence_.SetManifestField("vae_reference_fps", std::to_string(member_evidence.motion_fps));
  evidence_.SetManifestField("vae_endpoint", member_evidence.endpoint);
  evidence_.SetManifestField("vae_anchor", member_evidence.anchor_name);
  evidence_.SetManifestField("vae_anchor_source", member_evidence.anchor_source);
  evidence_.SetManifestField("vae_deployment_measurement_requirement",
                             member_evidence.deployment_measurement_requirement);
}

bool HardwareRuntime::EnsureVaeObserveOnlySession(std::string *error)
{
  if (vae_diagnostic_started_) return true;
  if (!vae_configured_ || !vae_encoder_session_ || !vae_decoder_session_) {
    if (error) *error = "selected VAE bundle is not loaded";
    return false;
  }
  // Observe-only arms the same adapter and inference path the command lane uses, with an
  // explicitly hypothetical previous-action history (zeroed here, then the accepted
  // diagnostic actions). No publisher is constructed, no harness file is written and the mode
  // stays OBSERVE_ONLY.
  Eigen::Quaternionf robot_anchor = Eigen::Quaternionf::Identity();
  {
    if (!ReadTrackingAnchorOrientation(vae_bundle_.contract.anchor_contract, &robot_anchor, error)) return false;
  }
  int observe_frames = 0;
  const VaeMemberPayload *bound_member = nullptr;
  {
    std::lock_guard<std::mutex> alock(vae_adapter_mutex_);
    bound_member = vae_bundle_.SelectedMember(0);
    if (bound_member != nullptr) vae_active_motion_ = bound_member->motion;
    observe_frames = vae_active_motion_.frame_count();
    if (!vae_adapter_.Begin(robot_anchor, error)) return false;
    vae_step_clock_.Reset();
    vae_last_request_us_ = 0;
  }
  // The diagnostic session binds member 0 itself (the operator menu is refused in observe-only),
  // so the manifest follows the member actually bound.
  if (bound_member != nullptr) PublishVaeMemberManifest(*bound_member);
  {
    std::lock_guard<std::mutex> lock(obs_mutex_);
    vae_request_pending_ = false;
    vae_duplicate_trace_pending_ = false;
  }
  if (vae_runner_ == nullptr || bound_member == nullptr ||
      !vae_runner_->RebindMotion(bound_member->motion, error)) return false;
  vae_runner_->SetRobotAnchor(robot_anchor);
  std::string manager_error;
  if (!RequestManagerOwnership(PolicyFamilyOwnerName(PolicyFamilyId::VAE_TRACKING), ActivePolicy::VAE_TRACKING, &manager_error)) {
    if (error != nullptr) *error = manager_error;
    return false;
  }
  prev_action_.setZero();
  prev_action_valid_ = false;
  accepted_action_seq_ = -1;
  vae_diagnostic_started_ = true;
  evidence_.Event("vae_observe_only", "diagnostic VAE session: " + vae_policy_name_ + " (" +
                                            std::to_string(observe_frames) +
                                            " frames, no publishers, no harness write)");
  RCLCPP_INFO(this->get_logger(),
              "[observe-only] VAE diagnostic session armed: %s (%d frames, final-reference hold); "
              "no command publishers, no harness release, activation keys refused",
              vae_policy_name_.c_str(), observe_frames);
  return true;
}

bool HardwareRuntime::EvaluateVaeResult(const InferenceResult &result, VaeStepVerdict *verdict, std::string *error)
{
  if (verdict == nullptr) {
    if (error) *error = "VAE step verdict output is null";
    return false;
  }
  if (!result.valid || !result.has_vae_request || result.policy != ActivePolicy::VAE_TRACKING) {
    if (error) *error = "result is not a VAE inference result";
    return false;
  }
  VaeStepResult step;
  step.policy_id = result.vae_policy_id;
  step.model_id = result.vae_model_id;
  step.contract_id = result.vae_contract_id;
  step.engagement_generation = result.engagement_generation;
  step.policy_step_token = result.policy_step_token;
  step.reference_frame = result.reference_frame;
  step.source_time_us = result.vae_source_time_us;
  step.action.assign(result.action.data(), result.action.data() + result.action.size());

  VaeStepVerdict local;
  {
    std::lock_guard<std::mutex> alock(vae_adapter_mutex_);
    local = AcceptVaeStepResult(&vae_step_clock_, &vae_active_motion_, vae_bundle_.contract,
                                engagement_generation_.load(), step, !VaeReferenceHeld());
  }
  *verdict = local;

  const bool rejection = !VaeStepOutcomeCommandsAction(local.outcome);
  const bool report = local.outcome == VaeStepOutcome::ACCEPTED_UNIQUE_STEP || rejection ||
                      (local.outcome == VaeStepOutcome::ACCEPTED_DUPLICATE_STEP && vae_duplicate_trace_pending_);
  // Attribution: the worker reports "inference_succeeded"; this record states what the control
  // path did with that result. Every accepted unique step and every rejection is reported; the
  // 500 Hz repeat of the step in force is reported once per accepted step.
  vae_duplicate_trace_pending_ = local.outcome == VaeStepOutcome::ACCEPTED_UNIQUE_STEP;
  if (inference_trace_.enabled() && report) {
    try {
      InferenceTraceRecord record;
      record.assembly_mono_us = NowUs();
      record.consumed_mono_us = record.assembly_mono_us;
      record.inference_seq = result.seq;
      record.engagement_generation = result.engagement_generation;
      record.source_generation = engagement_generation_.load();
      record.source_provenance_valid = result.engagement_generation == engagement_generation_.load();
      record.policy = named_policy_mode_ ? selected_policy_spec_.name : ActivePolicyName(ActivePolicy::VAE_TRACKING);
      record.policy_family = "vae_tracking";
      record.policy_model_sha256 = vae_policy_model_sha256_;
      record.policy_contract_json = vae_policy_contract_json_;
      record.outcome = std::string("vae_") + VaeStepOutcomeName(local.outcome);
      record.outcome_detail = "control-path acceptance of the VAE policy step";
      record.acceptance = VaeStepOutcomeName(local.outcome);
      record.has_vae_request = true;
      record.policy_step_token = step.policy_step_token;
      record.reference_frame = step.reference_frame;
      record.source_time_us = step.source_time_us;
      if (local.clock_before >= 0) record.accepted_clock_before = static_cast<uint64_t>(local.clock_before);
      if (local.clock_after >= 0) record.accepted_clock_after = static_cast<uint64_t>(local.clock_after);
      record.raw_action = step.action;
      inference_trace_.Enqueue(record);
    } catch (...) {
      inference_trace_.CaptureError();
    }
  }
  if (local.endpoint_event) {
    evidence_.Event("vae_endpoint", "authored final reference frame " + std::to_string(local.clock_before) +
                                         " held; inference continues in closed loop");
    RCLCPP_INFO(this->get_logger(),
                "[RL] VAE motion reached its authored final reference frame %d: holding it and continuing "
                "closed-loop inference (no action freeze, no velocity zeroing, no wrap)",
                local.clock_before);
  }
  if (VaeStepOutcomeCommandsAction(local.outcome)) {
    if (error) error->clear();
    return true;
  }
  if (error) {
    *error = std::string(VaeStepOutcomeName(local.outcome)) + " (generation " +
             std::to_string(step.engagement_generation) + ", token " + std::to_string(step.policy_step_token) +
             ", reference frame " + std::to_string(step.reference_frame) + ")";
  }
  return false;
}
