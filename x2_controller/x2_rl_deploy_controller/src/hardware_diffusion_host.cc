// HardwareRuntime: the D5 diffusion lane as the host drives it.
//
// Lane preload and lifecycle, the startup request, the guidance reference menu, the endpoint
// handover and the diffusion sensor snapshot.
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

// The helpers the split moved out of this file live in one detail header; this
// translation unit names the ones it uses.
using x2::detail::JointDefaultPoseMatches;

bool HardwareRuntime::PreloadDiffusionLane(std::string *error)
{
  if (!diffusion_payload_.closure_verified) {
    if (error) *error = "the D5 closure is not loaded";
    return false;
  }
  if (diffusion_lane_ != nullptr && (diffusion_lane_->preloaded() || diffusion_lane_->started())) {
    if (error) error->clear();
    return true;
  }
  if (diffusion_lane_ != nullptr) {
    diffusion_retired_lanes_.clear();
    diffusion_retired_lanes_.push_back(std::move(diffusion_lane_));
  }
  auto lane = std::make_unique<DiffusionControllerLane>();
  std::string lane_error;
  if (!lane->Configure(&diffusion_payload_, diffusion_lane_config_, &lane_error)) {
    if (error) *error = "D5 lane configuration rejected: " + lane_error;
    evidence_.Event("diffusion_lane_refused", lane_error);
    return false;
  }
  if (!lane->Preload(&lane_error)) {
    if (error) *error = "D5 startup preload rejected: " + lane_error;
    evidence_.Event("diffusion_startup_preload_refused", lane_error);
    return false;
  }
  diffusion_lane_ = std::move(lane);
  evidence_.Event("diffusion_startup_preloaded", "encoder, decoder and planner worker ready");
  return true;
}

bool HardwareRuntime::EnsureDiffusionLane(std::string *error)
{
  if (!diffusion_payload_.closure_verified) {
    if (error) *error = "the D5 closure is not loaded";
    return false;
  }
  if (diffusion_lane_ != nullptr && diffusion_lane_->started()) return true;
  if (diffusion_lane_ == nullptr || !diffusion_lane_->preloaded()) {
    if (!PreloadDiffusionLane(error)) return false;
  }
  std::string lane_error;
  if (!diffusion_lane_->Start(&lane_error)) {
    if (error) *error = "D5 lane start rejected: " + lane_error;
    evidence_.Event("diffusion_lane_refused", lane_error);
    return false;
  }
  return true;
}

void HardwareRuntime::StopDiffusionLane(const std::string &reason)
{
  if (diffusion_lane_ == nullptr) return;
  InvalidateDiffusionCommands();
  diffusion_reference_active_ = false;
  std::string cleanup_error;
  const bool cleaned = diffusion_lane_->Release(&cleanup_error);
  evidence_.Event("diffusion_lane_stopped",
                  reason + (cleaned ? " (worker reaped)" : " (cleanup unconfirmed: " + cleanup_error + ")"));
  RCLCPP_INFO(this->get_logger(), "[D5] lane stopped: %s%s", reason.c_str(),
              cleaned ? "" : " (worker cleanup unconfirmed)");
}

bool HardwareRuntime::CancelDiffusionPreparation(std::string* error)
{
  if (policy_manager_ == nullptr) {
    if (error != nullptr) *error = "the policy manager is not configured";
    return false;
  }
  // The manager cancels its warming successor and asks the D5 runner to leave the preparation.
  // It refuses for the current owner, so a standing predecessor keeps command output, and the
  // runner's own cancellation epoch discards a Prepare that was still in flight.
  const std::string plan_owner = PolicyFamilyOwnerName(PolicyFamilyIdFromCatalog(selected_policy_spec_.family));
  std::lock_guard<std::mutex> lock(policy_manager_mutex_);
  return policy_manager_->CancelWarming(plan_owner, StandbyReason::kRequested, error);
}

void HardwareRuntime::HandleDiffusionReset()
{
  // Report and latch exactly once: the owner path keeps routing D5 cycles until shutdown, and the
  // lane is already stopped and the stop already latched after the first call.
  if (diffusion_reset_handled_.exchange(true)) return;
  const std::string reason = diffusion_lane_ != nullptr && !diffusion_lane_->reset_reason().empty()
                                 ? diffusion_lane_->reset_reason()
                                 : std::string("simulator reset");
  // Owner path: suppress dispatch, clear history/pending work, close and reap the exact worker.
  StopDiffusionLane(reason);
  // Existing fail-closed stop/damping shell only.  The reset path deliberately selects NO
  // replacement policy and never re-prepares the lane: an automatic return to the standing
  // policy would be a new recovery, which the frozen contract forbids.  The operator must act
  // explicitly (restart the run, then 'a'+'3' for standing or 'a'+'7' for a fresh D5 bootstrap).
  evidence_.Event("diffusion_reset", reason + " (latched; explicit operator action required)");
  EnterLatchedDamping("diffusion_reset", reason);
}

void HardwareRuntime::OpenGuidanceReferenceMenu()
{
  const auto refuse = [this](const std::string &reason) {
    RCLCPP_WARN(this->get_logger(), "D5 guidance reference menu refused: %s", reason.c_str());
    evidence_.Event("guidance_menu_refused", reason);
  };
  // The bundle is checked first: "no references installed" must not be reported as a policy-state
  // problem, and an old bundle without the optional list keeps its a+7 path untouched.
  if (!diffusion_configured_) {
    refuse("no diffusion bundle is selected (--tracking-policy <name>)");
    return;
  }
  // The guided episode is conditioned on reference frame zero and never runs the reference VAE
  // rollout, so it needs the zero-filled history the plan requires; refuse it here instead of
  // letting the lane refuse a preparation the operator already chose.  The lane configuration
  // carries the value of whichever state source this launch declared.
  if (!diffusion_lane_config_.zero_fill_history && !diffusion_lane_config_.history_injection) {
    refuse("a guided engagement needs a zero-filled history (history_init: zero_fill) or an "
           "injected reference history (history_init: encode_reference)");
    return;
  }
  // Standing-only admission (plan section 2): the standing policy must be the current owner, no
  // handover may be in progress, and a latched safety fault refuses. Opening mutates nothing.
  const bool standing_owns =
      mode_ == Mode::RL_ACTIVE && active_policy_.load() == ActivePolicy::STANDING;
  const GuidanceMenuVerdict verdict =
      ClassifyGuidanceMenuOpen(observe_only_, !guidance_references_.empty(), safety_.latched(),
                               mode_ == Mode::RL_BLEND, standing_owns);
  if (verdict != GuidanceMenuVerdict::OPEN) {
    refuse(GuidanceMenuVerdictText(verdict));
    return;
  }
  menu_open_ = true;
  menu_with_recovery_ = false;
  guidance_menu_ = true;
  menu_buffer_.clear();
  PrintGuidanceReferenceMenu();
  evidence_.Event("guidance_menu_open",
                  "policy=" + diffusion_policy_name_ +
                      " references=" + std::to_string(guidance_references_.size()) + " request=a+8");
}

void HardwareRuntime::PrintGuidanceReferenceMenu()
{
  // Orphan the active prompt line before a redraw so '?' never appends to the input line.
  std::fprintf(stdout, "\r\x1b[K");
  std::fprintf(stdout, "guided reference motions: %s  (a+8 = guided plan from standing)\n",
               diffusion_policy_name_.c_str());
  for (std::size_t index = 0; index < guidance_references_.size(); ++index) {
    const x2::d5::LoadedGuidanceReference &loaded = guidance_references_[index];
    const std::size_t frames = loaded.reference.frames.size();
    const double seconds = loaded.reference.control_hz > 0.0
                               ? static_cast<double>(frames) / loaded.reference.control_hz
                               : 0.0;
    std::fprintf(stdout, "  %s: %s, member %s (%zu frames, %.1f s)\n",
                 VaeMemberRid(static_cast<int>(index)).c_str(), loaded.display_id.c_str(),
                 loaded.member_id.c_str(), frames, seconds);
  }
  std::fprintf(stdout, "select r<id> + Enter  |  empty Enter cancels  |  0/1 stop  |  ? redraw\n");
  EchoMenuInput();
}

bool HardwareRuntime::SelectGuidanceReference(const std::string &token)
{
  // Keyboard thread. The lane copies the table, so this list stays the menu's own source; the
  // preparation is only queued afterwards, and the standing policy keeps command ownership until
  // the manager accepts the first guided action.
  int index = -1;
  std::string parse_error;
  // The menu's byte classifier accepts only `r`, digits, Enter, backspace, `?` and the `0`/`1` stop
  // keys, and the guidance token parser already consumes the digits after `r`, so a frame index
  // cannot be typed here.  The start frame comes from `history_start_frame` in the configuration;
  // a console prompt needs its own input phase and is not wired yet.
  const std::string reference_token = token;
  const std::string frame_text;
  if (!ParseVaeMemberRid(reference_token, static_cast<int>(guidance_references_.size()), &index, &parse_error)) {
    RCLCPP_WARN(this->get_logger(), "unknown guidance reference id '%s'", token.c_str());
    evidence_.Event("guidance_menu_unknown", "buffer=" + token);
    return false;
  }
  if (diffusion_lane_ == nullptr) {
    RCLCPP_WARN(this->get_logger(), "the D5 lane is not prepared; no guidance reference can be selected");
    evidence_.Event("guidance_menu_refused", "the D5 lane is not prepared");
    return false;
  }
  std::string lane_error;
  // A velocity selection is mutually exclusive with a keyframe one, and the lane refuses the
  // second install.  Choosing a reference here means the operator switched to a+8, so the a+9
  // intent is dropped first; a clear that declines (a preparation in flight) leaves the lane
  // refusal below as the honest answer.
  ClearVelocitySelection("a+8 reference selection");
  if (!diffusion_lane_->ConfigureGuidance(guidance_references_[index].reference, &lane_error)) {
    RCLCPP_WARN(this->get_logger(), "the D5 lane refused the guidance selection: %s", lane_error.c_str());
    evidence_.Event("guidance_menu_refused", lane_error);
    return false;
  }
  // The injected history is encoded from this member's own motion table, so hand it to the lane with
  // the reference it belongs to.  A mode that needs it refuses without it.
  diffusion_lane_->SetMemberMotionBytes(guidance_references_[index].member_motion_bytes);
  if (diffusion_lane_->history_injection()) {
    const int frames = static_cast<int>(guidance_references_[index].reference.frames.size());
    const int max_frame = frames - (x2::d5::kBootstrapPairs + 1);
    int start_frame = diffusion_lane_config_.history_start_frame;
    if (!frame_text.empty()) {
      char *end = nullptr;
      const long value = std::strtol(frame_text.c_str(), &end, 10);
      if (end == nullptr || *end != '\0' || value < 0 || value > 1000000L) {
        RCLCPP_WARN(this->get_logger(), "start frame '%s' is not a frame index", frame_text.c_str());
        evidence_.Event("guidance_menu_refused", "bad start frame: " + frame_text);
        return false;
      }
      start_frame = static_cast<int>(value);
    }
    if (max_frame < 0 || start_frame > max_frame) {
      RCLCPP_WARN(this->get_logger(),
                  "start frame %d needs frames %d..%d of a %d-frame reference; the largest is %d",
                  start_frame, start_frame, start_frame + x2::d5::kBootstrapPairs + 1, frames,
                  max_frame);
      evidence_.Event("guidance_menu_refused", "start frame out of range: " +
                                                    std::to_string(start_frame));
      return false;
    }
    diffusion_lane_config_.history_start_frame = start_frame;
    diffusion_lane_->SetHistoryStartFrame(start_frame);
    evidence_.Event("history_start_frame", std::to_string(start_frame));
    std::fprintf(stdout,
                 "injected history: reference frames %d..%d are the history, the plan starts at %d "
                 "of %d\n",
                 start_frame, start_frame + x2::d5::kBootstrapPairs - 1,
                 start_frame + x2::d5::kBootstrapPairs, frames);
    std::fflush(stdout);
  }
  RCLCPP_INFO(this->get_logger(),
              "[D5] guidance reference '%s' selected (member %s, %zu frames): the standing policy "
              "keeps command ownership until the manager accepts the first guided action",
              token.c_str(), guidance_references_[index].member_id.c_str(),
              guidance_references_[index].reference.frames.size());
  evidence_.Event("guidance_menu_select",
                  "id=" + token + " member_id=" + guidance_references_[index].member_id +
                      " frames=" + std::to_string(guidance_references_[index].reference.frames.size()));
  return true;
}

void HardwareRuntime::RequestGuidedPreparation()
{
  // Keyboard thread: cheap checks and one atomic queue write, so '0'/'1' keep stop priority. The
  // lane already carries the selected table; the queue only says "prepare". The admission rules
  // are re-applied on the owner thread, which is where the state can have changed.
  const auto refuse = [this](const std::string &reason) {
    RCLCPP_WARN(this->get_logger(), "D5 guided preparation refused: %s", reason.c_str());
    evidence_.Event("diffusion_engagement_refused", reason);
  };
  if (diffusion_lane_ == nullptr || !diffusion_lane_->guidance_selected()) {
    refuse("no guidance reference is selected");
    return;
  }
  if (diffusion_request_.load() != x2::d5::DiffusionStartupRequest::NONE) {
    refuse("a D5 lifecycle request is already queued");
    return;
  }
  diffusion_request_.store(x2::d5::DiffusionStartupRequest::PREPARE_BOOTSTRAP);
  RCLCPP_INFO(this->get_logger(), "[D5] guided preparation queued for the owner thread");
}

void HardwareRuntime::ClearGuidanceSelection(const char *reason)
{
  if (diffusion_lane_ == nullptr) return;
  if (!diffusion_lane_->guidance_selected()) return;
  // A preparation in flight is owned by the runner's own thread, which is inside the lane's
  // preparation call: the lane drops the selection from its own Standby (standing handover,
  // reset) or when the refusal is retried after the preparation ends.
  if (diffusion_warm_pending_.load(std::memory_order_acquire)) {
    RCLCPP_WARN(this->get_logger(), "guidance selection kept: a D5 preparation is pending (%s)",
                reason);
    return;
  }
  std::string lane_error;
  if (!diffusion_lane_->ClearGuidance(&lane_error)) {
    RCLCPP_WARN(this->get_logger(), "the D5 lane did not clear its guidance selection: %s",
                lane_error.c_str());
    evidence_.Event("guidance_clear_failed", lane_error);
    return;
  }
  RCLCPP_INFO(this->get_logger(), "[D5] guidance selection cleared (%s)", reason);
  evidence_.Event("guidance_clear", reason);
}

void HardwareRuntime::ClearVelocitySelection(const char *reason)
{
  if (diffusion_lane_ == nullptr) return;
  if (!diffusion_lane_->velocity_guidance_selected()) return;
  // The same rule as the keyframe selection: a preparation in flight is owned by the runner's
  // thread, which is inside the lane's preparation call, so this declines instead of racing it.
  if (diffusion_warm_pending_.load(std::memory_order_acquire)) {
    RCLCPP_WARN(this->get_logger(), "velocity selection kept: a D5 preparation is pending (%s)",
                reason);
    return;
  }
  std::string lane_error;
  if (!diffusion_lane_->ClearVelocityGuidance(&lane_error)) {
    RCLCPP_WARN(this->get_logger(), "the D5 lane did not clear its velocity selection: %s",
                lane_error.c_str());
    evidence_.Event("velocity_guidance_clear_failed", lane_error);
    return;
  }
  CloseVelocityGuidanceConsole(reason);
  RCLCPP_INFO(this->get_logger(), "[D5] velocity selection cleared (%s)", reason);
  evidence_.Event("velocity_guidance_clear", reason);
}

void HardwareRuntime::ForwardVelocityGuidanceDirection()
{
  // Owner thread only.  The console writes an atomic; this is the one place that reaches the
  // owner runtime, so a keyboard byte can never call into it.  Without an installed engagement
  // the lane keeps the direction for the preparation that is still to come, which is why a
  // refusal here is not an error.
  if (!velocity_guidance_prepared_.load(std::memory_order_acquire) || diffusion_lane_ == nullptr) {
    velocity_guidance_forwarded_ = -1;
    return;
  }
  // The plan runner prepares on its own service thread and owns the lane for that whole window,
  // so the owner side stays out of the runtime until the manager commits the lane.  The armed
  // direction is buffered in the atomic meanwhile and is forwarded on the first tick after the
  // handover.  Reading the runtime here during preparation would race that thread.
  if (diffusion_warm_pending_.load(std::memory_order_acquire)) return;
  // Refresh the evidence cache here, on the owner thread: the manifest writer runs on whichever
  // thread opened or closed the console, and it must never call into the owner runtime.  The
  // manifest is written once, at Finalize, so a refresh that changed the measurements publishes
  // immediately; otherwise a run that never changed direction would record state words.
  bool publish = false;
  {
    const x2::d5::DiffusionOwnerRuntime::VelocityEvidence evidence =
        diffusion_lane_->velocity_guidance_evidence();
    std::lock_guard<std::mutex> lock(velocity_guidance_evidence_mutex_);
    velocity_guidance_evidence_ = evidence;
    if (!velocity_guidance_published_ || evidence.plans != velocity_guidance_published_plans_ ||
        evidence.latched != velocity_guidance_published_latched_) {
      velocity_guidance_published_ = true;
      velocity_guidance_published_plans_ = evidence.plans;
      velocity_guidance_published_latched_ = evidence.latched;
      publish = true;
    }
  }
  if (publish) PublishVelocityGuidanceManifest();
  const x2::d5::VelocityGuidanceDirection direction =
      velocity_guidance_direction_.load(std::memory_order_acquire);
  if (static_cast<int>(direction) == velocity_guidance_forwarded_) return;
  std::string lane_error;
  if (!diffusion_lane_->SetVelocityGuidanceDirection(direction, &lane_error)) {
    // Not installed yet (the preparation is still in flight), or the engagement has just ended:
    // retry on the next tick instead of reporting the same condition 50 times a second.
    velocity_guidance_forwarded_ = -1;
    return;
  }
  velocity_guidance_forwarded_ = static_cast<int>(direction);
  PublishVelocityGuidanceManifest();
  // The armed intent is already in the evidence; this is the direction the running engagement
  // actually carries, and it is reported only after the owner runtime accepted it.
  evidence_.Event("velocity_guidance_applied", VelocityGuidanceDirectionName(direction));
}

void HardwareRuntime::PublishVelocityGuidanceManifest()
{
  // The manifest is the run's configuration record.  `diffusion_guidance_mode` names the
  // root-velocity console state this host owns; the keyframe overlay predates the field and keeps
  // its own evidence.  The engagement frame, the world goal and the gradient norms are the owner
  // runtime's own measurements, read through one narrow accessor: this function formats them and
  // never recomputes them.  A value that does not exist yet is a state word, never a number.
  const bool prepared = velocity_guidance_prepared_.load(std::memory_order_acquire);
  const x2::d5::VelocityGuidanceDirection direction =
      velocity_guidance_direction_.load(std::memory_order_acquire);
  const char *mode = "unguided";
  if (!diffusion_configured_) mode = "none";
  else if (prepared) mode = "velocity_guidance";
  evidence_.SetManifestField("diffusion_guidance_mode", mode);
  evidence_.SetManifestField("velocity_direction", VelocityGuidanceDirectionName(direction));
  evidence_.SetManifestField("velocity_strength", std::to_string(cfg_.velocity_guidance.strength));
  x2::d5::DiffusionOwnerRuntime::VelocityEvidence evidence;
  {
    std::lock_guard<std::mutex> lock(velocity_guidance_evidence_mutex_);
    evidence = velocity_guidance_evidence_;
  }
  char text[96] = {0};
  if (evidence.latched) {
    std::snprintf(text, sizeof(text), "%.4f", evidence.yaw0);
    evidence_.SetManifestField("velocity_yaw0", text);
  } else {
    evidence_.SetManifestField("velocity_yaw0", "not latched");
  }
  if (evidence.goal_valid) {
    std::snprintf(text, sizeof(text), "%.3f,%.3f", evidence.goal_world_xy[0],
                  evidence.goal_world_xy[1]);
    evidence_.SetManifestField("velocity_goal_world_xy", text);
  } else {
    evidence_.SetManifestField("velocity_goal_world_xy", "not measured");
  }
  if (evidence.plans > 0) {
    std::snprintf(text, sizeof(text), "%.4f", static_cast<double>(evidence.gradient_norm_last));
    evidence_.SetManifestField("velocity_grad_norm_last", text);
    std::snprintf(text, sizeof(text), "%.4f", static_cast<double>(evidence.gradient_norm_max));
    evidence_.SetManifestField("velocity_grad_norm_max", text);
    // The plan's own mean guided velocity, in the packed channel frame, measured on the same
    // tokens as the gradient.  It answers "did the plan reach the goal" without a window dump.
    std::snprintf(text, sizeof(text), "%.4f,%.4f", static_cast<double>(evidence.plan_mean_ch[0]),
                  static_cast<double>(evidence.plan_mean_ch[1]));
    evidence_.SetManifestField("velocity_plan_mean_ch", text);
  } else {
    evidence_.SetManifestField("velocity_grad_norm_last", "not measured");
    evidence_.SetManifestField("velocity_grad_norm_max", "not measured");
    evidence_.SetManifestField("velocity_plan_mean_ch", "not measured");
  }
}

bool HardwareRuntime::DiffusionSensorSnapshot(VaeSensorSnapshot *sensor) const
{
  if (sensor == nullptr) return false;
  std::lock_guard<std::mutex> lock(obs_mutex_);
  if (!obs_diffusion_sensor_valid_ || !ActiveIsPlanLane(obs_policy_)) return false;
  *sensor = obs_diffusion_sensor_;
  return true;
}

void HardwareRuntime::InvalidateDiffusionCommands()
{
  // The receipt sequence gate lives in this controller: dropping the identity here means a
  // result built before a stop or switch can never be acknowledged afterwards.
  diffusion_receipt_seq_ = -1;
  // A hold may not outlive the engagement it was armed for: anything that invalidates the D5
  // command identity also ends the hold, so a later stale result damps instead of holding.
  // A queued a+7/a+8 lifecycle request must not survive a stop or a switch.
  diffusion_request_.store(x2::d5::DiffusionStartupRequest::NONE);
  // The endpoint handover belongs to one engagement; the next guided preparation re-arms it.
  guidance_endpoint_handover_.store(false, std::memory_order_release);
  // The velocity console is modal, so it has to close with the engagement it steers.
  CloseVelocityGuidanceConsole("D5 command identity invalidated");
}

void HardwareRuntime::RequestDiffusionBootstrap()
{
  // Keyboard thread: cheap checks and one atomic queue write.  Nothing here blocks, so '0'/'1'
  // keep their stop priority; the engagement itself runs on the 50 Hz owner thread.
  const auto refuse = [this](const std::string &reason) {
    RCLCPP_WARN(this->get_logger(), "D5 policy request refused: %s", reason.c_str());
    evidence_.Event("diffusion_engagement_refused", reason);
  };
  if (!diffusion_configured_) {
    refuse("no diffusion bundle selected (--tracking-policy <name>)");
    return;
  }
  if (observe_only_) {
    refuse("the D5 lane never runs in observe-only");
    return;
  }
  if (safety_.latched()) {
    refuse(std::string("safety latched: ") + safety_.reason());
    return;
  }
  if (active_policy_.load() == ActivePolicy::DIFFUSION_TRACKING ||
      active_policy_.load() == ActivePolicy::FLOW_TRACKING) {
    refuse("the D5 lane is already engaged");
    return;
  }
  if (diffusion_request_.load() != x2::d5::DiffusionStartupRequest::NONE) {
    refuse("a D5 lifecycle request is already queued");
    return;
  }
  // a+7 is the unguided path. Drop a leftover guidance selection first: the lane's unguided
  // entry refuses a selected reference, so an a+7 after a cancelled guided attempt can never
  // inherit keyframe conditioning.  The root-velocity selection of a cancelled a+9 goes the same
  // way and for the same reason.
  ClearGuidanceSelection("a+7 unguided preparation");
  ClearVelocitySelection("a+7 unguided preparation");
  diffusion_request_.store(x2::d5::DiffusionStartupRequest::PREPARE_BOOTSTRAP);
  RCLCPP_INFO(this->get_logger(), "[D5] reference bootstrap queued for the owner thread");
}

void HardwareRuntime::RequestVelocityGuidance()
{
  // a+9 is the reference-free engagement's operator entry, so there is no clip selection to
  // check.  The refusal order mirrors a+7 and adds the configuration admission.  On admission it
  // does the two things a+8 does - install the selection on the lane and queue the one lifecycle
  // request - and then arms the console; the preparation itself runs on the owner thread, and
  // '0'/'1' keep their stop priority because nothing here blocks.
  const bool lane_engaged = active_policy_.load() == ActivePolicy::DIFFUSION_TRACKING ||
                            active_policy_.load() == ActivePolicy::FLOW_TRACKING;
  const VelocityGuidanceRequestVerdict verdict = ClassifyVelocityGuidanceRequest(
      diffusion_configured_, cfg_.velocity_guidance.enabled, observe_only_, safety_.latched(),
      lane_engaged, diffusion_request_.load() != x2::d5::DiffusionStartupRequest::NONE);
  if (verdict != VelocityGuidanceRequestVerdict::QUEUE) {
    const std::string reason = verdict == VelocityGuidanceRequestVerdict::REFUSE_LATCHED
                                   ? std::string("safety latched: ") + safety_.reason()
                                   : std::string(VelocityGuidanceRequestVerdictText(verdict));
    RCLCPP_WARN(this->get_logger(), "D5 velocity guidance refused: %s", reason.c_str());
    evidence_.Event("diffusion_engagement_refused", reason);
    return;
  }
  if (diffusion_lane_ == nullptr) {
    RCLCPP_WARN(this->get_logger(), "D5 velocity guidance refused: the D5 lane is not prepared");
    evidence_.Event("diffusion_engagement_refused", "the D5 lane is not prepared");
    return;
  }
  // The mode is reference-free, so an injected reference history has no motion table to encode:
  // a+9 would fail inside the preparation, after the manager warm start.  Refuse it here, exactly
  // as the a+8 menu refuses a launch with no history the episode could start from.
  if (!diffusion_lane_config_.zero_fill_history) {
    RCLCPP_WARN(this->get_logger(),
                "D5 velocity guidance refused: it needs history_init: zero_fill (this launch "
                "declares %s)",
                diffusion_lane_config_.history_injection ? "encode_reference" : "no history");
    evidence_.Event("diffusion_engagement_refused",
                    "the root-velocity engagement needs history_init: zero_fill");
    return;
  }
  // A leftover keyframe selection would make the preparation a guided one; the two engagement
  // modes are exclusive, so it goes first, exactly as a+7 drops a leftover guidance selection.
  ClearGuidanceSelection("a+9 velocity guidance");
  std::string lane_error;
  if (!diffusion_lane_->ConfigureVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD,
                                                  &lane_error)) {
    RCLCPP_WARN(this->get_logger(), "the D5 lane refused the velocity selection: %s",
                lane_error.c_str());
    evidence_.Event("diffusion_engagement_refused", lane_error);
    CloseVelocityGuidanceConsole("the D5 lane refused the velocity selection");
    return;
  }
  velocity_guidance_direction_.store(x2::d5::VelocityGuidanceDirection::FORWARD,
                                     std::memory_order_release);
  velocity_guidance_prepared_.store(true, std::memory_order_release);
  // A new engagement starts a new evidence record: the previous episode's frame and gradient
  // norms must not be reprinted under it.  The owner thread repopulates this cache on its next
  // tick, and publishes as soon as the measurements change.
  {
    std::lock_guard<std::mutex> lock(velocity_guidance_evidence_mutex_);
    velocity_guidance_evidence_ = x2::d5::DiffusionOwnerRuntime::VelocityEvidence{};
  }
  // The selection is installed on the lane and the episode is queued for the owner thread, which
  // is what turns the armed console into a running engagement: the same two steps a+8 takes.
  diffusion_request_.store(x2::d5::DiffusionStartupRequest::PREPARE_BOOTSTRAP);
  PublishVelocityGuidanceManifest();
  std::ostringstream detail;
  detail << "direction=forward speed_mps=" << cfg_.velocity_guidance.speed_mps
         << " strength=" << cfg_.velocity_guidance.strength
         << " grad_clip=" << cfg_.velocity_guidance.gradient_clip_norm
         << " rows=" << cfg_.velocity_guidance.first_row << ".."
         << cfg_.velocity_guidance.last_row << "; w/a/s/d steer, a+3..a+8 stay available, 0/1/2 close";
  evidence_.Event("velocity_guidance_prepared", detail.str());
  RCLCPP_INFO(this->get_logger(), "[D5] root-velocity preparation queued for the owner thread: %s",
              detail.str().c_str());
}

void HardwareRuntime::SetVelocityGuidanceDirection(x2::d5::VelocityGuidanceDirection direction)
{
  // Keyboard thread.  A byte that arrives after the console closed belongs to no engagement and
  // is dropped, so it can never retarget the next one.
  if (!velocity_guidance_prepared_.load(std::memory_order_acquire)) return;
  velocity_guidance_direction_.store(direction, std::memory_order_release);
  PublishVelocityGuidanceManifest();
  evidence_.Event("velocity_guidance_direction", VelocityGuidanceDirectionName(direction));
}

void HardwareRuntime::CloseVelocityGuidanceConsole(const char *reason)
{
  // Every stop, policy handover and reset calls this.  The exchange makes the close event and
  // the manifest refresh happen exactly once per armed console.
  if (!velocity_guidance_prepared_.exchange(false, std::memory_order_acq_rel)) return;
  velocity_guidance_direction_.store(x2::d5::VelocityGuidanceDirection::FORWARD,
                                     std::memory_order_release);
  // The evidence cache is deliberately kept.  The manifest is written once, at Finalize, so
  // dropping the cache here would erase the only copy of the engagement's own measurements.  A
  // new a+9 clears it when the next engagement arms.
  PublishVelocityGuidanceManifest();
  evidence_.Event("velocity_guidance_closed", reason == nullptr ? "unspecified" : reason);
}

void HardwareRuntime::ServiceDiffusionStartupRequest()
{
  // The owner-side control path runs every 50 Hz tick, so the armed direction reaches the running
  // engagement here and nowhere else: the keyboard thread never calls into the owner runtime.
  ForwardVelocityGuidanceDirection();
  const x2::d5::DiffusionStartupRequest request = diffusion_request_.exchange(
      x2::d5::DiffusionStartupRequest::NONE);
  if (request == x2::d5::DiffusionStartupRequest::NONE) return;
  const auto refuse = [this](const std::string& reason) {
    RCLCPP_WARN(this->get_logger(), "D5 policy request refused: %s", reason.c_str());
    evidence_.Event("diffusion_engagement_refused", reason);
    // A refused preparation must not leave the modal console armed: while it is armed `s`
    // steers backward and cannot print status.  The clear drops an installed selection so the
    // next a+7 is not blocked by a mode that will never run; it declines while a warm is
    // pending, so the console close is unconditional.
    ClearVelocitySelection(reason.c_str());
    CloseVelocityGuidanceConsole(reason.c_str());
  };
  if (!diffusion_configured_ || (diffusion_runner_ == nullptr && flow_runner_ == nullptr)) {
    refuse("no manager-owned plan runner is configured");
    return;
  }
  if (observe_only_) {
    refuse("the D5 lane never runs in observe-only");
    return;
  }
  if (safety_.latched()) {
    refuse(std::string("safety latched: ") + safety_.reason());
    return;
  }
  if (mode_ == Mode::RL_BLEND) {
    refuse("an engagement blend is in progress");
    return;
  }
  // The lane's own selection decides the episode mode, and the a+8 menu installed it before it
  // queued this request. The same standing-only admission is re-applied here, because the owner
  // or the handover state can have changed while the menu was open: a selection that is no longer
  // admissible is dropped instead of being prepared (never silently prepared unguided).
  const bool guided = diffusion_lane_ != nullptr && diffusion_lane_->guidance_selected();
  const bool velocity = diffusion_lane_ != nullptr && diffusion_lane_->velocity_guidance_selected();
  if (guided) {
    const bool standing_owns =
        mode_ == Mode::RL_ACTIVE && active_policy_.load() == ActivePolicy::STANDING;
    const GuidanceMenuVerdict verdict =
        ClassifyGuidanceMenuOpen(observe_only_, !guidance_references_.empty(), safety_.latched(),
                                 mode_ == Mode::RL_BLEND, standing_owns);
    if (verdict != GuidanceMenuVerdict::OPEN) {
      refuse(std::string("the guided preparation is no longer admissible: ") +
             GuidanceMenuVerdictText(verdict));
      ClearGuidanceSelection("guided preparation no longer admissible");
      return;
    }
  }
  const bool mid_rl_switch = mode_ == Mode::RL_ACTIVE;
  if (!mid_rl_switch &&
      (joint_default_runner_ == nullptr || !joint_default_runner_->joint_default_complete())) {
    refuse("JOINT_DEFAULT must report complete first");
    return;
  }
  if (mid_rl_switch) {
    double ang = 0.0, leg = 0.0;
    if (!SwitchVelocityGateOk(&ang, &leg)) {
      refuse("D5 switch refused: robot is not near-still");
      return;
    }
  }
  // Hardware measured-state admission, applied to BOTH a+7 and a+8 because both are serviced
  // here: a hardware D5 world state can only be assembled from the measured root state, so the
  // preparation is refused while that state is unusable.  `require_ready: true` is part of the
  // provider's own check, so the estimator's readiness gates both entries.  The explicit
  // relative-height origin is created here, so the engagement starts from the state that admitted
  // it and no origin carries over from a previous episode.
  if (diffusion_hardware_state_) {
    std::string state_reason;
    if (!HardwareStateAdmissible(&state_reason)) {
      refuse("the hardware measured root state is not usable: " + state_reason);
      return;
    }
    ResetHardwareStateOrigin();
  }
  std::string compatibility_error;
  if (!JointDefaultPoseMatches(metadata_, params_, diffusion_payload_.bootstrap_vae.contract, "D5",
                               &compatibility_error)) {
    refuse(compatibility_error);
    return;
  }
  std::string manager_error;
  const PolicyFamilyId plan_family = PolicyFamilyIdFromCatalog(selected_policy_spec_.family);
  const ActivePolicy plan_policy =
      plan_family == PolicyFamilyId::FLOW_TRACKING ? ActivePolicy::FLOW_TRACKING
                                                    : ActivePolicy::DIFFUSION_TRACKING;
  if (!RequestManagerOwnership(PolicyFamilyOwnerName(plan_family), plan_policy, &manager_error)) {
    refuse(manager_error);
    return;
  }
  diffusion_reference_active_ = !diffusion_lane_config_.zero_fill_history &&
                                !diffusion_lane_config_.history_injection;
  diffusion_receipt_seq_ = -1;
  // The state-loss bookkeeping belongs to one engagement: a new admitted preparation starts with
  // a free standing one-shot and fresh retry counters.
  hardware_state_handover_gate_ = HardwareStateHandoverGate{};
  hardware_state_cancel_gate_ = HardwareStateHandoverGate{};
  mode_ = Mode::RL_BLEND;
  diffusion_warm_pending_.store(true, std::memory_order_release);
  if (guided) {
    guidance_endpoint_handover_.store(false, std::memory_order_release);
  }
  evidence_.Event("request", (velocity ? std::string("diffusion_velocity_bootstrap ")
                                : guided ? std::string("diffusion_guided_bootstrap ")
                                         : (plan_family == PolicyFamilyId::FLOW_TRACKING
                                                ? std::string("flow_bootstrap ")
                                                : std::string("diffusion_bootstrap "))) +
                                 diffusion_policy_name_);
  RCLCPP_INFO(this->get_logger(),
              "[RL] D5 %s manager warm requested: %s; the predecessor remains owner until the "
              "first accepted plan",
              velocity ? "root-velocity" : guided ? "guided" : "reference",
              diffusion_policy_name_.c_str());
}

bool HardwareRuntime::GuidanceHandoverReady() const
{
  if (diffusion_lane_ == nullptr) return false;
  // Two triggers, one handover: the clip ran out, or the pelvis is already past the rescue limit.
  // The second one fires anywhere in the clip, which is the point: holding the final reference row
  // on a robot that is going over cannot recover it.
  const bool trigger =
      diffusion_lane_->guidance_endpoint_reached() || PostureRescueDueNow();
  return GuidanceHandoverDue(safety_.latched(), mode_ == Mode::RL_ACTIVE,
                             static_cast<int>(active_policy_.load()), trigger,
                             guidance_endpoint_handover_.load(std::memory_order_acquire));
}

double HardwareRuntime::EndpointHandoverTiltLimitDeg() const
{
  return cfg_.diffusion.configured ? cfg_.diffusion.endpoint_handover_tilt_deg
                                   : cfg_.sim.diffusion.endpoint_handover_tilt_deg;
}

bool HardwareRuntime::PostureRescueDueNow() const
{
  return PostureRescueDue(safety_.tilt(), EndpointHandoverTiltLimitDeg());
}

bool HardwareRuntime::ExecuteGuidanceEndpointHandover(const char *trigger)
{
  // Exactly once per engagement, like the existing recovery handover: a manager refusal is
  // reported and not retried. No velocity gate - the endpoint must not wait for near-stillness.
  if (guidance_endpoint_handover_.exchange(true, std::memory_order_acq_rel)) return false;
  std::string manager_error;
  if (!RequestManagerOwnership(policy_family_owner::kStandingPolicy, ActivePolicy::STANDING, &manager_error)) {
    RCLCPP_ERROR(this->get_logger(), "D5 guidance endpoint manager handover refused: %s",
                 manager_error.c_str());
    evidence_.Event("guidance_endpoint_handover_refused", manager_error);
    return false;
  }
  mode_ = Mode::RL_BLEND;
  evidence_.Event("guidance_endpoint_handover",
                  std::string(trigger) + "; the accepted guided plan remains the only fallback "
                  "until standing owns the command path");
  RCLCPP_INFO(this->get_logger(),
              "[D5] %s: requesting the standing handover; no new diffusion plan is built", trigger);
  return true;
}
