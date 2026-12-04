// HardwareRuntime: the operator-facing policy requests and the handover execution.
//
// The JOINT_DEFAULT / standing / tracking / vendor requests, the velocity gate, the active
// policy switch and the recovery handover, plus the simulation harness-release seam.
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

void HardwareRuntime::RequestJointDefault()
{
  if (observe_only_) {
    RCLCPP_WARN(this->get_logger(), "observe-only cannot enter command-producing states");
    return;
  }
  if (safety_.latched()) {
    RCLCPP_WARN(this->get_logger(), "latched (%s) - restart the controller for a fresh session", safety_.reason().c_str());
    return;
  }
  if (mode_ == Mode::JOINT_DEFAULT_TRANSITION || mode_ == Mode::JOINT_DEFAULT_HOLD || mode_ == Mode::RL_ACTIVE) {
    RCLCPP_WARN(this->get_logger(), "JOINT_DEFAULT already active or RL running - ignoring");
    return;
  }
  std::string manager_error;
  if (!RequestManagerOwnership(policy_family_owner::kJointDefault, ActivePolicy::STANDING, &manager_error)) {
    RCLCPP_WARN(this->get_logger(), "JOINT_DEFAULT manager request refused: %s", manager_error.c_str());
    return;
  }
  prev_action_.setZero();
  prev_action_valid_ = false;
  accepted_action_seq_ = -1;
  mode_ = Mode::JOINT_DEFAULT_TRANSITION;
  evidence_.Event("request", policy_family_owner::kJointDefault);
  RCLCPP_INFO(this->get_logger(), "[JOINT_DEFAULT] requested: minimum-jerk transition, >= %.1f s",
              cfg_.joint_default.min_duration_s);
}

void HardwareRuntime::RequestMocapFrameCheck()
{
  // 'c' asks for ONE measurement window; it changes no mode, no gain and no command, so it has no
  // safety gate beyond the lane it needs.  The lane is the a+3 standing lane: the check compares the
  // mocap transform against the floor under the robot's own measured soles, and the tennis lane
  // moves the hands, not the feet, so only the standing lane answers for the calibration it tests.
  if (mode_.load() != Mode::RL_ACTIVE ||
      ActivePolicyFamily(active_policy_.load()) != PolicyFamilyId::STANDING) {
    RCLCPP_WARN(this->get_logger(),
                "'c' ignored: the mocap frame check needs the a+3 standing lane (mode=%s policy=%s)",
                ModeName(mode_.load()), ActivePolicyName(active_policy_.load()));
    return;
  }
  // The loop reports the window's start, counts and report; the console only asks.  A repeated 'c'
  // is dropped rather than restarting a window halfway through, which would understate a failure.
  mocap_frame_check_request_.store(true, std::memory_order_release);
  RCLCPP_INFO(this->get_logger(), "'c': measuring the mocap frame for %.2f s",
              static_cast<double>(cfg_.ball_observation.mocap.frame_check.measure_duration_s));
}

void HardwareRuntime::RequestStandingPolicy()
{
  // Plan R7: the ordered refusals and their operator lines live in the standing family file; this
  // method keeps every effect in the order it always ran - the mid-RL switch and its near-stillness
  // gate, the manager ownership request, the blend and the evidence event.  The family claims the
  // velocity hold only: the JOINT_DEFAULT hold is RequestJointDefault and takes no part here.
  const PolicyFamilyHost *family = FindPolicyFamilyHost(PolicyFamilyId::STANDING);
  if (family == nullptr) {
    RCLCPP_ERROR(this->get_logger(), "standing family host is not registered");
    return;
  }
  PolicyFamilyEngageFacts facts;
  facts.observe_only = observe_only_;
  facts.latched = safety_.latched();
  const std::string latch_reason = facts.latched ? safety_.reason() : std::string();
  facts.latch_reason = latch_reason.c_str();
  // A launch cannot start without a standing policy (LoadPolicy refuses), so the family has no
  // "not configured" refusal and this fact is constant.
  facts.configured = true;
  facts.rl_active = mode_ == Mode::RL_ACTIVE;
  facts.blending = mode_ == Mode::RL_BLEND;
  facts.joint_default_complete = joint_default_runner_ != nullptr && joint_default_runner_->joint_default_complete();
  facts.active_policy = static_cast<int>(active_policy_.load());
  const PolicyFamilyEngageVerdict verdict = family->RequestEngage(facts);
  if (verdict.action != PolicyFamilyEngageAction::ENGAGE) {
    RCLCPP_WARN(this->get_logger(), "%s", verdict.detail.c_str());
    return;
  }
  const PolicyFamilyIdentity identity = family->EvidenceIdentity();
  if (facts.rl_active) {
    // Mid-RL policy switch (tracking -> standing). Being in RL_ACTIVE already implies
    // the JD trajectory completed, so this branch precedes the jd_complete guard: after a
    // tracking engagement the pipeline Reset/Init cleared jd_complete_.
    if (!SwitchActivePolicy(/*to_tracking=*/false)) return;
    return;
  }
  std::string manager_error;
  // One standing owner id, whether the lane runs `policy` or the config's `standing_policy`:
  // the export changes, the lane does not.
  if (!RequestManagerOwnership(policy_family_owner::kStandingPolicy, ActivePolicy::STANDING,
                               &manager_error)) {
    RCLCPP_WARN(this->get_logger(), "standing policy manager request refused: %s", manager_error.c_str());
    return;
  }
  prev_action_.setZero();
  prev_action_valid_ = false;
  accepted_action_seq_ = -1;
  mode_ = Mode::RL_BLEND;
  evidence_.Event("request", identity.request_event);
  RCLCPP_INFO(this->get_logger(), "[RL] standing policy engaged: 0.5 s blend from the held pose, zero command");
}

void HardwareRuntime::RequestTrackingPolicy(bool with_recovery)
{
  if (named_policy_mode_ && selected_policy_spec_.family == PolicyFamily::VAE_TRACKING) {
    // Both a+4 and a+6 open the operator member menu; recovery is carried by the eventual pick.
    OpenVaeMemberMenu(with_recovery);
    return;
  }
  if (named_policy_mode_ && vendor_tracking_configured_) {
    // Named a+4 always selects the one named experiment; a+5 is reserved for legacy mode.
    RequestVendorTrackingPolicy();
    if (with_recovery) RCLCPP_WARN(this->get_logger(), "[recovery] vendor tracking does not support recovery; use a local tracking policy");
    return;
  }
  // Plan R7: the ordered refusals and their operator lines live in the tracking family file; this
  // method keeps the named-policy dispatch above and every effect below in the order it always
  // ran - the mid-RL switch or recovery arm, the probe, the adapter begin, the manager ownership
  // request, the runner reference, then the mode and the evidence event.
  const PolicyFamilyHost *family = FindPolicyFamilyHost(PolicyFamilyId::TRACKING);
  if (family == nullptr) {
    RCLCPP_ERROR(this->get_logger(), "tracking family host is not registered");
    return;
  }
  PolicyFamilyEngageFacts facts;
  facts.observe_only = observe_only_;
  facts.latched = safety_.latched();
  const std::string latch_reason = facts.latched ? safety_.reason() : std::string();
  facts.latch_reason = latch_reason.c_str();
  facts.configured = tracking_configured_;
  facts.rl_active = mode_ == Mode::RL_ACTIVE;
  facts.blending = mode_ == Mode::RL_BLEND;
  facts.joint_default_complete = joint_default_runner_ != nullptr && joint_default_runner_->joint_default_complete();
  facts.active_policy = static_cast<int>(active_policy_.load());
  const PolicyFamilyEngageVerdict verdict = family->RequestEngage(facts);
  if (verdict.action != PolicyFamilyEngageAction::ENGAGE) {
    RCLCPP_WARN(this->get_logger(), "%s", verdict.detail.c_str());
    return;
  }
  const PolicyFamilyIdentity identity = family->EvidenceIdentity();
  if (facts.rl_active) {
    // Mid-RL policy switch (standing -> tracking). Being in RL_ACTIVE already implies
    // the JD trajectory completed, so this branch precedes the jd_complete guard: after a
    // tracking engagement the pipeline Reset/Init cleared jd_complete_.
    if (active_policy_.load() == ActivePolicy::TRACKING) {
      // Already tracking. If recovery is requested and available, just arm it.
      if (with_recovery && recovery_end_frame_ > 0.0) {
        ArmRecovery();
        RCLCPP_INFO(this->get_logger(), "[recovery] armed on active tracking (handover at frame %.0f)", recovery_early_frame_);
      } else if (with_recovery) {
        RCLCPP_WARN(this->get_logger(), "[recovery] not available (no probed endpoint)");
      }
      return;
    }
    if (!SwitchActivePolicy(/*to_tracking=*/true)) return;
    // After successful switch, arm recovery if requested.
    if (with_recovery && recovery_end_frame_ > 0.0) {
      ArmRecovery();
      RCLCPP_INFO(this->get_logger(), "[recovery] armed after policy switch (handover at frame %.0f)", recovery_early_frame_);
    }
    return;
  }

  // Probe the reference at the start frame: the model's joint_pos/joint_vel/body tables
  // depend only on time_step, so the observation can be zeroed (same trick as the
  // simulator path's fetchReferenceAt).
  Eigen::VectorXf ref_pos, ref_vel;
  Eigen::MatrixXf body_quat_w;
  if (!ProbeTrackingReference(cfg_.tracking.motion.start_frame, &ref_pos, &ref_vel, &body_quat_w)) {
    EnterLatchedDamping("tracking_probe_failed", "reference probe inference failed");
    return;
  }

  // The manager runner owns the tracking pipeline. Keep only the anchor snapshot needed to
  // seed its reference-family adapter; ownership is requested below.
  Eigen::Quaternionf runner_robot_anchor = Eigen::Quaternionf::Identity();
  Eigen::Quaternionf runner_anchor = Eigen::Quaternionf::Identity();
  {
    if (tracking_adapter_.observation_plan().requirements().robot_anchor_orientation) {
      std::string anchor_error;
      if (!ReadTrackingAnchorOrientation(tracking_adapter_.anchor_contract(), &runner_robot_anchor, &anchor_error)) {
        EnterLatchedDamping("tracking_anchor_invalid", anchor_error);
        return;
      }
      std::string ref_error;
      if (!ExtractReferenceQuaternion(body_quat_w, tracking_adapter_.anchor_body_index(),
                                      &runner_anchor, &ref_error)) {
        EnterLatchedDamping("tracking_probe_reference_invalid", ref_error);
        return;
      }
    }
    {
      std::lock_guard<std::mutex> alock(tracking_adapter_mutex_);
      if (!tracking_adapter_.BeginTracking(runner_robot_anchor, ref_pos, ref_vel, runner_anchor,
                                            cfg_.tracking.motion.start_frame,
                                            cfg_.tracking.motion.frames_per_tick)) {
        EnterLatchedDamping("tracking_begin_failed", tracking_adapter_.begin_tracking_error());
        return;
      }
      if (sim_configured_ && cfg_.sim.settle_s > 0.0 && !sim_harness_released_.load()) {
        tracking_adapter_.HoldReference(true);
      }
    }
  }
  std::string manager_error;
  if (!RequestManagerOwnership(identity.manager_runner_id, ActivePolicy::TRACKING, &manager_error)) {
    RCLCPP_WARN(this->get_logger(), "tracking policy manager request refused: %s", manager_error.c_str());
    return;
  }
  if (tracking_runner_ == nullptr ||
      !tracking_runner_->BeginReference(runner_robot_anchor, ref_pos, ref_vel, runner_anchor,
                                         cfg_.tracking.motion.start_frame,
                                         cfg_.tracking.motion.frames_per_tick, &manager_error)) {
    EnterLatchedDamping("tracking_begin_failed", manager_error);
    return;
  }
  if (sim_configured_ && cfg_.sim.settle_s > 0.0 && !sim_harness_released_.load()) {
    tracking_runner_->HoldReference(true);
  }

  prev_action_.setZero();
  prev_action_valid_ = false;
  accepted_action_seq_ = -1;
  tracking_ref_seq_ = -1;  // the probe is not a post-engagement reference
  mode_ = Mode::RL_BLEND;
  evidence_.Event("request", identity.request_event);
  RCLCPP_INFO(this->get_logger(),
              "[RL] tracking policy engaged: motion frame %.0f, yaw-aligned to the robot, 0.5 s blend "
              "(placeholder gains: standing commissioning parameters)",
              cfg_.tracking.motion.start_frame);
  // Arm recovery if requested and available.
  if (with_recovery && recovery_end_frame_ > 0.0) {
    ArmRecovery();
    RCLCPP_INFO(this->get_logger(), "[recovery] armed (handover at frame %.0f)", recovery_early_frame_);
  }
}

void HardwareRuntime::RequestVendorTrackingPolicy()
{
  // Plan R7: the ordered refusals and their operator lines live in the vendor family file; this
  // method keeps the effects in the order they always ran - probe, begin the adapter, request
  // manager ownership, begin the runner reference, then commit the mode and the evidence event.
  const PolicyFamilyHost *family = FindPolicyFamilyHost(PolicyFamilyId::VENDOR_TRACKING);
  if (family == nullptr) {
    RCLCPP_ERROR(this->get_logger(), "vendor tracking family host is not registered");
    return;
  }
  PolicyFamilyEngageFacts facts;
  facts.observe_only = observe_only_;
  facts.latched = safety_.latched();
  facts.configured = vendor_tracking_configured_;
  facts.rl_active = mode_ == Mode::RL_ACTIVE;
  facts.blending = mode_ == Mode::RL_BLEND;
  facts.joint_default_complete = joint_default_runner_ != nullptr && joint_default_runner_->joint_default_complete();
  const PolicyFamilyEngageVerdict verdict = family->RequestEngage(facts);
  if (verdict.action != PolicyFamilyEngageAction::ENGAGE) {
    RCLCPP_WARN(this->get_logger(), "%s", verdict.detail.c_str());
    return;
  }
  const PolicyFamilyIdentity identity = family->EvidenceIdentity();
  Eigen::VectorXf ref_pos, ref_vel;
  if (!ProbeVendorTrackingReference(cfg_.vendor_tracking.motion.start_frame, &ref_pos, &ref_vel)) {
    EnterLatchedDamping("vendor_tracking_probe_failed", "reference probe inference failed");
    return;
  }
  const int n = static_cast<int>(vendor_tracking_metadata_.joint_names.size());
  {
    std::lock_guard<std::mutex> alock(vendor_tracking_adapter_mutex_);
    vendor_tracking_adapter_.BeginTracking(ref_pos, ref_vel, cfg_.vendor_tracking.motion.start_frame,
                                           cfg_.vendor_tracking.motion.frames_per_tick);
    if (sim_configured_ && cfg_.sim.settle_s > 0.0 && !sim_harness_released_.load()) {
      vendor_tracking_adapter_.HoldReference(true);
    }
  }
  std::string manager_error;
  if (!RequestManagerOwnership(identity.manager_runner_id, ActivePolicy::VENDOR_TRACKING, &manager_error)) {
    RCLCPP_WARN(this->get_logger(), "vendor tracking manager request refused: %s", manager_error.c_str());
    return;
  }
  if (vendor_runner_ == nullptr ||
      !vendor_runner_->BeginReference(ref_pos, ref_vel, cfg_.vendor_tracking.motion.start_frame,
                                      cfg_.vendor_tracking.motion.frames_per_tick, &manager_error)) {
    EnterLatchedDamping("vendor_tracking_begin_failed", manager_error);
    return;
  }
  if (sim_configured_ && cfg_.sim.settle_s > 0.0 && !sim_harness_released_.load()) {
    vendor_runner_->HoldReference(true);
  }
  prev_action_ = Eigen::VectorXf::Zero(n);
  prev_action_valid_ = false;
  accepted_action_seq_ = -1;
  vendor_tracking_ref_seq_ = -1;
  mode_ = Mode::RL_BLEND;
  evidence_.Event("request", identity.request_event);
  RCLCPP_INFO(this->get_logger(), "[RL] SDK vendor tracking policy engaged: frame %.0f, 29 joints, 151 observations",
              cfg_.vendor_tracking.motion.start_frame);
}

void HardwareRuntime::RequestFlowPolicy()
{
  // Plan R7: the flow host owns the ordered refusals; the shared plan-lane request below owns the
  // queue write.  A flow bundle serves only the unguided a+7 plan.
  const PolicyFamilyHost *family = FindPolicyFamilyHost(PolicyFamilyId::FLOW_TRACKING);
  if (family == nullptr) {
    RCLCPP_ERROR(this->get_logger(), "flow policy family host is not registered");
    return;
  }
  PolicyFamilyEngageFacts facts;
  facts.observe_only = observe_only_;
  facts.latched = safety_.latched();
  const std::string latch_reason = facts.latched ? safety_.reason() : std::string();
  facts.latch_reason = latch_reason.c_str();
  facts.configured = diffusion_configured_ && selected_policy_spec_.family == PolicyFamily::FLOW_TRACKING;
  facts.rl_active = mode_ == Mode::RL_ACTIVE;
  facts.blending = mode_ == Mode::RL_BLEND;
  facts.joint_default_complete = joint_default_runner_ != nullptr && joint_default_runner_->joint_default_complete();
  facts.active_policy = static_cast<int>(active_policy_.load());
  const PolicyFamilyEngageVerdict verdict = family->RequestEngage(facts);
  if (verdict.action != PolicyFamilyEngageAction::ENGAGE) {
    RCLCPP_WARN(this->get_logger(), "%s", verdict.detail.c_str());
    return;
  }
  RequestDiffusionBootstrap();
}

void HardwareRuntime::RequestJointPosePolicy()
{
  // Plan R7: the joint-pose host owns the ordered refusals; this method keeps every effect in the
  // same order the flow family uses - the manager ownership request, the mode and the evidence
  // event.  The predecessor remains the publishable owner until the first accepted joint-pose
  // action, exactly like the other manager families.
  const PolicyFamilyHost *family = FindPolicyFamilyHost(PolicyFamilyId::JOINT_POSE_TRACKING);
  if (family == nullptr) {
    RCLCPP_ERROR(this->get_logger(), "joint pose tracking family host is not registered");
    return;
  }
  PolicyFamilyEngageFacts facts;
  facts.observe_only = observe_only_;
  facts.latched = safety_.latched();
  const std::string latch_reason = facts.latched ? safety_.reason() : std::string();
  facts.latch_reason = latch_reason.c_str();
  facts.configured = joint_pose_runner_ != nullptr && selected_policy_spec_.family == PolicyFamily::JOINT_POSE_TRACKING;
  facts.rl_active = mode_ == Mode::RL_ACTIVE;
  facts.blending = mode_ == Mode::RL_BLEND;
  facts.joint_default_complete = joint_default_runner_ != nullptr && joint_default_runner_->joint_default_complete();
  facts.active_policy = static_cast<int>(active_policy_.load());
  const PolicyFamilyEngageVerdict verdict = family->RequestEngage(facts);
  if (verdict.action != PolicyFamilyEngageAction::ENGAGE) {
    RCLCPP_WARN(this->get_logger(), "%s", verdict.detail.c_str());
    return;
  }
  const PolicyFamilyIdentity identity = family->EvidenceIdentity();
  std::string manager_error;
  if (!RequestManagerOwnership(identity.manager_runner_id, ActivePolicy::JOINT_POSE_TRACKING, &manager_error)) {
    RCLCPP_WARN(this->get_logger(), "joint pose tracking manager request refused: %s", manager_error.c_str());
    return;
  }
  prev_action_.setZero();
  prev_action_valid_ = false;
  accepted_action_seq_ = -1;
  mode_ = Mode::RL_BLEND;
  evidence_.Event("request", identity.request_event);
  RCLCPP_INFO(this->get_logger(),
              "[RL] joint pose tracking policy engaged: %s; the predecessor remains owner until the "
              "first accepted joint-pose action",
              joint_pose_policy_name_.c_str());
}

void HardwareRuntime::RequestTennisPolicy()
{
  // The tennis family is the velocity policy with the tennis observation, so this method keeps the
  // velocity engage effects in the order RequestStandingPolicy runs them - the manager ownership
  // request, the zeroed action history, the blend and the evidence event - under the tennis
  // family's own identity.  It refuses every mid-RL request in the host instead of switching, so
  // there is no near-stillness gate here to bypass.
  const PolicyFamilyHost *family = FindPolicyFamilyHost(PolicyFamilyId::TENNIS);
  if (family == nullptr) {
    RCLCPP_ERROR(this->get_logger(), "tennis family host is not registered");
    return;
  }
  PolicyFamilyEngageFacts facts;
  facts.observe_only = observe_only_;
  facts.latched = safety_.latched();
  const std::string latch_reason = facts.latched ? safety_.reason() : std::string();
  facts.latch_reason = latch_reason.c_str();
  // The family IS the velocity policy, so a launch loaded the tennis policy exactly when its own
  // export declares a ball term - either tennis layout, `ball_pos` or `ball_hist_pelvis`.  Nothing
  // is read from a configuration flag here.
  facts.configured = VelocityObservationDeclaresBallTerm(metadata_);
  facts.rl_active = mode_ == Mode::RL_ACTIVE;
  facts.blending = mode_ == Mode::RL_BLEND;
  facts.joint_default_complete = joint_default_runner_ != nullptr && joint_default_runner_->joint_default_complete();
  facts.active_policy = static_cast<int>(active_policy_.load());
  // Readiness is "the provider accepted at least one valid estimate", and nothing else.  There is
  // deliberately no age limit here: the provider reuses the newest estimate indefinitely and
  // training models exactly that hold (see ball_observation_provider.h).  The per-sample ages the
  // 112-wide term carries are reported to the actor, never gated on.
  facts.ball_observation_ready = ball_provider_ != nullptr && ball_provider_->HasValue();
  // 'a'+3 then 'a'+t replaces the standing lane with the tennis export mid-run.  The near-stillness
  // gate is the one every mid-RL switch uses, sampled here once: the family reads `switch_gate_ok`
  // and never samples the sensors itself.  A failed gate keeps the standing lane running.
  const bool from_standing = facts.rl_active && active_policy_.load() == ActivePolicy::STANDING;
  double switch_ang = 0.0, switch_leg = 0.0;
  if (from_standing && !SwitchVelocityGateOk(&switch_ang, &switch_leg)) {
    RCLCPP_WARN(this->get_logger(),
                "tennis switch refused: robot not near-still (gyro %.3f rad/s > %.3f or leg joint vel "
                "%.3f rad/s > %.3f) - the standing policy keeps running",
                switch_ang, cfg_.safety.switch_ang_vel_max, switch_leg,
                cfg_.safety.switch_joint_vel_max);
    evidence_.Event("policy_switch_refused", "standing->tennis gyro=" + std::to_string(switch_ang) +
                                                  " leg_vel=" + std::to_string(switch_leg));
    return;
  }
  facts.switch_gate_ok = from_standing;
  const PolicyFamilyEngageVerdict verdict = family->RequestEngage(facts);
  if (verdict.action != PolicyFamilyEngageAction::ENGAGE) {
    RCLCPP_WARN(this->get_logger(), "%s", verdict.detail.c_str());
    return;
  }
  const PolicyFamilyIdentity identity = family->EvidenceIdentity();
  std::string manager_error;
  if (!RequestManagerOwnership(identity.manager_runner_id, ActivePolicy::TENNIS, &manager_error)) {
    RCLCPP_WARN(this->get_logger(), "tennis policy manager request refused: %s", manager_error.c_str());
    return;
  }
  prev_action_.setZero();
  prev_action_valid_ = false;
  accepted_action_seq_ = -1;
  // Start this episode's ball history here, not at its first tick: everything the provider retained
  // was captured before this engagement.  Training clears its ring at every episode reset, and a
  // capture from before the engage is a measurement this episode never made - the worst case is
  // engaging just after a publisher stall, which would open the run with a seconds-old position.
  // The term reads zeros for the tick or two until the next message arrives; the tick after that
  // carries a capture of this episode.
  if (ball_provider_ != nullptr) { ball_provider_->ResetHistory(); }
  mode_ = Mode::RL_BLEND;
  evidence_.Event("request", identity.request_event);
  if (from_standing) {
    // The one mid-RL handover this family accepts.  It is recorded as a switch, like the standing
    // and tracking switches, so the evidence shows which lane the tennis export replaced.
    evidence_.Event("policy_switch", "standing->tennis gyro=" + std::to_string(switch_ang) +
                                         " leg_vel=" + std::to_string(switch_leg));
  }
  // Name the layout this export actually serves, so the console line cannot claim a term the model
  // does not read.  The width comes from the export's own observation names.
  RCLCPP_INFO(this->get_logger(),
              "[RL] tennis policy engaged: %d-wide velocity layout (%s last), 0.5 s blend "
              "from the held pose; the ball estimate is reused until a newer one arrives",
              VelocityObservationWidth(metadata_),
              VelocityObservationDeclaresBallHistory(metadata_) ? "ball_hist_pelvis" : "ball_pos");
}

void HardwareRuntime::RequestFamilyEngage(PolicyFamilyId family)
{
  switch (family) {
    case PolicyFamilyId::STANDING:
      RequestStandingPolicy();
      return;
    case PolicyFamilyId::TRACKING:
      RequestTrackingPolicy(/*with_recovery=*/false);
      return;
    case PolicyFamilyId::VENDOR_TRACKING:
      RequestVendorTrackingPolicy();
      return;
    case PolicyFamilyId::FLOW_TRACKING:
      RequestFlowPolicy();
      return;
    case PolicyFamilyId::JOINT_POSE_TRACKING:
      RequestJointPosePolicy();
      return;
    case PolicyFamilyId::TENNIS:
      RequestTennisPolicy();
      return;
    default:
      // A family that has a host but whose engage effects have not moved yet.  Reaching this is
      // a wiring defect: the family claimed an operator key and nothing runs.
      RCLCPP_ERROR(this->get_logger(), "policy family %d has no engage entry point", static_cast<int>(family));
      return;
  }
}

bool HardwareRuntime::SwitchVelocityGateOk(double *ang_vel_norm, double *max_leg_joint_vel) const
{
  // Near-stillness gate, sampled under the sensor lock in one consistent snapshot. The
  // angular part is the torso IMU gyro norm; the "linear" part is the max absolute
  // leg-joint velocity (hip/knee/ankle) — there is no live body linear-velocity source in
  // Develop_MC (/aima/mc/locomotion/velocity stays silent, SLAM odometry has no publisher),
  // and a translating robot must be stepping, which the leg joints cannot hide.
  double ang = 0.0, leg = 0.0;
  {
    // One measured snapshot; the scan below runs with no lock held.
    SensorBoard board;
    CopySensorBoard(&board);
    ang = std::sqrt(board.ang_vel[0] * board.ang_vel[0] +
                    board.ang_vel[1] * board.ang_vel[1] +
                    board.ang_vel[2] * board.ang_vel[2]);
    for (const auto &[name, sample] : board.joints) {
      const bool leg_joint = name.find("hip") != std::string::npos || name.find("knee") != std::string::npos ||
                             name.find("ankle") != std::string::npos;
      if (leg_joint) leg = std::max(leg, std::abs(sample.velocity));
    }
  }
  if (ang_vel_norm) *ang_vel_norm = ang;
  if (max_leg_joint_vel) *max_leg_joint_vel = leg;
  return ang <= cfg_.safety.switch_ang_vel_max && leg <= cfg_.safety.switch_joint_vel_max;
}

bool HardwareRuntime::SwitchActivePolicy(bool to_tracking)
{
  double ang = 0.0, leg = 0.0;
  if (!SwitchVelocityGateOk(&ang, &leg)) {
    RCLCPP_WARN(this->get_logger(),
                "policy switch refused: robot not near-still (gyro %.3f rad/s > %.3f or leg joint vel "
                "%.3f rad/s > %.3f) - the active policy keeps running",
                ang, cfg_.safety.switch_ang_vel_max, leg, cfg_.safety.switch_joint_vel_max);
    evidence_.Event("policy_switch_refused",
                    (to_tracking ? "standing->tracking" : std::string("tracking->standing")) +
                        " gyro=" + std::to_string(ang) + " leg_vel=" + std::to_string(leg));
    return false;
  }

  const std::string current_owner =
      policy_manager_ != nullptr ? policy_manager_->owner() : std::string();
  const std::string from_name = !current_owner.empty()
                                    ? current_owner
                                    : (to_tracking ? policy_family_owner::kStandingPolicy
                                                   : PolicyFamilyOwnerName(PolicyFamilyId::TRACKING));
  const std::string to_name =
      to_tracking ? PolicyFamilyOwnerName(PolicyFamilyId::TRACKING)
                  : std::string(policy_family_owner::kStandingPolicy);
  if (to_tracking) {
    Eigen::VectorXf ref_pos, ref_vel;
    Eigen::MatrixXf body_quat_w;
    if (!ProbeTrackingReference(cfg_.tracking.motion.start_frame, &ref_pos, &ref_vel, &body_quat_w)) {
      EnterLatchedDamping("tracking_probe_failed", "reference probe inference failed");
      return false;
    }
    Eigen::Quaternionf robot_anchor_quat = Eigen::Quaternionf::Identity();
    Eigen::Quaternionf anchor_quat = Eigen::Quaternionf::Identity();
    {
      if (tracking_adapter_.observation_plan().requirements().robot_anchor_orientation) {
        std::string anchor_error;
        if (!ReadTrackingAnchorOrientation(tracking_adapter_.anchor_contract(), &robot_anchor_quat, &anchor_error)) {
          EnterLatchedDamping("tracking_anchor_invalid", anchor_error);
          return false;
        }
        std::string ref_error;
        if (!ExtractReferenceQuaternion(body_quat_w, tracking_adapter_.anchor_body_index(), &anchor_quat,
                                        &ref_error)) {
          EnterLatchedDamping("tracking_probe_reference_invalid", ref_error);
          return false;
        }
      }
    }
    {
      std::lock_guard<std::mutex> alock(tracking_adapter_mutex_);
      if (!tracking_adapter_.BeginTracking(robot_anchor_quat, ref_pos, ref_vel, anchor_quat,
                                            cfg_.tracking.motion.start_frame,
                                            cfg_.tracking.motion.frames_per_tick)) {
        EnterLatchedDamping("tracking_begin_failed", tracking_adapter_.begin_tracking_error());
        return false;
      }
    }
    std::string manager_error;
    if (!RequestManagerOwnership(PolicyFamilyOwnerName(PolicyFamilyId::TRACKING), ActivePolicy::TRACKING, &manager_error)) {
      RCLCPP_WARN(this->get_logger(), "tracking switch manager request refused: %s", manager_error.c_str());
      return false;
    }
    if (tracking_runner_ == nullptr ||
        !tracking_runner_->BeginReference(robot_anchor_quat, ref_pos, ref_vel, anchor_quat,
                                           cfg_.tracking.motion.start_frame,
                                           cfg_.tracking.motion.frames_per_tick, &manager_error)) {
      EnterLatchedDamping("tracking_begin_failed", manager_error);
      return false;
    }
  } else {
    std::string manager_error;
    if (!RequestManagerOwnership(policy_family_owner::kStandingPolicy, ActivePolicy::STANDING, &manager_error)) {
      RCLCPP_WARN(this->get_logger(), "standing switch manager request refused: %s", manager_error.c_str());
      return false;
    }
  }

  InvalidateVaeRequests();
  vae_reference_hold_ = false;
  InvalidateDiffusionCommands();
  prev_action_.setZero();
  prev_action_valid_ = false;
  accepted_action_seq_ = -1;
  tracking_ref_seq_ = -1;
  vendor_tracking_ref_seq_ = -1;
  mode_ = Mode::RL_BLEND;
  evidence_.Event("policy_switch", from_name + "->" + to_name + " gyro=" + std::to_string(ang) +
                                        " leg_vel=" + std::to_string(leg));
  RCLCPP_INFO(this->get_logger(), "[RL] policy switch %s -> %s: %.2f s manager handover",
              from_name.c_str(), to_name.c_str(), cfg_.safety.switch_blend_s);
  return true;
}

bool HardwareRuntime::WriteHookCommand(const std::string& command, const char* what)
{
  const std::string &path = cfg_.sim.ctrl_file;
  const std::string  tmp  = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
  // Complete line: the shim discards partial ones.
  const std::string  line = command + "\n";

  int  saved = 0;
  bool ok    = true;
  int  fd    = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    saved = errno;
    ok    = false;
  } else {
    if (::write(fd, line.data(), line.size()) != static_cast<ssize_t>(line.size())) {
      saved = errno;
      ok    = false;
    }
    if (::close(fd) != 0 && ok) {
      saved = errno;
      ok    = false;
    }
    if (ok && ::rename(tmp.c_str(), path.c_str()) != 0) {
      saved = errno;
      ok    = false;
    }
  }

  if (!ok) {
    ::unlink(tmp.c_str());
    RCLCPP_ERROR(this->get_logger(),
                 "[sim] failed to write '%s' to %s (%s); use release_harness.sh",
                 command.c_str(), path.c_str(), std::strerror(saved));
    evidence_.Event(std::string(what) + "_failed", std::string(std::strerror(saved)));
    return false;
  }
  return true;
}

bool HardwareRuntime::SimReleaseHarness()
{
  // One-shot per process. The bandhook shim latches the release for the simulator's
  // lifetime anyway; the controller also refuses to write twice so a bad path cannot
  // spam the log every control cycle.
  if (sim_harness_released_.exchange(true)) return false;
  if (!WriteHookCommand("release", "harness_release")) return false;
  RCLCPP_INFO(this->get_logger(), "[sim] harness released (wrote 'release' to %s)",
              cfg_.sim.ctrl_file.c_str());
  evidence_.Event("harness_release", "ctrl_file=" + cfg_.sim.ctrl_file);
  return true;
}

bool HardwareRuntime::SimReleaseBall()
{
  // One-shot per process, like the band: the shim latches the command until an operator GUI Reset
  // starts a new trial.  The ball's weld is independent of the harness, so this works whether or
  // not the band has released, and it is never refused for being early.
  if (sim_ball_released_.exchange(true)) return false;
  if (!WriteHookCommand("ball_release", "ball_release")) return false;
  RCLCPP_INFO(this->get_logger(), "[sim] ball released (wrote 'ball_release' to %s)",
              cfg_.sim.ctrl_file.c_str());
  evidence_.Event("ball_release", "ctrl_file=" + cfg_.sim.ctrl_file);
  return true;
}

void HardwareRuntime::SimUpdateSettle()
{
  if (!sim_settle_active_.load()) return;
  const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - sim_settle_start_).count();
  if (elapsed < cfg_.sim.settle_s) return;
  sim_settle_active_ = false;
  if (sim_settle_policy_ == ActivePolicy::TRACKING) {
    std::lock_guard<std::mutex> alock(tracking_adapter_mutex_);
    tracking_adapter_.HoldReference(false);
    if (tracking_runner_ != nullptr) tracking_runner_->HoldReference(false);
  } else if (sim_settle_policy_ == ActivePolicy::VENDOR_TRACKING) {
    std::lock_guard<std::mutex> alock(vendor_tracking_adapter_mutex_);
    vendor_tracking_adapter_.HoldReference(false);
    if (vendor_runner_ != nullptr) vendor_runner_->HoldReference(false);
  } else if (sim_settle_policy_ == ActivePolicy::VAE_TRACKING) {
    // The VAE lane holds its accepted-step clock inside the manager runner.
    vae_reference_hold_ = false;
    if (vae_runner_ != nullptr) vae_runner_->SetReferenceHeld(false);
  }
  evidence_.Event("settle_end", "held the reference for " + std::to_string(elapsed) + " s after the harness release");
  RCLCPP_INFO(this->get_logger(), "[sim] settle finished after %.2f s: the reference now advances", elapsed);
}

double HardwareRuntime::ProbeMotionEndFrame()
{
  if (!tracking_session_ || tracking_metadata_.joint_names.empty()) return 0.0;
  const int n = static_cast<int>(tracking_metadata_.joint_names.size());
  const int64_t obs_width = tracking_adapter_.observation_size();
  if (obs_width <= 0) return 0.0;

  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<float> zero_obs(static_cast<size_t>(obs_width), 0.0f);
  std::vector<int64_t> obs_shape{1, obs_width};
  std::vector<int64_t> ts_shape{1, 1};

  // Helper: run inference at a given time_step, return joint_pos output.
  auto run_at = [&](float ts) -> std::vector<float> {
    std::array<Ort::Value, 2> inputs{
        Ort::Value::CreateTensor<float>(mem, zero_obs.data(), zero_obs.size(),
                                        obs_shape.data(), obs_shape.size()),
        Ort::Value::CreateTensor<float>(mem, &ts, 1, ts_shape.data(), ts_shape.size())};
    const char *in_names[] = {tracking_input_name_.c_str(), tracking_time_step_name_.c_str()};
    const char *out_names[] = {"actions", "joint_pos"};
    auto out = tracking_session_->Run(Ort::RunOptions{nullptr}, in_names, inputs.data(), 2,
                                       out_names, 2);
    if (out.size() < 2) return {};
    auto info = out[1].GetTensorTypeAndShapeInfo();
    auto shape = info.GetShape();
    if (shape.size() != 2 || shape[0] != 1 || shape[1] != n) return {};
    const float *data = out[1].GetTensorData<float>();
    return {data, data + static_cast<size_t>(n)};
  };

  try {
    auto far = run_at(100000.0f);
    if (far.empty()) return 0.0;
    auto base = run_at(0.0f);
    if (base.empty()) return 0.0;
    if (far == base) return 0.0;  // 1-frame or degenerate motion

    // Exponential search for the first ts that matches far (clamped).
    float lo = 1.0f;
    float probe = 2.0f;
    while (probe < 100000.0f) {
      auto val = run_at(probe);
      if (val.empty()) return 0.0;
      if (val == far) break;
      lo = probe;
      probe *= 2.0f;
      if (probe > 100000.0f) probe = 100000.0f;
    }
    if (probe >= 100000.0f) return 0.0;  // should not happen

    // Binary search for first clamped ts.
    float l = lo, r = probe;
    while (r - l > 0.5f) {
      float m = (l + r) / 2.0f;
      auto val = run_at(m);
      if (val.empty()) return 0.0;
      if (val == far) r = m;
      else l = m;
    }
    return static_cast<double>(r);
  } catch (const Ort::Exception &e) {
    RCLCPP_ERROR(this->get_logger(), "[recovery] probe failed: %s", e.what());
    return 0.0;
  }
}

bool HardwareRuntime::RecoveryHandoverReady() const
{
  if (!recovery_configured_ || recovery_triggered_.load()) return false;
  const ActivePolicy active = active_policy_.load();
  if (active != ActivePolicy::TRACKING) return false;
  double ts = 0.0;
  if (tracking_runner_ != nullptr) {
    ts = tracking_runner_->time_step();
  } else {
    std::lock_guard<std::mutex> alock(tracking_adapter_mutex_);
    ts = tracking_adapter_.time_step();
  }
  return ts >= recovery_early_frame_;
}

bool HardwareRuntime::ExecuteRecoveryHandover()
{
  if (!recovery_configured_) return false;
  if (recovery_triggered_.exchange(true)) return false;  // exactly-once

  std::string manager_error;
  if (!RequestManagerOwnership(policy_family_owner::kStandingPolicy, ActivePolicy::STANDING, &manager_error)) {
    RCLCPP_ERROR(this->get_logger(), "tracking recovery manager handover refused: %s", manager_error.c_str());
    return false;
  }
  tracking_ref_seq_ = -1;
  recovery_switch_seq_ = accepted_action_seq_.load();
  recovery_switch_us_ = NowUs();
  mode_ = Mode::RL_BLEND;
  evidence_.Event("recovery_handover", "tracking->standing frame=" + std::to_string(recovery_end_frame_) +
                                            " early=" + std::to_string(recovery_early_frame_) +
                                            " blend=" + std::to_string(recovery_blend_s_));
  RCLCPP_INFO(this->get_logger(),
              "[recovery] handover tracking->standing at frame %.0f (early %.0f), %.2f s blend, "
              "starting after handover",
              recovery_end_frame_, recovery_early_frame_, recovery_blend_s_);
  return true;
}
