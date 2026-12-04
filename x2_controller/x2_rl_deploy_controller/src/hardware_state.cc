// HardwareRuntime: the hardware root-state snapshot, its admission rules and the state-loss
// action pacing.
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

// The file-local helpers of the partial-class split live in one detail header; this
// translation unit names the ones it uses.
using x2::detail::kHardwareStateLossRetryUs;

void HardwareRuntime::LogHardwareStateLoss(long long now_us, const std::string& text)
{
  // One line per second: a retry loop must stay visible without flooding the evidence file.
  if (hardware_state_log_us_ != 0 && now_us - hardware_state_log_us_ < 1000000LL) return;
  hardware_state_log_us_ = now_us;
  RCLCPP_ERROR(this->get_logger(), "%s", text.c_str());
}

void HardwareRuntime::ServiceHardwareStateLoss()
{
  // Called from the 50 Hz owner thread after the manager tick (and outside the manager lock, which
  // this method takes itself), so the observation and the measured-state status belong to the same
  // cycle.  The classification is the single testable rule; this method only executes its verdict.
  if (!diffusion_hardware_state_ || diffusion_lane_ == nullptr) return;
  std::string reason;
  const bool state_failed = HardwareStateFailed(&reason);
  const bool owns_commands =
      mode_ == Mode::RL_ACTIVE && ActiveIsPlanLane(active_policy_.load());
  const bool preparing = diffusion_warm_pending_.load(std::memory_order_acquire);
  const HardwareStateLossAction action = ClassifyHardwareStateLoss(
      safety_.latched(), owns_commands, preparing, state_failed,
      hardware_state_handover_gate_.accepted);
  if (action == HardwareStateLossAction::NONE) return;
  const long long now_us = NowUs();
  const std::string detail =
      "hardware measured state lost: " + (reason.empty() ? std::string("unknown reason") : reason);

  if (action == HardwareStateLossAction::CANCEL_PREPARATION) {
    // A cancel is NOT a handover: it must not consume the standing one-shot, because a later state
    // loss while D5 owns command output still has to be able to request standing.  Clearing the
    // runtime flag alone would not stop the manager's warming successor, so the cancellation is
    // requested from the manager and retried at a bounded rate until it is accepted.
    if (!HardwareStateCancelRetryDue(hardware_state_cancel_gate_, now_us,
                                     kHardwareStateLossRetryUs)) {
      return;
    }
    std::string cancel_error;
    const bool cancelled = CancelDiffusionPreparation(&cancel_error);
    (void)RecordHardwareStateAttempt(&hardware_state_cancel_gate_, now_us, cancelled);
    if (!cancelled) {
      // Nothing is consumed: the next due tick retries, and if D5 acquired command output in the
      // meantime the classifier returns the standing handover instead.
      LogHardwareStateLoss(now_us, "[D5] " + detail +
                                       ": the D5 preparation could not be cancelled (" +
                                       cancel_error + "); a later tick retries");
      return;
    }
    InvalidateDiffusionCommands();
    diffusion_warm_pending_.store(false, std::memory_order_release);
    evidence_.Event("hardware_state_loss",
                    detail + " (D5 preparation cancelled in fact; a fresh explicit request is "
                             "required and standing keeps command ownership)");
    LogHardwareStateLoss(now_us,
                         "[D5] " + detail +
                             ": preparation cancelled in fact, standing keeps command ownership");
    return;
  }

  // HANDOVER_STANDING.  The one-shot is consumed only by an ACCEPTED request; a refusal is
  // reported and retried at the bounded rate, so a transient manager refusal cannot silently
  // disable every later attempt.
  if (!HardwareStateRetryDue(hardware_state_handover_gate_, now_us, kHardwareStateLossRetryUs)) {
    return;
  }
  std::string manager_error;
  const bool accepted = RequestManagerOwnership(policy_family_owner::kStandingPolicy, ActivePolicy::STANDING, &manager_error);
  (void)RecordHardwareStateAttempt(&hardware_state_handover_gate_, now_us, accepted);
  if (!accepted) {
    evidence_.Event("hardware_state_handover_refused",
                    detail + " (manager refused attempt " +
                        std::to_string(hardware_state_handover_gate_.attempts) + ", refusals " +
                        std::to_string(hardware_state_handover_gate_.refusals) + ": " +
                        manager_error + "); a later tick retries");
    LogHardwareStateLoss(now_us, "[D5] " + detail + "; standing handover refused (" +
                                      manager_error + "); a later tick retries");
    return;
  }
  InvalidateDiffusionCommands();
  diffusion_warm_pending_.store(false, std::memory_order_release);
  mode_ = Mode::RL_BLEND;
  evidence_.Event("hardware_state_handover",
                  detail + "; diffusion->standing after " +
                      std::to_string(hardware_state_handover_gate_.attempts) + " attempt(s)");
  LogHardwareStateLoss(now_us,
                       "[D5] " + detail +
                           ": standing handover requested; no D5 plan is dispatched from the "
                           "missing state");
}

bool HardwareRuntime::ReadHardwareStateSnapshot(x2::d5::SimWorldSnapshot* snapshot,
                                                std::string* error)
{
  const auto fail = [this, error](const std::string& text) {
    {
      std::lock_guard<std::mutex> lock(hardware_state_mutex_);
      hardware_state_failed_ = true;
      hardware_state_failure_reason_ = text;
    }
    if (error != nullptr) *error = text;
    return false;
  };
  if (snapshot == nullptr) return fail("hardware world-state output is null");
  if (root_state_provider_ == nullptr) {
    return fail("hardware world state requires the hardware.root_state declaration");
  }

  x2::d5::HardwareRootState root;
  std::string root_reason;
  if (!root_state_provider_->Latest(&root, &root_reason)) {
    return fail("hardware root state unavailable: " + root_reason);
  }

  // One coherent sensor snapshot: the same board values the 500 Hz loop assembled, never a
  // second sensor read.  The joint map is name-keyed, so the HAL group order cannot leak in.  The
  // board is copied under its own lock and validated after it is released, so this read never
  // takes the state mutex while holding the sensor mutex.
  x2::d5::HardwareWorldStateInput input;
  input.root = root;
  std::string board_error;
  {
    // Local snapshot of all six streams; no stream lock is held beyond the copy.
    SensorBoard board;
    CopySensorBoard(&board);
    if (!board.has_imu) {
      board_error = "hardware world state requires a measured pelvis IMU sample";
    } else if (!board.imu_source_stamp_valid || board.imu_stamp_us <= 0) {
      board_error = "the measured pelvis IMU sample carries no message stamp";
    } else {
      input.imu.orientation_wxyz = {static_cast<float>(board.quat[0]), static_cast<float>(board.quat[1]),
                                    static_cast<float>(board.quat[2]), static_cast<float>(board.quat[3])};
      input.imu.angular_velocity = {static_cast<float>(board.ang_vel[0]),
                                    static_cast<float>(board.ang_vel[1]),
                                    static_cast<float>(board.ang_vel[2])};
      input.imu.linear_acceleration = {static_cast<float>(board.accel[0]),
                                       static_cast<float>(board.accel[1]),
                                       static_cast<float>(board.accel[2])};
      input.imu.stamp_ns = board.imu_stamp_us * 1000LL;
      input.joints.reserve(board.joints.size());
      for (const auto& entry : board.joints) {
        x2::d5::NamedJointMeasurement joint;
        joint.name = entry.first;
        joint.position = entry.second.position;
        joint.velocity = entry.second.velocity;
        joint.received_mono_us = entry.second.receive_mono_us;
        // The measured source stamp is preserved, never filled: the assembler refuses a required
        // hinge whose stamp is missing, delayed or in the future.
        joint.stamp_ns = entry.second.stamp_us * 1000LL;
        joint.has_stamp = entry.second.source_stamp_valid && entry.second.stamp_us > 0;
        input.joints.push_back(std::move(joint));
      }
    }
  }
  if (!board_error.empty()) return fail(board_error);
  input.ros_now_ns = this->now().nanoseconds();
  // The monotonic instant of THIS read.  Receipt ages are measured against it; the older root
  // capture instant would report a receipt as younger than it is.
  input.now_mono_us = NowUs();
  // The capture instant of the measured sample, a stored property of that sample (real receipt
  // instant minus the sensor age measured at receipt).  It does not advance while the same sample
  // is held, so a repeated read reports the same provenance instead of an ever-newer time.
  input.capture_mono_us = root.capture_mono_us;
  if (input.capture_mono_us <= 0) {
    return fail("the measured root sample carries no capture instant");
  }
  if (input.capture_mono_us > input.now_mono_us) {
    // A capture instant ahead of the local monotonic clock means the provider's receipt clock and
    // this process's clock are not the same domain: fail closed instead of ageing a wrong value.
    return fail("the measured root sample capture instant is ahead of the local monotonic clock");
  }

  x2::d5::HardwareWorldStateSample sample;
  std::string assembly_reason;
  {
    std::lock_guard<std::mutex> lock(hardware_state_mutex_);
    if (!hardware_world_state_.Assemble(input, &sample, &assembly_reason)) {
      hardware_state_failed_ = true;
      hardware_state_failure_reason_ = assembly_reason;
      // A refused read ends the current relative-height propagation; the next accepted state
      // starts a fresh explicit origin instead of integrating across the gap.
      hardware_world_state_.Reset();
      if (error != nullptr) *error = assembly_reason;
      return false;
    }
    hardware_state_failed_ = false;
    hardware_state_failure_reason_.clear();
  }

  x2::d5::SimWorldSnapshot built;
  built.state = sample.state;
  built.body_names = sample.body_names;
  built.sample_id = sample.sample_id;
  built.capture_time_us = sample.capture_time_us;
  built.source_frame = sample.source_frame;
  // The trial generation and the model identity belong to a simulator reload.  A hardware launch
  // has neither, so both stay at their declared neutral value for the whole process.
  built.trial_generation = 0;
  built.model_identity = 0;
  built.sim_time_seconds = 0.0;
  built.sim_step = 0;
  *snapshot = built;
  if (error != nullptr) error->clear();
  return true;
}

bool HardwareRuntime::HardwareStateAdmissible(std::string* reason) const
{
  if (root_state_provider_ == nullptr) {
    if (reason != nullptr) *reason = "the hardware.root_state declaration is missing";
    return false;
  }
  x2::d5::HardwareRootState root;
  std::string root_reason;
  if (!root_state_provider_->Latest(&root, &root_reason)) {
    if (reason != nullptr) *reason = root_reason;
    return false;
  }
  if (root.ready == false && cfg_.root_state.require_ready) {
    if (reason != nullptr) *reason = "the estimator diagnostics do not report ready";
    return false;
  }
  {
    // Narrow copy: the pelvis IMU stream only.
    const SensorImu imu = CopyTorsoImu();
    if (!imu.has) {
      if (reason != nullptr) *reason = "no measured pelvis IMU sample has arrived";
      return false;
    }
    const double accel[3] = {imu.accel[0], imu.accel[1], imu.accel[2]};
    for (const double value : accel) {
      if (!std::isfinite(value)) {
        if (reason != nullptr) *reason = "the measured pelvis IMU acceleration is not finite";
        return false;
      }
    }
  }
  if (reason != nullptr) reason->clear();
  return true;
}

void HardwareRuntime::ResetHardwareStateOrigin()
{
  std::lock_guard<std::mutex> lock(hardware_state_mutex_);
  hardware_world_state_.Reset();
  hardware_state_failed_ = false;
  hardware_state_failure_reason_.clear();
}

bool HardwareRuntime::HardwareStateFailed(std::string* reason) const
{
  std::lock_guard<std::mutex> lock(hardware_state_mutex_);
  if (!hardware_state_failed_) {
    if (reason != nullptr) reason->clear();
    return false;
  }
  if (reason != nullptr) *reason = hardware_state_failure_reason_;
  return true;
}
