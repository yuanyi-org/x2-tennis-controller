// Bounded, ROS-free tests for the vae_tracking runtime boundary: request immutability, one
// accepted step per request, reference-clock advancement order, switch/entry reset, the
// simulation harness-release gate and the operator-engagement refusals (a+4/a+6, observe-only).
//
// These exercise the production functions the 500 Hz control loop calls; they do not start
// ROS, ONNX Runtime, a simulator or a robot.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/runtime_policy_logic.h"
#include "x2_rl_deploy_controller/vae_tracking_adapter.h"
#include "test_support.h"

using x2_test::failures;

namespace {
#define CHECK_EQ(actual, expected) X2_TEST_CHECK_EQ_WITH_VALUES_STREAM(actual, expected)

const std::vector<std::string> kJoints = {
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint", "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint", "left_wrist_roll_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_roll_joint", "head_yaw_joint", "head_pitch_joint"};

constexpr long long kPolicyPeriodUs = 20000;

std::string MotionJson(int frames) {
  std::ostringstream out;
  out << "{\"format\":\"mjlab-vae-motion\",\"version\":2,\"frames\":" << frames << ",\"fps\":50,\"joint_order\":[";
  for (size_t i = 0; i < kJoints.size(); ++i) out << (i ? "," : "") << "\"" << kJoints[i] << "\"";
  out << "],\"q\":[";
  for (int frame = 0; frame < frames; ++frame) { out << (frame ? "," : "") << "["; for (int i = 0; i < 31; ++i) out << (i ? "," : "") << (i + frame); out << "]"; }
  out << "],\"dq\":[";
  for (int frame = 0; frame < frames; ++frame) { out << (frame ? "," : "") << "["; for (int i = 0; i < 31; ++i) out << (i ? "," : "") << (0.5 * frame); out << "]"; }
  out << "],\"anchor_quat_wxyz\":[";
  for (int frame = 0; frame < frames; ++frame) out << (frame ? "," : "") << "[1,0,0,0]";
  return out.str() + "]}";
}

VaeDeploymentContract MakeContract()
{
  VaeDeploymentContract contract;
  contract.policy_id = "vae-test-000";
  contract.model_id = "model-test";
  contract.contract_id = "contract-test";
  contract.teacher_id = "teacher-test";
  contract.version = 2;
  contract.reference_dim = 68;
  contract.conditioning_dim = 99;
  contract.latent_dim = 32;
  contract.action_dim = 31;
  contract.control_hz = 50.0;
  contract.control_period_s = 0.02;
  contract.reference_fps = 50.0;
  contract.endpoint = "hold_final_reference_continue_inference";
  contract.joint_names = kJoints;
  contract.default_joint_position.assign(31, 0.25F);
  contract.action_scales.assign(31, 0.3F);
  contract.kp.assign(31, 100.0F);
  contract.kd.assign(31, 4.0F);
  contract.normalized_action_semantics = "raw_normalized_joint_position_action";
  contract.anchor_name = "torso_link";
  contract.anchor_source = "compiled_body_orientation";
  contract.deployment_measurement_requirement = "pelvis_imu_plus_waist_fk";
  contract.anchor_body_index = 15;
  contract.imu_source = ImuSource::PELVIS;
  contract.anchor_contract.anchor = TrackingAnchor::TORSO;
  contract.anchor_contract.body_name = "torso_link";
  contract.anchor_contract.body_index = 15;
  contract.anchor_contract.imu_source = ImuSource::PELVIS;
  contract.anchor_contract.orientation_source = "pelvis_imu_plus_waist_fk";
  contract.valid = true;
  return contract;
}

VaeSensorSnapshot MakeSensor(float joint_bias = 0.0F)
{
  VaeSensorSnapshot sensor;
  sensor.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);
  sensor.gyro = Eigen::Vector3f(0.01F, 0.02F, 0.03F);
  sensor.joint_position = Eigen::VectorXf::Constant(31, joint_bias);
  sensor.joint_velocity = Eigen::VectorXf::Zero(31);
  sensor.pelvis_quat_w = Eigen::Quaternionf::Identity();
  sensor.torso_quat_w = Eigen::Quaternionf::Identity();
  sensor.waist_ypr = Eigen::Vector3f::Zero();
  return sensor;
}

/// A worker result as the inference worker builds it: identity and step metadata copied from
/// the request that produced it, plus the decoder's raw action.
VaeStepResult MakeResult(const VaeInferenceRequest &request, const VaeDeploymentContract &contract, float action_value = 0.0F)
{
  VaeStepResult result;
  result.policy_id = request.policy_id;
  result.model_id = request.model_id;
  result.contract_id = request.contract_id;
  result.engagement_generation = request.engagement_generation;
  result.policy_step_token = request.policy_step_token;
  result.reference_frame = request.reference_frame;
  result.source_time_us = request.source_time_us;
  result.action.assign(static_cast<size_t>(contract.action_dim), action_value);
  for (size_t i = 0; i < result.action.size(); ++i) result.action[i] = action_value + 0.001F * static_cast<float>(i);
  return result;
}

void RequestLockstepAndImmutability()
{
  std::string error;
  MotionReference motion;
  CHECK(motion.Load(MotionJson(6), kJoints, &error));
  const VaeDeploymentContract contract = MakeContract();
  VaeTrackingAdapter adapter;
  CHECK(adapter.Init(contract, &motion, &error));
  CHECK(adapter.Begin(Eigen::Quaternionf::Identity(), &error));

  VaeStepClock clock;
  CHECK(VaeRequestDue(false, clock, 0, 1000, kPolicyPeriodUs));
  // A request is built with the prospective token and the allocator commits it only once the
  // build succeeded, so a failed build cannot stall the lockstep gate.
  CHECK_EQ(NextVaeStepToken(clock), 1U);
  const uint64_t token = AllocateVaeStepToken(&clock);
  CHECK_EQ(token, NextVaeStepToken(clock) - 1);
  CHECK_EQ(token, 1U);
  CHECK_EQ(clock.accepted_token, 0U);

  const std::vector<float> previous(31, 0.125F);
  VaeInferenceRequest request;
  CHECK(adapter.BuildRequest(MakeSensor(0.5F), previous, 7, token, 4242, &request, &error));
  // Observation assembly builds the request but never moves the reference clock.
  CHECK_EQ(motion.current_frame(), 0);
  CHECK_EQ(request.policy_step_token, token);
  CHECK_EQ(request.engagement_generation, 7U);
  CHECK_EQ(request.reference_frame, 0);
  CHECK_EQ(request.source_time_us, 4242);
  CHECK_EQ(request.reference.size(), 68U);
  CHECK_EQ(request.conditioning.size(), 99U);
  CHECK_EQ(request.previous_action.size(), 31U);
  // The request is a copy of one snapshot: the authored reference frame on the left, the
  // measured snapshot on the right, and the previous ACCEPTED raw action at the end.
  for (int i = 0; i < 31; ++i) CHECK_EQ(request.reference[static_cast<size_t>(i)], static_cast<float>(i));
  for (int i = 0; i < 31; ++i) CHECK_EQ(request.reference[static_cast<size_t>(31 + i)], 0.0F);
  for (int i = 0; i < 3; ++i) CHECK_EQ(request.conditioning[static_cast<size_t>(i)], MakeSensor(0.5F).projected_gravity[i]);
  for (int i = 0; i < 31; ++i) CHECK_EQ(request.conditioning[static_cast<size_t>(6 + i)], 0.5F - 0.25F);
  for (int i = 0; i < 31; ++i) CHECK_EQ(request.conditioning[static_cast<size_t>(68 + i)], 0.125F);

  // One outstanding request at a time: no second request before the first is accepted.
  CHECK(!VaeRequestDue(false, clock, 1000, 1000 + kPolicyPeriodUs, kPolicyPeriodUs));
  VaeStepVerdict verdict = AcceptVaeStepResult(&clock, &motion, contract, 7, MakeResult(request, contract), true);
  CHECK(verdict.outcome == VaeStepOutcome::ACCEPTED_UNIQUE_STEP);
  CHECK(verdict.clock_advanced);
  CHECK_EQ(verdict.clock_before, 0);
  CHECK_EQ(verdict.clock_after, 1);
  CHECK_EQ(motion.current_frame(), 1);
  CHECK_EQ(clock.accepted_token, token);

  // The same accepted result is re-read every control cycle (500 Hz); that must not advance
  // the clip again nor be discarded.
  for (int cycle = 0; cycle < 25; ++cycle) {
    verdict = AcceptVaeStepResult(&clock, &motion, contract, 7, MakeResult(request, contract), true);
    CHECK(verdict.outcome == VaeStepOutcome::ACCEPTED_DUPLICATE_STEP);
    CHECK(!verdict.clock_advanced);
    CHECK_EQ(motion.current_frame(), 1);
  }
  CHECK(VaeStepOutcomeCommandsAction(verdict.outcome));

  // Cadence: the next request must wait one policy period after the previous one.
  CHECK(!VaeRequestDue(false, clock, 1000, 1000 + kPolicyPeriodUs - 1, kPolicyPeriodUs));
  CHECK(VaeRequestDue(false, clock, 1000, 1000 + kPolicyPeriodUs, kPolicyPeriodUs));
  CHECK(!VaeRequestDue(true, clock, 0, 1000000, kPolicyPeriodUs));

  // The next request follows the advanced clock: it carries the new frame and a fresh token.
  CHECK_EQ(NextVaeStepToken(clock), 2U);
  const uint64_t next_token = AllocateVaeStepToken(&clock);
  VaeInferenceRequest next_request;
  CHECK(adapter.BuildRequest(MakeSensor(0.5F), previous, 7, next_token, 4444, &next_request, &error));
  CHECK_EQ(next_token, 2U);
  CHECK_EQ(next_request.reference_frame, 1);
  CHECK_EQ(next_request.policy_step_token, 2U);
  CHECK_EQ(next_request.reference[0], 1.0F);
  CHECK_EQ(next_request.reference[31], 0.5F);
}

void AcceptanceRejections()
{
  std::string error;
  MotionReference motion;
  CHECK(motion.Load(MotionJson(6), kJoints, &error));
  const VaeDeploymentContract contract = MakeContract();
  VaeTrackingAdapter adapter;
  CHECK(adapter.Init(contract, &motion, &error));
  CHECK(adapter.Begin(Eigen::Quaternionf::Identity(), &error));

  VaeStepClock clock;
  const std::vector<float> previous(31, 0.0F);
  const uint64_t token = AllocateVaeStepToken(&clock);
  VaeInferenceRequest request;
  CHECK(adapter.BuildRequest(MakeSensor(), previous, 3, token, 10, &request, &error));
  const VaeStepResult good = MakeResult(request, contract);

  // Rejections must leave both the token bookkeeping and the reference clock untouched.
  VaeStepResult other = good;
  other.contract_id = "another-contract";
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 3, other, true).outcome == VaeStepOutcome::REJECTED_IDENTITY_MISMATCH);
  other = good;
  other.model_id = "another-model";
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 3, other, true).outcome == VaeStepOutcome::REJECTED_IDENTITY_MISMATCH);
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 4, good, true).outcome == VaeStepOutcome::REJECTED_STALE_GENERATION);
  other = good;
  other.policy_step_token = 0;
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 3, other, true).outcome == VaeStepOutcome::REJECTED_INVALID_TOKEN);
  other = good;
  other.policy_step_token = token + 5;  // a token this engagement never allocated
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 3, other, true).outcome == VaeStepOutcome::REJECTED_INVALID_TOKEN);
  other = good;
  other.action.pop_back();
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 3, other, true).outcome == VaeStepOutcome::REJECTED_INVALID_ACTION);
  other = good;
  other.action[7] = std::numeric_limits<float>::quiet_NaN();
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 3, other, true).outcome == VaeStepOutcome::REJECTED_INVALID_ACTION);
  other = good;
  other.reference_frame = 3;  // request built for a reference frame the clock never reached
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 3, other, true).outcome == VaeStepOutcome::REJECTED_FRAME_MISMATCH);

  CHECK_EQ(clock.accepted_token, 0U);
  CHECK_EQ(clock.next_token, 1U);
  CHECK_EQ(motion.current_frame(), 0);

  // Then the real result is accepted and the clock advances by exactly one frame.
  const VaeStepVerdict verdict = AcceptVaeStepResult(&clock, &motion, contract, 3, good, true);
  CHECK(verdict.outcome == VaeStepOutcome::ACCEPTED_UNIQUE_STEP);
  CHECK_EQ(motion.current_frame(), 1);
  // The result accepted above is the one from token 1; a result that skipped a token is stale.
  VaeStepResult stale = good;
  stale.policy_step_token = token + 1;
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 3, stale, true).outcome == VaeStepOutcome::REJECTED_INVALID_TOKEN);
  CHECK_EQ(motion.current_frame(), 1);
}

void EntryAndSwitchReset()
{
  std::string error;
  MotionReference motion;
  CHECK(motion.Load(MotionJson(4), kJoints, &error));
  const VaeDeploymentContract contract = MakeContract();
  VaeTrackingAdapter adapter;
  CHECK(adapter.Init(contract, &motion, &error));
  CHECK(adapter.Begin(Eigen::Quaternionf::Identity(), &error));

  VaeStepClock clock;
  const std::vector<float> previous(31, 0.0F);
  uint64_t token = AllocateVaeStepToken(&clock);
  VaeInferenceRequest request;
  CHECK(adapter.BuildRequest(MakeSensor(), previous, 1, token, 0, &request, &error));
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 1, MakeResult(request, contract), true).outcome ==
        VaeStepOutcome::ACCEPTED_UNIQUE_STEP);
  CHECK_EQ(motion.current_frame(), 1);

  // Stop/switch invalidates the outstanding request and restarts the step tokens, exactly as
  // a fresh engagement on the other side of the switch does.
  const VaeStepResult late = MakeResult(request, contract);
  clock.Reset();
  CHECK_EQ(clock.next_token, 0U);
  CHECK_EQ(clock.accepted_token, 0U);
  CHECK(!clock.endpoint_event_emitted);
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 1, late, true).outcome == VaeStepOutcome::REJECTED_INVALID_TOKEN);
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 2, late, true).outcome == VaeStepOutcome::REJECTED_STALE_GENERATION);
  CHECK(VaeRequestDue(false, clock, 0, 30000, kPolicyPeriodUs));

  // First post-switch action: the first frame of a freshly begun clip, token 1.
  CHECK(adapter.Begin(Eigen::Quaternionf::Identity(), &error));
  CHECK_EQ(motion.current_frame(), 0);
  token = AllocateVaeStepToken(&clock);
  CHECK_EQ(token, 1U);
  VaeInferenceRequest first;
  CHECK(adapter.BuildRequest(MakeSensor(0.75F), previous, 2, token, 20, &first, &error));
  CHECK_EQ(first.reference_frame, 0);
  CHECK_EQ(first.engagement_generation, 2U);
  const VaeStepVerdict verdict = AcceptVaeStepResult(&clock, &motion, contract, 2, MakeResult(first, contract), true);
  CHECK(verdict.outcome == VaeStepOutcome::ACCEPTED_UNIQUE_STEP);
  CHECK_EQ(verdict.clock_before, 0);
  CHECK_EQ(verdict.clock_after, 1);
  CHECK_EQ(motion.current_frame(), 1);
}

void HeldReferenceFrame()
{
  std::string error;
  MotionReference motion;
  CHECK(motion.Load(MotionJson(4), kJoints, &error));
  const VaeDeploymentContract contract = MakeContract();
  VaeTrackingAdapter adapter;
  CHECK(adapter.Init(contract, &motion, &error));
  CHECK(adapter.Begin(Eigen::Quaternionf::Identity(), &error));

  // Simulation settle hold: the harness still carries the robot, so the reference must not
  // advance - but the lane must keep producing fresh, distinct policy steps.
  VaeStepClock clock;
  const std::vector<float> previous(31, 0.0F);
  for (int step = 1; step <= 5; ++step) {
    const uint64_t token = AllocateVaeStepToken(&clock);
    VaeInferenceRequest request;
    CHECK(adapter.BuildRequest(MakeSensor(0.5F), previous, 9, token, step, &request, &error));
    CHECK_EQ(request.reference_frame, 0);
    CHECK_EQ(request.policy_step_token, token);
    const VaeStepVerdict verdict =
        AcceptVaeStepResult(&clock, &motion, contract, 9, MakeResult(request, contract, static_cast<float>(step)), false);
    CHECK(verdict.outcome == VaeStepOutcome::ACCEPTED_UNIQUE_STEP);
    CHECK(!verdict.clock_advanced);
    CHECK_EQ(verdict.clock_after, 0);
    CHECK_EQ(motion.current_frame(), 0);
    // Distinct steps, same held reference.
    CHECK_EQ(clock.accepted_token, static_cast<uint64_t>(step));
    // The next request is still due: the hold must not stall the lane at 50 Hz.
    CHECK(VaeRequestDue(false, clock, 0, static_cast<long long>(step) * kPolicyPeriodUs, kPolicyPeriodUs));
  }
  // The hold ends: the next accepted unique step advances again.
  const uint64_t token = AllocateVaeStepToken(&clock);
  VaeInferenceRequest request;
  CHECK(adapter.BuildRequest(MakeSensor(0.5F), previous, 9, token, 99, &request, &error));
  const VaeStepVerdict verdict = AcceptVaeStepResult(&clock, &motion, contract, 9, MakeResult(request, contract), true);
  CHECK(verdict.outcome == VaeStepOutcome::ACCEPTED_UNIQUE_STEP);
  CHECK(verdict.clock_advanced);
  CHECK_EQ(motion.current_frame(), 1);
}

void EndpointHold()
{
  std::string error;
  MotionReference motion;
  CHECK(motion.Load(MotionJson(3), kJoints, &error));
  const VaeDeploymentContract contract = MakeContract();
  VaeTrackingAdapter adapter;
  CHECK(adapter.Init(contract, &motion, &error));
  CHECK(adapter.Begin(Eigen::Quaternionf::Identity(), &error));

  VaeStepClock clock;
  const std::vector<float> previous(31, 0.0F);
  int endpoint_events = 0;
  for (int step = 0; step < 12; ++step) {
    const uint64_t token = AllocateVaeStepToken(&clock);
    VaeInferenceRequest request;
    CHECK(adapter.BuildRequest(MakeSensor(0.5F), previous, 11, token, step, &request, &error));
    const VaeStepResult result = MakeResult(request, contract, static_cast<float>(step));
    const VaeStepVerdict verdict = AcceptVaeStepResult(&clock, &motion, contract, 11, result, true);
    CHECK(verdict.outcome == VaeStepOutcome::ACCEPTED_UNIQUE_STEP);
    if (verdict.endpoint_event) ++endpoint_events;
    // Never wraps to frame zero, never freezes the action, never zeroes the reference
    // velocity: the clip stays on the authored final frame and inference keeps running.
    CHECK(motion.current_frame() <= motion.frame_count() - 1);
    if (step >= 2) {
      CHECK_EQ(motion.current_frame(), 2);
      CHECK(motion.at_endpoint());
      CHECK(motion.endpoint_emitted());
      CHECK_EQ(request.reference_frame, 2);
      CHECK_EQ(request.reference[0], 2.0F);
      CHECK_EQ(request.reference[31], 1.0F);  // authored final dq, not zeroed
      CHECK(VaeRequestDue(false, clock, 0, static_cast<long long>(step + 1) * kPolicyPeriodUs, kPolicyPeriodUs));
    }
  }
  CHECK_EQ(endpoint_events, 1);

  // A stop/switch after the endpoint invalidates the outstanding results and restarts the
  // step tokens; the old generation and the previously allocated token are both rejected.
  const uint64_t last_token = clock.next_token;
  VaeInferenceRequest request;
  CHECK(adapter.BuildRequest(MakeSensor(0.5F), previous, 11, last_token, 0, &request, &error));
  const VaeStepResult late = MakeResult(request, contract);
  clock.Reset();
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 11, late, true).outcome == VaeStepOutcome::REJECTED_INVALID_TOKEN);
  VaeStepResult prior_engagement = late;
  prior_engagement.policy_step_token = 1;  // valid token, superseded engagement
  CHECK(AcceptVaeStepResult(&clock, &motion, contract, 12, prior_engagement, true).outcome ==
        VaeStepOutcome::REJECTED_STALE_GENERATION);
  CHECK_EQ(motion.current_frame(), 2);
}

void EngagementRefusals()
{
  // a+6 with no handover available is refused before the normal state checks.
  CHECK(ClassifyVaeEngagement(false, true, false, false, false, 0, true, true, false, false) == VaeEngagement::REFUSE_AUTO_RECOVERY);
  CHECK(ClassifyVaeEngagement(true, true, false, false, false, 0, true, true, false, false) == VaeEngagement::REFUSE_AUTO_RECOVERY);
  CHECK(ClassifyVaeEngagement(false, true, true, false, false, 0, true, true, false, false) == VaeEngagement::REFUSE_AUTO_RECOVERY);
  CHECK(ClassifyVaeEngagement(false, true, false, false, true, 0, true, true, false, false) == VaeEngagement::REFUSE_AUTO_RECOVERY);

  // With a handover available, a+6 has exactly the same engagement verdict as a+4.
  for (int active = 0; active < 4; ++active) {
    for (bool observe_only : {false, true}) {
      for (bool latched : {false, true}) {
        for (bool blending : {false, true}) {
          for (bool mid_rl : {false, true}) {
            for (bool jd : {false, true}) {
              const VaeEngagement plain =
                  ClassifyVaeEngagement(observe_only, true, latched, blending, mid_rl, active, jd, false, true, false);
              const VaeEngagement armed =
                  ClassifyVaeEngagement(observe_only, true, latched, blending, mid_rl, active, jd, true, true, false);
              CHECK(plain == armed);
            }
          }
        }
      }
    }
  }
  CHECK(ClassifyVaeEngagement(false, true, false, false, false, 0, true, true, true, false) ==
        VaeEngagement::ENGAGE_FRESH_ENGAGEMENT);
  CHECK(ClassifyVaeEngagement(false, true, false, false, true, 0, true, true, true, false) ==
        VaeEngagement::ENGAGE_STANDING_SWITCH);
  CHECK(ClassifyVaeEngagement(false, true, false, false, true, 1, true, true, true, false) ==
        VaeEngagement::REFUSE_POLICY_SWITCH);

  CHECK(ClassifyVaeEngagement(true, true, false, false, false, 0, true, false, false, false) == VaeEngagement::REFUSE_OBSERVE_ONLY);
  CHECK(ClassifyVaeEngagement(true, false, false, false, false, 0, false, false, false, false) == VaeEngagement::REFUSE_OBSERVE_ONLY);
  CHECK(ClassifyVaeEngagement(false, false, false, false, false, 0, true, false, false, false) == VaeEngagement::REFUSE_NOT_CONFIGURED);
  CHECK(ClassifyVaeEngagement(false, true, true, false, false, 0, true, false, false, false) == VaeEngagement::REFUSE_LATCHED);
  CHECK(ClassifyVaeEngagement(false, true, false, true, false, 0, true, false, false, false) == VaeEngagement::REFUSE_DURING_BLEND);
  CHECK(ClassifyVaeEngagement(false, true, false, false, false, 0, false, false, false, false) == VaeEngagement::REFUSE_JOINT_DEFAULT_INCOMPLETE);

  // Mid-RL endpoint restart is allowed only for an endpoint-held VAE. A VAE clip still in
  // progress remains a policy-switch refusal, while standing retains its switch verdict.
  CHECK(ClassifyVaeEngagement(false, true, false, false, true, 0, true, false, false, false) ==
        VaeEngagement::ENGAGE_STANDING_SWITCH);
  CHECK(ClassifyVaeEngagement(false, true, false, false, true, 3, true, false, false, false) ==
        VaeEngagement::ENGAGE_VAE_RESTART);
  CHECK(ClassifyVaeEngagement(false, true, false, false, true, 3, true, false, false, true) ==
        VaeEngagement::REFUSE_POLICY_SWITCH);
  CHECK(ClassifyVaeEngagement(false, true, false, false, false, 3, true, false, false, true) ==
        VaeEngagement::REFUSE_POLICY_SWITCH);
  CHECK(ClassifyVaeEngagement(false, true, false, false, true, 1, true, false, false, false) ==
        VaeEngagement::REFUSE_POLICY_SWITCH);
  CHECK(ClassifyVaeEngagement(false, true, false, false, true, 2, true, false, false, false) ==
        VaeEngagement::REFUSE_POLICY_SWITCH);
  CHECK(ClassifyVaeEngagement(false, true, false, false, false, 0, true, false, false, false) ==
        VaeEngagement::ENGAGE_FRESH_ENGAGEMENT);

  CHECK(RefuseSameOwnerVaeRestart(true, VaeEngagement::ENGAGE_VAE_RESTART));
  CHECK(!RefuseSameOwnerVaeRestart(false, VaeEngagement::ENGAGE_VAE_RESTART));
  CHECK(!RefuseSameOwnerVaeRestart(true, VaeEngagement::ENGAGE_STANDING_SWITCH));

  for (VaeEngagement engagement : {VaeEngagement::ENGAGE_FRESH_ENGAGEMENT,
                                   VaeEngagement::ENGAGE_STANDING_SWITCH,
                                   VaeEngagement::ENGAGE_VAE_RESTART,
                                   VaeEngagement::REFUSE_AUTO_RECOVERY,
                                   VaeEngagement::REFUSE_OBSERVE_ONLY,
                                   VaeEngagement::REFUSE_NOT_CONFIGURED,
                                   VaeEngagement::REFUSE_LATCHED,
                                   VaeEngagement::REFUSE_DURING_BLEND,
                                   VaeEngagement::REFUSE_POLICY_SWITCH,
                                   VaeEngagement::REFUSE_JOINT_DEFAULT_INCOMPLETE}) {
    CHECK(VaeEngagementName(engagement) != nullptr);
  }
}

void MenuOpenClassification()
{
  // The menu is available before a fresh engagement and for an endpoint-held VAE restart.
  CHECK(ClassifyVaeMenuOpen(false, true, false, false, false, 0, true, false) ==
        VaeEngagement::ENGAGE_FRESH_ENGAGEMENT);
  CHECK(ClassifyVaeMenuOpen(false, true, false, false, true, 0, true, false) ==
        VaeEngagement::ENGAGE_STANDING_SWITCH);
  CHECK(ClassifyVaeMenuOpen(false, true, false, false, true, 3, true, false) ==
        VaeEngagement::ENGAGE_VAE_RESTART);

  CHECK(ClassifyVaeMenuOpen(true, true, false, false, false, 0, true, false) == VaeEngagement::REFUSE_OBSERVE_ONLY);
  CHECK(ClassifyVaeMenuOpen(false, false, false, false, false, 0, true, false) == VaeEngagement::REFUSE_NOT_CONFIGURED);
  CHECK(ClassifyVaeMenuOpen(false, true, true, false, false, 0, true, false) == VaeEngagement::REFUSE_LATCHED);
  CHECK(ClassifyVaeMenuOpen(false, true, false, true, false, 0, true, false) == VaeEngagement::REFUSE_DURING_BLEND);
  CHECK(ClassifyVaeMenuOpen(false, true, false, false, false, 0, false, false) == VaeEngagement::REFUSE_JOINT_DEFAULT_INCOMPLETE);
  CHECK(ClassifyVaeMenuOpen(false, true, false, false, true, 3, true, true) == VaeEngagement::REFUSE_POLICY_SWITCH);
  CHECK(ClassifyVaeMenuOpen(false, true, false, false, false, 3, true, true) == VaeEngagement::REFUSE_POLICY_SWITCH);
  CHECK(ClassifyVaeMenuOpen(false, true, false, false, true, 1, true, false) == VaeEngagement::REFUSE_POLICY_SWITCH);
  CHECK(ClassifyVaeMenuOpen(false, true, false, false, true, 2, true, false) == VaeEngagement::REFUSE_POLICY_SWITCH);
  // Refusal precedence is the engagement order: observe-only beats latched/not-configured,
  // latched beats a mid-RL switch, and a mid-RL VAE clip beats JOINT_DEFAULT completeness.
  CHECK(ClassifyVaeMenuOpen(true, false, true, true, false, 0, false, false) == VaeEngagement::REFUSE_OBSERVE_ONLY);
  CHECK(ClassifyVaeMenuOpen(false, false, true, true, false, 0, false, false) == VaeEngagement::REFUSE_NOT_CONFIGURED);
  CHECK(ClassifyVaeMenuOpen(false, true, true, true, true, 0, false, false) == VaeEngagement::REFUSE_LATCHED);
  CHECK(ClassifyVaeMenuOpen(false, true, false, true, true, 3, false, true) == VaeEngagement::REFUSE_POLICY_SWITCH);
  CHECK(ClassifyVaeMenuOpen(false, true, false, true, false, 0, false, false) == VaeEngagement::REFUSE_DURING_BLEND);
}

void SimHarnessReleaseGate()
{
  // Robot configs are inert, observe-only never writes, the release is one-shot and the VAE
  // lane waits for a current-generation finite action to be accepted.
  CHECK(!SimHarnessReleaseDue(false, false, false, false, true));
  CHECK(!SimHarnessReleaseDue(false, false, false, true, true));
  CHECK(!SimHarnessReleaseDue(true, false, true, false, true));
  CHECK(!SimHarnessReleaseDue(true, true, false, false, true));
  CHECK(!SimHarnessReleaseDue(true, true, false, true, true));
  CHECK(!SimHarnessReleaseDue(true, false, false, true, false));
  CHECK(SimHarnessReleaseDue(true, false, false, true, true));
  CHECK(SimHarnessReleaseDue(true, false, false, false, false));
}

void UnchangedLaneGainsAndOutcomes()
{
  // The standing, PPO tracking and vendor lanes keep the gain selection they had: this helper
  // is the only gain path the RL command branch uses.
  CHECK_EQ(ResolveRuntimeGainMultiplier(false, 0, 1.0, 0.7, 0.5), 1.0);
  CHECK_EQ(ResolveRuntimeGainMultiplier(true, 0, 1.0, 0.7, 0.5), 1.0);
  CHECK_EQ(ResolveRuntimeGainMultiplier(false, 1, 1.0, 0.7, 0.5), 1.0);  // legacy local tracking
  CHECK_EQ(ResolveRuntimeGainMultiplier(true, 1, 1.0, 0.7, 0.5), 0.7);   // named PPO tracking
  CHECK_EQ(ResolveRuntimeGainMultiplier(false, 2, 1.0, 0.7, 0.5), 0.5);  // legacy vendor
  CHECK_EQ(ResolveRuntimeGainMultiplier(true, 2, 1.0, 0.7, 0.5), 0.7);
  // Named VAE: the bundle contract's own gains, applied exactly once by the pipeline
  // (spec.effective_gain_multiplier is 1.0 for a VAE bundle).
  CHECK_EQ(ResolveRuntimeGainMultiplier(true, 3, 1.0, 1.0, 0.5), 1.0);

  CHECK(std::string(VaeStepOutcomeName(VaeStepOutcome::ACCEPTED_UNIQUE_STEP)) == "accepted_unique_step");
  CHECK(VaeStepOutcomeCommandsAction(VaeStepOutcome::ACCEPTED_DUPLICATE_STEP));
  CHECK(!VaeStepOutcomeCommandsAction(VaeStepOutcome::REJECTED_STALE_TOKEN));
  CHECK(!VaeStepOutcomeCommandsAction(VaeStepOutcome::REJECTED_FRAME_MISMATCH));
  CHECK(!VaeStepOutcomeCommandsAction(VaeStepOutcome::REJECTED_INVALID_ACTION));
}
}  // namespace

void VaeRecoveryDerivationAndReadiness()
{
  // The handover frame comes from the bundle's KNOWN clip length -- last progressive frame
  // index minus round(early_s * fps) -- so no ONNX probe is involved and simulation and
  // hardware derive the same frame from the same bundle.
  CHECK_EQ(VaeHandoverFrame(453, 50.0, 0.16), 444);  // installed tennis bundle, 8 frames early
  CHECK_EQ(VaeHandoverFrame(453, 50.0, 8.0 / 50.0), 444);
  CHECK_EQ(VaeHandoverFrame(453, 50.0, 0.0), 452);   // no early window: hand over at the end
  CHECK_EQ(VaeHandoverFrame(453, 0.0, 0.16), 452);   // unknown fps cannot invent an early window
  CHECK_EQ(VaeHandoverFrame(453, 50.0, 10.0), 0);    // an early window past the clip clamps to 0
  CHECK_EQ(VaeHandoverFrame(1, 50.0, 0.16), 0);
  CHECK_EQ(VaeHandoverFrame(0, 50.0, 0.16), 0);

  // Readiness depends only on the clip clock. The standing policy is not evaluated during tracking.
  CHECK(!VaeHandoverDue(443, 444));
  CHECK(VaeHandoverDue(444, 444));
  CHECK(VaeHandoverDue(452, 444));
  CHECK(!VaeHandoverDue(0, 444));
}

void HandoverWiring()
{
  // The control-loop hook is the one piece no unit test can execute, so the rule that selects the
  // armed lane is pinned here. This is exactly the bug the first sim rehearsal exposed: the hook's
  // outer gate tested the PPO arm flag, so an armed VAE engagement logged `vae_recovery_arm` and
  // then never reached its trigger. Arming the VAE handover must select the VAE lane.
  CHECK(ArmedHandoverLane(3, false, true) == HandoverArmed::VAE_TRACKING);  // VAE active + armed
  CHECK(ArmedHandoverLane(3, false, false) == HandoverArmed::NONE);         // VAE active, unarmed
  CHECK(ArmedHandoverLane(1, true, false) == HandoverArmed::PPO_TRACKING);  // PPO active + armed
  CHECK(ArmedHandoverLane(1, false, false) == HandoverArmed::NONE);
  // Arming one lane must never select the other lane's handover, and an armed lane that is not the
  // active lane must never fire.
  CHECK(ArmedHandoverLane(1, false, true) == HandoverArmed::NONE);
  CHECK(ArmedHandoverLane(3, true, false) == HandoverArmed::NONE);
  CHECK(ArmedHandoverLane(3, true, true) == HandoverArmed::VAE_TRACKING);
  CHECK(ArmedHandoverLane(1, true, true) == HandoverArmed::PPO_TRACKING);
  // Standing (0) and the SDK vendor lane (2) never hand over, whatever is armed.
  for (bool ppo : {false, true}) {
    for (bool vae : {false, true}) {
      CHECK(ArmedHandoverLane(0, ppo, vae) == HandoverArmed::NONE);
      CHECK(ArmedHandoverLane(2, ppo, vae) == HandoverArmed::NONE);
    }
  }
}

void VaeMemberMenuHelpers()
{
  const std::vector<std::string> expected = {
      "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r33",
      "r34", "r35", "r36", "r37", "r38", "r39", "r43", "r44"};
  std::vector<std::string> actual;
  for (int index = 0; index < 256; ++index) actual.push_back(VaeMemberRid(index));
  CHECK(actual.size() == 256);
  CHECK(std::equal(expected.begin(), expected.end(), actual.begin()));
  CHECK(actual[29] == "r64");
  CHECK(actual[255] == "r736");
  for (size_t i = 0; i < actual.size(); ++i) {
    CHECK(!actual[i].empty());
    for (size_t j = 0; j < i; ++j) CHECK(actual[j] != actual[i]);
  }
  CHECK(VaeMemberRid(-1).empty());

  for (int member_count = 1; member_count <= 256; ++member_count) {
    for (int index = 0; index < member_count; ++index) {
      int parsed = -1;
      std::string error;
      CHECK(ParseVaeMemberRid(VaeMemberRid(index), member_count, &parsed, &error));
      CHECK_EQ(parsed, index);
      CHECK(error.empty());
    }
  }

  const std::vector<std::string> malformed = {
      "", "3", "R3", "r", "r2", "r10", "r30", "rx3", "r3x", "r03",
      "r4 ", " r4", "r4\n", "r4\t", "r0", "r1", "r:"};
  for (const std::string &text : malformed) {
    int parsed = -1;
    std::string error;
    CHECK(!ParseVaeMemberRid(text, 16, &parsed, &error));
    CHECK(!error.empty());
  }
  int parsed = -1;
  std::string error;
  CHECK(!ParseVaeMemberRid("r44", 15, &parsed, &error));  // ordinal 16 is out of range
  CHECK(!ParseVaeMemberRid("r736", 255, &parsed, &error));  // ordinal 256 is out of range
  CHECK(ParseVaeMemberRid("r736", 256, &parsed, &error));
  CHECK_EQ(parsed, 255);
  CHECK(!ParseVaeMemberRid("r3", 0, &parsed, &error));
  CHECK(!ParseVaeMemberRid("r3", 16, nullptr, &error));

  // The payload accessor is addressed with the committed 0-based member index. The empty
  // bundle remains safely unselectable, and valid indices retain their teacher identities.
  VaeBundlePayload bundle;
  CHECK(bundle.SelectedMember(0) == nullptr);
  CHECK(bundle.member_count() == 0);
  VaeMemberPayload a, b;
  a.teacher_id = "tennis_000";
  b.teacher_id = "tennis_001";
  bundle.members.push_back(a);
  bundle.members.push_back(b);
  CHECK(bundle.member_count() == 2);
  CHECK(bundle.SelectedMember(0) != nullptr && bundle.SelectedMember(0)->teacher_id == "tennis_000");
  CHECK(bundle.SelectedMember(1) != nullptr && bundle.SelectedMember(1)->teacher_id == "tennis_001");

  // The menu byte table is pure: stop keys win even inside an id, Enter commits only a
  // non-empty buffer, digits are accepted only after a leading 'r', and mode keys fall through.
  CHECK(ClassifyVaeMenuByte("", '1') == VaeMenuAction::STOP);
  CHECK(ClassifyVaeMenuByte("r3", '0') == VaeMenuAction::STOP);
  CHECK(ClassifyVaeMenuByte("", '\n') == VaeMenuAction::CANCEL);
  CHECK(ClassifyVaeMenuByte("", '\r') == VaeMenuAction::CANCEL);
  CHECK(ClassifyVaeMenuByte("r3", '\n') == VaeMenuAction::COMMIT);
  CHECK(ClassifyVaeMenuByte("r", '3') == VaeMenuAction::APPEND);
  CHECK(ClassifyVaeMenuByte("", '3') == VaeMenuAction::IGNORE);
  CHECK(ClassifyVaeMenuByte("", 'r') == VaeMenuAction::APPEND);
  CHECK(ClassifyVaeMenuByte("r", '2') == VaeMenuAction::MODE_KEY);
  CHECK(ClassifyVaeMenuByte("r", '1') == VaeMenuAction::STOP);
  CHECK(ClassifyVaeMenuByte("", '\x7f') == VaeMenuAction::BACKSPACE);
  CHECK(ClassifyVaeMenuByte("", '\x08') == VaeMenuAction::BACKSPACE);
  CHECK(ClassifyVaeMenuByte("r3", '?') == VaeMenuAction::REPRINT);
  for (char mode_key : {'2', 'h', 'H', 's', 'S', 'a', 'A'}) {
    CHECK(ClassifyVaeMenuByte("r3", mode_key) == VaeMenuAction::MODE_KEY);
  }
  CHECK(ClassifyVaeMenuByte("r3", 'x') == VaeMenuAction::IGNORE);
  CHECK(ClassifyVaeMenuByte("r3", '\t') == VaeMenuAction::IGNORE);
}

void ActiveMotionVersusBundleAlias()
{
  // Production keeps TWO MotionReference objects: vae_bundle_.motion (the pristine member-0
  // alias, never advanced) and vae_active_motion_ (the engagement's copy that the clock
  // advances). AcceptVaeStepResult must advance the ACTIVE object, or every second request is
  // rejected as a frame mismatch. This test reproduces that wiring with distinct objects.
  std::string error;
  MotionReference bundle_alias, active;
  CHECK(bundle_alias.Load(MotionJson(4), kJoints, &error));
  CHECK(active.Load(MotionJson(4), kJoints, &error));
  VaeStepClock clock; clock.Reset();
  const VaeDeploymentContract contract = MakeContract();
  const uint64_t generation = 3;
  for (int step = 0; step < 3; ++step) {
    VaeStepResult result;
    result.policy_id = contract.policy_id; result.model_id = contract.model_id; result.contract_id = contract.contract_id;
    result.engagement_generation = generation;
    result.policy_step_token = AllocateVaeStepToken(&clock);
    result.reference_frame = active.current_frame();
    result.action.assign(static_cast<size_t>(contract.action_dim), 0.1F);
    for (size_t i = 0; i < result.action.size(); ++i) result.action[i] = 0.1F + 0.001F * static_cast<float>(i);
    VaeStepVerdict verdict = AcceptVaeStepResult(&clock, &active, contract, generation, result, true);
    CHECK(verdict.outcome == VaeStepOutcome::ACCEPTED_UNIQUE_STEP);
    // The alias must stay pristine: advancing the clock can never touch the bundle copy.
    CHECK(bundle_alias.current_frame() == 0);
  }
  CHECK(active.current_frame() == 3);
  // A stale request built against the alias (frame 0) is a frame mismatch against the active
  // clock (frame 3), exactly the failure mode the wrong-object bug produced.
  VaeStepResult stale;
  stale.policy_id = contract.policy_id; stale.model_id = contract.model_id; stale.contract_id = contract.contract_id;
  stale.engagement_generation = generation;
  stale.policy_step_token = AllocateVaeStepToken(&clock);
  stale.reference_frame = bundle_alias.current_frame();
  stale.action.assign(static_cast<size_t>(contract.action_dim), 0.1F);
  VaeStepVerdict verdict = AcceptVaeStepResult(&clock, &active, contract, generation, stale, true);
  CHECK(verdict.outcome == VaeStepOutcome::REJECTED_FRAME_MISMATCH);
}

void VaeMemberEvidenceFollowsTheMember()
{
  // A v3 bundle shares one student, but every member carries its own deployment contract, motion
  // table and parity fixture. The run manifest names the member the run plays, so the published
  // fields must come from the committed member's payload - the bundle's member-0 alias is what
  // reported a tennis_001 run (340 frames) as tennis_000 (453 frames).
  std::string error;
  VaeMemberPayload member0, member1;
  member0.teacher_id = "tennis_000";
  CHECK(member0.motion.Load(MotionJson(453), kJoints, &error));
  member0.contract = MakeContract();
  member0.contract.contract_id = "contract-tennis_000";
  member0.contract_sha256 = "contract-sha-000";
  member0.motion_sha256 = "motion-sha-000";
  member0.parity_sha256 = "parity-sha-000";

  member1.teacher_id = "tennis_001";
  CHECK(member1.motion.Load(MotionJson(340), kJoints, &error));
  member1.contract = MakeContract();
  member1.contract.contract_id = "contract-tennis_001";
  member1.contract.endpoint = "hold_final_reference_continue_inference";
  member1.contract_sha256 = "contract-sha-001";
  member1.motion_sha256 = "motion-sha-001";
  member1.parity_sha256 = "parity-sha-001";

  const VaeMemberEvidence e0 = VaeMemberEvidenceOf(member0);
  const VaeMemberEvidence e1 = VaeMemberEvidenceOf(member1);
  CHECK_EQ(e1.contract_id, "contract-tennis_001");
  CHECK_EQ(e1.contract_sha256, "contract-sha-001");
  CHECK_EQ(e1.motion_sha256, "motion-sha-001");
  CHECK_EQ(e1.parity_sha256, "parity-sha-001");
  CHECK_EQ(e1.motion_frames, 340);
  CHECK_EQ(e1.motion_fps, 50.0);
  CHECK_EQ(e1.endpoint, "hold_final_reference_continue_inference");
  CHECK_EQ(e1.anchor_name, "torso_link");
  CHECK_EQ(e1.anchor_source, "pelvis_imu_plus_waist_fk");
  CHECK_EQ(e1.deployment_measurement_requirement, "pelvis_imu_plus_waist_fk");
  // The two members cannot collapse onto one identity.
  CHECK_EQ(e0.contract_id, "contract-tennis_000");
  CHECK_EQ(e0.motion_frames, 453);
  CHECK(e1.contract_id != e0.contract_id);
  CHECK(e1.motion_sha256 != e0.motion_sha256);
  CHECK(e1.motion_frames != e0.motion_frames);

  // The engagement path resolves the member through the bundle, so the committed index - not
  // member 0 - must be what the manifest is built from.
  VaeBundlePayload bundle;
  bundle.members.push_back(member0);
  bundle.members.push_back(member1);
  const VaeMemberPayload *committed = bundle.SelectedMember(1);
  CHECK(committed != nullptr);
  CHECK_EQ(committed->teacher_id, "tennis_001");
  const VaeMemberEvidence committed_evidence = VaeMemberEvidenceOf(*committed);
  CHECK_EQ(committed_evidence.contract_id, "contract-tennis_001");
  CHECK_EQ(committed_evidence.motion_frames, 340);
  CHECK_EQ(VaeMemberEvidenceOf(*bundle.SelectedMember(0)).motion_frames, 453);
}

int main()
{
  RequestLockstepAndImmutability();
  AcceptanceRejections();
  EntryAndSwitchReset();
  HeldReferenceFrame();
  EndpointHold();
  EngagementRefusals();
  MenuOpenClassification();
  VaeRecoveryDerivationAndReadiness();
  HandoverWiring();
  SimHarnessReleaseGate();
  UnchangedLaneGainsAndOutcomes();
  VaeMemberMenuHelpers();
  VaeMemberEvidenceFollowsTheMember();
  ActiveMotionVersusBundleAlias();
  if (failures == 0) std::cout << "vae runtime tests: all passed\n";
  return failures ? 1 : 0;
}
