// Offline proof for the four G1 source runners.
// The manager path is compared with the frozen direct command path and baseline.

#include <Eigen/Dense>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

#include "x2_rl_deploy_controller/canonical_command_trace.h"
#include "x2_rl_deploy_controller/command_composition.h"
#include "x2_rl_deploy_controller/policy_manager.h"
#include "x2_rl_deploy_controller/source_runners.h"
#include "x2_rl_deploy_controller/twist_command_source.h"
#include "x2_rl_deploy_controller/vae_runner.h"
#include "test_support.h"

using x2_test::failures;

namespace
{

#define CHECK_NEAR(actual, expected, tolerance) X2_TEST_CHECK_NEAR_WITHOUT_TOLERANCE_17G(actual, expected, tolerance)

constexpr double kDtS = 0.05;
constexpr double kGainMultiplier = 1.25;

std::vector<std::string> FullJointNames()
{
  return {"left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
          "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
          "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
          "right_wrist_pitch_joint", "right_wrist_yaw_joint", "head_pitch_joint", "head_yaw_joint",
          "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
          "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
          "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
          "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"};
}

std::map<std::string, std::vector<std::string>> FullGroups(const std::vector<std::string>& names)
{
  return {{"arm", {names.begin(), names.begin() + 14}},
          {"head", {names.begin() + 14, names.begin() + 16}},
          {"leg", {names.begin() + 16, names.begin() + 28}},
          {"waist", {names.begin() + 28, names.end()}}};
}

RobotModel FullRobotModel(const std::vector<std::string>& names)
{
  const auto groups = FullGroups(names);
  RobotModel model;
  for (const char* group : {"arm", "head", "leg", "waist"}) {
    model.groups.push_back(RobotJointGroup{group, groups.at(group)});
  }
  return model;
}

PolicyMetadata MakeMetadata(const std::vector<std::string>& names, double offset)
{
  PolicyMetadata metadata;
  metadata.joint_names = names;
  for (std::size_t i = 0; i < names.size(); ++i) {
    metadata.default_joint_pos.push_back(offset + 0.01 * static_cast<double>(i + 1));
    metadata.joint_stiffness.push_back(10.0 + static_cast<double>(i));
    metadata.joint_damping.push_back(1.0 + 0.1 * static_cast<double>(i));
    metadata.action_scale.push_back(0.02 + 0.001 * static_cast<double>(i));
  }
  metadata.observation_names = {"base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command"};
  metadata.observation_terms_scale.assign(6, 1.0);
  metadata.command_names = {"twist"};
  metadata.observation_terms_history_length.assign(6, 0);
  metadata.observation_terms_flatten_history_dim.assign(6, true);
  metadata.has_supported_observation_contract = true;
  metadata.observation_contract_profile = MetadataCompatibilityProfile::LEGACY_X2_OBSERVATION_V1;
  return metadata;
}

PolicyMetadata MakeTrackingMetadata(const std::vector<std::string>& names, double offset)
{
  PolicyMetadata metadata = MakeMetadata(names, offset);
  metadata.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                                "joint_pos", "joint_vel", "actions"};
  metadata.observation_terms_scale.assign(7, 1.0);
  metadata.command_names = {"motion"};
  metadata.observation_terms_history_length.assign(7, 0);
  metadata.observation_terms_flatten_history_dim.assign(7, true);
  return metadata;
}

PolicyMetadata MakeVendorMetadata(const std::vector<std::string>& names)
{
  PolicyMetadata metadata = MakeMetadata(names, 0.3);
  metadata.observation_names = {"reference_joint_pos", "reference_joint_vel", "projected_gravity", "base_ang_vel",
                                "joint_pos", "joint_vel", "actions"};
  metadata.observation_terms_scale = {1.0, 1.0, 1.0, 0.25, 1.0, 0.05, 1.0};
  metadata.command_names.clear();
  metadata.observation_terms_history_length.assign(7, 0);
  metadata.observation_terms_flatten_history_dim.assign(7, true);
  return metadata;
}

Eigen::VectorXf FixedAction(int count, float offset)
{
  Eigen::VectorXf action(count);
  for (int i = 0; i < count; ++i) action(i) = offset + 0.01F * static_cast<float>(i + 1);
  return action;
}

Eigen::VectorXd FixedMeasured(int count)
{
  Eigen::VectorXd measured(count);
  for (int i = 0; i < count; ++i) measured(i) = 0.15 + 0.003 * static_cast<double>(i);
  return measured;
}

void SeedLastPublished(const std::vector<std::string>& names, std::map<std::string, double>* position,
                       std::map<std::string, double>* stiffness, std::map<std::string, double>* damping)
{
  for (std::size_t i = 0; i < names.size(); ++i) {
    (*position)[names[i]] = 0.8 + 0.004 * static_cast<double>(i);
    (*stiffness)[names[i]] = 2.0 + 0.05 * static_cast<double>(i);
    (*damping)[names[i]] = 0.2 + 0.01 * static_cast<double>(i);
  }
}

void Commit(const CommandComposition& composition, std::map<std::string, double>* position,
            std::map<std::string, double>* stiffness, std::map<std::string, double>* damping)
{
  for (const auto& group : composition.groups) {
    for (const auto& joint : group.joints) {
      (*position)[joint.name] = joint.position;
      (*stiffness)[joint.name] = joint.stiffness;
      (*damping)[joint.name] = joint.damping;
    }
  }
}

void Record(const CommandComposition& composition, CanonicalCommandTraceSink* sink)
{
  std::string error;
  CHECK(sink->Record(composition, &error));
}

CommandComposition FromPublished(const PublishedCommand& command)
{
  CommandComposition result;
  for (const DispatchGroup& source_group : command.groups) {
    ComposedGroupCommand group;
    group.name = source_group.name;
    for (const JointCommand& source_joint : source_group.joints) {
      ComposedJointCommand joint;
      joint.name = source_joint.name;
      joint.position = source_joint.position;
      joint.velocity = source_joint.velocity.empty() ? 0.0 : source_joint.velocity.front();
      joint.effort = source_joint.effort.empty() ? 0.0 : source_joint.effort.front();
      joint.stiffness = source_joint.stiffness;
      joint.damping = source_joint.damping;
      group.joints.push_back(std::move(joint));
    }
    result.groups.push_back(std::move(group));
  }
  return result;
}

std::string ReadFile(const std::string& path)
{
  std::ifstream input(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
}

class FixedObservationAdapter final : public PolicyObservationAdapter
{
 public:
  explicit FixedObservationAdapter(std::string name) : name_(std::move(name)) {}
  const std::string& name() const override { return name_; }
  bool BuildObservation(const ObservationAdapterInput& input, MonotonicTimeUs captured_us,
                        Generation generation, Observation* observation, std::string* error) const override
  {
    if (observation == nullptr) {
      if (error != nullptr) *error = "observation output is null";
      return false;
    }
    observation->tag = ObservationTag{name_, captured_us, generation, {}, 0, -1};
    observation->joints = input.joints;
    observation->imus = input.imus;
    observation->values = input.values;
    if (error != nullptr) error->clear();
    return true;
  }
 private:
  std::string name_;
};

class ScriptedEngine final : public PolicyEngine
{
 public:
  explicit ScriptedEngine(EngineOutput output, bool block_prepare = false, int prepare_delay_ms = 0,
                         int run_delay_ms = 0)
  : output_(std::move(output)), block_prepare_(block_prepare), prepare_delay_ms_(prepare_delay_ms),
    run_delay_ms_(run_delay_ms) {}

  bool Prepare(std::string* error) override
  {
    prepare_thread = std::this_thread::get_id();
    prepare_started.store(true, std::memory_order_release);
    prepare_cv_.notify_all();
    if (prepare_delay_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(prepare_delay_ms_));
    {
      std::unique_lock<std::mutex> lock(mutex_);
      prepare_cv_.notify_all();
      prepare_cv_.wait(lock, [this] { return !block_prepare_ || release_prepare_; });
    }
    prepare_finished.store(true, std::memory_order_release);
    if (error != nullptr) error->clear();
    return true;
  }

  bool Run(const EngineInput& input, EngineOutput* output, std::string* error) override
  {
    run_thread = std::this_thread::get_id();
    last_time_step = input.time_step;
    last_input = input;
    ++run_count;
    if (run_delay_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(run_delay_ms_));
    if (output == nullptr) {
      if (error != nullptr) *error = "scripted output is null";
      return false;
    }
    *output = output_;
    if (error != nullptr) error->clear();
    return true;
  }

  void WaitForPrepareStart()
  {
    std::unique_lock<std::mutex> lock(mutex_);
    prepare_cv_.wait(lock, [this] { return prepare_started.load(std::memory_order_acquire); });
  }
  void ReleasePrepare()
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      release_prepare_ = true;
    }
    prepare_cv_.notify_all();
  }

  EngineOutput output_;
  bool block_prepare_{false};
  int prepare_delay_ms_{0};
  int run_delay_ms_{0};
  std::atomic<bool> prepare_started{false};
  std::atomic<bool> prepare_finished{false};
  std::atomic<int> run_count{0};
  std::thread::id prepare_thread;
  std::thread::id run_thread;
  float last_time_step{0.0F};
  EngineInput last_input;

 private:
  std::mutex mutex_;
  std::condition_variable prepare_cv_;
  bool release_prepare_{false};
};

EngineOutput ActionOutput(const Eigen::VectorXf& action)
{
  EngineOutput output;
  output.action.assign(action.data(), action.data() + action.size());
  return output;
}

EngineOutput TrackingOutput(const Eigen::VectorXf& action)
{
  EngineOutput output = ActionOutput(action);
  output.reference_position.assign(static_cast<std::size_t>(action.size()), 0.0F);
  output.reference_velocity.assign(static_cast<std::size_t>(action.size()), 0.0F);
  output.body_count = 3;
  output.reference_body_quaternion.assign(12, 0.0F);
  for (std::size_t i = 0; i < 3; ++i) output.reference_body_quaternion[i * 4] = 1.0F;
  return output;
}

EngineOutput VendorOutput(const Eigen::VectorXf& action)
{
  EngineOutput output = ActionOutput(action);
  output.reference_position.assign(static_cast<std::size_t>(action.size()), 0.0F);
  output.reference_velocity.assign(static_cast<std::size_t>(action.size()), 0.0F);
  return output;
}

Observation MakeObservation(const std::string& adaptor, Generation generation, std::size_t width,
                            const std::vector<std::string>& names, const Eigen::VectorXd& measured)
{
  Observation observation;
  observation.tag.adaptor = adaptor;
  observation.tag.generation = generation;
  observation.values.assign(width, 0.0);
  for (std::size_t i = 0; i < names.size(); ++i) {
    observation.joints.push_back({names[i], measured(static_cast<Eigen::Index>(i)), 0.12});
  }
  return observation;
}

/// Build a manager observation through the runner's own adapter, the way the runtime does in
/// FeedManagerObservations: the flat values vector is the adapter output for this context, so the
/// previous-action term is `prev_action` and not a zero filler.
Observation AdapterObservation(SourceRunnerBase* runner, const std::string& adaptor,
                               Generation generation, const std::vector<std::string>& names,
                               const Eigen::VectorXd& measured, const Eigen::VectorXd& prev_action)
{
  AdapterObsContext context;
  context.ang_vel = Eigen::Vector3f::Zero();
  context.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);
  context.joint_pos = measured.cast<float>();
  context.joint_vel = Eigen::VectorXf::Zero(static_cast<Eigen::Index>(names.size()));
  context.prev_action = prev_action.cast<float>();
  context.command = Eigen::Vector3f::Zero();
  Eigen::VectorXf values;
  std::string error;
  CHECK(runner->BuildObservation(context, &values, &error));
  Observation observation;
  observation.tag.adaptor = adaptor;
  observation.tag.generation = generation;
  observation.values.assign(values.data(), values.data() + values.size());
  for (std::size_t i = 0; i < names.size(); ++i) {
    observation.joints.push_back({names[i], measured(static_cast<Eigen::Index>(i)), 0.0});
  }
  return observation;
}

std::vector<std::string> VaeJointNames()
{
  return {"left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
          "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint",
          "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint",
          "right_ankle_roll_joint", "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
          "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
          "left_elbow_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint", "left_wrist_roll_joint",
          "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
          "right_elbow_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_roll_joint",
          "head_yaw_joint", "head_pitch_joint"};
}

std::string VaeMotionJson(const std::vector<std::string>& names, int frames)
{
  std::ostringstream out;
  out << "{\"format\":\"mjlab-vae-motion\",\"version\":2,\"frames\":"
      << frames << ",\"fps\":50,\"joint_order\":[";
  for (std::size_t i = 0; i < names.size(); ++i) out << (i ? "," : "") << "\"" << names[i] << "\"";
  out << "],\"q\":[";
  for (int frame = 0; frame < frames; ++frame) {
    out << (frame ? "," : "") << "[";
    for (std::size_t i = 0; i < names.size(); ++i) out << (i ? "," : "") << (i + frame);
    out << "]";
  }
  out << "],\"dq\":[";
  for (int frame = 0; frame < frames; ++frame) {
    out << (frame ? "," : "") << "[";
    for (std::size_t i = 0; i < names.size(); ++i) out << (i ? "," : "") << (0.1 * frame);
    out << "]";
  }
  out << "],\"anchor_quat_wxyz\":[";
  for (int frame = 0; frame < frames; ++frame) out << (frame ? "," : "") << "[1,0,0,0]";
  return out.str() + "]}";
}

VaeDeploymentContract TestVaeContract(const std::vector<std::string>& names)
{
  VaeDeploymentContract contract;
  contract.policy_id = "vae-runner-test";
  contract.model_id = "vae-model-test";
  contract.contract_id = "vae-contract-test";
  contract.teacher_id = "vae-teacher-test";
  contract.version = 2;
  contract.reference_dim = 68;
  contract.conditioning_dim = 99;
  contract.latent_dim = 32;
  contract.action_dim = static_cast<int>(names.size());
  contract.control_hz = 50.0;
  contract.control_period_s = 0.02;
  contract.reference_fps = 50.0;
  contract.endpoint = "hold_final_reference_continue_inference";
  contract.joint_names = names;
  contract.default_joint_position.resize(names.size());
  contract.action_scales.assign(names.size(), 0.25F);
  contract.kp.assign(names.size(), 40.0F);
  contract.kd.assign(names.size(), 2.0F);
  for (std::size_t i = 0; i < names.size(); ++i) contract.default_joint_position[i] = 0.1F + 0.001F * i;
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

VaeSensorSnapshot TestVaeSensor(const std::vector<std::string>& names,
                                const Eigen::VectorXd& measured)
{
  VaeSensorSnapshot sensor;
  sensor.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);
  sensor.gyro = Eigen::Vector3f(0.01F, 0.02F, 0.03F);
  sensor.joint_position.resize(static_cast<Eigen::Index>(names.size()));
  sensor.joint_velocity = Eigen::VectorXf::Zero(static_cast<Eigen::Index>(names.size()));
  for (std::size_t i = 0; i < names.size(); ++i) sensor.joint_position(static_cast<Eigen::Index>(i)) = measured(static_cast<Eigen::Index>(i));
  sensor.pelvis_quat_w = Eigen::Quaternionf::Identity();
  sensor.torso_quat_w = Eigen::Quaternionf::Identity();
  sensor.waist_ypr = Eigen::Vector3f::Zero();
  return sensor;
}

SourceRunnerOptions PolicyOptions(const std::string& id, const std::string& adaptor,
                                  const PolicyMetadata& metadata, std::size_t observation_size,
                                  const Eigen::VectorXd& measured)
{
  SourceRunnerOptions options;
  options.runner_id = id;
  options.adaptor_name = adaptor;
  options.metadata = metadata;
  options.pipeline_params.blend_s = 0.1;
  options.pipeline_params.clamp_to_limits = false;
  options.gain_multiplier = kGainMultiplier;
  options.inference_dt_s = kDtS;
  options.observation_size = observation_size;
  options.cadence = Cadence{50.0, false, 1};
  options.initial_measured = measured;
  options.initial_stiffness = Eigen::VectorXd::Constant(measured.size(), 2.0);
  options.initial_damping = Eigen::VectorXd::Constant(measured.size(), 0.2);
  return options;
}

VaeRunnerOptions VaeOptions(const std::string& id, const std::string& adaptor,
                            const std::vector<std::string>& names,
                            const Eigen::VectorXd& measured)
{
  VaeRunnerOptions options;
  options.contract = TestVaeContract(names);
  PolicyMetadata metadata = MakeMetadata(names, 0.0);
  metadata.default_joint_pos.assign(options.contract.default_joint_position.begin(),
                                    options.contract.default_joint_position.end());
  metadata.action_scale.assign(options.contract.action_scales.begin(), options.contract.action_scales.end());
  metadata.joint_stiffness.assign(options.contract.kp.begin(), options.contract.kp.end());
  metadata.joint_damping.assign(options.contract.kd.begin(), options.contract.kd.end());
  options.source = PolicyOptions(id, adaptor, metadata, 0, measured);
  options.source.cadence = Cadence{50.0, true, 1};
  options.sensor_builder = [names, measured](const Observation&, VaeSensorSnapshot* sensor,
                                              std::string* error) {
    if (sensor == nullptr) {
      if (error != nullptr) *error = "null VAE sensor output";
      return false;
    }
    *sensor = TestVaeSensor(names, measured);
    if (error != nullptr) error->clear();
    return true;
  };
  return options;
}

std::unique_ptr<VaeRunner> MakeVaeRunner(const std::string& id, const std::string& adaptor,
                                         const std::vector<std::string>& names,
                                         const Eigen::VectorXd& measured,
                                         std::unique_ptr<ScriptedEngine> engine)
{
  VaeRunnerOptions options = VaeOptions(id, adaptor, names, measured);
  auto motion = std::make_unique<MotionReference>();
  std::string error;
  CHECK(motion->Load(VaeMotionJson(names, 6), names, &error));
  auto adapter = std::make_unique<VaeTrackingAdapter>();
  return std::make_unique<VaeRunner>(std::move(options), std::move(motion), std::move(adapter),
                                     std::move(engine));
}

void ConfigureManager(PolicyManager* manager, const std::string& id, const std::string& adaptor,
                      std::unique_ptr<PolicyRunner> runner)
{
  std::string error;
  CHECK(manager->RegisterAdaptor(std::make_unique<FixedObservationAdapter>(adaptor), &error));
  CHECK(manager->RegisterRunner(RunnerRegistration{id, adaptor, 1}, std::move(runner), &error));
}

void DirectPolicy(const PolicyMetadata& metadata, const std::map<std::string, std::vector<std::string>>& groups,
                  const Eigen::VectorXf& action, CanonicalCommandTraceSink* sink)
{
  JointCommandPipeline pipeline;
  JointCommandPipeline::Params params;
  params.blend_s = 0.1;
  params.clamp_to_limits = false;
  pipeline.Init(metadata, params, nullptr);
  const Eigen::VectorXd measured = FixedMeasured(static_cast<int>(metadata.joint_names.size()));
  pipeline.BeginEngagement(measured, Eigen::VectorXd::Constant(measured.size(), 2.0),
                           Eigen::VectorXd::Constant(measured.size(), 0.2));
  std::map<std::string, double> last_position, last_stiffness, last_damping;
  SeedLastPublished(FullJointNames(), &last_position, &last_stiffness, &last_damping);
  std::map<std::string, double> position, stiffness, damping;
  for (int i = 0; i < 3; ++i) {
    std::string error;
    CHECK(pipeline.Step(action, measured, kDtS, kGainMultiplier, {}, &position, &stiffness, &damping, &error));
    const CommandComposition command = ComposeCommandGroups(groups, position, stiffness, damping,
                                                             last_position, last_stiffness, last_damping);
    Record(command, sink);
    Commit(command, &last_position, &last_stiffness, &last_damping);
  }
}

void DirectHold(const PolicyMetadata& metadata, const std::map<std::string, std::vector<std::string>>& groups,
                CanonicalCommandTraceSink* sink)
{
  JointCommandPipeline pipeline;
  JointCommandPipeline::Params params;
  params.jd_pose.resize(31);
  params.jd_stiffness.resize(31);
  params.jd_damping.resize(31);
  for (int i = 0; i < 31; ++i) {
    params.jd_pose(i) = 0.6 + 0.005 * i;
    params.jd_stiffness(i) = 30.0 + i;
    params.jd_damping(i) = 3.0 + 0.1 * i;
  }
  pipeline.Init(metadata, params, nullptr);
  const Eigen::VectorXd measured = FixedMeasured(31);
  std::map<std::string, double> last_position, last_stiffness, last_damping;
  SeedLastPublished(FullJointNames(), &last_position, &last_stiffness, &last_damping);
  std::map<std::string, double> position, stiffness, damping;
  for (int i = 0; i < 4; ++i) {
    std::string error;
    CHECK(pipeline.JointDefaultStep(measured, kDtS, 0.15, kGainMultiplier, {}, &position, &stiffness, &damping, &error));
    const CommandComposition command = ComposeCommandGroups(groups, position, stiffness, damping,
                                                             last_position, last_stiffness, last_damping);
    Record(command, sink);
    Commit(command, &last_position, &last_stiffness, &last_damping);
  }
}

bool TickUntilAccepted(PolicyManager* manager, const std::string& runner_id,
                       const Observation& observation, Tick* tick, std::string* error)
{
  for (int attempt = 0; attempt < 2000; ++attempt) {
    if (!manager->SetObservation(runner_id, observation, error)) return false;
    const TickResult result = manager->Tick(++(*tick));
    if (result.command_accepted) return true;
    std::this_thread::sleep_for(std::chrono::microseconds(1000));
  }
  return false;
}

void ManagerPolicy(const std::vector<std::string>& full_names, const PolicyMetadata& metadata,
                   const std::string& id, const std::string& adaptor, std::size_t width,
                   const Eigen::VectorXf& action, bool tracking, CanonicalCommandTraceSink* sink)
{
  const Eigen::VectorXd measured = FixedMeasured(static_cast<int>(metadata.joint_names.size()));
  auto engine = std::make_unique<ScriptedEngine>(tracking ? TrackingOutput(action) : ActionOutput(action));
  std::unique_ptr<PolicyRunner> runner;
  if (tracking) {
    auto adapter = std::make_unique<TrackingAdapter>();
    adapter->Init(metadata, "obs", "actions", "torso_link", {"pelvis", "torso_link", "head"});
    auto concrete = std::make_unique<TrackingRunner>(PolicyOptions(id, adaptor, metadata, width, measured),
                                                      std::move(adapter), std::move(engine));
    std::string error;
    CHECK(concrete->BeginReference(Eigen::Quaternionf::Identity(), Eigen::VectorXf::Zero(31),
                                   Eigen::VectorXf::Zero(31), Eigen::Quaternionf::Identity(), 0.0, 1.0, &error));
    runner = std::move(concrete);
  } else {
    auto adapter = std::make_unique<VelocityAdapter>();
    adapter->Init(metadata, "obs", "actions");
    runner = std::make_unique<StandingRunner>(PolicyOptions(id, adaptor, metadata, width, measured),
                                               std::move(adapter), std::move(engine));
  }
  PolicyManager manager(PolicyManagerConfig{FullRobotModel(full_names), 50.0, 3, {}, {}});
  ConfigureManager(&manager, id, adaptor, std::move(runner));
  std::string error;
  CHECK(manager.Warm(id, &error));
  const Observation observation = MakeObservation(adaptor, 1, width, metadata.joint_names, measured);
  Tick tick = 0;
  CHECK(TickUntilAccepted(&manager, id, observation, &tick, &error));
  CHECK(manager.owner() == id);
  PublishedCommand command;
  CHECK(manager.ReadPublishable(&command));
  Record(FromPublished(command), sink);
  for (int i = 0; i < 2; ++i) {
    CHECK(TickUntilAccepted(&manager, id, observation, &tick, &error));
    CHECK(manager.ReadPublishable(&command));
    Record(FromPublished(command), sink);
  }
}

HoldRunnerOptions HoldOptions(const std::vector<std::string>& names, const PolicyMetadata& metadata,
                              const std::string& id, const std::string& adaptor)
{
  HoldRunnerOptions options;
  options.runner_id = id;
  options.adaptor_name = adaptor;
  options.metadata = metadata;
  options.minimum_duration_s = 0.15;
  options.gain_multiplier = kGainMultiplier;
  options.pipeline_params.jd_pose.resize(31);
  options.pipeline_params.jd_stiffness.resize(31);
  options.pipeline_params.jd_damping.resize(31);
  for (int i = 0; i < 31; ++i) {
    options.pipeline_params.jd_pose(i) = 0.6 + 0.005 * i;
    options.pipeline_params.jd_stiffness(i) = 30.0 + i;
    options.pipeline_params.jd_damping(i) = 3.0 + 0.1 * i;
  }
  (void)names;
  return options;
}

void ManagerHold(const std::vector<std::string>& names, const PolicyMetadata& metadata,
                 CanonicalCommandTraceSink* sink)
{
  auto runner = std::make_unique<JointDefaultRunner>(HoldOptions(names, metadata, "hold", "hold-adaptor"));
  JointDefaultRunner* hold = runner.get();
  PolicyManager manager(PolicyManagerConfig{FullRobotModel(names), 50.0, 3, {}, {}});
  ConfigureManager(&manager, "hold", "hold-adaptor", std::move(runner));
  std::string error;
  CHECK(manager.Warm("hold", &error));
  const Eigen::VectorXd measured = FixedMeasured(31);
  const Observation observation = MakeObservation("hold-adaptor", 1, 0, names, measured);
  for (int i = 0; i < 4; ++i) {
    CHECK(hold->AdvanceControlStep(measured, kDtS, &error));
    CHECK(manager.SetObservation("hold", observation, &error));
    CHECK(manager.Tick(static_cast<Tick>(i + 1)).command_accepted);
    PublishedCommand command;
    CHECK(manager.ReadPublishable(&command));
    Record(FromPublished(command), sink);
  }
}

void ManagerVendor(const std::vector<std::string>& full_names, const PolicyMetadata& vendor_metadata,
                   CanonicalCommandTraceSink* sink)
{
  std::vector<std::string> vendor_names(full_names.begin(), full_names.begin() + 14);
  vendor_names.insert(vendor_names.end(), full_names.begin() + 16, full_names.end());
  const Eigen::VectorXd measured = FixedMeasured(29);
  auto adapter = std::make_unique<VendorTrackingAdapter>();
  adapter->Init(vendor_metadata);
  auto vendor = std::make_unique<VendorRunner>(
      PolicyOptions("vendor", "vendor-adaptor", vendor_metadata, 151, measured), std::move(adapter),
      std::make_unique<ScriptedEngine>(VendorOutput(FixedAction(29, 0.02F))));
  std::string error;
  CHECK(vendor->BeginReference(Eigen::VectorXf::Zero(29), Eigen::VectorXf::Zero(29), 1.0, 1.0, &error));

  // Seed a full-model predecessor.  Its head fields are the frozen fallback; its other gains
  // are 2/.2, which are the legacy vendor pipeline's entry blend values.
  HoldRunnerOptions seed_options = HoldOptions(full_names, MakeMetadata(full_names, 0.0), "seed", "seed-adaptor");
  std::map<std::string, double> seed_position, seed_stiffness, seed_damping;
  SeedLastPublished(full_names, &seed_position, &seed_stiffness, &seed_damping);
  Eigen::VectorXd seed_measured(31);
  for (int i = 0; i < 31; ++i) {
    seed_options.pipeline_params.jd_pose(i) = seed_position[full_names[static_cast<std::size_t>(i)]];
    seed_options.pipeline_params.jd_stiffness(i) = (i == 14 || i == 15) ? seed_stiffness[full_names[static_cast<std::size_t>(i)]] : 2.0;
    seed_options.pipeline_params.jd_damping(i) = (i == 14 || i == 15) ? seed_damping[full_names[static_cast<std::size_t>(i)]] : 0.2;
    seed_measured(i) = seed_options.pipeline_params.jd_pose(i);
  }
  auto seed = std::make_unique<JointDefaultRunner>(seed_options);
  JointDefaultRunner* seed_ptr = seed.get();
  PolicyManager manager(PolicyManagerConfig{FullRobotModel(full_names), 50.0, 3, {}, {}});
  ConfigureManager(&manager, "seed", "seed-adaptor", std::move(seed));
  CHECK(manager.RegisterAdaptor(std::make_unique<FixedObservationAdapter>("vendor-adaptor"), &error));
  CHECK(manager.RegisterRunner(RunnerRegistration{"vendor", "vendor-adaptor", 1}, std::move(vendor), &error));
  CHECK(manager.Warm("seed", &error));
  CHECK(seed_ptr->AdvanceControlStep(seed_measured, 0.0, &error));
  const Observation seed_observation = MakeObservation("seed-adaptor", 1, 0, full_names, seed_measured);
  CHECK(manager.SetObservation("seed", seed_observation, &error));
  CHECK(manager.Tick(1).command_accepted);
  CHECK(manager.SetMeasuredPositions([&] {
    // One physically consistent handover pose: a joint the vendor policy owns keeps the same
    // measured value the vendor pipeline was constructed with, by joint name, and every other
    // model joint keeps the full-model value.  Two different index conventions for one pose would
    // make the entry blend disagree with the successor's own engagement for no physical reason.
    const Eigen::VectorXd full_measured = FixedMeasured(31);
    std::vector<MeasuredJoint> result;
    for (std::size_t i = 0; i < full_names.size(); ++i) {
      const std::string& name = full_names[i];
      const auto vendor_it =
          std::find(vendor_metadata.joint_names.begin(), vendor_metadata.joint_names.end(), name);
      const double position =
          vendor_it == vendor_metadata.joint_names.end()
              ? full_measured(static_cast<Eigen::Index>(i))
              : measured(static_cast<Eigen::Index>(vendor_it - vendor_metadata.joint_names.begin()));
      result.push_back({name, position});
    }
    return result;
  }(), &error));

  CHECK(manager.Warm("vendor", &error));
  const Observation vendor_observation = MakeObservation("vendor-adaptor", 1, 151, vendor_names, measured);
  bool transferred = false;
  for (int i = 0; i < 2000 && !transferred; ++i) {
    CHECK(manager.SetObservation("seed", seed_observation, &error));
    CHECK(manager.SetObservation("vendor", vendor_observation, &error));
    transferred = manager.Tick(static_cast<Tick>(i + 2)).ownership_transferred;
    if (!transferred) std::this_thread::sleep_for(std::chrono::microseconds(1000));
  }
  CHECK(transferred);
  PublishedCommand command;
  CHECK(manager.ReadPublishable(&command));
  Record(FromPublished(command), sink);
  Tick tick = 10000;
  for (int i = 0; i < 2; ++i) {
    CHECK(TickUntilAccepted(&manager, "vendor", vendor_observation, &tick, &error));
    CHECK(manager.ReadPublishable(&command));
    Record(FromPublished(command), sink);
  }
}

void VaeRunnerIdentityAndReceipt(const std::vector<std::string>& names)
{
  const Eigen::VectorXd measured = FixedMeasured(static_cast<int>(names.size()));
  auto engine = std::make_unique<ScriptedEngine>(ActionOutput(FixedAction(31, 0.07F)));
  ScriptedEngine* engine_ptr = engine.get();
  auto runner = MakeVaeRunner("vae", "vae-adaptor", names, measured, std::move(engine));
  VaeRunner* runner_ptr = runner.get();
  PolicyManager manager(PolicyManagerConfig{FullRobotModel(names), 50.0, 3, {}, {}});
  ConfigureManager(&manager, "vae", "vae-adaptor", std::move(runner));
  std::string error;
  CHECK(manager.Warm("vae", &error));
  const Observation observation = MakeObservation("vae-adaptor", 1, 0, names, measured);
  Tick tick = 0;
  CHECK(TickUntilAccepted(&manager, "vae", observation, &tick, &error));
  CHECK(manager.owner() == "vae");
  CHECK(runner_ptr->motion()->current_frame() == 1);
  CHECK(runner_ptr->next_step_token() == 1);
  CHECK(engine_ptr->last_input.step_token == 1);
  CHECK(engine_ptr->last_input.reference.size() == 68);
  CHECK(engine_ptr->last_input.conditioning.size() == 99);
  CHECK(engine_ptr->last_input.previous_action.size() == 31);
  CHECK(engine_ptr->last_input.previous_action.front() == 0.0F);
  CHECK(engine_ptr->last_input.reference.front() == 0.0F);

  const VaeDeploymentContract contract = TestVaeContract(names);
  PolicyMetadata metadata = MakeMetadata(names, 0.0);
  metadata.default_joint_pos.assign(contract.default_joint_position.begin(), contract.default_joint_position.end());
  metadata.action_scale.assign(contract.action_scales.begin(), contract.action_scales.end());
  metadata.joint_stiffness.assign(contract.kp.begin(), contract.kp.end());
  metadata.joint_damping.assign(contract.kd.begin(), contract.kd.end());
  JointCommandPipeline reference;
  JointCommandPipeline::Params params;
  params.blend_s = 0.1;
  params.clamp_to_limits = false;
  reference.Init(metadata, params, nullptr);
  reference.BeginEngagement(measured, Eigen::VectorXd::Constant(31, 2.0),
                            Eigen::VectorXd::Constant(31, 0.2));
  std::map<std::string, double> position, stiffness, damping;
  CHECK(reference.Step(FixedAction(31, 0.07F), measured, kDtS, kGainMultiplier, {},
                       &position, &stiffness, &damping, &error));
  PublishedCommand command;
  CHECK(manager.ReadPublishable(&command));
  CHECK(command.joints.size() == names.size());
  for (const JointCommand& joint : command.joints) {
    CHECK_NEAR(joint.position, position.at(joint.name), 0.0);
    CHECK_NEAR(joint.stiffness, stiffness.at(joint.name), 0.0);
    CHECK_NEAR(joint.damping, damping.at(joint.name), 0.0);
  }
  std::printf("VAE runner identity: PASS frame=%d token=%llu\n", runner_ptr->motion()->current_frame(),
              static_cast<unsigned long long>(runner_ptr->next_step_token()));
}

void VaeRunnerRunsCurrentActionInOneCall(const std::vector<std::string>& names)
{
  const Eigen::VectorXd measured = FixedMeasured(static_cast<int>(names.size()));
  auto engine = std::make_unique<ScriptedEngine>(ActionOutput(FixedAction(31, 0.07F)));
  auto runner = MakeVaeRunner("vae", "vae-adaptor", names, measured, std::move(engine));
  VaeRunner* runner_ptr = runner.get();
  std::string error;
  CHECK(runner_ptr->Warm(&error));
  const Observation observation = MakeObservation("vae-adaptor", 1, 0, names, measured);
  ProduceResult before;
  for (int attempt = 0; attempt < 2000; ++attempt) {
    before = runner_ptr->Produce(observation, 1);
    if (before.status != ProduceStatus::kNoCandidate) break;
    std::this_thread::sleep_for(std::chrono::microseconds(500));
  }
  CHECK(before.status == ProduceStatus::kCandidate);
  const Eigen::VectorXf expected = FixedAction(31, 0.07F);
  CHECK(before.candidate.tag.step_id == 1);
  CHECK(runner_ptr->next_step_token() == 1);
  CHECK(before.candidate.raw_action.size() == 31);
  for (std::size_t i = 0; i < 31; ++i) {
    CHECK_NEAR(before.candidate.raw_action[i], static_cast<double>(expected(static_cast<Eigen::Index>(i))), 0.0);
  }
  std::printf("VAE single call: PASS token=%llu\n",
              static_cast<unsigned long long>(before.candidate.tag.step_id));
}

void VaeRunnerAcceptanceAdvancesReferenceOnce(const std::vector<std::string>& names)
{
  const Eigen::VectorXd measured = FixedMeasured(static_cast<int>(names.size()));
  auto engine = std::make_unique<ScriptedEngine>(ActionOutput(FixedAction(31, 0.07F)));
  ScriptedEngine* engine_ptr = engine.get();
  auto runner = MakeVaeRunner("vae", "vae-adaptor", names, measured, std::move(engine));
  VaeRunner* runner_ptr = runner.get();
  PolicyManager manager(PolicyManagerConfig{FullRobotModel(names), 50.0, 3, {}, {}});
  ConfigureManager(&manager, "vae", "vae-adaptor", std::move(runner));
  std::string error;
  CHECK(manager.Warm("vae", &error));
  const Observation observation = MakeObservation("vae-adaptor", 1, 0, names, measured);
  Tick tick = 0;
  CHECK(TickUntilAccepted(&manager, "vae", observation, &tick, &error));
  // The first request carries the entry history: there is no predecessor, so the seed is zero.
  CHECK(engine_ptr->last_input.previous_action.size() == std::size_t{31});
  CHECK_NEAR(engine_ptr->last_input.previous_action.front(), 0.0F, 0.0);
  for (int expected = 1; expected <= 3; ++expected) {
    CHECK(runner_ptr->motion()->current_frame() == expected);
    CHECK(runner_ptr->next_step_token() == static_cast<std::uint64_t>(expected));
    if (expected == 3) break;
    CHECK(TickUntilAccepted(&manager, "vae", observation, &tick, &error));
  }
  // The last accepted tick's request carries the action accepted on the previous tick, so the
  // history chains through Acknowledge(true) and BeginOwnership does not replace it with a seed.
  CHECK_NEAR(engine_ptr->last_input.previous_action.front(), FixedAction(31, 0.07F)(0), 0.0);
  std::printf("VAE accepted ticks: PASS frames=%d tokens=%llu\n",
              runner_ptr->motion()->current_frame(),
              static_cast<unsigned long long>(runner_ptr->next_step_token()));
}

void VaeRunnerRejectedCommandDoesNotAdvanceReference(const std::vector<std::string>& names)
{
  const Eigen::VectorXd measured = FixedMeasured(static_cast<int>(names.size()));
  auto engine = std::make_unique<ScriptedEngine>(ActionOutput(FixedAction(31, 0.07F)));
  auto runner = MakeVaeRunner("vae", "vae-adaptor", names, measured, std::move(engine));
  VaeRunner* runner_ptr = runner.get();
  std::string error;
  CHECK(runner_ptr->Warm(&error));
  const Observation observation = MakeObservation("vae-adaptor", 1, 0, names, measured);
  ProduceResult produced;
  for (int attempt = 0; attempt < 2000; ++attempt) {
    produced = runner_ptr->Produce(observation, 1);
    if (produced.status != ProduceStatus::kNoCandidate) break;
    std::this_thread::sleep_for(std::chrono::microseconds(500));
  }
  CHECK(produced.status == ProduceStatus::kCandidate);
  const int frame_before = runner_ptr->motion()->current_frame();
  const std::uint64_t token_before = runner_ptr->next_step_token();
  CHECK(runner_ptr->Acknowledge(produced.candidate.tag, false, &error));
  CHECK(runner_ptr->motion()->current_frame() == frame_before);
  CHECK(runner_ptr->next_step_token() == token_before);
  CHECK(error.empty());
  std::printf("VAE rejected command: PASS frame=%d token=%llu\n", frame_before,
              static_cast<unsigned long long>(token_before));
}

// G6 handover entry: the successor's first inference must see the predecessor's last accepted raw
// action in its observation's actions term, and its first command conversion must blend from the
// predecessor's measured pose and published gains.  The second input must carry the successor's
// own accepted action.  The standing layout's actions term starts after ang_vel(3), gravity(3),
// joint_pos(n) and joint_vel(n).
void HandoverSeedsFirstSuccessorInferenceAndCommand(const std::vector<std::string>& names)
{
  const std::size_t joint_count = names.size();
  const int actions_offset = 3 + 3 + static_cast<int>(joint_count) * 2;
  const Eigen::VectorXd measured = FixedMeasured(static_cast<int>(joint_count));
  // The handover context carries the predecessor's measured pose, which differs from the
  // successor's own last observation by one control cycle.  A leaked, unentered pipeline would
  // emit the successor's own pose instead.
  Eigen::VectorXd handover_pose(static_cast<Eigen::Index>(joint_count));
  for (std::size_t i = 0; i < joint_count; ++i) {
    handover_pose(static_cast<Eigen::Index>(i)) = measured(static_cast<Eigen::Index>(i)) + 0.05;
  }
  const Eigen::VectorXf predecessor_action = FixedAction(static_cast<int>(joint_count), 0.3F);
  const Eigen::VectorXf successor_action = FixedAction(static_cast<int>(joint_count), 0.07F);
  const Eigen::VectorXd zero_action = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(joint_count));

  // The predecessor publishes gains that are deliberately different from the successor's own
  // metadata gains, so the entry blend is observable in the first successor command.
  PolicyMetadata predecessor_metadata = MakeMetadata(names, 0.0);
  for (std::size_t i = 0; i < joint_count; ++i) {
    predecessor_metadata.joint_stiffness[i] = 30.0 + static_cast<double>(i);
    predecessor_metadata.joint_damping[i] = 3.0 + 0.1 * static_cast<double>(i);
  }
  auto predecessor_engine = std::make_unique<ScriptedEngine>(ActionOutput(predecessor_action));
  ScriptedEngine* predecessor_script = predecessor_engine.get();
  SourceRunnerOptions predecessor_options =
      PolicyOptions("pred", "pred-adaptor", predecessor_metadata, 102, measured);
  predecessor_options.pipeline_params.blend_s = 0.0;  // publish the target gains at once
  auto predecessor_adapter = std::make_unique<VelocityAdapter>();
  predecessor_adapter->Init(predecessor_metadata, "obs", "actions");
  auto predecessor_runner = std::make_unique<StandingRunner>(
      std::move(predecessor_options), std::move(predecessor_adapter), std::move(predecessor_engine));
  StandingRunner* predecessor = predecessor_runner.get();

  const PolicyMetadata successor_metadata = MakeMetadata(names, 0.0);
  auto successor_engine = std::make_unique<ScriptedEngine>(ActionOutput(successor_action));
  ScriptedEngine* successor_script = successor_engine.get();
  SourceRunnerOptions successor_options = PolicyOptions("succ", "succ-adaptor", successor_metadata, 102, measured);
  auto successor_adapter = std::make_unique<VelocityAdapter>();
  successor_adapter->Init(successor_metadata, "obs", "actions");
  auto successor_runner = std::make_unique<StandingRunner>(
      std::move(successor_options), std::move(successor_adapter), std::move(successor_engine));
  StandingRunner* successor = successor_runner.get();

  PolicyManager manager(PolicyManagerConfig{FullRobotModel(names), 50.0, 3, {}, {}});
  ConfigureManager(&manager, "pred", "pred-adaptor", std::move(predecessor_runner));
  ConfigureManager(&manager, "succ", "succ-adaptor", std::move(successor_runner));
  std::string error;
  CHECK(manager.Warm("pred", &error));
  Tick tick = 0;
  for (int attempt = 0; attempt < 2000 && manager.owner().empty(); ++attempt) {
    CHECK(manager.SetObservation("pred", AdapterObservation(predecessor, "pred-adaptor", 1, names, measured,
                                                             zero_action), &error));
    manager.Tick(++tick);
    std::this_thread::sleep_for(std::chrono::microseconds(1000));
  }
  CHECK(manager.owner() == "pred");
  PublishedCommand predecessor_command;
  CHECK(manager.ReadPublishable(&predecessor_command));
  CHECK_NEAR(predecessor_command.joints[0].stiffness, 30.0 * kGainMultiplier, 1e-9);

  std::vector<MeasuredJoint> handover_measured;
  for (std::size_t i = 0; i < joint_count; ++i) {
    handover_measured.push_back({names[i], handover_pose(static_cast<Eigen::Index>(i))});
  }
  CHECK(manager.SetMeasuredPositions(handover_measured, &error));
  CHECK(manager.Warm("succ", &error));
  // The successor's observation is built once, before the tick, with its own (zero) previous
  // action.  That is the runtime order; only the manager's entry setup can put the seed into it.
  const Observation successor_observation =
      AdapterObservation(successor, "succ-adaptor", 1, names, measured, zero_action);
  CHECK(manager.SetObservation("succ", successor_observation, &error));
  bool transferred = false;
  for (int attempt = 0; attempt < 2000 && !transferred; ++attempt) {
    const std::vector<double> predecessor_history = predecessor->PreviousActionCopy();
    const Eigen::VectorXd predecessor_prev =
        Eigen::VectorXd::Map(predecessor_history.data(), static_cast<Eigen::Index>(joint_count));
    CHECK(manager.SetObservation("pred", AdapterObservation(predecessor, "pred-adaptor", 1, names, measured,
                                                             predecessor_prev), &error));
    transferred = manager.Tick(++tick).ownership_transferred;
    if (!transferred) std::this_thread::sleep_for(std::chrono::microseconds(1000));
  }
  CHECK(transferred);
  CHECK(manager.owner() == "succ");
  CHECK(predecessor_script->run_count > 0);
  CHECK(successor_script->run_count == 1);

  // First successor inference: the observation's previous-action term is the predecessor seed.
  CHECK(successor_script->last_input.observation.size() ==
        static_cast<std::size_t>(VelocityObservationWidth(successor_metadata)));
  for (std::size_t k = 0; k < joint_count; ++k) {
    CHECK_NEAR(successor_script->last_input.observation[static_cast<std::size_t>(actions_offset) + k],
               predecessor_action(static_cast<Eigen::Index>(k)), 1e-6);
  }
  // First successor command conversion: the entry blend publishes the handover measured pose and
  // the predecessor's published stiffness at t = 0.
  PublishedCommand successor_command;
  CHECK(manager.ReadPublishable(&successor_command));
  CHECK_NEAR(successor_command.joints[0].position, handover_pose(0), 1e-9);
  CHECK_NEAR(successor_command.joints[0].stiffness, 30.0 * kGainMultiplier, 1e-9);

  // Second input: the successor's own accepted action follows the seed; BeginOwnership must not
  // have replaced it with the predecessor seed.
  const std::vector<double> successor_history = successor->PreviousActionCopy();
  CHECK(successor_history.size() == joint_count);
  CHECK_NEAR(successor_history[0], successor_action(0), 1e-6);
  const Eigen::VectorXd successor_prev =
      Eigen::VectorXd::Map(successor_history.data(), static_cast<Eigen::Index>(joint_count));
  CHECK(manager.SetObservation("succ",
                               AdapterObservation(successor, "succ-adaptor", 1, names, measured,
                                                 successor_prev),
                               &error));
  const std::vector<double> predecessor_history = predecessor->PreviousActionCopy();
  CHECK(manager.SetObservation(
      "pred", AdapterObservation(predecessor, "pred-adaptor", 1, names, measured,
                                Eigen::VectorXd::Map(predecessor_history.data(),
                                                     static_cast<Eigen::Index>(joint_count))),
      &error));
  CHECK(manager.Tick(++tick).command_accepted);
  CHECK(successor_script->run_count == 2);
  for (std::size_t k = 0; k < joint_count; ++k) {
    CHECK_NEAR(successor_script->last_input.observation[static_cast<std::size_t>(actions_offset) + k],
               successor_action(static_cast<Eigen::Index>(k)), 1e-6);
  }
  std::printf("handover entry: PASS first_stiffness=%.4f seed_action=%.4f next_action=%.4f\n",
              successor_command.joints[0].stiffness, predecessor_action(0), successor_history[0]);
}

void HoldUsesControlFrequencyStep(const std::vector<std::string>& names, const PolicyMetadata& metadata)
{
  HoldRunnerOptions options = HoldOptions(names, metadata, "hf-hold", "hf-hold-adaptor");
  auto runner = std::make_unique<JointDefaultRunner>(options);
  JointDefaultRunner* hold = runner.get();
  PolicyManager manager(PolicyManagerConfig{FullRobotModel(names), 50.0, 3, {}, {}});
  ConfigureManager(&manager, "hf-hold", "hf-hold-adaptor", std::move(runner));
  std::string error;
  CHECK(manager.Warm("hf-hold", &error));
  const Eigen::VectorXd measured = FixedMeasured(31);
  const Observation observation = MakeObservation("hf-hold-adaptor", 1, 0, names, measured);
  for (int i = 0; i < 25; ++i) CHECK(hold->AdvanceControlStep(measured, 0.002, &error));
  CHECK(manager.SetObservation("hf-hold", observation, &error));
  CHECK(manager.Tick(1).command_accepted);
  PublishedCommand first;
  CHECK(manager.ReadPublishable(&first));

  JointCommandPipeline reference;
  reference.Init(metadata, options.pipeline_params, nullptr);
  std::map<std::string, double> position, stiffness, damping;
  for (int i = 0; i < 25; ++i) {
    CHECK(reference.JointDefaultStep(measured, 0.002, options.minimum_duration_s,
                                     options.gain_multiplier, {}, &position, &stiffness, &damping, &error));
  }
  for (const JointCommand& joint : first.joints) {
    CHECK_NEAR(joint.position, position.at(joint.name), 0.0);
    CHECK_NEAR(joint.stiffness, stiffness.at(joint.name), 0.0);
    CHECK_NEAR(joint.damping, damping.at(joint.name), 0.0);
  }
  CHECK(manager.SetObservation("hf-hold", observation, &error));
  CHECK(manager.Tick(2).command_accepted);
  PublishedCommand republished;
  CHECK(manager.ReadPublishable(&republished));
  for (std::size_t i = 0; i < first.joints.size(); ++i) CHECK(republished.joints[i].position == first.joints[i].position);
  std::printf("hold cadence: PASS control_steps=25 manager_ticks=2\n");
}

void WarmPreparationDoesNotBlockOwner(const std::vector<std::string>& names, const PolicyMetadata& metadata)
{
  const Eigen::VectorXd measured = FixedMeasured(31);
  std::atomic<bool> global_latch{false};
  auto owner_adapter = std::make_unique<VelocityAdapter>();
  owner_adapter->Init(metadata, "obs", "actions");
  auto successor_adapter = std::make_unique<VelocityAdapter>();
  successor_adapter->Init(metadata, "obs", "actions");
  // Successor preparation is blocked so the owner must keep running while the successor becomes
  // ready.  Only Prepare() is deferred; the successor's Run() delay stays short because a fast
  // runner now runs its engine on the manager (test) thread inside the same Produce() call.
  auto successor_engine = std::make_unique<ScriptedEngine>(ActionOutput(FixedAction(31, 0.06F)), true, 0, 40);
  ScriptedEngine* successor_engine_ptr = successor_engine.get();
  auto owner_engine = std::make_unique<ScriptedEngine>(ActionOutput(FixedAction(31, 0.05F)));
  ScriptedEngine* owner_engine_ptr = owner_engine.get();
  SourceRunnerOptions owner_options = PolicyOptions("owner", "owner-adaptor", metadata, 102, measured);
  owner_options.fault_probe = [&global_latch](std::string* why) {
    if (global_latch.load(std::memory_order_acquire) && why != nullptr) *why = "test global latch";
    return global_latch.load(std::memory_order_acquire);
  };
  auto owner = std::make_unique<StandingRunner>(
      std::move(owner_options), std::move(owner_adapter), std::move(owner_engine));
  auto successor = std::make_unique<StandingRunner>(
      PolicyOptions("successor", "successor-adaptor", metadata, 102, measured), std::move(successor_adapter),
      std::move(successor_engine));
  StandingRunner* owner_ptr = owner.get();
  PolicyManager manager(PolicyManagerConfig{FullRobotModel(names), 50.0, 3, {}, {}});
  ConfigureManager(&manager, "owner", "owner-adaptor", std::move(owner));
  ConfigureManager(&manager, "successor", "successor-adaptor", std::move(successor));
  std::string error;
  CHECK(!owner_ptr->IsFaulted(&error));
  global_latch.store(true, std::memory_order_release);
  CHECK(owner_ptr->IsFaulted(&error));
  global_latch.store(false, std::memory_order_release);
  CHECK(manager.Warm("owner", &error));
  const Observation owner_observation = MakeObservation("owner-adaptor", 1, 102, names, measured);
  Tick tick = 0;
  CHECK(TickUntilAccepted(&manager, "owner", owner_observation, &tick, &error));
  // The owner runs its engine on the caller's thread: fast inference is synchronous now.
  CHECK(owner_engine_ptr->run_thread == std::this_thread::get_id());
  CHECK(manager.owner() == "owner");

  const auto start = std::chrono::steady_clock::now();
  CHECK(manager.Warm("successor", &error));
  const auto returned = std::chrono::steady_clock::now();
  successor_engine_ptr->WaitForPrepareStart();
  CHECK(successor_engine_ptr->prepare_thread != std::this_thread::get_id());
  const auto warm_ms = std::chrono::duration_cast<std::chrono::milliseconds>(returned - start).count();
  CHECK(warm_ms < 100);
  CHECK(!successor_engine_ptr->prepare_finished.load(std::memory_order_acquire));
  const std::size_t before = manager.accepted_action_ticks();
  for (int i = 0; i < 6; ++i) {
    CHECK(TickUntilAccepted(&manager, "owner", owner_observation, &tick, &error));
    CHECK(manager.owner() == "owner");
  }
  CHECK(manager.accepted_action_ticks() == before + 6);
  // Blocked preparation never builds a successor action.
  CHECK(successor_engine_ptr->run_count.load() == 0);

  // Let preparation finish, then the successor's next candidate is built and committed in one tick.
  successor_engine_ptr->ReleasePrepare();
  while (!successor_engine_ptr->prepare_finished.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  const Observation successor_observation = MakeObservation("successor-adaptor", 1, 102, names, measured);
  CHECK(manager.SetObservation("successor", successor_observation, &error));
  // The successor's first action is produced in this one manager tick and then takes ownership.
  const auto produce_start = std::chrono::steady_clock::now();
  const TickResult result = manager.Tick(++tick);
  const auto produce_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - produce_start).count();
  CHECK(result.ownership_transferred);
  CHECK(result.command_accepted);
  CHECK(manager.owner() == "successor");
  CHECK(produce_elapsed >= 30);
  CHECK(produce_elapsed < 100);
  CHECK(successor_engine_ptr->run_thread == std::this_thread::get_id());
  std::printf("warm preparation: PASS warm_ms=%lld owner_fresh=%zu successor_elapsed_ms=%lld\n",
              static_cast<long long>(warm_ms), manager.accepted_action_ticks() - before,
              static_cast<long long>(produce_elapsed));
}

void TrackingAcknowledgeIsBookkeeping(const std::vector<std::string>& names,
                                      const PolicyMetadata& metadata)
{
  const Eigen::VectorXd measured = FixedMeasured(31);
  auto adapter = std::make_unique<TrackingAdapter>();
  adapter->Init(metadata, "obs", "actions", "torso_link", {"pelvis", "torso_link", "head"});
  TrackingAdapter* adapter_ptr = adapter.get();
  auto engine = std::make_unique<ScriptedEngine>(TrackingOutput(FixedAction(31, -0.04F)));
  auto runner = std::make_unique<TrackingRunner>(
      PolicyOptions("tracking-bookkeeping", "tracking-bookkeeping-adaptor", metadata, 164, measured),
      std::move(adapter), std::move(engine));
  TrackingRunner* runner_ptr = runner.get();
  std::string error;
  CHECK(runner_ptr->BeginReference(Eigen::Quaternionf::Identity(), Eigen::VectorXf::Zero(31),
                                   Eigen::VectorXf::Zero(31), Eigen::Quaternionf::Identity(), 0.0, 1.0,
                                   &error));
  CHECK(runner_ptr->Warm(&error));
  bool ready = false;
  for (int i = 0; i < 2000 && !ready; ++i) {
    ready = runner_ptr->IsReady();
    if (!ready) std::this_thread::sleep_for(std::chrono::microseconds(1000));
  }
  CHECK(ready);
  const Observation observation = MakeObservation("tracking-bookkeeping-adaptor", 1, 164, names, measured);
  ProduceResult result;
  for (int i = 0; i < 2000; ++i) {
    result = runner_ptr->Produce(observation, static_cast<Tick>(i + 1));
    if (result.status == ProduceStatus::kCandidate) break;
    std::this_thread::sleep_for(std::chrono::microseconds(1000));
  }
  CHECK(result.status == ProduceStatus::kCandidate);
  const double reference_after_produce = adapter_ptr->time_step();
  CHECK(reference_after_produce == 1.0);
  CHECK(runner_ptr->Acknowledge(result.candidate.tag, true, &error));
  CHECK(adapter_ptr->time_step() == reference_after_produce);
  CHECK(error.empty());
  std::printf("tracking acknowledgement: PASS reference_step=%.1f\n", adapter_ptr->time_step());
}

/// A non-zero source for the plumbing assertion: with one injected, the observation must change at
/// the `command` term ONLY.  `ZeroTwistSource` proves the opposite direction, byte identity.
class FixedTwistSource final : public x2::d5::TwistCommandSource
{
 public:
  const char* Name() const override { return "test-fixed"; }

  x2::d5::TwistCommandSample Latest(std::int64_t now_ns) const override
  {
    x2::d5::TwistCommandSample sample;
    sample.twist = Eigen::Vector3f(0.25F, 0.0F, 0.1F);
    sample.receipt_ns = now_ns;
    sample.sequence = 1;
    sample.origin = "test-fixed";
    return sample;
  }

  void Reset(const char*) override {}
};

/// One StandingRunner with the given source, built the way the runtime builds the velocity lane: one
/// adapter, one engine, and the option field that is the whole opt-in mechanism.
std::unique_ptr<StandingRunner> StandingWithSource(const PolicyMetadata& metadata, int joint_count,
                                                   int observation_size,
                                                   std::shared_ptr<x2::d5::TwistCommandSource> source)
{
  SourceRunnerOptions options = PolicyOptions("standing-twist", "velocity-twist-adaptor", metadata,
                                              static_cast<std::size_t>(observation_size),
                                              FixedMeasured(joint_count));
  options.command_source = std::move(source);
  auto adapter = std::make_unique<VelocityAdapter>();
  adapter->Init(metadata, "obs", "actions");
  auto engine = std::make_unique<ScriptedEngine>(ActionOutput(FixedAction(joint_count, 0.05F)));
  return std::make_unique<StandingRunner>(std::move(options), std::move(adapter), std::move(engine));
}

/// F8: a runner decides whether it consumes operator velocity intent, and a runner that does not
/// consume one is not given it.  Three claims:
///   1. the virtual defaults to false (a runner that does not override it says so);
///   2. StandingRunner, the velocity family, returns true;
///   3. the source is applied ONLY where it was injected - a zero source leaves the observation
///      byte-identical to a null source, and a non-zero one reaches the `command` term alone.
void TwistCommandOptIn(const std::vector<std::string>& names, const PolicyMetadata& metadata)
{
  const int count = static_cast<int>(names.size());
  const Eigen::VectorXd measured = FixedMeasured(count);
  const Eigen::VectorXd prev_action = Eigen::VectorXd::Zero(count);

  JointDefaultRunner hold(HoldOptions(names, metadata, "joint-default-twist", "joint-default-adaptor"));
  CHECK(!hold.NeedsTwistCommand());

  auto without = StandingWithSource(metadata, count, 102, nullptr);
  auto with_zero = StandingWithSource(metadata, count, 102, std::make_shared<x2::d5::ZeroTwistSource>());
  CHECK(without->NeedsTwistCommand());
  CHECK(with_zero->NeedsTwistCommand());

  // The default configuration (no source) and an injected zero source produce the same bytes.
  const Observation plain =
      AdapterObservation(without.get(), "velocity-twist-adaptor", 1, names, measured, prev_action);
  const Observation zeroed =
      AdapterObservation(with_zero.get(), "velocity-twist-adaptor", 1, names, measured, prev_action);
  CHECK(plain.values.size() == 102);
  CHECK(zeroed.values.size() == plain.values.size());
  CHECK(zeroed.values == plain.values);

  // An injected non-zero source reaches exactly the `command` term: base_ang_vel(3) +
  // projected_gravity(3) + joint_pos(31) + joint_vel(31) + actions(31) = 99.
  constexpr std::size_t kCommandOffset = 99;
  auto commanded_runner = StandingWithSource(metadata, count, 102, std::make_shared<FixedTwistSource>());
  const Observation commanded =
      AdapterObservation(commanded_runner.get(), "velocity-twist-adaptor", 1, names, measured, prev_action);
  CHECK(commanded.values.size() == plain.values.size());
  CHECK(commanded.values[kCommandOffset] == static_cast<double>(0.25F));
  CHECK(commanded.values[kCommandOffset + 1] == 0.0);
  CHECK(commanded.values[kCommandOffset + 2] == static_cast<double>(0.1F));
  std::size_t differing = 0;
  for (std::size_t i = 0; i < plain.values.size(); ++i) {
    if (plain.values[i] == commanded.values[i]) continue;
    ++differing;
    CHECK(i >= kCommandOffset && i < kCommandOffset + 3);
  }
  CHECK(differing == 2);  // lin_x and ang_z moved; lin_y was 0.0 in both
  std::printf("twist command opt-in: PASS bytes=%zu\n", plain.values.size());
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s BASELINE.csv\n", argv[0]);
    return 2;
  }
  const std::vector<std::string> names = FullJointNames();
  std::vector<std::string> vendor_names(names.begin(), names.begin() + 14);
  vendor_names.insert(vendor_names.end(), names.begin() + 16, names.end());
  CHECK(vendor_names.size() == 29);
  CHECK(std::find(vendor_names.begin(), vendor_names.end(), "head_pitch_joint") == vendor_names.end());
  CHECK(std::find(vendor_names.begin(), vendor_names.end(), "head_yaw_joint") == vendor_names.end());
  const PolicyMetadata standing = MakeMetadata(names, 0.0);
  const PolicyMetadata tracking = MakeTrackingMetadata(names, 0.1);
  const PolicyMetadata vendor = MakeVendorMetadata(vendor_names);
  const auto groups = FullGroups(names);

  const std::string direct_path = "/tmp/x2_g1b_direct.csv";
  const std::string runner_path = "/tmp/x2_g1b_runner.csv";
  CanonicalCommandTraceSink direct_sink;
  CanonicalCommandTraceSink runner_sink;
  std::string error;
  CHECK(direct_sink.Configure(direct_path, &error));
  DirectPolicy(standing, groups, FixedAction(31, 0.05F), &direct_sink);
  DirectPolicy(tracking, groups, FixedAction(31, -0.04F), &direct_sink);
  DirectPolicy(vendor, groups, FixedAction(29, 0.02F), &direct_sink);
  DirectHold(standing, groups, &direct_sink);
  direct_sink.Close();
  CHECK(runner_sink.Configure(runner_path, &error));
  ManagerPolicy(names, standing, "standing", "velocity-adaptor", 102, FixedAction(31, 0.05F), false, &runner_sink);
  ManagerPolicy(names, tracking, "tracking", "tracking-adaptor", 164, FixedAction(31, -0.04F), true, &runner_sink);
  ManagerVendor(names, vendor, &runner_sink);
  ManagerHold(names, standing, &runner_sink);
  runner_sink.Close();

  const std::string direct = ReadFile(direct_path);
  const std::string runner = ReadFile(runner_path);
  const std::string baseline = ReadFile(argv[1]);
  CHECK(direct == baseline);
  CHECK(runner == baseline);
  CHECK(direct == runner);
  CHECK(runner.find("group,joint,position,velocity,effort,stiffness,damping\n") == 0);
  CHECK(runner.size() > 0);

  HoldUsesControlFrequencyStep(names, standing);
  TrackingAcknowledgeIsBookkeeping(names, tracking);
  HandoverSeedsFirstSuccessorInferenceAndCommand(names);
  WarmPreparationDoesNotBlockOwner(names, standing);
  TwistCommandOptIn(names, standing);
  const std::vector<std::string> vae_names = VaeJointNames();
  VaeRunnerIdentityAndReceipt(vae_names);
  VaeRunnerRunsCurrentActionInOneCall(vae_names);
  VaeRunnerAcceptanceAdvancesReferenceOnce(vae_names);
  VaeRunnerRejectedCommandDoesNotAdvanceReference(vae_names);
  if (failures != 0) {
    std::fprintf(stderr, "runner tests: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("runner tests: PASS\n");
  std::printf("byte identity: PASS (%zu bytes)\n", runner.size());
  return 0;
}
