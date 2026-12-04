// Joint-pose runner lifecycle proof: warm -> ready -> produce -> receipt under a scripted engine,
// the recorded reference arm, the exhaustion fallback, episode reset and retire.  The generator
// thread is not started here (the recorded arm has none), and no ONNX session is opened: the
// engine is a fake PolicyEngine and the motion table is a synthetic mjlab-vae-motion v2 document.
//
// All failures are explicit: the process returns non-zero when any check failed.

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>
#include <yaml-cpp/yaml.h>

#include "x2_rl_deploy_controller/joint_pose_adapter.h"
#include "x2_rl_deploy_controller/joint_pose_reference.h"
#include "x2_rl_deploy_controller/joint_pose_runner.h"
#include "x2_rl_deploy_controller/source_runners.h"
#include "test_support.h"

using x2_test::failures;
using namespace x2::joint_pose;

namespace
{

constexpr int kRecordedFrames = 40;
constexpr int kExhaustionFallbackTicks = 2;

bool Contains(const std::string &haystack, const std::string &needle)
{
  return haystack.find(needle) != std::string::npos;
}

bool WaitFor(const std::function<bool()> &predicate, std::chrono::milliseconds limit)
{
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return predicate();
}

std::vector<std::string> JointNames()
{
  std::vector<std::string> names;
  for (int joint = 0; joint < kJointCount; ++joint) names.push_back("joint_" + std::to_string(joint));
  names[12] = "waist_yaw_joint";
  names[13] = "waist_pitch_joint";
  names[14] = "waist_roll_joint";
  return names;
}

PolicyMetadata Metadata()
{
  PolicyMetadata metadata;
  metadata.joint_names = JointNames();
  metadata.default_joint_pos.assign(kJointCount, 0.0);
  metadata.action_scale.assign(kJointCount, 0.1);
  metadata.joint_stiffness.assign(kJointCount, 10.0);
  metadata.joint_damping.assign(kJointCount, 1.0);
  metadata.observation_names = {"command",          "motion_lookahead", "motion_anchor_ori_b",
                                "base_ang_vel",     "joint_pos",        "joint_vel",
                                "actions"};
  metadata.observation_terms_scale.assign(7, 1.0);
  metadata.command_names = {"motion"};
  metadata.observation_terms_history_length.assign(7, 0);
  metadata.observation_terms_flatten_history_dim.assign(7, true);
  metadata.has_supported_observation_contract = true;
  metadata.motion_lookahead_steps = kLookaheadSteps;
  return metadata;
}

std::string MotionText(const std::vector<std::string> &joint_names)
{
  YAML::Node root;
  root["version"] = 2;
  root["frames"] = kRecordedFrames;
  root["fps"] = 50.0;
  root["format"] = "mjlab-vae-motion";
  YAML::Node order(YAML::NodeType::Sequence);
  for (const std::string &name : joint_names) order.push_back(name);
  root["joint_order"] = order;
  YAML::Node q(YAML::NodeType::Sequence);
  YAML::Node dq(YAML::NodeType::Sequence);
  YAML::Node anchors(YAML::NodeType::Sequence);
  for (int frame = 0; frame < kRecordedFrames; ++frame) {
    YAML::Node q_frame(YAML::NodeType::Sequence);
    YAML::Node dq_frame(YAML::NodeType::Sequence);
    for (int joint = 0; joint < kJointCount; ++joint) {
      q_frame.push_back(0.01 * frame + 0.001 * joint);
      dq_frame.push_back(0.005 * joint);
    }
    const double yaw = 0.02 * frame;
    YAML::Node anchor(YAML::NodeType::Sequence);
    anchor.push_back(std::cos(0.5 * yaw));
    anchor.push_back(0.0);
    anchor.push_back(0.0);
    anchor.push_back(std::sin(0.5 * yaw));
    q.push_back(q_frame);
    dq.push_back(dq_frame);
    anchors.push_back(anchor);
  }
  root["q"] = q;
  root["dq"] = dq;
  root["anchor_quat_wxyz"] = anchors;
  return YAML::Dump(root);
}

Eigen::Quaternionf YawQuaternion(double yaw)
{
  return Eigen::Quaternionf(static_cast<float>(std::cos(yaw * 0.5)), 0.0F, 0.0F,
                            static_cast<float>(std::sin(yaw * 0.5)));
}

AdapterObsContext Context()
{
  AdapterObsContext context;
  context.joint_pos = Eigen::VectorXf::Zero(kJointCount);
  context.joint_vel = Eigen::VectorXf::Zero(kJointCount);
  context.prev_action = Eigen::VectorXf::Zero(kJointCount);
  for (int joint = 0; joint < kJointCount; ++joint) {
    context.joint_pos[joint] = 0.01F * static_cast<float>(joint);
    context.joint_vel[joint] = 0.001F * static_cast<float>(joint);
  }
  context.ang_vel = Eigen::Vector3f(0.01F, 0.02F, 0.03F);
  context.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);
  context.pelvis_quat_w = YawQuaternion(0.1);
  context.has_pelvis_imu = true;
  context.robot_anchor_quat_w = YawQuaternion(0.1);
  return context;
}

bool Feed(JointPoseRunner *runner, Eigen::VectorXf *last_observation, std::string *error)
{
  Eigen::VectorXf observation;
  if (!runner->BuildObservation(Context(), &observation, error)) return false;
  CHECK(observation.size() == 226);
  if (last_observation != nullptr) *last_observation = observation;
  return true;
}

Observation ObservationFor(Generation generation, SampleId sample_id)
{
  Observation observation;
  observation.tag.adaptor = "joint_pose";
  observation.tag.generation = generation;
  observation.tag.captured_us = 0;
  observation.tag.sample_id = sample_id;
  observation.values.assign(kObservationDim, 0.0);
  for (int joint = 0; joint < kJointCount; ++joint) {
    observation.joints.push_back({"joint_" + std::to_string(joint), 0.0, 0.0});
  }
  return observation;
}

class FakeEngine final : public PolicyEngine
{
 public:
  bool Prepare(std::string *error) override
  {
    ++prepare_calls;
    prepare_thread = std::this_thread::get_id();
    if (error != nullptr) error->clear();
    return true;
  }

  bool Run(const EngineInput &input, EngineOutput *output, std::string *error) override
  {
    ++run_calls;
    run_thread = std::this_thread::get_id();
    last_observation_size = input.observation.size();
    output->action.assign(kJointCount, 0.05F);
    if (error != nullptr) error->clear();
    return true;
  }

  std::atomic<int> prepare_calls{0};
  std::atomic<int> run_calls{0};
  std::size_t last_observation_size{0};
  std::thread::id prepare_thread;
  std::thread::id run_thread;
};

struct Harness
{
  std::unique_ptr<JointPoseRunner> runner;
  JointPoseReferenceAdapter *adapter{nullptr};
  FakeEngine *engine{nullptr};
};

Harness MakeHarness(const PolicyMetadata &metadata)
{
  JointPoseStats stats;
  stats.valid = true;
  stats.mean.fill(0.0F);
  stats.std.fill(1.0F);

  auto adapter = std::make_unique<JointPoseReferenceAdapter>();
  adapter->Init(metadata, kLookaheadSteps, stats);
  std::string error;
  CHECK(adapter->Validate(&error));

  auto reference = std::make_unique<RecordedReferenceSource>();
  CHECK(reference->Load(MotionText(metadata.joint_names), metadata.joint_names, &error));

  auto engine = std::make_unique<FakeEngine>();
  FakeEngine *engine_pointer = engine.get();
  JointPoseReferenceAdapter *adapter_pointer = adapter.get();

  SourceRunnerOptions options;
  options.runner_id = "joint_pose";
  options.adaptor_name = "joint_pose";
  options.generation = 1;
  options.metadata = metadata;
  options.gain_multiplier = 1.0;
  options.inference_dt_s = 0.02;
  options.observation_size = kObservationDim;
  options.pipeline_params.blend_s = 0.1;
  options.pipeline_params.clamp_to_limits = false;

  Harness harness;
  harness.runner = std::make_unique<JointPoseRunner>(
      options, std::move(adapter), std::move(reference), std::move(engine), nullptr,
      JointPoseRunnerOptions{16, kExhaustionFallbackTicks});
  harness.adapter = adapter_pointer;
  harness.engine = engine_pointer;
  return harness;
}

ProduceResult ProduceAndCheck(Harness *harness, Generation generation, StepId expected_step,
                              bool accepted)
{
  Eigen::VectorXf observation;
  std::string error;
  CHECK(Feed(harness->runner.get(), &observation, &error));
  Observation input = ObservationFor(generation, expected_step);
  for (int index = 0; index < observation.size(); ++index) {
    input.values[static_cast<std::size_t>(index)] = static_cast<double>(observation[index]);
  }
  ProduceResult result = harness->runner->Produce(input, expected_step);
  CHECK(result.status == ProduceStatus::kCandidate);
  CHECK(result.candidate.tag.step_id == expected_step);
  CHECK(harness->engine->last_observation_size == kObservationDim);
  CHECK(harness->engine->run_thread == std::this_thread::get_id());
  CHECK(harness->runner->Acknowledge(result.candidate.tag, accepted, &error));
  return result;
}

void WarmAgain(Harness *harness);

void Lifecycle()
{
  const PolicyMetadata metadata = Metadata();
  Harness harness = MakeHarness(metadata);
  std::string error;
  CHECK(harness.runner->Warm(&error));
  CHECK(!harness.runner->IsReady());

  // Produce() never waits for preparation: with no measured history it returns at once.
  const auto start = std::chrono::steady_clock::now();
  ProduceResult before = harness.runner->Produce(ObservationFor(1, 0), 0);
  const auto elapsed = std::chrono::steady_clock::now() - start;
  CHECK(before.status == ProduceStatus::kNoCandidate);
  CHECK(elapsed < std::chrono::milliseconds(500));
  CHECK(harness.engine->run_calls == 0);

  for (int row = 0; row < kMeasuredRows; ++row) CHECK(Feed(harness.runner.get(), nullptr, &error));
  CHECK(WaitFor([&] { return harness.runner->preparation_complete(); }, std::chrono::milliseconds(2000)));
  CHECK(harness.runner->IsReady());
  CHECK(harness.engine->prepare_thread != std::this_thread::get_id());
  Eigen::VectorXf first_observation;
  CHECK(Feed(harness.runner.get(), &first_observation, &error));
  CHECK(first_observation.size() == kObservationDim);

  // Warm -> ready -> produce -> accepted receipt advances the reference index by exactly one.
  const long long index_before = harness.adapter->reference_index();
  CHECK(index_before == 0);
  ProduceAndCheck(&harness, 1, 0, true);
  CHECK(harness.adapter->reference_index() == index_before + 1);

  // A rejected receipt advances nothing.
  ProduceAndCheck(&harness, 1, 1, false);
  CHECK(harness.adapter->reference_index() == 1);

  // The recorded arm produces one candidate per tick from index zero upward.
  for (StepId step = 1; step <= 5; ++step) {
    ProduceAndCheck(&harness, 1, step, true);
    CHECK(harness.adapter->reference_index() == static_cast<long long>(step) + 1);
  }

  // Exhaustion: the recorded tail is kRecordedFrames - 1 = 39, so index 31 is the last index
  // whose lookahead row is within tail + exhaustion_fallback_ticks, and index 32 is past it.
  while (harness.adapter->reference_index() < 31) {
    const StepId step = static_cast<StepId>(harness.adapter->reference_index());
    ProduceAndCheck(&harness, 1, step, true);
  }
  CHECK(harness.adapter->reference_index() == 31);
  ProduceAndCheck(&harness, 1, 31, true);
  CHECK(harness.adapter->reference_index() == 32);

  const int runs_before_exhaustion = harness.engine->run_calls.load();
  Eigen::VectorXf exhausted_observation;
  CHECK(Feed(harness.runner.get(), &exhausted_observation, &error));
  ProduceResult exhausted = harness.runner->Produce(ObservationFor(1, 32), 32);
  CHECK(exhausted.status == ProduceStatus::kNoCandidate);
  CHECK(harness.engine->run_calls == runs_before_exhaustion);

  // EndOwnership clears the episode: the index returns to zero and no candidate is produced
  // until a new engagement prepares the lane again.
  harness.runner->EndOwnership(StandbyReason::kStandby);
  CHECK(harness.adapter->reference_index() == 0);
  CHECK(!harness.adapter->ready());
  CHECK(harness.runner->Produce(ObservationFor(1, 0), 33).status == ProduceStatus::kNoCandidate);

  // A second engagement starts again at index zero.
  harness.runner->SetGeneration(2);
  WarmAgain(&harness);
  CHECK(harness.adapter->reference_index() == 0);
  ProduceAndCheck(&harness, 2, 0, true);
  CHECK(harness.adapter->reference_index() == 1);

  // Retire reports the runner closed and leaves no preparation thread.
  CHECK(harness.runner->Retire(&error));
  CHECK(!harness.runner->IsReady());
  std::string why;
  CHECK(harness.runner->IsFaulted(&why));
  CHECK(Contains(why, "retired"));
  CHECK(!harness.runner->preparation_complete());
  CHECK(!harness.runner->preparation_started());
  harness.runner.reset();
}

void WarmAgain(Harness *harness)
{
  std::string error;
  CHECK(harness->runner->Warm(&error));
  for (int row = 0; row < kMeasuredRows; ++row) CHECK(Feed(harness->runner.get(), nullptr, &error));
  CHECK(WaitFor([&] { return harness->runner->preparation_complete(); }, std::chrono::milliseconds(2000)));
  CHECK(harness->runner->IsReady());
  Eigen::VectorXf observation;
  CHECK(Feed(harness->runner.get(), &observation, &error));
}

}  // namespace

int main()
{
  Lifecycle();
  if (failures != 0) {
    std::fprintf(stderr, "joint pose runner tests: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("joint pose runner tests: PASS\n");
  return 0;
}
