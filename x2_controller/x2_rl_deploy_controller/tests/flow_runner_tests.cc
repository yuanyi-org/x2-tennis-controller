// Flow-runner proof (plan F3).  The shared PlanRunner lifecycle runs under the flow family
// identity with a deterministic fake backend; no lane, model or worker is built here.  The same
// file drives the flow family host's arm keys, because the guided refusal is the host's rule.

#include "x2_rl_deploy_controller/flow_runner.h"
#include "x2_rl_deploy_controller/policy_family_host.h"

#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "test_support.h"

using x2_test::failures;

namespace
{

constexpr int kJointCount = 31;

std::vector<std::string> JointNames()
{
  std::vector<std::string> names;
  for (int i = 0; i < kJointCount; ++i) names.push_back("joint_" + std::to_string(i));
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
  return metadata;
}

Observation ObservationFor(SampleId sample_id)
{
  Observation observation;
  // FlowRunner replaces its caller's adaptor name with the flow owner name.
  observation.tag.adaptor = "flow";
  observation.tag.generation = 1;
  observation.tag.sample_id = sample_id;
  observation.tag.captured_us = static_cast<MonotonicTimeUs>(sample_id);
  observation.joints.reserve(kJointCount);
  for (int i = 0; i < kJointCount; ++i) {
    observation.joints.push_back({"joint_" + std::to_string(i), 0.01 * i, 0.0});
  }
  return observation;
}

DiffusionRunnerInput InputFor(SampleId sample_id, Tick tick)
{
  DiffusionRunnerInput input;
  input.observation = ObservationFor(sample_id);
  input.tick = tick;
  input.sensor.joint_position = Eigen::VectorXf::Zero(kJointCount);
  input.sensor.joint_velocity = Eigen::VectorXf::Zero(kJointCount);
  input.sensor.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);
  input.sensor.gyro = Eigen::Vector3f::Zero();
  return input;
}

class FakeBackend final : public FlowRunnerBackend
{
 public:
  bool Prepare(const Eigen::Quaternionf&, const DiffusionRunnerInputSource& source,
               DiffusionStepResult* first_action, DiffusionRunnerInput* action_input,
               std::string* error) override
  {
    prepare_thread = std::this_thread::get_id();
    DiffusionRunnerInput input;
    std::string source_error;
    if (!source(&input, &source_error)) {
      if (error != nullptr) *error = source_error.empty() ? "source unavailable" : source_error;
      return false;
    }
    if (first_action == nullptr || action_input == nullptr) {
      if (error != nullptr) *error = "prepare output is null";
      return false;
    }
    *first_action = ActionFor(input.tick, 1);
    *action_input = input;
    if (error != nullptr) error->clear();
    return true;
  }

  bool Step(const DiffusionRunnerInput& input, DiffusionStepResult* result,
            std::string* error) override
  {
    ++step_calls;
    step_thread = std::this_thread::get_id();
    last_step_tick = input.tick;
    last_step_sample_id = input.observation.tag.sample_id;
    if (result == nullptr) {
      if (error != nullptr) *error = "step result is null";
      return false;
    }
    *result = ActionFor(input.tick, ++next_execution_id);
    if (error != nullptr) error->clear();
    return true;
  }

  bool Acknowledge(const DiffusionStepResult&, bool accepted, std::string* error) override
  {
    if (accepted) {
      ++accepted_receipts;
      if (absent_rows > 0) --absent_rows;
    } else {
      ++rejected_receipts;
    }
    if (error != nullptr) error->clear();
    return true;
  }

  bool Activate(std::string* error) override
  {
    ++activation_calls;
    active = true;
    if (error != nullptr) error->clear();
    return true;
  }

  bool Standby(std::string* error) override
  {
    ++standby_calls;
    active = false;
    absent_rows = 8;
    if (error != nullptr) error->clear();
    return true;
  }

  bool SetGeneration(Generation, std::string* error) override
  {
    if (error != nullptr) error->clear();
    return true;
  }

  bool IsFaulted(std::string* why) const override
  {
    if (why != nullptr) why->clear();
    return false;
  }

  bool Retire(std::string* error) override
  {
    closed = true;
    alive = false;
    if (error != nullptr) error->clear();
    return true;
  }

  bool worker_closed() const override { return closed; }
  bool worker_alive() const override { return alive; }

  static DiffusionStepResult ActionFor(Tick tick, x2::d5::ExecutionId execution_id)
  {
    DiffusionStepResult result;
    result.status = x2::d5::DiffusionStatus::ACTION;
    result.control_tick = tick;
    result.sample_id = tick;
    result.execution_id = execution_id;
    result.provenance.plan_id = 1;
    result.provenance.policy_generation = 1;
    result.provenance.valid_until_tick = tick + 32;
    for (int i = 0; i < kJointCount; ++i) {
      result.action[static_cast<std::size_t>(i)] = 0.01F * static_cast<float>(i);
    }
    return result;
  }

  std::thread::id prepare_thread;
  std::thread::id step_thread;
  Tick last_step_tick{0};
  SampleId last_step_sample_id{0};
  int step_calls{0};
  int accepted_receipts{0};
  int rejected_receipts{0};
  int activation_calls{0};
  int standby_calls{0};
  int absent_rows{8};
  bool active{false};
  bool closed{false};
  bool alive{true};

 private:
  x2::d5::ExecutionId next_execution_id{1};
};

FlowRunnerOptions Options(const DiffusionRunnerInputSource& source)
{
  FlowRunnerOptions options;
  // Deliberately not the flow name: the FlowRunner constructor must set its own identity.
  options.runner_id = "caller-runner";
  options.adaptor_name = "caller-adaptor";
  options.generation = 1;
  options.cadence = Cadence{50.0, true, 1};
  options.metadata = Metadata();
  options.pipeline_params.blend_s = 0.1;
  options.pipeline_params.clamp_to_limits = false;
  options.prepare_source = source;
  options.input_builder = [](const Observation& observation, Tick tick,
                             DiffusionRunnerInput* input, std::string* error) {
    if (input == nullptr) {
      if (error != nullptr) *error = "input target is null";
      return false;
    }
    input->observation = observation;
    input->tick = tick;
    input->sensor.joint_position = Eigen::VectorXf::Zero(kJointCount);
    input->sensor.joint_velocity = Eigen::VectorXf::Zero(kJointCount);
    input->sensor.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);
    input->sensor.gyro = Eigen::Vector3f::Zero();
    if (error != nullptr) error->clear();
    return true;
  };
  return options;
}

bool WaitUntil(const std::function<bool()>& predicate, int timeout_ms = 3000)
{
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return predicate();
}

void WarmProduceAcknowledgeStandbyRetire()
{
  const DiffusionRunnerInputSource source = [](DiffusionRunnerInput* input, std::string* error) {
    if (input == nullptr) {
      if (error != nullptr) *error = "source target is null";
      return false;
    }
    *input = InputFor(1, 1);
    if (error != nullptr) error->clear();
    return true;
  };
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  FlowRunner runner(Options(source), std::move(backend));

  std::string error;
  CHECK(runner.Warm(&error));
  CHECK(WaitUntil([&] { return runner.prepared(); }));
  CHECK(backend_ptr->prepare_thread != std::this_thread::get_id());
  runner.SetCurrentTick(1);
  CHECK(runner.IsReady());

  // The prepared action is converted on the manager thread; the backend is not stepped twice
  // before the first receipt.
  ProduceResult candidate = runner.Produce(ObservationFor(2), 2);
  CHECK(candidate.status == ProduceStatus::kCandidate);
  CHECK(backend_ptr->step_calls == 0);
  CHECK(candidate.candidate.tag.runner == "flow");
  CHECK(runner.candidate_pending());
  CHECK(runner.Acknowledge(candidate.candidate.tag, true, &error));
  CHECK(backend_ptr->accepted_receipts == 1);
  CHECK(backend_ptr->absent_rows == 7);

  // Later owner ticks step the backend on the calling thread in the same call.
  runner.SetCurrentTick(3);
  candidate = runner.Produce(ObservationFor(3), 3);
  CHECK(candidate.status == ProduceStatus::kCandidate);
  CHECK(backend_ptr->step_calls == 1);
  CHECK(backend_ptr->step_thread == std::this_thread::get_id());
  CHECK(backend_ptr->last_step_tick == 3);
  CHECK(backend_ptr->last_step_sample_id == 3);
  CHECK(runner.Acknowledge(candidate.candidate.tag, true, &error));
  CHECK(backend_ptr->accepted_receipts == 2);
  CHECK(backend_ptr->absent_rows == 6);

  runner.BeginOwnership(HandoverContext{});
  CHECK(backend_ptr->activation_calls == 1);
  CHECK(backend_ptr->active);
  runner.EndOwnership(StandbyReason::kStandby);
  CHECK(WaitUntil([&] { return backend_ptr->standby_calls == 1 && !runner.prepared(); }));
  CHECK(backend_ptr->absent_rows == 8);

  CHECK(runner.Retire(&error));
  CHECK(runner.worker_closed());
  CHECK(!runner.worker_alive());
}

void FlowFamilyGuidedRefusal()
{
  const PolicyFamilyHost* flow = FindPolicyFamilyHost(PolicyFamilyId::FLOW_TRACKING);
  CHECK(flow != nullptr);
  if (flow == nullptr) return;

  const PolicyFamilyIdentity identity = flow->EvidenceIdentity();
  CHECK(identity.family == PolicyFamilyId::FLOW_TRACKING);
  CHECK(std::string(identity.active_policy_name) == "flow_tracking");
  CHECK(std::string(identity.manager_runner_id) == "flow");

  const PolicyFamilyId flow_family = PolicyFamilyId::FLOW_TRACKING;
  const PolicyFamilyId diffusion_family = PolicyFamilyId::DIFFUSION_TRACKING;

  // a+7 reaches exactly the host whose family matches the selected bundle.
  PolicyFamilyKeyFacts unguided;
  unguided.key = '7';
  unguided.arm_satisfied = true;
  unguided.selected_bundle_family = &flow_family;
  CHECK(flow->OnKey(unguided).action == PolicyFamilyKeyAction::REQUEST_ENGAGE);
  int claimants = 0;
  for (const PolicyFamilyHost* host : RegisteredPolicyFamilyHosts()) {
    if (host->OnKey(unguided).action == PolicyFamilyKeyAction::REQUEST_ENGAGE) ++claimants;
  }
  CHECK(claimants == 1);
  unguided.selected_bundle_family = &diffusion_family;
  CHECK(flow->OnKey(unguided).action == PolicyFamilyKeyAction::IGNORE);
  claimants = 0;
  for (const PolicyFamilyHost* host : RegisteredPolicyFamilyHosts()) {
    if (host->OnKey(unguided).action == PolicyFamilyKeyAction::REQUEST_ENGAGE) ++claimants;
  }
  CHECK(claimants == 0);

  // a+8 is not claimed by this host: a flow bundle may declare guidance references, and the byte
  // falls through to the one guidance menu that lists the selected bundle's references.  It is a
  // menu byte, so no family host may turn it into an engagement.
  PolicyFamilyKeyFacts guided;
  guided.key = '8';
  guided.arm_satisfied = true;
  guided.selected_bundle_family = &flow_family;
  CHECK(flow->OnKey(guided).action == PolicyFamilyKeyAction::IGNORE);
  for (const PolicyFamilyHost* host : RegisteredPolicyFamilyHosts()) {
    CHECK(host->OnKey(guided).action != PolicyFamilyKeyAction::REQUEST_ENGAGE);
  }
}

}  // namespace

int main()
{
  WarmProduceAcknowledgeStandbyRetire();
  FlowFamilyGuidedRefusal();
  if (failures != 0) {
    std::fprintf(stderr, "flow runner tests: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("flow runner tests: PASS\n");
  return 0;
}
