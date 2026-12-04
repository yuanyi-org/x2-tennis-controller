// Offline D5 runner proof.  This suite uses a deterministic lane double; the D5 integration
// suite separately covers the real closure, planner worker and production runner backend.

#include "x2_rl_deploy_controller/diffusion_runner.h"
#include "x2_rl_deploy_controller/policy_manager.h"

#include <atomic>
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

std::vector<std::string> JointNames()
{
  std::vector<std::string> names;
  for (int i = 0; i < 31; ++i) names.push_back("joint_" + std::to_string(i));
  return names;
}

PolicyMetadata Metadata()
{
  PolicyMetadata metadata;
  metadata.joint_names = JointNames();
  metadata.default_joint_pos.assign(31, 0.0);
  metadata.action_scale.assign(31, 0.1);
  metadata.joint_stiffness.assign(31, 10.0);
  metadata.joint_damping.assign(31, 1.0);
  return metadata;
}

Observation ObservationFor(Generation generation, SampleId sample_id)
{
  Observation observation;
  observation.tag.adaptor = "d5-adaptor";
  observation.tag.generation = generation;
  observation.tag.sample_id = sample_id;
  observation.tag.captured_us = static_cast<MonotonicTimeUs>(sample_id);
  observation.joints.reserve(31);
  for (int i = 0; i < 31; ++i) {
    observation.joints.push_back({"joint_" + std::to_string(i), 0.01 * i, 0.0});
  }
  return observation;
}

DiffusionRunnerInput InputFor(Generation generation, SampleId sample_id, Tick tick)
{
  DiffusionRunnerInput input;
  input.observation = ObservationFor(generation, sample_id);
  input.tick = tick;
  input.sensor.joint_position = Eigen::VectorXf::Zero(31);
  input.sensor.joint_velocity = Eigen::VectorXf::Zero(31);
  input.sensor.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);
  input.sensor.gyro = Eigen::Vector3f::Zero();
  return input;
}

Observation ObservationForAdaptor(const std::string& adaptor, Generation generation, SampleId sample_id)
{
  Observation observation = ObservationFor(generation, sample_id);
  observation.tag.adaptor = adaptor;
  return observation;
}

class FixedObservationAdapter final : public PolicyObservationAdapter
{
 public:
  explicit FixedObservationAdapter(std::string name) : name_(std::move(name)) {}
  const std::string& name() const override { return name_; }
  bool BuildObservation(const ObservationAdapterInput& input, MonotonicTimeUs captured_us,
                        Generation generation, Observation* observation,
                        std::string* error) const override
  {
    if (observation == nullptr) {
      if (error != nullptr) *error = "observation target is null";
      return false;
    }
    observation->tag.adaptor = name_;
    observation->tag.captured_us = captured_us;
    observation->tag.generation = generation;
    observation->joints = input.joints;
    observation->imus = input.imus;
    observation->values = input.values;
    if (error != nullptr) error->clear();
    return true;
  }

 private:
  std::string name_;
};

class ImmediateOwner final : public PolicyRunner
{
 public:
  explicit ImmediateOwner(std::vector<std::string> names) : names_(std::move(names)) {}

  bool Warm(std::string* error) override
  {
    if (error != nullptr) error->clear();
    return true;
  }
  bool IsReady() const override { return true; }
  bool IsFaulted(std::string* why) const override
  {
    if (why != nullptr) why->clear();
    return false;
  }
  std::size_t observation_size() const override { return 0; }
  Cadence cadence() const override { return Cadence{50.0, false, 1}; }
  ProduceResult Produce(const Observation&, Tick tick) override
  {
    CommandCandidate candidate;
    candidate.tag.runner = "owner";
    candidate.tag.generation = 1;
    candidate.tag.step_id = tick;
    candidate.raw_action.assign(names_.size(), 0.1);
    for (const std::string& name : names_) {
      JointCommand joint;
      joint.name = name;
      joint.position = 0.1;
      joint.stiffness = 1.0;
      joint.damping = 0.1;
      joint.velocity = {0.0};
      joint.effort = {0.0};
      candidate.joints.push_back(std::move(joint));
    }
    return ProduceResult::Candidate(std::move(candidate));
  }
  bool Acknowledge(const CommandTag&, bool, std::string* error) override
  {
    if (error != nullptr) error->clear();
    return true;
  }
  void BeginOwnership(const HandoverContext&) override {}
  void EndOwnership(StandbyReason) override {}
  bool Retire(std::string* error) override
  {
    if (error != nullptr) error->clear();
    return true;
  }

 private:
  std::vector<std::string> names_;
};

RobotModel FullRobotModel(const std::vector<std::string>& names)
{
  RobotModel model;
  model.groups.push_back(RobotJointGroup{"all", names});
  return model;
}

class FakeBackend final : public DiffusionRunnerBackend
{
 public:
  explicit FakeBackend(int prepare_delay_ms = 0, int step_delay_ms = 0)
  : prepare_delay_ms(prepare_delay_ms), step_delay_ms(step_delay_ms)
  {
  }

  bool Prepare(const Eigen::Quaternionf&, const DiffusionRunnerInputSource& source,
               DiffusionStepResult* first_action, DiffusionRunnerInput* action_input,
               std::string* error) override
  {
    prepare_thread = std::this_thread::get_id();
    prepare_calls.fetch_add(1, std::memory_order_acq_rel);
    prepare_started.store(true, std::memory_order_release);
    prepare_gate_entered.store(true, std::memory_order_release);
    if (prepare_delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(prepare_delay_ms));
    // Optional gate: a cancellation test holds the preparation genuinely in flight, so the cancel
    // happens while the backend call is still running rather than after it returned.
    while (!prepare_gate_open.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (fail_prepare) {
      if (error != nullptr) *error = "deliberate prepare fault";
      return false;
    }
    DiffusionRunnerInput input;
    std::string source_error;
    if (!source(&input, &source_error)) {
      if (error != nullptr) *error = source_error.empty() ? "source unavailable" : source_error;
      return false;
    }
    prepare_decoder_calls = 3;
    prepare_planner_calls = 1;
    if (first_action == nullptr || action_input == nullptr) {
      if (error != nullptr) *error = "prepare output is null";
      return false;
    }
    accepted_plan_id = 1;
    *first_action = MakeAction(input.tick, 1, accepted_plan_id);
    *action_input = input;
    if (error != nullptr) error->clear();
    return true;
  }

  bool Step(const DiffusionRunnerInput& input, DiffusionStepResult* result,
            std::string* error) override
  {
    step_thread = std::this_thread::get_id();
    step_started.store(true, std::memory_order_release);
    ++step_calls;
    last_step_tick = input.tick;
    last_step_sample_id = input.observation.tag.sample_id;
    // Every tick submits or replaces a planner request.  A busy denoiser leaves
    // `planner_requests_outstanding` above zero, yet the accepted plan still decodes the current
    // row, so a step never waits for the request to complete.
    ++planner_requests_outstanding;
    if (step_delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(step_delay_ms));
    if (fault_on_step) {
      result->status = x2::d5::DiffusionStatus::RESET;
      result->detail = "deliberate reset";
      if (error != nullptr) error->clear();
      return true;
    }
    if (result == nullptr) {
      if (error != nullptr) *error = "step result is null";
      return false;
    }
    if (pending_plan_ticks > 0) {
      --pending_plan_ticks;
      result->status = x2::d5::DiffusionStatus::WAITING_FOR_PLAN;
      result->detail = "the accepted plan has no eligible row at this tick";
      if (error != nullptr) error->clear();
      return true;
    }
    *result = MakeAction(input.tick, ++next_execution_id, accepted_plan_id);
    if (error != nullptr) error->clear();
    return true;
  }

  bool Acknowledge(const DiffusionStepResult&, bool accepted, std::string* error) override
  {
    if (accepted) {
      ++accepted_receipts;
      if (absent_rows > 0) --absent_rows;
      ++history_rows;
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
    // Optional gate: the cancellation test holds the standby so the window between a completed
    // Prepare and the episode reset is observable deterministically.
    standby_gate_entered.store(true, std::memory_order_release);
    while (!standby_gate_open.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ++standby_calls;
    active = false;
    history_rows = 0;
    absent_rows = 8;
    if (error != nullptr) error->clear();
    return true;
  }

  bool SetGeneration(Generation new_generation, std::string* error) override
  {
    generation = new_generation;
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

  static DiffusionStepResult MakeAction(Tick tick, x2::d5::ExecutionId execution,
                                        x2::d5::PlanId plan)
  {
    DiffusionStepResult result;
    result.status = x2::d5::DiffusionStatus::ACTION;
    result.control_tick = tick;
    result.sample_id = tick;
    result.execution_id = execution;
    result.provenance.plan_id = plan;
    result.provenance.policy_generation = 1;
    result.provenance.valid_until_tick = tick + 32;
    for (int i = 0; i < 31; ++i) result.action[static_cast<std::size_t>(i)] = 0.01F * i;
    return result;
  }

  int prepare_delay_ms{0};
  int step_delay_ms{0};
  bool fail_prepare{false};
  /// Cancellation-race control: Prepare waits here until the test opens the gate, and
  /// `prepare_gate_entered` proves the wait was reached.
  std::atomic<bool> prepare_gate_open{true};
  std::atomic<bool> prepare_gate_entered{false};
  /// Every backend Prepare() entry, so a test can assert exactly one fresh preparation.
  std::atomic<int> prepare_calls{0};
  std::atomic<bool> standby_gate_open{true};
  std::atomic<bool> standby_gate_entered{false};
  bool fault_on_step{false};
  std::atomic<bool> prepare_started{false};
  std::atomic<bool> step_started{false};
  std::thread::id prepare_thread;
  std::thread::id step_thread;
  int prepare_decoder_calls{0};
  int prepare_planner_calls{0};
  int step_calls{0};
  Tick last_step_tick{0};
  SampleId last_step_sample_id{0};
  int planner_requests_outstanding{0};
  int accepted_receipts{0};
  int rejected_receipts{0};
  int activation_calls{0};
  int standby_calls{0};
  int history_rows{0};
  int absent_rows{8};
  Generation generation{1};
  x2::d5::PlanId accepted_plan_id{1};
  /// Step calls that must return WAITING_FOR_PLAN before the accepted plan becomes eligible.
  /// Models the denoiser latency the runner never waits for.
  int pending_plan_ticks{0};
  bool active{false};
  bool closed{false};
  bool alive{true};

 private:
  x2::d5::ExecutionId next_execution_id{1};
};

DiffusionRunnerOptions Options(const DiffusionRunnerInputSource& source)
{
  DiffusionRunnerOptions options;
  options.runner_id = "d5";
  options.adaptor_name = "d5-adaptor";
  options.generation = 1;
  options.cadence = Cadence{50.0, true, 1};
  options.metadata = Metadata();
  options.pipeline_params.blend_s = 0.1;
  options.pipeline_params.clamp_to_limits = false;
  options.prepare_source = source;
  options.input_builder = [](const Observation& observation, Tick tick, DiffusionRunnerInput* input,
                              std::string* error) {
    if (input == nullptr) {
      if (error != nullptr) *error = "input target is null";
      return false;
    }
    input->observation = observation;
    input->tick = tick;
    input->sensor.joint_position = Eigen::VectorXf::Zero(31);
    input->sensor.joint_velocity = Eigen::VectorXf::Zero(31);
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

void PrepareAndCheckLifecycle()
{
  auto source = [](DiffusionRunnerInput* input, std::string* error) {
    if (input == nullptr) {
      if (error != nullptr) *error = "source target is null";
      return false;
    }
    *input = InputFor(1, 1, 1);
    if (error != nullptr) error->clear();
    return true;
  };
  auto backend = std::make_unique<FakeBackend>(150, 0);
  FakeBackend* backend_ptr = backend.get();
  DiffusionRunner runner(Options(source), std::move(backend));
  const auto begin = std::chrono::steady_clock::now();
  std::string error;
  CHECK(runner.Warm(&error));
  const auto warm_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - begin).count();
  CHECK(warm_ms < 100);
  CHECK(!runner.IsReady());
  CHECK(WaitUntil([&] { return runner.prepared(); }));
  CHECK(backend_ptr->prepare_thread != std::this_thread::get_id());
  CHECK(backend_ptr->prepare_decoder_calls == 3);
  CHECK(backend_ptr->prepare_planner_calls == 1);
  runner.SetCurrentTick(34);
  CHECK(!runner.IsReady());
  runner.SetCurrentTick(1);
  CHECK(runner.IsReady());

  const Observation observation = ObservationFor(1, 2);
  ProduceResult candidate = runner.Produce(observation, 2);
  CHECK(candidate.status == ProduceStatus::kCandidate);
  CHECK(runner.candidate_pending());
  CHECK(backend_ptr->step_calls == 0);  // the prepared action is converted, not re-decoded
  CHECK(backend_ptr->absent_rows == 8);
  CHECK(runner.Acknowledge(candidate.candidate.tag, false, &error));
  CHECK(!runner.candidate_pending());  // the receipt is applied in the same call
  CHECK(backend_ptr->rejected_receipts == 1);
  CHECK(backend_ptr->history_rows == 0);
  CHECK(backend_ptr->absent_rows == 8);

  // The next owner tick builds the input and steps the backend on the calling thread, then
  // returns the action in the same call.  There is no second service round trip.
  candidate = runner.Produce(ObservationFor(1, 3), 3);
  CHECK(candidate.status == ProduceStatus::kCandidate);
  CHECK(backend_ptr->step_calls == 1);
  CHECK(backend_ptr->step_thread == std::this_thread::get_id());
  CHECK(backend_ptr->last_step_tick == 3);
  CHECK(backend_ptr->last_step_sample_id == 3);
  CHECK(runner.Acknowledge(candidate.candidate.tag, true, &error));
  CHECK(backend_ptr->history_rows == 1);
  CHECK(backend_ptr->absent_rows == 7);
  CHECK(backend_ptr->activation_calls == 0);
  runner.BeginOwnership(HandoverContext{});
  CHECK(backend_ptr->activation_calls == 1);  // activation is direct, not posted
  CHECK(runner.worker_alive());
  runner.EndOwnership(StandbyReason::kStandby);
  CHECK(WaitUntil([&] { return backend_ptr->standby_calls == 1 && !runner.prepared(); }));
  CHECK(backend_ptr->history_rows == 0);
  CHECK(backend_ptr->absent_rows == 8);
  CHECK(runner.Warm(&error));
  CHECK(WaitUntil([&] { return runner.IsReady(); }));
  CHECK(backend_ptr->absent_rows == 8);
  CHECK(runner.Retire(&error));
  CHECK(runner.worker_closed());
  CHECK(!runner.worker_alive());
}

/// Test-only bounded blocking driver for the asynchronous D5 planner.  The production runner
/// never waits for the denoiser: Produce reports no candidate until an eligible plan exists.  An
/// offline or simulation test that needs a decoded action therefore retries Produce on advancing
/// manager ticks under a wall-clock bound.  This helper is reachable only from this test binary;
/// it adds no controller option, and an expired bound is an explicit false instead of a
/// synthesized action.  The tick is the virtual manager clock, not a real-time throughput claim.
bool ProduceCandidateBlocking(DiffusionRunner* runner, const Observation& observation, Tick first_tick,
                              int timeout_ms, ProduceResult* candidate)
{
  if (candidate != nullptr) *candidate = ProduceResult{};
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  for (Tick tick = first_tick;; ++tick) {
    runner->SetCurrentTick(tick);
    ProduceResult produced = runner->Produce(observation, tick);
    if (produced.status == ProduceStatus::kCandidate) {
      if (candidate != nullptr) *candidate = std::move(produced);
      return true;
    }
    if (produced.status == ProduceStatus::kFault) return false;
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

void BusyDenoiserDecodesCurrentRowSynchronously()
{
  auto source = [](DiffusionRunnerInput* input, std::string* error) {
    *input = InputFor(1, 1, 1);
    if (error != nullptr) error->clear();
    return true;
  };
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  DiffusionRunner runner(Options(source), std::move(backend));
  std::string error;
  CHECK(runner.Warm(&error));
  CHECK(WaitUntil([&] { return runner.prepared(); }));

  runner.SetCurrentTick(2);
  ProduceResult prepared = runner.Produce(ObservationFor(1, 2), 2);
  CHECK(prepared.status == ProduceStatus::kCandidate);
  CHECK(runner.Acknowledge(prepared.candidate.tag, true, &error));
  runner.BeginOwnership(HandoverContext{});

  // The denoiser is busy: the backend keeps a planner request outstanding on every tick.  The
  // accepted plan is still eligible, so one manager call decodes the current row with the current
  // conditioning and returns the action; the runner never waits for the denoiser.
  runner.SetCurrentTick(3);
  ProduceResult first = runner.Produce(ObservationFor(1, 3), 3);
  CHECK(first.status == ProduceStatus::kCandidate);
  CHECK(backend_ptr->step_thread == std::this_thread::get_id());
  CHECK(backend_ptr->last_step_tick == 3);
  CHECK(backend_ptr->last_step_sample_id == 3);
  CHECK(backend_ptr->planner_requests_outstanding == 1);
  CHECK(runner.Acknowledge(first.candidate.tag, true, &error));

  runner.SetCurrentTick(4);
  ProduceResult second = runner.Produce(ObservationFor(1, 4), 4);
  CHECK(second.status == ProduceStatus::kCandidate);
  CHECK(backend_ptr->last_step_tick == 4);
  CHECK(backend_ptr->last_step_sample_id == 4);
  CHECK(backend_ptr->planner_requests_outstanding == 2);
  // The same accepted plan is reused and the decoded row advances instead of repeating one row.
  CHECK(second.candidate.tag.plan_id == first.candidate.tag.plan_id);
  CHECK(second.candidate.tag.step_id != first.candidate.tag.step_id);
  CHECK(runner.Acknowledge(second.candidate.tag, true, &error));

  CHECK(runner.Retire(&error));
}

void BlockingHelperResolvesOrFailsExplicitly()
{
  auto source = [](DiffusionRunnerInput* input, std::string* error) {
    *input = InputFor(1, 1, 1);
    if (error != nullptr) error->clear();
    return true;
  };

  // Bounded success: the planner answers after a few ticks, and the helper blocks until then.
  {
    auto backend = std::make_unique<FakeBackend>();
    FakeBackend* backend_ptr = backend.get();
    backend_ptr->pending_plan_ticks = 3;
    DiffusionRunner runner(Options(source), std::move(backend));
    std::string error;
    CHECK(runner.Warm(&error));
    CHECK(WaitUntil([&] { return runner.prepared(); }));
    runner.SetCurrentTick(2);
    ProduceResult prepared = runner.Produce(ObservationFor(1, 2), 2);
    CHECK(prepared.status == ProduceStatus::kCandidate);
    CHECK(runner.Acknowledge(prepared.candidate.tag, true, &error));
    runner.BeginOwnership(HandoverContext{});

    ProduceResult candidate;
    CHECK(ProduceCandidateBlocking(&runner, ObservationFor(1, 3), 3, 1000, &candidate));
    CHECK(candidate.status == ProduceStatus::kCandidate);
    CHECK(backend_ptr->step_calls >= 4);
    CHECK(runner.Retire(&error));
  }

  // Explicit failure: the planner never answers.  The helper returns false at its bound instead
  // of hanging or fabricating an action.
  {
    auto backend = std::make_unique<FakeBackend>();
    FakeBackend* backend_ptr = backend.get();
    backend_ptr->pending_plan_ticks = 1000000;
    DiffusionRunner runner(Options(source), std::move(backend));
    std::string error;
    CHECK(runner.Warm(&error));
    CHECK(WaitUntil([&] { return runner.prepared(); }));
    runner.SetCurrentTick(2);
    ProduceResult prepared = runner.Produce(ObservationFor(1, 2), 2);
    CHECK(prepared.status == ProduceStatus::kCandidate);
    CHECK(runner.Acknowledge(prepared.candidate.tag, true, &error));
    runner.BeginOwnership(HandoverContext{});

    ProduceResult candidate;
    CHECK(!ProduceCandidateBlocking(&runner, ObservationFor(1, 3), 3, 50, &candidate));
    CHECK(candidate.status == ProduceStatus::kNoCandidate);
    CHECK(backend_ptr->step_calls > 0);
    CHECK(runner.Retire(&error));
  }
}

void SlowSuccessorKeepsCurrentOwnerProducing()
{
  const std::vector<std::string> names = JointNames();
  auto source = [](DiffusionRunnerInput* input, std::string* error) {
    *input = InputFor(1, 1, 1);
    if (error != nullptr) error->clear();
    return true;
  };
  auto slow_backend = std::make_unique<FakeBackend>(300, 0);
  FakeBackend* slow_backend_ptr = slow_backend.get();
  auto diffusion = std::make_unique<DiffusionRunner>(Options(source), std::move(slow_backend));
  PolicyManager manager(PolicyManagerConfig{FullRobotModel(names), 50.0, 3, {}, {}});
  std::string error;
  CHECK(manager.RegisterAdaptor(std::make_unique<FixedObservationAdapter>("owner-adaptor"), &error));
  CHECK(manager.RegisterAdaptor(std::make_unique<FixedObservationAdapter>("d5-adaptor"), &error));
  CHECK(manager.RegisterRunner(RunnerRegistration{"owner", "owner-adaptor", 1},
                               std::make_unique<ImmediateOwner>(names), &error));
  CHECK(manager.RegisterRunner(RunnerRegistration{"d5", "d5-adaptor", 1},
                               std::move(diffusion), &error));
  CHECK(manager.Warm("owner", &error));
  CHECK(manager.SetObservation("owner", ObservationForAdaptor("owner-adaptor", 1, 1), &error));
  CHECK(manager.Tick(1).command_accepted);
  CHECK(manager.owner() == "owner");
  CHECK(manager.Warm("d5", &error));

  for (Tick tick = 2; tick <= 7; ++tick) {
    CHECK(manager.SetObservation("owner", ObservationForAdaptor("owner-adaptor", 1, tick), &error));
    CHECK(manager.SetObservation("d5", ObservationFor(1, tick), &error));
    const auto start = std::chrono::steady_clock::now();
    const TickResult result = manager.Tick(tick);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();
    CHECK(!result.ownership_transferred);
    CHECK(result.command_accepted);
    CHECK(result.owner == "owner");
    CHECK(elapsed < 100);
  }
  CHECK(WaitUntil([&] { return slow_backend_ptr->prepare_started.load(std::memory_order_acquire); }));
  CHECK(WaitUntil([&] {
    return manager.state("d5") == OwnershipState::kReady ||
           (slow_backend_ptr->prepare_decoder_calls == 3 && manager.owner() == "owner");
  }, 1000));
  // The manager learns a successor is ready on a tick, and the backend's final prepare call can land
  // just before the runner flips to prepared.  So require the promotion to be observed within a few
  // ticks rather than on this exact tick.  Measured before this change: 4 of 40 runs transferred one
  // tick late and 0 of 40 never transferred, so the exact-tick assertion was over-specified and this
  // was a test defect, not an ownership defect (parent, 2026-10-10).
  bool promoted = false;
  for (Tick promotion_tick = 8; promotion_tick <= 10 && !promoted; ++promotion_tick) {
    manager.SetObservation("owner", ObservationForAdaptor("owner-adaptor", 1, promotion_tick), &error);
    manager.SetObservation("d5", ObservationFor(1, promotion_tick), &error);
    const TickResult promotion = manager.Tick(promotion_tick);
    promoted = promotion.ownership_transferred;
    if (promoted) CHECK(manager.owner() == "d5");
  }
  CHECK(promoted);
}
void FaultDoesNotActivate()
{
  auto source = [](DiffusionRunnerInput* input, std::string* error) {
    *input = InputFor(1, 1, 1);
    if (error != nullptr) error->clear();
    return true;
  };
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  backend_ptr->fail_prepare = true;
  DiffusionRunner runner(Options(source), std::move(backend));
  std::string error;
  CHECK(runner.Warm(&error));
  CHECK(WaitUntil([&] {
    std::string why;
    return runner.IsFaulted(&why);
  }));
  CHECK(runner.Produce(ObservationFor(1, 2), 2).status == ProduceStatus::kFault);
  runner.BeginOwnership(HandoverContext{});
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  CHECK(backend_ptr->activation_calls == 0);
  CHECK(runner.Retire(&error));
}

}  // namespace

// A preparation cancelled while its backend Prepare is still in flight must not become ready when
// that call finally returns.  This is the runner half of the measured-state loss repair: without
// the cancellation epoch a recovered state could promote a plan built before the loss, with no new
// operator request.
void CancelledPreparationCannotRevive()
{
  auto source = [](DiffusionRunnerInput* input, std::string* error) {
    if (input == nullptr) {
      if (error != nullptr) *error = "source target is null";
      return false;
    }
    *input = InputFor(1, 1, 1);
    if (error != nullptr) error->clear();
    return true;
  };
  auto backend = std::make_unique<FakeBackend>(0, 0);
  FakeBackend* backend_ptr = backend.get();
  backend_ptr->prepare_gate_open.store(false, std::memory_order_release);
  // The standby is held open so the exact window is observable: the in-flight Prepare has
  // returned, and the episode reset has not run yet.
  backend_ptr->standby_gate_open.store(false, std::memory_order_release);
  DiffusionRunner runner(Options(source), std::move(backend));
  std::string error;

  CHECK(runner.Warm(&error));
  CHECK(WaitUntil([&] { return backend_ptr->prepare_gate_entered.load(std::memory_order_acquire); }));
  CHECK(!runner.prepared());

  // The cancel (exactly what the manager's CancelWarming does) arrives while Prepare is in flight.
  runner.EndOwnership(StandbyReason::kRequested);
  CHECK(!runner.prepared());
  CHECK(!runner.IsReady());
  const ProduceResult while_cancelled = runner.Produce(ObservationFor(1, 1), 1);
  CHECK(while_cancelled.status == ProduceStatus::kNoCandidate);

  // Let the in-flight Prepare return, and hold the standby: this is the window in which a cancelled
  // preparation could revive.  It must stay non-promotable.
  backend_ptr->prepare_gate_open.store(true, std::memory_order_release);
  CHECK(WaitUntil([&] { return backend_ptr->standby_gate_entered.load(std::memory_order_acquire); }));
  CHECK(!runner.prepared());
  CHECK(!runner.IsReady());
  const ProduceResult after_return = runner.Produce(ObservationFor(1, 2), 2);
  CHECK(after_return.status == ProduceStatus::kNoCandidate);

  // Release the standby: the episode is reset and the runner stays non-promotable.
  backend_ptr->standby_gate_open.store(true, std::memory_order_release);
  CHECK(WaitUntil([&] { return backend_ptr->standby_calls >= 1; }));
  CHECK(WaitUntil([&] { return !runner.prepared() && !runner.IsReady(); }));

  // A fresh explicit request re-arms preparation: the cancellation is a tombstone, not a break.
  CHECK(runner.Warm(&error));
  CHECK(WaitUntil([&] { return runner.prepared(); }));
  runner.SetCurrentTick(1);
  CHECK(runner.IsReady());
  const ProduceResult promoted = runner.Produce(ObservationFor(1, 3), 3);
  CHECK(promoted.status == ProduceStatus::kCandidate);
  runner.Acknowledge(promoted.candidate.tag, true, &error);
  CHECK(backend_ptr->history_rows == 1);
  CHECK(runner.Retire(&error));
}

/// A source whose observation tags follow the generation the test is currently in, so a fresh
/// preparation validates and a superseded one is rejected by its tag alone.
DiffusionRunnerInputSource GenerationTaggedSource(std::atomic<Generation>* current_generation)
{
  return [current_generation](DiffusionRunnerInput* input, std::string* error) {
    if (input == nullptr) {
      if (error != nullptr) *error = "source target is null";
      return false;
    }
    *input = InputFor(current_generation->load(std::memory_order_acquire), 1, 1);
    if (error != nullptr) error->clear();
    return true;
  };
}

// P1 (recheck): a fresh explicit request that arrives WHILE a cancelled Prepare is still in flight
// used to be dropped, because Warm() advanced the cancellation epoch and returned without
// retaining the request, after which the discarded completion left the manager warming forever.
void FreshWarmDuringCancelledPrepareStartsExactlyOnePreparation()
{
  std::atomic<Generation> source_generation{1};
  auto backend = std::make_unique<FakeBackend>(0, 0);
  FakeBackend* backend_ptr = backend.get();
  backend_ptr->prepare_gate_open.store(false, std::memory_order_release);
  DiffusionRunner runner(Options(GenerationTaggedSource(&source_generation)), std::move(backend));
  std::string error;

  CHECK(runner.Warm(&error));
  CHECK(WaitUntil([&] { return backend_ptr->prepare_gate_entered.load(std::memory_order_acquire); }));
  CHECK(backend_ptr->prepare_calls.load() == 1);

  // The measured-state loss cancels the preparation while its Prepare is blocked in the backend.
  runner.EndOwnership(StandbyReason::kRequested);
  CHECK(!runner.prepared());
  CHECK(!runner.IsReady());

  // The operator's fresh request arrives BEFORE that Prepare returns: it must survive.  A repeated
  // call in the same window is idempotent and must not queue a second preparation.
  CHECK(runner.Warm(&error));
  CHECK(runner.Warm(&error));
  const ProduceResult cancelled = runner.Produce(ObservationFor(1, 1), 1);
  CHECK(cancelled.status == ProduceStatus::kNoCandidate);  // no command from the cancelled run
  CHECK(!runner.candidate_pending());

  backend_ptr->prepare_gate_open.store(true, std::memory_order_release);
  CHECK(WaitUntil([&] { return runner.prepared(); }));
  CHECK(!runner.IsFaulted(&error));
  CHECK(backend_ptr->prepare_calls.load() == 2);  // exactly one fresh preparation, no extra request
  CHECK(backend_ptr->standby_calls == 1);
  runner.SetCurrentTick(1);
  CHECK(runner.IsReady());
  const ProduceResult fresh = runner.Produce(ObservationFor(1, 2), 2);
  CHECK(fresh.status == ProduceStatus::kCandidate);
  CHECK(runner.Acknowledge(fresh.candidate.tag, true, &error));
  CHECK(runner.Retire(&error));
}

// P1 (recheck), second window: a request that arrives while the backend standby is still running
// was read outside the mutex before the call and swallowed by the episode reset.
void FreshWarmDuringStandbyStartsExactlyOnePreparation()
{
  std::atomic<Generation> source_generation{1};
  auto backend = std::make_unique<FakeBackend>(0, 0);
  FakeBackend* backend_ptr = backend.get();
  DiffusionRunner runner(Options(GenerationTaggedSource(&source_generation)), std::move(backend));
  std::string error;

  // One healthy preparation, then the cancel's standby is held open.
  CHECK(runner.Warm(&error));
  CHECK(WaitUntil([&] { return runner.prepared(); }));
  CHECK(backend_ptr->prepare_calls.load() == 1);
  backend_ptr->standby_gate_open.store(false, std::memory_order_release);
  runner.EndOwnership(StandbyReason::kRequested);
  CHECK(WaitUntil([&] { return backend_ptr->standby_gate_entered.load(std::memory_order_acquire); }));
  CHECK(!runner.prepared());

  // The fresh request arrives during the standby.  The reset must retain it.
  CHECK(runner.Warm(&error));
  backend_ptr->standby_gate_open.store(true, std::memory_order_release);
  CHECK(WaitUntil([&] { return runner.prepared(); }));
  CHECK(!runner.IsFaulted(&error));
  CHECK(backend_ptr->standby_calls == 1);
  CHECK(backend_ptr->prepare_calls.load() == 2);  // exactly one fresh preparation
  runner.SetCurrentTick(1);
  CHECK(runner.IsReady());

  // Idempotent repeats must not queue an extra preparation.
  CHECK(runner.Warm(&error));
  CHECK(runner.Warm(&error));
  CHECK(runner.prepared());
  CHECK(backend_ptr->prepare_calls.load() == 2);
  CHECK(!runner.IsFaulted(&error));
  CHECK(runner.Retire(&error));
}

// A superseded completion that still carries the OLD generation's observation tag must be a
// tombstone: it may not become ready, command, or fault the newer generation.  The source gate
// holds the prepare SOURCE open, so the completion carries the tag of the generation that was
// current when the preparation started, exactly like a real backend that captured its sensors
// before the re-engagement.
void SupersededCompletionCannotFaultTheNewerGeneration()
{
  std::atomic<Generation> current_generation{1};
  std::atomic<bool> source_gate_open{false};
  std::atomic<bool> source_entered{false};
  auto source = [&](DiffusionRunnerInput* input, std::string* error) {
    if (input == nullptr) {
      if (error != nullptr) *error = "source target is null";
      return false;
    }
    // The tag of the generation that was current when this preparation captured its sensors.
    const Generation captured = current_generation.load(std::memory_order_acquire);
    source_entered.store(true, std::memory_order_release);
    while (!source_gate_open.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    *input = InputFor(captured, 1, 1);
    if (error != nullptr) error->clear();
    return true;
  };
  auto backend = std::make_unique<FakeBackend>(0, 0);
  FakeBackend* backend_ptr = backend.get();
  DiffusionRunner runner(Options(source), std::move(backend));
  std::string error;

  CHECK(runner.Warm(&error));
  CHECK(WaitUntil([&] { return source_entered.load(std::memory_order_acquire); }));
  CHECK(backend_ptr->prepare_calls.load() == 1);

  // The manager re-engages for the next engagement while the old Prepare is still in flight: a new
  // generation and a fresh request, exactly as Reengage()+Warm() does it.
  runner.SetGeneration(2);
  current_generation.store(2, std::memory_order_release);
  CHECK(runner.Warm(&error));
  // Nothing from the superseded run may be commandable: its preparation is still in flight, so
  // there is no prepared action, no candidate and no readiness to report.
  CHECK(!runner.prepared());
  CHECK(!runner.candidate_pending());
  CHECK(!runner.IsReady());

  // The stale completion now returns an observation tagged with the superseded generation 1.  It is
  // discarded before it is validated, so it neither faults the newer generation nor becomes ready.
  source_gate_open.store(true, std::memory_order_release);
  CHECK(WaitUntil([&] { return runner.prepared(); }));
  CHECK(!runner.IsFaulted(&error));
  CHECK(runner.Diagnostic().find("faulted=0") != std::string::npos);
  CHECK(backend_ptr->prepare_calls.load() == 2);  // the tombstone was discarded, not retried
  runner.SetCurrentTick(1);
  CHECK(runner.IsReady());
  const ProduceResult candidate = runner.Produce(ObservationFor(2, 5), 5);
  CHECK(candidate.status == ProduceStatus::kCandidate);  // the FRESH preparation commands
  CHECK(runner.Acknowledge(candidate.candidate.tag, true, &error));
  CHECK(runner.Retire(&error));
}

int main()
{
  PrepareAndCheckLifecycle();
  CancelledPreparationCannotRevive();
  FreshWarmDuringCancelledPrepareStartsExactlyOnePreparation();
  FreshWarmDuringStandbyStartsExactlyOnePreparation();
  SupersededCompletionCannotFaultTheNewerGeneration();
  BusyDenoiserDecodesCurrentRowSynchronously();
  BlockingHelperResolvesOrFailsExplicitly();
  SlowSuccessorKeepsCurrentOwnerProducing();
  FaultDoesNotActivate();
  if (failures != 0) {
    std::fprintf(stderr, "diffusion runner tests: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("diffusion runner tests: PASS\n");
  return 0;
}
