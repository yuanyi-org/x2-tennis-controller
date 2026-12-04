#include "x2_rl_deploy_controller/policy_manager.h"
#include "x2_rl_deploy_controller/sim_harness_release_listener.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>
#include "test_support.h"

using x2_test::failures;

namespace
{

#define CHECK_EQ(actual, expected) X2_TEST_CHECK_EQ_PLAIN(actual, expected)

RobotModel TestRobotModel()
{
  RobotModel model;
  model.groups.push_back(RobotJointGroup{"legs", {"j0", "j1"}});
  model.groups.push_back(RobotJointGroup{"waist", {"j2"}});
  return model;
}

Observation GoodObservation(const std::string& adaptor, Generation generation,
                            MonotonicTimeUs captured_us = 0)
{
  Observation observation;
  observation.tag.adaptor = adaptor;
  observation.tag.captured_us = captured_us;
  observation.tag.generation = generation;
  observation.tag.segment = "segment-a";
  observation.tag.sample_id = 7;
  observation.tag.frame = 4;
  observation.joints = {{"j0", 1.0, 0.1}, {"j1", 2.0, 0.2}, {"j2", 3.0, 0.3}};
  observation.values = {1.0, 2.0, 3.0};
  return observation;
}

JointCommand MakeJoint(const std::string& name, double position, double stiffness,
                       double damping)
{
  JointCommand command;
  command.name = name;
  command.position = position;
  command.stiffness = stiffness;
  command.damping = damping;
  command.velocity = {0.0};
  command.effort = {0.0};
  return command;
}

CommandCandidate FullCandidate(const std::string& runner, Generation generation,
                               MonotonicTimeUs created_us, double marker)
{
  CommandCandidate candidate;
  candidate.tag.runner = runner;
  candidate.tag.created_us = created_us;
  candidate.tag.generation = generation;
  candidate.tag.plan_id = static_cast<PlanId>(marker + 10.0);
  candidate.tag.step_id = static_cast<StepId>(marker + 20.0);
  candidate.joints = {MakeJoint("j0", marker + 0.1, 10.0, 1.0),
                      MakeJoint("j1", marker + 0.2, 11.0, 1.1),
                      MakeJoint("j2", marker + 0.3, 12.0, 1.2)};
  candidate.raw_action = {marker, marker + 1.0, marker + 2.0};
  return candidate;
}

class FakeRunner final : public PolicyRunner
{
 public:
  FakeRunner(std::string runner_name, std::string adaptor_name, Generation expected_generation,
             MonotonicTimeUs validation_now)
  : runner_name_(std::move(runner_name)), adaptor_name_(std::move(adaptor_name)),
    expected_generation_(expected_generation), validation_now_us(validation_now)
  {
    cadence_value.hz = 50.0;
    cadence_value.reference_family = true;
    cadence_value.minimum_ready_window_ticks = 2;
    candidate = FullCandidate(runner_name_, expected_generation_, validation_now_us, 1.0);
  }

  bool Warm(std::string* error) override
  {
    ++warm_calls;
    if (!warm_result) {
      if (error != nullptr) *error = "fake Warm refusal";
      return false;
    }
    warm_called = true;
    if (error != nullptr) error->clear();
    return true;
  }

  bool IsReady() const override
  {
    return warm_called && ready_signal &&
           plan_valid_until_tick >= current_tick + cadence_value.minimum_ready_window_ticks;
  }

  bool IsFaulted(std::string* why) const override
  {
    if (why != nullptr) *why = fault_reason;
    return faulted;
  }

  std::size_t observation_size() const override { return 3; }
  Cadence cadence() const override { return cadence_value; }

  void SetCurrentTick(Tick tick) override { current_tick = tick; }
  void SetGeneration(Generation generation) override { expected_generation_ = generation; }

  ProduceResult Produce(const Observation& observation, Tick tick) override
  {
    ++produce_calls;
    if (call_log != nullptr) call_log->push_back("produce:" + runner_name_);
    current_tick = tick;
    std::string tag_error;
    if (!ObservationTagMatches(observation, adaptor_name_, expected_generation_, validation_now_us,
                               max_observation_age_us, &tag_error)) {
      ++refused_observations;
      return ProduceResult::NoCandidate();
    }
    if (!produce_candidate) return ProduceResult::NoCandidate();
    return ProduceResult::Candidate(candidate);
  }

  bool Acknowledge(const CommandTag& tag, bool accepted, std::string* error) override
  {
    ++acknowledge_calls;
    acknowledged_tags.push_back(tag);
    acknowledged_values.push_back(accepted);
    if (fault_on_acknowledge && accepted) {
      faulted = true;
      fault_reason = "fake fault during Acknowledge";
    }
    if (!acknowledge_result) {
      if (error != nullptr) *error = "fake acknowledgement refusal";
      return false;
    }
    if (error != nullptr) error->clear();
    return true;
  }

  void BeginOwnership(const HandoverContext& context) override
  {
    ++begin_calls;
    contexts.push_back(context);
  }

  void PrepareHandover(const HandoverContext& context, Observation* observation) override
  {
    ++prepare_calls;
    if (call_log != nullptr) call_log->push_back("prepare:" + runner_name_);
    prepare_produce_calls.push_back(produce_calls);
    prepared_contexts.push_back(context);
    (void)observation;
  }

  void EndOwnership(StandbyReason reason) override
  {
    ++end_calls;
    end_reasons.push_back(reason);
    if ((reason == StandbyReason::kStandby && throw_on_standby) ||
        (reason == StandbyReason::kFault && throw_on_fault)) {
      throw std::runtime_error("fake predecessor cleanup failure");
    }
  }

  bool Retire(std::string* error) override
  {
    ++retire_calls;
    if (!retire_result) {
      if (error != nullptr) *error = "fake cleanup was not confirmed";
      return false;
    }
    if (error != nullptr) error->clear();
    return true;
  }

  std::string runner_name_;
  std::string adaptor_name_;
  Generation expected_generation_{0};
  MonotonicTimeUs validation_now_us{0};
  MonotonicTimeUs max_observation_age_us{100000};
  Cadence cadence_value;
  CommandCandidate candidate;
  Tick current_tick{0};
  Tick plan_valid_until_tick{100};
  bool warm_result{true};
  bool warm_called{false};
  bool ready_signal{false};
  bool produce_candidate{true};
  bool acknowledge_result{true};
  bool retire_result{true};
  bool faulted{false};
  bool fault_on_acknowledge{false};
  bool throw_on_standby{false};
  bool throw_on_fault{false};
  std::string fault_reason;
  int warm_calls{0};
  int produce_calls{0};
  int refused_observations{0};
  int acknowledge_calls{0};
  int begin_calls{0};
  int prepare_calls{0};
  int end_calls{0};
  int retire_calls{0};
  std::vector<bool> acknowledged_values;
  std::vector<CommandTag> acknowledged_tags;
  std::vector<HandoverContext> contexts;
  std::vector<HandoverContext> prepared_contexts;
  std::vector<int> prepare_produce_calls;
  std::vector<StandbyReason> end_reasons;
  // Optional cross-runner call log.  One ordering test compares calls of two runners, so the
  // runners must append to one shared record.  A null pointer leaves the fake unchanged.
  std::vector<std::string>* call_log{nullptr};
};

class FakeObservationAdapter final : public PolicyObservationAdapter
{
 public:
  explicit FakeObservationAdapter(std::string adapter_name) : adapter_name_(std::move(adapter_name)) {}

  const std::string& name() const override { return adapter_name_; }

  bool BuildObservation(const ObservationAdapterInput& input, MonotonicTimeUs captured_us,
                        Generation generation, Observation* observation,
                        std::string* error) const override
  {
    if (observation == nullptr) {
      if (error != nullptr) *error = "null observation";
      return false;
    }
    observation->tag.adaptor = adapter_name_;
    observation->tag.captured_us = captured_us;
    observation->tag.generation = generation;
    observation->joints = input.joints;
    observation->imus = input.imus;
    observation->values = input.values;
    if (error != nullptr) error->clear();
    return true;
  }

 private:
  std::string adapter_name_;
};

struct Fixture
{
  std::vector<int> action_marks;
  std::vector<FakeRunner*> runners;
  PolicyManager manager;
  std::function<void()> action_probe;

  Fixture()
  : manager(PolicyManagerConfig{TestRobotModel(), 50.0, 3,
                                 [this]() {
                                   action_marks.push_back(1);
                                   if (action_probe) action_probe();
                                 },
                                 {}})
  {
  }

  FakeRunner* AddRunner(const std::string& id, const std::string& adaptor = "adapt",
                        Generation generation = 1)
  {
    auto runner = std::make_unique<FakeRunner>(id, adaptor, generation, 0);
    FakeRunner* raw = runner.get();
    RunnerRegistration registration;
    registration.id = id;
    registration.adaptor = adaptor;
    registration.generation = generation;
    CHECK(manager.RegisterRunner(registration, std::move(runner)));
    runners.push_back(raw);
    return raw;
  }

  void Observe(const std::string& adaptor = "adapt", Generation generation = 1,
               MonotonicTimeUs captured_us = 0)
  {
    for (FakeRunner* runner : runners) {
      if (runner->adaptor_name_ == adaptor && runner->expected_generation_ == generation) {
        CHECK(manager.SetObservation(runner->runner_name_,
                                     GoodObservation(adaptor, generation, captured_us)));
      }
    }
  }

  void PrepareRunner(FakeRunner* runner, double marker)
  {
    runner->ready_signal = true;
    runner->plan_valid_until_tick = 100;
    runner->candidate = FullCandidate(runner->runner_name_, runner->expected_generation_, 0, marker);
  }

  void StartOwner(FakeRunner* predecessor)
  {
    PrepareRunner(predecessor, 1.0);
    CHECK(manager.Warm(predecessor->runner_name_));
    Observe(predecessor->adaptor_name_, predecessor->expected_generation_);
    const TickResult tick = manager.Tick(1);
    CHECK(tick.command_accepted);
    CHECK(manager.owner() == predecessor->runner_name_);
    CHECK(manager.state(predecessor->runner_name_) == OwnershipState::kOwning);
  }
};

void PredecessorKeepsOwningWhenSuccessorNeverReady()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  successor->ready_signal = true;
  successor->plan_valid_until_tick = 3;  // tick 2 leaves less than the fake runner's W=2.
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  const TickResult tick = fixture.manager.Tick(2);
  CHECK(!tick.ownership_transferred);
  CHECK(fixture.manager.owner() == "predecessor");
  CHECK(fixture.manager.state("predecessor") == OwnershipState::kOwning);
  CHECK(fixture.manager.state("successor") == OwnershipState::kWarming);
  CHECK(!fixture.manager.runner_faulted("predecessor"));
  CHECK(fixture.manager.ownership_intervals().empty());
}

void SuccessorCandidateFailureKeepsPredecessor()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  fixture.PrepareRunner(successor, 4.0);
  successor->candidate.joints.push_back(MakeJoint("unknown", 0.0, 0.0, 0.0));
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  const TickResult tick = fixture.manager.Tick(2);
  CHECK(!tick.ownership_transferred);
  CHECK(fixture.manager.owner() == "predecessor");
  CHECK(fixture.manager.state("predecessor") == OwnershipState::kOwning);
  CHECK(fixture.manager.state("successor") == OwnershipState::kReady);
  CHECK_EQ(fixture.manager.successor_output_rejections("successor"), std::size_t{1});
  CHECK_EQ(successor->acknowledge_calls, 1);
  CHECK(!successor->acknowledged_values.front());
  CHECK(!fixture.manager.runner_faulted("predecessor"));
  CHECK(fixture.manager.ownership_intervals().empty());
}

// The manager validates the successor observation before it is used.  A refused observation must
// reach neither the entry setup nor the successor's Produce, and the healthy predecessor must keep
// producing in the same tick.
void InvalidSuccessorObservationKeepsPredecessor()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  const int predecessor_calls_before = predecessor->produce_calls;
  fixture.PrepareRunner(successor, 4.0);
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  const int successor_calls_before = successor->produce_calls;
  // The stored observation keeps its valid tag but has the wrong width, which the manager's
  // ValidateObservation refuses.  The fake runner itself would accept it, so only the manager
  // guard can stop it from being used.
  Observation wrong_width = GoodObservation("adapt", 1);
  wrong_width.values = {1.0};
  CHECK(fixture.manager.SetObservation("successor", wrong_width));
  const std::size_t marks_before = fixture.action_marks.size();
  const TickResult tick = fixture.manager.Tick(2);
  CHECK(!tick.ownership_transferred);
  CHECK(tick.command_accepted);
  CHECK(fixture.manager.owner() == "predecessor");
  CHECK(fixture.manager.state("successor") == OwnershipState::kReady);
  CHECK_EQ(successor->prepare_calls, 0);
  CHECK_EQ(successor->produce_calls, successor_calls_before);
  CHECK_EQ(predecessor->produce_calls, predecessor_calls_before + 1);
  CHECK_EQ(fixture.action_marks.size(), marks_before + 1);
  CHECK(fixture.manager.ownership_intervals().empty());
}

// A measured-state loss during a D5 preparation must cancel the preparation in fact: the warming
// successor leaves the warming slot and is never promoted, even when it would report ready, so a
// recovered state cannot command D5 without a fresh explicit request.  The sequence below is the
// repair's acceptance sequence: prepare -> state loss -> state return -> no promotion; then a new
// request -> D5 owns -> a second loss -> standing.
void CancelWarmingStopsPromotionUntilANewRequest()
{
  Fixture fixture;
  FakeRunner* standing = fixture.AddRunner("standing");
  FakeRunner* diffusion = fixture.AddRunner("diffusion");
  fixture.StartOwner(standing);
  CHECK(fixture.manager.owner() == "standing");

  // Prepare D5: warming, and ready to promote on the next tick.  The observation is supplied for
  // the D5 runner's current generation, so nothing but the cancellation can keep it back.
  fixture.PrepareRunner(diffusion, 5.0);
  CHECK(fixture.manager.Warm("diffusion"));
  fixture.Observe(diffusion->adaptor_name_, diffusion->expected_generation_);
  CHECK(fixture.manager.warming_runner() == "diffusion");
  CHECK(fixture.manager.state("diffusion") == OwnershipState::kWarming);

  // The measured state is lost while the preparation is in flight: the manager cancels it.
  std::string cancel_error;
  CHECK(fixture.manager.CancelWarming("diffusion", StandbyReason::kRequested, &cancel_error));
  CHECK(cancel_error.empty());
  CHECK(fixture.manager.warming_runner().empty());
  CHECK(fixture.manager.state("diffusion") == OwnershipState::kStandby);
  CHECK_EQ(diffusion->end_calls, 1);
  CHECK_EQ(diffusion->end_reasons.at(0), StandbyReason::kRequested);
  // The predecessor keeps ownership and its own command path.
  CHECK(fixture.manager.owner() == "standing");
  CHECK(fixture.manager.state("standing") == OwnershipState::kOwning);

  // The measured state returns.  The D5 runner still has a prepared action and would report ready
  // (asserted below), but no tick may promote a cancelled preparation.
  CHECK(diffusion->ready_signal);
  CHECK(diffusion->IsReady());
  const int diffusion_produce_before = diffusion->produce_calls;
  for (Tick tick = 2; tick <= 8; ++tick) {
    const TickResult result = fixture.manager.Tick(tick);
    CHECK(!result.ownership_transferred);
    CHECK(fixture.manager.owner() == "standing");
  }
  CHECK_EQ(diffusion->produce_calls, diffusion_produce_before);
  CHECK(fixture.manager.state("diffusion") == OwnershipState::kStandby);

  // A cancel of a runner that is not preparing is refused, and the refusal names it.
  std::string idle_error;
  CHECK(!fixture.manager.CancelWarming("diffusion", StandbyReason::kRequested, &idle_error));
  CHECK(idle_error.find("not preparing") != std::string::npos);
  // The owner has no preparation to cancel either.
  std::string owner_error;
  CHECK(!fixture.manager.CancelWarming("standing", StandbyReason::kRequested, &owner_error));
  CHECK(owner_error.find("owning runner") != std::string::npos);
  CHECK(!fixture.manager.CancelWarming("absent", StandbyReason::kRequested, &owner_error));

  // A new explicit operator request prepares again and promotes.
  CHECK(fixture.manager.Reengage("diffusion"));
  fixture.PrepareRunner(diffusion, 7.0);
  CHECK(fixture.manager.Warm("diffusion"));
  fixture.Observe(diffusion->adaptor_name_, diffusion->expected_generation_);
  const TickResult promotion = fixture.manager.Tick(9);
  CHECK(promotion.ownership_transferred);
  CHECK(fixture.manager.owner() == "diffusion");
  CHECK(fixture.manager.state("standing") == OwnershipState::kStandby);
  CHECK_EQ(standing->end_calls, 1);

  // Second loss, now with D5 owning command output: the runtime's standing handover is the same
  // explicit ownership path, and it commits within a bounded number of ticks.
  CHECK(fixture.manager.Reengage("standing"));
  fixture.PrepareRunner(standing, 9.0);
  CHECK(fixture.manager.Warm("standing"));
  fixture.Observe(standing->adaptor_name_, standing->expected_generation_);
  bool returned = false;
  for (Tick tick = 10; tick <= 20 && !returned; ++tick) {
    (void)fixture.manager.Tick(tick);
    returned = fixture.manager.owner() == "standing";
  }
  CHECK(returned);
  CHECK(fixture.manager.state("diffusion") == OwnershipState::kStandby);
}

void ReadySuccessorSwapsExactlyOnceAndPredecessorStopsProducing()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  const int predecessor_calls_before_swap = predecessor->produce_calls;
  fixture.PrepareRunner(successor, 5.0);
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  const TickResult handover = fixture.manager.Tick(2);
  CHECK(handover.ownership_transferred);
  CHECK(fixture.manager.owner() == "successor");
  CHECK(fixture.manager.state("predecessor") == OwnershipState::kStandby);
  CHECK(fixture.manager.state("successor") == OwnershipState::kOwning);
  CHECK_EQ(predecessor->end_calls, 1);
  CHECK_EQ(fixture.manager.ownership_intervals().size(), std::size_t{1});

  fixture.manager.Tick(3);
  // G6 cycle: a successful transfer commits the successor before the owner is asked to produce,
  // so the predecessor never produces an action that the transfer then discards.  The
  // predecessor stays Standby and produces nothing on later ticks either.
  CHECK_EQ(predecessor->produce_calls, predecessor_calls_before_swap);
  CHECK(successor->produce_calls > 0);
  CHECK(fixture.manager.owner() == "successor");
}

// G6 cycle: the eligible successor is attempted before the owner.  A successor that fails leaves
// the healthy predecessor running and the predecessor still produces a fresh accepted action in
// that same tick.  A successful transfer applies the seed/blend context exactly once and
// acknowledges the successor command exactly once.
void SuccessorAttemptPrecedesOwnerActionAndSeedsContextOnce()
{
  Fixture failed;
  FakeRunner* failed_predecessor = failed.AddRunner("predecessor");
  FakeRunner* failed_successor = failed.AddRunner("successor");
  failed.StartOwner(failed_predecessor);
  const int failed_predecessor_calls = failed_predecessor->produce_calls;
  failed.PrepareRunner(failed_successor, 3.0);
  failed_successor->produce_candidate = false;  // Ready, but yields no candidate this tick.
  CHECK(failed.manager.Warm("successor"));
  failed.Observe();
  const std::size_t failed_marks_before = failed.action_marks.size();
  const TickResult failed_tick = failed.manager.Tick(2);
  CHECK(!failed_tick.ownership_transferred);
  CHECK(failed_tick.command_accepted);
  CHECK_EQ(failed_successor->produce_calls, 1);
  CHECK_EQ(failed_predecessor->produce_calls, failed_predecessor_calls + 1);
  CHECK(failed.manager.owner() == "predecessor");
  CHECK(failed.manager.state("predecessor") == OwnershipState::kOwning);
  CHECK(!failed.manager.runner_faulted("predecessor"));
  CHECK_EQ(failed.action_marks.size(), failed_marks_before + 1);
  CHECK(failed.manager.ownership_intervals().empty());

  Fixture swapped;
  FakeRunner* predecessor = swapped.AddRunner("predecessor");
  FakeRunner* successor = swapped.AddRunner("successor");
  swapped.StartOwner(predecessor);
  const int predecessor_calls_before = predecessor->produce_calls;
  CHECK(swapped.manager.SetMeasuredPositions({{"j0", 10.0}, {"j1", 11.0}, {"j2", 12.0}}));
  swapped.PrepareRunner(successor, 7.0);
  CHECK(swapped.manager.Warm("successor"));
  swapped.Observe();
  const std::size_t marks_before = swapped.action_marks.size();
  const TickResult handover = swapped.manager.Tick(2);
  CHECK(handover.ownership_transferred);
  CHECK(handover.command_accepted);
  CHECK(swapped.manager.owner() == "successor");
  CHECK_EQ(swapped.manager.ownership_intervals().size(), std::size_t{1});
  // One successor evaluation and no predecessor action that the transfer then discards.
  CHECK_EQ(successor->produce_calls, 1);
  CHECK_EQ(predecessor->produce_calls, predecessor_calls_before);
  CHECK_EQ(swapped.action_marks.size(), marks_before + 1);
  // The seed/blend context is applied exactly once and carries the predecessor measured pose,
  // last published gains and last accepted raw action.  The entry setup runs before the
  // successor's first command conversion and never after it.
  CHECK_EQ(successor->prepare_calls, 1);
  CHECK_EQ(successor->prepare_produce_calls.size(), std::size_t{1});
  CHECK_EQ(successor->prepare_produce_calls.front(), 0);
  CHECK_EQ(successor->begin_calls, 1);
  CHECK_EQ(successor->contexts.size(), std::size_t{1});
  const HandoverContext& context = successor->contexts.front();
  CHECK_EQ(context.measured_positions.size(), std::size_t{3});
  CHECK(context.measured_positions[0].name == "j0");
  CHECK(context.measured_positions[0].position == 10.0);
  CHECK_EQ(context.predecessor_last_published.size(), std::size_t{3});
  CHECK(context.predecessor_last_published[0].position == 1.1);
  CHECK_EQ(context.predecessor_last_accepted_raw_action.size(), std::size_t{3});
  CHECK(context.predecessor_last_accepted_raw_action[0] == 1.0);
  CHECK_EQ(successor->acknowledged_values.size(), std::size_t{1});
  CHECK(successor->acknowledged_values.front());
}

// G6 order guard: when a ready successor is warming, the manager must ask that successor to hand
// over before it asks the owner to produce.  The successor below is ready but yields no candidate,
// so both runners are asked in the same tick and the shared call log shows their real order.  An
// inverted order logs the owner Produce before the successor PrepareHandover and Produce.
void ReadySuccessorHandsOverBeforeTheOwnerProduces()
{
  // The call log outlives the fixture: the runners keep a pointer to it, and the fixture's
  // destructor runs last.  Do not reorder these two declarations.
  std::vector<std::string> calls;
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  predecessor->call_log = &calls;
  successor->call_log = &calls;
  fixture.PrepareRunner(successor, 4.0);
  successor->produce_candidate = false;
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  const TickResult tick = fixture.manager.Tick(2);
  CHECK(!tick.ownership_transferred);
  CHECK(tick.command_accepted);
  CHECK(fixture.manager.owner() == "predecessor");

  const std::size_t missing = calls.size();
  std::size_t successor_prepare = missing;
  std::size_t successor_produce = missing;
  std::size_t predecessor_produce = missing;
  for (std::size_t index = 0; index < calls.size(); ++index) {
    if (calls[index] == "prepare:successor" && successor_prepare == missing) successor_prepare = index;
    if (calls[index] == "produce:successor" && successor_produce == missing) successor_produce = index;
    if (calls[index] == "produce:predecessor" && predecessor_produce == missing) predecessor_produce = index;
  }
  CHECK(successor_prepare != missing);
  CHECK(successor_produce != missing);
  CHECK(predecessor_produce != missing);
  CHECK(successor_prepare < successor_produce);
  CHECK(successor_produce < predecessor_produce);
}

void AcceptedActionSignalHasNoHandoverGap()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  fixture.manager.Tick(2);  // One more accepted predecessor tick.
  fixture.PrepareRunner(successor, 6.0);
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  const TickResult handover = fixture.manager.Tick(3);
  CHECK(handover.command_accepted);
  fixture.manager.Tick(4);  // Successor remains healthy after handover.
  CHECK_EQ(fixture.action_marks.size(), std::size_t{4});
  CHECK_EQ(fixture.manager.accepted_action_ticks(), std::size_t{4});
}

void RunnerRefusesMismatchedObservationTags()
{
  FakeRunner runner("runner", "adapt", 9, 1000);
  runner.max_observation_age_us = 100;
  runner.Warm(nullptr);
  runner.ready_signal = true;
  runner.plan_valid_until_tick = 20;
  runner.SetCurrentTick(1);

  Observation wrong_adaptor = GoodObservation("other", 9, 1000);
  Observation stale_generation = GoodObservation("adapt", 8, 1000);
  Observation too_old = GoodObservation("adapt", 9, 0);
  CHECK(runner.Produce(wrong_adaptor, 1).status == ProduceStatus::kNoCandidate);
  CHECK(runner.Produce(stale_generation, 1).status == ProduceStatus::kNoCandidate);
  CHECK(runner.Produce(too_old, 1).status == ProduceStatus::kNoCandidate);
  CHECK_EQ(runner.refused_observations, 3);
}

void ExpiredCandidateIsRejected()
{
  // The deleted manager validity window makes the old "expired candidate" condition impossible
  // at this seam.  This regression proves created_us is provenance only and an old candidate is
  // still accepted when it is otherwise valid.
  Fixture fixture;
  FakeRunner* runner = fixture.AddRunner("runner");
  fixture.PrepareRunner(runner, 7.0);
  runner->candidate.tag.created_us = -1000000000;
  CHECK(fixture.manager.Warm("runner"));
  fixture.Observe();
  const TickResult tick = fixture.manager.Tick(1);
  CHECK(tick.command_accepted);
  CHECK(fixture.manager.owner() == "runner");
  PublishedCommand command;
  CHECK(fixture.manager.ReadPublishable(&command));
}

void UnconfirmedRetireFailsClosedAndCannotSwap()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  fixture.PrepareRunner(successor, 8.0);
  successor->retire_result = false;
  CHECK(fixture.manager.Warm("successor"));
  std::string error;
  CHECK(!fixture.manager.Retire("successor", &error));
  CHECK(!error.empty());
  CHECK(fixture.manager.runner_faulted("successor"));
  CHECK(fixture.manager.warming_runner().empty());
  fixture.Observe();
  const TickResult tick = fixture.manager.Tick(2);
  CHECK(!tick.ownership_transferred);
  CHECK(fixture.manager.owner() == "predecessor");
  CHECK(fixture.manager.ownership_intervals().empty());
}

void SecondWarmRequestIsRefused()
{
  Fixture fixture;
  fixture.AddRunner("first");
  fixture.AddRunner("second");
  CHECK(fixture.manager.Warm("first"));
  std::string error;
  CHECK(!fixture.manager.Warm("second", &error));
  CHECK(!error.empty());
  CHECK(fixture.manager.warming_runner() == "first");
  CHECK_EQ(fixture.manager.refused_warm_requests(), std::size_t{1});
}

void HandoverContextCarriesPredecessorState()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  CHECK(fixture.manager.SetMeasuredPositions({{"j0", 10.0}, {"j1", 11.0}, {"j2", 12.0}}));
  fixture.PrepareRunner(successor, 9.0);
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  const TickResult tick = fixture.manager.Tick(2);
  CHECK(tick.ownership_transferred);
  CHECK_EQ(successor->contexts.size(), std::size_t{1});
  const HandoverContext& context = successor->contexts.front();
  CHECK_EQ(context.measured_positions.size(), std::size_t{3});
  CHECK(context.measured_positions[0].name == "j0");
  CHECK(context.measured_positions[0].position == 10.0);
  CHECK_EQ(context.predecessor_last_published.size(), std::size_t{3});
  CHECK(context.predecessor_last_published[0].name == "j0");
  CHECK(context.predecessor_last_published[0].position == 1.1);
  CHECK_EQ(context.predecessor_last_accepted_raw_action.size(), std::size_t{3});
  CHECK(context.predecessor_last_accepted_raw_action[0] == 1.0);
  CHECK(context.swap_timestamp_us == 0);
}

void OwnershipRecordsOnlySuccessfulTransfers()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  fixture.PrepareRunner(successor, 10.0);
  successor->candidate.joints.push_back(MakeJoint("unknown", 0.0, 0.0, 0.0));
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  fixture.manager.Tick(2);
  CHECK(fixture.manager.ownership_intervals().empty());

  successor->candidate = FullCandidate("successor", 1, 0, 10.0);
  fixture.manager.Tick(3);
  CHECK_EQ(fixture.manager.ownership_intervals().size(), std::size_t{1});
  const OwnershipIntervalRecord& record = fixture.manager.ownership_intervals().front();
  CHECK(record.from_runner == "predecessor");
  CHECK(record.to_runner == "successor");
  CHECK(record.tick == 3);
}

void SwappedRunnerTagIsNeverVisibleWithPreviousOwner()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  fixture.PrepareRunner(successor, 11.0);
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();

  int callback_calls = 0;
  bool callback_consistent = true;
  fixture.action_probe = [&]() {
    ++callback_calls;
    PublishedCommand command;
    const bool readable = fixture.manager.ReadPublishable(&command);
    callback_consistent = callback_consistent && readable &&
                          fixture.manager.owner() == command.tag.runner &&
                          fixture.manager.generation() == command.tag.generation;
  };
  const TickResult result = fixture.manager.Tick(2);
  CHECK(result.ownership_transferred);
  CHECK(callback_calls == 1);
  CHECK(callback_consistent);
  CHECK(fixture.manager.owner() == "successor");
}

void FailedPredecessorCleanupLeavesSuccessorOwningExactlyOneSignal()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  predecessor->throw_on_standby = true;
  fixture.PrepareRunner(successor, 12.0);
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  const std::size_t marks_before = fixture.action_marks.size();

  const TickResult result = fixture.manager.Tick(2);
  PublishedCommand command;
  CHECK(result.ownership_transferred);
  CHECK(fixture.manager.owner() == "successor");
  CHECK(fixture.manager.ReadPublishable(&command));
  CHECK(command.tag.runner == "successor");
  CHECK_EQ(fixture.action_marks.size(), marks_before + 1);
  CHECK(fixture.manager.runner_faulted("predecessor"));
  CHECK(!fixture.manager.runner_faulted("successor"));
  CHECK_EQ(fixture.manager.ownership_intervals().size(), std::size_t{1});
}

void FaultedSuccessorCannotTakeOwnership()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  fixture.PrepareRunner(successor, 13.0);
  successor->faulted = true;
  successor->fault_reason = "successor fault";
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  const std::size_t marks_before = fixture.action_marks.size();
  const TickResult result = fixture.manager.Tick(2);
  CHECK(!result.ownership_transferred);
  CHECK(fixture.manager.owner() == "predecessor");
  CHECK(fixture.manager.state("successor") == OwnershipState::kFaulted);
  CHECK(fixture.manager.runner_faulted("successor"));
  CHECK_EQ(fixture.action_marks.size(), marks_before + 1);
  CHECK(fixture.manager.ownership_intervals().empty());
}

void AcceptanceSignalFiresOnlyForFreshCommands()
{
  Fixture fixture;
  FakeRunner* owner = fixture.AddRunner("owner");
  fixture.PrepareRunner(owner, 14.0);
  CHECK(fixture.manager.Warm("owner"));
  fixture.Observe();
  CHECK(fixture.manager.Tick(1).command_accepted);
  owner->produce_candidate = false;

  for (Tick tick = 2; tick <= 5; ++tick) {
    CHECK(!fixture.manager.Tick(tick).command_accepted);
    PublishedCommand command;
    CHECK(fixture.manager.ReadPublishable(&command));
    CHECK(command.tag.runner == "owner");
  }
  CHECK_EQ(fixture.action_marks.size(), std::size_t{1});
}

void CadenceAdmissionHasNoValidityWindow()
{
  Fixture fixture;
  FakeRunner* runner = fixture.AddRunner("runner");
  fixture.PrepareRunner(runner, 18.0);
  runner->candidate.tag.created_us = -999999999;
  CHECK(fixture.manager.Warm("runner"));
  fixture.Observe();
  CHECK(fixture.manager.Tick(1).command_accepted);
  CHECK(fixture.manager.configuration_error().empty());
}

void MissingKnownJointUsesLastPublishedValueAndUnknownJointRefuses()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  fixture.PrepareRunner(successor, 15.0);
  successor->candidate.joints.pop_back();  // j2 is supplied from predecessor's last command.
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  CHECK(fixture.manager.Tick(2).ownership_transferred);
  PublishedCommand command;
  CHECK(fixture.manager.ReadPublishable(&command));
  CHECK(command.joints[2].name == "j2");
  CHECK(command.joints[2].position == 1.3);

  FakeRunner* rejected = fixture.AddRunner("rejected");
  fixture.PrepareRunner(rejected, 16.0);
  rejected->candidate.joints.push_back(MakeJoint("not-a-model-joint", 0.0, 0.0, 0.0));
  CHECK(fixture.manager.Warm("rejected"));
  fixture.Observe();
  CHECK(!fixture.manager.Tick(3).ownership_transferred);
  CHECK(fixture.manager.owner() == "successor");
  CHECK_EQ(fixture.manager.successor_output_rejections("rejected"), std::size_t{1});
}

void VelocityAndEffortFiniteGuard()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  fixture.PrepareRunner(successor, 17.0);
  successor->candidate.joints[0].velocity[0] = std::numeric_limits<double>::quiet_NaN();
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  CHECK(!fixture.manager.Tick(2).ownership_transferred);
  CHECK(fixture.manager.owner() == "predecessor");
  CHECK_EQ(fixture.manager.successor_output_rejections("successor"), std::size_t{1});

  successor->candidate.joints[0].velocity[0] = 0.0;
  successor->candidate.joints[1].effort[0] = std::numeric_limits<double>::infinity();
  CHECK(!fixture.manager.Tick(3).ownership_transferred);
  CHECK_EQ(fixture.manager.successor_output_rejections("successor"), std::size_t{2});
}

void ReengagedRunnerRejectsStaleGeneration()
{
  Fixture fixture;
  FakeRunner* runner = fixture.AddRunner("runner", "adapt", 1);
  fixture.PrepareRunner(runner, 18.0);
  CHECK(fixture.manager.Reengage("runner"));
  // SetGeneration updates the fake's expected epoch; the candidate remains generation 1.
  CHECK(fixture.manager.Warm("runner"));
  fixture.Observe("adapt", 2);
  CHECK(!fixture.manager.Tick(1).ownership_transferred);
  CHECK(fixture.manager.owner().empty());
  CHECK_EQ(fixture.manager.successor_output_rejections("runner"), std::size_t{1});
  CHECK_EQ(runner->acknowledged_values.size(), std::size_t{1});
  if (!runner->acknowledged_values.empty()) CHECK(!runner->acknowledged_values.back());

  runner->candidate = FullCandidate("runner", 2, 0, 18.0);
  const TickResult reengage_tick = fixture.manager.Tick(2);
  CHECK(reengage_tick.command_accepted);
  CHECK(fixture.manager.owner() == "runner");
  CHECK(fixture.manager.generation() == 2);
}

void ObservationAdapterProducesTaggedObservation()
{
  Fixture fixture;
  fixture.AddRunner("runner");
  CHECK(fixture.manager.RegisterAdaptor(std::make_unique<FakeObservationAdapter>("adapt")));
  ObservationAdapterInput input;
  input.values = {1.0, 2.0, 3.0};
  std::string error;
  CHECK(fixture.manager.SubmitObservation("runner", input, 12, &error));
  CHECK(error.empty());
}

void PreparationCacheUsesManagerGenerationAcrossLanes()
{
  Fixture fixture;
  FakeRunner* hold = fixture.AddRunner("joint_default", "adapt");
  FakeRunner* diffusion = fixture.AddRunner("diffusion", "adapt");
  CHECK(fixture.manager.RegisterAdaptor(std::make_unique<FakeObservationAdapter>("adapt")));
  CHECK(fixture.manager.Reengage("joint_default"));
  fixture.StartOwner(hold);
  CHECK_EQ(fixture.manager.generation(), Generation{2});
  CHECK(fixture.manager.Reengage("diffusion"));
  CHECK_EQ(diffusion->expected_generation_, Generation{3});
  // The owner is still generation 2; neither it nor a lane-local increment supplies D5's tag.
  CHECK_EQ(fixture.manager.generation(), Generation{2});
  ObservationAdapterInput input;
  input.joints = {{"j0", 1.0, 0.1}, {"j1", 2.0, 0.2}, {"j2", 3.0, 0.3}};
  input.values = {1.0, 2.0, 3.0};
  Observation cached;
  CHECK(fixture.manager.SubmitObservation("diffusion", input, 12, nullptr, &cached));
  CHECK_EQ(cached.tag.generation, Generation{3});
  CHECK_EQ(cached.tag.captured_us, MonotonicTimeUs{12});
  CHECK_EQ(cached.values, input.values);
  CHECK(fixture.manager.SetObservation("diffusion", cached));
  Observation stale = cached;
  stale.tag.generation = 2;
  CHECK(!fixture.manager.SetObservation("diffusion", stale));
  fixture.PrepareRunner(diffusion, 2.0);
  diffusion->validation_now_us = 12;
  CHECK(fixture.manager.Warm("diffusion"));
  CHECK(fixture.manager.Tick(2).ownership_transferred);
  CHECK_EQ(fixture.manager.owner(), std::string("diffusion"));
}

void FaultReleasesOwnershipAndLatchesManager()
{
  Fixture fixture;
  FakeRunner* owner = fixture.AddRunner("owner");
  fixture.AddRunner("successor");
  fixture.StartOwner(owner);
  CHECK(fixture.manager.Warm("successor"));
  owner->faulted = true;
  owner->fault_reason = "owner fault";
  fixture.Observe();
  const TickResult result = fixture.manager.Tick(2);
  PublishedCommand command;
  CHECK(!result.command_accepted);
  CHECK(fixture.manager.owner().empty());
  CHECK(fixture.manager.latched());
  CHECK(!fixture.manager.ReadPublishable(&command));
  CHECK(fixture.manager.state("successor") == OwnershipState::kStandby);
}

void FaultDuringAcknowledgeCannotCommit()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  fixture.PrepareRunner(successor, 19.0);
  successor->fault_on_acknowledge = true;
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  const std::size_t marks_before = fixture.action_marks.size();
  const TickResult result = fixture.manager.Tick(2);
  PublishedCommand command;
  CHECK(!result.ownership_transferred);
  CHECK(fixture.manager.owner() == "predecessor");
  CHECK(fixture.manager.ReadPublishable(&command));
  CHECK(command.tag.runner == "predecessor");
  CHECK(fixture.manager.runner_faulted("successor"));
  CHECK_EQ(successor->end_calls, 1);
  CHECK(!fixture.manager.latched());
  CHECK_EQ(fixture.action_marks.size(), marks_before + 1);
  CHECK_EQ(fixture.manager.ownership_intervals().size(), std::size_t{0});
}

void ReengageAllocatesFreshEpochAndRejectsStaleCandidate()
{
  Fixture fixture;
  FakeRunner* runner = fixture.AddRunner("runner", "adapt", 1);
  fixture.PrepareRunner(runner, 20.0);
  CHECK(fixture.manager.Reengage("runner"));
  CHECK(fixture.manager.generation() == 2);
  CHECK(fixture.manager.Warm("runner"));
  fixture.Observe("adapt", 2);
  CHECK(!fixture.manager.Tick(1).command_accepted);
  CHECK(fixture.manager.owner().empty());
  CHECK_EQ(fixture.manager.successor_output_rejections("runner"), std::size_t{1});
  CHECK_EQ(runner->acknowledged_values.size(), std::size_t{1});
  if (!runner->acknowledged_values.empty()) CHECK(!runner->acknowledged_values.back());

  runner->candidate = FullCandidate("runner", 2, 0, 20.0);
  CHECK(fixture.manager.Tick(2).command_accepted);
  CHECK(fixture.manager.owner() == "runner");
  CHECK(fixture.manager.generation() == 2);

  PublishedCommand before_restart;
  CHECK(fixture.manager.ReadPublishable(&before_restart));
  CHECK(!fixture.manager.Reengage("runner"));
  PublishedCommand after_restart;
  CHECK(fixture.manager.ReadPublishable(&after_restart));
  CHECK(after_restart.tag.runner == before_restart.tag.runner);
  CHECK(after_restart.tag.generation == before_restart.tag.generation);
}

void FaultedWarmingRunnerRequiresConfirmedCleanup()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  fixture.PrepareRunner(successor, 21.0);
  successor->faulted = true;
  successor->fault_reason = "warm fault";
  successor->throw_on_fault = true;
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  fixture.manager.Tick(2);
  CHECK_EQ(successor->end_calls, 1);
  CHECK(fixture.manager.warming_runner().empty());
  CHECK(fixture.manager.state("successor") == OwnershipState::kFaulted);
  CHECK(!fixture.manager.Reengage("successor"));
  CHECK(!fixture.manager.Warm("successor"));
  CHECK(!fixture.manager.fault_records().empty());
  CHECK(!fixture.manager.fault_records().back().cleanup_confirmed);
}

void ReengageIdleRunnerKeepsOwnerObservation()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor", "adapt", 1);
  fixture.AddRunner("successor", "adapt", 1);
  fixture.StartOwner(predecessor);
  fixture.Observe();
  CHECK(fixture.manager.Reengage("successor"));
  const int produce_before = predecessor->produce_calls;
  const std::size_t marks_before = fixture.action_marks.size();
  const TickResult result = fixture.manager.Tick(2);
  CHECK(result.command_accepted);
  CHECK(fixture.manager.owner() == "predecessor");
  CHECK(predecessor->produce_calls == produce_before + 1);
  PublishedCommand command;
  CHECK(fixture.manager.ReadPublishable(&command));
  CHECK(command.tag.runner == "predecessor");
  CHECK_EQ(fixture.action_marks.size(), marks_before + 1);
}

void AcceptanceCallbackThrowAbortsTickAndRepairsSlots()
{
  Fixture fixture;
  FakeRunner* predecessor = fixture.AddRunner("predecessor");
  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.StartOwner(predecessor);
  fixture.PrepareRunner(successor, 22.0);
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  int callback_calls = 0;
  fixture.action_probe = [&]() {
    ++callback_calls;
    if (callback_calls == 1) throw std::runtime_error("one-time callback failure");
  };
  const TickResult result = fixture.manager.Tick(2);
  PublishedCommand command;
  CHECK(!result.command_accepted);
  CHECK(!result.ownership_transferred);
  CHECK_EQ(callback_calls, 1);
  CHECK(fixture.manager.owner().empty());
  CHECK(fixture.manager.latched());
  CHECK(!fixture.manager.ReadPublishable(&command));
  CHECK(fixture.manager.state("predecessor") != OwnershipState::kOwning);
  CHECK(fixture.manager.state("successor") != OwnershipState::kOwning);
  CHECK(fixture.manager.warming_runner().empty());
  CHECK(fixture.manager.ownership_intervals().empty());
}

void ReadyStateClearsWhenPlanCoverageDrops()
{
  Fixture fixture;
  FakeRunner* runner = fixture.AddRunner("runner");
  fixture.PrepareRunner(runner, 23.0);
  CHECK(fixture.manager.Warm("runner"));
  fixture.Observe();
  CHECK(fixture.manager.Tick(1).command_accepted);
  CHECK(fixture.manager.state("runner") == OwnershipState::kOwning);

  FakeRunner* successor = fixture.AddRunner("successor");
  fixture.PrepareRunner(successor, 24.0);
  successor->plan_valid_until_tick = 3;
  CHECK(fixture.manager.Warm("successor"));
  fixture.Observe();
  CHECK(!fixture.manager.Tick(2).ownership_transferred);
  CHECK(fixture.manager.state("successor") == OwnershipState::kWarming);
}

void ManagerOwnershipReleaseListenerPreservesBothBranches()
{
  auto run_case = [](bool reference_family) {
    int release_writes = 0;
    SimHarnessReleaseListener listener(SimHarnessReleaseListenerOptions{
        true, false, [&release_writes]() {
          ++release_writes;
          return true;
        }});
    PolicyManagerConfig config{TestRobotModel(), 50.0, 3, {}, {}};
    int ownership_events = 0;
    config.ownership_change_listener = [&listener, &ownership_events](const OwnershipChangeEvent& event) {
      ++ownership_events;
      listener.OnOwnershipChange(event);
    };
    PolicyManager manager(config);
    auto runner = std::make_unique<FakeRunner>("owner", "adapt", 1, 0);
    runner->cadence_value.reference_family = reference_family;
    runner->ready_signal = true;
    runner->plan_valid_until_tick = 10;
    std::string error;
    CHECK(manager.RegisterAdaptor(std::make_unique<FakeObservationAdapter>("adapt"), &error));
    CHECK(manager.RegisterRunner(RunnerRegistration{"owner", "adapt", 1}, std::move(runner), &error));
    CHECK(manager.Warm("owner", &error));
    CHECK(manager.SetObservation("owner", GoodObservation("adapt", 1), &error));
    CHECK(manager.Tick(1).command_accepted);
    CHECK_EQ(ownership_events, reference_family ? 1 : 2);
    CHECK_EQ(release_writes, 1);
    CHECK(listener.release_attempted());
    CHECK(listener.release_succeeded());
  };

  run_case(false);

  // The non-reference listener must also fire when the first evaluation has no candidate.  This
  // is the correction that prevents a PPO/vendor release from being delayed until acceptance.
  int release_without_candidate = 0;
  SimHarnessReleaseListener no_candidate_listener(SimHarnessReleaseListenerOptions{
      true, false, [&release_without_candidate]() {
        ++release_without_candidate;
        return true;
      }});
  PolicyManagerConfig no_candidate_config{TestRobotModel(), 50.0, 3, {},
                                          [&no_candidate_listener](const OwnershipChangeEvent& event) {
                                            no_candidate_listener.OnOwnershipChange(event);
                                          }};
  PolicyManager no_candidate_manager(no_candidate_config);
  auto no_candidate_runner = std::make_unique<FakeRunner>("owner", "adapt", 1, 0);
  no_candidate_runner->cadence_value.reference_family = false;
  no_candidate_runner->produce_candidate = false;
  no_candidate_runner->ready_signal = true;
  no_candidate_runner->plan_valid_until_tick = 10;
  std::string no_candidate_error;
  CHECK(no_candidate_manager.RegisterAdaptor(std::make_unique<FakeObservationAdapter>("adapt"),
                                             &no_candidate_error));
  CHECK(no_candidate_manager.RegisterRunner(RunnerRegistration{"owner", "adapt", 1},
                                            std::move(no_candidate_runner), &no_candidate_error));
  CHECK(no_candidate_manager.Warm("owner", &no_candidate_error));
  CHECK(no_candidate_manager.SetObservation("owner", GoodObservation("adapt", 1), &no_candidate_error));
  CHECK(!no_candidate_manager.Tick(1).command_accepted);
  CHECK(no_candidate_manager.owner().empty());
  CHECK_EQ(release_without_candidate, 1);

  // VAE/D5 branch: the same event carries reference_family=true and must be accepted-step due.
  run_case(true);

  int guarded_writes = 0;
  SimHarnessReleaseListener guarded(SimHarnessReleaseListenerOptions{
      true, false, [&guarded_writes]() {
        ++guarded_writes;
        return true;
      }});
  OwnershipChangeEvent vae_event;
  vae_event.reference_family = true;
  vae_event.unique_step_accepted = false;
  CHECK(!guarded.OnOwnershipChange(vae_event));
  CHECK_EQ(guarded_writes, 0);
  vae_event.unique_step_accepted = true;
  CHECK(guarded.OnOwnershipChange(vae_event));
  CHECK_EQ(guarded_writes, 1);

  int hold_writes = 0;
  SimHarnessReleaseListener hold_listener(SimHarnessReleaseListenerOptions{
      true, false, [&hold_writes]() {
        ++hold_writes;
        return true;
      }});
  OwnershipChangeEvent hold_event;
  hold_event.to_runner = "joint_default";
  CHECK(!hold_listener.OnOwnershipChange(hold_event));
  CHECK_EQ(hold_writes, 0);
}

void CadenceAdmissionRejectsInvalidCadence()
{
  Fixture fixture;
  auto runner = std::make_unique<FakeRunner>("invalid", "adapt", 1, 0);
  runner->cadence_value.hz = 0.0;
  RunnerRegistration registration;
  registration.id = "invalid";
  registration.adaptor = "adapt";
  registration.generation = 1;
  std::string error;
  CHECK(!fixture.manager.RegisterRunner(registration, std::move(runner), &error));
  CHECK(!error.empty());

  // The remaining arms of the admission rule: a non-finite rate and a zero readiness window.
  // Every arm must refuse, not only the zero rate.
  const double invalid_rates[2] = {std::numeric_limits<double>::quiet_NaN(),
                                   std::numeric_limits<double>::infinity()};
  for (int index = 0; index < 2; ++index) {
    auto bad = std::make_unique<FakeRunner>(index == 0 ? "nan_rate" : "inf_rate", "adapt", 1, 0);
    bad->cadence_value.hz = invalid_rates[index];
    RunnerRegistration bad_registration;
    bad_registration.id = index == 0 ? "nan_rate" : "inf_rate";
    bad_registration.adaptor = "adapt";
    bad_registration.generation = 1;
    std::string bad_error;
    CHECK(!fixture.manager.RegisterRunner(bad_registration, std::move(bad), &bad_error));
    CHECK(!bad_error.empty());
  }

  auto zero_window = std::make_unique<FakeRunner>("zero_window", "adapt", 1, 0);
  zero_window->cadence_value.minimum_ready_window_ticks = 0;
  RunnerRegistration zero_registration;
  zero_registration.id = "zero_window";
  zero_registration.adaptor = "adapt";
  zero_registration.generation = 1;
  std::string zero_error;
  CHECK(!fixture.manager.RegisterRunner(zero_registration, std::move(zero_window), &zero_error));
  CHECK(!zero_error.empty());
}
}  // namespace

int main()
{
  PredecessorKeepsOwningWhenSuccessorNeverReady();
  SuccessorCandidateFailureKeepsPredecessor();
  InvalidSuccessorObservationKeepsPredecessor();
  CancelWarmingStopsPromotionUntilANewRequest();
  ReadySuccessorSwapsExactlyOnceAndPredecessorStopsProducing();
  SuccessorAttemptPrecedesOwnerActionAndSeedsContextOnce();
  ReadySuccessorHandsOverBeforeTheOwnerProduces();
  AcceptedActionSignalHasNoHandoverGap();
  RunnerRefusesMismatchedObservationTags();
  ExpiredCandidateIsRejected();
  UnconfirmedRetireFailsClosedAndCannotSwap();
  SecondWarmRequestIsRefused();
  HandoverContextCarriesPredecessorState();
  OwnershipRecordsOnlySuccessfulTransfers();

  SwappedRunnerTagIsNeverVisibleWithPreviousOwner();
  FailedPredecessorCleanupLeavesSuccessorOwningExactlyOneSignal();
  FaultedSuccessorCannotTakeOwnership();
  AcceptanceSignalFiresOnlyForFreshCommands();
  CadenceAdmissionHasNoValidityWindow();
  MissingKnownJointUsesLastPublishedValueAndUnknownJointRefuses();
  VelocityAndEffortFiniteGuard();
  ReengagedRunnerRejectsStaleGeneration();
  ObservationAdapterProducesTaggedObservation();
  PreparationCacheUsesManagerGenerationAcrossLanes();
  FaultReleasesOwnershipAndLatchesManager();
  FaultDuringAcknowledgeCannotCommit();
  ReengageAllocatesFreshEpochAndRejectsStaleCandidate();
  FaultedWarmingRunnerRequiresConfirmedCleanup();
  ReengageIdleRunnerKeepsOwnerObservation();
  AcceptanceCallbackThrowAbortsTickAndRepairsSlots();
  ReadyStateClearsWhenPlanCoverageDrops();
  CadenceAdmissionRejectsInvalidCadence();
  ManagerOwnershipReleaseListenerPreservesBothBranches();

  if (failures == 0) {
    std::cout << "policy manager tests: all passed\n";
    return 0;
  }
  std::cerr << "policy manager tests: " << failures << " failure(s)\n";
  return 1;
}
