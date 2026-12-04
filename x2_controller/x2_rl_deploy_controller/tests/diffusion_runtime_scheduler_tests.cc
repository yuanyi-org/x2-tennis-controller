// D5 runtime lifecycle and scheduler cases: bootstrap receipts, warmup/activate, current-tick
// decoding, latest-request-wins scheduling, reset/switch semantics and executor failures.
//
// The harness (tests/diffusion_runtime_harness.h) owns the stub packer, the fake executor, the
// owner harness and the spawned-worker helpers.  tests/diffusion_runtime_tests_main.cc owns the
// one main() and runs every case of this suite.

#include "diffusion_runtime_harness.h"

void BootstrapReceiptRules()
{
  Harness harness;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::LOADING);
  const DiffusionStepResult before = harness.runtime.Step(MakeState(9.0f), MakeConditioning(1.0f),
                                                         MakeObservation(1, 10, 0));
  CHECK_STATUS(before.status, DiffusionStatus::BOOTSTRAP_REQUIRED);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{0});

  CHECK(harness.runtime.BeginBootstrap(&error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::BOOTSTRAPPING);
  CommandReceipt rejected = MakeBootstrapReceipt(1, harness.clock.micros, 1.0f, 0.5f);
  rejected.accepted = false;
  CHECK(!harness.runtime.AcceptBootstrapPair(rejected, &error));
  CHECK_EQ(harness.runtime.history_size(), 0);
  CHECK(!error.empty());
  CommandReceipt wrong_trial = MakeBootstrapReceipt(1, harness.clock.micros, 1.0f, 0.5f);
  wrong_trial.trial_generation = kTrial + 1;
  CHECK(!harness.runtime.AcceptBootstrapPair(wrong_trial, &error));
  CHECK_EQ(harness.runtime.history_size(), 0);
  CommandReceipt wrong_frame = MakeBootstrapReceipt(1, harness.clock.micros, 1.0f, 0.5f);
  wrong_frame.source_frame = 3;
  CHECK(!harness.runtime.AcceptBootstrapPair(wrong_frame, &error));
  CHECK_EQ(harness.runtime.history_size(), 0);
  CommandReceipt stale = MakeBootstrapReceipt(1, harness.clock.micros - 900000, 1.0f, 0.5f);
  CHECK(!harness.runtime.AcceptBootstrapPair(stale, &error));
  CHECK_EQ(harness.runtime.history_size(), 0);
  CommandReceipt not_finite = MakeBootstrapReceipt(1, harness.clock.micros, 1.0f, 0.5f);
  not_finite.raw_latent[0] = std::numeric_limits<float>::quiet_NaN();
  CHECK(!harness.runtime.AcceptBootstrapPair(not_finite, &error));
  CHECK_EQ(harness.runtime.history_size(), 0);

  CHECK(harness.runtime.AcceptBootstrapPair(MakeBootstrapReceipt(1, harness.clock.micros, 1.0f, 0.5f), &error));
  CHECK_EQ(harness.runtime.history_size(), 1);
  CommandReceipt duplicate = MakeBootstrapReceipt(1, harness.clock.micros, 2.0f, 1.0f);
  CHECK(!harness.runtime.AcceptBootstrapPair(duplicate, &error));
  CHECK_EQ(harness.runtime.history_size(), 1);
  CommandReceipt wrong_segment = MakeBootstrapReceipt(2, harness.clock.micros, 2.0f, 1.0f);
  wrong_segment.segment_id = "segment-b";
  CHECK(!harness.runtime.AcceptBootstrapPair(wrong_segment, &error));
  CHECK_EQ(harness.runtime.history_size(), 1);

  for (SampleId sample_id = 2; sample_id <= 8; ++sample_id) {
    CHECK(harness.runtime.AcceptBootstrapPair(
        MakeBootstrapReceipt(sample_id, harness.clock.micros, static_cast<float>(sample_id),
                             static_cast<float>(sample_id)),
        &error));
  }
  CHECK_EQ(harness.runtime.history_size(), 8);
  CHECK(harness.runtime.history_ready());
  // The bounded history keeps the newest eight pairs.
  CHECK(harness.runtime.AcceptBootstrapPair(MakeBootstrapReceipt(9, harness.clock.micros, 9.0f, 9.0f), &error));
  CHECK_EQ(harness.runtime.history_size(), 8);
  // Bootstrap pairs are refused once the lifecycle leaves BOOTSTRAPPING.
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::READY);
  CHECK(!harness.runtime.AcceptBootstrapPair(MakeBootstrapReceipt(21, harness.clock.micros, 1.0f, 1.0f), &error));
  CHECK(harness.runtime.Shutdown(&error));
}

void WarmupActivateAndCurrentTickDecode()
{
  Harness harness;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  CHECK(harness.runtime.history_ready());

  // Warmup: decoder warm start on the newest pair, one planner request, everything discarded.
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::READY);
  CHECK_EQ(report.decoder_calls, 3);
  CHECK(report.planner_request_id > 0);
  CHECK(report.planner_plan_id > 0);
  CHECK(report.elapsed_seconds >= 0.0);
  CHECK_EQ(harness.runtime.history_size(), 8);
  CHECK_EQ(harness.runtime.pending_execution_id(), 0);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});
  CHECK_EQ(harness.decoded_latents.size(), std::size_t{3});
  CHECK_EQ(harness.executor.shutdown_calls, 0);
  // The warmup request carried the actual newest bootstrap pair content, not only its length.
  const PlannerRequest warmup_request = harness.executor.submitted[0];
  CHECK(warmup_request.clean_tokens[kPastSteps - 1][0] == 8.0f);
  for (int column = 0; column < kLatentDim; ++column) {
    CHECK(warmup_request.clean_tokens[static_cast<std::size_t>(kPastSteps - 1)]
                                     [static_cast<std::size_t>(kStateDim + column)] ==
          (MakeLatent(2.25f)[static_cast<std::size_t>(column)] - 1.0f) / 2.0f);
  }
  CHECK(warmup_request.clean_tokens[0][0] == 1.0f);
  CHECK(warmup_request.clean_tokens[kCurrentRow][0] == 50.0f);
  CHECK(warmup_request.alpha_bars[1000] == harness.config.alpha_bars[1000]);
  CHECK_EQ(warmup_request.trial_generation, kTrial);
  CHECK(warmup_request.task.contract_identity == harness.config.task.contract_identity);

  // READY never publishes: activation is explicit.
  const DiffusionStepResult not_active = harness.runtime.Step(
      MakeState(51.0f), MakeConditioning(6.0f), ProductionObservation(harness, 21, 41));
  CHECK_STATUS(not_active.status, DiffusionStatus::INVALID_INPUT);
  CHECK(not_active.detail.find("activation") != std::string::npos);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});
  // A measurement captured before warmup ended cannot become the first production observation.
  const DiffusionStepResult before_warmup = harness.runtime.Step(
      MakeState(51.0f), MakeConditioning(6.0f),
      MakeObservation(21, 41, harness.clock.micros - 1000));
  CHECK_STATUS(before_warmup.status, DiffusionStatus::INVALID_INPUT);
  CHECK(before_warmup.detail.find("warmup") != std::string::npos);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});
  CHECK(harness.runtime.Activate(&error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::ACTIVE);
  CHECK(!harness.runtime.Activate(&error));

  // From here the test drives completion order itself.
  harness.executor.auto_complete = false;

  // First production tick: the request is submitted and no plan is ready yet.
  const Conditioning first_conditioning = MakeConditioning(6.0f);
  const ObservationIdentity first_observation = ProductionObservation(harness, 22, 41);
  harness.clock.micros += 1000;  // Assembly delay must not refresh the captured source age.
  const DiffusionStepResult waiting = harness.runtime.Step(
      MakeState(60.0f), first_conditioning, first_observation);
  CHECK_STATUS(waiting.status, DiffusionStatus::WAITING_FOR_PLAN);
  CHECK(waiting.execution_id == x2::d5::kNoExecutionId);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{2});
  const PlannerRequest request41 = harness.executor.submitted[1];
  CHECK_EQ(request41.source_tick, 41);
  CHECK_EQ(request41.source_sample_id, 22);
  CHECK_EQ(request41.source_time_us, first_observation.capture_time_us);
  CHECK(request41.source_time_us != harness.clock.micros);
  CHECK_EQ(request41.valid_from_tick, 41);
  CHECK_EQ(request41.valid_until_tick, 41 + kFutureSteps);
  CHECK(request41.clean_tokens[kCurrentRow][0] == 60.0f);
  CHECK(request41.clean_tokens[kCurrentRow][1] == 160.0f);
  CHECK(request41.conditioning[5] == first_conditioning[5]);
  // The production initial noise is the generator's first draw: warmup consumed none of it.
  RequestNoiseGenerator reference_noise(harness.config.initial_rng_state);
  TokenWindow reference_window;
  CHECK(reference_noise.FillInitialNoise(&reference_window, nullptr));
  for (int row = 0; row < kWindowRows; ++row) {
    for (int column = 0; column < kTokenDim; ++column) {
      CHECK(request41.initial_noise[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] ==
            reference_window[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)]);
    }
  }

  // Complete the plan, then take the next tick: only that tick's row is selected and decoded.
  harness.executor.Complete(request41, FakeExecutor::MakePlannerResult(request41));
  harness.clock.micros += 20000;
  const WorldState second_state = MakeState(70.0f);
  const Conditioning second_conditioning = MakeConditioning(7.0f);
  const DiffusionStepResult action = harness.runtime.Step(
      second_state, second_conditioning, ProductionObservation(harness, 23, 42));
  CHECK_STATUS(action.status, DiffusionStatus::ACTION);
  CHECK_EQ(action.control_tick, 42);
  CHECK_EQ(action.sample_id, 23);
  CHECK(action.execution_id != x2::d5::kNoExecutionId);
  CHECK_EQ(action.provenance.execution_tick, 42);
  CHECK_EQ(action.provenance.source_tick, 41);
  CHECK_EQ(action.provenance.source_sample_id, 22);
  CHECK_EQ(action.provenance.valid_until_tick, 41 + kFutureSteps);
  CHECK_EQ(action.provenance.plan_id, 2);
  CHECK(action.provenance.task.contract_identity == harness.config.task.contract_identity);
  const int selected_row = 1;
  for (int column = 0; column < kLatentDim; ++column) {
    CHECK(action.raw_latent[static_cast<std::size_t>(column)] ==
          ExpectedRawLatent(41, selected_row, column));
  }
  CHECK(harness.decoded_latents.size() == std::size_t{4});
  CHECK(harness.decoded_latents.back() == action.raw_latent);
  CHECK(harness.decoded_conditionings.back() == second_conditioning);
  for (int index = 0; index < kActionDim; ++index) {
    CHECK(action.action[static_cast<std::size_t>(index)] ==
          action.raw_latent[static_cast<std::size_t>(index)] +
              0.001f * second_conditioning[static_cast<std::size_t>(index)]);
  }
  // The action is finite 31-wide production dispatch data; the raw latent is not the command.
  const PlannerRequest request42 = harness.executor.submitted.back();
  CHECK_EQ(request42.source_tick, 42);
  CHECK(request42.clean_tokens[kPastSteps - 1][0] == 8.0f);

  // While that action awaits its receipt, no further action is decoded.
  const DiffusionStepResult awaiting = harness.runtime.Step(
      MakeState(71.0f), MakeConditioning(7.5f), ProductionObservation(harness, 24, 43));
  CHECK_STATUS(awaiting.status, DiffusionStatus::AWAITING_EXECUTION_ACK);
  CHECK(awaiting.execution_id == x2::d5::kNoExecutionId);
  CHECK(harness.decoded_latents.size() == std::size_t{4});

  // A matching successful receipt appends exactly one history row: the retained pre-action pair.
  CommandReceipt receipt;
  receipt.accepted = true;
  receipt.execution_id = action.execution_id;
  receipt.policy_generation = action.provenance.policy_generation;
  receipt.trial_generation = kTrial;
  receipt.sample_id = action.sample_id;
  receipt.control_tick = action.control_tick;
  receipt.capture_time_us = harness.clock.micros;
  receipt.source_frame = 0;
  receipt.segment_id = kSegment;
  CHECK(harness.runtime.Acknowledge(receipt, &error));
  CHECK_EQ(harness.runtime.pending_execution_id(), 0);
  CHECK_EQ(harness.runtime.history_size(), 8);

  // The next accepted plan's request must show the receipt-appended pair as its newest row.
  harness.executor.Complete(request42, FakeExecutor::MakePlannerResult(request42));
  harness.clock.micros += 20000;
  const DiffusionStepResult third = harness.runtime.Step(
      MakeState(80.0f), MakeConditioning(8.0f), ProductionObservation(harness, 25, 44));
  CHECK_STATUS(third.status, DiffusionStatus::ACTION);
  CHECK_EQ(third.provenance.source_tick, 42);
  for (int column = 0; column < kLatentDim; ++column) {
    CHECK(third.raw_latent[static_cast<std::size_t>(column)] == ExpectedRawLatent(42, 2, column));
  }
  const PlannerRequest request44 = harness.executor.submitted.back();
  CHECK_EQ(request44.source_tick, 44);
  CHECK(request44.clean_tokens[kPastSteps - 1][0] == 70.0f);
  CHECK(request44.clean_tokens[kPastSteps - 2][0] == 8.0f);
  CHECK(request44.clean_tokens[kCurrentRow][0] == 80.0f);
  CHECK(request44.source_sample_id == 25);
  // The production generator advanced, so this request carries different explicit noise.
  bool noise_differs = false;
  for (int row = 0; row < kWindowRows && !noise_differs; ++row) {
    for (int column = 0; column < kTokenDim; ++column) {
      if (request44.initial_noise[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] !=
          reference_window[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)]) {
        noise_differs = true;
        break;
      }
    }
  }
  CHECK(noise_differs);
  CommandReceipt third_receipt = receipt;
  third_receipt.execution_id = third.execution_id;
  third_receipt.sample_id = third.sample_id;
  third_receipt.control_tick = third.control_tick;
  CHECK(harness.runtime.Acknowledge(third_receipt, &error));

  CHECK(harness.runtime.Release(&error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::RELEASED);
  CHECK(harness.runtime.cleanup_confirmed());
  CHECK_EQ(harness.executor.shutdown_calls, 1);
  const DiffusionStepResult after_release = harness.runtime.Step(
      MakeState(90.0f), MakeConditioning(9.0f), ProductionObservation(harness, 26, 45));
  CHECK_STATUS(after_release.status, DiffusionStatus::RELEASED);
  CHECK(after_release.execution_id == x2::d5::kNoExecutionId);
  CHECK(harness.runtime.Shutdown(&error));
}

void ReceiptMatchAndRejectionRules()
{
  Harness harness;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));
  harness.executor.auto_complete = true;
  const DiffusionStepResult action = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), ProductionObservation(harness, 21, 41));
  CHECK_STATUS(action.status, DiffusionStatus::ACTION);

  CommandReceipt receipt;
  receipt.accepted = true;
  receipt.execution_id = action.execution_id;
  receipt.policy_generation = action.provenance.policy_generation;
  receipt.trial_generation = kTrial;
  receipt.sample_id = action.sample_id;
  receipt.control_tick = action.control_tick;
  receipt.capture_time_us = harness.clock.micros;
  receipt.source_frame = 0;
  receipt.segment_id = kSegment;

  // Stale, mismatched and duplicate receipts never append and never fault.
  CommandReceipt stale_id = receipt;
  stale_id.execution_id = action.execution_id + 5;
  CHECK(!harness.runtime.Acknowledge(stale_id, &error));
  CHECK_EQ(harness.runtime.history_size(), 8);
  CHECK(!harness.runtime.faulted());
  CHECK_EQ(harness.runtime.pending_execution_id(), action.execution_id);

  CommandReceipt wrong_generation = receipt;
  wrong_generation.policy_generation = action.provenance.policy_generation + 1;
  CHECK(!harness.runtime.Acknowledge(wrong_generation, &error));
  CHECK_EQ(harness.runtime.history_size(), 8);
  CHECK(!harness.runtime.faulted());

  CommandReceipt wrong_sample = receipt;
  wrong_sample.sample_id = action.sample_id + 3;
  CHECK(!harness.runtime.Acknowledge(wrong_sample, &error));
  CHECK_EQ(harness.runtime.history_size(), 8);
  CHECK(!harness.runtime.faulted());

  CommandReceipt wrong_trial = receipt;
  wrong_trial.trial_generation = kTrial + 1;
  CHECK(!harness.runtime.Acknowledge(wrong_trial, &error));
  CHECK_EQ(harness.runtime.history_size(), 8);
  CHECK(!harness.runtime.faulted());

  CommandReceipt wrong_tick = receipt;
  wrong_tick.control_tick = action.control_tick + 1;
  CHECK(!harness.runtime.Acknowledge(wrong_tick, &error));
  CHECK_EQ(harness.runtime.history_size(), 8);
  CHECK(!harness.runtime.faulted());
  CHECK_EQ(harness.runtime.pending_execution_id(), action.execution_id);

  // A duplicate after a matching success cannot append a second row.
  CHECK(harness.runtime.Acknowledge(receipt, &error));
  CHECK_EQ(harness.runtime.history_size(), 8);
  CHECK(!harness.runtime.Acknowledge(receipt, &error));
  CHECK_EQ(harness.runtime.history_size(), 8);

  // A matching negative receipt faults the lifecycle, leaves history unchanged and closes the
  // worker; no automatic restart happens afterwards.
  harness.executor.auto_complete = true;
  const DiffusionStepResult second = harness.runtime.Step(
      MakeState(61.0f), MakeConditioning(6.0f), ProductionObservation(harness, 22, 42));
  CHECK_STATUS(second.status, DiffusionStatus::ACTION);
  const std::size_t submissions_before = harness.executor.submitted.size();
  CommandReceipt negative = receipt;
  negative.execution_id = second.execution_id;
  negative.sample_id = second.sample_id;
  negative.control_tick = second.control_tick;
  negative.accepted = false;
  negative.detail = "safety watchdog refused the target";
  CHECK(!harness.runtime.Acknowledge(negative, &error));
  CHECK(harness.runtime.faulted());
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::FAULT);
  CHECK(harness.runtime.fault_reason().find("safety watchdog") != std::string::npos);
  CHECK_EQ(harness.runtime.history_size(), 8);
  CHECK_EQ(harness.runtime.pending_execution_id(), 0);
  CHECK_EQ(harness.executor.shutdown_calls, 1);
  CHECK(harness.runtime.cleanup_confirmed());
  const DiffusionStepResult faulted_step = harness.runtime.Step(
      MakeState(62.0f), MakeConditioning(6.0f), ProductionObservation(harness, 23, 43));
  CHECK_STATUS(faulted_step.status, DiffusionStatus::INVALID_INPUT);
  CHECK(faulted_step.execution_id == x2::d5::kNoExecutionId);
  CHECK_EQ(harness.executor.submitted.size(), submissions_before);
  CHECK(harness.runtime.Shutdown(&error));
}

void LatestPendingSupersessionFallbackAndExhaustion()
{
  Harness harness;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));
  CHECK(!harness.runtime.faulted());
  // Manual completion, and a constant clock so the accepted plan stays inside its source-age
  // limit while the control tick advances; the age guard has its own test below.
  harness.executor.auto_complete = false;

  // One in-flight request, one latest pending request: no extra submission and no queue.
  const DiffusionStepResult tick41 = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), ProductionObservation(harness, 21, 41));
  CHECK_STATUS(tick41.status, DiffusionStatus::WAITING_FOR_PLAN);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{2});
  const PlannerRequest request41 = harness.executor.submitted[1];
  for (SourceTick tick = 42; tick <= 44; ++tick) {
    const DiffusionStepResult ticked = harness.runtime.Step(
        MakeState(60.0f + static_cast<float>(tick)), MakeConditioning(6.0f),
        ProductionObservation(harness, 20 + static_cast<SampleId>(tick - 40), tick));
    CHECK_STATUS(ticked.status, DiffusionStatus::WAITING_FOR_PLAN);
  }
  // Only the first request is in flight; newer ticks replaced the single pending request.
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{2});
  CHECK_EQ(harness.executor.queued.size(), std::size_t{0});
  harness.executor.Complete(request41, FakeExecutor::MakePlannerResult(request41));

  // The late plan covers ticks 41..73 inclusive.  Its first use is tick 45 (row 4) and the
  // fallback counter warns once at the configured threshold, never cutting the action off.
  const DiffusionStepResult first_use = harness.runtime.Step(
      MakeState(65.0f), MakeConditioning(6.0f), ProductionObservation(harness, 25, 45));
  CHECK_STATUS(first_use.status, DiffusionStatus::ACTION);
  CHECK_EQ(first_use.provenance.source_tick, 41);
  CHECK(first_use.detail.find("fallback warning") == std::string::npos);
  for (int column = 0; column < kLatentDim; ++column) {
    CHECK(first_use.raw_latent[static_cast<std::size_t>(column)] == ExpectedRawLatent(41, 4, column));
  }
  CommandReceipt receipt;
  receipt.accepted = true;
  receipt.execution_id = first_use.execution_id;
  receipt.policy_generation = first_use.provenance.policy_generation;
  receipt.trial_generation = kTrial;
  receipt.sample_id = first_use.sample_id;
  receipt.control_tick = first_use.control_tick;
  receipt.capture_time_us = harness.clock.micros;
  receipt.source_frame = 0;
  receipt.segment_id = kSegment;
  CHECK(harness.runtime.Acknowledge(receipt, &error));

  // The newer pending request from the last tick is submitted only after the drain.
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{3});
  CHECK_EQ(harness.executor.submitted.back().source_tick, 45);

  bool saw_warning = false;
  for (SourceTick tick = 46; tick <= 50; ++tick) {
    const DiffusionStepResult step = harness.runtime.Step(
        MakeState(65.0f), MakeConditioning(6.0f),
        ProductionObservation(harness, 20 + static_cast<SampleId>(tick - 40), tick));
    CHECK_STATUS(step.status, DiffusionStatus::ACTION);
    CHECK(step.execution_id != x2::d5::kNoExecutionId);
    if (!step.detail.empty() && step.detail.find("fallback warning") != std::string::npos) {
      saw_warning = true;
    }
    CommandReceipt tick_receipt = receipt;
    tick_receipt.execution_id = step.execution_id;
    tick_receipt.sample_id = step.sample_id;
    tick_receipt.control_tick = step.control_tick;
    CHECK(harness.runtime.Acknowledge(tick_receipt, &error));
  }
  CHECK(saw_warning);
  CHECK(!harness.runtime.faulted());

  // The plan is still valid through source tick 73 (41 + 32), inclusive.
  const DiffusionStepResult last_row = harness.runtime.Step(
      MakeState(65.0f), MakeConditioning(6.0f), ProductionObservation(harness, 31, 73));
  CHECK_STATUS(last_row.status, DiffusionStatus::ACTION);
  CHECK_EQ(last_row.provenance.valid_until_tick, 41 + kFutureSteps);
  for (int column = 0; column < kLatentDim; ++column) {
    CHECK(last_row.raw_latent[static_cast<std::size_t>(column)] ==
          ExpectedRawLatent(41, kPlanRows - 1, column));
  }
  CommandReceipt last_receipt = receipt;
  last_receipt.execution_id = last_row.execution_id;
  last_receipt.sample_id = last_row.sample_id;
  last_receipt.control_tick = last_row.control_tick;
  CHECK(harness.runtime.Acknowledge(last_receipt, &error));

  const DiffusionStepResult exhausted = harness.runtime.Step(
      MakeState(65.0f), MakeConditioning(6.0f), ProductionObservation(harness, 32, 74));
  CHECK_STATUS(exhausted.status, DiffusionStatus::PLAN_EXHAUSTED);
  CHECK(exhausted.execution_id == x2::d5::kNoExecutionId);
  CHECK(!harness.runtime.faulted());
  CHECK(harness.runtime.Shutdown(&error));
}

void ResetAndSwitchCloseTheWorkerAndDrainOldWork()
{
  Harness harness;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));
  harness.executor.auto_complete = false;
  const DiffusionStepResult action = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), ProductionObservation(harness, 21, 41));
  CHECK_STATUS(action.status, DiffusionStatus::WAITING_FOR_PLAN);
  const PlannerRequest in_flight = harness.executor.submitted.back();
  CHECK_EQ(harness.executor.shutdown_calls, 0);

  // Reset invalidates work, closes the exact worker and requires a new explicit load.
  CHECK(harness.runtime.Reset(&error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::LOADING);
  CHECK_EQ(harness.runtime.history_size(), 0);
  CHECK_EQ(harness.runtime.pending_execution_id(), 0);
  CHECK(!harness.runtime.faulted());
  CHECK_EQ(harness.executor.shutdown_calls, 1);
  CHECK(harness.runtime.cleanup_confirmed());
  CHECK(harness.executor.closed());
  CHECK(!harness.executor.worker_alive());
  // A late completion from the reset generation is drained, ignored and never accepted.
  harness.executor.Complete(in_flight, FakeExecutor::MakePlannerResult(in_flight));
  std::vector<PlannerResult> drained;
  CHECK(harness.runtime.Poll(&drained, &error));
  CHECK_EQ(drained.size(), std::size_t{1});
  CHECK_EQ(drained[0].request_id, in_flight.request_id);
  CHECK(!harness.runtime.faulted());
  // The closed worker refuses bootstrap until a new load, and never restarts on its own.
  CHECK(!harness.runtime.BeginBootstrap(&error));
  CHECK(!error.empty());
  CHECK_EQ(harness.runtime.lifecycle(), DiffusionLifecycle::LOADING);

  // A new explicit load with a fresh executor bootstraps again and produces a fresh action.
  harness.executor.report_closed = false;
  harness.executor.confirm_shutdown = true;
  harness.executor.auto_complete = true;
  harness.executor.submitted.clear();
  harness.executor.shutdown_calls = 0;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 100));
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(200, 80, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));
  harness.executor.auto_complete = true;
  const DiffusionStepResult fresh = harness.runtime.Step(
      MakeState(61.0f), MakeConditioning(6.0f), ProductionObservation(harness, 201, 81));
  CHECK_STATUS(fresh.status, DiffusionStatus::ACTION);
  CommandReceipt receipt;
  receipt.accepted = true;
  receipt.execution_id = fresh.execution_id;
  receipt.policy_generation = fresh.provenance.policy_generation;
  receipt.trial_generation = kTrial;
  receipt.sample_id = fresh.sample_id;
  receipt.control_tick = fresh.control_tick;
  receipt.capture_time_us = harness.clock.micros;
  receipt.source_frame = 0;
  receipt.segment_id = kSegment;
  CHECK(harness.runtime.Acknowledge(receipt, &error));

  // Policy switch closes the runtime the same way and refuses a late completion afterwards.
  harness.executor.auto_complete = false;
  const DiffusionStepResult in_flight_again = harness.runtime.Step(
      MakeState(62.0f), MakeConditioning(6.0f), ProductionObservation(harness, 202, 82));
  CHECK_STATUS(in_flight_again.status, DiffusionStatus::ACTION);
  const PlannerRequest second_in_flight = harness.executor.submitted.back();
  CHECK_EQ(second_in_flight.source_tick, 82);
  CHECK(harness.runtime.pending_execution_id() != x2::d5::kNoExecutionId);
  CHECK(harness.runtime.SwitchPolicy("policy-next", &error));
  CHECK_EQ(harness.runtime.pending_execution_id(), 0);
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::LOADING);
  CHECK_EQ(harness.runtime.history_size(), 0);
  CHECK(harness.runtime.cleanup_confirmed());
  CHECK(!harness.runtime.SwitchPolicy("", &error));
  harness.executor.Complete(second_in_flight, FakeExecutor::MakePlannerResult(second_in_flight));
  drained.clear();
  CHECK(harness.runtime.Poll(&drained, &error));
  CHECK(!harness.runtime.faulted());
  CHECK(harness.runtime.Shutdown(&error));
}

void SourceAndIdentityGuards()
{
  Harness harness;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));
  CHECK(!harness.runtime.faulted());

  // A capture older than the 0.5 s source-age limit is rejected explicitly.
  const DiffusionStepResult too_old = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), MakeObservation(21, 41, harness.clock.micros - 600000));
  CHECK_STATUS(too_old.status, DiffusionStatus::SOURCE_TOO_OLD);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});
  // A capture in the future violates the zero future-skew limit.
  const DiffusionStepResult in_future = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), MakeObservation(21, 41, harness.clock.micros + 100000));
  CHECK_STATUS(in_future.status, DiffusionStatus::SOURCE_IN_FUTURE);
  // A changed frame or segment is rejected, and a non-unguided trial identity is rejected.
  CHECK(harness.runtime.Step(MakeState(60.0f), MakeConditioning(6.0f),
                             MakeObservation(21, 41, harness.clock.micros, 4))
            .status == DiffusionStatus::INVALID_INPUT);
  CHECK(harness.runtime.Step(MakeState(60.0f), MakeConditioning(6.0f),
                             MakeObservation(21, 41, harness.clock.micros, 0, kTrial, "segment-b"))
            .status == DiffusionStatus::INVALID_INPUT);
  CHECK(harness.runtime.Step(MakeState(60.0f), MakeConditioning(6.0f),
                             MakeObservation(21, 41, harness.clock.micros, 0, kTrial + 3))
            .status == DiffusionStatus::INVALID_INPUT);
  // A non-finite measurement is rejected.
  WorldState broken = MakeState(60.0f);
  broken.root_position[1] = std::numeric_limits<float>::infinity();
  CHECK(harness.runtime.Step(broken, MakeConditioning(6.0f),
                             MakeObservation(21, 41, harness.clock.micros))
            .status == DiffusionStatus::INVALID_INPUT);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});

  // The first accepted tick consumes the identity: a repeated sample or tick is not retried.
  harness.executor.auto_complete = true;
  const DiffusionStepResult accepted = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), MakeObservation(21, 41, harness.clock.micros));
  CHECK_STATUS(accepted.status, DiffusionStatus::ACTION);
  const DiffusionStepResult repeated_sample = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), MakeObservation(21, 42, harness.clock.micros));
  CHECK_STATUS(repeated_sample.status, DiffusionStatus::INVALID_INPUT);
  const DiffusionStepResult regressed_tick = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), MakeObservation(22, 41, harness.clock.micros));
  CHECK_STATUS(regressed_tick.status, DiffusionStatus::INVALID_INPUT);

  // A plan whose task identity differs from the loaded task is refused before decoding.
  CommandReceipt receipt;
  receipt.accepted = true;
  receipt.execution_id = accepted.execution_id;
  receipt.policy_generation = accepted.provenance.policy_generation;
  receipt.trial_generation = kTrial;
  receipt.sample_id = accepted.sample_id;
  receipt.control_tick = accepted.control_tick;
  receipt.capture_time_us = harness.clock.micros;
  receipt.source_frame = 0;
  receipt.segment_id = kSegment;
  CHECK(harness.runtime.Acknowledge(receipt, &error));
  const std::size_t decoded_before = harness.decoded_latents.size();
  CommandReceipt mismatch = receipt;
  mismatch.sample_id = 999;
  CHECK(!harness.runtime.Acknowledge(mismatch, &error));
  CHECK_EQ(harness.decoded_latents.size(), decoded_before);

  // The plan source age guard rejects a stale accepted plan without faulting.  Completion stays
  // manual here so no newer plan replaces the accepted one inside the same tick.
  harness.executor.auto_complete = false;
  harness.clock.micros += 900000;
  const DiffusionStepResult stale_plan = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), MakeObservation(30, 60, harness.clock.micros));
  CHECK_STATUS(stale_plan.status, DiffusionStatus::SOURCE_TOO_OLD);
  CHECK(!harness.runtime.faulted());
  CHECK(harness.runtime.Shutdown(&error));
}

void WarmupFailuresFaultAndPreventRestart()
{
  Harness harness;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  CHECK(!harness.runtime.faulted());
  // Warmup before the eight pairs is refused.
  Harness empty;
  CHECK(empty.Init(&error));
  CHECK(empty.runtime.BeginBootstrap(&error));
  WarmupReport report;
  CHECK(!empty.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                              MakeObservation(1, 1, empty.clock.micros), &report, &error));
  CHECK(!empty.runtime.faulted());

  // A failing planner during warmup faults the lifecycle, closes the worker and never reports
  // READY.
  harness.executor.fail_poll = true;
  CHECK(!harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                                MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.faulted());
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::FAULT);
  CHECK(harness.runtime.fault_reason().find("poll") != std::string::npos ||
        harness.runtime.fault_reason().find("planner") != std::string::npos);
  CHECK_EQ(harness.executor.shutdown_calls, 1);
  CHECK(harness.runtime.cleanup_confirmed());
  const std::size_t submissions = harness.executor.submitted.size();
  const DiffusionStepResult after_fault = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), MakeObservation(21, 41, harness.clock.micros));
  CHECK_STATUS(after_fault.status, DiffusionStatus::PLANNER_FAILURE);
  CHECK_EQ(harness.executor.submitted.size(), submissions);
  // A latched fault cannot be restarted: init stays refused, and only an explicit reset clears it.
  CHECK(!harness.runtime.Init(harness.config, &harness.executor, &harness.packer, harness.decode_call,
                              harness.clock_call, &error));
  CHECK(harness.runtime.faulted());
  CHECK(harness.runtime.Reset(&error));
  CHECK(!harness.runtime.faulted());
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::LOADING);
}

void WarmupIgnoresSourceAgeWhileTheCommandPathEnforcesIt()
{
  Harness harness;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 1));

  // The discarded rehearsal must run even when its measurement is older than the 0.5 s source-age
  // limit, because nothing it produces can reach a command.  0.9 s of assembly delay stands in
  // for the live planner round trip that exceeded the limit.
  harness.clock.micros += 900000;
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros - 900000), &report,
                               &error));
  CHECK_EQ(report.decoder_calls, 3);
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::READY);
  CHECK(!harness.runtime.faulted());

  // The command path keeps the age limit: a plan whose source is older than the limit is refused
  // as a no-command outcome, not as a lane fault, so the runtime can ask again.
  CHECK(harness.runtime.Activate(&error));
  harness.executor.auto_complete = false;
  const DiffusionStepResult waiting = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), ProductionObservation(harness, 21, 41));
  CHECK_STATUS(waiting.status, DiffusionStatus::WAITING_FOR_PLAN);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{2});
  const PlannerRequest request = harness.executor.submitted.back();
  CHECK_EQ(request.source_sample_id, 21);
  harness.clock.micros += 900000;  // the plan arrives 0.9 s after its measurement
  harness.executor.Complete(request, FakeExecutor::MakePlannerResult(request));
  const DiffusionStepResult stale = harness.runtime.Step(
      MakeState(61.0f), MakeConditioning(6.5f), ProductionObservation(harness, 22, 42));
  CHECK_STATUS(stale.status, DiffusionStatus::SOURCE_TOO_OLD);
  CHECK(stale.detail.find("age limit") != std::string::npos);
  CHECK(!harness.runtime.faulted());
}

void ExecutorFailuresAndCleanupReporting()
{
  Harness harness;
  std::string error;
  // An executor that never confirms the exact worker exit cannot report cleanup.
  harness.executor.report_closed = false;
  harness.executor.confirm_shutdown = false;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  CHECK(!harness.runtime.cleanup_confirmed());
  CHECK(!harness.runtime.Release(&error));
  CHECK(!harness.runtime.cleanup_confirmed());
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::RELEASED);
  CHECK(harness.runtime.cleanup_confirmed() == false);

  // A submission failure faults the lifecycle with the executor detail.
  Harness submit_harness;
  CHECK(submit_harness.Init(&error));
  CHECK(submit_harness.Bootstrap(8, 10));
  WarmupReport report;
  CHECK(submit_harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                                      MakeObservation(20, 40, submit_harness.clock.micros), &report,
                                      &error));
  CHECK(submit_harness.runtime.Activate(&error));
  submit_harness.executor.fail_submit = true;
  const DiffusionStepResult failed = submit_harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), ProductionObservation(submit_harness, 21, 41));
  CHECK_STATUS(failed.status, DiffusionStatus::PLANNER_FAILURE);
  CHECK(submit_harness.runtime.faulted());
  CHECK(submit_harness.runtime.fault_reason().find("submit") != std::string::npos);
  CHECK(submit_harness.runtime.cleanup_confirmed());
  CHECK(submit_harness.runtime.Shutdown(&error));
}
