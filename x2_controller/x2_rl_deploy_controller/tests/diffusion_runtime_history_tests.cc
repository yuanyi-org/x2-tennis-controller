// D5 runtime history and plan-chaining cases: zero-fill start, the prepare/preview history reset,
// the frozen and per-plan chaining frames, and the chained window rows.
//
// The harness (tests/diffusion_runtime_harness.h) owns the stub packer, the fake executor, the
// owner harness and the spawned-worker helpers.  tests/diffusion_runtime_tests_main.cc owns the
// one main() and runs every case of this suite.

#include "diffusion_runtime_harness.h"

void ZeroFillHistoryStart()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  std::string error;
  CHECK(harness.Init(&error));

  // The start is complete at once: eight absent rows, no reference pair, no worker request.
  CHECK(harness.runtime.BeginBootstrap(&error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::BOOTSTRAPPING);
  CHECK(harness.runtime.history_ready());
  CHECK_EQ(harness.runtime.history_size(), 8);
  CHECK_EQ(harness.runtime.absent_history_rows(), 8);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{0});

  // A reference pair must never be recorded on a zero-filled runtime.
  error.clear();
  CHECK(!harness.runtime.AcceptBootstrapPair(MakeBootstrapReceipt(1, harness.clock.micros, 1.0f, 0.5f), &error));
  CHECK(error.find("zero-fills") != std::string::npos);
  error.clear();

  // No action before the warmup ran, exactly as in reference-pair mode.
  CHECK_STATUS(harness.runtime
                   .Step(MakeState(9.0f), MakeConditioning(1.0f),
                         MakeObservation(19, 39, harness.clock.micros))
                   .status,
               DiffusionStatus::BOOTSTRAP_REQUIRED);

  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::READY);
  CHECK_EQ(report.decoder_calls, 3);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});
  CHECK(harness.runtime.history_ready());
  CHECK_EQ(harness.runtime.absent_history_rows(), 8);

  // Every absent past row carries the exact raw-zero token.  The test statistics give state
  // mean 0 / std 1 and latent mean 1 / std 2, so the raw-zero state token is 0 and the raw-zero
  // latent token is (0 - 1) / 2 = -0.5.  The absent rows hold WorldState{}, whose quaternion is
  // degenerate: `Pack` refuses that for a real row, so reaching this point already proves the
  // absent rows were neither validated nor derived from a placeholder.
  const PlannerRequest warmup_request = harness.executor.submitted[0];
  for (int row = 0; row < kPastSteps; ++row) {
    for (int column = 0; column < kStateDim; ++column) {
      CHECK(warmup_request.clean_tokens[row][column] == 0.0f);
    }
    for (int column = 0; column < kLatentDim; ++column) {
      CHECK(warmup_request.clean_tokens[row][kStateDim + column] == -0.5f);
    }
  }
  // The observed mask is unchanged: rows 0..8 state, rows 0..7 latent, row 8 latent unknown.
  for (int row = 0; row <= kCurrentRow; ++row) CHECK(warmup_request.clean_mask.state_clean[row] == 1);
  for (int row = 0; row < kPastSteps; ++row) CHECK(warmup_request.clean_mask.latent_clean[row] == 1);
  CHECK(warmup_request.clean_mask.latent_clean[kCurrentRow] == 0);
  // The live current row is still the measurement: with the test statistics its first channel is
  // the raw root position, and its latent block stays unobserved zero.
  CHECK(warmup_request.clean_tokens[kCurrentRow][0] == 50.0f);
  CHECK(warmup_request.clean_tokens[kCurrentRow][kStateDim] != -0.5f);
}

void PreparePreviewKeepsActivationExplicitAndStandbyResetsHistory()
{
  Harness harness;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::READY);
  const DiffusionStepResult preview = harness.runtime.PrepareStep(
      MakeState(51.0f), MakeConditioning(6.0f), MakeObservation(21, 41, harness.clock.micros));
  CHECK_STATUS(preview.status, DiffusionStatus::ACTION);
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::READY);
  CHECK(harness.runtime.pending_execution_id() != x2::d5::kNoExecutionId);
  CommandReceipt receipt;
  receipt.execution_id = preview.execution_id;
  receipt.policy_generation = preview.provenance.policy_generation;
  receipt.trial_generation = kTrial;
  receipt.sample_id = preview.sample_id;
  receipt.control_tick = preview.control_tick;
  receipt.capture_time_us = harness.clock.micros;
  receipt.source_frame = 0;
  receipt.segment_id = kSegment;
  receipt.accepted = true;
  CHECK(harness.runtime.Acknowledge(receipt, &error));
  CHECK(harness.runtime.Activate(&error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::ACTIVE);

  CHECK(harness.runtime.Standby(&error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::LOADING);
  CHECK_EQ(harness.runtime.history_size(), 0);

  Harness zero_fill;
  zero_fill.config.zero_fill_history = true;
  CHECK(zero_fill.Init(&error));
  CHECK(zero_fill.runtime.BeginBootstrap(&error));
  CHECK_EQ(zero_fill.runtime.absent_history_rows(), 8);
  CHECK(zero_fill.runtime.Standby(&error));
  CHECK(zero_fill.runtime.BeginBootstrap(&error));
  CHECK_EQ(zero_fill.runtime.absent_history_rows(), 8);
  CHECK_EQ(zero_fill.runtime.history_size(), 8);
}

void PlanChainingFrozenFrameIsCapturedOnce()
{
  x2::d5::stub_pack_trace = x2::d5::StubPackTrace{};
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = true;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.runtime.BeginBootstrap(&error));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(2.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));
  CHECK_EQ(x2::d5::stub_pack_trace.calls, 1);
  CHECK(!x2::d5::stub_pack_trace.had_frozen);
  HybridRebaseFrame frame;
  CHECK(!harness.runtime.engagement_rebase_frame(&frame));

  // First engagement request: the current row's own frame, which the runtime then keeps.
  const ObservationIdentity first_identity = ProductionObservation(harness, 21, 41);
  const DiffusionStepResult first =
      harness.runtime.Step(MakeState(5.0f), MakeConditioning(6.0f), first_identity);
  CHECK_STATUS(first.status, DiffusionStatus::ACTION);
  CHECK(!x2::d5::stub_pack_trace.had_frozen);
  CHECK(harness.runtime.engagement_rebase_frame(&frame));
  CHECK(frame.position[0] == 5.0 && frame.position[1] == 105.0 && frame.position[2] == 205.0);
  CHECK(harness.runtime.plan_rebase_frame(&frame));
  CHECK(frame.position[0] == 5.0 && frame.position[1] == 105.0 && frame.position[2] == 205.0);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(first, first_identity), &error));

  // The robot moved 1 m, and the next request is still packed against the frame of the first one:
  // the frame did not follow the measurement, and the request reports the frozen frame, which is
  // also the frame its guidance target rows and its world context are expressed in.
  const ObservationIdentity second_identity = ProductionObservation(harness, 22, 42);
  const DiffusionStepResult second =
      harness.runtime.Step(MakeState(6.0f), MakeConditioning(6.0f), second_identity);
  CHECK_STATUS(second.status, DiffusionStatus::ACTION);
  CHECK(x2::d5::stub_pack_trace.had_frozen);
  CHECK(x2::d5::stub_pack_trace.frozen.position[0] == 5.0);
  CHECK(x2::d5::stub_pack_trace.frozen.position[1] == 105.0);
  CHECK(x2::d5::stub_pack_trace.frozen.position[2] == 205.0);
  CHECK(x2::d5::stub_pack_trace.reported.position[0] == 5.0);
  CHECK(x2::d5::stub_pack_trace.reported.position[1] == 105.0);
  CHECK(x2::d5::stub_pack_trace.reported.position[2] == 205.0);
  CHECK(harness.runtime.plan_rebase_frame(&frame));
  CHECK(frame.position[0] == 5.0 && frame.position[1] == 105.0 && frame.position[2] == 205.0);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(second, second_identity), &error));
}

void PlanChainingPerPlanFrameFollowsTheCurrentRow()
{
  x2::d5::stub_pack_trace = x2::d5::StubPackTrace{};
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = false;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.runtime.BeginBootstrap(&error));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(2.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));

  const ObservationIdentity first_identity = ProductionObservation(harness, 21, 41);
  const DiffusionStepResult first =
      harness.runtime.Step(MakeState(5.0f), MakeConditioning(6.0f), first_identity);
  CHECK_STATUS(first.status, DiffusionStatus::ACTION);
  HybridRebaseFrame frame;
  CHECK(!harness.runtime.engagement_rebase_frame(&frame));
  CHECK(x2::d5::stub_pack_trace.reported.position[0] == 5.0);
  CHECK(harness.runtime.plan_rebase_frame(&frame));
  CHECK(frame.position[0] == 5.0 && frame.position[1] == 105.0 && frame.position[2] == 205.0);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(first, first_identity), &error));

  // The robot moved 1 m and the next request follows it: no frame is frozen.
  const ObservationIdentity second_identity = ProductionObservation(harness, 22, 42);
  const DiffusionStepResult second =
      harness.runtime.Step(MakeState(6.0f), MakeConditioning(6.0f), second_identity);
  CHECK_STATUS(second.status, DiffusionStatus::ACTION);
  CHECK(!x2::d5::stub_pack_trace.had_frozen);
  CHECK(x2::d5::stub_pack_trace.reported.position[0] == 6.0);
  CHECK(x2::d5::stub_pack_trace.reported.position[1] == 106.0);
  CHECK(x2::d5::stub_pack_trace.reported.position[2] == 206.0);
  CHECK(harness.runtime.plan_rebase_frame(&frame));
  CHECK(frame.position[0] == 6.0 && frame.position[1] == 106.0 && frame.position[2] == 206.0);
}

void PlanChainingFrozenFrameIsClearedByANewEpisode()
{
  x2::d5::stub_pack_trace = x2::d5::StubPackTrace{};
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = true;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.runtime.BeginBootstrap(&error));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(2.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));

  const ObservationIdentity first_identity = ProductionObservation(harness, 21, 41);
  const DiffusionStepResult first =
      harness.runtime.Step(MakeState(5.0f), MakeConditioning(6.0f), first_identity);
  CHECK_STATUS(first.status, DiffusionStatus::ACTION);
  HybridRebaseFrame frame;
  CHECK(harness.runtime.engagement_rebase_frame(&frame));
  CHECK(frame.position[0] == 5.0);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(first, first_identity), &error));

  // The reset path: standby closes the episode, the bootstrap opens a new one, and the warmup
  // request is the first Pack call of it.
  CHECK(harness.runtime.Standby(&error));
  CHECK(harness.runtime.BeginBootstrap(&error));
  CHECK(!harness.runtime.engagement_rebase_frame(&frame));
  CHECK(harness.runtime.Warmup(MakeState(6.0f), MakeConditioning(5.0f),
                               MakeObservation(23, 43, harness.clock.micros), &report, &error));
  CHECK(!x2::d5::stub_pack_trace.had_frozen);
  CHECK(x2::d5::stub_pack_trace.reported.position[0] == 6.0);
  CHECK(harness.runtime.Activate(&error));

  // The new engagement freezes its own first request, and the frame is the new measurement.
  const ObservationIdentity new_first_identity = ProductionObservation(harness, 24, 44);
  const DiffusionStepResult new_first =
      harness.runtime.Step(MakeState(6.0f), MakeConditioning(6.0f), new_first_identity);
  CHECK_STATUS(new_first.status, DiffusionStatus::ACTION);
  CHECK(!x2::d5::stub_pack_trace.had_frozen);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(new_first, new_first_identity), &error));
  const ObservationIdentity new_second_identity = ProductionObservation(harness, 25, 45);
  const DiffusionStepResult new_second =
      harness.runtime.Step(MakeState(7.0f), MakeConditioning(6.0f), new_second_identity);
  CHECK_STATUS(new_second.status, DiffusionStatus::ACTION);
  CHECK(x2::d5::stub_pack_trace.had_frozen);
  CHECK(x2::d5::stub_pack_trace.frozen.position[0] == 6.0);
  CHECK(x2::d5::stub_pack_trace.frozen.position[1] == 106.0);
  CHECK(x2::d5::stub_pack_trace.frozen.position[2] == 206.0);
}

void FrozenFrameStaysUnusedWithoutTheKey()
{
  x2::d5::stub_pack_trace = x2::d5::StubPackTrace{};
  Harness harness;
  harness.config.zero_fill_history = true;
  CHECK(!harness.config.plan_chaining);
  CHECK(!harness.config.plan_frame_origin_specified);
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.runtime.BeginBootstrap(&error));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(2.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));
  HybridRebaseFrame frame;
  CHECK(!harness.runtime.engagement_rebase_frame(&frame));

  const ObservationIdentity first_identity = ProductionObservation(harness, 21, 41);
  const DiffusionStepResult first =
      harness.runtime.Step(MakeState(5.0f), MakeConditioning(6.0f), first_identity);
  CHECK_STATUS(first.status, DiffusionStatus::ACTION);
  CHECK(!x2::d5::stub_pack_trace.had_frozen);
  CHECK(!harness.runtime.engagement_rebase_frame(&frame));
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(first, first_identity), &error));

  const ObservationIdentity second_identity = ProductionObservation(harness, 22, 42);
  const DiffusionStepResult second =
      harness.runtime.Step(MakeState(6.0f), MakeConditioning(6.0f), second_identity);
  CHECK_STATUS(second.status, DiffusionStatus::ACTION);
  CHECK(!x2::d5::stub_pack_trace.had_frozen);
  CHECK(!harness.runtime.engagement_rebase_frame(&frame));
}

void FrozenFrameAppliesWithoutChainingWhenTheKeyNamesFrozen()
{
  x2::d5::stub_pack_trace = x2::d5::StubPackTrace{};
  Harness harness;
  harness.config.zero_fill_history = true;
  CHECK(!harness.config.plan_chaining);
  harness.config.plan_frame_frozen = true;
  harness.config.plan_frame_origin_specified = true;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.runtime.BeginBootstrap(&error));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(2.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));
  HybridRebaseFrame frame;
  CHECK(!harness.runtime.engagement_rebase_frame(&frame));

  // The first engagement request captures its own frame; the warmup rehearsal does not.
  const ObservationIdentity first_identity = ProductionObservation(harness, 21, 41);
  const DiffusionStepResult first =
      harness.runtime.Step(MakeState(5.0f), MakeConditioning(6.0f), first_identity);
  CHECK_STATUS(first.status, DiffusionStatus::ACTION);
  CHECK(!x2::d5::stub_pack_trace.had_frozen);
  CHECK(harness.runtime.engagement_rebase_frame(&frame));
  CHECK(frame.position[0] == 5.0 && frame.position[1] == 105.0 && frame.position[2] == 205.0);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(first, first_identity), &error));

  // The robot moved 1 m, and the next request is still packed against the captured frame, so the
  // frame is captured once and stays stable across later requests.
  const ObservationIdentity second_identity = ProductionObservation(harness, 22, 42);
  const DiffusionStepResult second =
      harness.runtime.Step(MakeState(6.0f), MakeConditioning(6.0f), second_identity);
  CHECK_STATUS(second.status, DiffusionStatus::ACTION);
  CHECK(x2::d5::stub_pack_trace.had_frozen);
  CHECK(x2::d5::stub_pack_trace.frozen.position[0] == 5.0);
  CHECK(x2::d5::stub_pack_trace.reported.position[0] == 5.0);
  CHECK(harness.runtime.engagement_rebase_frame(&frame));
  CHECK(frame.position[0] == 5.0 && frame.position[1] == 105.0);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(second, second_identity), &error));

  const ObservationIdentity third_identity = ProductionObservation(harness, 23, 43);
  const DiffusionStepResult third =
      harness.runtime.Step(MakeState(7.0f), MakeConditioning(6.0f), third_identity);
  CHECK_STATUS(third.status, DiffusionStatus::ACTION);
  CHECK(x2::d5::stub_pack_trace.had_frozen);
  CHECK(x2::d5::stub_pack_trace.frozen.position[0] == 5.0);
  CHECK(harness.runtime.engagement_rebase_frame(&frame));
  CHECK(frame.position[0] == 5.0);
}

void FrozenFrameIsNeverUsedWhenTheKeyNamesPerPlan()
{
  x2::d5::stub_pack_trace = x2::d5::StubPackTrace{};
  Harness harness;
  harness.config.zero_fill_history = true;
  CHECK(!harness.config.plan_chaining);
  harness.config.plan_frame_frozen = false;
  harness.config.plan_frame_origin_specified = true;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.runtime.BeginBootstrap(&error));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(2.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));
  HybridRebaseFrame frame;
  CHECK(!harness.runtime.engagement_rebase_frame(&frame));

  const ObservationIdentity first_identity = ProductionObservation(harness, 21, 41);
  const DiffusionStepResult first =
      harness.runtime.Step(MakeState(5.0f), MakeConditioning(6.0f), first_identity);
  CHECK_STATUS(first.status, DiffusionStatus::ACTION);
  CHECK(!x2::d5::stub_pack_trace.had_frozen);
  CHECK(!harness.runtime.engagement_rebase_frame(&frame));
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(first, first_identity), &error));

  const ObservationIdentity second_identity = ProductionObservation(harness, 22, 42);
  const DiffusionStepResult second =
      harness.runtime.Step(MakeState(6.0f), MakeConditioning(6.0f), second_identity);
  CHECK_STATUS(second.status, DiffusionStatus::ACTION);
  CHECK(!x2::d5::stub_pack_trace.had_frozen);
  CHECK(x2::d5::stub_pack_trace.reported.position[0] == 6.0);
  CHECK(!harness.runtime.engagement_rebase_frame(&frame));
}

void PlanChainingCopiesTheEightPrecedingRowsExactly()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = true;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(EnterPlanChainEngagement(&harness, 41));
  PlannerRequest first;
  PlannerRequest chained;
  CHECK(DrivePlanChainRow(&harness, 41, 9, MakeState(9.0f), &first, &chained));
  CHECK_EQ(chained.source_tick, 51);

  // row j copies plan row r-8+j = 1+j, which is window row 9+j of the plan's result.
  for (int row = 0; row < kCurrentRow; ++row) {
    for (int column = 0; column < kStateDim; ++column) {
      CHECK(chained.clean_tokens[row][column] == ChainPlanState(41, 1 + row, column));
    }
    for (int column = 0; column < kLatentDim; ++column) {
      CHECK(chained.clean_tokens[row][kStateDim + column] ==
            FakeExecutor::NormalizedLatentValue(41, kCurrentRow + 1 + row, column));
    }
    CHECK_EQ(chained.clean_mask.state_clean[row], 1);
    CHECK_EQ(chained.clean_mask.latent_clean[row], 1);
  }
  // The plan does not reach a row before its own row 0, so row 8 latent stays unknown.
  CHECK_EQ(chained.clean_mask.latent_clean[kCurrentRow], 0);
  CHECK_EQ(chained.clean_mask.state_clean[kCurrentRow], 1);
}

void PlanChainingClampRatioZeroKeepsTheMeasuredCurrentRow()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = true;
  harness.config.clamp_ratio = 0.0;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(EnterPlanChainEngagement(&harness, 41));
  PlannerRequest first;
  PlannerRequest chained;
  CHECK(DrivePlanChainRow(&harness, 41, 9, MakeState(9.0f), &first, &chained));
  CHECK(chained.clean_tokens[kCurrentRow][0] == 9.0f);
  CHECK(chained.clean_tokens[kCurrentRow][1] == 109.0f);
  CHECK(chained.clean_tokens[kCurrentRow][2] == 209.0f);
  for (int column = 3; column < kStateDim; ++column) {
    CHECK(chained.clean_tokens[kCurrentRow][column] == 0.0f);
  }
}

void PlanChainingClampRatioBlendsAtEveryDim()
{
  const double ratio = 0.9;
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = true;
  harness.config.clamp_ratio = ratio;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(EnterPlanChainEngagement(&harness, 41));
  PlannerRequest first;
  PlannerRequest chained;
  CHECK(DrivePlanChainRow(&harness, 41, 9, MakeState(9.0f), &first, &chained));
  for (int column = 0; column < kStateDim; ++column) {
    const double measured = column < 3 ? 9.0 + 100.0 * static_cast<double>(column) : 0.0;
    const double expected =
        ratio * static_cast<double>(ChainPlanState(41, 9, column)) + (1.0 - ratio) * measured;
    CHECK(chained.clean_tokens[kCurrentRow][column] == static_cast<float>(expected));
  }
  // The row 8 latent is not blended; the sampler still generates it.
  CHECK_EQ(chained.clean_mask.latent_clean[kCurrentRow], 0);
}

void PlanChainingFirstRequestCarriesTheZeroFillHistory()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = true;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(EnterPlanChainEngagement(&harness, 41));
  PlannerRequest first;
  PlannerRequest chained;
  CHECK(DrivePlanChainRow(&harness, 41, 9, MakeState(9.0f), &first, &chained));
  for (int row = 0; row < kCurrentRow; ++row) {
    CHECK(first.clean_tokens[row][0] == 0.0f);
    CHECK(first.clean_tokens[row][kStateDim] == -0.5f);  // (0 - latent mean 1) / latent std 2
    CHECK_EQ(first.clean_mask.state_clean[row], 1);
    CHECK_EQ(first.clean_mask.latent_clean[row], 1);
  }
}

void PlanChainingResetDropsTheChainSource()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = true;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(EnterPlanChainEngagement(&harness, 41));
  PlannerRequest first;
  PlannerRequest chained;
  CHECK(DrivePlanChainRow(&harness, 41, 9, MakeState(9.0f), &first, &chained));
  CHECK(chained.clean_tokens[0][0] == ChainPlanState(41, 1, 0));

  // Release the in-flight chained request so the reset can drain it.
  harness.executor.Complete(chained, MakeChainPlannerResult(chained));
  CHECK(harness.runtime.Standby(&error));
  CHECK(EnterPlanChainEngagement(&harness, 141));
  PlannerRequest new_first;
  PlannerRequest new_chained;
  CHECK(DrivePlanChainRow(&harness, 141, 9, MakeState(9.0f), &new_first, &new_chained));
  CHECK_EQ(new_first.source_tick, 141);
  for (int row = 0; row < kCurrentRow; ++row) {
    CHECK(new_first.clean_tokens[row][0] == 0.0f);
    CHECK(new_chained.clean_tokens[row][0] == ChainPlanState(141, 1 + row, 0));
  }
}

void PlanChainingBelowEightCopiesThePreviousWindowRows()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = true;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(EnterPlanChainEngagement(&harness, 41));
  PlannerRequest first;
  PlannerRequest chained;
  CHECK(DrivePlanChainRow(&harness, 41, 3, MakeState(9.0f), &first, &chained));
  // row j copies the previous window's row 3+j.
  for (int row = 0; row < 5; ++row) {
    // Previous window rows 3..7: the first plan's zero-fill history token (state 0, latent -0.5).
    CHECK(chained.clean_tokens[row][0] == 0.0f);
    CHECK(chained.clean_tokens[row][kStateDim] == -0.5f);
    CHECK_EQ(chained.clean_mask.state_clean[row], 1);
    CHECK_EQ(chained.clean_mask.latent_clean[row], 1);
  }
  // Previous window row 8: the first plan's measured current row (state block only).
  for (int column = 0; column < kStateDim; ++column) {
    const float raw = column < 3 ? 5.0f + 100.0f * static_cast<float>(column) : 0.0f;
    CHECK(chained.clean_tokens[5][column] == raw);
  }
  for (int column = 0; column < kLatentDim; ++column) {
    CHECK(chained.clean_tokens[5][kStateDim + column] ==
          FakeExecutor::NormalizedLatentValue(41, kCurrentRow, column));
  }
  // Previous window rows 9..10: the first plan's generated rows 1..2.
  for (int row = 6; row < kCurrentRow; ++row) {
    const int plan_row = row - 5;
    for (int column = 0; column < kStateDim; ++column) {
      CHECK(chained.clean_tokens[row][column] == ChainPlanState(41, plan_row, column));
    }
    for (int column = 0; column < kLatentDim; ++column) {
      CHECK(chained.clean_tokens[row][kStateDim + column] ==
            FakeExecutor::NormalizedLatentValue(41, kCurrentRow + plan_row, column));
    }
  }
}

void PlanChainingSecondReplanCopiesTheChainedRows()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = true;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(EnterPlanChainEngagement(&harness, 41));
  PlannerRequest first;
  PlannerRequest first_chained;
  DiffusionStepResult first_action;
  CHECK(DrivePlanChainRow(&harness, 41, 9, MakeState(9.0f), &first, &first_chained, &first_action));
  // `first_chained` chains plan window rows [9 .. 16] into its rows 0..7; its row 1 is plan row 2.
  CHECK(first_chained.clean_tokens[1][0] == ChainPlanState(41, 2, 0));

  // Acknowledge the chained tick's action, then accept `first_chained`, so its window, with the
  // chained rows 0..7, becomes the previous window of the next replan.
  {
    const SourceTick chained_tick = 51;  // 41 + 9 + 1
    const ObservationIdentity identity =
        ProductionObservation(harness, 21 + (chained_tick - 41), chained_tick);
    std::string ack_error;
    CHECK(harness.runtime.Acknowledge(MakeActionReceipt(first_action, identity), &ack_error));
  }
  harness.executor.Complete(first_chained, MakeChainPlannerResult(first_chained));
  // Two more ticks: the first accepts the first chained plan and builds one request, the second
  // accepts that request and builds the replan that reads the chained window.
  const SourceTick second_tick = 52;  // 41 + 9 + 2
  {
    const ObservationIdentity identity =
        ProductionObservation(harness, 21 + (second_tick - 41), second_tick);
    const DiffusionStepResult step =
        harness.runtime.Step(MakeState(9.0f), MakeConditioning(6.0f), identity);
    CHECK(step.status == DiffusionStatus::ACTION);
    std::string ack_error;
    CHECK(harness.runtime.Acknowledge(MakeActionReceipt(step, identity), &ack_error));
  }
  const PlannerRequest middle = harness.executor.submitted.back();
  harness.executor.Complete(middle, MakeChainPlannerResult(middle));
  const SourceTick third_tick = second_tick + 1;
  {
    const ObservationIdentity identity =
        ProductionObservation(harness, 21 + (third_tick - 41), third_tick);
    const DiffusionStepResult step =
        harness.runtime.Step(MakeState(9.0f), MakeConditioning(6.0f), identity);
    CHECK(step.status == DiffusionStatus::ACTION);
    std::string ack_error;
    CHECK(harness.runtime.Acknowledge(MakeActionReceipt(step, identity), &ack_error));
  }
  const PlannerRequest second_chained = harness.executor.submitted.back();

  // The second chained request chains the plan accepted from `first_chained` with executed window
  // row 1 + kCurrentRow = 9, so its row j copies that plan's window row 1+j: rows 0..6 copy the
  // previous plan's chained rows 1..7 verbatim in both blocks, and row 7 copies its measured row 8
  // (state block) with a generated latent.
  for (int row = 0; row < 7; ++row) {
    for (int column = 0; column < kTokenDim; ++column) {
      CHECK(second_chained.clean_tokens[row][column] == first_chained.clean_tokens[row + 1][column]);
    }
    CHECK_EQ(second_chained.clean_mask.state_clean[row], 1);
    CHECK_EQ(second_chained.clean_mask.latent_clean[row], 1);
  }
  for (int column = 0; column < kStateDim; ++column) {
    CHECK(second_chained.clean_tokens[7][column] == first_chained.clean_tokens[8][column]);
  }
  for (int column = 0; column < kLatentDim; ++column) {
    CHECK(second_chained.clean_tokens[7][kStateDim + column] ==
          FakeExecutor::NormalizedLatentValue(first_chained.source_tick, kCurrentRow, column));
  }
  // Row 0 names plan row 2 of the first plan, never the zero-fill token.
  CHECK(second_chained.clean_tokens[0][0] == ChainPlanState(41, 2, 0));
}

void PlanChainingPerPlanRetargetsTheRootBlockOnly()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = false;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(EnterPlanChainEngagement(&harness, 41));
  PlannerRequest first;
  PlannerRequest chained;
  CHECK(DrivePlanChainRow(&harness, 41, 9, MakeYawState(9.0f, 0.5f), &first, &chained));

  HybridRebaseFrame plan_frame;
  CHECK(harness.runtime.plan_rebase_frame(&plan_frame));
  const HybridRebaseFrame new_frame = x2::d5::stub_pack_trace.reported;
  CHECK(plan_frame.yaw == 0.0);
  CHECK(std::abs(new_frame.yaw - 0.5) < 1e-6);
  const double delta = plan_frame.yaw - new_frame.yaw;
  const double c_to = std::cos(new_frame.yaw), s_to = std::sin(new_frame.yaw);
  const double c_delta = std::cos(delta), s_delta = std::sin(delta);
  for (int row = 0; row < kCurrentRow; ++row) {
    const int source = 9 - kCurrentRow + row;
    for (int column = 15; column < kStateDim; ++column) {
      CHECK(chained.clean_tokens[row][column] == ChainPlanState(41, source, column));
    }
    for (int column = 0; column < kLatentDim; ++column) {
      CHECK(chained.clean_tokens[row][kStateDim + column] ==
            FakeExecutor::NormalizedLatentValue(41, kCurrentRow + source, column));
    }
    // Root position: the frame shift translated into the new frame plus the old triplet rotated.
    const double sx = plan_frame.position[0] - new_frame.position[0];
    const double sy = plan_frame.position[1] - new_frame.position[1];
    const double px = ChainPlanState(41, source, 0), py = ChainPlanState(41, source, 1);
    CHECK(chained.clean_tokens[row][0] == static_cast<float>(c_to * sx + s_to * sy + c_delta * px - s_delta * py));
    CHECK(chained.clean_tokens[row][1] == static_cast<float>(-s_to * sx + c_to * sy + s_delta * px + c_delta * py));
    CHECK(chained.clean_tokens[row][2] == ChainPlanState(41, source, 2));
    // Root relative rotation (two Rot6D columns) and angular velocity: a yaw pre-rotation only.
    for (int offset = 3; offset <= 6; offset += 3) {
      const double x = ChainPlanState(41, source, offset);
      const double y = ChainPlanState(41, source, offset + 1);
      CHECK(chained.clean_tokens[row][offset] == static_cast<float>(c_delta * x - s_delta * y));
      CHECK(chained.clean_tokens[row][offset + 1] == static_cast<float>(s_delta * x + c_delta * y));
      CHECK(chained.clean_tokens[row][offset + 2] == ChainPlanState(41, source, offset + 2));
    }
    const double vx = ChainPlanState(41, source, 9), vy = ChainPlanState(41, source, 10);
    const double vsx = plan_frame.linear_velocity[0] - new_frame.linear_velocity[0];
    const double vsy = plan_frame.linear_velocity[1] - new_frame.linear_velocity[1];
    CHECK(chained.clean_tokens[row][9] == static_cast<float>(c_to * vsx + s_to * vsy + c_delta * vx - s_delta * vy));
    CHECK(chained.clean_tokens[row][10] == static_cast<float>(-s_to * vsx + c_to * vsy + s_delta * vx + c_delta * vy));
    CHECK(chained.clean_tokens[row][11] == ChainPlanState(41, source, 11));
    const double ax = ChainPlanState(41, source, 12), ay = ChainPlanState(41, source, 13);
    CHECK(chained.clean_tokens[row][12] == static_cast<float>(c_delta * ax - s_delta * ay));
    CHECK(chained.clean_tokens[row][13] == static_cast<float>(s_delta * ax + c_delta * ay));
    CHECK(chained.clean_tokens[row][14] == ChainPlanState(41, source, 14));
  }
}
