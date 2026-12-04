// D5 runtime keyframe-guidance cases: the guided request protocol, phase selection, reference and
// noise-fill rows, and the engagement conditions.
//
// The harness (tests/diffusion_runtime_harness.h) owns the stub packer, the fake executor, the
// owner harness and the spawned-worker helpers.  tests/diffusion_runtime_tests_main.cc owns the
// one main() and runs every case of this suite.

#include "diffusion_runtime_harness.h"

#include "diffusion_clean_mask_cases.h"

void GuidedRequestProtocol()
{
  PlannerRequest request = MakeExecutorRequest(9, 40);
  request.guidance_mode = x2::d5::DiffusionTaskMode::KEYFRAME_INPAINTING;
  request.clean_mask.state_clean[x2::d5::kKeyframeNearRow] = 1;
  request.clean_tokens[x2::d5::kKeyframeNearRow][0] = 12.5f;
  request.clean_mask.state_clean[x2::d5::kKeyframeFarRow] = 1;
  request.clean_tokens[x2::d5::kKeyframeFarRow][kStateDim - 1] = -7.25f;
  request.valid_from_tick = request.source_tick;
  request.valid_until_tick = request.source_tick + static_cast<SourceTick>(kFutureSteps);

  std::vector<unsigned char> payload;
  std::string error;
  CHECK(x2::d5::EncodePlannerRequestPayload(request, &payload, &error));
  PlannerRequest decoded;
  CHECK(x2::d5::DecodePlannerRequestPayload(payload.data(), payload.size(), &decoded, &error));
  CHECK(decoded.guidance_mode == x2::d5::DiffusionTaskMode::KEYFRAME_INPAINTING);
  CHECK_EQ(decoded.clean_mask.state_clean[x2::d5::kKeyframeNearRow], 1);
  CHECK_EQ(decoded.clean_mask.state_clean[x2::d5::kKeyframeFarRow], 1);
  CHECK_EQ(decoded.clean_mask.latent_clean[x2::d5::kKeyframeFarRow], 0);
  CHECK(decoded.clean_tokens[x2::d5::kKeyframeNearRow][0] == 12.5f);
  CHECK(decoded.clean_tokens[x2::d5::kKeyframeFarRow][kStateDim - 1] == -7.25f);

  // An unguided request still round-trips with the frozen mask and the unguided mode.
  const PlannerRequest unguided = MakeExecutorRequest(10, 41);
  CHECK(x2::d5::EncodePlannerRequestPayload(unguided, &payload, &error));
  CHECK(x2::d5::DecodePlannerRequestPayload(payload.data(), payload.size(), &decoded, &error));
  CHECK(decoded.guidance_mode == x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);

  // A mode the controller never emits is refused at encode time.
  PlannerRequest unknown = request;
  unknown.guidance_mode = static_cast<x2::d5::DiffusionTaskMode>(7);
  error.clear();
  CHECK(!x2::d5::EncodePlannerRequestPayload(unknown, &payload, &error));
  CHECK(!error.empty());

  // The same is true of an unknown mode on the wire: the field sits after the version, the
  // seven fixed 8-byte fields, the two task-identity flags and the six length-prefixed strings.
  CHECK(x2::d5::EncodePlannerRequestPayload(request, &payload, &error));
  const std::size_t mode_offset = 4 + 7 * 8 + 4 + 4 + request.task.contract_identity.size() +
                                  request.task.vae_identity.size() +
                                  request.task.projection_identity.size() +
                                  request.task.model_identity.size() +
                                  request.task.source_revision_x2.size() +
                                  request.task.source_revision_mjlab.size() + 6 * 4;
  CHECK(mode_offset + 4 <= payload.size());
  payload[mode_offset] = 7u;
  error.clear();
  CHECK(!x2::d5::DecodePlannerRequestPayload(payload.data(), payload.size(), &decoded, &error));
  CHECK(error.find("unknown guidance mode") != std::string::npos);
}

void PhaseSelectionLeadsTheMatchedFrameByOne()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.phase_selection = true;
  std::string error;
  CHECK(harness.Init(&error));

  const x2::d5::GuidanceReference reference = MakeGuidanceReference(40);
  const x2::d5::GuidanceAlignment alignment = MakeGuidanceAlignment();
  CHECK(harness.runtime.BeginBootstrap(&error));
  error.clear();
  CHECK(harness.runtime.BeginGuidance(&reference, &alignment, &error));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(2.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));

  // No timeline exists before the clock starts, so no lead is reported yet.
  const ObservationIdentity first_identity = ProductionObservation(harness, 21, 41);
  const DiffusionStepResult first =
      harness.runtime.Step(MakeState(2.0f), MakeConditioning(6.0f), first_identity);
  CHECK_STATUS(first.status, DiffusionStatus::ACTION);
  CHECK_EQ(first.phase_lead, -1);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(first, first_identity), &error));
  CHECK(harness.runtime.guidance_clock_started());
  CHECK_EQ(harness.runtime.guidance_clock_origin(), SourceTick{41});

  // The measurement carries the state of reference frame 2: the walk matches frame 2, it starts
  // at the first frame of the motion, and the executed frame is 3.  The frames stay below 24,
  // where the near keyframe f+16 leaves the 40-frame reference and the engagement reaches its
  // endpoint.
  const ObservationIdentity second_identity = ProductionObservation(harness, 22, 42);
  const DiffusionStepResult second =
      harness.runtime.Step(MakeState(2.0f), MakeConditioning(6.0f), second_identity);
  CHECK_STATUS(second.status, DiffusionStatus::ACTION);
  CHECK_EQ(second.search_start_frame, 0);
  CHECK_EQ(second.phase_lead, 1);
  CHECK_EQ(second.phase_tick, SourceTick{44});
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(second, second_identity), &error));

  // The pose follows the reference one frame per tick, so the phase advances one frame per tick,
  // the walk starts one frame before the phase reached, and the lead stays one.
  SourceTick phase = second.phase_tick;
  for (int step = 1; step <= 3; ++step) {
    const SourceTick tick = 42 + static_cast<SourceTick>(step);
    const ObservationIdentity identity =
        ProductionObservation(harness, 22 + static_cast<SampleId>(step), tick);
    const DiffusionStepResult result = harness.runtime.Step(
        MakeState(2.0f + static_cast<float>(step)), MakeConditioning(6.0f), identity);
    CHECK_STATUS(result.status, DiffusionStatus::ACTION);
    CHECK_EQ(result.phase_lead, 1);
    CHECK_EQ(result.phase_tick, phase + 1);
    // The trace column: the played reference frame counted from the engagement clock origin (41).
    CHECK_EQ(result.reference_frame, result.phase_tick - 41);
    CHECK_EQ(result.control_frame, tick - 41);
    CHECK_EQ(result.measured_frame, static_cast<int>(result.reference_frame) - 1);
    CHECK_EQ(result.search_start_frame, static_cast<int>(phase - 41) - 1);
    phase = result.phase_tick;
    CHECK(harness.runtime.Acknowledge(MakeActionReceipt(result, identity), &error));
  }

  // A pose that stops moving holds the phase, and the lead survives the hold: the command is still
  // the frame after the matched one, so the lane keeps asking the policy to move forward.
  for (int hold = 0; hold < 2; ++hold) {
    const SourceTick tick = 46 + static_cast<SourceTick>(hold);
    const ObservationIdentity identity =
        ProductionObservation(harness, 26 + static_cast<SampleId>(hold), tick);
    const DiffusionStepResult result =
        harness.runtime.Step(MakeState(5.0f), MakeConditioning(6.0f), identity);
    CHECK_STATUS(result.status, DiffusionStatus::ACTION);
    CHECK_EQ(result.phase_lead, 1);
    CHECK_EQ(result.phase_tick, phase);
    CHECK_EQ(result.reference_frame, phase - 41);
    CHECK_EQ(result.control_frame, tick - 41);
    CHECK_EQ(result.measured_frame, static_cast<int>(phase - 41) - 1);
    CHECK(harness.runtime.Acknowledge(MakeActionReceipt(result, identity), &error));
  }
}

void PhaseSelectionHonoursTheConfiguredLeadAndSearchBack()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.phase_selection = true;
  harness.config.phase_lead_rows = 10;
  harness.config.phase_search_back_rows = 10;
  std::string error;
  CHECK(harness.Init(&error));

  const x2::d5::GuidanceReference reference = MakeGuidanceReference(40);
  const x2::d5::GuidanceAlignment alignment = MakeGuidanceAlignment();
  CHECK(harness.runtime.BeginBootstrap(&error));
  error.clear();
  CHECK(harness.runtime.BeginGuidance(&reference, &alignment, &error));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(2.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));

  const ObservationIdentity first_identity = ProductionObservation(harness, 21, 41);
  const DiffusionStepResult first =
      harness.runtime.Step(MakeState(2.0f), MakeConditioning(6.0f), first_identity);
  CHECK_STATUS(first.status, DiffusionStatus::ACTION);
  CHECK_EQ(first.phase_lead, -1);   // no timeline before the clock starts
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(first, first_identity), &error));

  // First selection with a timeline: the measurement matches frame 2, the walk may only start at
  // frame 0 because the phase reached is still zero, and ten frames lead the match.
  const ObservationIdentity second_identity = ProductionObservation(harness, 22, 42);
  const DiffusionStepResult second =
      harness.runtime.Step(MakeState(2.0f), MakeConditioning(6.0f), second_identity);
  CHECK_STATUS(second.status, DiffusionStatus::ACTION);
  CHECK_EQ(second.search_start_frame, 0);
  CHECK_EQ(second.phase_lead, 10);
  CHECK_EQ(second.phase_tick, SourceTick{53});   // origin 41 + matched frame 2 + lead 10
  CHECK_EQ(second.reference_frame, SourceTick{12});
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(second, second_identity), &error));

  // The phase reached is now 12, so the next walk starts at 12 - 10 = 2: the search-back is the
  // configured ten frames, not one.
  const ObservationIdentity third_identity = ProductionObservation(harness, 23, 43);
  const DiffusionStepResult third =
      harness.runtime.Step(MakeState(3.0f), MakeConditioning(6.0f), third_identity);
  CHECK_STATUS(third.status, DiffusionStatus::ACTION);
  CHECK_EQ(third.search_start_frame, 2);
  CHECK_EQ(third.phase_lead, 10);
  CHECK_EQ(third.control_frame, SourceTick{2});
  CHECK_EQ(third.measured_frame, static_cast<int>(third.reference_frame) - 10);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(third, third_identity), &error));

  // A stopped pose holds the phase, and the configured lead still asks for a pose ten frames ahead.
  const ObservationIdentity held_identity = ProductionObservation(harness, 24, 44);
  const DiffusionStepResult held =
      harness.runtime.Step(MakeState(8.0f), MakeConditioning(6.0f), held_identity);
  CHECK_STATUS(held.status, DiffusionStatus::ACTION);
  CHECK_EQ(held.phase_lead, 10);
  CHECK_EQ(held.search_start_frame, std::max(0, static_cast<int>(third.phase_tick - 41) - 10));
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(held, held_identity), &error));
}

void PhaseLockBreakForcesOneFrameAfterTheConfiguredTicks()
{
  // One scripted run: ticks 41 and 42 start the guidance clock and settle the executed frame on
  // reference frame 6, which is phase 47 with the origin at tick 41 (the pose of frame 5 plus the
  // configured lead of one).  `poses` is then stepped one control tick each; `phases` receives the
  // phase of every one of those ticks and `forced` the forced-advance counter the last tick
  // reported.
  const auto scripted_run = [](int lock_ticks, const std::vector<float>& poses,
                               std::vector<SourceTick>* phases, std::uint64_t* forced,
                               std::string* error) -> bool {
    Harness harness;
    harness.config.zero_fill_history = true;
    harness.config.phase_selection = true;
    harness.config.phase_lock_break_ticks = lock_ticks;
    if (!harness.Init(error)) return false;
    const x2::d5::GuidanceReference reference = MakeGuidanceReference(40);
    const x2::d5::GuidanceAlignment alignment = MakeGuidanceAlignment();
    if (!harness.runtime.BeginBootstrap(error)) return false;
    error->clear();
    if (!harness.runtime.BeginGuidance(&reference, &alignment, error)) return false;
    WarmupReport report;
    if (!harness.runtime.Warmup(MakeState(2.0f), MakeConditioning(5.0f),
                                MakeObservation(20, 40, harness.clock.micros), &report, error)) {
      return false;
    }
    if (!harness.runtime.Activate(error)) return false;
    phases->clear();
    *forced = 0;
    for (std::size_t index = 0; index < 2 + poses.size(); ++index) {
      const SourceTick tick = 41 + static_cast<SourceTick>(index);
      const float marker = index < 2 ? (index == 0 ? 2.0f : 5.0f) : poses[index - 2];
      const ObservationIdentity identity =
          ProductionObservation(harness, 21 + index, tick);
      const DiffusionStepResult result =
          harness.runtime.Step(MakeState(marker), MakeConditioning(6.0f), identity);
      if (result.status != DiffusionStatus::ACTION) return false;
      if (index >= 2) phases->push_back(result.phase_tick);
      *forced = result.phase_forced_advances;
      if (!harness.runtime.Acknowledge(MakeActionReceipt(result, identity), error)) return false;
    }
    return true;
  };

  std::string error;
  std::vector<SourceTick> phases;
  std::uint64_t forced = 0;

  // The default 0 disables the lock break: a pose that stops matching a later frame parks the
  // phase for every one of the twelve ticks, exactly as before the key existed.
  CHECK(scripted_run(0, std::vector<float>(12, 5.0f), &phases, &forced, &error));
  CHECK_EQ(phases.size(), std::size_t{12});
  for (const SourceTick phase : phases) CHECK_EQ(phase, SourceTick{47});
  CHECK_EQ(forced, std::uint64_t{0});

  // Five parked ticks reach the configured bound: the fourth tick is still parked and the fifth
  // forces the executed frame forward by exactly one.
  CHECK(scripted_run(5, std::vector<float>(5, 5.0f), &phases, &forced, &error));
  CHECK_EQ(phases[3], SourceTick{47});
  CHECK_EQ(phases[4], SourceTick{48});
  CHECK_EQ(forced, std::uint64_t{1});

  // The bound repeats on the forced frame, and the phase never moves backwards: the four ticks
  // after a forced advance hold its frame, and the fifth advances again.
  CHECK(scripted_run(5, std::vector<float>(12, 5.0f), &phases, &forced, &error));
  for (std::size_t index = 1; index < phases.size(); ++index) {
    CHECK(phases[index] >= phases[index - 1]);
  }
  CHECK_EQ(phases[4], SourceTick{48});
  CHECK_EQ(phases[9], SourceTick{49});
  CHECK_EQ(forced, std::uint64_t{2});

  // The forced step stops at the last reference frame (origin 41 + frame 39 = 80): the pose walks
  // the phase to that frame and the bound cannot move it one frame further.
  CHECK(scripted_run(5, std::vector<float>(8, 39.0f), &phases, &forced, &error));
  CHECK_EQ(phases.size(), std::size_t{8});
  for (const SourceTick phase : phases) CHECK(phase <= SourceTick{80});
  CHECK_EQ(phases.back(), SourceTick{80});
  CHECK_EQ(forced, std::uint64_t{0});
}

void DecodeExtraLeadRowsMovesOnlyTheDecodedLatent()
{
  // The facts one scripted engagement reports for the tick whose decode the key moves.
  struct DecodeFacts
  {
    SourceTick plan_source_tick{0};
    int selected_row{-1};
    int decode_row{-1};
    SourceTick phase_tick{0};
    int measured_frame{-1};
    int search_start_frame{-1};
    RawLatent decoded_latent{};
  };

  // One scripted run over the 40-frame reference: ticks 41 and 42 start the guidance clock and
  // settle the executed frame on reference frame 6, which is phase 47 with the origin at tick 41
  // (the pose of frame 5 plus the lead of one).  The third tick is the one whose decode `extra`
  // moves.  Nothing else of the engagement depends on the key, so the runs are comparable tick by
  // tick.
  const auto scripted_run = [](int extra, DecodeFacts* facts, std::string* error) -> bool {
    Harness harness;
    harness.config.zero_fill_history = true;
    harness.config.phase_selection = true;
    harness.config.decode_extra_lead_rows = extra;
    if (!harness.Init(error)) return false;
    const x2::d5::GuidanceReference reference = MakeGuidanceReference(40);
    const x2::d5::GuidanceAlignment alignment = MakeGuidanceAlignment();
    if (!harness.runtime.BeginBootstrap(error)) return false;
    error->clear();
    if (!harness.runtime.BeginGuidance(&reference, &alignment, error)) return false;
    WarmupReport report;
    if (!harness.runtime.Warmup(MakeState(2.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, error)) {
      return false;
    }
    if (!harness.runtime.Activate(error)) return false;
    for (int index = 0; index < 3; ++index) {
      const SourceTick tick = 41 + static_cast<SourceTick>(index);
      const float marker = index == 0 ? 2.0f : 5.0f;
      const ObservationIdentity identity =
          ProductionObservation(harness, static_cast<SampleId>(21 + index), tick);
      const DiffusionStepResult result =
          harness.runtime.Step(MakeState(marker), MakeConditioning(6.0f), identity);
      if (result.status != DiffusionStatus::ACTION) return false;
      if (index == 2) {
        facts->plan_source_tick = result.provenance.source_tick;
        facts->selected_row = result.selected_row;
        facts->decode_row = result.decode_row;
        facts->phase_tick = result.phase_tick;
        facts->measured_frame = result.measured_frame;
        facts->search_start_frame = result.search_start_frame;
        facts->decoded_latent = harness.decoded_latents.back();
      }
      if (!harness.runtime.Acknowledge(MakeActionReceipt(result, identity), error)) return false;
    }
    return true;
  };

  std::string error;
  DecodeFacts plain;
  DecodeFacts lead_two;
  DecodeFacts clamped;

  // The default 0 decodes the scheduled row: the decoded row is the row the pose selection chose,
  // and the latent handed to the decoder is exactly that row's latent.
  CHECK(scripted_run(0, &plain, &error));
  CHECK_EQ(plain.decode_row, plain.selected_row);
  CHECK(plain.selected_row >= 0 && plain.selected_row < kPlanRows);
  for (int column = 0; column < kLatentDim; ++column) {
    CHECK(plain.decoded_latent[static_cast<std::size_t>(column)] ==
          ExpectedRawLatent(plain.plan_source_tick, plain.selected_row, column));
  }

  // Two extra rows move the decoded row and only the decoded row: the scheduled row, the phase and
  // the matched frame are the ones the default run reported.
  CHECK(scripted_run(2, &lead_two, &error));
  CHECK_EQ(lead_two.selected_row, plain.selected_row);
  CHECK_EQ(lead_two.decode_row, plain.selected_row + 2);
  CHECK_EQ(lead_two.phase_tick, plain.phase_tick);
  CHECK_EQ(lead_two.measured_frame, plain.measured_frame);
  CHECK_EQ(lead_two.search_start_frame, plain.search_start_frame);
  for (int column = 0; column < kLatentDim; ++column) {
    CHECK(lead_two.decoded_latent[static_cast<std::size_t>(column)] ==
          ExpectedRawLatent(lead_two.plan_source_tick, lead_two.selected_row + 2, column));
  }

  // A large lead is clamped to the last row of the plan, so the decoded latent always exists, and
  // the phase facts are still those of the unshifted run.
  CHECK(scripted_run(100, &clamped, &error));
  CHECK_EQ(clamped.selected_row, plain.selected_row);
  CHECK_EQ(clamped.decode_row, kPlanRows - 1);
  CHECK_EQ(clamped.phase_tick, plain.phase_tick);
  CHECK_EQ(clamped.measured_frame, plain.measured_frame);
  for (int column = 0; column < kLatentDim; ++column) {
    CHECK(clamped.decoded_latent[static_cast<std::size_t>(column)] ==
          ExpectedRawLatent(clamped.plan_source_tick, kPlanRows - 1, column));
  }
}

void ReferenceCurrentRowReplacesTheMeasuredPose()
{
  // One scripted run; returns the packed root of the window's current row, and reports the
  // reference frame index the request itself selected.
  const auto current_row_root = [](bool from_reference, int base, int clip_frames, float* frame_out,
                                   std::string* error) -> float {
    Harness harness;
    harness.config.zero_fill_history = true;
    harness.config.phase_selection = true;
    harness.config.phase_lead_rows = 10;
    harness.config.current_state_from_reference = from_reference;
    harness.config.reference_frame_base = base;
    if (!harness.Init(error)) return -1.0f;
    const x2::d5::GuidanceReference reference = MakeGuidanceReference(clip_frames);
    const x2::d5::GuidanceAlignment alignment = MakeGuidanceAlignment();
    if (!harness.runtime.BeginBootstrap(error)) return -1.0f;
    error->clear();
    if (!harness.runtime.BeginGuidance(&reference, &alignment, error)) return -1.0f;
    WarmupReport report;
    if (!harness.runtime.Warmup(MakeState(2.0f), MakeConditioning(5.0f),
                                MakeObservation(20, 40, harness.clock.micros), &report, error)) {
      return -1.0f;
    }
    if (!harness.runtime.Activate(error)) return -1.0f;
    const ObservationIdentity identity = ProductionObservation(harness, 21, 41);
    const DiffusionStepResult step =
        harness.runtime.Step(MakeState(2.0f), MakeConditioning(6.0f), identity);
    if (step.status != DiffusionStatus::ACTION || harness.executor.submitted.empty()) return -1.0f;
    *frame_out = static_cast<float>(step.reference_frame);
    return harness.executor.submitted.back().clean_tokens[static_cast<std::size_t>(x2::d5::kCurrentRow)][0];
  };

  std::string error;
  float injected_frame = -1.0f;
  float measured_frame = -1.0f;
  const float with_option = current_row_root(true, 0, 40, &injected_frame, &error);
  CHECK(with_option >= 0.0f);
  CHECK(std::abs(with_option - injected_frame) < 1e-6f);  // the reference frame's own marker
  CHECK(std::abs(with_option - 2.0f) > 1e-3f);           // and not the measured pose
  const float without_option = current_row_root(false, 0, 40, &measured_frame, &error);
  CHECK(std::abs(without_option - 2.0f) < 1e-6f);  // the measured pose, as before this option
  // The option rewrites the current row only: it does not move the phase the request selected.
  CHECK(std::abs(injected_frame - measured_frame) < 1e-6f);
  // The timeline base shifts the whole guidance frame index, so the current row and the keyframes land
  // on the frame after an injected history instead of the clip's opening.
  float shifted_frame = -1.0f;
  const float shifted = current_row_root(true, 108, 200, &shifted_frame, &error);
  CHECK(shifted >= 0.0f);
  CHECK(std::abs((shifted - with_option) - 108.0f) < 1e-3f);
  // `reference_frame` keeps its documented origin-relative meaning (0 is the first frame of the
  // engagement, so `reference_frame - measured_frame` stays the lead), so the base moves the clip
  // frame the window refers to without moving the plot conventions.
  CHECK(std::abs(shifted_frame - injected_frame) < 1e-6f);
}

void AbsentRowNoiseFillSparesFilledRows()
{
  // Counts the past rows the request marked not-clean, after driving `receipts` accepted actions.
  const auto cleared = [](bool absent_only, int receipts, std::string* error) -> int {
    Harness harness;
    harness.config.zero_fill_history = true;
    harness.config.noise_fill_absent_history = absent_only;
    if (!harness.Init(error)) return -1;
    if (!harness.runtime.BeginBootstrap(error)) return -1;
    error->clear();
    WarmupReport report;
    if (!harness.runtime.Warmup(MakeState(2.0f), MakeConditioning(5.0f),
                                MakeObservation(20, 40, harness.clock.micros), &report, error)) {
      return -1;
    }
    if (!harness.runtime.Activate(error)) return -1;
    for (int index = 0; index < receipts; ++index) {
      const ObservationIdentity identity = ProductionObservation(harness, 21 + index, 41 + index);
      const DiffusionStepResult step =
          harness.runtime.Step(MakeState(2.0f), MakeConditioning(6.0f), identity);
      if (step.status != DiffusionStatus::ACTION) return -1;
      if (!harness.runtime.Acknowledge(MakeActionReceipt(step, identity), error)) return -1;
    }
    if (harness.executor.submitted.empty()) return -1;
    const PlannerRequest& request = harness.executor.submitted.back();
    int count = 0;
    for (int row = 0; row < static_cast<int>(x2::d5::kCurrentRow); ++row) {
      if (request.clean_mask.state_clean[static_cast<std::size_t>(row)] == 0u) ++count;
    }
    return count;
  };

  std::string error;
  // Without the option an absent row carries the exact raw-zero token, which the packer marks clean.
  CHECK_EQ(cleared(false, 0, &error), 0);
  // With it, every absent row is noise instead: all eight are masked out of the request.
  CHECK_EQ(cleared(true, 0, &error), 8);
  // A committed pair lands one accepted action later, because the request is built before the receipt
  // for the action it dispatches arrives.  So each further accepted action turns one absent row into
  // the real history: eight cleared, then seven, then six.
  CHECK_EQ(cleared(true, 1, &error), 8);
  CHECK_EQ(cleared(true, 2, &error), 7);
  CHECK_EQ(cleared(true, 3, &error), 6);
  // Rows the receipts fill stay real in every later request, not only the newest one.
  CHECK_EQ(cleared(false, 1, &error), 0);
  CHECK_EQ(cleared(false, 3, &error), 0);
}

void PhaseSelectionSearchesTheWholeWindow()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.phase_selection = true;
  std::string error;
  CHECK(harness.Init(&error));

  x2::d5::GuidanceReference reference = MakeGuidanceReference(40);
  reference.frames[8] = MakeState(2.4f);
  const x2::d5::GuidanceAlignment alignment = MakeGuidanceAlignment();
  CHECK(harness.runtime.BeginBootstrap(&error));
  error.clear();
  CHECK(harness.runtime.BeginGuidance(&reference, &alignment, &error));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(2.4f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));

  const ObservationIdentity first_identity = ProductionObservation(harness, 21, 41);
  const DiffusionStepResult first =
      harness.runtime.Step(MakeState(2.4f), MakeConditioning(6.0f), first_identity);
  CHECK_STATUS(first.status, DiffusionStatus::ACTION);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(first, first_identity), &error));

  const ObservationIdentity second_identity = ProductionObservation(harness, 22, 42);
  const DiffusionStepResult second =
      harness.runtime.Step(MakeState(2.4f), MakeConditioning(6.0f), second_identity);
  CHECK_STATUS(second.status, DiffusionStatus::ACTION);
  CHECK_EQ(second.search_start_frame, 0);
  CHECK_EQ(second.measured_frame, 8);
  CHECK_EQ(second.reference_frame, 9);
  CHECK_EQ(second.phase_lead, 1);
  // A forward jump executes a LATER plan row, not the plan's anchor row: the command is a genuine
  // forward target.  In the frozen case the selected frame maps behind the plan's first row, clamps
  // to 0, and the command becomes "stay where you are".
  CHECK(second.selected_row > 0);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(second, second_identity), &error));
}

void GuidedEngagementConditionsClockAndEndpoint()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  std::string error;
  CHECK(harness.Init(&error));

  const x2::d5::GuidanceReference reference = MakeGuidanceReference(40);
  const x2::d5::GuidanceAlignment alignment = MakeGuidanceAlignment();

  // A guided engagement requires the zero-filled start and an owned reference and alignment.
  Harness pair_harness;
  CHECK(pair_harness.Init(&error));
  error.clear();
  CHECK(!pair_harness.runtime.BeginGuidance(&reference, &alignment, &error));
  CHECK(error.find("zero-filled") != std::string::npos);
  error.clear();
  CHECK(!pair_harness.runtime.BeginGuidance(nullptr, &alignment, &error));
  CHECK(!error.empty());

  CHECK(harness.runtime.BeginBootstrap(&error));
  error.clear();
  CHECK(harness.runtime.BeginGuidance(&reference, &alignment, &error));
  CHECK(harness.runtime.guidance_active());
  CHECK(!harness.runtime.guidance_clock_started());
  CHECK_EQ(harness.runtime.guidance_reference_frames(), 40);
  CHECK_EQ(harness.runtime.guidance_frame_index(40), 0);
  CHECK_EQ(harness.runtime.guidance_frame_index(9999), 0);  // preparation is always frame zero
  CHECK(!harness.runtime.guidance_endpoint_reached());

  // The discarded warmup already carries the frame-zero keyframes: no preparation request may
  // run without the selected constraints.
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});
  const PlannerRequest warmup_request = harness.executor.submitted[0];
  CHECK(warmup_request.guidance_mode == x2::d5::DiffusionTaskMode::KEYFRAME_INPAINTING);
  CHECK_EQ(warmup_request.clean_mask.state_clean[x2::d5::kKeyframeNearRow], 1);
  CHECK_EQ(warmup_request.clean_mask.state_clean[x2::d5::kKeyframeFarRow], 1);
  CHECK_EQ(warmup_request.clean_mask.latent_clean[x2::d5::kKeyframeNearRow], 0);
  CHECK_EQ(warmup_request.clean_mask.latent_clean[x2::d5::kKeyframeFarRow], 0);
  CHECK(warmup_request.clean_tokens[x2::d5::kKeyframeNearRow][0] == 16.0f);
  CHECK(warmup_request.clean_tokens[x2::d5::kKeyframeFarRow][0] == 30.0f);

  // After the first planner request an install is refused: the conditioning is already fixed.
  error.clear();
  CHECK(!harness.runtime.BeginGuidance(&reference, &alignment, &error));
  CHECK(error.find("before warmup") != std::string::npos);

  CHECK(harness.runtime.Activate(&error));
  const ObservationIdentity first_identity = ProductionObservation(harness, 21, 41);
  const DiffusionStepResult first =
      harness.runtime.Step(MakeState(60.0f), MakeConditioning(6.0f), first_identity);
  CHECK_STATUS(first.status, DiffusionStatus::ACTION);
  CHECK(harness.executor.submitted[1].clean_tokens[x2::d5::kKeyframeNearRow][0] == 16.0f);
  CHECK(!harness.runtime.guidance_clock_started());
  // The manager commits the first guided action: its own control tick becomes the origin.
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(first, first_identity), &error));
  CHECK(harness.runtime.guidance_clock_started());
  CHECK_EQ(harness.runtime.guidance_clock_origin(), 41);
  CHECK_EQ(harness.runtime.guidance_frame_index(41), 0);
  CHECK_EQ(harness.runtime.guidance_frame_index(43), 2);

  // Active ticks advance the reference from the control tick, and each request names its own
  // f+16 and f+30 frames.
  const ObservationIdentity second_identity = ProductionObservation(harness, 22, 42);
  const DiffusionStepResult second =
      harness.runtime.Step(MakeState(61.0f), MakeConditioning(6.0f), second_identity);
  CHECK_STATUS(second.status, DiffusionStatus::ACTION);
  CHECK(harness.executor.submitted[2].clean_tokens[x2::d5::kKeyframeNearRow][0] == 17.0f);
  CHECK(harness.executor.submitted[2].clean_tokens[x2::d5::kKeyframeFarRow][0] == 31.0f);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(second, second_identity), &error));

  for (int frame_index = 2; frame_index <= 24; ++frame_index) {
    const SourceTick tick = 41 + static_cast<SourceTick>(frame_index);
    const ObservationIdentity identity =
        ProductionObservation(harness, 22 + static_cast<SampleId>(frame_index), tick);
    const std::size_t submissions_before = harness.executor.submitted.size();
    const DiffusionStepResult step =
        harness.runtime.Step(MakeState(62.0f), MakeConditioning(6.0f), identity);
    if (frame_index < 24) {
      CHECK_STATUS(step.status, DiffusionStatus::ACTION);
      CHECK_EQ(harness.executor.submitted.size(), submissions_before + 1);
      const PlannerRequest built = harness.executor.submitted.back();
      CHECK(built.guidance_mode == x2::d5::DiffusionTaskMode::KEYFRAME_INPAINTING);
      CHECK(built.clean_tokens[x2::d5::kKeyframeNearRow][0] ==
            static_cast<float>(frame_index + static_cast<int>(x2::d5::kKeyframeNearOffset)));
      const bool far_in_range =
          frame_index + static_cast<int>(x2::d5::kKeyframeFarOffset) <
          static_cast<int>(reference.frames.size());
      CHECK_EQ(built.clean_mask.state_clean[x2::d5::kKeyframeFarRow], far_in_range ? 1 : 0);
      if (far_in_range) {
        CHECK(built.clean_tokens[x2::d5::kKeyframeFarRow][0] ==
              static_cast<float>(frame_index + static_cast<int>(x2::d5::kKeyframeFarOffset)));
      }
      CHECK(harness.runtime.Acknowledge(MakeActionReceipt(step, identity), &error));
      continue;
    }
    // f+16 is out of range: no new request is built and the accepted guided plan is the only
    // fallback (it was accepted one tick ago with a 32-tick horizon).
    CHECK_STATUS(step.status, DiffusionStatus::ACTION);
    CHECK(harness.runtime.guidance_endpoint_reached());
    CHECK_EQ(harness.executor.submitted.size(), submissions_before);
    CHECK(harness.runtime.Acknowledge(MakeActionReceipt(step, identity), &error));
  }

  // Ending the engagement drops the guided plan: the next tick builds an unguided request again.
  CHECK(harness.runtime.EndGuidance(&error));
  CHECK(!harness.runtime.guidance_active());
  CHECK(!harness.runtime.guidance_endpoint_reached());
  CHECK(!harness.runtime.guidance_clock_started());
  CHECK_EQ(harness.runtime.guidance_frame_index(42), -1);
  const ObservationIdentity unguided_identity = ProductionObservation(harness, 300, 70);
  const DiffusionStepResult unguided =
      harness.runtime.Step(MakeState(70.0f), MakeConditioning(7.0f), unguided_identity);
  CHECK_STATUS(unguided.status, DiffusionStatus::ACTION);
  const PlannerRequest unguided_request = harness.executor.submitted.back();
  CHECK(unguided_request.guidance_mode == x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);
  CHECK_EQ(unguided_request.clean_mask.state_clean[x2::d5::kKeyframeNearRow], 0);
  CHECK_EQ(unguided_request.clean_mask.state_clean[x2::d5::kKeyframeFarRow], 0);
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(unguided, unguided_identity), &error));
  CHECK(harness.runtime.Shutdown(&error));
}

void GuidedRequestThroughSpawnedWorker(const std::string& fixture_path,
                                       const std::string& channel_path)
{
  if (fixture_path.empty()) return;  // the required-argument failure is reported once above
  std::string error;
  x2::d5::PlannerWorkerBootParams params;
  params.executable_path = fixture_path;
  params.request_channel_path = channel_path + ".g";
  params.verified_denoiser_bytes = FixtureAssetBytes();
  params.ready_timeout_ms = 5000;
  params.shutdown_timeout_ms = 1000;
  params.terminate_grace_ms = 200;
  SpawnedPlannerExecutor executor(params);
  const bool started = executor.Start(&error);
  if (!started) {
    std::cerr << "FAIL: guided worker start failed: " << error << "\n";
    ++failures;
    return;
  }
  CHECK(executor.worker_alive());

  PlannerRequest request = MakeExecutorRequest(3, 500);
  request.alpha_bars = MakeConfig().alpha_bars;
  request.guidance_mode = x2::d5::DiffusionTaskMode::KEYFRAME_INPAINTING;
  for (int row = 0; row <= kCurrentRow; ++row) request.clean_mask.state_clean[row] = 1;
  for (int row = 0; row < kPastSteps; ++row) request.clean_mask.latent_clean[row] = 1;
  request.clean_mask.state_clean[x2::d5::kKeyframeNearRow] = 1;
  request.clean_tokens[x2::d5::kKeyframeNearRow][0] = 4.5f;
  request.clean_tokens[x2::d5::kKeyframeNearRow][kStateDim - 1] = -1.5f;
  request.clean_mask.state_clean[x2::d5::kKeyframeFarRow] = 1;
  request.clean_tokens[x2::d5::kKeyframeFarRow][2] = 8.25f;
  CHECK(executor.Submit(request, &error));

  std::vector<PlannerResult> results;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (results.empty() && std::chrono::steady_clock::now() < deadline) {
    CHECK(executor.Poll(&results, &error));
    if (results.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK_EQ(results.size(), std::size_t{1});
  if (!results.empty()) {
    const PlannerResult& result = results.back();
    CHECK(result.success);
    // The fixed keyframe state slices survive the whole round trip; their latent slices stay
    // generated (the fixture writes a non-zero generated block for every future row).
    CHECK(result.tokens[x2::d5::kKeyframeNearRow][0] == 4.5f);
    CHECK(result.tokens[x2::d5::kKeyframeNearRow][kStateDim - 1] == -1.5f);
    CHECK(result.tokens[x2::d5::kKeyframeFarRow][2] == 8.25f);
    CHECK(result.tokens[x2::d5::kKeyframeNearRow][kStateDim] != -0.5f);
  }

  // A guided mask that fixes a generated future latent row is refused by the worker's own
  // request validation, so the sampler can never be asked to fix one.
  PlannerRequest bad = MakeExecutorRequest(4, 501);
  bad.alpha_bars = request.alpha_bars;
  bad.guidance_mode = x2::d5::DiffusionTaskMode::KEYFRAME_INPAINTING;
  bad.clean_mask = request.clean_mask;
  bad.clean_mask.latent_clean[x2::d5::kKeyframeNearRow] = 1;
  CHECK(executor.Submit(bad, &error));
  results.clear();
  const auto bad_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (results.empty() && std::chrono::steady_clock::now() < bad_deadline) {
    CHECK(executor.Poll(&results, &error));
    if (results.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK_EQ(results.size(), std::size_t{1});
  if (!results.empty()) {
    CHECK(!results.back().success);
    CHECK(results.back().error.find("latent") != std::string::npos);
  }

  CHECK(executor.RequestShutdown(&error));
  CHECK(executor.closed());
  CHECK(!executor.worker_alive());
}

/// One structurally valid velocity spec for the spawned worker.  The fixture sampler ignores the
/// guidance; this mode only has to reach the worker's own request validation.
x2::d5::VelocityGuidanceSpec WorkerVelocitySpec()
{
  x2::d5::VelocityGuidanceSpec spec;
  spec.active = true;
  spec.goal_ch = {0.5f, 0.0f};
  spec.mean = {0.0f, 0.0f};
  spec.std = {1.0f, 1.0f};
  spec.strength = 0.5f;
  spec.first_row = x2::d5::kCurrentRow + 1;
  spec.last_row = x2::d5::kWindowRows - 1;
  return spec;
}

/// The fixture's `ValidateRequestCleanMask` is a link-substituted test double: it must judge every
/// mask exactly as production does, or the spawned-worker cases test a contract the controller
/// does not have.  Every case in tests/diffusion_clean_mask_cases.h is sent to the real fixture
/// process here; the numerics suite sends the same list to production.  A divergence in either
/// acceptance or error text fails one side.
void VelocityCleanMaskParityThroughSpawnedWorker(const std::string& fixture_path,
                                                 const std::string& channel_path)
{
  if (fixture_path.empty()) return;  // the required-argument failure is reported once above
  std::string error;
  x2::d5::PlannerWorkerBootParams params;
  params.executable_path = fixture_path;
  params.request_channel_path = channel_path + ".v";
  params.verified_denoiser_bytes = FixtureAssetBytes();
  params.ready_timeout_ms = 5000;
  params.shutdown_timeout_ms = 1000;
  params.terminate_grace_ms = 200;
  SpawnedPlannerExecutor executor(params);
  if (!executor.Start(&error)) {
    std::cerr << "FAIL: clean-mask parity worker start failed: " << error << "\n";
    ++failures;
    return;
  }
  CHECK(executor.worker_alive());

  PlannerRequest base = MakeExecutorRequest(30, 600);
  base.alpha_bars = MakeConfig().alpha_bars;
  int index = 0;
  for (const x2_clean_mask_cases::Case& mask_case : x2_clean_mask_cases::AllCases()) {
    PlannerRequest request = base;
    request.request_id = 40 + static_cast<x2::d5::RequestId>(index);
    request.source_tick = 700 + static_cast<SourceTick>(index);
    request.valid_from_tick = request.source_tick;
    request.valid_until_tick = request.source_tick + static_cast<SourceTick>(kFutureSteps);
    request.guidance_mode = mask_case.mode;
    request.clean_mask = mask_case.mask;
    if (mask_case.mode == x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE)
      request.velocity_guidance = WorkerVelocitySpec();
    if (!executor.Submit(request, &error)) {
      std::cerr << "FAIL: clean-mask parity submit failed for " << mask_case.name << ": " << error
                << "\n";
      ++failures;
      ++index;
      continue;
    }
    std::vector<PlannerResult> results;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (results.empty() && std::chrono::steady_clock::now() < deadline) {
      CHECK(executor.Poll(&results, &error));
      if (results.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK_EQ(results.size(), std::size_t{1});
    if (results.size() == 1) {
      CHECK_EQ(results.back().success, mask_case.accepted);
      if (!mask_case.accepted) {
        CHECK(results.back().error == mask_case.error);
        if (results.back().error != mask_case.error) {
          std::cerr << "FAIL: " << mask_case.name << " refusal changed: got \""
                    << results.back().error << "\" expected \"" << mask_case.error << "\"\n";
        }
      }
    }
    ++index;
  }

  CHECK(executor.RequestShutdown(&error));
  CHECK(executor.closed());
  CHECK(!executor.worker_alive());
}

void GuidedEngagementRejectsAStaleCompletion()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  std::string error;
  CHECK(harness.Init(&error));
  const x2::d5::GuidanceReference reference = MakeGuidanceReference(40);
  const x2::d5::GuidanceAlignment alignment = MakeGuidanceAlignment();
  CHECK(harness.runtime.BeginBootstrap(&error));
  CHECK(harness.runtime.BeginGuidance(&reference, &alignment, &error));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));

  harness.executor.auto_complete = false;
  const DiffusionStepResult submitted = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), ProductionObservation(harness, 21, 41));
  CHECK_STATUS(submitted.status, DiffusionStatus::WAITING_FOR_PLAN);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{2});
  const PlannerRequest old_request = harness.executor.submitted.back();
  CHECK(old_request.guidance_mode == x2::d5::DiffusionTaskMode::KEYFRAME_INPAINTING);

  // The engagement ends while its request is still in flight.
  CHECK(harness.runtime.EndGuidance(&error));
  CHECK(!harness.runtime.guidance_active());
  harness.executor.Complete(old_request, FakeExecutor::MakePlannerResult(old_request));
  std::vector<PlannerResult> polled;
  CHECK(harness.runtime.Poll(&polled, &error));
  CHECK_EQ(polled.size(), std::size_t{1});

  // The stale result is not a plan: this tick submits an unguided request and no action comes
  // from the old guided plan.
  const std::size_t submissions_before = harness.executor.submitted.size();
  const DiffusionStepResult next = harness.runtime.Step(
      MakeState(61.0f), MakeConditioning(6.0f), ProductionObservation(harness, 22, 42));
  CHECK_STATUS(next.status, DiffusionStatus::WAITING_FOR_PLAN);
  CHECK_EQ(harness.executor.submitted.size(), submissions_before + 1);
  CHECK(harness.executor.submitted.back().guidance_mode ==
        x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);
  CHECK_EQ(harness.executor.submitted.back().clean_mask.state_clean[x2::d5::kKeyframeNearRow], 0);
  CHECK(harness.runtime.Shutdown(&error));
}

/// One measured state at a chosen yaw with a chosen world planar velocity.  The engagement frame
/// and the channel goal are functions of exactly these two values.
WorldState YawedState(float yaw, float velocity_x, float velocity_y)
{
  WorldState state = MakeState(50.0f);
  state.root_quaternion_wxyz = {std::cos(0.5f * yaw), 0.0f, 0.0f, std::sin(0.5f * yaw)};
  state.root_linear_velocity = {velocity_x, velocity_y, 0.0f};
  return state;
}

/// World goal of one direction in a frame of `yaw` at `speed_mps` (0.5 by default):
/// `speed * R_z(yaw) * d0`, expressed in the channel frame of the request packed at `yaw`.
std::array<double, 2> ExpectedChannelGoal(double yaw0, double yaw, double velocity_x,
                                          double velocity_y, const double unit[2],
                                          double speed_mps = 0.5)
{
  const double speed = speed_mps;
  const double goal_x = speed * (std::cos(yaw0) * unit[0] - std::sin(yaw0) * unit[1]);
  const double goal_y = speed * (std::sin(yaw0) * unit[0] + std::cos(yaw0) * unit[1]);
  const double dx = goal_x - velocity_x;
  const double dy = goal_y - velocity_y;
  return {std::cos(yaw) * dx + std::sin(yaw) * dy, -std::sin(yaw) * dx + std::cos(yaw) * dy};
}

void VelocityGuidanceEngagement()
{
  std::string error;
  // The speed and the row range are bounded where the engagement is installed, and the direction
  // must be one of the four the console can send.  The strength is only refused when it is
  // negative or non-finite: its value is the operator's sweep knob.
  Harness bad_strength;
  bad_strength.config.velocity_guidance_strength = -1.0;
  CHECK(bad_strength.Init(&error));
  error.clear();
  CHECK(!bad_strength.runtime.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD, &error));
  CHECK(error.find("strength") != std::string::npos);
  // A large finite strength installs: nothing between the config and the sampler clamps it.
  Harness large_strength;
  large_strength.config.velocity_guidance_strength = 50.0;
  CHECK(large_strength.Init(&error));
  error.clear();
  CHECK(large_strength.runtime.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD, &error));
  Harness bad_speed;
  bad_speed.config.velocity_guidance_speed_mps = 3.5;
  CHECK(bad_speed.Init(&error));
  error.clear();
  CHECK(!bad_speed.runtime.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD, &error));
  Harness bad_rows;
  bad_rows.config.velocity_guidance_first_row = x2::d5::kCurrentRow;
  CHECK(bad_rows.Init(&error));
  error.clear();
  CHECK(!bad_rows.runtime.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD, &error));
  CHECK(error.find("rows") != std::string::npos);

  const x2::d5::GuidanceReference reference = MakeGuidanceReference(40);
  const x2::d5::GuidanceAlignment alignment = MakeGuidanceAlignment();

  Harness harness;
  CHECK(harness.Init(&error));
  error.clear();
  CHECK(!harness.runtime.BeginVelocityGuidance(static_cast<x2::d5::VelocityGuidanceDirection>(9), &error));
  CHECK(!error.empty());
  error.clear();
  CHECK(!harness.runtime.SetVelocityGuidanceDirection(x2::d5::VelocityGuidanceDirection::LEFT, &error));
  CHECK(error.find("no root-velocity") != std::string::npos);

  // A velocity engagement owns the first planner request of the episode, exactly like the keyframe
  // engagement, and it owns the mode on its own: no reference, no keyframe rows.
  CHECK(harness.Bootstrap(8, 10));
  CHECK(harness.runtime.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD, &error));
  CHECK(harness.runtime.velocity_guidance_active());
  CHECK(!harness.runtime.guidance_active());
  // The two engagement overlays are mutually exclusive in both directions.
  error.clear();
  CHECK(!harness.runtime.BeginGuidance(&reference, &alignment, &error));
  CHECK(error.find("root-velocity") != std::string::npos);
  Harness keyframe;
  keyframe.config.zero_fill_history = true;
  CHECK(keyframe.Init(&error));
  CHECK(keyframe.runtime.BeginBootstrap(&error));
  CHECK(keyframe.runtime.BeginGuidance(&reference, &alignment, &error));
  error.clear();
  CHECK(!keyframe.runtime.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD, &error));
  CHECK(error.find("keyframe") != std::string::npos);
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});
  const PlannerRequest first = harness.executor.submitted[0];
  CHECK(first.guidance_mode == x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE);
  CHECK(first.velocity_guidance.active);
  CHECK_EQ(first.velocity_guidance.first_row, x2::d5::kCurrentRow + 1);
  CHECK_EQ(first.velocity_guidance.last_row, x2::d5::kWindowRows - 1);
  // The cost section is the packer's own statistics of the two planar root channels (0 and 1 here).
  CHECK(first.velocity_guidance.mean[0] == 0.0f);
  CHECK(first.velocity_guidance.std[1] == 1.0f);
  // The config default strength keeps both samplers unguided, and no keyframe row is fixed.
  CHECK(first.velocity_guidance.strength == 0.0f);
  for (int row = 0; row <= x2::d5::kCurrentRow; ++row)
    CHECK_EQ(first.clean_mask.state_clean[row], 1);
  CHECK_EQ(first.clean_mask.state_clean[x2::d5::kKeyframeNearRow], 0);
  // The latent slice of the current row stays generated: the sampler produces it.
  CHECK_EQ(first.clean_mask.latent_clean[x2::d5::kCurrentRow], 0);

  // First request: yaw0 = 0 and the measured velocity is (5, 0, 0), so the forward 0.5 m/s goal is
  // (-4.5, 0) in the channel frame.
  const double forward[2] = {1.0, 0.0};
  const std::array<double, 2> first_goal = ExpectedChannelGoal(0.0, 0.0, 5.0, 0.0, forward);
  CHECK(std::fabs(first.velocity_guidance.goal_ch[0] - first_goal[0]) <= 1.0e-5);
  CHECK(std::fabs(first.velocity_guidance.goal_ch[1] - first_goal[1]) <= 1.0e-5);

  // Second request at a 90-degree yaw and a different measured velocity.  The world goal stays
  // fixed (the frame is latched), the channel goal follows the frame the window was packed in.
  CHECK(harness.runtime.Activate(&error));
  const double yaw = 0.5 * 3.14159265358979323846;
  const WorldState yawed = YawedState(static_cast<float>(yaw), 1.0f, 0.0f);
  const ObservationIdentity second_identity = ProductionObservation(harness, 21, 41);
  const DiffusionStepResult second =
      harness.runtime.Step(yawed, MakeConditioning(6.0f), second_identity);
  CHECK_STATUS(second.status, DiffusionStatus::ACTION);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{2});
  const PlannerRequest second_request = harness.executor.submitted[1];
  CHECK(second_request.guidance_mode == x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE);
  const std::array<double, 2> second_goal = ExpectedChannelGoal(0.0, yaw, 1.0, 0.0, forward);
  CHECK(std::fabs(second_request.velocity_guidance.goal_ch[0] - second_goal[0]) <= 1.0e-4);
  CHECK(std::fabs(second_request.velocity_guidance.goal_ch[1] - second_goal[1]) <= 1.0e-4);

  // Retargeting moves the goal inside the latched frame: left at yaw0 = 0 is world +y.
  CHECK(harness.runtime.SetVelocityGuidanceDirection(x2::d5::VelocityGuidanceDirection::LEFT, &error));
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(second, second_identity), &error));
  const ObservationIdentity third_identity = ProductionObservation(harness, 22, 42);
  const DiffusionStepResult third =
      harness.runtime.Step(yawed, MakeConditioning(6.0f), third_identity);
  CHECK_STATUS(third.status, DiffusionStatus::ACTION);
  const PlannerRequest third_request = harness.executor.submitted.back();
  CHECK(third_request.guidance_mode == x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE);
  const double left[2] = {0.0, 1.0};
  const std::array<double, 2> third_goal = ExpectedChannelGoal(0.0, yaw, 1.0, 0.0, left);
  CHECK(std::fabs(third_request.velocity_guidance.goal_ch[0] - third_goal[0]) <= 1.0e-4);
  CHECK(std::fabs(third_request.velocity_guidance.goal_ch[1] - third_goal[1]) <= 1.0e-4);

  // Ending the engagement clears the mode, the spec and the latch: the next request is unguided.
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(third, third_identity), &error));
  CHECK(harness.runtime.EndVelocityGuidance(&error));
  CHECK(!harness.runtime.velocity_guidance_active());
  const DiffusionStepResult unguided =
      harness.runtime.Step(yawed, MakeConditioning(6.0f), ProductionObservation(harness, 23, 43));
  CHECK_STATUS(unguided.status, DiffusionStatus::ACTION);
  const PlannerRequest unguided_request = harness.executor.submitted.back();
  CHECK(unguided_request.guidance_mode == x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);
  CHECK(!unguided_request.velocity_guidance.active);

  // A new engagement latches a NEW frame: the same direction now yields a different world goal.
  CHECK(harness.runtime.Shutdown(&error));
  Harness second_harness;
  CHECK(second_harness.Init(&error));
  CHECK(second_harness.Bootstrap(8, 10));
  CHECK(second_harness.runtime.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD,
                                                     &error));
  WarmupReport second_report;
  CHECK(second_harness.runtime.Warmup(yawed, MakeConditioning(5.0f),
                                      MakeObservation(20, 40, second_harness.clock.micros),
                                      &second_report, &error));
  const PlannerRequest relatched = second_harness.executor.submitted.at(0);
  const std::array<double, 2> relatched_goal = ExpectedChannelGoal(yaw, yaw, 1.0, 0.0, forward);
  CHECK(std::fabs(relatched.velocity_guidance.goal_ch[0] - relatched_goal[0]) <= 1.0e-4);
  CHECK(std::fabs(relatched.velocity_guidance.goal_ch[1] - relatched_goal[1]) <= 1.0e-4);
  CHECK(second_harness.runtime.Shutdown(&error));
}

/// The a+9 production chain up to the planner request, mirrored on the a+8 case above: a lane
/// entry installs the engagement before the episode starts (`DiffusionOwnerRuntime::BeginBootstrap`
/// followed by `BeginVelocityGuidance`, which is exactly the pair that
/// `DiffusionControllerLane::BeginVelocityBootstrap` performs), and the FIRST planner request of
/// that episode is a velocity request carrying the configured tuning.  The suite cannot link the
/// lane itself (it needs the external D5 closure and ONNX sessions), so this case pins the owner
/// half of the chain and the configuration path that feeds it.
/// A direction key moves only the goal inside the engagement frame: it must not re-latch
/// `velocity_yaw0` to the pose at the moment the key arrives.  The frame is captured by the first
/// planner request of the episode; every later request, including one after a direction change,
/// expresses its goal in that same world frame.
void VelocityGuidanceDirectionChangeKeepsTheLatchedFrame()
{
  std::string error;
  Harness harness;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  CHECK(harness.runtime.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD, &error));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  const x2::d5::DiffusionOwnerRuntime::VelocityEvidence latched =
      harness.runtime.velocity_guidance_evidence();
  CHECK(latched.latched);
  CHECK(std::fabs(latched.yaw0) <= 1.0e-12);
  CHECK(harness.runtime.Activate(&error));

  // The robot turns before the direction key arrives.  RIGHT must be expressed in the latched
  // yaw0 = 0 frame, not in the current 0.75 rad pose.
  const double yaw = 0.75;
  const WorldState turned = YawedState(static_cast<float>(yaw), 1.0f, 0.0f);
  CHECK(harness.runtime.SetVelocityGuidanceDirection(x2::d5::VelocityGuidanceDirection::RIGHT,
                                                     &error));
  const ObservationIdentity second_identity = ProductionObservation(harness, 21, 41);
  const DiffusionStepResult second =
      harness.runtime.Step(turned, MakeConditioning(6.0f), second_identity);
  CHECK_STATUS(second.status, DiffusionStatus::ACTION);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{2});
  const PlannerRequest second_request = harness.executor.submitted[1];
  const double right[2] = {0.0, -1.0};
  const std::array<double, 2> right_goal = ExpectedChannelGoal(0.0, yaw, 1.0, 0.0, right);
  CHECK(std::fabs(second_request.velocity_guidance.goal_ch[0] - right_goal[0]) <= 1.0e-5);
  CHECK(std::fabs(second_request.velocity_guidance.goal_ch[1] - right_goal[1]) <= 1.0e-5);
  const x2::d5::DiffusionOwnerRuntime::VelocityEvidence after_right =
      harness.runtime.velocity_guidance_evidence();
  CHECK(after_right.latched);
  CHECK(std::fabs(after_right.yaw0 - latched.yaw0) <= 1.0e-12);
  CHECK(after_right.goal_valid);
  CHECK(std::fabs(after_right.goal_world_xy[0]) <= 1.0e-12);
  CHECK(std::fabs(after_right.goal_world_xy[1] + 0.5) <= 1.0e-12);

  // One more direction change, still inside the same frame.
  CHECK(harness.runtime.SetVelocityGuidanceDirection(x2::d5::VelocityGuidanceDirection::BACKWARD,
                                                     &error));
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(second, second_identity), &error));
  const DiffusionStepResult third =
      harness.runtime.Step(turned, MakeConditioning(6.0f), ProductionObservation(harness, 22, 42));
  CHECK_STATUS(third.status, DiffusionStatus::ACTION);
  const PlannerRequest third_request = harness.executor.submitted.back();
  const double backward[2] = {-1.0, 0.0};
  const std::array<double, 2> backward_goal = ExpectedChannelGoal(0.0, yaw, 1.0, 0.0, backward);
  CHECK(std::fabs(third_request.velocity_guidance.goal_ch[0] - backward_goal[0]) <= 1.0e-5);
  CHECK(std::fabs(third_request.velocity_guidance.goal_ch[1] - backward_goal[1]) <= 1.0e-5);
  const x2::d5::DiffusionOwnerRuntime::VelocityEvidence after_backward =
      harness.runtime.velocity_guidance_evidence();
  CHECK(std::fabs(after_backward.yaw0 - latched.yaw0) <= 1.0e-12);
  CHECK(std::fabs(after_backward.goal_world_xy[0] + 0.5) <= 1.0e-12);
  CHECK(std::fabs(after_backward.goal_world_xy[1]) <= 1.0e-12);
  CHECK(harness.runtime.Shutdown(&error));
}

void VelocityGuidanceTuningReachesTheFirstRequest()
{
  std::string error;
  Harness harness;
  harness.config.velocity_guidance_speed_mps = 0.7;
  harness.config.velocity_guidance_strength = 1.5;
  harness.config.velocity_guidance_gradient_clip_norm = 2.5;
  harness.config.velocity_guidance_first_row = x2::d5::kCurrentRow + 2;
  harness.config.velocity_guidance_last_row = x2::d5::kWindowRows - 11;
  CHECK(harness.Init(&error));
  // The lane's own order (`BeginVelocityBootstrap`): install the engagement, then begin the
  // episode.  Installing first must survive the episode start, or the first request would be
  // unguided.
  CHECK(harness.runtime.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD, &error));
  CHECK(harness.runtime.BeginBootstrap(&error));
  for (int index = 0; index < x2::d5::kBootstrapPairs; ++index) {
    const CommandReceipt receipt = MakeBootstrapReceipt(
        10 + static_cast<SampleId>(index), harness.clock.micros,
        1.0f + static_cast<float>(index), 0.5f + 0.25f * static_cast<float>(index));
    CHECK(harness.runtime.AcceptBootstrapPair(receipt, &error));
  }

  // Before the first request none of the evidence exists, so the host has a state word to write.
  const x2::d5::DiffusionOwnerRuntime::VelocityEvidence before =
      harness.runtime.velocity_guidance_evidence();
  CHECK(!before.latched);
  CHECK(!before.goal_valid);
  CHECK_EQ(before.plans, std::uint64_t{0});

  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});
  const PlannerRequest first = harness.executor.submitted[0];
  CHECK(first.guidance_mode == x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE);
  CHECK(first.velocity_guidance.active);
  // The configured tuning, not the runtime default, is what the first request carries.
  CHECK(first.velocity_guidance.strength == 1.5f);
  CHECK(first.velocity_guidance.gradient_clip_norm == 2.5f);
  CHECK_EQ(first.velocity_guidance.first_row, x2::d5::kCurrentRow + 2);
  CHECK_EQ(first.velocity_guidance.last_row, x2::d5::kWindowRows - 11);
  // The configured speed sets the world goal; the channel goal also removes the measured velocity
  // (5, 0, 0) in the latched frame (yaw0 = 0 here).
  const double forward[2] = {1.0, 0.0};
  const std::array<double, 2> goal = ExpectedChannelGoal(0.0, 0.0, 5.0, 0.0, forward, 0.7);
  CHECK(std::fabs(static_cast<double>(first.velocity_guidance.goal_ch[0]) - goal[0]) <= 1.0e-5);
  CHECK(std::fabs(static_cast<double>(first.velocity_guidance.goal_ch[1]) - goal[1]) <= 1.0e-5);
  CHECK(first.velocity_guidance.first_row <= x2::d5::kWindowRows - 11);

  // The first request of the engagement already latched the frame and the world goal.  The warmup
  // rehearsal is discarded, so it is not a plan of the engagement: nothing is counted for it and
  // no applied gradient norm is reported.
  const x2::d5::DiffusionOwnerRuntime::VelocityEvidence after =
      harness.runtime.velocity_guidance_evidence();
  CHECK(after.latched);
  CHECK(std::fabs(after.yaw0) <= 1.0e-9);
  CHECK(after.goal_valid);
  CHECK(std::fabs(after.goal_world_xy[0] - 0.7) <= 1.0e-9);
  CHECK(std::fabs(after.goal_world_xy[1]) <= 1.0e-9);
  CHECK_EQ(after.plans, std::uint64_t{0});
  CHECK(after.gradient_norm_last == 0.0f);
  CHECK(after.gradient_norm_max == 0.0f);

  // The next request of the same episode carries the same tuning, so the chain is not one-shot.
  CHECK(harness.runtime.Activate(&error));
  const DiffusionStepResult next =
      harness.runtime.Step(MakeState(50.0f), MakeConditioning(5.0f),
                           ProductionObservation(harness, 21, 41));
  CHECK_STATUS(next.status, DiffusionStatus::ACTION);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{2});
  const PlannerRequest second = harness.executor.submitted[1];
  CHECK(second.guidance_mode == x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE);
  CHECK(second.velocity_guidance.strength == 1.5f);
  CHECK(second.velocity_guidance.gradient_clip_norm == 2.5f);
  CHECK_EQ(harness.runtime.velocity_guidance_evidence().plans, std::uint64_t{1});
  CHECK(harness.runtime.velocity_guidance_evidence().gradient_norm_last > 0.0f);
  CHECK(harness.runtime.velocity_guidance_evidence().gradient_norm_last <=
        2.5f + 1.0e-4f);
  CHECK(harness.runtime.Shutdown(&error));
}

void VelocityGuidanceAdmissionRefusals()
{
  std::string error;
  // The owner seam behind a+9 refuses a runtime that never started.
  DiffusionOwnerRuntime uninitialized;
  CHECK(!uninitialized.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD, &error));
  CHECK(error.find("not initialized") != std::string::npos);

  // It also refuses an engagement installed after warmup: exactly like the keyframe engagement,
  // the mode must own the first planner request of the episode.
  Harness harness;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));
  error.clear();
  CHECK(!harness.runtime.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD, &error));
  CHECK(error.find("before warmup") != std::string::npos);
  CHECK(!harness.runtime.velocity_guidance_active());
  CHECK(harness.runtime.Shutdown(&error));
}

void GuidanceModeTransitions()
{
  std::string error;
  // No engagement: the preparation request is unguided and carries no spec.
  {
    Harness harness;
    CHECK(harness.Init(&error));
    CHECK(harness.Bootstrap(8, 10));
    WarmupReport report;
    CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                                 MakeObservation(20, 40, harness.clock.micros), &report, &error));
    CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});
    CHECK(harness.executor.submitted[0].guidance_mode ==
          x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);
    CHECK(!harness.executor.submitted[0].velocity_guidance.active);
    CHECK(harness.runtime.Shutdown(&error));
  }
  // A keyframe engagement reports the keyframe mode while it is installed, and the next request
  // after it ends is unguided again.
  {
    Harness harness;
    harness.config.zero_fill_history = true;
    CHECK(harness.Init(&error));
    const x2::d5::GuidanceReference reference = MakeGuidanceReference(40);
    const x2::d5::GuidanceAlignment alignment = MakeGuidanceAlignment();
    CHECK(harness.runtime.BeginBootstrap(&error));
    CHECK(harness.runtime.BeginGuidance(&reference, &alignment, &error));
    WarmupReport report;
    CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                                 MakeObservation(20, 40, harness.clock.micros), &report, &error));
    CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});
    CHECK(harness.executor.submitted[0].guidance_mode ==
          x2::d5::DiffusionTaskMode::KEYFRAME_INPAINTING);
    CHECK(harness.runtime.Activate(&error));
    CHECK(harness.runtime.EndGuidance(&error));
    harness.executor.auto_complete = false;
    const DiffusionStepResult next = harness.runtime.Step(
        MakeState(60.0f), MakeConditioning(6.0f), ProductionObservation(harness, 21, 41));
    CHECK_STATUS(next.status, DiffusionStatus::WAITING_FOR_PLAN);
    CHECK(harness.executor.submitted.back().guidance_mode ==
          x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);
    CHECK(harness.runtime.Shutdown(&error));
  }
  // A velocity engagement reports the velocity mode while it is installed, and the next request
  // after it ends is unguided again.
  {
    Harness harness;
    CHECK(harness.Init(&error));
    CHECK(harness.Bootstrap(8, 10));
    CHECK(harness.runtime.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD,
                                                &error));
    WarmupReport report;
    CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                                 MakeObservation(20, 40, harness.clock.micros), &report, &error));
    CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});
    CHECK(harness.executor.submitted[0].guidance_mode ==
          x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE);
    CHECK(harness.executor.submitted[0].velocity_guidance.active);
    CHECK(harness.runtime.Activate(&error));
    CHECK(harness.runtime.EndVelocityGuidance(&error));
    harness.executor.auto_complete = false;
    const DiffusionStepResult next = harness.runtime.Step(
        MakeState(60.0f), MakeConditioning(6.0f), ProductionObservation(harness, 21, 41));
    CHECK_STATUS(next.status, DiffusionStatus::WAITING_FOR_PLAN);
    CHECK(harness.executor.submitted.back().guidance_mode ==
          x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);
    CHECK(!harness.executor.submitted.back().velocity_guidance.active);
    CHECK(harness.runtime.Shutdown(&error));
  }
}

void VelocityGuidanceRejectsAPlanFromThePreviousEngagement()
{
  Harness harness;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  CHECK(harness.runtime.BeginVelocityGuidance(x2::d5::VelocityGuidanceDirection::FORWARD,
                                              &error));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));
  harness.executor.auto_complete = false;
  const DiffusionStepResult submitted = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), ProductionObservation(harness, 21, 41));
  CHECK_STATUS(submitted.status, DiffusionStatus::WAITING_FOR_PLAN);
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{2});
  const PlannerRequest old_request = harness.executor.submitted.back();
  CHECK(old_request.guidance_mode == x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE);
  CHECK(old_request.velocity_guidance.active);

  // The engagement ends while its request is still in flight.  The scheduler generation drops the
  // completion first; `ValidateAcceptedPlan` still compares the plan's stored guidance mode with
  // the current one as the second authority.
  CHECK(harness.runtime.EndVelocityGuidance(&error));
  harness.executor.Complete(old_request, FakeExecutor::MakePlannerResult(old_request));
  std::vector<PlannerResult> polled;
  CHECK(harness.runtime.Poll(&polled, &error));
  CHECK_EQ(polled.size(), std::size_t{1});
  CHECK(!harness.runtime.faulted());

  // The old plan is not a plan: this tick submits an unguided request instead of returning the
  // previous engagement's action.
  const std::size_t submissions_before = harness.executor.submitted.size();
  const DiffusionStepResult next = harness.runtime.Step(
      MakeState(61.0f), MakeConditioning(6.0f), ProductionObservation(harness, 22, 42));
  CHECK_STATUS(next.status, DiffusionStatus::WAITING_FOR_PLAN);
  CHECK_EQ(harness.executor.submitted.size(), submissions_before + 1);
  CHECK(harness.executor.submitted.back().guidance_mode ==
        x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION);
  CHECK(!harness.executor.submitted.back().velocity_guidance.active);
  CHECK(harness.runtime.Shutdown(&error));
}
