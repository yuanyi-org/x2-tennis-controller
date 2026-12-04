// D5 runtime per-cycle window-trace cases: the record read-back helpers, the record round trip, the
// no-plan cycle, the cycle-trace opt-out and the retained window with no plan chaining.
//
// The harness (tests/diffusion_runtime_harness.h) owns the stub packer, the fake executor, the
// owner harness and the spawned-worker helpers.  tests/diffusion_runtime_tests_main.cc owns the
// one main() and runs every case of this suite.

#include "diffusion_runtime_harness.h"

// ---------------------------------------------------------------------------
// Per-cycle window trace
// ---------------------------------------------------------------------------

/// Little-endian reader for the fixed-size window-trace bytes.  The layout mirrors
/// `tools/diffusion_d5/read_window_trace.py`, which is the source of truth.
std::uint32_t TraceU32(const unsigned char* bytes)
{
  return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
         (static_cast<std::uint32_t>(bytes[2]) << 16) | (static_cast<std::uint32_t>(bytes[3]) << 24);
}

std::int32_t TraceI32(const unsigned char* bytes)
{
  return static_cast<std::int32_t>(TraceU32(bytes));
}

std::int64_t TraceI64(const unsigned char* bytes)
{
  std::uint64_t value = 0;
  for (int shift = 0; shift < 64; shift += 8) {
    value |= static_cast<std::uint64_t>(bytes[shift / 8]) << shift;
  }
  return static_cast<std::int64_t>(value);
}

float TraceF32(const unsigned char* bytes)
{
  const std::uint32_t bits = TraceU32(bytes);
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

constexpr std::size_t kTraceHeaderBytes = 64u;

/// The record size recomputed independently from the frozen dimensions, so a case can prove the
/// header field and the writer can not drift apart.
constexpr std::size_t TraceRecordBytes()
{
  return sizeof(std::int64_t) + 7u * sizeof(std::int32_t) +
         (1u + 7u + static_cast<std::size_t>(kWindowRows) * static_cast<std::size_t>(kTokenDim) +
          static_cast<std::size_t>(kLatentDim) + static_cast<std::size_t>(kConditioningDim) +
          static_cast<std::size_t>(kActionDim)) *
             sizeof(float) +
         // Version 2 tail: wall clock, two clean-mask row blocks, the initial noise.
         sizeof(double) + 2u * static_cast<std::size_t>(kWindowRows) * sizeof(std::uint8_t) +
         static_cast<std::size_t>(kWindowRows) * static_cast<std::size_t>(kTokenDim) * sizeof(float);
}

constexpr std::size_t kTraceTickOffset = 0u;
constexpr std::size_t kTraceStatusOffset = 12u;
constexpr std::size_t kTraceWindowRowOffset = 16u;
constexpr std::size_t kTraceChosenRowOffset = 20u;
constexpr std::size_t kTracePlanSourceTickOffset = 24u;
constexpr std::size_t kTraceFlagsOffset = 32u;
constexpr std::size_t kTraceWindowOffset = 68u;
constexpr std::size_t kTraceLatentOffset =
    68u + static_cast<std::size_t>(kWindowRows) * static_cast<std::size_t>(kTokenDim) * 4u;
constexpr std::size_t kTraceConditioningOffset = kTraceLatentOffset + kLatentDim * 4u;
constexpr std::size_t kTraceActionOffset = kTraceConditioningOffset + kConditioningDim * 4u;

std::vector<unsigned char> ReadWholeFile(const std::string& path)
{
  std::ifstream input(path, std::ios::binary);
  return std::vector<unsigned char>(std::istreambuf_iterator<char>(input),
                                    std::istreambuf_iterator<char>());
}

/// Byte offset of record `index` in the trace bytes, assuming a well-formed header.
const unsigned char* TraceRecordAt(const std::vector<unsigned char>& bytes, std::size_t index)
{
  return &bytes[kTraceHeaderBytes + index * TraceRecordBytes()];
}

/// Index of the first record whose control tick equals `tick`, or -1.
int FindTraceRecord(const std::vector<unsigned char>& bytes, std::int64_t tick)
{
  if (bytes.size() < kTraceHeaderBytes) return -1;
  const std::size_t record_bytes = TraceRecordBytes();
  const std::size_t count = (bytes.size() - kTraceHeaderBytes) / record_bytes;
  for (std::size_t index = 0; index < count; ++index) {
    if (TraceI64(TraceRecordAt(bytes, index) + kTraceTickOffset) == tick) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

/// Number of records whose control tick lies in `[first, last]`.
int CountTraceRecordsInTicks(const std::vector<unsigned char>& bytes, std::int64_t first,
                             std::int64_t last)
{
  if (bytes.size() < kTraceHeaderBytes) return 0;
  const std::size_t record_bytes = TraceRecordBytes();
  const std::size_t count = (bytes.size() - kTraceHeaderBytes) / record_bytes;
  int found = 0;
  for (std::size_t index = 0; index < count; ++index) {
    const std::int64_t tick = TraceI64(TraceRecordAt(bytes, index) + kTraceTickOffset);
    if (tick >= first && tick <= last) ++found;
  }
  return found;
}

/// One successful ACTION cycle of a plan-chaining engagement writes a full record whose window,
/// selected row and decoder fields read back exactly.  The window is the accepted plan's token
/// window, so a generated row names its plan row; the action is reconstructed from the decoder
/// fields the record itself carries.  The engagement uses a high, distinct tick range so the

void WindowTraceRoundTrip()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = true;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(EnterPlanChainEngagement(&harness, 100041));

  ::setenv("X2_DEBUG", "1", 1);
  const DiffusionStepResult waiting = harness.runtime.Step(
      MakeState(5.0f), MakeConditioning(6.0f), ProductionObservation(harness, 21, 100041));
  CHECK_STATUS(waiting.status, DiffusionStatus::WAITING_FOR_PLAN);
  const PlannerRequest first = harness.executor.submitted.back();
  harness.executor.Complete(first, MakeChainPlannerResult(first));
  const ObservationIdentity action_identity = ProductionObservation(harness, 22, 100042);
  const DiffusionStepResult action =
      harness.runtime.Step(MakeState(5.0f), MakeConditioning(6.0f), action_identity);
  ::unsetenv("X2_DEBUG");
  CHECK_STATUS(action.status, DiffusionStatus::ACTION);
  CHECK_EQ(action.selected_row, 1);

  const std::string path = harness.runtime.window_trace_path();
  CHECK(!path.empty());
  const std::vector<unsigned char> bytes = ReadWholeFile(path);
  CHECK(bytes.size() >= kTraceHeaderBytes);
  if (bytes.size() < kTraceHeaderBytes) return;
  // Header: magic, version, record size and the five field dimensions.
  CHECK(TraceU32(&bytes[0]) == 0x44355754u);
  CHECK(TraceU32(&bytes[4]) == 2u);
  CHECK(TraceU32(&bytes[8]) == static_cast<std::uint32_t>(TraceRecordBytes()));
  CHECK(TraceU32(&bytes[12]) == static_cast<std::uint32_t>(kWindowRows));
  CHECK(TraceU32(&bytes[16]) == static_cast<std::uint32_t>(kStateDim));
  CHECK(TraceU32(&bytes[20]) == static_cast<std::uint32_t>(kLatentDim));
  CHECK(TraceU32(&bytes[24]) == static_cast<std::uint32_t>(kConditioningDim));
  CHECK(TraceU32(&bytes[28]) == static_cast<std::uint32_t>(kActionDim));

  const int index = FindTraceRecord(bytes, 100042);
  CHECK(index >= 0);
  if (index < 0) return;
  const unsigned char* record = TraceRecordAt(bytes, static_cast<std::size_t>(index));
  CHECK(TraceI32(record + kTraceStatusOffset) == static_cast<std::int32_t>(DiffusionStatus::ACTION));
  CHECK(TraceI32(record + kTraceWindowRowOffset) == kCurrentRow + 1);
  CHECK(TraceI32(record + kTraceChosenRowOffset) == 1);
  CHECK(TraceI32(record + kTracePlanSourceTickOffset) == 100041);
  // A known generated window value survives: window row `kCurrentRow + 2` is plan row 2.
  const int window_row = kCurrentRow + 2;
  CHECK(TraceF32(record + kTraceWindowOffset +
                 static_cast<std::size_t>(window_row) * kTokenDim * 4u) == ChainPlanState(100041, 2, 0));
  CHECK(TraceF32(record + kTraceWindowOffset +
                 (static_cast<std::size_t>(window_row) * kTokenDim + kStateDim) * 4u) ==
        FakeExecutor::NormalizedLatentValue(100041, window_row, 0));
  // The decoder inputs survive, and the action is exactly what the callable returned.
  for (int index2 = 0; index2 < kActionDim; ++index2) {
    const float latent = TraceF32(record + kTraceLatentOffset + static_cast<std::size_t>(index2) * 4u);
    const float conditioning =
        TraceF32(record + kTraceConditioningOffset + static_cast<std::size_t>(index2) * 4u);
    CHECK(TraceF32(record + kTraceActionOffset + static_cast<std::size_t>(index2) * 4u) ==
          latent + 0.001f * conditioning);
  }
  CHECK(TraceF32(record + kTraceLatentOffset) == harness.decoded_latents.back()[0]);
  CHECK(TraceF32(record + kTraceConditioningOffset) == harness.decoded_conditionings.back()[0]);
  {
    // Version 2 tail: the record carries its own wall clock, the sampler's clean mask and the
    // request's initial noise.  Without them a plan can be neither joined to its measured pose by
    // time nor replayed offline at another step count.
    const std::size_t tail = static_cast<std::size_t>(kTraceActionOffset) +
                             static_cast<std::size_t>(kActionDim) * sizeof(float);
    CHECK(TraceU32(record + static_cast<std::size_t>(kTraceFlagsOffset)) &
          static_cast<std::uint32_t>(x2::d5::kWindowTraceHasSemantics));
    std::uint64_t wall_bits = 0;
    for (int shift = 0; shift < 64; shift += 8)
      wall_bits |= static_cast<std::uint64_t>(record[tail + static_cast<std::size_t>(shift / 8)]) << shift;
    double t_wall = 0.0;
    std::memcpy(&t_wall, &wall_bits, sizeof(t_wall));
    CHECK(t_wall > 1.6e9);  // a real unix time, not a zero-filled field
    const unsigned char* state_mask = record + tail + sizeof(double);
    const unsigned char* latent_mask = state_mask + kWindowRows;
    int state_clean = 0;
    int latent_clean = 0;
    for (int row = 0; row < kWindowRows; ++row) {
      CHECK(state_mask[row] <= 1u);
      CHECK(latent_mask[row] <= 1u);
      state_clean += state_mask[row];
      latent_clean += latent_mask[row];
    }
    CHECK(state_clean > 0);   // the measured row is always fixed
    CHECK(latent_clean > 0);
    const unsigned char* noise = latent_mask + kWindowRows;
    bool noise_nonzero = false;
    for (std::size_t i = 0; i < static_cast<std::size_t>(kWindowRows) * kTokenDim; ++i) {
      const float value = TraceF32(noise + i * sizeof(float));
      CHECK(value == value);  // finite: no NaN in the recorded draw
      if (value != 0.0f) noise_nonzero = true;
    }
    CHECK(noise_nonzero);
  }
}

void WindowTraceRecordsACycleWithNoAcceptedPlan()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = true;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(EnterPlanChainEngagement(&harness, 200041));

  ::setenv("X2_DEBUG", "1", 1);
  const DiffusionStepResult waiting = harness.runtime.Step(
      MakeState(5.0f), MakeConditioning(6.0f), ProductionObservation(harness, 21, 200041));
  ::unsetenv("X2_DEBUG");
  CHECK_STATUS(waiting.status, DiffusionStatus::WAITING_FOR_PLAN);

  const std::string path = harness.runtime.window_trace_path();
  CHECK(!path.empty());
  const std::vector<unsigned char> bytes = ReadWholeFile(path);
  const int index = FindTraceRecord(bytes, 200041);
  CHECK(index >= 0);
  if (index < 0) return;
  const unsigned char* record = TraceRecordAt(bytes, static_cast<std::size_t>(index));
  CHECK(TraceI32(record + kTraceStatusOffset) ==
        static_cast<std::int32_t>(DiffusionStatus::WAITING_FOR_PLAN));
  CHECK(TraceI32(record + kTraceWindowRowOffset) == -1);
  CHECK(TraceI32(record + kTraceChosenRowOffset) == -1);
  // No accepted plan (bit 0) and no chaining (bit 1).
  CHECK((TraceI32(record + kTraceFlagsOffset) & 0x1) == 0);
  CHECK((TraceI32(record + kTraceFlagsOffset) & 0x2) == 0);
  for (std::size_t offset = 0;
       offset < static_cast<std::size_t>(kWindowRows) * static_cast<std::size_t>(kTokenDim);
       ++offset) {
    CHECK(TraceF32(record + kTraceWindowOffset + offset * 4u) == 0.0f);
  }
  for (int offset = 0; offset < kLatentDim; ++offset) {
    CHECK(TraceF32(record + kTraceLatentOffset + static_cast<std::size_t>(offset) * 4u) == 0.0f);
  }
  for (int offset = 0; offset < kActionDim; ++offset) {
    CHECK(TraceF32(record + kTraceActionOffset + static_cast<std::size_t>(offset) * 4u) == 0.0f);
  }
}

void WindowTraceRespectsCycleTraceRecords()
{
  Harness harness;
  harness.config.zero_fill_history = true;
  harness.config.plan_chaining = true;
  harness.config.plan_frame_frozen = true;
  harness.config.cycle_trace_records = 3;
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(EnterPlanChainEngagement(&harness, 300041));

  ::setenv("X2_DEBUG", "1", 1);
  for (int index = 0; index < 7; ++index) {
    const SourceTick tick = 300041 + static_cast<SourceTick>(index);
    const DiffusionStepResult step = harness.runtime.Step(
        MakeState(5.0f), MakeConditioning(6.0f),
        ProductionObservation(harness, 21 + static_cast<SampleId>(index), tick));
    CHECK_STATUS(step.status, DiffusionStatus::WAITING_FOR_PLAN);
  }
  ::unsetenv("X2_DEBUG");

  const std::string path = harness.runtime.window_trace_path();
  CHECK(!path.empty());
  const std::vector<unsigned char> bytes = ReadWholeFile(path);
  CHECK_EQ(CountTraceRecordsInTicks(bytes, 300041, 300047), 3);
  CHECK(FindTraceRecord(bytes, 300041) >= 0);
  CHECK(FindTraceRecord(bytes, 300042) >= 0);
  CHECK(FindTraceRecord(bytes, 300043) >= 0);
  CHECK(FindTraceRecord(bytes, 300044) < 0);
}

void RetainedWindowIsLoggedWithoutPlanChaining()
{
  Harness harness;
  CHECK(!harness.config.plan_chaining);
  std::string error;
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 400000, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.Activate(&error));
  harness.executor.auto_complete = false;

  ::setenv("X2_DEBUG", "1", 1);
  // Two accepted plans: the request from tick 400001 is consumed at 400002, the request from
  // 400002 is consumed at 400003.  Each fresh runtime counts its own records, so both fit the cap.
  const DiffusionStepResult first_wait = harness.runtime.Step(
      MakeState(60.0f), MakeConditioning(6.0f), ProductionObservation(harness, 21, 400001));
  CHECK_STATUS(first_wait.status, DiffusionStatus::WAITING_FOR_PLAN);
  const PlannerRequest first_request = harness.executor.submitted.back();
  harness.executor.Complete(first_request, MakeChainPlannerResult(first_request));
  const ObservationIdentity first_identity = ProductionObservation(harness, 22, 400002);
  const DiffusionStepResult first_action =
      harness.runtime.Step(MakeState(61.0f), MakeConditioning(6.0f), first_identity);
  CHECK_STATUS(first_action.status, DiffusionStatus::ACTION);
  std::string ack_error;
  CHECK(harness.runtime.Acknowledge(MakeActionReceipt(first_action, first_identity), &ack_error));

  const PlannerRequest second_request = harness.executor.submitted.back();
  CHECK_EQ(second_request.source_tick, 400002);
  harness.executor.Complete(second_request, MakeChainPlannerResult(second_request));
  const DiffusionStepResult second_action = harness.runtime.Step(
      MakeState(71.0f), MakeConditioning(7.0f), ProductionObservation(harness, 23, 400003));
  ::unsetenv("X2_DEBUG");
  CHECK_STATUS(second_action.status, DiffusionStatus::ACTION);

  const std::string path = harness.runtime.window_trace_path();
  CHECK(!path.empty());
  const std::vector<unsigned char> bytes = ReadWholeFile(path);
  const int index = FindTraceRecord(bytes, 400003);
  CHECK(index >= 0);
  if (index < 0) return;
  const unsigned char* record = TraceRecordAt(bytes, static_cast<std::size_t>(index));
  CHECK(TraceI32(record + kTraceStatusOffset) == static_cast<std::int32_t>(DiffusionStatus::ACTION));
  CHECK(TraceI32(record + kTracePlanSourceTickOffset) == 400002);
  CHECK((TraceI32(record + kTraceFlagsOffset) & 0x1) != 0);  // accepted plan present
  CHECK((TraceI32(record + kTraceFlagsOffset) & 0x2) == 0);  // chaining OFF: chained bit clear
  // One generated row: window row `kCurrentRow + 2` is plan row 2.  One state dim and one latent
  // dim of that row must carry the accepted plan's own token values.
  const int plan_row = 2;
  const int window_row = kCurrentRow + plan_row;
  const std::size_t state_at =
      kTraceWindowOffset + static_cast<std::size_t>(window_row) * kTokenDim * 4u;
  const std::size_t latent_at =
      kTraceWindowOffset + (static_cast<std::size_t>(window_row) * kTokenDim +
                            static_cast<std::size_t>(kStateDim)) * 4u;
  CHECK(TraceF32(record + state_at) == ChainPlanState(400002, plan_row, 0));
  CHECK(TraceF32(record + latent_at) ==
        FakeExecutor::NormalizedLatentValue(400002, window_row, 0));
  // At least one float of the retained window is non-zero: the window is not a vacuous block.
  bool any_nonzero = false;
  for (int row = 0; row < kWindowRows && !any_nonzero; ++row) {
    for (int column = 0; column < kTokenDim; ++column) {
      if (TraceF32(record + kTraceWindowOffset +
                   (static_cast<std::size_t>(row) * kTokenDim + static_cast<std::size_t>(column)) *
                       4u) != 0.0f) {
        any_nonzero = true;
        break;
      }
    }
  }
  CHECK(any_nonzero);
}
