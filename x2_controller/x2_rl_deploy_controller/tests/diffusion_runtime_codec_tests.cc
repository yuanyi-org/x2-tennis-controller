// D5 runtime codec, sampler-request and spawned-worker cases.  Every case here either frames the
// one wire protocol or drives a real or fake worker, so it runs in one translation unit.
//
// The harness (tests/diffusion_runtime_harness.h) owns the stub packer, the fake executor, the
// owner harness and the spawned-worker helpers.  tests/diffusion_runtime_tests_main.cc owns the
// one main() and runs every case of this suite.

#include "diffusion_runtime_harness.h"

#include <cmath>
#include <cstring>

void FramingAndPayloadCodecs()
{
  PlannerRequest request;
  request.request_id = 3;
  request.policy_generation = 1;
  request.trial_generation = kTrial;
  request.source_sample_id = 55;
  request.source_tick = 40;
  request.source_time_us = 800000;
  request.source_frame = 0;
  request.task = MakeConfig().task;
  request.clean_tokens[0][0] = 1.5f;
  request.clean_tokens[kWindowRows - 1][kTokenDim - 1] = -2.25f;
  request.clean_mask.state_clean[3] = 1;
  request.clean_mask.latent_clean[3] = 1;
  request.conditioning[7] = 0.75f;
  request.initial_noise[9][10] = -0.5f;
  request.alpha_bars[1000] = 0.5f;
  request.valid_from_tick = 40;
  request.valid_until_tick = 40 + kFutureSteps;

  std::vector<unsigned char> payload;
  std::string error;
  CHECK(x2::d5::EncodePlannerRequestPayload(request, &payload, &error));
  CHECK(payload.size() > 64);
  PlannerRequest decoded;
  CHECK(x2::d5::DecodePlannerRequestPayload(payload.data(), payload.size(), &decoded, &error));
  CHECK_EQ(decoded.request_id, request.request_id);
  CHECK_EQ(decoded.source_tick, request.source_tick);
  CHECK_EQ(decoded.source_sample_id, request.source_sample_id);
  CHECK_EQ(decoded.source_frame, request.source_frame);
  CHECK(decoded.task.contract_identity == request.task.contract_identity);
  CHECK(decoded.task.unguided);
  CHECK(decoded.clean_tokens[0][0] == 1.5f);
  CHECK(decoded.clean_tokens[kWindowRows - 1][kTokenDim - 1] == -2.25f);
  CHECK_EQ(decoded.clean_mask.state_clean[3], 1);
  CHECK_EQ(decoded.clean_mask.latent_clean[3], 1);
  CHECK(decoded.conditioning[7] == 0.75f);
  CHECK(decoded.initial_noise[9][10] == -0.5f);
  CHECK(decoded.alpha_bars[1000] == 0.5f);
  // A truncated payload and trailing bytes are both rejected.
  CHECK(!x2::d5::DecodePlannerRequestPayload(payload.data(), payload.size() - 3, &decoded, &error));
  std::vector<unsigned char> extended = payload;
  extended.push_back(0u);
  CHECK(!x2::d5::DecodePlannerRequestPayload(extended.data(), extended.size(), &decoded, &error));
  // A non-unguided task is refused at encode time.
  PlannerRequest guided = request;
  guided.task.unguided = false;
  CHECK(!x2::d5::EncodePlannerRequestPayload(guided, &payload, &error));

  PlannerResult result = FakeExecutor::MakePlannerResult(request);
  std::vector<unsigned char> result_payload;
  CHECK(x2::d5::EncodePlannerResultPayload(result, &result_payload, &error));
  PlannerResult decoded_result;
  CHECK(x2::d5::DecodePlannerResultPayload(result_payload.data(), result_payload.size(),
                                           &decoded_result, &error));
  CHECK(decoded_result.success);
  CHECK_EQ(decoded_result.request_id, result.request_id);
  CHECK_EQ(decoded_result.source_tick, result.source_tick);
  CHECK(decoded_result.tokens[kWindowRows - 1][kStateDim] ==
        result.tokens[kWindowRows - 1][kStateDim]);

  // Frame round trip and strict codec checks.
  std::vector<unsigned char> frame;
  CHECK(x2::d5::EncodeWorkerFrame(WorkerMessageKind::PLANNER_REQUEST, payload, &frame, &error));
  CHECK_EQ(frame.size(), payload.size() + 16u);
  WorkerMessageKind kind = WorkerMessageKind::READY;
  std::vector<unsigned char> decoded_payload;
  CHECK(x2::d5::DecodeWorkerFrame(frame.data(), frame.size(), &kind, &decoded_payload, &error));
  CHECK(kind == WorkerMessageKind::PLANNER_REQUEST);
  CHECK(decoded_payload == payload);
  CHECK(!x2::d5::DecodeWorkerFrame(frame.data(), frame.size() - 1, &kind, &decoded_payload, &error));
  std::vector<unsigned char> bad_magic = frame;
  bad_magic[0] = static_cast<unsigned char>(bad_magic[0] ^ 0xFFu);
  CHECK(!x2::d5::DecodeWorkerFrame(bad_magic.data(), bad_magic.size(), &kind, &decoded_payload, &error));
  std::vector<unsigned char> bad_version = frame;
  bad_version[4] = 9u;
  CHECK(!x2::d5::DecodeWorkerFrame(bad_version.data(), bad_version.size(), &kind, &decoded_payload, &error));
  std::vector<unsigned char> bad_kind = frame;
  bad_kind[8] = 9u;
  CHECK(!x2::d5::DecodeWorkerFrame(bad_kind.data(), bad_kind.size(), &kind, &decoded_payload, &error));
  // The payload cap is enforced on encode and on a declared oversized frame.
  const std::vector<unsigned char> oversized(x2::d5::kMaxWorkerMessageBytes + 1u, 0u);
  CHECK(!x2::d5::EncodeWorkerFrame(WorkerMessageKind::PLANNER_RESULT, oversized, &frame, &error));
}

void SamplerRequestPayloadRoundTrip()
{
  PlannerRequest ddim_request;
  ddim_request.request_id = 4;
  ddim_request.task = MakeConfig().task;
  ddim_request.valid_until_tick = ddim_request.source_tick + static_cast<SourceTick>(kFutureSteps);
  std::vector<unsigned char> payload;
  std::string error;
  CHECK(x2::d5::EncodePlannerRequestPayload(ddim_request, &payload, &error));
  const std::size_t ddim_payload_size = payload.size();
  PlannerRequest decoded;
  CHECK(x2::d5::DecodePlannerRequestPayload(payload.data(), payload.size(), &decoded, &error));
  CHECK(decoded.sampler_method == x2::d5::SamplerMethod::DDIM);
  CHECK_EQ(decoded.flow_grid.steps, 0);
  CHECK_EQ(decoded.flow_grid.levels[0], 0);

  // Euler x0: the 6-step ladder over the frozen level 1000 must survive byte for byte.  The
  // block grows by exactly one level per step, so the layout is derived from the request itself.
  const int expected_levels[7] = {1000, 833, 667, 500, 333, 167, 0};
  PlannerRequest flow_request = ddim_request;
  flow_request.sampler_method = x2::d5::SamplerMethod::EULER_X0;
  CHECK(x2::d5::BuildFlowGrid(1000, 6, &flow_request.flow_grid, &error));
  CHECK(x2::d5::EncodePlannerRequestPayload(flow_request, &payload, &error));
  CHECK_EQ(payload.size(), ddim_payload_size + 6u * sizeof(std::int32_t));
  CHECK(x2::d5::DecodePlannerRequestPayload(payload.data(), payload.size(), &decoded, &error));
  CHECK(decoded.sampler_method == x2::d5::SamplerMethod::EULER_X0);
  // The codec frames the ladder; deriving and checking the grid is the worker's job.
  CHECK(!decoded.flow_grid.valid);
  CHECK_EQ(decoded.flow_grid.steps, 6);
  CHECK_EQ(decoded.flow_grid.max_level, 1000);
  for (int level = 0; level <= 6; ++level) {
    CHECK_EQ(decoded.flow_grid.levels[static_cast<std::size_t>(level)], expected_levels[level]);
  }

  // The sampler block sits directly before the two 8-byte horizon fields.
  const std::size_t block_offset = payload.size() - 2u * sizeof(std::uint64_t) -
                                   (2u * sizeof(std::uint32_t) + 7u * sizeof(std::int32_t));
  const std::size_t ladder_offset = block_offset + 2u * sizeof(std::uint32_t);
  // Cut inside the last level of the ladder: the decoder reports a truncated ladder.
  CHECK(!x2::d5::DecodePlannerRequestPayload(payload.data(), ladder_offset + 7u * sizeof(std::int32_t) - 1u,
                                             &decoded, &error));
  CHECK(error.find("truncated sampler ladder") != std::string::npos);
  // Cut inside the horizon fields: the payload is still not consumed exactly.
  CHECK(!x2::d5::DecodePlannerRequestPayload(payload.data(), payload.size() - 2u, &decoded, &error));

  // An unknown method, an out-of-range step count and a DDIM method carrying a flow ladder are
  // all refused by the decoder instead of being indexed or silently truncated.
  std::vector<unsigned char> patched = payload;
  patched[block_offset] = 9u;
  CHECK(!x2::d5::DecodePlannerRequestPayload(patched.data(), patched.size(), &decoded, &error));
  CHECK(error.find("unknown sampler method") != std::string::npos);
  patched = payload;
  patched[block_offset + 4u] = 65u;  // one step past the frozen bound
  CHECK(!x2::d5::DecodePlannerRequestPayload(patched.data(), patched.size(), &decoded, &error));
  CHECK(error.find("outside the frozen bound") != std::string::npos);
  patched = payload;
  patched[block_offset] = 0u;  // DDIM method with the 7-level flow ladder
  CHECK(!x2::d5::DecodePlannerRequestPayload(patched.data(), patched.size(), &decoded, &error));
  CHECK(error.find("empty flow ladder") != std::string::npos);

  // The encoder refuses the same contradictions, so the codec is symmetric.
  PlannerRequest unknown = ddim_request;
  unknown.sampler_method = static_cast<x2::d5::SamplerMethod>(9);
  CHECK(!x2::d5::EncodePlannerRequestPayload(unknown, &payload, &error));
  PlannerRequest ddim_with_ladder = ddim_request;
  ddim_with_ladder.flow_grid = flow_request.flow_grid;
  CHECK(!x2::d5::EncodePlannerRequestPayload(ddim_with_ladder, &payload, &error));
}

/// One spec whose every field is non-zero and ordered, so a round trip proves the whole fixed
/// block and not only its active flag.
x2::d5::VelocityGuidanceSpec FullVelocityGuidanceSpec()
{
  x2::d5::VelocityGuidanceSpec spec;
  spec.goal_ch = {-4.25f, 0.75f};
  spec.mean = {0.125f, -0.5f};
  spec.std = {0.25f, 2.0f};
  spec.strength = 1.5f;
  spec.gradient_clip_norm = 2.75f;
  spec.first_row = x2::d5::kCurrentRow + 1;
  spec.last_row = x2::d5::kWindowRows - 1;
  spec.active = true;
  return spec;
}

void VelocityGuidanceRequestCodec()
{
  CHECK_EQ(x2::d5::kPayloadVersion, 5u);
  PlannerRequest request = MakeExecutorRequest(11, 40);
  request.guidance_mode = x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE;
  request.velocity_guidance = FullVelocityGuidanceSpec();
  std::vector<unsigned char> payload;
  std::string error;
  CHECK(x2::d5::EncodePlannerRequestPayload(request, &payload, &error));
  const std::uint32_t version = static_cast<std::uint32_t>(payload[0]) |
                                (static_cast<std::uint32_t>(payload[1]) << 8) |
                                (static_cast<std::uint32_t>(payload[2]) << 16) |
                                (static_cast<std::uint32_t>(payload[3]) << 24);
  CHECK_EQ(version, 5u);
  PlannerRequest decoded;
  CHECK(x2::d5::DecodePlannerRequestPayload(payload.data(), payload.size(), &decoded, &error));
  CHECK(decoded.guidance_mode == x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE);
  CHECK(decoded.velocity_guidance.active);
  CHECK(decoded.velocity_guidance.goal_ch[0] == request.velocity_guidance.goal_ch[0]);
  CHECK(decoded.velocity_guidance.goal_ch[1] == request.velocity_guidance.goal_ch[1]);
  CHECK(decoded.velocity_guidance.mean[0] == request.velocity_guidance.mean[0]);
  CHECK(decoded.velocity_guidance.mean[1] == request.velocity_guidance.mean[1]);
  CHECK(decoded.velocity_guidance.std[0] == request.velocity_guidance.std[0]);
  CHECK(decoded.velocity_guidance.std[1] == request.velocity_guidance.std[1]);
  CHECK(decoded.velocity_guidance.strength == request.velocity_guidance.strength);
  CHECK(decoded.velocity_guidance.gradient_clip_norm == request.velocity_guidance.gradient_clip_norm);
  CHECK(decoded.velocity_guidance.gradient_clip_norm == 2.75f);
  CHECK_EQ(decoded.velocity_guidance.first_row, request.velocity_guidance.first_row);
  CHECK_EQ(decoded.velocity_guidance.last_row, request.velocity_guidance.last_row);

  // A payload from either previous wire version is refused, never reinterpreted with the new
  // fields.  Version 4 is the one that carried the spec without its gradient clip.
  for (const std::uint32_t stale : {3u, 4u}) {
    std::vector<unsigned char> old_version = payload;
    old_version[0] = static_cast<unsigned char>(stale & 0xFFu);
    old_version[1] = static_cast<unsigned char>((stale >> 8) & 0xFFu);
    old_version[2] = static_cast<unsigned char>((stale >> 16) & 0xFFu);
    old_version[3] = static_cast<unsigned char>((stale >> 24) & 0xFFu);
    error.clear();
    CHECK(!x2::d5::DecodePlannerRequestPayload(old_version.data(), old_version.size(), &decoded,
                                              &error));
    CHECK(error == "planner request payload version is not supported");
  }

  // An active spec on an unguided request is refused at encode time, and the same contradiction
  // on the wire is refused at decode time.  The guidance mode sits after seven fixed 8-byte
  // fields, the two task-identity flags and the six length-prefixed identity strings.
  PlannerRequest unguided = request;
  unguided.guidance_mode = x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION;
  error.clear();
  CHECK(!x2::d5::EncodePlannerRequestPayload(unguided, &payload, &error));
  CHECK(error == "a non-velocity planner request must not carry a velocity guidance spec");
  CHECK(x2::d5::EncodePlannerRequestPayload(request, &payload, &error));
  const std::size_t mode_offset =
      4u + 7u * 8u + 2u * 4u + 6u * 4u + request.task.contract_identity.size() +
      request.task.vae_identity.size() + request.task.projection_identity.size() +
      request.task.model_identity.size() + request.task.source_revision_x2.size() +
      request.task.source_revision_mjlab.size();
  std::vector<unsigned char> mismatched_mode = payload;
  for (int byte = 0; byte < 4; ++byte)
    mismatched_mode[mode_offset + static_cast<std::size_t>(byte)] = 0u;
  error.clear();
  CHECK(!x2::d5::DecodePlannerRequestPayload(mismatched_mode.data(), mismatched_mode.size(), &decoded,
                                            &error));
  CHECK(error == "a non-velocity planner request must not carry a velocity guidance spec");
}

/// Byte offset of the fixed velocity-guidance spec block in one encoded planner request: after
/// the payload version, the seven fixed request fields, the task-identity flags and strings, and
/// the guidance mode.  The identity strings are the only variable part.
std::size_t VelocitySpecOffset(const PlannerRequest& request)
{
  return 4u + 7u * 8u + 2u * 4u + 6u * 4u + request.task.contract_identity.size() +
         request.task.vae_identity.size() + request.task.projection_identity.size() +
         request.task.model_identity.size() + request.task.source_revision_x2.size() +
         request.task.source_revision_mjlab.size() + 4u;
}

void SetPayloadU32(std::vector<unsigned char>* payload, std::size_t offset, std::uint32_t value)
{
  for (int index = 0; index < 4; ++index)
    (*payload)[offset + static_cast<std::size_t>(index)] =
        static_cast<unsigned char>((value >> (8 * index)) & 0xFFu);
}

void SetPayloadF32(std::vector<unsigned char>* payload, std::size_t offset, float value)
{
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  SetPayloadU32(payload, offset, bits);
}

/// Every structural guard of the fixed velocity-guidance spec block, on both sides of the wire.
/// The encode-side cases name the field; the decode-side cases mutate one field of a valid
/// payload, so the same rule is proven where an older or a hand-written peer could violate it.
void VelocityGuidanceSpecRefusals()
{
  std::string error;
  const PlannerRequest base = MakeExecutorRequest(12, 41);
  const x2::d5::DiffusionTaskMode kVelocity = x2::d5::DiffusionTaskMode::VELOCITY_GUIDANCE;
  const x2::d5::DiffusionTaskMode kUnguided = x2::d5::DiffusionTaskMode::UNGUIDED_CONTINUATION;
  const char* const kInactive = "a velocity planner request must carry an active velocity guidance spec";
  const char* const kPresent = "a non-velocity planner request must not carry a velocity guidance spec";
  const char* const kCost = "velocity guidance cost values must be finite with a positive std";
  const char* const kStrength = "velocity guidance strength must be a non-negative finite value";
  const char* const kClip = "velocity guidance gradient clip norm must be a positive finite value";
  const char* const kRows = "velocity guidance row range is outside the generated rows";
  std::vector<unsigned char> payload;

  const auto refused_at_encode = [&](const x2::d5::VelocityGuidanceSpec& spec,
                                     x2::d5::DiffusionTaskMode mode, const char* expected) {
    PlannerRequest request = base;
    request.guidance_mode = mode;
    request.velocity_guidance = spec;
    error.clear();
    const bool encoded = x2::d5::EncodePlannerRequestPayload(request, &payload, &error);
    CHECK(!encoded);
    if (!error.empty()) CHECK(error == expected);
  };

  // Presence: the overlay is active on exactly the velocity mode.
  x2::d5::VelocityGuidanceSpec inactive = FullVelocityGuidanceSpec();
  inactive.active = false;
  refused_at_encode(inactive, kVelocity, kInactive);
  refused_at_encode(FullVelocityGuidanceSpec(), kUnguided, kPresent);
  refused_at_encode(FullVelocityGuidanceSpec(), x2::d5::DiffusionTaskMode::KEYFRAME_INPAINTING,
                    kPresent);

  // Cost section: every guided value must be finite and std must be positive (the update divides
  // by it).
  const auto refused_with = [&](void (*mutate)(x2::d5::VelocityGuidanceSpec*), const char* expected) {
    x2::d5::VelocityGuidanceSpec spec = FullVelocityGuidanceSpec();
    mutate(&spec);
    refused_at_encode(spec, kVelocity, expected);
  };
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->goal_ch[0] = std::nanf(""); }, kCost);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->goal_ch[1] = INFINITY; }, kCost);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->mean[0] = -INFINITY; }, kCost);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->std[0] = 0.0f; }, kCost);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->std[1] = -0.5f; }, kCost);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->std[1] = std::nanf(""); }, kCost);

  // Step size and gradient clip.
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->strength = -0.25f; }, kStrength);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->strength = std::nanf(""); }, kStrength);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->strength = INFINITY; }, kStrength);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->gradient_clip_norm = 0.0f; }, kClip);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->gradient_clip_norm = -1.0f; }, kClip);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->gradient_clip_norm = std::nanf(""); }, kClip);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->gradient_clip_norm = INFINITY; }, kClip);

  // Row range: generated rows only, first <= last.
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->first_row = x2::d5::kCurrentRow; }, kRows);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) { spec->last_row = x2::d5::kWindowRows; }, kRows);
  refused_with([](x2::d5::VelocityGuidanceSpec* spec) {
    spec->first_row = x2::d5::kCurrentRow + 4;
    spec->last_row = x2::d5::kCurrentRow + 3;
  }, kRows);

  // The valid spec still encodes, so every refusal above is caused by the mutation.
  PlannerRequest request = base;
  request.guidance_mode = kVelocity;
  request.velocity_guidance = FullVelocityGuidanceSpec();
  error.clear();
  CHECK(x2::d5::EncodePlannerRequestPayload(request, &payload, &error));
  PlannerRequest decoded;
  CHECK(x2::d5::DecodePlannerRequestPayload(payload.data(), payload.size(), &decoded, &error));

  // Decode-side mutations of the same block.  Field offsets inside the spec: goal 0, mean 8,
  // std 16, strength 24, clip 28, first_row 32, last_row 36, active 40.
  const std::size_t spec = VelocitySpecOffset(request);
  const auto refused_at_decode = [&](const std::vector<unsigned char>& mutated, const char* expected) {
    error.clear();
    const bool decoded_ok =
        x2::d5::DecodePlannerRequestPayload(mutated.data(), mutated.size(), &decoded, &error);
    CHECK(!decoded_ok);
    if (!error.empty()) CHECK(error == expected);
  };
  std::vector<unsigned char> mutated = payload;
  SetPayloadF32(&mutated, spec + 24u, -0.5f);
  refused_at_decode(mutated, kStrength);
  mutated = payload;
  SetPayloadF32(&mutated, spec + 28u, 0.0f);
  refused_at_decode(mutated, kClip);
  mutated = payload;
  SetPayloadF32(&mutated, spec + 16u, 0.0f);
  refused_at_decode(mutated, kCost);
  mutated = payload;
  SetPayloadU32(&mutated, spec + 32u, static_cast<std::uint32_t>(x2::d5::kCurrentRow));
  refused_at_decode(mutated, kRows);
  mutated = payload;
  SetPayloadU32(&mutated, spec + 40u, 0u);
  refused_at_decode(mutated, kInactive);
  mutated = payload;
  SetPayloadU32(&mutated, spec + 40u, 2u);
  refused_at_decode(mutated, "velocity guidance active flag is not a 0/1 value");

  // Truncation: a block that ends inside the cost section and one that ends just before the
  // active flag are both refused, never partially read.
  error.clear();
  CHECK(!x2::d5::DecodePlannerRequestPayload(payload.data(), spec + 4u, &decoded, &error));
  CHECK(error == "planner request payload carries a truncated velocity guidance cost block");
  error.clear();
  CHECK(!x2::d5::DecodePlannerRequestPayload(payload.data(), spec + 40u, &decoded, &error));
  CHECK(error == "planner request payload carries a truncated velocity guidance spec");
}

void SamplerConfigRefusals()
{
  std::string error;
  FlowGrid six_step;
  CHECK(x2::d5::BuildFlowGrid(1000, 6, &six_step, &error));
  // Accepted: euler_x0 with the 6-step ladder and the empty schedule a schema-2 descriptor leaves.
  {
    Harness harness;
    harness.config.sampler_method = x2::d5::SamplerMethod::EULER_X0;
    harness.config.flow_grid = six_step;
    harness.config.alpha_bars.fill(0.0f);
    CHECK(harness.Init(&error));
  }
  // Refused: the flow method carries no grid at all.
  {
    Harness harness;
    harness.config.sampler_method = x2::d5::SamplerMethod::EULER_X0;
    harness.config.alpha_bars.fill(0.0f);
    CHECK(!harness.Init(&error));
    CHECK(error.find("flow grid") != std::string::npos);
  }
  // Refused: a hand-built ladder whose `valid` bit is clear.
  {
    Harness harness;
    harness.config.sampler_method = x2::d5::SamplerMethod::EULER_X0;
    harness.config.flow_grid = six_step;
    harness.config.flow_grid.valid = false;
    harness.config.alpha_bars.fill(0.0f);
    CHECK(!harness.Init(&error));
    CHECK(error.find("flow grid") != std::string::npos);
  }
  // Refused: a plausible ladder that is not the one derived from (max_level, steps).
  {
    Harness harness;
    harness.config.sampler_method = x2::d5::SamplerMethod::EULER_X0;
    harness.config.flow_grid = six_step;
    harness.config.flow_grid.levels[2] = 668;
    harness.config.alpha_bars.fill(0.0f);
    CHECK(!harness.Init(&error));
    CHECK(error.find("derived") != std::string::npos);
  }
  // Refused: the flow method with a diffusion schedule ONLY (no grid).
  {
    Harness harness;
    harness.config.sampler_method = x2::d5::SamplerMethod::EULER_X0;
    CHECK(!harness.Init(&error));
    CHECK(error.find("flow grid") != std::string::npos);
  }
  // Refused: the flow method that also carries a diffusion schedule (two rules in one config).
  {
    Harness harness;
    harness.config.sampler_method = x2::d5::SamplerMethod::EULER_X0;
    harness.config.flow_grid = six_step;
    CHECK(!harness.Init(&error));
    CHECK(error.find("diffusion schedule") != std::string::npos);
  }
  // Refused: a DDIM method with a flow grid only.  Its message is the exact pre-existing text.
  {
    Harness harness;
    harness.config.flow_grid = six_step;
    harness.config.alpha_bars.fill(0.0f);
    CHECK(!harness.Init(&error));
    CHECK(error == "alpha_bars must be finite, strictly positive and non-increasing");
  }
  // Refused: a DDIM method that carries both descriptions.
  {
    Harness harness;
    harness.config.flow_grid = six_step;
    CHECK(!harness.Init(&error));
    CHECK(error.find("must not carry a flow grid") != std::string::npos);
  }
  // Refused: an unknown method, whatever else the config carries.
  {
    Harness harness;
    harness.config.sampler_method = static_cast<x2::d5::SamplerMethod>(9);
    CHECK(!harness.Init(&error));
    CHECK(error.find("unknown sampler method") != std::string::npos);
  }
}

void FlowRequestCarriesTheSamplerConfig()
{
  Harness harness;
  std::string error;
  CHECK(x2::d5::BuildFlowGrid(1000, 6, &harness.config.flow_grid, &error));
  harness.config.sampler_method = x2::d5::SamplerMethod::EULER_X0;
  harness.config.alpha_bars.fill(0.0f);  // a flow config carries no diffusion schedule
  CHECK(harness.Init(&error));
  CHECK(harness.Bootstrap(8, 10));
  WarmupReport report;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK_EQ(harness.executor.submitted.size(), std::size_t{1});
  const PlannerRequest& request = harness.executor.submitted[0];
  CHECK(request.sampler_method == x2::d5::SamplerMethod::EULER_X0);
  CHECK(request.flow_grid.valid);
  CHECK_EQ(request.flow_grid.max_level, harness.config.flow_grid.max_level);
  CHECK_EQ(request.flow_grid.steps, harness.config.flow_grid.steps);
  for (int level = 0; level <= harness.config.flow_grid.steps; ++level) {
    CHECK_EQ(request.flow_grid.levels[static_cast<std::size_t>(level)],
             harness.config.flow_grid.levels[static_cast<std::size_t>(level)]);
  }
}

void RequestNoiseGeneratorDeterminism()
{
  const RequestRngState state = MakeConfig().initial_rng_state;
  RequestNoiseGenerator first(state);
  TokenWindow first_noise;
  CHECK(first.FillInitialNoise(&first_noise, nullptr));
  CHECK(first.state() != state);
  RequestNoiseGenerator second(state);
  TokenWindow second_noise;
  CHECK(second.FillInitialNoise(&second_noise, nullptr));
  for (int row = 0; row < kWindowRows; ++row) {
    for (int column = 0; column < kTokenDim; ++column) {
      CHECK(first_noise[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] ==
            second_noise[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)]);
    }
  }
  double sum = 0.0;
  for (int row = 0; row < kWindowRows; ++row) {
    for (int column = 0; column < kTokenDim; ++column) {
      const float value = first_noise[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
      CHECK(std::isfinite(value));
      sum += static_cast<double>(value) * static_cast<double>(value);
    }
  }
  CHECK(sum > 1000.0);
  // An all-zero state is replaced by the documented fallback so the stream is never degenerate.
  RequestNoiseGenerator zero_state(RequestRngState{});
  TokenWindow zero_noise;
  CHECK(zero_state.FillInitialNoise(&zero_noise, nullptr));
  CHECK(zero_noise[0][0] != 0.0f);
  CHECK(zero_state.state() == x2::d5::RequestNoiseGenerator(zero_state.state()).state());
  CHECK(zero_state.state()[0] != 0ull);
  // A fresh generator from the advanced state continues the stream instead of repeating it.
  RequestNoiseGenerator continued(first.state());
  TokenWindow continued_noise;
  CHECK(continued.FillInitialNoise(&continued_noise, nullptr));
  CHECK(continued_noise[0][0] != first_noise[0][0]);
}

void SpawnedWorkerSealedAssetTransport(const std::string& fixture_path,
                                       const std::string& channel_path)
{
  if (fixture_path.empty()) return;  // the required-argument failure is reported once above
  std::string error;

  // A missing verified asset is refused before any channel path or child process exists.
  {
    x2::d5::PlannerWorkerBootParams params;
    params.executable_path = fixture_path;
    params.request_channel_path = channel_path + ".v";
    SpawnedPlannerExecutor executor(params);
    CHECK(!executor.Start(&error));
    CHECK(error.find("denoiser") != std::string::npos);
    CHECK(!executor.worker_alive());
    CHECK(::access(params.request_channel_path.c_str(), F_OK) != 0);
  }

  // Changed bytes fail the real worker startup: the child consumes the sealed descriptor only and
  // has no pathname fallback.
  {
    x2::d5::PlannerWorkerBootParams params;
    params.executable_path = fixture_path;
    params.request_channel_path = channel_path + ".w";
    params.verified_denoiser_bytes = CorruptFixtureAssetBytes();
    params.ready_timeout_ms = 5000;
    params.shutdown_timeout_ms = 500;
    params.terminate_grace_ms = 200;
    SpawnedPlannerExecutor executor(params);
    CHECK(!executor.Start(&error));
    CHECK(executor.closed());
    CHECK(!executor.worker_alive());
  }

  // The sealed descriptor transports the verified bytes from a working directory that is not the
  // bundle, and it leaks neither the asset descriptor nor the IPC descriptor.
  const int fds_before = CountOpenFds();
  {
    x2::d5::PlannerWorkerBootParams params;
    params.executable_path = fixture_path;
    params.request_channel_path = channel_path + ".x";
    params.verified_denoiser_bytes = FixtureAssetBytes();
    params.ready_timeout_ms = 5000;
    params.shutdown_timeout_ms = 1000;
    params.terminate_grace_ms = 200;
    SpawnedPlannerExecutor executor(params);
    const std::string original_cwd = CurrentWorkingDirectory();
    CHECK(::chdir("/") == 0);
    const bool started = executor.Start(&error);
    CHECK(::chdir(original_cwd.c_str()) == 0);
    if (!started) {
      std::cerr << "FAIL: sealed asset transport start failed: " << error << "\n";
      ++failures;
    } else {
      CHECK(executor.worker_alive());
      CHECK(executor.RequestShutdown(&error));
      CHECK(executor.closed());
      CHECK(!executor.worker_alive());
    }
  }
  CHECK_EQ(CountOpenFds(), fds_before);

  // The worker itself refuses a missing descriptor, the removed pathname argument, an unsealed
  // descriptor and a sealed descriptor with changed bytes: there is no relative reopen and no
  // synthetic fallback.
  CHECK_EQ(RunWorkerDirectly(fixture_path, {channel_path + ".y"}), 2);
  CHECK_EQ(
      RunWorkerDirectly(fixture_path, {channel_path + ".z", "--denoiser", "/nonexistent.onnx"}),
      2);
  const int unsealed = MakeAssetMemFd(CorruptFixtureAssetBytes(), false);
  CHECK(unsealed >= 3);
  if (unsealed >= 3) {
    CHECK_EQ(RunWorkerDirectly(fixture_path,
                               {channel_path + ".u", "--denoiser-fd", std::to_string(unsealed)}),
             3);
    ::close(unsealed);
  }
  const int corrupt = MakeAssetMemFd(CorruptFixtureAssetBytes(), true);
  CHECK(corrupt >= 3);
  if (corrupt >= 3) {
    CHECK_EQ(RunWorkerWithChannel(fixture_path, channel_path + ".t",
                                  {"--denoiser-fd", std::to_string(corrupt)}),
             3);
    ::close(corrupt);
  }
}

void SpawnedWorkerNonblockingPartialSubmit(const std::string& fixture_path,
                                           const std::string& channel_path)
{
  if (fixture_path.empty()) return;  // the required-argument failure is reported once above
  std::string error;
  x2::d5::PlannerWorkerBootParams params;
  params.executable_path = fixture_path;
  params.request_channel_path = channel_path + ".n";
  params.verified_denoiser_bytes = FixtureAssetBytes();
  params.arguments = {"--delayed-read", "500"};
  params.ready_timeout_ms = 5000;
  params.shutdown_timeout_ms = 1000;
  params.terminate_grace_ms = 500;
  SpawnedPlannerExecutor executor(params);
  if (!executor.Start(&error)) {
    std::cerr << "FAIL: delayed-read worker start failed: " << error << "\n";
    ++failures;
    return;
  }

  // The regression forces real backpressure without any production socket tuning: the request
  // carries one deliberately oversized bounded identity string, so its serialized frame is larger
  // than the host's default AF_UNIX stream send buffer.  On the lane's evidence host that default
  // accepted 196608 bytes before EAGAIN (evidence/review-fix-executor/sndbuf_probe*), so a
  // non-reading reader must leave a partial frame behind and later polls must finish it.
  PlannerRequest request = MakeExecutorRequest(1, 40);
  request.task.contract_identity = std::string(400000, 'i');
  std::vector<unsigned char> encoded_request;
  CHECK(x2::d5::EncodePlannerRequestPayload(request, &encoded_request, &error));
  CHECK(encoded_request.size() + 16u > 262144u);
  const auto submit_started = std::chrono::steady_clock::now();
  CHECK(executor.Submit(request, &error));
  const auto submit_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - submit_started)
                                  .count();
  CHECK(submit_elapsed < 250);

  // Ownership is retained, so a partial frame can never be followed by a newer request on the
  // same byte stream.
  const PlannerRequest second = MakeExecutorRequest(2, 41);
  CHECK(!executor.Submit(second, &error));
  CHECK(error.find("already active") != std::string::npos);

  // Poll is nonblocking too, and reports no completion while the reader still holds the channel.
  std::vector<PlannerResult> results;
  const auto poll_started = std::chrono::steady_clock::now();
  CHECK(executor.Poll(&results, &error));
  const auto poll_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - poll_started)
                                .count();
  CHECK(poll_elapsed < 250);
  CHECK(results.empty());

  // Later polls advance the offset and complete the held request end to end.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (results.empty() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(executor.Poll(&results, &error));
  }
  CHECK_EQ(results.size(), 1u);
  if (!results.empty()) {
    CHECK(results[0].success);
    CHECK_EQ(results[0].request_id, request.request_id);
    CHECK_EQ(results[0].source_tick, request.source_tick);
  }

  // A second complete round trip proves the stream stayed byte-exact after the partial frame.
  const PlannerRequest third = MakeExecutorRequest(3, 42);  CHECK(executor.Submit(third, &error));
  std::vector<PlannerResult> completed;
  const auto second_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (completed.empty() && std::chrono::steady_clock::now() < second_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(executor.Poll(&completed, &error));
  }
  CHECK_EQ(completed.size(), 1u);
  if (!completed.empty()) CHECK_EQ(completed[0].request_id, third.request_id);

  CHECK(executor.RequestShutdown(&error));
  CHECK(executor.closed());
  CHECK(!executor.worker_alive());
}

void RealSpawnedWorkerRoundTripAndExactCleanup(const std::string& fixture_path,
                                               const std::string& channel_path)
{
  if (fixture_path.empty()) {
    std::cerr << "FAIL: the fixture executable path argument is required\n";
    ++failures;
    return;
  }
  Harness harness;
  std::string error;
  x2::d5::PlannerWorkerBootParams params;
  params.executable_path = fixture_path;
  params.request_channel_path = channel_path;
  params.verified_denoiser_bytes = FixtureAssetBytes();
  params.ready_timeout_ms = 5000;
  params.shutdown_timeout_ms = 2000;
  params.terminate_grace_ms = 500;
  SpawnedPlannerExecutor executor(params);
  CHECK(!executor.closed());
  CHECK(!executor.worker_alive());
  if (!executor.Start(&error)) {
    // Fail fast: the caller must pass an absolute fixture path (the CMake test command uses
    // $<TARGET_FILE:...>, which is absolute).
    std::cerr << "FAIL: spawned worker start failed: " << error << "\n";
    ++failures;
    return;
  }
  CHECK(executor.worker_alive());
  CHECK(!executor.closed());

  harness.BindCalls();
  if (!harness.runtime.Init(harness.config, &executor, &harness.packer, harness.decode_call,
                            harness.clock_call, &error)) {
    std::cerr << "FAIL: runtime init with the spawned executor failed: " << error << "\n";
    ++failures;
    return;
  }
  CHECK(harness.Bootstrap(8, 10));
  WarmupReport report;
  harness.clock.micros = 1000000;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::READY);
  CHECK_EQ(report.decoder_calls, 3);
  CHECK(harness.runtime.Activate(&error));

  // Drive real ticks until the worker answers.  The plan arrival tick is NOT asserted: a real
  // child process can answer inside the submitting tick or in a later one, and both are valid.
  // The asserted invariant is: the decoded latent is exactly the plan row for the tick that used
  // it, and no future row is ever decoded.
  DiffusionStepResult action;
  bool have_action = false;
  SourceTick tick = 41;
  SampleId sample = 21;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    const DiffusionStepResult step = harness.runtime.Step(
        MakeState(60.0f), MakeConditioning(6.0f), ProductionObservation(harness, sample, tick));
    if (step.status == DiffusionStatus::ACTION) {
      action = step;
      have_action = true;
      break;
    }
    CHECK_STATUS(step.status, DiffusionStatus::WAITING_FOR_PLAN);
    if (step.status != DiffusionStatus::WAITING_FOR_PLAN) break;
    harness.clock.micros += 1000;
    ++tick;
    ++sample;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(have_action);
  CHECK(!harness.runtime.faulted());
  CHECK_EQ(action.provenance.execution_tick, tick);
  CHECK(action.provenance.source_tick <= tick);
  CHECK(tick - action.provenance.source_tick <= static_cast<SourceTick>(kFutureSteps));
  // The fixture sampler encodes token row r as clean_latent_row7[c] + 0.25*r + 0.5*c; the test
  // packer normalizes by (value - 1) / 2 and denormalizes by value * 2 + 1.
  const int plan_row = static_cast<int>(tick - action.provenance.source_tick);
  const int token_row = kCurrentRow + plan_row;
  for (int column = 0; column < kLatentDim; ++column) {
    const float packed = (MakeLatent(2.25f)[static_cast<std::size_t>(column)] - 1.0f) / 2.0f;
    const float expected = (packed + 0.25f * static_cast<float>(token_row) +
                            0.5f * static_cast<float>(column)) * 2.0f + 1.0f;
    const float actual = action.raw_latent[static_cast<std::size_t>(column)];
    CHECK(std::fabs(actual - expected) <= 1.0e-5f);
  }
  for (int index = 0; index < kActionDim; ++index) {
    CHECK(std::isfinite(action.action[static_cast<std::size_t>(index)]));
  }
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

  // Release performs the exact bounded cleanup and reports real closed / worker_alive fields.
  const auto release_started = std::chrono::steady_clock::now();
  CHECK(harness.runtime.Release(&error));
  // A cooperative worker exits on the shutdown frame, so no terminate/kill escalation is needed.
  const auto release_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - release_started)
                                   .count();
  CHECK(release_elapsed < 1000);
  CHECK(executor.closed());
  CHECK(!executor.worker_alive());
  CHECK(harness.runtime.cleanup_confirmed());
  const DiffusionStepResult closed = harness.runtime.Step(
      MakeState(62.0f), MakeConditioning(6.0f), ProductionObservation(harness, 23, 43));
  CHECK_STATUS(closed.status, DiffusionStatus::RELEASED);
}

void FlowSamplerThroughSpawnedWorker(const std::string& fixture_path,
                                     const std::string& channel_path)
{
  if (fixture_path.empty()) return;  // the required-argument failure is reported once above
  Harness harness;
  std::string error;
  const int flow_steps = 6;
  CHECK(x2::d5::BuildFlowGrid(1000, flow_steps, &harness.config.flow_grid, &error));
  harness.config.sampler_method = x2::d5::SamplerMethod::EULER_X0;
  // A flow config carries no diffusion schedule: a schema-2 descriptor parses no `schedule` block,
  // so its alpha array stays the zeroed one.
  harness.config.alpha_bars.fill(0.0f);

  x2::d5::PlannerWorkerBootParams params;
  params.executable_path = fixture_path;
  params.request_channel_path = channel_path + ".f";
  params.verified_denoiser_bytes = FixtureAssetBytes();
  params.ready_timeout_ms = 5000;
  params.shutdown_timeout_ms = 2000;
  params.terminate_grace_ms = 500;
  SpawnedPlannerExecutor executor(params);
  if (!executor.Start(&error)) {
    std::cerr << "FAIL: flow worker start failed: " << error << "\n";
    ++failures;
    return;
  }
  harness.BindCalls();
  CHECK(harness.runtime.Init(harness.config, &executor, &harness.packer, harness.decode_call,
                             harness.clock_call, &error));
  CHECK(harness.Bootstrap(8, 10));
  WarmupReport report;
  harness.clock.micros = 1000000;
  CHECK(harness.runtime.Warmup(MakeState(50.0f), MakeConditioning(5.0f),
                               MakeObservation(20, 40, harness.clock.micros), &report, &error));
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::READY);
  CHECK(harness.runtime.Activate(&error));

  // Same bounded drive loop as the DDIM case: the plan arrival tick is not asserted, and the
  // asserted invariant is that the decoded latent is exactly the plan row for the tick that used
  // it.
  DiffusionStepResult action;
  bool have_action = false;
  SourceTick tick = 41;
  SampleId sample = 21;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    const DiffusionStepResult step = harness.runtime.Step(
        MakeState(60.0f), MakeConditioning(6.0f), ProductionObservation(harness, sample, tick));
    if (step.status == DiffusionStatus::ACTION) {
      action = step;
      have_action = true;
      break;
    }
    CHECK_STATUS(step.status, DiffusionStatus::WAITING_FOR_PLAN);
    if (step.status != DiffusionStatus::WAITING_FOR_PLAN) break;
    harness.clock.micros += 1000;
    ++tick;
    ++sample;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(have_action);
  CHECK(!harness.runtime.faulted());
  CHECK(tick >= action.provenance.source_tick);
  CHECK(tick - action.provenance.source_tick <= static_cast<SourceTick>(kFutureSteps));
  // The fixture flow sampler writes the generated latent rows exactly as the DDIM double does,
  // except that the LAST latent column holds the exact denoiser call count, which the test packer
  // denormalizes as `value * 2 + 1`.
  const int token_row = kCurrentRow + static_cast<int>(tick - action.provenance.source_tick);
  for (int column = 0; column < kLatentDim - 1; ++column) {
    const float packed = (MakeLatent(2.25f)[static_cast<std::size_t>(column)] - 1.0f) / 2.0f;
    const float expected = (packed + 0.25f * static_cast<float>(token_row) +
                            0.5f * static_cast<float>(column)) * 2.0f + 1.0f;
    const float actual = action.raw_latent[static_cast<std::size_t>(column)];
    CHECK(std::fabs(actual - expected) <= 1.0e-5f);
  }
  CHECK(action.raw_latent[static_cast<std::size_t>(kLatentDim - 1)] ==
        static_cast<float>(flow_steps) * 2.0f + 1.0f);
  for (int index = 0; index < kActionDim; ++index) {
    CHECK(std::isfinite(action.action[static_cast<std::size_t>(index)]));
  }

  CHECK(harness.runtime.Release(&error));
  CHECK(executor.closed());
  CHECK(!executor.worker_alive());
  CHECK(harness.runtime.cleanup_confirmed());
}

void FlowRequestGridIsRederivedByTheWorker(const std::string& fixture_path,
                                           const std::string& channel_path)
{
  if (fixture_path.empty()) return;  // the required-argument failure is reported once above
  std::string error;
  x2::d5::PlannerWorkerBootParams params;
  params.executable_path = fixture_path;
  params.request_channel_path = channel_path + ".r";
  params.verified_denoiser_bytes = FixtureAssetBytes();
  params.ready_timeout_ms = 5000;
  params.shutdown_timeout_ms = 1000;
  params.terminate_grace_ms = 200;
  SpawnedPlannerExecutor executor(params);
  if (!executor.Start(&error)) {
    std::cerr << "FAIL: flow worker start failed: " << error << "\n";
    ++failures;
    return;
  }
  // The frozen unguided clean mask and the frozen horizon, so the request passes the request
  // validation for a reason other than the ladder.
  PlannerRequest request = MakeExecutorRequest(1, 40);
  request.sampler_method = x2::d5::SamplerMethod::EULER_X0;
  CHECK(x2::d5::BuildFlowGrid(1000, 6, &request.flow_grid, &error));
  for (int row = 0; row <= kCurrentRow; ++row) request.clean_mask.state_clean[row] = 1;
  for (int row = 0; row < kPastSteps; ++row) request.clean_mask.latent_clean[row] = 1;
  // One level moved by one: still strictly descending and distinct, still starting at 1000 and
  // ending at 0, and still not the ladder derived from (1000, 6).
  request.flow_grid.levels[3] = 501;
  CHECK(executor.Submit(request, &error));
  std::vector<PlannerResult> results;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (results.empty() && std::chrono::steady_clock::now() < deadline) {
    CHECK(executor.Poll(&results, &error));
    if (results.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK_EQ(results.size(), std::size_t{1});
  if (!results.empty()) {
    CHECK(!results.back().success);
    CHECK(results.back().error.find("does not equal the grid derived") != std::string::npos);
  }
  CHECK(executor.RequestShutdown(&error));
  CHECK(executor.closed());
  CHECK(!executor.worker_alive());
}

void RealStuckWorkerCleanupEscalates(const std::string& fixture_path,
                                     const std::string& stuck_channel_path)
{
  if (fixture_path.empty()) return;  // the required-argument failure is reported once above
  std::string error;

  // Direct executor boundary: the bounded terminate/kill/reap escalation reaps the exact child,
  // and the real closed / worker_alive fields are reported.
  x2::d5::PlannerWorkerBootParams params;
  params.executable_path = fixture_path;
  params.request_channel_path = stuck_channel_path;
  params.verified_denoiser_bytes = FixtureAssetBytes();
  params.arguments.push_back("--stuck");
  params.ready_timeout_ms = 5000;
  params.shutdown_timeout_ms = 100;
  params.terminate_grace_ms = 100;
  SpawnedPlannerExecutor executor(params);
  if (!executor.Start(&error)) {
    std::cerr << "FAIL: stuck-worker start failed: " << error << "\n";
    ++failures;
    return;
  }
  CHECK(executor.worker_alive());
  PlannerRequest request;
  request.request_id = 1;
  request.task = MakeConfig().task;
  request.valid_from_tick = 40;
  request.valid_until_tick = 40 + kFutureSteps;
  CHECK(executor.Submit(request, &error));
  const auto direct_started = std::chrono::steady_clock::now();
  // The bound is shutdown_timeout + terminate_grace (the fixture ignores SIGTERM) with slack.
  CHECK(executor.RequestShutdown(&error));
  const auto direct_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - direct_started)
                                  .count();
  CHECK(direct_elapsed < 3000);
  CHECK(executor.closed());
  CHECK(!executor.worker_alive());

  // Owner boundary: release of a resistant worker still confirms the exact cleanup.
  x2::d5::PlannerWorkerBootParams owner_params = params;
  owner_params.request_channel_path = stuck_channel_path + "2";
  SpawnedPlannerExecutor owner_executor(owner_params);
  if (!owner_executor.Start(&error)) {
    std::cerr << "FAIL: stuck-worker start for the owner failed: " << error << "\n";
    ++failures;
    return;
  }
  Harness harness;
  harness.BindCalls();
  CHECK(harness.runtime.Init(harness.config, &owner_executor, &harness.packer, harness.decode_call,
                             harness.clock_call, &error));
  const auto owner_started = std::chrono::steady_clock::now();
  CHECK(harness.runtime.Release(&error));
  const auto owner_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - owner_started)
                                 .count();
  CHECK(owner_elapsed < 3000);
  CHECK(harness.runtime.cleanup_confirmed());
  CHECK(harness.runtime.lifecycle() == DiffusionLifecycle::RELEASED);
  CHECK(owner_executor.closed());
  CHECK(!owner_executor.worker_alive());
}
