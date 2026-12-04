// D5 worker protocol: the little-endian payload writer and reader, the lifecycle and status
// names, the immutable task identity and the worker framing and payload codecs.
//
// The frame header is magic/version/kind/payload_bytes and the payload is little-endian
// throughout.  The owner and the planner worker are the only users; the per-cycle window trace
// shares the little-endian writer so both binary artefacts keep one byte order.
//
// Behavior authority (read-only reference):
//   ../mjlab/src/mjlab/tasks/tracking/diffusion/async_latent_runtime.py

#include "x2_rl_deploy_controller/diffusion_protocol.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_internal.h"
#include "x2_rl_deploy_controller/diffusion_velocity_guidance.h"

namespace x2::d5 {

// ---------------------------------------------------------------------------
// Little-endian payload writer and reader
// ---------------------------------------------------------------------------

void AppendU16(std::vector<unsigned char>* out, std::uint16_t value)
{
  out->push_back(static_cast<unsigned char>(value & 0xFFu));
  out->push_back(static_cast<unsigned char>((value >> 8) & 0xFFu));
}

void AppendU32(std::vector<unsigned char>* out, std::uint32_t value)
{
  for (int shift = 0; shift < 32; shift += 8) {
    out->push_back(static_cast<unsigned char>((value >> shift) & 0xFFu));
  }
}

/// Signed 32-bit field: the same little-endian width as `AppendU32`, with the two's-complement
/// bit pattern preserved.  The flow ladder is the only signed field in the request payload.
void AppendI32(std::vector<unsigned char>* out, std::int32_t value)
{
  AppendU32(out, static_cast<std::uint32_t>(value));
}

void AppendU64(std::vector<unsigned char>* out, std::uint64_t value)
{
  for (int shift = 0; shift < 64; shift += 8) {
    out->push_back(static_cast<unsigned char>((value >> shift) & 0xFFu));
  }
}

void AppendI64(std::vector<unsigned char>* out, std::int64_t value)
{
  AppendU64(out, static_cast<std::uint64_t>(value));
}

void AppendF32(std::vector<unsigned char>* out, float value)
{
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value), "float32 payload encoding requires 32-bit float");
  std::memcpy(&bits, &value, sizeof(bits));
  AppendU32(out, bits);
}

void AppendFloatArray(std::vector<unsigned char>* out, const float* values, std::size_t count)
{
  for (std::size_t index = 0; index < count; ++index) AppendF32(out, values[index]);
}

void AppendByteArray(std::vector<unsigned char>* out, const unsigned char* values, std::size_t count)
{
  out->insert(out->end(), values, values + count);
}

void AppendString(std::vector<unsigned char>* out, const std::string& value)
{
  AppendU32(out, static_cast<std::uint32_t>(value.size()));
  AppendByteArray(out, reinterpret_cast<const unsigned char*>(value.data()), value.size());
}

void AppendTokenWindow(std::vector<unsigned char>* out, const TokenWindow& tokens)
{
  AppendFloatArray(out, &tokens[0][0], kTokenValueCount);
}

bool ReadTokenWindow(PayloadReader* reader, TokenWindow* tokens)
{
  return reader->ReadFloatArray(&(*tokens)[0][0], kTokenValueCount);
}

void AppendTaskIdentity(std::vector<unsigned char>* out, const TaskIdentity& task)
{
  AppendU32(out, static_cast<std::uint32_t>(task.task_mode));
  AppendU32(out, task.unguided ? 1u : 0u);
  AppendString(out, task.contract_identity);
  AppendString(out, task.vae_identity);
  AppendString(out, task.projection_identity);
  AppendString(out, task.model_identity);
  AppendString(out, task.source_revision_x2);
  AppendString(out, task.source_revision_mjlab);
}

bool ReadTaskIdentity(PayloadReader* reader, TaskIdentity* task)
{
  const std::uint32_t mode = reader->ReadU32();
  const std::uint32_t unguided = reader->ReadU32();
  if (!reader->ok()) return false;
  if (mode != static_cast<std::uint32_t>(kFrozenTaskMode)) return false;
  if (unguided > 1u) return false;
  task->task_mode = kFrozenTaskMode;
  task->unguided = unguided == 1u;
  task->contract_identity = reader->ReadString(kMaxIdentityStringBytes);
  task->vae_identity = reader->ReadString(kMaxIdentityStringBytes);
  task->projection_identity = reader->ReadString(kMaxIdentityStringBytes);
  task->model_identity = reader->ReadString(kMaxIdentityStringBytes);
  task->source_revision_x2 = reader->ReadString(kMaxIdentityStringBytes);
  task->source_revision_mjlab = reader->ReadString(kMaxIdentityStringBytes);
  return reader->ok();
}

// ---------------------------------------------------------------------------
// Velocity-guidance spec block
// ---------------------------------------------------------------------------

namespace {

void AppendVelocityGuidanceSpec(std::vector<unsigned char>* out, const VelocityGuidanceSpec& spec)
{
  AppendFloatArray(out, spec.goal_ch.data(), 2);
  AppendFloatArray(out, spec.mean.data(), 2);
  AppendFloatArray(out, spec.std.data(), 2);
  AppendF32(out, spec.strength);
  AppendF32(out, spec.gradient_clip_norm);
  AppendI32(out, spec.first_row);
  AppendI32(out, spec.last_row);
  AppendU32(out, spec.active ? 1u : 0u);
}

bool ReadVelocityGuidanceSpec(PayloadReader* reader, DiffusionTaskMode mode,
                              VelocityGuidanceSpec* spec, std::string* error)
{
  VelocityGuidanceSpec decoded;
  if (!reader->ReadFloatArray(decoded.goal_ch.data(), 2) ||
      !reader->ReadFloatArray(decoded.mean.data(), 2) ||
      !reader->ReadFloatArray(decoded.std.data(), 2)) {
    if (error != nullptr)
      *error = "planner request payload carries a truncated velocity guidance cost block";
    return false;
  }
  decoded.strength = reader->ReadF32();
  decoded.gradient_clip_norm = reader->ReadF32();
  decoded.first_row = reader->ReadI32();
  decoded.last_row = reader->ReadI32();
  const std::uint32_t active = reader->ReadU32();
  if (!reader->ok()) {
    if (error != nullptr) *error = "planner request payload carries a truncated velocity guidance spec";
    return false;
  }
  if (active > 1u) {
    if (error != nullptr) *error = "velocity guidance active flag is not a 0/1 value";
    return false;
  }
  decoded.active = active == 1u;
  if (!ValidateVelocityGuidanceSpec(mode, decoded, error)) return false;
  *spec = decoded;
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Lifecycle and status names
// ---------------------------------------------------------------------------

const char* DiffusionLifecycleName(DiffusionLifecycle lifecycle)
{
  switch (lifecycle) {
    case DiffusionLifecycle::LOADING:
      return "loading";
    case DiffusionLifecycle::BOOTSTRAPPING:
      return "bootstrapping";
    case DiffusionLifecycle::WARMING:
      return "warming";
    case DiffusionLifecycle::READY:
      return "ready";
    case DiffusionLifecycle::ACTIVE:
      return "active";
    case DiffusionLifecycle::FAULT:
      return "fault";
    case DiffusionLifecycle::RELEASED:
      return "released";
    case DiffusionLifecycle::SHUTDOWN:
      return "shutdown";
  }
  return "unknown";
}

const char* DiffusionStatusName(DiffusionStatus status)
{
  switch (status) {
    case DiffusionStatus::ACTION:
      return "action";
    case DiffusionStatus::WAITING_FOR_PLAN:
      return "waiting_for_plan";
    case DiffusionStatus::BOOTSTRAP_REQUIRED:
      return "bootstrap_required";
    case DiffusionStatus::AWAITING_EXECUTION_ACK:
      return "awaiting_execution_ack";
    case DiffusionStatus::PLAN_NOT_YET_VALID:
      return "plan_not_yet_valid";
    case DiffusionStatus::PLAN_EXHAUSTED:
      return "plan_exhausted";
    case DiffusionStatus::SOURCE_TOO_OLD:
      return "source_too_old";
    case DiffusionStatus::SOURCE_IN_FUTURE:
      return "source_in_future";
    case DiffusionStatus::INVALID_PLAN:
      return "invalid_plan";
    case DiffusionStatus::PLANNER_FAILURE:
      return "planner_failure";
    case DiffusionStatus::DECODE_FAILURE:
      return "decode_failure";
    case DiffusionStatus::INVALID_INPUT:
      return "invalid_input";
    case DiffusionStatus::RESET:
      return "reset";
    case DiffusionStatus::RELEASED:
      return "released";
    case DiffusionStatus::SHUTDOWN:
      return "shutdown";
  }
  return "unknown";
}

// ---------------------------------------------------------------------------
// Immutable task identity
// ---------------------------------------------------------------------------

bool TaskIdentityMatches(const TaskIdentity& a, const TaskIdentity& b)
{
  return a.contract_identity == b.contract_identity && a.vae_identity == b.vae_identity &&
         a.projection_identity == b.projection_identity && a.model_identity == b.model_identity &&
         a.source_revision_x2 == b.source_revision_x2 &&
         a.source_revision_mjlab == b.source_revision_mjlab && a.task_mode == b.task_mode &&
         a.unguided == b.unguided;
}

bool TaskIdentityIsUnguided(const TaskIdentity& identity)
{
  return identity.task_mode == kFrozenTaskMode && identity.unguided;
}

// ---------------------------------------------------------------------------
// Worker framing and payload codecs
// ---------------------------------------------------------------------------

bool EncodeWorkerFrame(WorkerMessageKind kind, const std::vector<unsigned char>& payload,
                       std::vector<unsigned char>* frame, std::string* error)
{
  if (frame == nullptr) {
    if (error != nullptr) *error = "worker frame target is null";
    return false;
  }
  const std::uint32_t raw_kind = static_cast<std::uint32_t>(kind);
  if (raw_kind < static_cast<std::uint32_t>(WorkerMessageKind::READY) ||
      raw_kind > static_cast<std::uint32_t>(WorkerMessageKind::SHUTDOWN)) {
    if (error != nullptr) *error = "worker frame kind is not a declared message kind";
    return false;
  }
  if (payload.size() > kMaxWorkerMessageBytes) {
    if (error != nullptr) *error = "worker message exceeds the 8 MiB message cap";
    return false;
  }
  frame->clear();
  frame->reserve(kWorkerFrameHeaderBytes + payload.size());
  AppendU32(frame, kWorkerFrameMagic);
  AppendU16(frame, kWorkerFrameVersion);
  AppendU16(frame, 0u);
  AppendU32(frame, raw_kind);
  AppendU32(frame, static_cast<std::uint32_t>(payload.size()));
  frame->insert(frame->end(), payload.begin(), payload.end());
  return true;
}

bool DecodeWorkerFrame(const unsigned char* data, std::size_t size, WorkerMessageKind* kind,
                       std::vector<unsigned char>* payload, std::string* error)
{
  if (data == nullptr || kind == nullptr || payload == nullptr) {
    if (error != nullptr) *error = "worker frame decode received a null argument";
    return false;
  }
  if (size < kWorkerFrameHeaderBytes) {
    if (error != nullptr) *error = "worker frame is shorter than its fixed header";
    return false;
  }
  PayloadReader reader(data, size);
  const std::uint32_t magic = reader.ReadU32();
  const std::uint16_t version = reader.ReadU16();
  const std::uint16_t reserved = reader.ReadU16();
  const std::uint32_t raw_kind = reader.ReadU32();
  const std::uint32_t payload_bytes = reader.ReadU32();
  if (!reader.ok()) {
    if (error != nullptr) *error = "worker frame header is truncated";
    return false;
  }
  if (magic != kWorkerFrameMagic) {
    if (error != nullptr) *error = "worker frame magic mismatch";
    return false;
  }
  if (version != kWorkerFrameVersion) {
    if (error != nullptr) *error = "worker frame version is not supported";
    return false;
  }
  if (reserved != 0u) {
    if (error != nullptr) *error = "worker frame reserved field is not zero";
    return false;
  }
  if (raw_kind < static_cast<std::uint32_t>(WorkerMessageKind::READY) ||
      raw_kind > static_cast<std::uint32_t>(WorkerMessageKind::SHUTDOWN)) {
    if (error != nullptr) *error = "worker frame carries an unknown message kind";
    return false;
  }
  if (payload_bytes > kMaxWorkerMessageBytes) {
    if (error != nullptr) *error = "worker message exceeds the 8 MiB message cap";
    return false;
  }
  if (payload_bytes != size - kWorkerFrameHeaderBytes) {
    if (error != nullptr) *error = "worker frame payload length does not match its frame size";
    return false;
  }
  *kind = static_cast<WorkerMessageKind>(raw_kind);
  payload->assign(data + kWorkerFrameHeaderBytes, data + size);
  return true;
}

bool EncodePlannerRequestPayload(const PlannerRequest& request, std::vector<unsigned char>* payload,
                                 std::string* error)
{
  if (payload == nullptr) {
    if (error != nullptr) *error = "planner request payload target is null";
    return false;
  }
  if (!TaskIdentityIsUnguided(request.task)) {
    if (error != nullptr) *error = "planner request task mode is not unguided continuation";
    return false;
  }
  if (!IsSupportedGuidanceMode(request.guidance_mode)) {
    if (error != nullptr) *error = "planner request guidance mode is not supported";
    return false;
  }
  if (!ValidateVelocityGuidanceSpec(request.guidance_mode, request.velocity_guidance, error))
    return false;
  // The sampler block is framed from the request's own fields, so a request whose method is not
  // one of the two rules, or whose ladder is outside the frozen bound, cannot be framed at all.
  // This is what keeps the `steps + 1` level loop inside `FlowGrid::levels`.
  if (request.sampler_method != SamplerMethod::DDIM &&
      request.sampler_method != SamplerMethod::EULER_X0) {
    if (error != nullptr) *error = "the planner request declares an unknown sampler method";
    return false;
  }
  if (request.flow_grid.steps < 0 || request.flow_grid.steps > kMaxFlowUpdates) {
    if (error != nullptr) *error = "the planner request flow step count is outside the frozen bound";
    return false;
  }
  // A DDIM request is described by its schedule alone, so it carries the empty ladder.
  if (request.sampler_method == SamplerMethod::DDIM && request.flow_grid.steps != 0) {
    if (error != nullptr) *error = "a DDIM planner request must carry an empty flow ladder";
    return false;
  }
  payload->clear();
  AppendU32(payload, kPayloadVersion);
  AppendU64(payload, request.request_id);
  AppendU64(payload, request.policy_generation);
  AppendU64(payload, request.trial_generation);
  AppendU64(payload, request.source_sample_id);
  AppendU64(payload, request.source_tick);
  AppendI64(payload, request.source_time_us);
  AppendI64(payload, request.source_frame);
  AppendTaskIdentity(payload, request.task);
  AppendU32(payload, static_cast<std::uint32_t>(request.guidance_mode));
  // Fixed 44-byte spec block, read back in this exact order.  The block is always present so
  // the sampler and horizon blocks keep their relative offsets; a non-velocity request writes
  // the inactive default.
  AppendVelocityGuidanceSpec(payload, request.velocity_guidance);
  AppendTokenWindow(payload, request.clean_tokens);
  AppendByteArray(payload, request.clean_mask.state_clean.data(), kWindowRows);
  AppendByteArray(payload, request.clean_mask.latent_clean.data(), kWindowRows);
  AppendFloatArray(payload, request.conditioning.data(), kConditioningDim);
  AppendTokenWindow(payload, request.initial_noise);
  AppendFloatArray(payload, request.alpha_bars.data(), kScheduleLevels);
  // Sampler block, read back in this exact order: the update rule as u32, the flow step count as
  // u32, then `steps + 1` signed levels.  A DDIM request declares zero steps and one level, so the
  // block occupies the same four bytes plus one level and the layout stays one fixed shape.
  AppendU32(payload, static_cast<std::uint32_t>(request.sampler_method));
  AppendU32(payload, static_cast<std::uint32_t>(request.flow_grid.steps));
  for (int level = 0; level <= request.flow_grid.steps; ++level) {
    AppendI32(payload, request.flow_grid.levels[static_cast<std::size_t>(level)]);
  }
  AppendU64(payload, request.valid_from_tick);
  AppendU64(payload, request.valid_until_tick);
  if (payload->size() > kMaxWorkerMessageBytes) {
    if (error != nullptr) *error = "encoded planner request exceeds the 8 MiB message cap";
    return false;
  }
  return true;
}

bool DecodePlannerRequestPayload(const unsigned char* data, std::size_t size, PlannerRequest* request,
                                 std::string* error)
{
  if (data == nullptr || request == nullptr) {
    if (error != nullptr) *error = "planner request decode received a null argument";
    return false;
  }
  if (size > kMaxWorkerMessageBytes) {
    if (error != nullptr) *error = "planner request payload exceeds the 8 MiB message cap";
    return false;
  }
  PlannerRequest decoded;
  PayloadReader reader(data, size);
  if (reader.ReadU32() != kPayloadVersion) {
    if (error != nullptr) *error = "planner request payload version is not supported";
    return false;
  }
  decoded.request_id = reader.ReadU64();
  decoded.policy_generation = reader.ReadU64();
  decoded.trial_generation = reader.ReadU64();
  decoded.source_sample_id = reader.ReadU64();
  decoded.source_tick = reader.ReadU64();
  decoded.source_time_us = reader.ReadI64();
  decoded.source_frame = reader.ReadI64();
  if (!ReadTaskIdentity(&reader, &decoded.task)) {
    if (error != nullptr) *error = "planner request payload carries an invalid task identity";
    return false;
  }
  const std::uint32_t guidance_mode = reader.ReadU32();
  if (!reader.ok()) {
    if (error != nullptr) *error = "planner request payload carries an unknown guidance mode";
    return false;
  }
  // Only the three implemented modes are accepted: an unknown mode is rejected here, before any
  // mask or sampler rule can be selected from it.
  if (guidance_mode > static_cast<std::uint32_t>(DiffusionTaskMode::VELOCITY_GUIDANCE)) {
    if (error != nullptr) *error = "planner request payload carries an unknown guidance mode";
    return false;
  }
  decoded.guidance_mode = static_cast<DiffusionTaskMode>(guidance_mode);
  if (!IsSupportedGuidanceMode(decoded.guidance_mode)) {
    if (error != nullptr) *error = "planner request payload carries an unknown guidance mode";
    return false;
  }
  // The fixed spec block sits directly after the mode, before the token window.
  if (!ReadVelocityGuidanceSpec(&reader, decoded.guidance_mode, &decoded.velocity_guidance, error))
    return false;
  if (!ReadTokenWindow(&reader, &decoded.clean_tokens)) {
    if (error != nullptr) *error = "planner request payload carries a truncated clean window";
    return false;
  }
  if (!reader.ReadByteArray(decoded.clean_mask.state_clean.data(), kWindowRows) ||
      !reader.ReadByteArray(decoded.clean_mask.latent_clean.data(), kWindowRows)) {
    if (error != nullptr) *error = "planner request payload carries a truncated clean mask";
    return false;
  }
  for (int row = 0; row < kWindowRows; ++row) {
    if (decoded.clean_mask.state_clean[static_cast<std::size_t>(row)] > 1u ||
        decoded.clean_mask.latent_clean[static_cast<std::size_t>(row)] > 1u) {
      if (error != nullptr) *error = "planner request clean mask is not a 0/1 mask";
      return false;
    }
  }
  if (!reader.ReadFloatArray(decoded.conditioning.data(), kConditioningDim)) {
    if (error != nullptr) *error = "planner request payload carries truncated conditioning";
    return false;
  }
  if (!ReadTokenWindow(&reader, &decoded.initial_noise)) {
    if (error != nullptr) *error = "planner request payload carries truncated initial noise";
    return false;
  }
  if (!reader.ReadFloatArray(decoded.alpha_bars.data(), kScheduleLevels)) {
    if (error != nullptr) *error = "planner request payload carries a truncated alpha schedule";
    return false;
  }
  // Sampler block: the method domain and step bound are checked before the ladder is read.
  const std::uint32_t sampler_method = reader.ReadU32();
  const std::uint32_t flow_steps = reader.ReadU32();
  if (!reader.ok()) {
    if (error != nullptr) *error = "planner request payload carries a truncated sampler block";
    return false;
  }
  if (sampler_method > static_cast<std::uint32_t>(SamplerMethod::EULER_X0)) {
    if (error != nullptr) *error = "planner request payload carries an unknown sampler method";
    return false;
  }
  if (flow_steps > static_cast<std::uint32_t>(kMaxFlowUpdates)) {
    if (error != nullptr) *error = "planner request payload declares a flow step count outside the frozen bound";
    return false;
  }
  std::array<int, kMaxFlowUpdates + 1> declared_levels{};
  for (std::uint32_t level = 0; level <= flow_steps; ++level) {
    declared_levels[static_cast<std::size_t>(level)] = reader.ReadI32();
  }
  if (!reader.ok()) {
    if (error != nullptr) *error = "planner request payload carries a truncated sampler ladder";
    return false;
  }
  if (sampler_method == static_cast<std::uint32_t>(SamplerMethod::DDIM) && flow_steps != 0u) {
    if (error != nullptr) *error = "a DDIM planner request must carry an empty flow ladder";
    return false;
  }
  decoded.sampler_method = static_cast<SamplerMethod>(sampler_method);
  decoded.flow_grid.max_level = declared_levels[0];
  decoded.flow_grid.steps = static_cast<int>(flow_steps);
  for (int level = 0; level <= decoded.flow_grid.steps; ++level) {
    decoded.flow_grid.levels[static_cast<std::size_t>(level)] =
        declared_levels[static_cast<std::size_t>(level)];
  }
  decoded.valid_from_tick = reader.ReadU64();
  decoded.valid_until_tick = reader.ReadU64();
  if (!reader.AtEnd()) {
    if (error != nullptr) *error = "planner request payload has trailing or truncated bytes";
    return false;
  }
  if (!IsFinite(decoded.clean_tokens) || !IsFinite(decoded.initial_noise) ||
      !IsFinite(decoded.conditioning)) {
    if (error != nullptr) *error = "planner request payload contains a non-finite value";
    return false;
  }
  *request = decoded;
  return true;
}

bool EncodePlannerResultPayload(const PlannerResult& result, std::vector<unsigned char>* payload,
                                std::string* error)
{
  if (payload == nullptr) {
    if (error != nullptr) *error = "planner result payload target is null";
    return false;
  }
  if (result.error.size() > kMaxErrorTextBytes) {
    if (error != nullptr) *error = "planner result error text exceeds its bound";
    return false;
  }
  payload->clear();
  AppendU32(payload, kPayloadVersion);
  AppendU64(payload, result.request_id);
  AppendU64(payload, result.policy_generation);
  AppendU64(payload, result.trial_generation);
  AppendU64(payload, result.source_sample_id);
  AppendU64(payload, result.source_tick);
  AppendU64(payload, result.valid_until_tick);
  AppendI64(payload, result.produced_time_us);
  AppendU32(payload, result.success ? 1u : 0u);
  AppendString(payload, result.error);
  AppendTokenWindow(payload, result.tokens);
  if (payload->size() > kMaxWorkerMessageBytes) {
    if (error != nullptr) *error = "encoded planner result exceeds the 8 MiB message cap";
    return false;
  }
  return true;
}

bool DecodePlannerResultPayload(const unsigned char* data, std::size_t size, PlannerResult* result,
                                std::string* error)
{
  if (data == nullptr || result == nullptr) {
    if (error != nullptr) *error = "planner result decode received a null argument";
    return false;
  }
  if (size > kMaxWorkerMessageBytes) {
    if (error != nullptr) *error = "planner result payload exceeds the 8 MiB message cap";
    return false;
  }
  PlannerResult decoded;
  PayloadReader reader(data, size);
  if (reader.ReadU32() != kPayloadVersion) {
    if (error != nullptr) *error = "planner result payload version is not supported";
    return false;
  }
  decoded.request_id = reader.ReadU64();
  decoded.policy_generation = reader.ReadU64();
  decoded.trial_generation = reader.ReadU64();
  decoded.source_sample_id = reader.ReadU64();
  decoded.source_tick = reader.ReadU64();
  decoded.valid_until_tick = reader.ReadU64();
  decoded.produced_time_us = reader.ReadI64();
  const std::uint32_t success = reader.ReadU32();
  if (!reader.ok() || success > 1u) {
    if (error != nullptr) *error = "planner result payload carries an invalid success flag";
    return false;
  }
  decoded.success = success == 1u;
  decoded.error = reader.ReadString(kMaxErrorTextBytes);
  if (!ReadTokenWindow(&reader, &decoded.tokens)) {
    if (error != nullptr) *error = "planner result payload carries a truncated token window";
    return false;
  }
  if (!reader.AtEnd()) {
    if (error != nullptr) *error = "planner result payload has trailing or truncated bytes";
    return false;
  }
  if (decoded.success && !IsFinite(decoded.tokens)) {
    if (error != nullptr) *error = "planner result payload contains a non-finite token value";
    return false;
  }
  *result = decoded;
  return true;
}

}  // namespace x2::d5
