#include "x2_rl_deploy_controller/diffusion_guidance.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <set>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/detail/yaml_fields.h"

// Pure keyframe-guidance helpers for the X2 D5 diffusion controller.
//
// This file owns the `x2-d5-guidance-reference-v1` table validator, the fixed engagement
// alignment and the 16/30 target selection.  It reads no file (the bundle closure supplies the
// verified bytes) and applies no normalization: the caller packs the aligned world states with
// the shared world_to_hybrid / statistics equations.

namespace x2::d5 {
namespace {

using x2::detail::Fail;
using x2::detail::FloatSequence;
using x2::detail::IsSha256Hex;
using x2::detail::StrictMap;
using x2::detail::StringField;

constexpr char kGuidanceFormat[] = "x2-d5-guidance-reference";
constexpr char kRootBodyName[] = "pelvis";
constexpr float kMinQuaternionNorm = 1.0e-6f;

/// One finite float read from JSON.  The value is read at source precision, then checked again
/// after the float32 cast so a finite double that overflows float32 is rejected.
bool FloatField(const YAML::Node &node, const std::string &where, float *value, std::string *error)
{
  if (!node || !node.IsScalar()) return Fail(error, where + " must be numeric");
  double number = 0.0;
  try {
    number = node.as<double>();
  } catch (const YAML::Exception &) {
    return Fail(error, where + " must be numeric");
  }
  if (!std::isfinite(number)) return Fail(error, where + " must be finite");
  const float converted = static_cast<float>(number);
  if (!std::isfinite(converted)) return Fail(error, where + " overflows float32");
  *value = converted;
  return true;
}

bool BodySequence(const YAML::Node &node, const std::string &where,
                  std::array<Vector3, kBodyCount> *out, std::string *error)
{
  if (!node || !node.IsSequence() || node.size() != static_cast<std::size_t>(kBodyCount)) {
    return Fail(error, where + " must have exactly " + std::to_string(kBodyCount) + " entries");
  }
  std::vector<float> scratch;
  for (int body = 0; body < kBodyCount; ++body) {
    if (!FloatSequence(node[static_cast<std::size_t>(body)],
                       where + "[" + std::to_string(body) + "]", 3, &scratch, error)) {
      return false;
    }
    (*out)[static_cast<std::size_t>(body)] = {scratch[0], scratch[1], scratch[2]};
  }
  return true;
}

bool ParseFrame(const YAML::Node &node, const std::string &where, WorldState *state, std::string *error)
{
  if (!StrictMap(node, {"root_position", "root_quaternion_wxyz", "root_linear_velocity",
                        "root_angular_velocity", "body_positions", "body_linear_velocities"},
                 where, error)) {
    return false;
  }
  std::vector<float> scratch;
  if (!FloatSequence(node["root_position"], where + ".root_position", 3, &scratch, error)) return false;
  state->root_position = {scratch[0], scratch[1], scratch[2]};
  if (!FloatSequence(node["root_quaternion_wxyz"], where + ".root_quaternion_wxyz", 4, &scratch, error)) {
    return false;
  }
  state->root_quaternion_wxyz = {scratch[0], scratch[1], scratch[2], scratch[3]};
  if (!FloatSequence(node["root_linear_velocity"], where + ".root_linear_velocity", 3, &scratch, error)) {
    return false;
  }
  state->root_linear_velocity = {scratch[0], scratch[1], scratch[2]};
  if (!FloatSequence(node["root_angular_velocity"], where + ".root_angular_velocity", 3, &scratch, error)) {
    return false;
  }
  state->root_angular_velocity = {scratch[0], scratch[1], scratch[2]};
  if (!BodySequence(node["body_positions"], where + ".body_positions", &state->body_positions, error) ||
      !BodySequence(node["body_linear_velocities"], where + ".body_linear_velocities",
                    &state->body_linear_velocities, error)) {
    return false;
  }
  const float norm = std::sqrt(state->root_quaternion_wxyz[0] * state->root_quaternion_wxyz[0] +
                               state->root_quaternion_wxyz[1] * state->root_quaternion_wxyz[1] +
                               state->root_quaternion_wxyz[2] * state->root_quaternion_wxyz[2] +
                               state->root_quaternion_wxyz[3] * state->root_quaternion_wxyz[3]);
  if (!(norm >= kMinQuaternionNorm)) {
    return Fail(error, where + ".root_quaternion_wxyz is degenerate");
  }
  // The root pose/twist must be the SAME pelvis body as D5 slot 0: the frozen packing treats
  // those six relative channels as zero only when the numbers agree exactly.
  if (state->root_position != state->body_positions[0]) {
    return Fail(error, where + ".root_position must equal body_positions[0] (the pelvis body)");
  }
  if (state->root_linear_velocity != state->body_linear_velocities[0]) {
    return Fail(error, where + ".root_linear_velocity must equal body_linear_velocities[0]");
  }
  return true;
}

Vector3 RotateZ(const Vector3 &value, float cosine, float sine)
{
  return {cosine * value[0] - sine * value[1], sine * value[0] + cosine * value[1], value[2]};
}

Vector3 Add(const Vector3 &left, const Vector3 &right)
{
  return {left[0] + right[0], left[1] + right[1], left[2] + right[2]};
}

Vector3 Subtract(const Vector3 &left, const Vector3 &right)
{
  return {left[0] - right[0], left[1] - right[1], left[2] - right[2]};
}

/// Hamilton product of two wxyz quaternions.
QuaternionWxyz MultiplyQuaternion(const QuaternionWxyz &left, const QuaternionWxyz &right)
{
  const float w = left[0], x = left[1], y = left[2], z = left[3];
  const float a = right[0], b = right[1], c = right[2], d = right[3];
  return {w * a - x * b - y * c - z * d,
          w * b + x * a + y * d - z * c,
          w * c - x * d + y * a + z * b,
          w * d + x * c - y * b + z * a};
}

}  // namespace

bool ExtractGuidanceBinding(const std::string &member_contract_json, GuidanceReferenceBinding *binding,
                            std::string *error)
{
  if (binding == nullptr) return Fail(error, "guidance binding output is null");
  *binding = GuidanceReferenceBinding{};
  YAML::Node root;
  try {
    root = YAML::Load(member_contract_json);
  } catch (const YAML::Exception &e) {
    return Fail(error, "cannot parse member contract for guidance binding: " + std::string(e.what()));
  }
  if (!root.IsMap()) return Fail(error, "member contract must be an object");
  if (!StringField(root["teacher_id"], "member contract.teacher_id", &binding->member_id, error)) {
    return false;
  }
  if (!StringField(root["model_id"], "member contract.model_id", &binding->model_id, error)) {
    return false;
  }
  const YAML::Node provenance = root["provenance"];
  if (!provenance || !provenance.IsMap()) {
    return Fail(error, "member contract has no provenance block for the guidance binding");
  }
  std::string digest;
  if (!StringField(provenance["motion_sha256"], "provenance.motion_sha256", &digest, error)) return false;
  if (!IsSha256Hex(digest)) {
    return Fail(error, "provenance.motion_sha256 must be a 64-character hex digest");
  }
  binding->source_motion_sha256 = digest;
  const YAML::Node sensor = provenance["sensor_anchor"];
  if (!sensor || !sensor.IsMap()) {
    return Fail(error, "member contract has no provenance.sensor_anchor block");
  }
  const YAML::Node names = sensor["tracked_bodies"];
  if (!names || !names.IsSequence() || names.size() != static_cast<std::size_t>(kBodyCount)) {
    return Fail(error, "provenance.sensor_anchor.tracked_bodies must have exactly " +
                           std::to_string(kBodyCount) + " entries");
  }
  std::set<std::string> seen;
  binding->body_names.reserve(kBodyCount);
  for (std::size_t i = 0; i < names.size(); ++i) {
    std::string name;
    if (!StringField(names[i], "tracked_bodies[" + std::to_string(i) + "]", &name, error)) return false;
    if (!seen.insert(name).second) return Fail(error, "tracked_bodies has duplicate entry '" + name + "'");
    binding->body_names.push_back(std::move(name));
  }
  if (binding->body_names.front() != kRootBodyName) {
    return Fail(error, "the first tracked body must be '" + std::string(kRootBodyName) +
                           "', got '" + binding->body_names.front() + "'");
  }
  return true;
}

bool ParseGuidanceReference(const std::string &json_bytes, const GuidanceReferenceBinding &binding,
                            GuidanceReference *reference, std::string *error)
{
  if (reference == nullptr) return Fail(error, "guidance reference output is null");
  *reference = GuidanceReference{};
  if (error) error->clear();
  if (json_bytes.empty()) return Fail(error, "guidance reference table is empty");

  YAML::Node root;
  try {
    root = YAML::Load(json_bytes);
  } catch (const YAML::Exception &e) {
    return Fail(error, "cannot parse guidance reference table: " + std::string(e.what()));
  }
  if (!StrictMap(root, {"format", "schema_version", "member_id", "source_motion_sha256", "control_hz",
                        "body_names", "member_contract_json", "frames"}, "guidance reference", error)) {
    return false;
  }
  std::string format;
  if (!StringField(root["format"], "format", &format, error)) return false;
  if (format != kGuidanceFormat) {
    return Fail(error, "guidance reference format must be '" + std::string(kGuidanceFormat) + "'");
  }
  double version = 0.0;
  {
    float parsed = 0.0f;
    if (!FloatField(root["schema_version"], "schema_version", &parsed, error)) return false;
    version = parsed;
  }
  if (version != static_cast<double>(kGuidanceReferenceSchemaVersion)) {
    return Fail(error, "unsupported guidance reference schema_version");
  }
  reference->schema_version = kGuidanceReferenceSchemaVersion;

  if (!StringField(root["member_id"], "member_id", &reference->member_id, error)) return false;
  if (!binding.member_id.empty() && reference->member_id != binding.member_id) {
    return Fail(error, "guidance reference member_id '" + reference->member_id +
                           "' is not the selected member '" + binding.member_id + "'");
  }
  if (!StringField(root["source_motion_sha256"], "source_motion_sha256",
                   &reference->source_motion_sha256, error)) {
    return false;
  }
  if (!IsSha256Hex(reference->source_motion_sha256)) {
    return Fail(error, "source_motion_sha256 must be a 64-character hex digest");
  }
  if (!binding.source_motion_sha256.empty() &&
      reference->source_motion_sha256 != binding.source_motion_sha256) {
    return Fail(error, "guidance reference source_motion_sha256 does not match the selected member "
                       "contract");
  }
  float control_hz = 0.0f;
  if (!FloatField(root["control_hz"], "control_hz", &control_hz, error)) return false;
  if (control_hz != static_cast<float>(kGuidanceReferenceControlHz)) {
    return Fail(error, "guidance reference control_hz must be 50.0");
  }
  reference->control_hz = kGuidanceReferenceControlHz;

  // Optional exact member contract text.  A non-bootstrap member requires it; the bundle
  // closure owns the digest association with the unchanged source descriptor.
  const YAML::Node embedded = root["member_contract_json"];
  if (embedded && !embedded.IsNull()) {
    if (!StringField(embedded, "member_contract_json", &reference->member_contract_json, error)) {
      return false;
    }
  }

  const YAML::Node names = root["body_names"];
  if (!names || !names.IsSequence() || names.size() != static_cast<std::size_t>(kBodyCount)) {
    return Fail(error, "body_names must have exactly " + std::to_string(kBodyCount) + " entries");
  }
  std::set<std::string> seen;
  reference->body_names.reserve(kBodyCount);
  for (std::size_t i = 0; i < names.size(); ++i) {
    std::string name;
    if (!StringField(names[i], "body_names[" + std::to_string(i) + "]", &name, error)) return false;
    if (!seen.insert(name).second) return Fail(error, "body_names has duplicate entry '" + name + "'");
    reference->body_names.push_back(std::move(name));
  }
  if (reference->body_names.front() != kRootBodyName) {
    return Fail(error, "the first body name must be '" + std::string(kRootBodyName) + "'");
  }
  if (!binding.body_names.empty() && reference->body_names != binding.body_names) {
    return Fail(error, "guidance reference body_names do not match the selected contract's tracked "
                       "body order");
  }

  const YAML::Node frames = root["frames"];
  if (!frames || !frames.IsSequence()) return Fail(error, "frames must be an array");
  if (frames.size() < static_cast<std::size_t>(kGuidanceReferenceMinFrames)) {
    return Fail(error, "guidance reference must have at least " +
                           std::to_string(kGuidanceReferenceMinFrames) + " frames, got " +
                           std::to_string(frames.size()));
  }
  reference->frames.clear();
  reference->frames.reserve(frames.size());
  for (std::size_t i = 0; i < frames.size(); ++i) {
    WorldState state;
    if (!ParseFrame(frames[i], "frames[" + std::to_string(i) + "]", &state, error)) return false;
    reference->frames.push_back(state);
  }
  reference->valid = true;
  return true;
}

bool LoadGuidanceReferences(const DiffusionBundlePayload &payload,
                            std::vector<LoadedGuidanceReference> *references, std::string *error)
{
  if (references == nullptr) return Fail(error, "guidance reference output is null");
  references->clear();
  if (payload.guidance_references.empty()) return true;
  if (!payload.closure_verified) {
    return Fail(error, "guidance references require a verified bundle closure");
  }
  const std::string bootstrap_text(payload.bootstrap_vae.contract_bytes.begin(),
                                  payload.bootstrap_vae.contract_bytes.end());
  GuidanceReferenceBinding bootstrap;
  if (!ExtractGuidanceBinding(bootstrap_text, &bootstrap, error)) return false;
  const std::string &shared_model = payload.contract.task.vae_identity;

  for (const GuidanceReferenceAsset &asset : payload.guidance_references) {
    const auto fail_prefixed = [&]() -> bool {
      if (error && !error->empty()) *error = asset.display_id + ": " + *error;
      return false;
    };
    LoadedGuidanceReference loaded;
    loaded.display_id = asset.display_id;
    loaded.member_id = asset.member_id;
    loaded.member_motion_bytes = asset.motion_bytes;
    const std::string text(asset.bytes.begin(), asset.bytes.end());

    // Light header read so the member identity can be resolved before the full table parse.
    YAML::Node table;
    try {
      table = YAML::Load(text);
    } catch (const YAML::Exception &e) {
      return Fail(error, asset.display_id + ": cannot parse guidance reference table: " +
                             std::string(e.what()));
    }
    if (!table.IsMap()) return Fail(error, asset.display_id + ": guidance reference must be an object");
    std::string table_member;
    if (!StringField(table["member_id"], "member_id", &table_member, error)) return fail_prefixed();
    if (table_member != asset.member_id) {
      return Fail(error, asset.display_id + ": declared member_id '" + asset.member_id +
                             "' does not match the table member_id '" + table_member + "'");
    }
    const YAML::Node embedded_node = table["member_contract_json"];
    const bool has_embedded = static_cast<bool>(embedded_node) && !embedded_node.IsNull();
    std::string embedded;
    if (has_embedded &&
        !StringField(embedded_node, "member_contract_json", &embedded, error)) {
      return fail_prefixed();
    }

    GuidanceReferenceBinding binding;
    if (table_member == bootstrap.member_id) {
      // The bootstrap member keeps working with or without the embedded contract bytes.
      if (has_embedded && embedded != bootstrap_text) {
        return Fail(error, asset.display_id +
                               ": embedded member_contract_json is not the selected bundle contract");
      }
      binding = bootstrap;
    } else {
      if (!has_embedded) {
        return Fail(error, asset.display_id + ": member '" + table_member +
                               "' requires the exact member_contract_json bytes");
      }
      if (!ExtractGuidanceBinding(embedded, &binding, error)) return fail_prefixed();
      if (binding.member_id != table_member) {
        return Fail(error, asset.display_id + ": member_contract_json teacher_id '" +
                               binding.member_id + "' does not match the table member_id '" +
                               table_member + "'");
      }
      if (binding.model_id != shared_model) {
        return Fail(error, asset.display_id + ": member_contract_json model_id '" + binding.model_id +
                               "' is not the bundle cohort model '" + shared_model + "'");
      }
      if (!bootstrap.body_names.empty() && binding.body_names != bootstrap.body_names) {
        return Fail(error, asset.display_id + ": member_contract_json tracked body order does not "
                               "match the diffusion bootstrap contract");
      }
    }
    if (!ParseGuidanceReference(text, binding, &loaded.reference, error)) return fail_prefixed();
    references->push_back(std::move(loaded));
  }
  return true;
}

float YawFromQuaternionWxyz(const QuaternionWxyz &quaternion)
{
  const float w = quaternion[0], x = quaternion[1], y = quaternion[2], z = quaternion[3];
  // Rotation matrix entries R[1][0] = 2(xy + wz) and R[0][0] = 1 - 2(y^2 + z^2).
  return std::atan2(2.0f * (x * y + w * z), 1.0f - 2.0f * (y * y + z * z));
}

bool ComputeEngagementAlignment(const GuidanceReference &reference, const Vector3 &measured_position,
                                float measured_yaw, GuidanceAlignment *alignment, std::string *error)
{
  return ComputeEngagementAlignment(reference, measured_position, measured_yaw,
                                    GuidanceHeightFrame::REFERENCE_ABSOLUTE, alignment, error);
}

bool ComputeEngagementAlignment(const GuidanceReference &reference, const Vector3 &measured_position,
                                float measured_yaw, GuidanceHeightFrame height_frame,
                                GuidanceAlignment *alignment, std::string *error)
{
  if (alignment == nullptr) return Fail(error, "guidance alignment output is null");
  *alignment = GuidanceAlignment{};
  if (!reference.valid || reference.frames.empty()) {
    return Fail(error, "guidance reference is not loaded");
  }
  if (!std::isfinite(measured_position[0]) || !std::isfinite(measured_position[1]) ||
      !std::isfinite(measured_position[2])) {
    return Fail(error, "measured engagement position must be finite");
  }
  if (!std::isfinite(measured_yaw)) return Fail(error, "measured engagement yaw is not finite");
  const WorldState &first = reference.frames.front();
  alignment->yaw_rotation = measured_yaw - YawFromQuaternionWxyz(first.root_quaternion_wxyz);
  alignment->origin_position = first.root_position;
  // One vertical target, applied to the root and to every body through the same origin/target
  // pair, so a convention change is a single constant translation of the whole clip and can never
  // change a height difference or a velocity.
  //   REFERENCE_ABSOLUTE: the clip keeps its own absolute z profile, which is the right frame when
  //                       the measured z shares it (the simulator's world z).
  //   MEASURED_RELATIVE: the clip's frame zero lands on the measured engagement height, so the
  //                       aligned frames carry `ref_z(t) - ref_z(0)`, the clip's own height
  //                       profile in the measured relative frame.
  const float vertical_target = height_frame == GuidanceHeightFrame::MEASURED_RELATIVE
                                    ? measured_position[2]
                                    : first.root_position[2];
  alignment->target_position = {measured_position[0], measured_position[1], vertical_target};
  alignment->height_frame = height_frame;
  alignment->valid = true;
  return true;
}

WorldState AlignReferenceFrame(const WorldState &frame, const GuidanceAlignment &alignment)
{
  WorldState out = frame;
  if (!alignment.valid) return out;
  const float cosine = std::cos(alignment.yaw_rotation);
  const float sine = std::sin(alignment.yaw_rotation);
  const QuaternionWxyz yaw_quaternion{std::cos(0.5f * alignment.yaw_rotation), 0.0f, 0.0f,
                                      std::sin(0.5f * alignment.yaw_rotation)};
  out.root_position =
      Add(RotateZ(Subtract(frame.root_position, alignment.origin_position), cosine, sine),
          alignment.target_position);
  out.root_quaternion_wxyz = MultiplyQuaternion(yaw_quaternion, frame.root_quaternion_wxyz);
  out.root_linear_velocity = RotateZ(frame.root_linear_velocity, cosine, sine);
  out.root_angular_velocity = RotateZ(frame.root_angular_velocity, cosine, sine);
  for (std::size_t body = 0; body < static_cast<std::size_t>(kBodyCount); ++body) {
    out.body_positions[body] =
        Add(RotateZ(Subtract(frame.body_positions[body], alignment.origin_position), cosine, sine),
            alignment.target_position);
    out.body_linear_velocities[body] = RotateZ(frame.body_linear_velocities[body], cosine, sine);
  }
  return out;
}

bool SelectKeyframeTargets(const GuidanceReference &reference, const GuidanceAlignment &alignment,
                           int frame_index, KeyframeSelection *selection, std::string *error)
{
  if (selection == nullptr) return Fail(error, "keyframe selection output is null");
  *selection = KeyframeSelection{};
  if (!reference.valid || reference.frames.empty()) {
    return Fail(error, "guidance reference is not loaded");
  }
  if (!alignment.valid) return Fail(error, "guidance alignment is not computed");
  if (frame_index < 0) return Fail(error, "reference frame index must be non-negative");
  const int frame_count = static_cast<int>(reference.frames.size());
  const int near_index = frame_index + kKeyframeNearOffset;
  if (near_index >= frame_count) {
    selection->phase = KeyframePhase::FINISHED;
    return true;
  }
  selection->near.reference_index = near_index;
  selection->near.window_row = kKeyframeNearRow;
  selection->near.aligned_state =
      AlignReferenceFrame(reference.frames[static_cast<std::size_t>(near_index)], alignment);
  const int far_index = frame_index + kKeyframeFarOffset;
  if (far_index < frame_count) {
    selection->phase = KeyframePhase::BOTH;
    selection->far.reference_index = far_index;
    selection->far.window_row = kKeyframeFarRow;
    selection->far.aligned_state =
        AlignReferenceFrame(reference.frames[static_cast<std::size_t>(far_index)], alignment);
  } else {
    selection->phase = KeyframePhase::NEAR_ONLY;
  }
  return true;
}

}  // namespace x2::d5
