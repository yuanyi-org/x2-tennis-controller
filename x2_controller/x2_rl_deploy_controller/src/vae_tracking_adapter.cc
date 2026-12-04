#include "x2_rl_deploy_controller/vae_tracking_adapter.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

#include "x2_rl_deploy_controller/detail/yaml_fields.h"

namespace {

using x2::detail::Fail;
using x2::detail::StrictMap;

bool Scalar(const YAML::Node &node, const std::string &where, double *value, std::string *error) {
  if (!node || !node.IsScalar()) return Fail(error, where + " must be numeric");
  try { *value = node.as<double>(); } catch (const YAML::Exception &) { return Fail(error, where + " must be numeric"); }
  return std::isfinite(*value) ? true : Fail(error, where + " must be finite");
}

bool String(const YAML::Node &node, const std::string &where, std::string *value, std::string *error) {
  if (!node || !node.IsScalar()) return Fail(error, where + " must be a string");
  try { *value = node.as<std::string>(); } catch (const YAML::Exception &) { return Fail(error, where + " must be a string"); }
  return value->empty() ? Fail(error, where + " must not be empty") : true;
}

bool Integer(const YAML::Node &node, const std::string &where, int *value, std::string *error) {
  double number = 0.0;
  if (!Scalar(node, where, &number, error) || number != std::floor(number) || number < std::numeric_limits<int>::min() || number > std::numeric_limits<int>::max()) {
    return Fail(error, where + " must be an integer");
  }
  *value = static_cast<int>(number);
  return true;
}

bool FloatArray(const YAML::Node &node, const std::string &where, size_t count, std::vector<float> *out, std::string *error) {
  if (!node || !node.IsSequence() || node.size() != count) return Fail(error, where + " must have exactly " + std::to_string(count) + " entries");
  out->clear(); out->reserve(count);
  for (size_t i = 0; i < count; ++i) {
    double value = 0.0;
    if (!Scalar(node[i], where + "[" + std::to_string(i) + "]", &value, error)) return false;
    const float converted = static_cast<float>(value);
    if (!std::isfinite(converted)) return Fail(error, where + "[" + std::to_string(i) + "] overflows float32");
    out->push_back(converted);
  }
  return true;
}

bool StringArray(const YAML::Node &node, const std::string &where, size_t count, std::vector<std::string> *out, std::string *error) {
  if (!node || !node.IsSequence() || node.size() != count) return Fail(error, where + " must have exactly " + std::to_string(count) + " entries");
  out->clear(); out->reserve(count);
  for (size_t i = 0; i < count; ++i) {
    std::string value;
    if (!String(node[i], where + "[" + std::to_string(i) + "]", &value, error)) return false;
    out->push_back(value);
  }
  return true;
}

bool SameOrder(const std::vector<std::string> &actual, const std::vector<std::string> &expected, const char *where, std::string *error) {
  return actual == expected ? true : Fail(error, std::string(where) + " order does not match the deployment contract");
}

bool Quaternion(const YAML::Node &node, const std::string &where, Eigen::Quaternionf *out, std::string *error) {
  std::vector<float> values;
  if (!FloatArray(node, where, 4, &values, error)) return false;
  Eigen::Quaternionf quaternion(values[0], values[1], values[2], values[3]);
  const float norm = quaternion.norm();
  if (!std::isfinite(norm) || norm < 1e-6F || std::abs(norm - 1.0F) > 0.05F) return Fail(error, where + " is nonfinite or non-unit");
  *out = quaternion.normalized();
  return true;
}

/// One declared tensor field the contract must carry, in order: its name, its width and the
/// frame it is expressed in.  Widths are supplied by the caller from the contract's own declared
/// dimensions, never from a constant.
struct ExpectedField {
  std::string name;
  int dimension;
  std::string frame;
};

bool FieldList(const YAML::Node &node, const std::vector<ExpectedField> &expected, const char *where, std::string *error) {
  if (!node || !node.IsSequence() || node.size() != expected.size()) return Fail(error, std::string(where) + " has wrong field count");
  for (size_t i = 0; i < expected.size(); ++i) {
    const std::string item_where = std::string(where) + "[" + std::to_string(i) + "]";
    if (!StrictMap(node[i], {"name", "dimension", "frame"}, item_where, error)) return false;
    std::string name;
    int dimension = 0;
    if (!String(node[i]["name"], item_where + ".name", &name, error) || !Integer(node[i]["dimension"], item_where + ".dimension", &dimension, error)) return false;
    if (name != expected[i].name || dimension != expected[i].dimension) return Fail(error, item_where + " has wrong name/order/dimension");
    if (!StrictMap(node[i]["frame"], {"name", "verification"}, item_where + ".frame", error)) return false;
    std::string frame, verification;
    if (!String(node[i]["frame"]["name"], item_where + ".frame.name", &frame, error) ||
        !String(node[i]["frame"]["verification"], item_where + ".frame.verification", &verification, error)) return false;
    if (frame != expected[i].frame || verification != "declared_unverified") return Fail(error, item_where + " has wrong frame declaration");
  }
  return true;
}

Eigen::Quaternionf YawOnly(const Eigen::Quaternionf &quaternion) {
  const double yaw = std::atan2(2.0 * (quaternion.w() * quaternion.z() + quaternion.x() * quaternion.y()),
                                1.0 - 2.0 * (quaternion.y() * quaternion.y() + quaternion.z() * quaternion.z()));
  return Eigen::Quaternionf(static_cast<float>(std::cos(yaw / 2.0)), 0.0F, 0.0F, static_cast<float>(std::sin(yaw / 2.0)));
}

}  // namespace

std::string VaeMemberRid(int member_index)
{
  if (member_index < 0) return {};
  uint64_t ordinal = static_cast<uint64_t>(member_index) + 1U;
  std::string digits;
  do {
    --ordinal;
    digits.push_back(static_cast<char>('3' + (ordinal % 7U)));
    ordinal /= 7U;
  } while (ordinal != 0U);
  std::reverse(digits.begin(), digits.end());
  return "r" + digits;
}

bool ParseVaeMemberRid(std::string_view text, int member_count, int *member_index, std::string *error)
{
  if (member_index != nullptr) *member_index = -1;
  if (member_count <= 0) return Fail(error, "member count must be positive");
  if (member_index == nullptr) return Fail(error, "member index output is null");
  if (text.empty()) return Fail(error, "reference id is empty");
  if (text.front() != 'r') return Fail(error, "reference id must start with 'r'");
  if (text.size() == 1U) return Fail(error, "reference id has no digits");

  const size_t digit_count = text.size() - 1U;
  uint64_t length_offset = 0U;
  uint64_t length_count = 7U;
  for (size_t length = 1; length < digit_count; ++length) {
    if (length_offset > std::numeric_limits<uint64_t>::max() - length_count ||
        length_count > std::numeric_limits<uint64_t>::max() / 7U) {
      return Fail(error, "reference id is too long");
    }
    length_offset += length_count;
    length_count *= 7U;
  }

  uint64_t value = 0U;
  for (size_t i = 1; i < text.size(); ++i) {
    const char digit = text[i];
    if (digit < '3' || digit > '9') {
      return Fail(error, "reference id digits must be in [3..9]");
    }
    if (value > (std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(digit - '3')) / 7U) {
      return Fail(error, "reference id is too long");
    }
    value = value * 7U + static_cast<uint64_t>(digit - '3');
  }
  if (value == std::numeric_limits<uint64_t>::max() ||
      length_offset > std::numeric_limits<uint64_t>::max() - value - 1U) {
    return Fail(error, "reference id is too long");
  }
  const uint64_t ordinal = length_offset + value + 1U;
  if (ordinal > static_cast<uint64_t>(member_count)) {
    return Fail(error, "reference id is out of range");
  }
  *member_index = static_cast<int>(ordinal - 1U);
  if (error) error->clear();
  return true;
}

bool ParseVaeDeploymentContract(const std::string &bytes, VaeDeploymentContract *out, std::string *error) {
  if (!out) return Fail(error, "VAE contract output is null");
  *out = VaeDeploymentContract{};
  try {
    YAML::Node root;
    try { root = YAML::Load(bytes); } catch (const YAML::Exception &exception) { return Fail(error, "cannot parse VAE contract: " + std::string(exception.what())); }
    if (!StrictMap(root, {"action", "contract_id", "control", "family", "format", "interfaces", "model_id", "model_settings", "normalizers", "provenance", "schema", "teacher_id", "version"}, "contract", error)) return false;
    if (!Integer(root["version"], "contract.version", &out->version, error) || out->version != 2) return Fail(error, "contract.version must be 2");
    if (!String(root["format"], "contract.format", &out->policy_id, error) || out->policy_id != "mjlab-vae-contract") return Fail(error, "contract.format is unsupported");
    std::string family;
    if (!String(root["family"], "contract.family", &family, error) || family != "vae_tracking") return Fail(error, "contract.family must be vae_tracking");
    if (!String(root["model_id"], "contract.model_id", &out->model_id, error) || !String(root["contract_id"], "contract.contract_id", &out->contract_id, error) || !String(root["teacher_id"], "contract.teacher_id", &out->teacher_id, error)) return false;

    if (!StrictMap(root["control"], {"control_hz", "control_period_s", "endpoint", "reference_fps"}, "contract.control", error)) return false;
    if (!Scalar(root["control"]["control_hz"], "control.control_hz", &out->control_hz, error) || !Scalar(root["control"]["control_period_s"], "control.control_period_s", &out->control_period_s, error) || !Scalar(root["control"]["reference_fps"], "control.reference_fps", &out->reference_fps, error) || !String(root["control"]["endpoint"], "control.endpoint", &out->endpoint, error)) return false;
    if (out->control_hz != 50.0 || out->control_period_s != 0.02 || out->reference_fps != 50.0 || out->endpoint != "hold_final_reference_continue_inference") return Fail(error, "unsupported VAE control rate or endpoint contract");

    if (!StrictMap(root["model_settings"], {"activation", "beta", "hidden_dims", "latent_dim"}, "contract.model_settings", error)) return false;
    std::string activation; double beta = 0.0; int model_latent = 0;
    if (!String(root["model_settings"]["activation"], "model_settings.activation", &activation, error) || !Scalar(root["model_settings"]["beta"], "model_settings.beta", &beta, error) || !Integer(root["model_settings"]["latent_dim"], "model_settings.latent_dim", &model_latent, error)) return false;
    if (activation != "ELU" || beta != 0.01 || model_latent != 32) return Fail(error, "unsupported VAE model settings");
    if (!root["model_settings"]["hidden_dims"].IsSequence() || root["model_settings"]["hidden_dims"].size() != 3) return Fail(error, "model_settings.hidden_dims must be [2048,1024,512]");
    for (size_t i = 0; i < 3; ++i) { int hidden = 0; if (!Integer(root["model_settings"]["hidden_dims"][i], "model_settings.hidden_dims", &hidden, error) || hidden != std::vector<int>{2048, 1024, 512}[i]) return Fail(error, "model_settings.hidden_dims mismatch"); }

    // Declared widths come first and from the contract alone: the interfaces below and the
    // normalizer arrays further down must reproduce these numbers.  The schema version is read
    // and then left alone, so any version the contract declares is accepted as long as its
    // widths agree with each other and with the graphs.
    if (!StrictMap(root["schema"], {"action_dim", "conditioning_dim", "conditioning_fields", "decoder_reference_conditioned", "joint_order", "latent_dim", "lookahead_s", "mode", "reference_dim", "reference_fields", "schema_version"}, "contract.schema", error)) return false;
    int schema_value = 0;
    std::string mode;
    if (!Integer(root["schema"]["schema_version"], "schema.schema_version", &schema_value, error) || !Integer(root["schema"]["reference_dim"], "schema.reference_dim", &out->reference_dim, error) || !Integer(root["schema"]["conditioning_dim"], "schema.conditioning_dim", &out->conditioning_dim, error) || !Integer(root["schema"]["latent_dim"], "schema.latent_dim", &out->latent_dim, error) || !Integer(root["schema"]["action_dim"], "schema.action_dim", &out->action_dim, error) || !String(root["schema"]["mode"], "schema.mode", &mode, error) || mode != "gravity") return Fail(error, "unsupported VAE schema");
    const int joint_count = 31;
    // The version-1 reference layout is q, dq and the anchor orientation error.  A version-2
    // contract appends one `motion_lookahead` field, so the declared width decides whether that
    // field is required; a narrower width cannot describe the layout this lane assembles.
    const int version_1_reference_dim = 2 * joint_count + 6;
    if (out->reference_dim < version_1_reference_dim) return Fail(error, "schema.reference_dim is narrower than the q/dq/anchor-orientation reference layout");
    std::vector<ExpectedField> reference_fields = {{"reference_q", joint_count, "reference"}, {"reference_dq", joint_count, "reference"}, {"anchor_orientation_error", 6, "anchor"}};
    if (out->reference_dim > version_1_reference_dim) reference_fields.push_back({"motion_lookahead", out->reference_dim - version_1_reference_dim, "reference"});
    // A wider reference carries the future joint target, so the contract must say how far ahead it
    // reaches.  The lane assembles those values from the reference motion; without the horizon it
    // would have to guess, which is the same failure as padding.
    if (root["schema"]["lookahead_s"]) {
      try { out->lookahead_s = root["schema"]["lookahead_s"].as<double>(); } catch (const YAML::Exception &) { return Fail(error, "schema.lookahead_s must be a number"); }
      if (!std::isfinite(out->lookahead_s) || out->lookahead_s < 0.0) return Fail(error, "schema.lookahead_s must be finite and non-negative");
    }
    if (out->reference_dim > version_1_reference_dim && !(out->lookahead_s > 0.0)) return Fail(error, "schema.lookahead_s is required when the reference layout carries motion_lookahead");

    if (!StrictMap(root["interfaces"], {"encoder", "decoder"}, "contract.interfaces", error)) return false;
    auto shape = [&](const YAML::Node &node, const char *where, int rows, int columns) {
      if (!node || !node.IsSequence() || node.size() != 2) return Fail(error, std::string(where) + " must be rank-2");
      int actual_rows = 0, actual_columns = 0;
      return Integer(node[0], std::string(where) + "[0]", &actual_rows, error) && Integer(node[1], std::string(where) + "[1]", &actual_columns, error) && actual_rows == rows && actual_columns == columns ? true : Fail(error, std::string(where) + " has wrong dimensions");
    };
    if (!StrictMap(root["interfaces"]["encoder"], {"inputs", "outputs"}, "encoder", error) || !StrictMap(root["interfaces"]["decoder"], {"inputs", "outputs"}, "decoder", error)) return false;
    // The decoder output is named `action` in the runtime graphs and `actions` in older
    // bundles.  The declaration may use either spelling; the graph's own output name is
    // checked against the runtime contract when the session is created.
    const YAML::Node decoder_outputs = root["interfaces"]["decoder"]["outputs"];
    const YAML::Node decoder_action =
        decoder_outputs["action"] ? decoder_outputs["action"] : decoder_outputs["actions"];
    if (!shape(root["interfaces"]["encoder"]["inputs"]["reference"], "encoder.reference", 1, out->reference_dim) || !shape(root["interfaces"]["encoder"]["outputs"]["latent"], "encoder.latent", 1, out->latent_dim) || !shape(root["interfaces"]["decoder"]["inputs"]["conditioning"], "decoder.conditioning", 1, out->conditioning_dim) || !shape(root["interfaces"]["decoder"]["inputs"]["latent"], "decoder.latent", 1, out->latent_dim) || !shape(decoder_action, "decoder.action", 1, out->action_dim)) return Fail(error, "VAE contract interface shapes disagree with the declared schema widths");

    bool decoder_reference_conditioned = false;
    try { decoder_reference_conditioned = root["schema"]["decoder_reference_conditioned"].as<bool>(); } catch (const YAML::Exception &) { return Fail(error, "schema.decoder_reference_conditioned must be boolean"); }
    if (decoder_reference_conditioned) return Fail(error, "decoder_reference_conditioned must be false");
    const std::vector<std::string> joints = {"left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint", "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint", "left_wrist_roll_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_roll_joint", "head_yaw_joint", "head_pitch_joint"};
    if (!StringArray(root["schema"]["joint_order"], "schema.joint_order", joint_count, &out->joint_names, error) || !SameOrder(out->joint_names, joints, "schema.joint_order", error) || !FieldList(root["schema"]["reference_fields"], reference_fields, "schema.reference_fields", error) || !FieldList(root["schema"]["conditioning_fields"], {{"projected_gravity", 3, "root"}, {"gyro", 3, "imu"}, {"relative_joint_q", joint_count, "joint"}, {"joint_dq", joint_count, "joint"}, {"previous_action", joint_count, "action"}}, "schema.conditioning_fields", error)) return false;

    if (!StrictMap(root["action"], {"default_joint_position", "joint_names", "kd", "kp", "normalized_semantics", "offset", "scales"}, "contract.action", error)) return false;
    std::vector<std::string> action_joints; double offset = 0.0;
    if (!StringArray(root["action"]["joint_names"], "action.joint_names", 31, &action_joints, error) || !SameOrder(action_joints, joints, "action.joint_names", error) || !FloatArray(root["action"]["default_joint_position"], "action.default_joint_position", 31, &out->default_joint_position, error) || !FloatArray(root["action"]["scales"], "action.scales", 31, &out->action_scales, error) || !FloatArray(root["action"]["kp"], "action.kp", 31, &out->kp, error) || !FloatArray(root["action"]["kd"], "action.kd", 31, &out->kd, error) || !String(root["action"]["normalized_semantics"], "action.normalized_semantics", &out->normalized_action_semantics, error) || !Scalar(root["action"]["offset"], "action.offset", &offset, error)) return false;
    if (out->normalized_action_semantics != "raw_normalized_joint_position_action" || offset != 0.0) return Fail(error, "unsupported action semantics");
    for (size_t i = 0; i < 31; ++i) if (!(out->action_scales[i] > 0.0F) || !(out->kp[i] > 0.0F) || out->kd[i] < 0.0F) return Fail(error, "action scales/KP/KD must be positive/nonnegative");

    if (!StrictMap(root["provenance"], {"checkpoint_sha256", "deployment_measurement_requirement", "motion_sha256", "sensor_anchor", "source_schema", "teacher_artifacts"}, "contract.provenance", error)) return false;
    if (!String(root["provenance"]["deployment_measurement_requirement"], "deployment_measurement_requirement", &out->deployment_measurement_requirement, error) || out->deployment_measurement_requirement != "pelvis_imu_plus_waist_fk") return Fail(error, "unsupported deployment measurement requirement");
    const YAML::Node sensor = root["provenance"]["sensor_anchor"];
    if (!StrictMap(sensor, {"anchor", "anchor_body", "anchor_body_index", "asset_identity", "gravity", "gyro", "producer", "robot_bodies", "root_frame", "tracked_bodies", "tracked_body_indices", "verification"}, "sensor_anchor", error)) return false;
    std::string value;
    if (!StrictMap(sensor["anchor"], {"frame", "source"}, "sensor_anchor.anchor", error) || !String(sensor["anchor"]["frame"], "anchor.frame", &value, error) || value != "torso_link" || !String(sensor["anchor"]["source"], "anchor.source", &value, error) || value != "compiled_body_orientation") return Fail(error, "unsupported sensor anchor provenance");
    if (!String(sensor["anchor_body"], "anchor_body", &out->anchor_name, error) || out->anchor_name != "torso_link" || !Integer(sensor["anchor_body_index"], "anchor_body_index", &out->anchor_body_index, error) || out->anchor_body_index != 15 || !String(sensor["root_frame"], "root_frame", &value, error) || value != "robot/pelvis") return Fail(error, "unsupported sensor anchor root");
    out->anchor_source = value;
    if (!StrictMap(sensor["gravity"], {"frame", "source"}, "sensor_anchor.gravity", error) || !String(sensor["gravity"]["frame"], "gravity.frame", &value, error) || value != "robot/pelvis" || !String(sensor["gravity"]["source"], "gravity.source", &value, error) || value != "gravity_vec_w") return Fail(error, "unsupported gravity provenance");
    if (!StrictMap(sensor["gyro"], {"body_name", "frame", "local_quat_wxyz", "sensor_name", "site_name", "source"}, "sensor_anchor.gyro", error)) return false;
    if (!String(sensor["gyro"]["body_name"], "gyro.body_name", &value, error) || value != "robot/pelvis" || !String(sensor["gyro"]["frame"], "gyro.frame", &value, error) || value != "robot/pelvis" || !String(sensor["gyro"]["sensor_name"], "gyro.sensor_name", &value, error) || value != "robot/imu_ang_vel" || !String(sensor["gyro"]["site_name"], "gyro.site_name", &value, error) || value != "robot/imu_0" || !String(sensor["gyro"]["source"], "gyro.source", &value, error) || value != "robot/imu_ang_vel") return Fail(error, "unsupported gyro provenance");
    Eigen::Quaternionf gyro_local;
    if (!Quaternion(sensor["gyro"]["local_quat_wxyz"], "gyro.local_quat_wxyz", &gyro_local, error) || gyro_local.angularDistance(Eigen::Quaternionf::Identity()) > 1e-5F) return Fail(error, "gyro local transform must be identity");
    out->imu_source = ImuSource::PELVIS;
    out->anchor_contract.anchor = TrackingAnchor::TORSO; out->anchor_contract.body_name = "torso_link"; out->anchor_contract.body_index = 15; out->anchor_contract.imu_source = ImuSource::PELVIS; out->anchor_contract.orientation_source = "pelvis_imu_plus_waist_fk";

    if (!StrictMap(root["normalizers"], {"conditioning", "reference"}, "normalizers", error)) return false;
    for (const char *name : {"conditioning", "reference"}) {
      const YAML::Node normalizer = root["normalizers"][name];
      if (!StrictMap(normalizer, {"cold_start_identity", "count", "dimension", "eps", "frozen", "m2", "mean", "variance_convention"}, std::string("normalizers.") + name, error)) return false;
      const int dimension = std::string(name) == "conditioning" ? out->conditioning_dim : out->reference_dim; int declared_dimension = 0; double count = 0.0, eps = 0.0;
      if (!Integer(normalizer["dimension"], std::string(name) + ".dimension", &declared_dimension, error) || declared_dimension != dimension || !Scalar(normalizer["count"], std::string(name) + ".count", &count, error) || count < 0.0 || !Scalar(normalizer["eps"], std::string(name) + ".eps", &eps, error) || eps <= 0.0) return Fail(error, "normalizer dimension/count/eps is invalid");
      bool frozen = false, identity = false; try { frozen = normalizer["frozen"].as<bool>(); identity = normalizer["cold_start_identity"].as<bool>(); } catch (const YAML::Exception &) { return Fail(error, "normalizer frozen/cold_start_identity must be boolean"); }
      std::string convention; if (!String(normalizer["variance_convention"], std::string(name) + ".variance_convention", &convention, error) || !frozen || !identity || convention != "population_m2_div_count") return Fail(error, "normalizer must be frozen population variance with identity cold start");
      std::vector<float> mean, m2; if (!FloatArray(normalizer["mean"], std::string(name) + ".mean", dimension, &mean, error) || !FloatArray(normalizer["m2"], std::string(name) + ".m2", dimension, &m2, error)) return false;
      for (float value_m2 : m2) if (value_m2 < 0.0F) return Fail(error, std::string(name) + ".m2 must be nonnegative");
      if (count == 0.0 && (!identity || std::any_of(mean.begin(), mean.end(), [](float v) { return v != 0.0F; }) || std::any_of(m2.begin(), m2.end(), [](float v) { return v != 0.0F; }))) return Fail(error, std::string(name) + " zero-count state must be identity");
    }
    out->valid = true;
    if (error) error->clear();
    return true;
  } catch (const std::exception &exception) {
    return Fail(error, std::string("malformed VAE contract: ") + exception.what());
  }
}

bool MotionReference::Load(const std::string &bytes, const std::vector<std::string> &expected_joint_order, std::string *error) {
  YAML::Node root;
  try { root = YAML::Load(bytes); } catch (const YAML::Exception &exception) { return Fail(error, "cannot parse motion: " + std::string(exception.what())); }
  if (!StrictMap(root, {"anchor_quat_wxyz", "dq", "format", "fps", "frames", "joint_order", "q", "version"}, "motion", error)) return false;
  int version = 0, frame_count = 0; double fps = 0.0; std::string format;
  if (!Integer(root["version"], "motion.version", &version, error) || version != 2 || !Integer(root["frames"], "motion.frames", &frame_count, error) || frame_count <= 0 || !Scalar(root["fps"], "motion.fps", &fps, error) || fps != 50.0 || !String(root["format"], "motion.format", &format, error) || format != "mjlab-vae-motion") return Fail(error, "motion version/FPS/format is unsupported");
  if (!StringArray(root["joint_order"], "motion.joint_order", expected_joint_order.size(), &joint_order_, error) || !SameOrder(joint_order_, expected_joint_order, "motion.joint_order", error)) return false;
  if (!root["q"].IsSequence() || root["q"].size() != static_cast<size_t>(frame_count) || !root["dq"].IsSequence() || root["dq"].size() != static_cast<size_t>(frame_count) || !root["anchor_quat_wxyz"].IsSequence() || root["anchor_quat_wxyz"].size() != static_cast<size_t>(frame_count)) return Fail(error, "motion arrays do not match frames");
  frames_.clear(); frames_.reserve(static_cast<size_t>(frame_count));
  for (int i = 0; i < frame_count; ++i) {
    std::vector<float> q, dq; Frame frame;
    if (!FloatArray(root["q"][i], "motion.q[" + std::to_string(i) + "]", expected_joint_order.size(), &q, error) || !FloatArray(root["dq"][i], "motion.dq[" + std::to_string(i) + "]", expected_joint_order.size(), &dq, error) || !Quaternion(root["anchor_quat_wxyz"][i], "motion.anchor_quat_wxyz[" + std::to_string(i) + "]", &frame.anchor, error)) return false;
    frame.q = Eigen::Map<const Eigen::VectorXf>(q.data(), static_cast<Eigen::Index>(q.size())); frame.dq = Eigen::Map<const Eigen::VectorXf>(dq.data(), static_cast<Eigen::Index>(dq.size())); frames_.push_back(std::move(frame));
  }
  frame_count_ = frame_count; fps_ = fps; Reset(); if (error) error->clear(); return true;
}

const VaeMemberPayload *VaeBundlePayload::SelectedMember(int member_index) const {
  if (members.empty()) return nullptr;
  const int count = static_cast<int>(members.size());
  int index = member_index % count;
  if (index < 0) index += count;
  return &members[static_cast<size_t>(index)];
}

bool MotionReference::SetEntryAlignment(const Eigen::Quaternionf &robot_anchor, std::string *error,
                                       int entry_frame) {
  if (frames_.empty()) return Fail(error, "motion has no frames");
  if (entry_frame < 0 || entry_frame >= frame_count_) return Fail(error, "motion entry frame index out of bounds");
  if (!robot_anchor.coeffs().allFinite() || robot_anchor.norm() < 1e-6F) return Fail(error, "robot anchor quaternion is invalid");
  alignment_ = YawOnly(robot_anchor.normalized()) * YawOnly(frames_[static_cast<size_t>(entry_frame)].anchor).conjugate(); aligned_ = true; return true;
}

bool MotionReference::FrameAt(int index, Frame *frame, std::string *error) const {
  if (!frame) return Fail(error, "motion frame output is null");
  if (index < 0 || index >= frame_count_) return Fail(error, "motion frame index out of bounds");
  *frame = frames_[static_cast<size_t>(index)]; if (aligned_) frame->anchor = (alignment_ * frame->anchor).normalized(); return true;
}

bool VaeTrackingAdapter::Init(const VaeDeploymentContract &contract, MotionReference *motion, std::string *error) {
  if (!contract.valid || !motion) return Fail(error, "VAE adapter requires a validated contract and motion");
  // The decoder a D5 lane drives is frozen at 32 latent, 99 conditioning and 31 actions.  The
  // reference width is not checked here: it is the loaded contract's declared value, and the
  // encoder graph is bound to it when the encoder session is created.
  if (contract.conditioning_dim != 99 || contract.latent_dim != 32 || contract.action_dim != 31) return Fail(error, "unsupported VAE decoder tensor dimensions");
  // The horizon is the frame count the training run used: ceil(lookahead_s * fps), at least one
  // frame, matching the collector's `lookahead_steps` for the same seconds.
  int lookahead_steps = 0;
  if (contract.lookahead_s > 0.0) {
    const double fps = motion->fps();
    if (!std::isfinite(fps) || fps <= 0.0) return Fail(error, "the reference motion has no usable frame rate for motion_lookahead");
    lookahead_steps = std::max(1, static_cast<int>(std::ceil(contract.lookahead_s * fps)));
  }
  contract_ = contract; motion_ = motion; lookahead_steps_ = lookahead_steps; initialized_ = true; begun_ = false; return true;
}

bool VaeTrackingAdapter::Begin(const Eigen::Quaternionf &robot_anchor, std::string *error, int entry_frame) {
  if (!initialized_) return Fail(error, "VAE adapter is not initialized");
  if (!motion_->SetEntryAlignment(robot_anchor, error, entry_frame)) return false;
  motion_->Reset(); begun_ = true; return true;
}

bool VaeTrackingAdapter::BuildRequest(const VaeSensorSnapshot &sensor, const std::vector<float> &previous_action, uint64_t generation, uint64_t step_token, int64_t source_time_us, VaeInferenceRequest *request, std::string *error) const {
  if (!request) return Fail(error, "VAE request output is null");
  if (!begun_ || !motion_) return Fail(error, "VAE adapter has not begun");
  if (sensor.joint_position.size() != 31 || sensor.joint_velocity.size() != 31 || previous_action.size() != 31) return Fail(error, "VAE sensor/action width must be 31");
  if (!sensor.projected_gravity.allFinite() || std::abs(sensor.projected_gravity.norm() - 1.0F) > 0.05F || !sensor.gyro.allFinite() || !sensor.joint_position.allFinite() || !sensor.joint_velocity.allFinite()) return Fail(error, "VAE sensor snapshot is nonfinite or gravity is not unit");
  Eigen::Quaternionf measured_anchor; if (!ComputeMeasuredAnchorOrientation(contract_.anchor_contract, sensor.pelvis_quat_w, sensor.torso_quat_w, sensor.waist_ypr, &measured_anchor, error)) return false;
  MotionReference::Frame frame; if (!motion_->Current(&frame, error)) return false;
  const Eigen::Matrix3f anchor_error = (measured_anchor.normalized().conjugate() * frame.anchor.normalized()).toRotationMatrix();
  // The reference layout: 31 q values, 31 dq values and the 6 anchor-orientation-error entries.
  // A wider contract appends `motion_lookahead`, the future joint target and velocity at
  // `lookahead_steps` past the current frame, clamped to the last frame exactly as the collector
  // clamps it.  Any other width is refused instead of padded, so a partly filled reference can
  // never reach the encoder graph.
  const int version_1_reference_dim = 2 * static_cast<int>(contract_.joint_names.size()) + 6;
  const int lookahead_dim = 2 * static_cast<int>(contract_.joint_names.size());
  if (contract_.reference_dim != version_1_reference_dim && contract_.reference_dim != version_1_reference_dim + lookahead_dim) return Fail(error, "the VAE reference assembly implements the version-1 and version-2 layouts only (q, dq, anchor orientation error, optional motion_lookahead)");
  if (contract_.reference_dim > version_1_reference_dim && lookahead_steps_ <= 0) return Fail(error, "the version-2 reference layout needs a positive motion_lookahead horizon");
  request->reference.clear(); request->reference.reserve(static_cast<size_t>(contract_.reference_dim)); for (int i = 0; i < 31; ++i) request->reference.push_back(frame.q[i]); for (int i = 0; i < 31; ++i) request->reference.push_back(frame.dq[i]); request->reference.insert(request->reference.end(), {anchor_error(0, 0), anchor_error(0, 1), anchor_error(1, 0), anchor_error(1, 1), anchor_error(2, 0), anchor_error(2, 1)});
  if (contract_.reference_dim > version_1_reference_dim) {
    const int last = motion_->frame_count() - 1;
    const int target = std::min(motion_->current_frame() + lookahead_steps_, last);
    MotionReference::Frame future;
    if (!motion_->FrameAt(target, &future, error)) return false;
    for (int i = 0; i < 31; ++i) request->reference.push_back(future.q[i]);
    for (int i = 0; i < 31; ++i) request->reference.push_back(future.dq[i]);
  }
  request->conditioning.clear(); request->conditioning.reserve(99); for (int i = 0; i < 3; ++i) request->conditioning.push_back(sensor.projected_gravity[i]); for (int i = 0; i < 3; ++i) request->conditioning.push_back(sensor.gyro[i]); for (int i = 0; i < 31; ++i) request->conditioning.push_back(sensor.joint_position[i] - contract_.default_joint_position[static_cast<size_t>(i)]); for (int i = 0; i < 31; ++i) request->conditioning.push_back(sensor.joint_velocity[i]); request->conditioning.insert(request->conditioning.end(), previous_action.begin(), previous_action.end()); request->previous_action = previous_action;
  request->policy_id = contract_.policy_id; request->model_id = contract_.model_id; request->contract_id = contract_.contract_id; request->engagement_generation = generation; request->policy_step_token = step_token; request->reference_frame = motion_->current_frame(); request->source_time_us = source_time_us;
  for (float value : request->reference) {
    if (!std::isfinite(value)) return Fail(error, "VAE reference contains nonfinite value");
  }
  for (float value : request->conditioning) {
    if (!std::isfinite(value)) return Fail(error, "VAE conditioning contains nonfinite value");
  }
  return true;
}

bool VaeTrackingAdapter::BuildTarget(const std::vector<float> &raw_action, double gain_multiplier, AdapterTarget *target, std::string *error) const {
  if (!target || raw_action.size() != 31 || !std::isfinite(gain_multiplier) || gain_multiplier <= 0.0) return Fail(error, "VAE action or gain is invalid");
  Eigen::VectorXf action(31); for (int i = 0; i < 31; ++i) { if (!std::isfinite(raw_action[static_cast<size_t>(i)])) return Fail(error, "VAE action contains nonfinite value"); action[i] = raw_action[static_cast<size_t>(i)]; }
  PolicyMetadata metadata; metadata.joint_names = contract_.joint_names; metadata.default_joint_pos.assign(contract_.default_joint_position.begin(), contract_.default_joint_position.end()); metadata.action_scale.assign(contract_.action_scales.begin(), contract_.action_scales.end()); metadata.joint_stiffness.assign(contract_.kp.begin(), contract_.kp.end()); metadata.joint_damping.assign(contract_.kd.begin(), contract_.kd.end()); return BuildAdapterTarget(metadata, action, gain_multiplier, target, error);
}
