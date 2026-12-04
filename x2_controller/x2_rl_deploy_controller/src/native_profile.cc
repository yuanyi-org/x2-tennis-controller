#include "x2_rl_deploy_controller/native_profile.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>

namespace
{
const char *kSimulatorPrefix = "/work/x2_docker";

/// A generated profile must not point at the simulator workspace, for the same reason the
/// hardware config rejects such paths: a hardware run must never resolve into sim data.
void CheckProvenancePaths(const YAML::Node &node, std::vector<std::string> *errors)
{
  if (!node || !node.IsMap()) return;
  for (const auto &entry : node) {
    const auto key = entry.first.as<std::string>();
    const auto value = entry.second;
    if (value.IsScalar()) {
      const std::string text = value.as<std::string>();
      if (text.rfind(kSimulatorPrefix, 0) == 0) {
        errors->push_back("profile provenance." + key + " points into the simulator workspace ('" + text + "')");
      }
    } else if (value.IsSequence()) {
      for (const auto &item : value) {
        if (!item.IsScalar()) continue;
        const std::string text = item.as<std::string>();
        if (text.rfind(kSimulatorPrefix, 0) == 0) {
          errors->push_back("profile provenance." + key + " points into the simulator workspace ('" + text + "')");
        }
      }
    }
  }
}

bool ParseTable(const YAML::Node &node, const std::string &table_name,
                std::map<std::string, NativeJointProfile> *out, std::vector<std::string> *errors)
{
  if (!node) return false;
  if (!node.IsMap()) {
    errors->push_back("profile table '" + table_name + "' must be a map of joint name -> values");
    return false;
  }
  for (const auto &entry : node) {
    const std::string joint = entry.first.as<std::string>();
    const YAML::Node values = entry.second;
    if (!values.IsMap()) {
      errors->push_back("profile " + table_name + "." + joint + " must be a map");
      continue;
    }
    NativeJointProfile row;
    try {
      if (values["position"]) row.position = values["position"].as<double>();
      if (values["velocity"]) row.velocity = values["velocity"].as<double>();
      if (values["effort"]) row.effort = values["effort"].as<double>();
      if (values["stiffness"]) row.stiffness = values["stiffness"].as<double>();
      if (values["damping"]) row.damping = values["damping"].as<double>();
      if (values["samples"]) row.samples = values["samples"].as<int>();
    } catch (const YAML::Exception &e) {
      errors->push_back("profile " + table_name + "." + joint + ": " + e.what());
      continue;
    }
    if (!std::isfinite(row.position) || !std::isfinite(row.stiffness) || !std::isfinite(row.damping)) {
      errors->push_back("profile " + table_name + "." + joint + " has a non-finite value");
      continue;
    }
    if (row.stiffness < 0.0 || row.damping < 0.0) {
      errors->push_back("profile " + table_name + "." + joint + " has a negative gain");
      continue;
    }
    (*out)[joint] = row;
  }
  return true;
}
}  // namespace

std::vector<std::string> NativeProfileMissingJoints(
  const std::map<std::string, NativeJointProfile> &table, const std::vector<std::string> &joint_names)
{
  std::vector<std::string> missing;
  for (const auto &name : joint_names) {
    if (table.find(name) == table.end()) missing.push_back(name);
  }
  return missing;
}

bool LoadNativeProfile(const std::string &path, NativeProfileLoad *out)
{
  out->errors.clear();
  out->warnings.clear();
  out->profile = NativeProfile{};

  YAML::Node root;
  try {
    root = YAML::LoadFile(path);
  } catch (const YAML::Exception &e) {
    out->errors.push_back(std::string("cannot parse native profile YAML: ") + e.what());
    return false;
  }

  auto &profile = out->profile;
  if (root["schema"]) profile.schema = root["schema"].as<std::string>();
  if (profile.schema != "x2_native_profile/1") {
    out->errors.push_back("native profile schema must be 'x2_native_profile/1' (got '" + profile.schema + "')");
  }

  if (const auto prov = root["provenance"]) {
    CheckProvenancePaths(prov, &out->errors);
    auto get = [&prov](const char *key) {
      return prov[key] ? prov[key].as<std::string>() : std::string();
    };
    profile.provenance.capture_dir   = get("capture_dir");
    profile.provenance.captured_utc  = get("captured_utc");
    profile.provenance.host          = get("host");
    profile.provenance.firmware      = get("firmware");
    profile.provenance.aimdk_version = get("aimdk_version");
    profile.provenance.bag_file      = get("bag_file");
    profile.provenance.bag_sha256    = get("bag_sha256");
    profile.provenance.source_tool   = get("source_tool");
    if (prov["bag_bytes"]) profile.provenance.bag_bytes = prov["bag_bytes"].as<long long>();
    if (const auto notes = prov["notes"]; notes && notes.IsSequence()) {
      for (const auto &note : notes) profile.provenance.notes.push_back(note.as<std::string>());
    }
  } else {
    out->errors.push_back("native profile has no 'provenance' block; the capture cannot be traced");
  }

  if (profile.provenance.bag_sha256.empty()) {
    out->warnings.push_back("native profile provenance has no bag_sha256; the numbers cannot be re-derived from the bag");
  }

  if (const auto joints = root["joints"]; joints && joints.IsSequence()) {
    for (const auto &joint : joints) profile.joints.push_back(joint.as<std::string>());
  }

  ParseTable(root["damping"], "damping", &profile.damping, &out->errors);
  // The runtime publishes this table as the latched-stop command, which must stay a pure
  // damping command (torque = -Kd * qdot). A nonzero stiffness or position here would turn the
  // stop into a position hold without anyone noticing, so reject it at load time.
  for (const auto &entry : profile.damping) {
    if (std::abs(entry.second.stiffness) > 1e-9 || std::abs(entry.second.position) > 1e-9) {
      out->errors.push_back("damping." + entry.first + " must have zero stiffness and position "
                            "(got stiffness=" + std::to_string(entry.second.stiffness) +
                            ", position=" + std::to_string(entry.second.position) + ")");
    }
  }
  ParseTable(root["joint_default"], "joint_default", &profile.joint_default, &out->errors);
  ParseTable(root["standing"], "standing", &profile.standing, &out->errors);

  if (!profile.HasDamping()) {
    out->errors.push_back("native profile has no 'damping' table; the latched-stop command needs it");
  }
  if (!profile.HasJointDefault()) {
    out->errors.push_back("native profile has no 'joint_default' table; JOINT_DEFAULT gains need it");
  }

  return out->errors.empty();
}
