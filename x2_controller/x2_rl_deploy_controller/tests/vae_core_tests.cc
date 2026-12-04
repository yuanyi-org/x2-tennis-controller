#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/vae_tracking_adapter.h"
#include "test_support.h"

using x2_test::failures;

namespace fs = std::filesystem;
namespace {

const std::vector<std::string> kJoints = {
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint", "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint", "left_wrist_roll_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_roll_joint", "head_yaw_joint", "head_pitch_joint"};

std::string MotionJson(int frames = 2) {
  std::ostringstream out;
  out << "{\"format\":\"mjlab-vae-motion\",\"version\":2,\"frames\":" << frames << ",\"fps\":50,\"joint_order\":[";
  for (size_t i = 0; i < kJoints.size(); ++i) out << (i ? "," : "") << "\"" << kJoints[i] << "\"";
  out << "],\"q\":[";
  for (int frame = 0; frame < frames; ++frame) { out << (frame ? "," : "") << "["; for (int i = 0; i < 31; ++i) out << (i ? "," : "") << i + frame; out << "]"; }
  out << "],\"dq\":[";
  for (int frame = 0; frame < frames; ++frame) { out << (frame ? "," : "") << "["; for (int i = 0; i < 31; ++i) out << (i ? "," : "") << 0; out << "]"; }
  out << "],\"anchor_quat_wxyz\":[";
  for (int frame = 0; frame < frames; ++frame) out << (frame ? "," : "") << "[1,0,0,0]";
  return out.str() + "]}";
}

void CatalogRegressions() {
  const fs::path root = fs::temp_directory_path() / "x2_vae_core_catalog_test";
  std::error_code ignored; fs::remove_all(root, ignored); fs::create_directories(root / "store");
  std::ofstream(root / "store/legacy.onnx") << "ordinary model";
  std::ofstream(root / "store/legacy.yaml") << "schema_version: 1\nadapter: tracking\n";
  HardwareConfig config; config.config_dir = root.string(); ResolvedPolicySpec spec; std::string error;
  CHECK(ResolveNamedPolicy(config, "legacy", (root / "store").string(), &spec, &error));
  std::ofstream(root / "store/vendor.onnx") << "ordinary vendor model";
  std::ofstream(root / "store/vendor.yaml") << "schema_version: 1\nadapter: vendor_tracking\nsimulation_only: true\nvendor_config: vendor.yaml.cfg\n";
  std::ofstream(root / "store/vendor.yaml.cfg") << "vendor: config\n";
  config.sim.configured = true; error.clear(); CHECK(ResolveNamedPolicy(config, "vendor", (root / "store").string(), &spec, &error));
  std::ofstream(root / "store/vae.onnx") << "collision";
  std::ofstream(root / "store/vae.yaml") << "version: 2\nformat: mjlab-vae-tracking\nfamily: vae_tracking\n";
  error.clear(); CHECK(!ResolveNamedPolicy(config, "vae", (root / "store").string(), &spec, &error));
  fs::remove_all(root, ignored);
}

void AdapterPrimitives() {
  std::string error; MotionReference motion; CHECK(motion.Load(MotionJson(), kJoints, &error)); CHECK(motion.frame_count() == 2);
  MotionReference::Frame frame; CHECK(motion.FrameAt(0, &frame, &error)); CHECK(frame.q.size() == 31 && frame.q[0] == 0); CHECK(motion.FrameAt(1, &frame, &error)); CHECK(frame.q[0] == 1); CHECK(motion.current_frame() == 0); motion.AcceptStep(); CHECK(motion.current_frame() == 1); motion.AcceptStep(); CHECK(motion.at_endpoint() && motion.endpoint_emitted());
  VaeDeploymentContract contract; contract.valid = true; contract.policy_id = "test"; contract.model_id = "model"; contract.contract_id = "contract"; contract.reference_dim = 68; contract.conditioning_dim = 99; contract.latent_dim = 32; contract.action_dim = 31; contract.joint_names = kJoints; contract.default_joint_position.assign(31, 0); contract.action_scales.assign(31, 1); contract.kp.assign(31, 1); contract.kd.assign(31, 1); contract.anchor_contract.anchor = TrackingAnchor::TORSO; contract.anchor_contract.body_name = "torso_link"; contract.anchor_contract.body_index = 15; contract.anchor_contract.imu_source = ImuSource::PELVIS; contract.anchor_contract.orientation_source = "pelvis_imu_plus_waist_fk";
  VaeTrackingAdapter adapter; CHECK(adapter.Init(contract, &motion, &error)); CHECK(adapter.Begin(Eigen::Quaternionf::Identity(), &error)); VaeSensorSnapshot sensor; sensor.projected_gravity = Eigen::Vector3f(0, 0, -1); sensor.joint_position = Eigen::VectorXf::Zero(31); sensor.joint_velocity = Eigen::VectorXf::Zero(31); std::vector<float> previous(31); VaeInferenceRequest request; CHECK(adapter.BuildRequest(sensor, previous, 7, 9, 123, &request, &error)); CHECK(request.reference.size() == 68 && request.conditioning.size() == 99 && request.engagement_generation == 7 && request.policy_step_token == 9); sensor.projected_gravity[0] = std::numeric_limits<float>::quiet_NaN(); CHECK(!adapter.BuildRequest(sensor, previous, 7, 10, 123, &request, &error));
}
}  // namespace

void CohortCatalogRegressions() {
  // Version-3 descriptor resolution: members are discovered, ordered, and contained; the
  // shared graph files resolve; a member teacher_id and member count surface in the spec.
  const fs::path root = fs::temp_directory_path() / "x2_vae_cohort_catalog_test";
  std::error_code ignored; fs::remove_all(root, ignored);
  fs::create_directories(root / "store" / "mixed");
  fs::create_directories(root / "store" / "mixed_1");
  HardwareConfig config; config.config_dir = root.string(); ResolvedPolicySpec spec; std::string error;
  auto write = [](const fs::path &path, const std::string &bytes) { std::ofstream(path) << bytes; };
  write(root / "store/encoder.onnx", "shared encoder");
  write(root / "store/decoder.onnx", "shared decoder");
  write(root / "store/mixed/contract.json", "{}");
  write(root / "store/mixed/motion.json", "{}");
  write(root / "store/mixed/parity.json", "{}");
  write(root / "store/mixed_1/contract.json", "{}");
  write(root / "store/mixed_1/motion.json", "{}");
  write(root / "store/mixed_1/parity.json", "{}");
  std::ostringstream descriptor;
  descriptor << "version: 3\nformat: mjlab-vae-tracking\nfamily: vae_tracking\n"
             << "policy_id: mixed\nmodel_id: shared-model\ncontract_id: cohort-contract\n"
             << "files:\n"
             << "  encoder.onnx: {path: encoder.onnx, sha256: " << std::string(64, 'a') << "}\n"
             << "  decoder.onnx: {path: decoder.onnx, sha256: " << std::string(64, 'b') << "}\n"
             << "members:\n"
             << "  - teacher_id: tennis_000\n"
             << "    contract_id: member-zero-contract\n"
             << "    files:\n"
             << "      contract.json: {path: mixed/contract.json, sha256: " << std::string(64, 'c') << "}\n"
             << "      motion.json: {path: mixed/motion.json, sha256: " << std::string(64, 'd') << "}\n"
             << "      parity.json: {path: mixed/parity.json, sha256: " << std::string(64, 'e') << "}\n"
             << "  - teacher_id: tennis_001\n"
             << "    contract_id: member-one-contract\n"
             << "    files:\n"
             << "      contract.json: {path: mixed_1/contract.json, sha256: " << std::string(64, 'f') << "}\n"
             << "      motion.json: {path: mixed_1/motion.json, sha256: " << std::string(64, '0') << "}\n"
             << "      parity.json: {path: mixed_1/parity.json, sha256: " << std::string(64, '1') << "}\n";
  write(root / "store/mixed.yaml", descriptor.str());
  const bool mixed_resolved = ResolveNamedPolicy(config, "mixed", (root / "store").string(), &spec, &error);
  if (!mixed_resolved) std::cerr << "mixed resolve error: " << error << "\n";
  CHECK(mixed_resolved);
  CHECK(spec.family == PolicyFamily::VAE_TRACKING);
  CHECK(spec.vae_members.size() == 2);
  if (spec.vae_members.size() == 2) {
    CHECK(spec.vae_members[0].teacher_id == "tennis_000");
    CHECK(spec.vae_members[1].teacher_id == "tennis_001");
    CHECK(spec.vae_members[0].contract_path.find("mixed/contract.json") != std::string::npos);
    CHECK(spec.vae_members[1].motion_path.find("mixed_1/motion.json") != std::string::npos);
  }
  CHECK(spec.encoder_path.find("encoder.onnx") != std::string::npos);
  CHECK(spec.decoder_path.find("decoder.onnx") != std::string::npos);
  // member 0 mirrors the top-level slots
  CHECK(spec.contract_path == spec.vae_members[0].contract_path);
  CHECK(spec.motion_path == spec.vae_members[0].motion_path);
  // catalog listing reports the member count
  std::vector<PolicyCatalogEntry> entries;
  CHECK(ListPolicyCatalog((root / "store").string(), &entries, &error));
  bool found = false;
  for (const auto &entry : entries) if (entry.name == "mixed") { found = true; CHECK(entry.vae_members == 2); }
  CHECK(found);
  // a member escaping the store is refused
  std::ostringstream escaping;
  escaping << descriptor.str();
  write(root / "outside.json", "{}");
  write(root / "store/escape.yaml", std::string("version: 3\nformat: mjlab-vae-tracking\nfamily: vae_tracking\n") +
           "policy_id: escape\nmodel_id: m\ncontract_id: c\n" +
           "files:\n  encoder.onnx: {path: encoder.onnx, sha256: " + std::string(64, 'a') + "}\n" +
           "  decoder.onnx: {path: decoder.onnx, sha256: " + std::string(64, 'b') + "}\n" +
           "members:\n  - teacher_id: t\n    contract_id: c1\n    files:\n" +
           "      contract.json: {path: ../../outside.json, sha256: " + std::string(64, 'c') + "}\n" +
           "      motion.json: {path: mixed/motion.json, sha256: " + std::string(64, 'd') + "}\n" +
           "      parity.json: {path: mixed/parity.json, sha256: " + std::string(64, 'e') + "}\n");
  error.clear(); CHECK(!ResolveNamedPolicy(config, "escape", (root / "store").string(), &spec, &error));
  CHECK(!error.empty());
  // A duplicated teacher_id in the members list is refused: the rotation would otherwise
  // play two members with ambiguous identity.
  std::ofstream(root / "store/duplicate.yaml") << std::string("version: 3\nformat: mjlab-vae-tracking\nfamily: vae_tracking\n")
    + "policy_id: duplicate\nmodel_id: m\ncontract_id: " + std::string(64, 'c') + "\n"
    + "files:\n  encoder.onnx: {path: encoder.onnx, sha256: " + std::string(64, 'a') + "}\n"
    + "  decoder.onnx: {path: decoder.onnx, sha256: " + std::string(64, 'b') + "}\n"
    + "members:\n  - teacher_id: tennis_000\n    contract_id: " + std::string(64, 'c') + "\n"
    + "    files:\n      contract.json: {path: mixed/contract.json, sha256: " + std::string(64, 'c') + "}\n"
    + "      motion.json: {path: mixed/motion.json, sha256: " + std::string(64, 'd') + "}\n"
    + "      parity.json: {path: mixed/parity.json, sha256: " + std::string(64, 'e') + "}\n"
    + "  - teacher_id: tennis_000\n    contract_id: " + std::string(64, 'c') + "\n"
    + "    files:\n      contract.json: {path: mixed/contract.json, sha256: " + std::string(64, 'c') + "}\n"
    + "      motion.json: {path: mixed/motion.json, sha256: " + std::string(64, 'd') + "}\n"
    + "      parity.json: {path: mixed/parity.json, sha256: " + std::string(64, 'e') + "}\n";
  error.clear(); CHECK(!ResolveNamedPolicy(config, "duplicate", (root / "store").string(), &spec, &error));
  CHECK(error.find("duplicated") != std::string::npos);
  fs::remove_all(root, ignored);
}

int main(int argc, char **argv) {
  CatalogRegressions();
  CohortCatalogRegressions(); AdapterPrimitives();
  if (argc > 1) { std::ifstream input(argv[1]); std::string motion_bytes((std::istreambuf_iterator<char>(input)), {}); MotionReference motion; std::string error; CHECK(motion.Load(motion_bytes, kJoints, &error)); CHECK(motion.frame_count() == 453); MotionReference::Frame frame; CHECK(motion.FrameAt(452, &frame, &error)); }
  if (failures == 0) std::cout << "vae core tests: all passed\n";
  return failures ? 1 : 0;
}
