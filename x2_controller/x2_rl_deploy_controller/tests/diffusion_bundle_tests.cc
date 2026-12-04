// Focused closure tests for the simulation-only D5 diffusion bundle.
//
// The valid fixture is produced by tools/diffusion_d5/make_bundle_fixture.py.  Descriptor-only
// corruptions are mutated in memory; asset-level corruptions are applied to a scratch copy of
// the fixture inside the caller-provided scratch directory (no fixed /tmp fixture).  All
// failures are explicit: the process returns the number of failed checks through its exit code.

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_bundle.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "test_support.h"

using x2_test::failures;
using x2_test::checks;

namespace fs = std::filesystem;
namespace {

std::string ReadFile(const fs::path &path)
{
  std::ifstream input(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
}

void WriteFile(const fs::path &path, const std::string &text)
{
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(text.data(), static_cast<std::streamsize>(text.size()));
}

bool Contains(const std::string &haystack, const std::string &needle)
{
  return haystack.find(needle) != std::string::npos;
}

bool IsHex64(const std::string &value)
{
  if (value.size() != 64) return false;
  return std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isxdigit(c) != 0; });
}

/// Copy the valid fixture into a fresh scratch directory so one case cannot affect another.
fs::path CopyValidBundle(const fs::path &valid, const fs::path &scratch, const std::string &name)
{
  const fs::path target = scratch / name;
  std::error_code ec;
  fs::remove_all(target, ec);
  fs::create_directories(scratch, ec);
  fs::copy(valid, target, fs::copy_options::recursive, ec);
  if (ec) {
    std::cerr << "FAIL cannot copy fixture for " << name << ": " << ec.message() << "\n";
    ++failures;
  }
  return target;
}

void ExpectDescriptorReject(const std::string &name, const std::string &descriptor_text,
                            const std::function<void(YAML::Node &)> &mutate, const std::string &expect_error)
{
  ++checks;
  YAML::Node root;
  try {
    root = YAML::Load(descriptor_text);
  } catch (const YAML::Exception &e) {
    std::cerr << "FAIL " << name << ": fixture descriptor does not parse: " << e.what() << "\n";
    ++failures;
    return;
  }
  mutate(root);
  x2::d5::DiffusionBundleContract contract;
  std::string error;
  const bool accepted = x2::d5::ParseDiffusionBundleContract(YAML::Dump(root), &contract, &error);
  if (accepted) {
    std::cerr << "FAIL " << name << ": descriptor was accepted but must be rejected\n";
    ++failures;
    return;
  }
  if (error.empty()) {
    std::cerr << "FAIL " << name << ": rejection carries no error text\n";
    ++failures;
    return;
  }
  if (!expect_error.empty() && !Contains(error, expect_error)) {
    std::cerr << "FAIL " << name << ": error '" << error << "' does not mention '" << expect_error << "'\n";
    ++failures;
    return;
  }
  if (contract.valid) {
    std::cerr << "FAIL " << name << ": rejected contract is marked valid\n";
    ++failures;
  }
}

void ExpectLoadReject(const std::string &name, const fs::path &bundle_dir, const std::string &expect_error)
{
  ++checks;
  x2::d5::DiffusionBundlePayload payload;
  std::string error;
  const bool accepted =
      x2::d5::LoadDiffusionBundleClosure((bundle_dir / "descriptor.json").string(), bundle_dir.string(),
                                         &payload, &error);
  if (accepted) {
    std::cerr << "FAIL " << name << ": closure was accepted but must be rejected\n";
    ++failures;
    return;
  }
  if (error.empty()) {
    std::cerr << "FAIL " << name << ": rejection carries no error text\n";
    ++failures;
    return;
  }
  if (!expect_error.empty() && !Contains(error, expect_error)) {
    std::cerr << "FAIL " << name << ": error '" << error << "' does not mention '" << expect_error << "'\n";
    ++failures;
    return;
  }
  if (payload.closure_verified) {
    std::cerr << "FAIL " << name << ": rejected closure is marked verified\n";
    ++failures;
  }
}

void AcceptValidClosure(const fs::path &valid)
{
  ++checks;
  x2::d5::DiffusionBundlePayload payload;
  std::string error;
  if (!x2::d5::LoadDiffusionBundleClosure((valid / "descriptor.json").string(), valid.string(), &payload,
                                          &error)) {
    std::cerr << "FAIL valid bundle was rejected: " << error << "\n";
    ++failures;
    return;
  }
  const x2::d5::DiffusionBundleContract &contract = payload.contract;
  CHECK(payload.closure_verified);
  CHECK(contract.valid);
  CHECK(contract.simulation_only);
  CHECK(contract.family == "diffusion_tracking");
  CHECK(contract.schema_version == 1);
  CHECK(contract.bootstrap_member == "tennis_001");
  CHECK(contract.backend == "cpu_ort");
  CHECK(!contract.ort_version.empty());
  CHECK(contract.state_dim == 135 && contract.latent_dim == 32 && contract.token_dim == 167);
  CHECK(contract.conditioning_dim == 99 && contract.action_dim == 31);
  CHECK(contract.window_rows == 41 && contract.current_row == 8);
  CHECK(contract.past_steps == 8 && contract.future_steps == 32 && contract.ddim_updates == 20);
  CHECK(contract.control_period_seconds == 0.02);
  CHECK(contract.task.task_mode == x2::d5::kFrozenTaskMode && contract.task.unguided);
  CHECK(!contract.task.contract_identity.empty() && !contract.task.vae_identity.empty());
  CHECK(!contract.task.projection_identity.empty() && !contract.task.model_identity.empty());
  CHECK(!contract.task.source_revision_x2.empty() && !contract.task.source_revision_mjlab.empty());
  CHECK(contract.state_mean.size() == 135 && contract.state_std.size() == 135);
  CHECK(contract.latent_mean.size() == 32 && contract.latent_std.size() == 32);
  CHECK(contract.joint_names.size() == 31);
  CHECK(contract.joint_names.front() == "left_hip_pitch_joint");
  CHECK(contract.default_joint_position.size() == 31 && contract.action_scales.size() == 31);
  CHECK(contract.kp.size() == 31 && contract.kd.size() == 31);
  CHECK(contract.imu_source == ImuSource::PELVIS);
  CHECK(contract.anchor_name == "torso_link");
  CHECK(contract.ddim_eta == 0.0f);
  // A schema-1 bundle keeps the DDIM rule and carries no valid flow grid.
  CHECK(contract.sampler_method == x2::d5::SamplerMethod::DDIM);
  CHECK(!contract.flow_grid.valid);
  CHECK(contract.alpha_bars.front() == 1.0f);
  CHECK(contract.alpha_bars.back() < contract.alpha_bars.front());
  CHECK(contract.fallback_warning_ticks == 4);
  CHECK(contract.max_source_age_seconds == 0.5);
  CHECK(contract.max_future_skew_seconds == 0.0);

  // The `valid` fixture installs exactly one optional guided reference: the declaration and the
  // verified bytes are both present, and the declared digest equals the loaded asset digest.
  CHECK(contract.guidance_references.size() == 1);
  CHECK(contract.guidance_references.front().display_id == "serve_l");
  CHECK(contract.guidance_references.front().member_id == contract.bootstrap_member);
  CHECK(contract.guidance_references.front().asset.canonical_path == "references/serve_l.json");
  CHECK(IsHex64(contract.guidance_references.front().asset.sha256));
  CHECK(payload.guidance_references.size() == 1);
  CHECK(payload.guidance_references.front().display_id == "serve_l");
  CHECK(payload.guidance_references.front().member_id == contract.bootstrap_member);
  CHECK(payload.guidance_references.front().sha256 ==
        contract.guidance_references.front().asset.sha256);
  CHECK(!payload.guidance_references.front().bytes.empty());

  CHECK(IsHex64(payload.descriptor_sha256));
  CHECK(IsHex64(payload.denoiser_sha256) && IsHex64(payload.stats_sha256));
  CHECK(payload.denoiser_sha256 == contract.denoiser_onnx.sha256);
  CHECK(payload.stats_sha256 == contract.stats_json.sha256);
  CHECK(!payload.denoiser_bytes.empty() && !payload.stats_bytes.empty());
  CHECK(payload.bootstrap_vae.contract.valid);
  CHECK(payload.bootstrap_vae.contract.model_id == contract.task.vae_identity);
  CHECK(payload.bootstrap_vae.contract.contract_id == contract.task.contract_identity);
  CHECK(payload.bootstrap_vae.contract.joint_names == contract.joint_names);
  CHECK(payload.bootstrap_vae.motion.frame_count() > 0);
  CHECK(payload.bootstrap_vae.motion.fps() == 50.0);
  CHECK(payload.bootstrap_vae.descriptor_version == 2 || payload.bootstrap_vae.descriptor_version == 3);
  CHECK(payload.bootstrap_vae.member_count() == 1);
  CHECK(payload.bootstrap_vae.members.front().teacher_id == "tennis_001");
  CHECK(payload.bootstrap_vae.encoder_sha256 == contract.encoder_onnx.sha256);
  CHECK(payload.bootstrap_vae.decoder_sha256 == contract.decoder_onnx.sha256);
  CHECK(payload.bootstrap_vae.contract_sha256 == contract.vae_contract_json.sha256);
  CHECK(payload.bootstrap_vae.motion_sha256 == contract.motion_json.sha256);
  CHECK(!payload.bootstrap_vae.encoder_bytes.empty() && !payload.bootstrap_vae.decoder_bytes.empty());
}

/// Selected-member view of a source legacy VAE descriptor, read from the fixture case.
struct SourceDescriptorView
{
  int version{0};
  std::string model_id;
  std::string root_contract_id;
  std::string encoder_sha;
  std::string decoder_sha;
  std::string contract_sha;
  std::string motion_sha;
  std::string member_contract_id;
  int selected_members{0};
};

bool ReadSourceDescriptor(const fs::path &case_dir, const std::string &bootstrap_member,
                          SourceDescriptorView *view, std::string *error)
{
  YAML::Node root;
  try {
    root = YAML::Load(ReadFile(case_dir / "vae_descriptor.json"));
  } catch (const YAML::Exception &e) {
    if (error) *error = std::string("cannot parse the fixture source descriptor: ") + e.what();
    return false;
  }
  try {
    view->version = root["version"].as<int>();
    view->model_id = root["model_id"].as<std::string>();
    view->root_contract_id = root["contract_id"].as<std::string>();
    view->encoder_sha = root["files"]["encoder.onnx"]["sha256"].as<std::string>();
    view->decoder_sha = root["files"]["decoder.onnx"]["sha256"].as<std::string>();
    if (view->version == 2) {
      view->contract_sha = root["files"]["contract.json"]["sha256"].as<std::string>();
      view->motion_sha = root["files"]["motion.json"]["sha256"].as<std::string>();
      view->member_contract_id = view->root_contract_id;
      view->selected_members = 1;
      return true;
    }
    for (const auto &member : root["members"]) {
      if (member["teacher_id"].as<std::string>() != bootstrap_member) continue;
      ++view->selected_members;
      view->member_contract_id = member["contract_id"].as<std::string>();
      view->contract_sha = member["files"]["contract.json"]["sha256"].as<std::string>();
      view->motion_sha = member["files"]["motion.json"]["sha256"].as<std::string>();
    }
  } catch (const YAML::Exception &e) {
    if (error) *error = std::string("fixture source descriptor is malformed: ") + e.what();
    return false;
  }
  return true;
}

/// Accept one closure and assert the source-provenance semantics of the parent correction:
/// the selected member binds the task contract identity (v3 root is the cohort identity), the
/// selected contract/motion hashes equal the loaded assets, and the source legacy graph hashes
/// are NOT required to equal the D5 runtime graph bytes (they may differ or, coincidentally,
/// be equal).
void AcceptClosure(const std::string &name, const fs::path &dir, bool expect_version3,
                   bool expect_source_graphs_equal_runtime,
                   const std::string &bootstrap_member = "tennis_001")
{
  ++checks;
  x2::d5::DiffusionBundlePayload payload;
  std::string error;
  if (!x2::d5::LoadDiffusionBundleClosure((dir / "descriptor.json").string(), dir.string(), &payload,
                                          &error)) {
    std::cerr << "FAIL " << name << " closure was rejected: " << error << "\n";
    ++failures;
    return;
  }
  if (!payload.closure_verified || !payload.bootstrap_vae.contract.valid) {
    std::cerr << "FAIL " << name << " closure identity is incomplete\n";
    ++failures;
    return;
  }
  // A bundle without a `guidance_references` list installs no guided references.
  CHECK(payload.guidance_references.size() == payload.contract.guidance_references.size());
  SourceDescriptorView view;
  std::string view_error;
  if (!ReadSourceDescriptor(dir, bootstrap_member, &view, &view_error)) {
    std::cerr << "FAIL " << name << ": " << view_error << "\n";
    ++failures;
    return;
  }
  CHECK(view.version == (expect_version3 ? 3 : 2));
  CHECK(view.selected_members == 1);
  CHECK(view.model_id == payload.contract.task.vae_identity);
  CHECK(view.member_contract_id == payload.contract.task.contract_identity);
  if (expect_version3) {
    // The v3 ROOT contract_id is the cohort identity and must differ from the selected member.
    CHECK(view.root_contract_id != view.member_contract_id);
  } else {
    CHECK(view.root_contract_id == payload.contract.task.contract_identity);
  }
  CHECK(view.contract_sha == payload.contract.vae_contract_json.sha256);
  CHECK(view.motion_sha == payload.contract.motion_json.sha256);
  if (expect_source_graphs_equal_runtime) {
    CHECK(view.encoder_sha == payload.contract.encoder_onnx.sha256);
    CHECK(view.decoder_sha == payload.contract.decoder_onnx.sha256);
  } else {
    // Source legacy exports (legacy decoder output `actions`) differ from the D5 runtime graphs
    // (D5 decoder output `action`); the closure must still be accepted unchanged.
    CHECK(view.encoder_sha != payload.contract.encoder_onnx.sha256);
    CHECK(view.decoder_sha != payload.contract.decoder_onnx.sha256);
  }
}

/// Rewrite the schema-1 DDIM fixture descriptor into a schema-2 flow descriptor: family and schema
/// version change, the `schedule` block and any guidance references are removed, the `sampler`
/// block is added, and `dimensions.ddim_updates` becomes `step_updates`.  The asset closure is
/// untouched, so a rewritten descriptor loads the same fixture bytes and the closure acceptance
/// case stays a real end-to-end load.
YAML::Node MakeFlowDescriptor(const std::string &ddim_text)
{
  YAML::Node root = YAML::Load(ddim_text);
  root["family"] = "flow_tracking";
  root["schema_version"] = 2;
  root.remove("schedule");
  root.remove("guidance_references");
  root["dimensions"].remove("ddim_updates");
  root["dimensions"]["step_updates"] = 6;
  YAML::Node sampler(YAML::NodeType::Map);
  sampler["method"] = "euler_x0";
  sampler["max_level"] = 1000;
  sampler["steps"] = 6;
  YAML::Node levels(YAML::NodeType::Sequence);
  const int kSixStepLevels[7] = {1000, 833, 667, 500, 333, 167, 0};
  for (const int level : kSixStepLevels) levels.push_back(level);
  sampler["levels"] = levels;
  root["sampler"] = sampler;
  return root;
}

}  // namespace

int main(int argc, char **argv)
{
  if (argc < 3) {
    std::cerr << "usage: diffusion_bundle_tests <fixture_root> <scratch_dir> [extra_closure_dir]\n";
    return 2;
  }
  const fs::path fixture_root = argv[1];
  const fs::path scratch = argv[2];
  const fs::path valid = fixture_root / "valid";
  const std::string descriptor_text = ReadFile(valid / "descriptor.json");
  if (descriptor_text.empty()) {
    std::cerr << "FAIL cannot read the valid fixture descriptor at " << (valid / "descriptor.json") << "\n";
    return 3;
  }

  AcceptValidClosure(valid);
  AcceptClosure("valid", valid, false, false);
  AcceptClosure("v2_source_graph_hashes_equal_runtime",
                fixture_root / "v2_source_graph_hashes_equal_runtime", false, true);
  AcceptClosure("v3_valid", fixture_root / "v3_valid", true, false);
  // The loader does not freeze the bootstrap member name: a cohort may use its own member ids.
  AcceptClosure("v3_other_member", fixture_root / "v3_other_member", true, false, "tennis_000");
  AcceptClosure("v3_source_graph_hashes_equal_runtime",
                fixture_root / "v3_source_graph_hashes_equal_runtime", true, true);
  AcceptClosure("stats_source_identity", fixture_root / "stats_source_identity", false, false);
  AcceptClosure("stats_std_floor_exact", fixture_root / "stats_std_floor_exact", false, false);

  {
    ++checks;
    x2::d5::DiffusionBundleContract contract;
    std::string error;
    if (!x2::d5::ParseDiffusionBundleContract(descriptor_text, &contract, &error) || !contract.valid) {
      std::cerr << "FAIL the unmutated fixture descriptor does not parse: " << error << "\n";
      ++failures;
    }
  }

  // Descriptor-only corruptions (no asset bytes are read).
  ExpectDescriptorReject("simulation_only_false", descriptor_text,
                         [](YAML::Node &n) { n["simulation_only"] = false; }, "simulation_only");
  ExpectDescriptorReject("simulation_only_missing", descriptor_text,
                         [](YAML::Node &n) { n.remove("simulation_only"); }, "simulation_only");
  ExpectDescriptorReject("guided_task_mode", descriptor_text,
                         [](YAML::Node &n) { n["task"]["task_mode"] = "guided_keyframes"; }, "task_mode");
  ExpectDescriptorReject("task_mode_missing", descriptor_text,
                         [](YAML::Node &n) { n["task"].remove("task_mode"); }, "task_mode");
  ExpectDescriptorReject("empty_task_identity", descriptor_text,
                         [](YAML::Node &n) { n["task"]["model_identity"] = ""; }, "model_identity");
  ExpectDescriptorReject("unknown_family", descriptor_text,
                         [](YAML::Node &n) { n["family"] = "vae_tracking"; }, "family");
  ExpectDescriptorReject("unknown_field", descriptor_text,
                         [](YAML::Node &n) { n["extra_section"] = 1; }, "unknown field");
  ExpectDescriptorReject("schema_version", descriptor_text,
                         [](YAML::Node &n) { n["schema_version"] = 2; }, "schema_version");
  ExpectDescriptorReject("empty_bootstrap_member", descriptor_text,
                         [](YAML::Node &n) { n["bootstrap_member"] = ""; }, "bootstrap_member");
  ExpectDescriptorReject("backend_name", descriptor_text,
                         [](YAML::Node &n) { n["backend"]["name"] = "cuda_ort"; }, "backend.name");
  ExpectDescriptorReject("token_width", descriptor_text,
                         [](YAML::Node &n) { n["dimensions"]["token"] = 168; }, "token");
  ExpectDescriptorReject("conditioning_width", descriptor_text,
                         [](YAML::Node &n) { n["dimensions"]["conditioning"] = 135; }, "conditioning");
  ExpectDescriptorReject("window_width", descriptor_text,
                         [](YAML::Node &n) { n["dimensions"]["window"] = 40; }, "window");
  ExpectDescriptorReject("current_row", descriptor_text,
                         [](YAML::Node &n) { n["dimensions"]["current_row"] = 7; }, "current_row");
  ExpectDescriptorReject("ddim_updates", descriptor_text,
                         [](YAML::Node &n) { n["dimensions"]["ddim_updates"] = 19; }, "ddim_updates");
  ExpectDescriptorReject("control_period", descriptor_text,
                         [](YAML::Node &n) { n["dimensions"]["control_period_seconds"] = 0.01; },
                         "control_period_seconds");
  ExpectDescriptorReject("state_std_zero", descriptor_text,
                         [](YAML::Node &n) { n["statistics"]["state_std"][0] = 0.0; }, "state_std");
  ExpectDescriptorReject("latent_std_negative", descriptor_text,
                         [](YAML::Node &n) { n["statistics"]["latent_std"][5] = -1.0; }, "latent_std");
  ExpectDescriptorReject("std_below_floor", descriptor_text,
                         [](YAML::Node &n) { n["statistics"]["state_std"][3] = 1.0e-9; }, "state_std");
  ExpectDescriptorReject("state_std_width", descriptor_text,
                         [](YAML::Node &n) {
                           YAML::Node short_seq(YAML::NodeType::Sequence);
                           for (int i = 0; i < 134; ++i) short_seq.push_back(1.0);
                           n["statistics"]["state_std"] = short_seq;
                         },
                         "state_std");
  ExpectDescriptorReject("schedule_eta", descriptor_text,
                         [](YAML::Node &n) { n["schedule"]["eta"] = 1.0; }, "eta");
  ExpectDescriptorReject("schedule_clean_level", descriptor_text,
                         [](YAML::Node &n) { n["schedule"]["alpha_bar"][0] = 0.999; }, "alpha_bar[0]");
  ExpectDescriptorReject("schedule_not_decreasing", descriptor_text,
                         [](YAML::Node &n) { n["schedule"]["alpha_bar"][10] = 1.0; }, "decreasing");
  ExpectDescriptorReject("schedule_length", descriptor_text,
                         [](YAML::Node &n) {
                           YAML::Node short_seq(YAML::NodeType::Sequence);
                           for (int i = 0; i < 1000; ++i) short_seq.push_back(0.5);
                           n["schedule"]["alpha_bar"] = short_seq;
                         },
                         "1001");
  ExpectDescriptorReject("schedule_nonfinite", descriptor_text,
                         [](YAML::Node &n) { n["schedule"]["alpha_bar"][4] = 1.0e40; }, "alpha_bar");
  ExpectDescriptorReject("defaults_warning_ticks", descriptor_text,
                         [](YAML::Node &n) { n["defaults"]["fallback_warning_ticks"] = 0; }, "defaults");
  ExpectDescriptorReject("defaults_source_age", descriptor_text,
                         [](YAML::Node &n) { n["defaults"]["max_source_age_seconds"] = 1.0; }, "defaults");
  ExpectDescriptorReject("defaults_future_skew", descriptor_text,
                         [](YAML::Node &n) { n["defaults"]["max_future_skew_seconds"] = 0.1; }, "defaults");
  ExpectDescriptorReject("asset_sha_not_hex", descriptor_text,
                         [](YAML::Node &n) { n["assets"]["denoiser_onnx"]["sha256"] = "not-a-hash"; }, "sha256");
  ExpectDescriptorReject("asset_path_escape", descriptor_text,
                         [](YAML::Node &n) { n["assets"]["denoiser_onnx"]["path"] = "../escape.onnx"; },
                         "escapes");
  ExpectDescriptorReject("asset_path_absolute", descriptor_text,
                         [](YAML::Node &n) { n["assets"]["denoiser_onnx"]["path"] = "/etc/passwd"; },
                         "absolute");
  ExpectDescriptorReject("asset_path_missing", descriptor_text,
                         [](YAML::Node &n) { n["assets"].remove("stats_json"); }, "assets");
  ExpectDescriptorReject("joint_names_width", descriptor_text,
                         [](YAML::Node &n) {
                           YAML::Node short_seq(YAML::NodeType::Sequence);
                           for (int i = 0; i < 30; ++i) short_seq.push_back("joint_" + std::to_string(i));
                           n["action_contract"]["joint_names"] = short_seq;
                         },
                         "joint_names");
  ExpectDescriptorReject("kp_nonpositive", descriptor_text,
                         [](YAML::Node &n) { n["action_contract"]["kp"][5] = 0.0; }, "kp");
  ExpectDescriptorReject("action_imu_source", descriptor_text,
                         [](YAML::Node &n) { n["action_contract"]["imu_source"] = "chest_imu"; },
                         "imu_source");
  ExpectDescriptorReject("action_anchor", descriptor_text,
                         [](YAML::Node &n) { n["action_contract"]["anchor_name"] = ""; }, "anchor_name");

  // Optional guided-reference declarations: absent is legal, but a declared entry must be a
  // well-formed { id, member_id, path, sha256 } record.  The member may be any cohort member;
  // the display id must be a plain file-name token because tooling writes references/<id>.json.
  ExpectDescriptorReject("guidance_unknown_field", descriptor_text,
                         [](YAML::Node &n) { n["guidance_references"][0]["extra"] = 1; }, "unknown field");
  ExpectDescriptorReject("guidance_duplicate_id", descriptor_text,
                         [](YAML::Node &n) {
                           YAML::Node clone = YAML::Clone(n["guidance_references"][0]);
                           n["guidance_references"].push_back(clone);
                         },
                         "duplicates");
  ExpectDescriptorReject("guidance_bad_hash", descriptor_text,
                         [](YAML::Node &n) { n["guidance_references"][0]["sha256"] = "not-a-hash"; },
                         "sha256");
  ExpectDescriptorReject("guidance_path_escape", descriptor_text,
                         [](YAML::Node &n) { n["guidance_references"][0]["path"] = "../escape.json"; },
                         "escapes");
  ExpectDescriptorReject("guidance_path_absolute", descriptor_text,
                         [](YAML::Node &n) { n["guidance_references"][0]["path"] = "/etc/passwd"; },
                         "absolute");
  ExpectDescriptorReject("guidance_id_traversal", descriptor_text,
                         [](YAML::Node &n) { n["guidance_references"][0]["id"] = "../escape"; }, "id");
  ExpectDescriptorReject("guidance_empty_id", descriptor_text,
                         [](YAML::Node &n) { n["guidance_references"][0]["id"] = ""; }, "id");
  ExpectDescriptorReject("guidance_not_array", descriptor_text,
                         [](YAML::Node &n) { n["guidance_references"] = 1; }, "array");

  // ---- Schema 2: the flow_tracking family and the `sampler` block ----
  //
  // A valid flow descriptor is accepted with the Euler grid derived from (max_level, steps).
  // Every family/schema/sampler contradiction is refused, and the declared levels must equal the
  // grid BuildFlowGrid derives, not merely form a plausible ladder.
  const std::string flow_text = YAML::Dump(MakeFlowDescriptor(descriptor_text));
  {
    ++checks;
    x2::d5::DiffusionBundleContract contract;
    std::string error;
    if (!x2::d5::ParseDiffusionBundleContract(flow_text, &contract, &error)) {
      std::cerr << "FAIL valid flow descriptor was rejected: " << error << "\n";
      ++failures;
    } else {
      CHECK(contract.valid);
      CHECK(contract.family == "flow_tracking");
      CHECK(contract.schema_version == 2);
      CHECK(contract.sampler_method == x2::d5::SamplerMethod::EULER_X0);
      CHECK(contract.flow_grid.valid);
      CHECK(contract.flow_grid.max_level == 1000 && contract.flow_grid.steps == 6);
      CHECK(contract.flow_grid.levels[0] == 1000 && contract.flow_grid.levels[1] == 833);
      CHECK(contract.flow_grid.levels[2] == 667 && contract.flow_grid.levels[3] == 500);
      CHECK(contract.flow_grid.levels[4] == 333 && contract.flow_grid.levels[5] == 167);
      CHECK(contract.flow_grid.levels[6] == 0);
      CHECK(contract.ddim_updates == 0);
    }
  }

  // A real flow descriptor closes over the same fixture bytes: the closure loads end to end.
  {
    const fs::path dir = CopyValidBundle(valid, scratch, "flow_closure");
    WriteFile(dir / "descriptor.json", flow_text);
    ++checks;
    x2::d5::DiffusionBundlePayload payload;
    std::string error;
    if (!x2::d5::LoadDiffusionBundleClosure((dir / "descriptor.json").string(), dir.string(), &payload,
                                            &error)) {
      std::cerr << "FAIL flow closure was rejected: " << error << "\n";
      ++failures;
    } else {
      CHECK(payload.closure_verified);
      CHECK(payload.contract.family == "flow_tracking" && payload.contract.schema_version == 2);
      CHECK(payload.contract.sampler_method == x2::d5::SamplerMethod::EULER_X0);
      CHECK(payload.contract.flow_grid.valid && payload.contract.flow_grid.steps == 6);
      CHECK(payload.contract.ddim_updates == 0);
      CHECK(payload.contract.alpha_bars[0] == 0.0f);
      CHECK(payload.contract.guidance_references.empty());
    }
  }

  // The sampler block: one refusal per rule.
  ExpectDescriptorReject("flow_unknown_method", flow_text,
                         [](YAML::Node &n) { n["sampler"]["method"] = "ddim"; }, "method");
  ExpectDescriptorReject("flow_steps_zero", flow_text,
                         [](YAML::Node &n) { n["sampler"]["steps"] = 0; }, "steps");
  ExpectDescriptorReject("flow_steps_too_large", flow_text,
                         [](YAML::Node &n) { n["sampler"]["steps"] = 65; }, "steps");
  ExpectDescriptorReject("flow_max_level_zero", flow_text,
                         [](YAML::Node &n) { n["sampler"]["max_level"] = 0; }, "max level");
  ExpectDescriptorReject("flow_max_level_too_large", flow_text,
                         [](YAML::Node &n) { n["sampler"]["max_level"] = 1001; }, "max level");
  ExpectDescriptorReject("flow_levels_length", flow_text,
                         [](YAML::Node &n) {
                           YAML::Node short_levels(YAML::NodeType::Sequence);
                           for (int i = 0; i < 6; ++i) short_levels.push_back(0);
                           n["sampler"]["levels"] = short_levels;
                         },
                         "levels");
  ExpectDescriptorReject("flow_levels_not_descending", flow_text,
                         [](YAML::Node &n) { n["sampler"]["levels"][2] = 900; }, "descending");
  ExpectDescriptorReject("flow_levels_duplicate", flow_text,
                         [](YAML::Node &n) { n["sampler"]["levels"][2] = 833; }, "descending");
  ExpectDescriptorReject("flow_levels_start", flow_text,
                         [](YAML::Node &n) { n["sampler"]["levels"][0] = 999; }, "start at max_level");
  ExpectDescriptorReject("flow_levels_end", flow_text,
                         [](YAML::Node &n) { n["sampler"]["levels"][6] = 5; }, "end at level 0");
  // A ladder that is well-formed but not the one BuildFlowGrid derives (501 vs 500 at index 3).
  ExpectDescriptorReject("flow_levels_not_derived", flow_text,
                         [](YAML::Node &n) { n["sampler"]["levels"][3] = 501; }, "derived");

  // Family/schema/sampler contradictions: one refusal per pairing.
  ExpectDescriptorReject("flow_schema_with_schedule", flow_text,
                         [](YAML::Node &n) { n["schedule"] = 1; }, "'schedule' block");
  ExpectDescriptorReject("flow_schema_without_sampler", flow_text,
                         [](YAML::Node &n) { n.remove("sampler"); }, "requires a 'sampler' block");
  ExpectDescriptorReject("flow_schema_with_ddim_updates", flow_text,
                         [](YAML::Node &n) {
                           n["dimensions"].remove("step_updates");
                           n["dimensions"]["ddim_updates"] = 20;
                         },
                         "ddim_updates");
  ExpectDescriptorReject("flow_schema_with_diffusion_family", flow_text,
                         [](YAML::Node &n) { n["family"] = "diffusion_tracking"; }, "family");
  ExpectDescriptorReject("ddim_schema_with_sampler", descriptor_text,
                         [](YAML::Node &n) {
                           YAML::Node sampler(YAML::NodeType::Map);
                           sampler["method"] = "euler_x0";
                           n["sampler"] = sampler;
                         },
                         "'sampler' block");
  ExpectDescriptorReject("ddim_schema_with_flow_family", descriptor_text,
                         [](YAML::Node &n) { n["family"] = "flow_tracking"; }, "family");

  // ---- The resolved family label and the reference-driven engagement refusals ----
  //
  // Selection resolves the same descriptor bytes as a flow bundle, reports the flow family, and
  // refuses the four reference-driven engagement options before any asset is read.  The three
  // absent-row starts (`zero_fill`, `init_noise_k1000`, `plan_chain`) stay available, and a DDIM
  // bundle in the same store keeps every option.
  {
    const fs::path store = scratch / "flow_store";
    std::error_code store_ec;
    fs::remove_all(store, store_ec);
    fs::create_directories(store, store_ec);
    const fs::path flow_dir = CopyValidBundle(valid, store, "flow_bundle");
    WriteFile(flow_dir / "descriptor.json", flow_text);
    CopyValidBundle(valid, store, "ddim_bundle");

    HardwareConfig config;
    config.policy_store.directory = store.string();
    config.sim.configured = true;
    config.sim.diffusion.configured = true;
    config.sim.diffusion.snapshot_path = "flow-d5-bundle-test-snapshot.bin";
    // An absent-row start that flow allows, so the family label and the listing can be checked.
    config.sim.diffusion.history_init = "zero_fill";
    config.sim.diffusion.zero_fill_history = true;

    ResolvedPolicySpec spec;
    std::string error;
    CHECK(ResolveNamedPolicy(config, "flow_bundle", "", &spec, &error));
    CHECK(spec.family == PolicyFamily::FLOW_TRACKING);
    CHECK(std::string(PolicyFamilyName(spec.family)) == "flow_tracking");
    CHECK(Contains(spec.descriptor_path, "flow_bundle/descriptor.json"));
    CHECK(Contains(spec.bundle_directory, "flow_bundle"));

    std::vector<PolicyCatalogEntry> entries;
    CHECK(ListPolicyCatalog(store.string(), &entries, &error));
    CHECK(entries.size() == 2);
    // ListPolicyCatalog copies the filesystem iteration order, which is not defined.  Look the two
    // entries up by name instead of by index, so the assertion does not depend on that order.
    const auto find_entry = [&entries](const std::string& name) -> const PolicyCatalogEntry* {
      for (const PolicyCatalogEntry& entry : entries)
        if (entry.name == name) return &entry;
      return nullptr;
    };
    const PolicyCatalogEntry* flow_entry = find_entry("flow_bundle");
    const PolicyCatalogEntry* ddim_entry = find_entry("ddim_bundle");
    CHECK(flow_entry != nullptr && flow_entry->family == PolicyFamily::FLOW_TRACKING);
    CHECK(ddim_entry != nullptr && ddim_entry->family == PolicyFamily::DIFFUSION_TRACKING);

    // (2) `history_init: reference_pairs` is refused for flow: nothing fills the absent rows, so
    // the frozen reference roll-out would drive the command path before warmup.
    config.sim.diffusion.history_init = "reference_pairs";
    config.sim.diffusion.zero_fill_history = false;
    CHECK(!ResolveNamedPolicy(config, "flow_bundle", "", &spec, &error));
    CHECK(Contains(error, "reference_pairs"));
    // (3) the injected reference history.
    config.sim.diffusion.history_init = "encode_reference";
    config.sim.diffusion.history_injection = true;
    CHECK(!ResolveNamedPolicy(config, "flow_bundle", "", &spec, &error));
    CHECK(Contains(error, "encode_reference"));
    // (4) the reference-sourced current row, with an absent-row start that is otherwise allowed.
    config.sim.diffusion.history_init = "zero_fill";
    config.sim.diffusion.history_injection = false;
    config.sim.diffusion.zero_fill_history = true;
    config.sim.diffusion.current_state_from_reference = true;
    CHECK(!ResolveNamedPolicy(config, "flow_bundle", "", &spec, &error));
    CHECK(Contains(error, "current_state_source"));

    // The three absent-row starts stay available for flow.
    config.sim.diffusion.current_state_from_reference = false;
    config.sim.diffusion.history_init = "zero_fill";
    config.sim.diffusion.noise_fill_absent = false;
    config.sim.diffusion.plan_chaining = false;
    CHECK(ResolveNamedPolicy(config, "flow_bundle", "", &spec, &error));
    config.sim.diffusion.history_init = "init_noise_k1000";
    config.sim.diffusion.noise_fill_absent = true;
    CHECK(ResolveNamedPolicy(config, "flow_bundle", "", &spec, &error));
    config.sim.diffusion.history_init = "plan_chain";
    config.sim.diffusion.noise_fill_absent = false;
    config.sim.diffusion.plan_chaining = true;
    CHECK(ResolveNamedPolicy(config, "flow_bundle", "", &spec, &error));

    // Every one of the four is closed for a DDIM bundle in the same store: the refusal is
    // flow-only, so the frozen DDIM behaviour is unchanged.
    config.sim.diffusion.history_init = "reference_pairs";
    config.sim.diffusion.zero_fill_history = false;
    config.sim.diffusion.plan_chaining = false;
    config.sim.diffusion.current_state_from_reference = true;
    CHECK(ResolveNamedPolicy(config, "ddim_bundle", "", &spec, &error));
    CHECK(spec.family == PolicyFamily::DIFFUSION_TRACKING);
    CHECK(std::string(PolicyFamilyName(spec.family)) == "diffusion_tracking");
  }

  // Asset-level corruptions on a scratch copy of the fixture.
  {
    const fs::path dir = CopyValidBundle(valid, scratch, "missing_asset");
    std::error_code ec;
    fs::remove(dir / "denoiser.onnx", ec);
    ExpectLoadReject("missing_asset", dir, "missing");
  }
  {
    const fs::path dir = CopyValidBundle(valid, scratch, "runtime_decoder_byte_flip");
    std::string bytes = ReadFile(dir / "decoder.onnx");
    if (bytes.empty()) bytes = "x";
    bytes[0] = static_cast<char>(bytes[0] ^ 0x01);
    WriteFile(dir / "decoder.onnx", bytes);
    ExpectLoadReject("runtime_decoder_byte_flip", dir, "sha256");
  }
  {
    const fs::path dir = CopyValidBundle(valid, scratch, "runtime_encoder_byte_flip");
    std::string bytes = ReadFile(dir / "encoder.onnx");
    if (bytes.empty()) bytes = "x";
    bytes[std::min<std::size_t>(1, bytes.size() - 1)] =
        static_cast<char>(bytes[std::min<std::size_t>(1, bytes.size() - 1)] ^ 0x02);
    WriteFile(dir / "encoder.onnx", bytes);
    ExpectLoadReject("runtime_encoder_byte_flip", dir, "sha256");
  }
  {
    const fs::path dir = CopyValidBundle(valid, scratch, "duplicate_asset_path");
    YAML::Node root = YAML::Load(descriptor_text);
    root["assets"]["decoder_onnx"]["path"] = root["assets"]["encoder_onnx"]["path"].as<std::string>();
    root["assets"]["decoder_onnx"]["sha256"] = root["assets"]["encoder_onnx"]["sha256"].as<std::string>();
    WriteFile(dir / "descriptor.json", YAML::Dump(root));
    ExpectLoadReject("duplicate_asset_path", dir, "duplicate");
  }
  {
    const fs::path dir = CopyValidBundle(valid, scratch, "descriptor_outside_bundle");
    x2::d5::DiffusionBundlePayload payload;
    std::string error;
    const bool accepted =
        x2::d5::LoadDiffusionBundleClosure((valid / "descriptor.json").string(), dir.string(), &payload, &error);
    CHECK(!accepted && !error.empty());
  }
  // Optional guided-reference assets: the path containment and digest rules are the same as the
  // core closure.  Read the declared path from the descriptor so the case cannot drift.
  {
    const YAML::Node root = YAML::Load(descriptor_text);
    const std::string reference_path =
        root["guidance_references"][0]["path"].as<std::string>();
    const fs::path dir = CopyValidBundle(valid, scratch, "missing_guidance_reference");
    std::error_code ec;
    fs::remove(dir / reference_path, ec);
    ExpectLoadReject("missing_guidance_reference", dir, "missing");
  }
  {
    const YAML::Node root = YAML::Load(descriptor_text);
    const std::string reference_path =
        root["guidance_references"][0]["path"].as<std::string>();
    const fs::path dir = CopyValidBundle(valid, scratch, "guidance_reference_byte_flip");
    std::string bytes = ReadFile(dir / reference_path);
    if (bytes.empty()) bytes = "x";
    bytes[0] = static_cast<char>(bytes[0] ^ 0x01);
    WriteFile(dir / reference_path, bytes);
    ExpectLoadReject("guidance_reference_byte_flip", dir, "sha256");
  }
  // Two-member same-cohort guidance: the bootstrap table keeps the old form, the second member
  // table embeds its exact member contract.  Foreign members and digest mismatches are rejected.
  {
    ++checks;
    const fs::path dir = fixture_root / "guidance_cohort";
    x2::d5::DiffusionBundlePayload payload;
    std::string error;
    if (!x2::d5::LoadDiffusionBundleClosure((dir / "descriptor.json").string(), dir.string(),
                                            &payload, &error)) {
      std::cerr << "FAIL guidance_cohort closure was rejected: " << error << "\n";
      ++failures;
    } else {
      CHECK(payload.closure_verified);
      CHECK(payload.contract.guidance_references.size() == 2);
      CHECK(payload.guidance_references.size() == 2);
      CHECK(payload.guidance_references[0].display_id == "serve_l");
      CHECK(payload.guidance_references[0].member_id == payload.contract.bootstrap_member);
      CHECK(payload.guidance_references[1].display_id == "serve_r");
      CHECK(payload.guidance_references[1].member_id == "tennis_000");
      CHECK(!payload.guidance_references[1].bytes.empty());
    }
  }
  ExpectLoadReject("guidance_foreign_member", fixture_root / "guidance_foreign_member", "cohort");
  ExpectLoadReject("guidance_member_contract_mismatch",
                   fixture_root / "guidance_member_contract_mismatch", "contract.json");
  // Source legacy descriptor seams: v2 root contract identity, v3 selected member.
  ExpectLoadReject("v2_wrong_root_contract_id", fixture_root / "v2_wrong_root_contract_id",
                   "contract_identity");
  ExpectLoadReject("v2_wrong_model_id", fixture_root / "v2_wrong_model_id", "vae_identity");
  ExpectLoadReject("v2_wrong_contract_hash", fixture_root / "v2_wrong_contract_hash", "contract.json");
  ExpectLoadReject("v2_wrong_motion_hash", fixture_root / "v2_wrong_motion_hash", "motion.json");
  ExpectLoadReject("v2_bad_source_graph_digest", fixture_root / "v2_bad_source_graph_digest",
                   "64-character hex");
  ExpectLoadReject("v3_wrong_member_contract_id", fixture_root / "v3_wrong_member_contract_id",
                   "contract_identity");
  ExpectLoadReject("v3_wrong_member_contract_hash", fixture_root / "v3_wrong_member_contract_hash",
                   "contract.json");
  ExpectLoadReject("v3_wrong_member_motion_hash", fixture_root / "v3_wrong_member_motion_hash",
                   "motion.json");
  ExpectLoadReject("v3_wrong_member_teacher", fixture_root / "v3_wrong_member_teacher",
                   "bootstrap member");
  ExpectLoadReject("v3_duplicate_member", fixture_root / "v3_duplicate_member", "duplicated");
  ExpectLoadReject("v3_empty_members", fixture_root / "v3_empty_members", "members");
  ExpectLoadReject("v3_wrong_model_id", fixture_root / "v3_wrong_model_id", "vae_identity");
  ExpectLoadReject("vae_contract_identity_mismatch", fixture_root / "vae_contract_identity_mismatch",
                   "vae_identity");
  ExpectLoadReject("stats_artifact_mismatch", fixture_root / "stats_artifact_mismatch", "statistics artifact");
  // The 1e-6 standard-deviation floor is a DOUBLE rule: exactly 1e-6 passes (accepted above),
  // one source-double ulp below it is rejected.
  ExpectLoadReject("stats_std_floor_ulp_below", fixture_root / "stats_std_floor_ulp_below", "std floor");

  // The optional `statistics_sha256` key is the SOURCE statistics identity; the closure accepts
  // it and still hashes the artifact bytes as its own asset identity.
  {
    ++checks;
    const fs::path dir = fixture_root / "stats_source_identity";
    x2::d5::DiffusionBundlePayload payload;
    std::string error;
    if (!x2::d5::LoadDiffusionBundleClosure((dir / "descriptor.json").string(), dir.string(), &payload,
                                            &error)) {
      std::cerr << "FAIL stats_source_identity closure was rejected: " << error << "\n";
      ++failures;
    } else if (!payload.closure_verified || payload.stats_sha256 != payload.contract.stats_json.sha256) {
      std::cerr << "FAIL stats_source_identity closure identity is inconsistent\n";
      ++failures;
    }
  }

  // Optional third argument: a real-source closure directory that must load successfully.  The
  // bundle lane builds it with check_source_descriptor.py from the frozen, UNCHANGED legacy
  // descriptor plus the selected member's contract/motion; the runtime graph bytes are
  // placeholders and are hashed strictly as D5 assets.
  if (argc >= 4) {
    ++checks;
    const fs::path extra = argv[3];
    x2::d5::DiffusionBundlePayload payload;
    std::string error;
    if (!x2::d5::LoadDiffusionBundleClosure((extra / "descriptor.json").string(), extra.string(),
                                            &payload, &error)) {
      std::cerr << "FAIL real-source closure was rejected: " << error << "\n";
      ++failures;
    } else {
      CHECK(payload.closure_verified);
      CHECK(payload.bootstrap_vae.member_count() == 1);
      // A cohort may name its own member ids; the declared member is the contract of record.
      CHECK(payload.bootstrap_vae.members.front().teacher_id == payload.contract.bootstrap_member);
      CHECK(payload.bootstrap_vae.motion.frame_count() > 0);
      std::cout << "real-source closure accepted: version " << payload.bootstrap_vae.descriptor_version
                << ", member " << payload.bootstrap_vae.members.front().teacher_id
                << ", motion frames " << payload.bootstrap_vae.motion.frame_count() << "\n";
    }
  }

  if (failures == 0) {
    std::cout << "diffusion bundle tests: all passed (" << checks << " checks)\n";
    return 0;
  }
  std::cerr << "diffusion bundle tests: " << failures << " of " << checks << " checks failed\n";
  return 1;
}
