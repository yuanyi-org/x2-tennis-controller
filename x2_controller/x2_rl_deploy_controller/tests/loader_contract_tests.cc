// ORT-backed offline loader regression harness. No ROS node or runtime loop is created.
#include <array>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/hardware_config.h"
#include "x2_rl_deploy_controller/ort_value_guard.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"
#include "test_support.h"

using x2_test::failures;

int main(int argc, char **argv)
{
  if (argc != 2 && argc != 3) { std::fprintf(stderr, "usage: loader_contract_tests <hardware-config> [fixture-dir]\n"); return 2; }
  HardwareConfigLoad config;
  CHECK(LoadHardwareConfigBase(argv[1], &config));
  if (failures) return 1;
  auto env = std::make_shared<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "loader_contract_tests");
  LoadedPolicy standing;
  std::string error;
  CHECK(LoadStandingPolicy(config.config, env, &standing, &error));
  CHECK(standing.spec.family == PolicyFamily::VELOCITY);
  CHECK(LoadedPolicyObservationWidth(standing) == 102);
  CHECK(LoadedPolicyJson(standing).find("\"family\":\"velocity\"") != std::string::npos);
  CHECK(standing.session != nullptr);

  // Finding A: behavioral test of the ACTUAL Ort::Value guard on malformed values. The guard
  // must reject a non-tensor dtype, a wrong element type, and a wrong shape/count before any
  // GetTensorData<float>() access, and accept a correctly shaped float tensor.
  {
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::string guard_error;
    // Correct float32 [1,4] value passes.
    std::vector<float> good(4, 0.5F);
    int64_t good_shape[] = {1, 4};
    Ort::Value good_value = Ort::Value::CreateTensor<float>(memory, good.data(), good.size(), good_shape, 2);
    CHECK(ValidateActualFloatTensor(good_value, {1, 4}, "guard good", &guard_error));
    CHECK(guard_error.empty());
    // Wrong dtype: an int64 tensor with the right shape is rejected as non-float.
    std::vector<int64_t> ints(4, 3);
    Ort::Value int_value = Ort::Value::CreateTensor<int64_t>(memory, ints.data(), ints.size(), good_shape, 2);
    CHECK(!ValidateActualFloatTensor(int_value, {1, 4}, "guard dtype", &guard_error));
    CHECK(guard_error.find("float32") != std::string::npos);
    // Wrong shape/count: a float [1,3] value is rejected when [1,4] is expected.
    std::vector<float> shortv(3, 0.0F);
    int64_t short_shape[] = {1, 3};
    Ort::Value short_value = Ort::Value::CreateTensor<float>(memory, shortv.data(), shortv.size(), short_shape, 2);
    CHECK(!ValidateActualFloatTensor(short_value, {1, 4}, "guard shape", &guard_error));
    CHECK(guard_error.find("shape") != std::string::npos);
    // Wrong rank: a float [4] value is rejected against a rank-2 expectation.
    int64_t rank1_shape[] = {4};
    Ort::Value rank1_value = Ort::Value::CreateTensor<float>(memory, good.data(), good.size(), rank1_shape, 1);
    CHECK(!ValidateActualFloatTensor(rank1_value, {1, 4}, "guard rank", &guard_error));
  }

  std::vector<ResolvedPolicySpec> specs;
  std::vector<std::string> warnings;
  CHECK(ResolveLegacyPolicySpecs(config.config, &specs, &warnings, &error));
  if (specs.size() > 1) {
    LoadedPolicy tracking;
    CHECK(LoadResolvedPolicy(specs[1], config.config, env, &tracking, &error));
    CHECK(LoadedPolicyObservationWidth(tracking) == 164);
    // A checked session remains usable after the source pathname is gone: runtime owns
    // the byte-backed ORT session, rather than reopening it after validation.
    CHECK(tracking.session != nullptr && !tracking.model_bytes.empty());
  }

  std::vector<LoadedPolicy> policies;
  policies.emplace_back(std::move(standing));
  HardwareConfig missing_profile = config.config;
  missing_profile.damping.source = "native_profile";
  missing_profile.profile.path = "/tmp/x2_missing_profile_for_loader_test.yaml";
  std::vector<std::string> reasons;
  CHECK(!ValidateLoadedPoliciesCommandReady(missing_profile, policies, &reasons));
  CHECK(!reasons.empty());
  policies.front().metadata.joint_names.push_back("not_a_robot_joint");
  HardwareConfig map_check = config.config;
  map_check.damping.source = "constants";
  map_check.joint_default.gain_source = "policy_metadata_scaled";
  map_check.joint_default.pose_source = "policy_metadata";
  map_check.command.acknowledge_unmeasured_profiles = true;
  reasons.clear();
  CHECK(!ValidateLoadedPoliciesCommandReady(map_check, policies, &reasons));
  bool found = false; for (const auto &reason : reasons) if (reason.find("not_a_robot_joint") != std::string::npos) found = true;
  CHECK(found);

  if (argc == 3) {
    const std::string root = argv[2];
    auto load_fixture = [&](const std::string &file, bool expected, int width) {
      ResolvedPolicySpec spec;
      spec.name = file;
      spec.model_path = root + "/" + file;
      spec.family = PolicyFamily::TRACKING;
      spec.mode = ResolvedPolicyMode::NAMED;
      spec.effective_gain_multiplier = 1.0;
      LoadedPolicy fixture;
      const bool ok = LoadResolvedPolicy(spec, config.config, env, &fixture, &error);
      if (ok != expected) std::fprintf(stderr, "fixture %s: expected %d got %d (%s)\n", file.c_str(), expected, ok, error.c_str());
      CHECK(ok == expected);
      if (ok) CHECK(LoadedPolicyObservationWidth(fixture) == width);
    };
    load_fixture("gravity161.onnx", true, 161);
    load_fixture("baseline164.onnx", true, 164);
    load_fixture("anchor167.onnx", true, 167);
    load_fixture("scaled164.onnx", true, 164);
    // Pelvis-anchor fixtures (valid anchor body "pelvis" with reordered/unusual
    // body_names positions to ensure resolution is by name not fixed index).
    load_fixture("pelvis164.onnx", true, 164);
    load_fixture("pelvis167.onnx", true, 167);
    load_fixture("pelvis_reordered164.onnx", true, 164);
    // IMU-source provenance fixtures: the export declares which physical IMU backs
    // base_ang_vel, and that alone selects the measured-anchor source for a torso anchor.
    load_fixture("torso_imu164.onnx", true, 164);
    load_fixture("pelvis_imu164.onnx", true, 164);
    // Anchor-observing fixtures that must be rejected.
    load_fixture("missing_anchor164.onnx", false, 0);
    load_fixture("unsupported_anchor164.onnx", false, 0);
    load_fixture("duplicate_body164.onnx", false, 0);
    load_fixture("missing_body164.onnx", false, 0);
    load_fixture("zero_reference164.onnx", false, 0);
    load_fixture("wrong_dtype.onnx", false, 0);
    load_fixture("wrong_rank.onnx", false, 0);
    load_fixture("wrong_count.onnx", false, 0);
    load_fixture("nonfinite.onnx", false, 0);
    // IMU provenance that must be rejected rather than guessed.
    load_fixture("torso_imu_pelvis_anchor164.onnx", false, 0);
    load_fixture("torso_imu_gravity167.onnx", false, 0);
    load_fixture("imu_truncated164.onnx", false, 0);
    load_fixture("imu_mismatched164.onnx", false, 0);
    load_fixture("imu_partial164.onnx", false, 0);
    load_fixture("imu_unknown_site164.onnx", false, 0);

    // Finding B: the loaded-policy JSON carries the promised truthful diagnostics for every
    // loaded family, with correct-length numeric vectors and the frame conventions. This
    // asserts presence/structure in C++; loader_json_contract.sh independently parses the
    // same bytes with Python's json.load.
    {
      ResolvedPolicySpec spec;
      spec.name = "anchor167";
      spec.model_path = root + "/anchor167.onnx";
      spec.family = PolicyFamily::TRACKING;
      spec.mode = ResolvedPolicyMode::NAMED;
      spec.effective_gain_multiplier = 0.8;
      spec.gain_source = "named sidecar";
      LoadedPolicy anchor;
      CHECK(LoadResolvedPolicy(spec, config.config, env, &anchor, &error));
      const std::string js = LoadedPolicyJson(anchor);
      for (const char *key : {"\"joint_order\"", "\"default_joint_pos\"", "\"action_scale\"",
                              "\"exported_kp\"", "\"exported_kd\"", "\"effective_kp\"", "\"effective_kd\"",
                              "\"preprocessing\"", "\"embedded_normalization\":true", "\"hashes\"",
                              "\"model_sha256\"", "\"main_config_sha256\":\"unknown\"", "\"motion\"",
                              "\"length_frames\":\"unknown\"", "\"fps\":\"unknown\"",
                              "\"frame_conventions\"", "\"projected_gravity_frame\":\"pelvis\"",
                              "\"base_ang_vel_frame\":\"pelvis\"", "[m00,m01,m10,m11,m20,m21]"}) {
        if (js.find(key) == std::string::npos) std::fprintf(stderr, "anchor167 JSON missing %s\n", key);
        CHECK(js.find(key) != std::string::npos);
      }
      // Anchor orientation is now an object with name/source/index, not a bare string.
      CHECK(js.find("\"anchor_orientation\":{\"name\":\"torso_link\",\"source\":\"pelvis_imu_plus_waist_fk\",\"reference_index\":0}") != std::string::npos);
      // Effective gains are exported gains scaled once by the effective multiplier (0.8).
      CHECK(js.find("\"gain_multiplier\":0.8") != std::string::npos);
    }
    // Retained byte-backed session remains runnable after its source pathname is removed.
    ResolvedPolicySpec retained_spec;
    retained_spec.name = "retained";
    retained_spec.model_path = root + "/gravity161.onnx";
    retained_spec.family = PolicyFamily::TRACKING;
    retained_spec.mode = ResolvedPolicyMode::NAMED;
    retained_spec.effective_gain_multiplier = 1.0;
    LoadedPolicy retained;
    CHECK(LoadResolvedPolicy(retained_spec, config.config, env, &retained, &error));
    const std::string moved = retained_spec.model_path + ".moved";
    CHECK(std::rename(retained_spec.model_path.c_str(), moved.c_str()) == 0);
    std::vector<float> obs(161, 0.0F);
    float ts = 0.0F;
    int64_t obs_shape[] = {1, 161}, ts_shape[] = {1, 1};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<Ort::Value, 2> inputs = {
      Ort::Value::CreateTensor<float>(memory, obs.data(), obs.size(), obs_shape, 2),
      Ort::Value::CreateTensor<float>(memory, &ts, 1, ts_shape, 2)};
    const char *input_names[] = {"obs", "time_step"};
    const char *output_names[] = {"actions"};
    try { CHECK(retained.session->Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), 2, output_names, 1).size() == 1); }
    catch (const Ort::Exception &) { CHECK(false); }
    CHECK(std::rename(moved.c_str(), retained_spec.model_path.c_str()) == 0);

    // Finding A: time-dependent ACTUAL output shape. time_shift.onnx declares actions with a
    // dynamic dimension and returns [1,31] at time_step<=0.5 but [1,30] afterwards. The loader
    // rejects the dynamic declaration up front; and the actual guard rejects the shorter tensor
    // returned at a later frame, even though frame-0 validation passed, before any indexing.
    {
      ResolvedPolicySpec ts_spec;
      ts_spec.name = "time_shift";
      ts_spec.model_path = root + "/time_shift.onnx";
      ts_spec.family = PolicyFamily::TRACKING;
      ts_spec.mode = ResolvedPolicyMode::NAMED;
      ts_spec.effective_gain_multiplier = 1.0;
      LoadedPolicy rejected;
      std::string ts_error;
      CHECK(!LoadResolvedPolicy(ts_spec, config.config, env, &rejected, &ts_error));

      // Open the session directly to exercise the runtime guard against the real time-dependent
      // output. Loader static checks do not run here; this is exactly the runtime path.
      std::vector<unsigned char> bytes;
      { std::ifstream in(ts_spec.model_path, std::ios::binary); CHECK(in.good());
        bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); }
      Ort::SessionOptions opts; opts.SetIntraOpNumThreads(1);
      Ort::Session ts_session(*env, bytes.data(), bytes.size(), opts);
      auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      std::vector<float> zero(161, 0.0F);
      int64_t os[] = {1, 161}, tss[] = {1, 1};
      const char *ins[] = {"obs", "time_step"};
      const char *outs[] = {"actions"};
      auto run_at = [&](float t) {
        float tv = t;
        std::array<Ort::Value, 2> vals = {
          Ort::Value::CreateTensor<float>(mem, zero.data(), zero.size(), os, 2),
          Ort::Value::CreateTensor<float>(mem, &tv, 1, tss, 2)};
        return ts_session.Run(Ort::RunOptions{nullptr}, ins, vals.data(), 2, outs, 1);
      };
      std::string guard_error;
      auto frame0 = run_at(0.0F);
      CHECK(frame0.size() == 1);
      CHECK(ValidateActualFloatTensor(frame0[0], {1, 31}, "time_shift frame0 actions", &guard_error));
      auto frame1 = run_at(1.0F);
      CHECK(frame1.size() == 1);
      CHECK(!ValidateActualFloatTensor(frame1[0], {1, 31}, "time_shift frame1 actions", &guard_error));
      CHECK(guard_error.find("shape") != std::string::npos);
    }
  }
  if (!failures) std::printf("loader contract tests: all passed\n");
  return failures ? 1 : 0;
}
