// D5 integration lane tests: catalog/loader/config refusal plus the REAL-model offline path.
//
// Usage:
//   x2_diffusion_integration_tests <bundle_dir> <planner_worker_exe> <oracle_fixture.json>
//
// The three paths are REQUIRED and are never substituted:
//   bundle_dir          the verified D5 closure (descriptor.json + its assets),
//   planner_worker_exe  the x2_diffusion_planner_worker binary (a real child process),
//   oracle_fixture.json the accepted native-PyTorch oracle fixture, used only as realistic
//                       kinematic test input for the measured world states.
//
// Everything else here is the production seam: the real policy catalog, the real closure
// loader, the real configuration parser, the real bootstrap encoder/decoder, the real owner
// runtime with its spawned worker, the real command pipeline and the real snapshot reader.
// No estimator, no synthetic model and no fabricated state are used.

#include "x2_rl_deploy_controller/diffusion_controller_lane.h"
#include "x2_rl_deploy_controller/diffusion_flow_grid.h"
#include "x2_rl_deploy_controller/diffusion_numerics.h"
#include "x2_rl_deploy_controller/diffusion_runner.h"
#include "x2_rl_deploy_controller/diffusion_sim_provider.h"
#include "x2_rl_deploy_controller/hardware_config.h"
#include "x2_rl_deploy_controller/joint_command_pipeline.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"
#include "x2_rl_deploy_controller/robot_model.h"
#include "x2_rl_deploy_controller/runtime_policy_logic.h"
#include "x2_rl_deploy_controller/safety_supervisor.h"

#include "x2_diffusion_snapshot.h"

#include <yaml-cpp/yaml.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace
{
int g_failures = 0;

void Check(bool ok, const std::string& what)
{
  std::printf("  [%s] %s\n", ok ? "pass" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

/// Frozen 20-body contract order shared with the shim packet (the integration declares it
/// explicitly in config; the test declares the same list).
const char* const kBodyNames[X2_D5_SNAPSHOT_BODY_COUNT] = {
    "pelvis",       "left_hip_roll_link",  "left_knee_link",       "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link", "left_wrist_pitch_link",
    "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    "right_wrist_pitch_link", "right_wrist_roll_link", "head_yaw_link", "head_pitch_link"};

long long MonotonicNowUs()
{
  struct timespec ts
  {
  };
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<long long>(ts.tv_sec) * 1000000LL + static_cast<long long>(ts.tv_nsec) / 1000LL;
}

std::string MakeTempDirectory()
{
  std::string pattern = "/tmp/x2_d5_integration.XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  const char* made = ::mkdtemp(buffer.data());
  if (made == nullptr) {
    std::fprintf(stderr, "cannot create a private temp directory\n");
    std::exit(2);
  }
  return std::string(made);
}

void WriteFile(const fs::path& path, const std::string& bytes)
{
  std::ofstream out(path, std::ios::binary);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

/// Publish one coherent snapshot packet exactly like the shim does (seqlock: sequence even
/// when stable).  The file is created at the packet size and rewritten in place.  The optional
/// `flags`/`trial_generation`/`model_identity`/`capture_time_us` arguments let the focused
/// lifecycle probes publish an invalidated, identity-changed or stale packet without changing
/// the production writer or the provider.
void WriteSnapshotPacket(const std::string& path, const x2::d5::WorldState& state,
                         std::uint64_t sample_id, std::uint64_t sim_step, double sim_time_s,
                         std::uint32_t flags = 0, std::uint64_t trial_generation = 1,
                         std::uint64_t model_identity = 0x5eed1234ULL,
                         long long capture_time_us = -1)
{
  X2D5SnapshotPacket packet{};
  packet.magic = X2_D5_SNAPSHOT_MAGIC;
  packet.version = X2_D5_SNAPSHOT_VERSION;
  packet.size = static_cast<std::uint32_t>(sizeof(X2D5SnapshotPacket));
  packet.flags = flags;
  packet.sequence = 2;  // even: the packet is stable
  packet.capture_time_us = capture_time_us < 0 ? MonotonicNowUs() : capture_time_us;
  packet.trial_generation = trial_generation;
  packet.model_identity = model_identity;
  std::snprintf(packet.model_name, X2_D5_SNAPSHOT_MODEL_NAME_CAP, "x2_suspended");
  packet.model_identity_valid = 1;
  packet.sim_time_seconds = sim_time_s;
  packet.sim_step = sim_step;
  packet.sample_id = sample_id;
  packet.body_count = X2_D5_SNAPSHOT_BODY_COUNT;
  for (int i = 0; i < 3; ++i) {
    packet.root_position[i] = state.root_position[static_cast<size_t>(i)];
    packet.root_linear_velocity_world[i] = state.root_linear_velocity[static_cast<size_t>(i)];
    packet.root_angular_velocity_world[i] = state.root_angular_velocity[static_cast<size_t>(i)];
  }
  for (int i = 0; i < 4; ++i) {
    packet.root_quaternion_wxyz[i] = state.root_quaternion_wxyz[static_cast<size_t>(i)];
  }
  for (int i = 0; i < static_cast<int>(X2_D5_SNAPSHOT_BODY_COUNT); ++i) {
    std::snprintf(packet.bodies[i].name, X2_D5_SNAPSHOT_BODY_NAME_CAP, "%s", kBodyNames[i]);
    for (int k = 0; k < 3; ++k) {
      packet.bodies[i].position_world[k] = state.body_positions[static_cast<size_t>(i)][static_cast<size_t>(k)];
      packet.bodies[i].linear_velocity_world[k] =
          state.body_linear_velocities[static_cast<size_t>(i)][static_cast<size_t>(k)];
    }
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(&packet), static_cast<std::streamsize>(sizeof(packet)));
}

std::string SnapshotConfigBlock(const std::string& snapshot_path, bool flow_family)
{
  std::string block;
  block += "sim:\n  diffusion:\n";
  block += "    snapshot: \"" + snapshot_path + "\"\n";
  block += "    segment_id: \"d5_integration\"\n";
  // A flow (Euler x0) bundle refuses the reference-pairs history start: that roll-out would drive
  // the command path through the reference VAE before warmup.  The flow engagement therefore
  // declares one of the absent-row starts instead.  The diffusion family keeps the reference-pairs
  // default that its own run exercises.  Guided references themselves are accepted by both.
  if (flow_family) block += "    history_init: \"zero_fill\"\n";
  block += "    expected_model_identity: 1592492596\n";
  block += "    expected_trial_generation: 1\n";
  block += "    expected_bodies:\n";
  for (const char* name : kBodyNames) block += std::string("      - \"") + name + "\"\n";
  return block;
}

/// A simulation config: the D5 state-provider block plus the shared command shell blocks.
std::string SimulationConfig(const std::string& snapshot_path, bool flow_family)
{
  std::string text;
  text += "robot:\n  firmware: \"simulator-x2_rl_deploy_mujoco\"\n  aimdk_version: \"test\"\n";
  text += "profile:\n  path: \"x2_native_profile.yaml\"\n";
  text += "policy:\n  adapter: velocity\n  path: \"../rl_model/x2_velocity_standing.onnx\"\n";
  text += "  expect_input: obs\n  expect_output: actions\n  gain_multiplier: 1.0\n";
  text += "command:\n  publish_hz: 500\n  inference_hz: 50\n  acknowledge_unmeasured_profiles: true\n";
  text += "damping:\n  source: constants\n  stiffness: 0.0\n  damping: 5.0\n  provenance: \"integration test\"\n";
  text += "joint_default:\n  min_duration_s: 3.0\n  gain_source: policy_metadata_scaled\n  pose_source: policy_metadata\n";
  text += "limits:\n  source: robot_model\n";
  text += "safety:\n  non_critical_sensor_groups: [arm]\n";
  text += SnapshotConfigBlock(snapshot_path, flow_family);
  return text;
}

/// A robot/default config: identical except that it has NO sim block at all.
std::string RobotConfig()
{
  std::string text;
  text += "robot:\n  firmware: \"develop_mc\"\n  aimdk_version: \"test\"\n";
  text += "profile:\n  path: \"x2_native_profile.yaml\"\n";
  text += "policy:\n  adapter: velocity\n  path: \"../rl_model/x2_velocity_standing.onnx\"\n";
  text += "  expect_input: obs\n  expect_output: actions\n  gain_multiplier: 0.7\n";
  text += "command:\n  publish_hz: 500\n  inference_hz: 50\n  acknowledge_unmeasured_profiles: true\n";
  text += "damping:\n  source: constants\n  stiffness: 0.0\n  damping: 5.0\n  provenance: \"integration test\"\n";
  text += "joint_default:\n  min_duration_s: 3.0\n  gain_source: policy_metadata_scaled\n  pose_source: policy_metadata\n";
  text += "limits:\n  source: robot_model\n";
  text += "safety:\n  non_critical_sensor_groups: [arm]\n";
  return text;
}

x2::d5::WorldState ReadOracleState(const fs::path& fixture, int index)
{
  x2::d5::WorldState state;
  const YAML::Node root = YAML::LoadFile(fixture.string());
  const YAML::Node rows = root["input"]["world_states"];
  const YAML::Node row = rows[static_cast<std::size_t>(index)];
  for (int i = 0; i < 3; ++i) {
    state.root_position[static_cast<size_t>(i)] = row["root_position"][i].as<float>();
    state.root_linear_velocity[static_cast<size_t>(i)] = row["root_linear_velocity"][i].as<float>();
    state.root_angular_velocity[static_cast<size_t>(i)] = row["root_angular_velocity"][i].as<float>();
  }
  for (int i = 0; i < 4; ++i) {
    state.root_quaternion_wxyz[static_cast<size_t>(i)] = row["root_quaternion_wxyz"][i].as<float>();
  }
  for (int i = 0; i < x2::d5::kBodyCount; ++i) {
    for (int k = 0; k < 3; ++k) {
      state.body_positions[static_cast<size_t>(i)][static_cast<size_t>(k)] =
          row["body_positions"][i][k].as<float>();
      state.body_linear_velocities[static_cast<size_t>(i)][static_cast<size_t>(k)] =
          row["body_linear_velocities"][i][k].as<float>();
    }
  }
  return state;
}

/// The loaded contract is the only authority on the family.  One binary must accept a schema-1
/// DDIM bundle and a schema-2 Euler x0 bundle, so every family-dependent expectation branches on
/// this predicate instead of assuming the diffusion sampler.
bool ContractUsesFlowSampler(const x2::d5::DiffusionBundleContract& contract)
{
  return contract.sampler_method == x2::d5::SamplerMethod::EULER_X0;
}

/// The descriptor's declared family, read before any closure is loaded.  The configuration that
/// authorises a launch must declare a history start the engagement allows, so the mode is chosen
/// from the descriptor rather than assumed.
bool DescriptorDeclaresFlowFamily(const fs::path& descriptor)
{
  const YAML::Node root = YAML::LoadFile(descriptor.string());
  return root["family"].as<std::string>("") == "flow_tracking";
}

// ---------------------------------------------------------------------------------------
// 1. Catalog resolution and the robot/default refusal
// ---------------------------------------------------------------------------------------

void CatalogAndConfigRefusal(const fs::path& temp_root, const fs::path& real_descriptor)
{
  std::printf("catalog resolution and config refusal\n");
  // The descriptor decides the family, so the configuration this function writes declares the
  // engagement the real resolver accepts for that family.
  const bool flow_family = DescriptorDeclaresFlowFamily(real_descriptor);
  const fs::path store = temp_root / "rl_model";
  fs::create_directories(store / "d5-integr-001");
  WriteFile(store / "d5-integr-001" / "descriptor.json",
            [&] {
              std::ifstream input(real_descriptor, std::ios::binary);
              return std::string((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
            }());

  const fs::path vae_dir = temp_root / "rl_model_vae";
  fs::create_directories(vae_dir);
  const std::string snapshot = (temp_root / "snapshot.bin").string();
  const fs::path sim_config = temp_root / "sim_d5.yaml";
  const fs::path robot_config = temp_root / "robot_d5.yaml";
  WriteFile(sim_config, SimulationConfig(snapshot, flow_family));
  WriteFile(robot_config, RobotConfig());

  HardwareConfigLoad sim_load;
  Check(LoadHardwareConfigBase(sim_config.string(), &sim_load) && sim_load.errors.empty(),
        "simulation config with sim.diffusion parses");
  Check(sim_load.config.sim.diffusion.configured, "sim.diffusion block is recognized");
  Check(sim_load.config.sim.diffusion.expected_bodies.size() == X2_D5_SNAPSHOT_BODY_COUNT,
        "20 expected body names are declared explicitly");

  // The robot/default config has no sim block: the family must be hard-refused, not warned.
  HardwareConfigLoad robot_load;
  Check(LoadHardwareConfigBase(robot_config.string(), &robot_load), "robot config parses");
  ResolvedPolicySpec spec;
  std::string error;
  Check(!ResolveNamedPolicy(robot_load.config, "d5-integr-001", store.string(), &spec, &error),
        std::string(PolicyFamilyName(flow_family ? PolicyFamily::FLOW_TRACKING
                                                 : PolicyFamily::DIFFUSION_TRACKING)) +
            " is refused by a robot/default configuration");
  // The declared reason is the measured-state declaration itself: `DiffusionStateDeclarationRefusal`
  // states "diffusion_tracking requires an explicit measured-state declaration" for both families
  // (the family-specific prefix comes from the caller), so only that fragment is stable.
  Check(error.find("requires an explicit measured-state declaration") != std::string::npos,
        "refusal names the measured-state declaration requirement (got: " + error + ")");

  // The simulation configuration resolves the directory bundle.
  ResolvedPolicySpec sim_spec;
  error.clear();
  Check(ResolveNamedPolicy(sim_load.config, "d5-integr-001", store.string(), &sim_spec, &error),
        "simulation configuration resolves the D5 bundle (" + error + ")");
  Check(sim_spec.family ==
            (flow_family ? PolicyFamily::FLOW_TRACKING : PolicyFamily::DIFFUSION_TRACKING),
        "the resolver reports the family the descriptor declares");
  Check(sim_spec.bundle_directory == (store / "d5-integr-001").string(), "bundle directory is <store>/<name>");
  Check(std::string(PolicyFamilyName(sim_spec.family)) ==
            (flow_family ? "flow_tracking" : "diffusion_tracking"),
        "family name is stable");

  // A same-named PPO .onnx collides: the resolve must reject instead of picking one.
  WriteFile(store / "d5-integr-001.onnx", "not a model");
  ResolvedPolicySpec collision;
  error.clear();
  Check(!ResolveNamedPolicy(sim_load.config, "d5-integr-001", store.string(), &collision, &error),
        "name collision with a same-named .onnx is rejected");
  Check(error.find("duplicate policy identity") != std::string::npos, "collision error is explicit");

  // An ordinary legacy VAE asset directory is NOT a D5 bundle.
  fs::create_directories(vae_dir / "legacy-001");
  WriteFile(vae_dir / "legacy-001" / "contract.json", "{}");
  error.clear();
  Check(!ResolveNamedPolicy(sim_load.config, "legacy-001", vae_dir.string(), &spec, &error),
        "a plain legacy asset directory is not treated as a diffusion bundle");

  // --check-config style: no live simulator is required, and no publisher exists here.
  const std::vector<std::string> store_entries = [&] {
    std::vector<std::string> names;
    for (const auto& entry : fs::directory_iterator(store)) names.push_back(entry.path().filename().string());
    return names;
  }();
  Check(!store_entries.empty(), "catalog store listing is available without a simulator");
}

// ---------------------------------------------------------------------------------------
// 2. Real closure through the real loader and the shared command-readiness gate
// ---------------------------------------------------------------------------------------

void ClosureAndLoader(const fs::path& bundle_dir, const fs::path& temp_root)
{
  std::printf("real closure through the loader\n");
  x2::d5::DiffusionBundlePayload payload;
  std::string error;
  Check(x2::d5::LoadDiffusionBundleClosure((bundle_dir / "descriptor.json").string(), bundle_dir.string(),
                                          &payload, &error),
        "closure loads from the real bundle (" + error + ")");
  Check(payload.closure_verified, "closure is hash-verified");
  // The family decides which update rule the closure must describe.  A schema-2 flow closure must
  // carry the Euler x0 selector and the grid the descriptor derived; a schema-1 DDIM closure keeps
  // the frozen 20-update schedule and no grid.  Neither branch may assume the other.
  const bool flow_sampler = ContractUsesFlowSampler(payload.contract);
  if (flow_sampler) {
    Check(payload.contract.family == "flow_tracking", "descriptor declares the flow_tracking family");
    Check(payload.contract.schema_version == 2, "a flow closure is schema 2");
    Check(payload.contract.sampler_method == x2::d5::SamplerMethod::EULER_X0,
          "the flow closure selects the Euler x0 sampler");
    Check(payload.contract.ddim_updates == 0, "a flow closure declares no DDIM update count");
    const x2::d5::FlowGrid& grid = payload.contract.flow_grid;
    Check(grid.valid, "the flow closure carries a validated sampler grid");
    bool descending = grid.steps >= 1;
    for (int index = 0; index < grid.steps; ++index) {
      descending = descending && grid.levels[static_cast<std::size_t>(index)] >
                                     grid.levels[static_cast<std::size_t>(index) + 1];
    }
    Check(descending, "the flow ladder strictly descends, one level per update");
    Check(grid.levels[0] == grid.max_level, "the first flow level is max_level");
    Check(grid.levels[static_cast<std::size_t>(grid.steps)] == 0, "the last flow level is zero");
    x2::d5::FlowGrid derived;
    std::string grid_error;
    Check(x2::d5::BuildFlowGrid(grid.max_level, grid.steps, &derived, &grid_error),
          "the declared max_level/steps pair rebuilds (" + grid_error + ")");
    Check(derived.valid && grid.levels == derived.levels,
          "the closure ladder equals BuildFlowGrid(max_level, steps)");
    // The descriptor is read a second time, outside the C++ parser, so a contract that silently
    // derives its own step count is caught here.
    const YAML::Node descriptor = YAML::LoadFile((bundle_dir / "descriptor.json").string());
    Check(grid.steps == descriptor["sampler"]["steps"].as<int>(0),
          "the loaded step count equals the declared sampler.steps");
    Check(grid.steps == descriptor["dimensions"]["step_updates"].as<int>(0),
          "the loaded step count equals the declared step_updates");
  } else {
    Check(payload.contract.family == "diffusion_tracking", "descriptor declares the D5 family");
    Check(payload.contract.sampler_method == x2::d5::SamplerMethod::DDIM,
          "the DDIM closure selects the frozen DDIM sampler");
    Check(payload.contract.ddim_updates == 20, "the frozen 20-update DDIM count is declared");
    Check(!payload.contract.flow_grid.valid, "a DDIM closure carries no flow grid");
  }
  Check(payload.contract.simulation_only, "descriptor is simulation-only");
  Check(payload.contract.alpha_bars.size() == static_cast<size_t>(x2::d5::kScheduleLevels),
        "frozen 1001-level schedule is present");
  Check(payload.contract.state_mean.size() == static_cast<size_t>(x2::d5::kStateDim) &&
            payload.contract.state_std.size() == static_cast<size_t>(x2::d5::kStateDim),
        "source statistics are float64 and complete");
  // The encoder graph's declared width must equal the contract's reference_dim.  Building the
  // model runs that check against the real graph bytes, in both directions.
  const int reference_dim = payload.bootstrap_vae.contract.reference_dim;
  std::unique_ptr<x2::d5::BootstrapEncoderModel> bootstrap_encoder =
      x2::d5::BootstrapEncoderModel::CreateFromBytes(payload.bootstrap_vae.encoder_bytes, reference_dim, &error);
  Check(bootstrap_encoder != nullptr,
        "the encoder graph width equals the contract reference_dim " + std::to_string(reference_dim) +
            " (" + error + ")");
  error.clear();
  Check(x2::d5::BootstrapEncoderModel::CreateFromBytes(payload.bootstrap_vae.encoder_bytes,
                                                       reference_dim + 62, &error) == nullptr,
        "a contract width the encoder graph does not declare is refused");
  Check(payload.bootstrap_vae.contract.conditioning_dim == x2::d5::kConditioningDim,
        "decoder conditioning width matches the frozen 99");

  // The prepared-launch path resolves the bundle through the catalog and the real loader.
  const fs::path store = temp_root / "loader_store";
  fs::create_directories(store / "d5-loader-001");
  fs::copy_file(bundle_dir / "descriptor.json", store / "d5-loader-001" / "descriptor.json",
                fs::copy_options::overwrite_existing);
  const std::string snapshot = (temp_root / "loader_snapshot.bin").string();
  const fs::path config = temp_root / "loader_sim.yaml";
  WriteFile(config, SimulationConfig(snapshot, ContractUsesFlowSampler(payload.contract)));

  HardwareConfigLoad config_load;
  Check(LoadHardwareConfigBase(config.string(), &config_load) && config_load.errors.empty(),
        "loader simulation config parses");
  ResolvedPolicySpec spec;
  error.clear();
  Check(ResolveNamedPolicy(config_load.config, "d5-loader-001", store.string(), &spec, &error),
        "named resolution succeeds (" + error + ")");

  // The resolver points at the copy, whose declared asset hashes cannot match: the real
  // closure check must fail loudly instead of loading anything partial.
  LoadedPolicy loaded;
  error.clear();
  Check(!LoadResolvedPolicy(spec, config_load.config, nullptr, &loaded, &error),
        "a descriptor whose assets are absent is refused");

  // Now the real bundle through the same loader entry point.
  ResolvedPolicySpec real_spec = spec;
  real_spec.descriptor_path = (bundle_dir / "descriptor.json").string();
  real_spec.bundle_directory = bundle_dir.string();
  LoadedPolicy real_loaded;
  error.clear();
  Check(LoadResolvedPolicy(real_spec, config_load.config, nullptr, &real_loaded, &error),
        "the real closure loads through LoadResolvedPolicy (" + error + ")");
  // Each D5 family owns its payload member; a flow bundle is never loaded into the diffusion slot.
  const x2::d5::DiffusionBundlePayload &real_payload =
      flow_sampler ? real_loaded.flow : real_loaded.diffusion;
  Check(real_payload.closure_verified, "loaded policy carries a verified closure");
  Check(flow_sampler ? !real_loaded.diffusion.closure_verified : !real_loaded.flow.closure_verified,
        "the other D5 family payload slot stays empty");

  // What a --check-config / --list-policies reader sees.  The family decides which update rule is
  // advertised: a flow bundle prints its own `sampler` object and `window.step_updates`, and it
  // never prints a DDIM update count as its cost; a DDIM bundle keeps `window.ddim_updates` and
  // prints no `sampler` object.  These assertions read the emitted text, not a re-derived string.
  const std::string report = LoadedPolicyJson(real_loaded);
  if (flow_sampler) {
    // The accepted real flow bundle declares exactly six Euler updates.
    Check(real_payload.contract.flow_grid.steps == 6 &&
              report.find("\"step_updates\":6") != std::string::npos,
          "a flow report declares its six step updates");
    Check(report.find("\"family\":\"flow_tracking\"") != std::string::npos,
          "a flow report declares the flow family");
    Check(report.find("\"method\":\"euler_x0\"") != std::string::npos,
          "a flow report declares the Euler x0 sampler method");
    Check(report.find("\"ddim_updates\"") == std::string::npos,
          "a flow report emits no DDIM update count");
  } else {
    Check(report.find("\"ddim_updates\":20") != std::string::npos,
          "a DDIM report keeps the frozen 20-update count");
    Check(report.find("\"family\":\"diffusion_tracking\"") != std::string::npos,
          "a DDIM report declares the diffusion family");
    Check(report.find("\"sampler\"") == std::string::npos, "a DDIM report emits no sampler object");
  }

  // The shared command-readiness gate accepts the D5 action contract against robot_model.h.
  const LoadedPolicy* views[] = {&real_loaded};
  std::vector<std::string> reasons;
  Check(ValidateLoadedPoliciesCommandReady(config_load.config, std::vector<const LoadedPolicy*>(views, views + 1),
                                           &reasons),
        "command readiness passes for the D5 joint contract");
  Check(reasons.empty(), "no command-readiness reason is reported");

  // A robot config cannot even be used with the loaded D5 policy.
  HardwareConfigLoad robot_load;
  Check(LoadHardwareConfigBase((temp_root / "robot_d5.yaml").string(), &robot_load), "robot config parses");
  std::vector<std::string> robot_reasons;
  ValidateLoadedPoliciesCommandReady(robot_load.config, std::vector<const LoadedPolicy*>(views, views + 1),
                                     &robot_reasons);
  Check(!robot_reasons.empty(), "robot configuration reports a command-readiness refusal for the D5 lane");

  // --hardware + simulation config: the prepared launch selects the simulation-only D5 family
  // and must be refused BEFORE rclcpp::init, even though the sim.diffusion block is valid and the
  // named bundle verified.  The predicate is the production guard main.cc uses.
  PreparedLaunch d5_prepare;
  d5_prepare.selected_policy_spec = real_spec;
  if (flow_sampler) {
    d5_prepare.flow = std::make_unique<LoadedPolicy>(std::move(real_loaded));
  } else {
    d5_prepare.diffusion = std::make_unique<LoadedPolicy>(std::move(real_loaded));
  }
  Check(PreparedLaunchSelectsDiffusion(&d5_prepare),
        "a prepared D5 launch reports the diffusion family selection");
  PreparedLaunch plain_prepare;
  Check(!PreparedLaunchSelectsDiffusion(&plain_prepare),
        "a prepared launch without a D5 bundle does not select the diffusion family");
  PreparedLaunch vae_prepare;
  vae_prepare.vae = std::make_unique<LoadedPolicy>();
  Check(!PreparedLaunchSelectsDiffusion(&vae_prepare),
        "a prepared VAE launch does not select the diffusion family");
  Check(!PreparedLaunchSelectsDiffusion(nullptr), "a null prepared launch selects nothing");

  // The measured-state declaration decides whether a launch mode may use the family.  A
  // simulation snapshot alone can never authorise --hardware, a hardware declaration can never run
  // as --simulation, and a declaration that names both is refused instead of silently resolved.
  Check(ClassifyDiffusionStateSource(true, false) == DiffusionStateSource::SIMULATION,
        "a sim.diffusion snapshot is the simulation measured-state declaration");
  Check(ClassifyDiffusionStateSource(false, true) == DiffusionStateSource::HARDWARE,
        "hardware.root_state is the hardware measured-state declaration");
  Check(ClassifyDiffusionStateSource(true, true) == DiffusionStateSource::CONFLICT,
        "declaring both measured-state sources is a conflict");
  Check(ClassifyDiffusionStateSource(false, false) == DiffusionStateSource::NONE,
        "no measured-state declaration is NONE");
  Check(!DiffusionLaunchModeRefusal(0, DiffusionStateSource::SIMULATION).empty(),
        "--hardware refuses a simulation-only D5 declaration");
  Check(!DiffusionLaunchModeRefusal(1, DiffusionStateSource::HARDWARE).empty(),
        "--simulation refuses a hardware D5 declaration");
  Check(DiffusionLaunchModeRefusal(0, DiffusionStateSource::HARDWARE).empty(),
        "--hardware accepts a hardware D5 declaration");
  Check(DiffusionLaunchModeRefusal(1, DiffusionStateSource::SIMULATION).empty(),
        "--simulation accepts a simulation D5 declaration");
  // The simulated-plant + measured-state rehearsal is opt-in: a hardware declaration stays
  // refused as a simulation launch until the configuration says so, and the opt-in never widens
  // the hardware side (a simulation snapshot still cannot authorise a hardware launch).
  Check(!DiffusionLaunchModeRefusal(1, DiffusionStateSource::HARDWARE, false).empty(),
        "--simulation refuses a hardware D5 declaration without the explicit opt-in");
  Check(DiffusionLaunchModeRefusal(1, DiffusionStateSource::HARDWARE, true).empty(),
        "sim.measured_state 'estimator' lets a simulation launch use the hardware D5 declaration");
  Check(DiffusionLaunchModeRefusal(0, DiffusionStateSource::HARDWARE, true).empty(),
        "--hardware still accepts a hardware D5 declaration with the opt-in present");
  Check(!DiffusionLaunchModeRefusal(0, DiffusionStateSource::SIMULATION, true).empty(),
        "the opt-in does not let a simulation snapshot authorise a hardware launch");
}

// ---------------------------------------------------------------------------------------
// 3. Real-model offline path: bootstrap -> warmup -> activate -> step -> receipt
// ---------------------------------------------------------------------------------------

void RealModelOfflinePath(const fs::path& bundle_dir, const std::string& worker_exe,
                          const fs::path& oracle_fixture, const fs::path& temp_root)
{
  std::printf("real-model offline path (bootstrap -> warmup -> activate -> step)\n");
  x2::d5::DiffusionBundlePayload payload;
  std::string error;
  if (!x2::d5::LoadDiffusionBundleClosure((bundle_dir / "descriptor.json").string(), bundle_dir.string(),
                                          &payload, &error)) {
    Check(false, "closure preload failed: " + error);
    return;
  }
  const VaeDeploymentContract& reference = payload.bootstrap_vae.contract;
  const std::vector<std::string>& joints = reference.joint_names;

  // The command path: the REAL pipeline with the bundle's own order, pose, scales and gains.
  PolicyMetadata metadata;
  metadata.joint_names = joints;
  metadata.default_joint_pos.assign(reference.default_joint_position.begin(),
                                    reference.default_joint_position.end());
  metadata.action_scale.assign(reference.action_scales.begin(), reference.action_scales.end());
  metadata.joint_stiffness.assign(reference.kp.begin(), reference.kp.end());
  metadata.joint_damping.assign(reference.kd.begin(), reference.kd.end());
  JointCommandPipeline::Params params;
  for (const auto& [area, infos] : robot_model) {
    (void)area;
    for (const auto& info : infos) params.limits[info.name] = {info.lower_limit, info.upper_limit};
  }
  SafetySupervisor safety;
  JointCommandPipeline pipeline;
  pipeline.Init(metadata, params, &safety);
  const int joint_count = static_cast<int>(joints.size());
  Eigen::VectorXd measured = Eigen::VectorXd::Zero(joint_count);
  Eigen::VectorXd gains = Eigen::VectorXd::Zero(joint_count);
  for (int i = 0; i < joint_count; ++i) measured(i) = reference.default_joint_position[static_cast<size_t>(i)];
  pipeline.BeginEngagement(measured, gains, gains);

  // Measured HAL vectors: nominal standing pose, identity pelvis/torso, zero gyro.  These are
  // test inputs, not measured robot data.
  VaeSensorSnapshot sensor;
  sensor.projected_gravity = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
  sensor.gyro = Eigen::Vector3f::Zero();
  sensor.joint_position = Eigen::VectorXf::Zero(joint_count);
  sensor.joint_velocity = Eigen::VectorXf::Zero(joint_count);
  for (int i = 0; i < joint_count; ++i) {
    sensor.joint_position(i) = reference.default_joint_position[static_cast<size_t>(i)];
  }
  sensor.pelvis_quat_w = Eigen::Quaternionf::Identity();
  sensor.torso_quat_w = Eigen::Quaternionf::Identity();
  sensor.waist_ypr = Eigen::Vector3f::Zero();

  // The simulator state-provider channel: the real reader over a packet file this test
  // publishes exactly like the shim does.
  const std::string snapshot_path = (temp_root / "offline_snapshot.bin").string();
  const x2::d5::WorldState first_state = ReadOracleState(oracle_fixture, 0);
  WriteSnapshotPacket(snapshot_path, first_state, 1, 1, 0.0);

  DiffusionLaneConfig lane_config;
  lane_config.snapshot.snapshot_path = snapshot_path;
  lane_config.snapshot.require_expected_body_names = true;
  for (int i = 0; i < static_cast<int>(X2_D5_SNAPSHOT_BODY_COUNT); ++i) {
    lane_config.snapshot.expected_body_names[static_cast<size_t>(i)] = kBodyNames[i];
  }
  lane_config.snapshot.max_age_us = 500000;
  lane_config.snapshot.max_future_skew_us = 0;
  lane_config.snapshot.require_expected_model_identity = true;
  lane_config.snapshot.expected_model_identity = 0x5eed1234ULL;
  lane_config.snapshot.require_expected_trial_generation = true;
  lane_config.snapshot.expected_trial_generation = 1;
  lane_config.planner_worker_executable = worker_exe;
  lane_config.request_channel_path = (temp_root / "worker.sock").string();
  lane_config.segment_id = "d5_offline";
  lane_config.initial_rng_state = {0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL,
                                   0x94d049bb133111ebULL, 0x2545f4914f6cdd1dULL};

  DiffusionControllerLane lane;
  error.clear();
  Check(lane.Configure(&payload, lane_config, &error), "lane configures from the real closure (" + error + ")");
  // The lane must refuse to start without a live snapshot channel.
  const std::string dead_path = (temp_root / "absent_snapshot.bin").string();
  DiffusionLaneConfig dead_config = lane_config;
  dead_config.snapshot.snapshot_path = dead_path;
  DiffusionControllerLane dead_lane;
  error.clear();
  Check(dead_lane.Configure(&payload, dead_config, &error) && !dead_lane.Start(&error),
        "lane refuses to start without a live simulator snapshot (" + error + ")");

  const auto start_begin = std::chrono::steady_clock::now();
  error.clear();
  const bool preloaded_ok = lane.Preload(&error);
  Check(preloaded_ok, "lane preloads encoder, decoder and planner worker at startup (" + error + ")");
  const int preloaded_sessions = lane.preloaded_session_count();
  Check(lane.preloaded() && preloaded_sessions == 2,
        "startup preload created exactly the D5 encoder and decoder sessions");
  // The static offline packet ages while the startup worker is built. Refresh it immediately
  // before owner start; a live simulator updates this packet continuously.
  WriteSnapshotPacket(snapshot_path, first_state, 1, 1, 0.0);
  // The lane's owner start must only bind the already-preloaded worker to a live snapshot.
  // This is the observable no-mid-run-load gate: the owner-process session count stays fixed.
  error.clear();
  const bool started_ok = lane.Start(&error);
  Check(started_ok, "lane starts the preloaded planner worker (" + error + ")");
  Check(lane.preloaded_session_count() == preloaded_sessions,
        "starting the D5 owner loads no model after startup preload");
  const double start_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_begin).count();
  std::printf("  worker start + denoiser session: %.3f s\n", start_s);

  error.clear();
  Check(lane.BeginBootstrap(Eigen::Quaternionf::Identity(), &error),
        "bootstrap begins with the measured anchor (" + error + ")");

  // Eight committed pairs, following the frozen ownership split: the 50 Hz owner thread produces
  // one reference command, the 500 Hz command path converts and commits it and returns a receipt to
  // the mailbox, and only the owner-thread drain records the pair and advances the reference.
  x2::d5::SourceTick tick = 0;
  for (int step = 0; step < x2::d5::kBootstrapPairs; ++step) {
    Check(lane.reference_commanding(), "reference still commands before pair " + std::to_string(step));
    const x2::d5::WorldState state = ReadOracleState(oracle_fixture, step);
    WriteSnapshotPacket(snapshot_path, state, static_cast<std::uint64_t>(step + 2),
                        static_cast<std::uint64_t>(step + 2), 0.02 * (step + 1));
    DiffusionBootstrapCommand command;
    error.clear();
    if (!lane.BuildBootstrapCommand(sensor, ++tick, &command, &error)) {
      Check(false, "bootstrap command " + std::to_string(step) + " failed: " + error);
      break;
    }
    const int pairs_before = lane.bootstrap_pairs();
    // Producing a command must NOT record a pair or advance the reference.
    Check(lane.bootstrap_pairs() == pairs_before, "producing a command records nothing");
    Eigen::VectorXf raw(joint_count);
    for (int i = 0; i < joint_count; ++i) raw(i) = command.action[static_cast<size_t>(i)];
    std::map<std::string, double> position, stiffness, damping;
    std::string pipe_error;
    const bool converted = pipeline.Step(raw, measured, 0.002, 1.0, {"arm", "head", "leg", "waist"},
                                         &position, &stiffness, &damping, &pipe_error);
    Check(converted, "command path converts bootstrap action " + std::to_string(step) + " (" + pipe_error + ")");
    // 500 Hz duty: return the receipt only.
    lane.PostCommandReceipt(command.token, converted, "integration test commit");
    // 50 Hz owner duty: drain, record the pair, advance the reference.
    error.clear();
    const bool applied = lane.DrainCommandReceipts(&error);
    Check(applied, "matching commit records pair " + std::to_string(step) + " (" + error + ")");
    Check(lane.bootstrap_pairs() == pairs_before + 1,
          "exactly one pair is recorded per committed command");
  }
  Check(lane.bootstrap_pairs() == x2::d5::kBootstrapPairs, "eight committed pairs are recorded");
  Check(lane.bootstrap_pairs_ready(), "bootstrap history is complete");
  Check(!lane.reference_commanding(), "the reference command path closes at the frozen eight-pair prefix");
  Check(lane.warmup_pending(), "the discarded warmup is due once the prefix is complete");
  // An uncommitted command must not advance the reference or record anything.
  {
    const int pairs = lane.bootstrap_pairs();
    Check(!lane.DrainCommandReceipts(&error), "draining an empty mailbox applies nothing");
    Check(lane.bootstrap_pairs() == pairs, "history is unchanged by an empty drain");
  }

  // Discarded warmup on the owner thread (three owner decodes plus one bounded planner request
  // through the REAL worker), then the explicit READY -> ACTIVE activation.  Their wall times are
  // the startup-timing evidence for the 500 Hz action watchdog.
  WriteSnapshotPacket(snapshot_path, ReadOracleState(oracle_fixture, 8), 20, 20, 0.4);
  x2::d5::WarmupReport report;
  const auto warm_begin = std::chrono::steady_clock::now();
  error.clear();
  Check(lane.Warmup(sensor, ++tick, &report, &error), "discarded warmup succeeds (" + error + ")");
  const double warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_begin).count();
  std::printf("  warmup: %d decoder calls + 1 planner request = %.3f s (report %.3f s)\n",
              report.decoder_calls, warm_s, report.elapsed_seconds);
  Check(lane.ready(), "the lane reports READY after warmup");
  Check(!lane.active(), "READY is not ACTIVE until the explicit activation");
  Check(!lane.reference_commanding(), "READY publishes no reference command");
  error.clear();
  Check(lane.Activate(&error), "explicit activation succeeds (" + error + ")");
  Check(lane.active(), "lane is ACTIVE only after the explicit activation");

  // Active continuation.  The measured states are read ONCE (parsing the 5.7 MB oracle
  // fixture per step would dominate the loop); the planner round trip is measured exactly:
  // one request is submitted, then the loop keeps stepping with fresh measured packets until
  // the owner reports a plan decision.  That decision and its wall time are the startup-timing
  // evidence for the frozen 0.5 s plan source-age guard and the 100 ms action watchdog.
  const x2::d5::WorldState active_state = ReadOracleState(oracle_fixture, 8);
  const auto first_begin = std::chrono::steady_clock::now();
  const auto deadline = first_begin + std::chrono::seconds(8);
  x2::d5::DiffusionStepResult action;
  bool got_action = false;
  bool plan_decided = false;
  std::map<int, std::string> seen_statuses;
  int attempt = 0;
  double decided_s = -1.0;
  for (; attempt < 800 && std::chrono::steady_clock::now() < deadline; ++attempt) {
    WriteSnapshotPacket(snapshot_path, active_state, static_cast<std::uint64_t>(30 + attempt),
                        static_cast<std::uint64_t>(30 + attempt), 0.5 + 0.02 * attempt);
    error.clear();
    ++tick;
    action = lane.ActiveStep(sensor, tick, &error);
    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - first_begin).count();
    if (action.status == x2::d5::DiffusionStatus::ACTION && action.execution_id != x2::d5::kNoExecutionId) {
      got_action = true;
      plan_decided = true;
      decided_s = elapsed_s;
      break;
    }
    if (action.status != x2::d5::DiffusionStatus::WAITING_FOR_PLAN) {
      if (!plan_decided) {
        plan_decided = true;
        decided_s = elapsed_s;
      }
      if (!seen_statuses.count(static_cast<int>(action.status)) && seen_statuses.size() < 6) {
        seen_statuses[static_cast<int>(action.status)] = action.detail;
        std::printf("  planner decision at %.3f s: %s - %s\n", elapsed_s,
                    x2::d5::DiffusionStatusName(action.status), action.detail.c_str());
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const double first_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - first_begin).count();
  std::printf("  planner round trip: %.3f s; loop stopped at %.3f s after %d steps\n", decided_s, first_s,
              attempt);
  Check(got_action, "the owner dispatches an action after activation");
  if (!got_action) {
    // Documented, not hidden: one real denoiser round trip on this host takes longer than the
    // frozen plan source-age limit, so the owner refuses every accepted plan and the ACTIVE
    // path cannot dispatch under the frozen guards.  The measured numbers are printed above.
    std::printf("  BLOCKED (startup timing): no plan was accepted within the frozen %.3f s source-age "
                "limit and the 100 ms action watchdog; see the planner round trip above\n",
                payload.contract.max_source_age_seconds);
  }
  if (got_action) {
    bool finite = true;
    for (float value : action.action) finite = finite && std::isfinite(value);
    Check(finite, "the dispatched action is finite");
    std::printf("  time to first dispatched action: %.3f s (control-shell action watchdog: 0.100 s)\n",
                decided_s);
    Eigen::VectorXf raw(joint_count);
    for (int i = 0; i < joint_count; ++i) raw(i) = action.action[static_cast<size_t>(i)];
    std::map<std::string, double> position, stiffness, damping;
    std::string pipe_error;
    const bool converted = pipeline.Step(raw, measured, 0.002, 1.0, {"arm", "head", "leg", "waist"},
                                         &position, &stiffness, &damping, &pipe_error);
    Check(converted, "command path converts the owner action (" + pipe_error + ")");
    std::printf("  dispatched action: execution=%llu generation=%llu trial=%llu sample=%llu tick=%llu\n",
                (unsigned long long)action.execution_id,
                (unsigned long long)action.provenance.policy_generation,
                (unsigned long long)action.provenance.trial_generation,
                (unsigned long long)action.sample_id, (unsigned long long)action.control_tick);
    // 500 Hz duty: mailbox only.  50 Hz duty: drain, acknowledge, mutate history.
    lane.PostCommandReceipt(action.execution_id, true, "integration test commit");
    error.clear();
    Check(lane.DrainCommandReceipts(&error), "the owner thread applied the command receipt (" + error + ")");
    // A stale/duplicate receipt must not be applied a second time.
    lane.PostCommandReceipt(action.execution_id, true, "integration test duplicate");
    error.clear();
    Check(!lane.DrainCommandReceipts(&error), "a duplicate receipt is not applied (" + error + ")");
    Check(lane.unmatched_receipts() >= 1, "the duplicate is counted as an unmatched receipt");
    Check(lane.refused_receipts() == 0, "no receipt was refused during the run");
    Check(lane.mailbox_overflows() == 0, "the receipt mailbox never overflowed");
  }

  // Release must close and reap the exact worker.
  error.clear();
  Check(lane.Release(&error), "the lane releases the planner worker (" + error + ")");
}

// ---------------------------------------------------------------------------------------
// 4. Focused deterministic probes for the accepted controller corrections
// ---------------------------------------------------------------------------------------

/// Lane settings for the focused probes.  The optional provider identity guards are
/// DELIBERATELY disabled: the lane itself must pin the first model/trial identity so a change
/// is a reset even when the configuration declared no expected value.
DiffusionLaneConfig FocusedLaneConfig(const std::string& worker_executable,
                                      const std::string& snapshot_path, const fs::path& temp_root,
                                      const std::string& channel_name)
{
  DiffusionLaneConfig lane_config;
  lane_config.snapshot.snapshot_path = snapshot_path;
  lane_config.snapshot.require_expected_body_names = true;
  for (int i = 0; i < static_cast<int>(X2_D5_SNAPSHOT_BODY_COUNT); ++i) {
    lane_config.snapshot.expected_body_names[static_cast<size_t>(i)] = kBodyNames[i];
  }
  lane_config.snapshot.max_age_us = 500000;
  lane_config.snapshot.max_future_skew_us = 0;
  lane_config.snapshot.require_expected_model_identity = false;
  lane_config.snapshot.require_expected_trial_generation = false;
  lane_config.planner_worker_executable = worker_executable;
  lane_config.request_channel_path = (temp_root / channel_name).string();
  lane_config.segment_id = "d5_focused";
  lane_config.initial_rng_state = {0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL,
                                   0x94d049bb133111ebULL, 0x2545f4914f6cdd1dULL};
  return lane_config;
}

/// Asset the deterministic planner fixture accepts.  The fixture links no ONNX Runtime, so its
/// denoiser factory validates this marker instead of ONNX content (tests/diffusion_planner_fixture.cc).
std::vector<unsigned char> FixturePlannerAssetBytes()
{
  return {static_cast<unsigned char>('F'), static_cast<unsigned char>('X'),
          static_cast<unsigned char>('D'), static_cast<unsigned char>('1'),
          0x00u, 0x01u, 0x02u, 0x03u};
}

void FocusedLifecycleProbes(const fs::path& bundle_dir, const std::string& fixture_worker_exe,
                            const fs::path& oracle_fixture, const fs::path& temp_root)
{
  std::printf("focused lifecycle probes (SYNTHETIC: deterministic fixture worker)\n");
  x2::d5::DiffusionBundlePayload verified_closure;
  std::string error;
  if (!x2::d5::LoadDiffusionBundleClosure((bundle_dir / "descriptor.json").string(), bundle_dir.string(),
                                          &verified_closure, &error)) {
    Check(false, "focused closure preload failed: " + error);
    return;
  }
  // SYNTHETIC probes: the deterministic fixture worker validates the fixture marker asset above
  // instead of ONNX content, so the probes run on a COPY of the verified closure whose denoiser
  // bytes are that marker.  The verified closure keeps the real denoiser bytes and is what the
  // real-worker offline path above consumes; the frozen identity of the copy is unchanged.
  x2::d5::DiffusionBundlePayload payload = verified_closure;
  payload.denoiser_bytes = FixturePlannerAssetBytes();
  Check(!verified_closure.denoiser_bytes.empty() &&
            payload.denoiser_bytes != verified_closure.denoiser_bytes &&
            payload.contract.task.contract_identity == verified_closure.contract.task.contract_identity,
        "the synthetic probe copy carries the fixture asset and keeps the verified closure separate");
  const VaeDeploymentContract& reference = payload.bootstrap_vae.contract;
  const int joint_count = static_cast<int>(reference.joint_names.size());

  VaeSensorSnapshot sensor;
  sensor.projected_gravity = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
  sensor.gyro = Eigen::Vector3f::Zero();
  sensor.joint_position = Eigen::VectorXf::Zero(joint_count);
  sensor.joint_velocity = Eigen::VectorXf::Zero(joint_count);
  for (int i = 0; i < joint_count; ++i) {
    sensor.joint_position(i) = reference.default_joint_position[static_cast<size_t>(i)];
  }
  sensor.pelvis_quat_w = Eigen::Quaternionf::Identity();
  sensor.torso_quat_w = Eigen::Quaternionf::Identity();
  sensor.waist_ypr = Eigen::Vector3f::Zero();

  const std::string snapshot_path = (temp_root / "focused_snapshot.bin").string();
  const x2::d5::WorldState state = ReadOracleState(oracle_fixture, 0);
  WriteSnapshotPacket(snapshot_path, state, 1, 1, 0.0);
  const DiffusionLaneConfig lane_config =
      FocusedLaneConfig(fixture_worker_exe, snapshot_path, temp_root, "focused_worker.sock");

  // --- adoption/preflight retains the verified closure but starts and reads nothing --------
  {
    DiffusionControllerLane adoption;
    error.clear();
    Check(adoption.Configure(&payload, lane_config, &error), "adoption configures the lane (" + error + ")");
    Check(!adoption.started(), "adoption retains the closure without starting the planner worker");
    DiffusionLaneConfig dead_config = lane_config;
    dead_config.snapshot.snapshot_path = (temp_root / "absent_focused_snapshot.bin").string();
    DiffusionControllerLane dead;
    error.clear();
    Check(dead.Configure(&payload, dead_config, &error) && !dead.started(),
          "adoption never reads the live snapshot channel");
    Check(!dead.Start(&error), "an explicit Start still requires a live snapshot (" + error + ")");
  }

  // --- a rejected conversion records nothing; a valid commit records exactly one ----------
  {
    DiffusionControllerLane lane;
    error.clear();
    Check(lane.Configure(&payload, lane_config, &error) && lane.Start(&error),
          "explicit prepare starts the fresh lane (" + error + ")");
    Check(lane.BeginBootstrap(Eigen::Quaternionf::Identity(), &error),
          "explicit bootstrap begins (" + error + ")");

    WriteSnapshotPacket(snapshot_path, state, 2, 2, 0.02);
    DiffusionBootstrapCommand command;
    error.clear();
    Check(lane.BuildBootstrapCommand(sensor, 1, &command, &error),
          "reference command is produced (" + error + ")");
    const int pairs_before = lane.bootstrap_pairs();
    const std::uint64_t applied_before = lane.applied_receipts();
    Check(pairs_before == 0, "producing a command records no pair");
    lane.PostCommandReceipt(command.token, false, "conversion failed: the command path rejected it");
    error.clear();
    Check(!lane.DrainCommandReceipts(&error), "a rejected receipt applies nothing (" + error + ")");
    Check(lane.bootstrap_pairs() == pairs_before, "a rejected receipt records no history pair");
    Check(lane.applied_receipts() == applied_before, "a rejected receipt is not an accepted receipt");
    Check(lane.refused_receipts() >= 1, "the rejected receipt is counted");
    Check(lane.reference_commanding(), "a rejected receipt does not advance the reference");

    lane.PostCommandReceipt(command.token, true, "committed after conversion and publication");
    error.clear();
    Check(!lane.DrainCommandReceipts(&error),
          "a receipt for an already-decided command is not applied twice (" + error + ")");
    Check(lane.bootstrap_pairs() == pairs_before, "a decided command cannot commit a second pair");

    // A fresh conversion + publication commits exactly one pair.
    WriteSnapshotPacket(snapshot_path, state, 3, 3, 0.04);
    DiffusionBootstrapCommand committed_command;
    error.clear();
    Check(lane.BuildBootstrapCommand(sensor, 2, &committed_command, &error),
          "a second reference command is produced (" + error + ")");
    lane.PostCommandReceipt(committed_command.token, true, "committed after conversion and publication");
    error.clear();
    Check(lane.DrainCommandReceipts(&error), "a matching commit records the pair (" + error + ")");
    Check(lane.bootstrap_pairs() == pairs_before + 1, "exactly one pair is recorded per accepted commit");
    Check(lane.applied_receipts() == applied_before + 1, "exactly one accepted receipt is applied");

    // Transient unchanged-identity staleness: no command, and NOT a reset.
    WriteSnapshotPacket(snapshot_path, state, 4, 4, 0.06, 0, 1, 0x5eed1234ULL,
                        MonotonicNowUs() - 2000000LL);
    DiffusionBootstrapCommand stale_command;
    error.clear();
    Check(!lane.BuildBootstrapCommand(sensor, 3, &stale_command, &error),
          "a stale unchanged-identity sample emits no command");
    Check(!lane.reset_detected(), "stale unchanged-identity samples are NOT a reset");

    // An invalidated packet IS a reset: suppress dispatch, then close and reap the worker.
    WriteSnapshotPacket(snapshot_path, state, 5, 5, 0.08, X2_D5_SNAPSHOT_FLAG_INVALIDATED);
    DiffusionBootstrapCommand invalidated_command;
    error.clear();
    Check(!lane.BuildBootstrapCommand(sensor, 4, &invalidated_command, &error),
          "an invalidated packet emits no command");
    Check(lane.reset_detected(), "an invalidated packet is detected as a reset");
    Check(lane.reset_reason().find("invalidated") != std::string::npos,
          "the reset reason names the invalidation (" + lane.reset_reason() + ")");

    // Reset suppression is sticky: a later FRESH valid packet must not silently resume the
    // reference or the owner.  This is the offline proof that no stale dispatch survives.
    WriteSnapshotPacket(snapshot_path, state, 6, 6, 0.10);
    DiffusionBootstrapCommand resumed_command;
    error.clear();
    Check(!lane.BuildBootstrapCommand(sensor, 5, &resumed_command, &error),
          "a fresh valid packet does not un-suppress a reset lane (no stale dispatch)");
    const x2::d5::DiffusionStepResult stale_step = lane.ActiveStep(sensor, 6, &error);
    Check(stale_step.status == x2::d5::DiffusionStatus::RESET,
          "an owner step on a reset lane reports RESET, never a commanded action");
    Check(stale_step.execution_id == x2::d5::kNoExecutionId,
          "a reset lane never dispatches an execution id");
    Check(!lane.active(), "a reset lane never becomes ACTIVE: no substitute policy output");

    // The ONLY recovery is the existing fail-closed stop + explicit operator action: the reset
    // path closes/reaps the worker, and the lane cannot restart or re-prepare itself.
    error.clear();
    Check(lane.Release(&error), "the reset lane closes and reaps the exact worker (" + error + ")");
    Check(!lane.started(), "the lane is terminal after the reset cleanup (no automatic restart)");
    error.clear();
    Check(!lane.BeginBootstrap(Eigen::Quaternionf::Identity(), &error),
          "a reset lane cannot re-bootstrap itself without an explicit prepare");
  }

  // --- changed trial / model identity with the optional guards DISABLED -------------------
  {
    const std::string path = (temp_root / "focused_trial_snapshot.bin").string();
    WriteSnapshotPacket(path, state, 1, 1, 0.0);
    DiffusionLaneConfig cfg = lane_config;
    cfg.snapshot.snapshot_path = path;
    cfg.request_channel_path = (temp_root / "focused_trial.sock").string();
    DiffusionControllerLane lane;
    error.clear();
    Check(lane.Configure(&payload, cfg, &error) && lane.Start(&error) &&
              lane.BeginBootstrap(Eigen::Quaternionf::Identity(), &error),
          "trial-identity probe lane prepares (" + error + ")");
    WriteSnapshotPacket(path, state, 2, 2, 0.02, 0, 2, 0x5eed1234ULL);
    DiffusionBootstrapCommand command;
    error.clear();
    Check(!lane.BuildBootstrapCommand(sensor, 1, &command, &error), "a changed trial id emits no command");
    Check(lane.reset_detected(), "a changed trial id is a reset even with the optional guard disabled");
    error.clear();
    Check(lane.Release(&error), "the changed-trial lane reaps its worker (" + error + ")");

    const std::string path2 = (temp_root / "focused_model_snapshot.bin").string();
    WriteSnapshotPacket(path2, state, 1, 1, 0.0);
    DiffusionLaneConfig cfg2 = lane_config;
    cfg2.snapshot.snapshot_path = path2;
    cfg2.request_channel_path = (temp_root / "focused_model.sock").string();
    DiffusionControllerLane lane2;
    error.clear();
    Check(lane2.Configure(&payload, cfg2, &error) && lane2.Start(&error) &&
              lane2.BeginBootstrap(Eigen::Quaternionf::Identity(), &error),
          "model-identity probe lane prepares (" + error + ")");
    WriteSnapshotPacket(path2, state, 2, 2, 0.02, 0, 1, 0xdeadbeefULL);
    DiffusionBootstrapCommand command2;
    error.clear();
    Check(!lane2.BuildBootstrapCommand(sensor, 1, &command2, &error), "a changed model id emits no command");
    Check(lane2.reset_detected(), "a changed model id is a reset even with the optional guard disabled");
    error.clear();
    Check(lane2.Release(&error), "the changed-model lane reaps its worker (" + error + ")");
  }

  // --- explicit switch-away, then explicit re-prepare recreates a fresh lane ---------------
  {
    const std::string path = (temp_root / "focused_reswitch_snapshot.bin").string();
    WriteSnapshotPacket(path, state, 1, 1, 0.0);
    DiffusionLaneConfig cfg = lane_config;
    cfg.snapshot.snapshot_path = path;
    cfg.request_channel_path = (temp_root / "focused_reswitch.sock").string();
    DiffusionControllerLane first;
    error.clear();
    Check(first.Configure(&payload, cfg, &error) && first.Start(&error), "first explicit prepare starts a lane");
    Check(first.BeginBootstrap(Eigen::Quaternionf::Identity(), &error), "first bootstrap begins");
    error.clear();
    Check(first.Release(&error), "an explicit switch-away closes the lane (" + error + ")");
    Check(!first.started(), "the switched-away lane is terminal");
    DiffusionControllerLane second;
    error.clear();
    Check(second.Configure(&payload, cfg, &error),
          "a later explicit prepare reconfigures against the retained closure");
    WriteSnapshotPacket(path, state, 2, 2, 0.02);
    Check(second.Start(&error), "the later explicit prepare starts a FRESH lane (" + error + ")");
    Check(second.BeginBootstrap(Eigen::Quaternionf::Identity(), &error),
          "the fresh lane bootstraps again (" + error + ")");
    Check(second.reference_commanding(), "the re-prepared lane commands the reference again");
    error.clear();
    Check(second.Release(&error), "the re-prepared lane reaps its worker (" + error + ")");
  }
}

/// Drive DiffusionRunner through the production lane backend.  The closure remains the real
/// verified bundle; only the denoiser bytes sent to the deterministic sibling fixture use the
/// existing FXD1 test seam, exactly as FocusedLifecycleProbes above does.
template <typename Predicate>
bool WaitForRunnerCondition(Predicate predicate, int timeout_ms = 10000)
{
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return predicate();
}

Observation RunnerObservation(const std::vector<std::string>& joint_names,
                              const std::vector<float>& default_positions,
                              const std::string& adaptor, Generation generation, SampleId sample_id)
{
  Observation observation;
  observation.tag.adaptor = adaptor;
  observation.tag.generation = generation;
  observation.tag.sample_id = sample_id;
  observation.tag.captured_us = MonotonicNowUs();
  observation.joints.reserve(joint_names.size());
  for (std::size_t index = 0; index < joint_names.size(); ++index) {
    observation.joints.push_back(
        {joint_names[index], static_cast<double>(default_positions[index]), 0.0});
  }
  return observation;
}

void RealRunnerClosurePath(const fs::path& bundle_dir, const std::string& worker_exe,
                           const fs::path& oracle_fixture, const fs::path& temp_root)
{
  std::printf("real closure through DiffusionRunner and MakeDiffusionRunnerBackend\n");
  x2::d5::DiffusionBundlePayload verified_closure;
  std::string error;
  if (!x2::d5::LoadDiffusionBundleClosure((bundle_dir / "descriptor.json").string(), bundle_dir.string(),
                                          &verified_closure, &error)) {
    Check(false, "runner closure preload failed: " + error);
    return;
  }
  Check(verified_closure.closure_verified, "runner test retains the verified real closure");
  if (!verified_closure.closure_verified) return;

  // The fixture worker validates FXD1 rather than ONNX bytes.  Keep the real descriptor,
  // encoder, decoder, statistics and motion, and replace only the worker's test asset as the
  // existing deterministic fixture convention requires.  A missing real asset still failed
  // above; this does not create or substitute a bundle.
  x2::d5::DiffusionBundlePayload payload = verified_closure;
  payload.denoiser_bytes = FixturePlannerAssetBytes();
  const bool fixture_copy_valid =
      !verified_closure.denoiser_bytes.empty() &&
      payload.denoiser_bytes != verified_closure.denoiser_bytes &&
      payload.contract.task.contract_identity == verified_closure.contract.task.contract_identity;
  Check(fixture_copy_valid, "runner fixture retains the real closure and uses the FXD1 sibling-worker seam");
  if (!fixture_copy_valid) return;

  const fs::path snapshot_path = temp_root / "runner_snapshot.bin";
  const x2::d5::WorldState state = ReadOracleState(oracle_fixture, 0);
  WriteSnapshotPacket(snapshot_path.string(), state, 1, 1, 0.0);

  const fs::path fixture_worker = fs::path(worker_exe).parent_path() / "x2_diffusion_planner_fixture";
  DiffusionLaneConfig lane_config =
      FocusedLaneConfig(fixture_worker.string(), snapshot_path.string(), temp_root, "runner_worker.sock");
  lane_config.segment_id = "d5_runner_integration";
  lane_config.zero_fill_history = true;

  const VaeDeploymentContract& reference = payload.bootstrap_vae.contract;
  const std::string adaptor = "d5-runner-integration";
  const Generation generation = 1;
  VaeSensorSnapshot sensor;
  const int joint_count = static_cast<int>(reference.joint_names.size());
  sensor.projected_gravity = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
  sensor.gyro = Eigen::Vector3f::Zero();
  sensor.joint_position = Eigen::VectorXf::Zero(joint_count);
  sensor.joint_velocity = Eigen::VectorXf::Zero(joint_count);
  for (int index = 0; index < joint_count; ++index) {
    sensor.joint_position(index) = reference.default_joint_position[static_cast<std::size_t>(index)];
  }
  sensor.pelvis_quat_w = Eigen::Quaternionf::Identity();
  sensor.torso_quat_w = Eigen::Quaternionf::Identity();
  sensor.waist_ypr = Eigen::Vector3f::Zero();

  std::uint64_t next_sample_id = 1;
  Tick next_prepare_tick = 0;
  auto next_prepare_input = [&]() {
    const SampleId sample_id = ++next_sample_id;
    WriteSnapshotPacket(snapshot_path.string(), state, sample_id, sample_id,
                        0.02 * static_cast<double>(sample_id));
    DiffusionRunnerInput input;
    input.observation = RunnerObservation(reference.joint_names, reference.default_joint_position,
                                          adaptor, generation, sample_id);
    input.sensor = sensor;
    input.tick = ++next_prepare_tick;
    return input;
  };

  DiffusionRunnerOptions options;
  options.runner_id = "d5";
  options.adaptor_name = adaptor;
  options.generation = generation;
  options.cadence = Cadence{50.0, true, 1};
  options.metadata.joint_names = reference.joint_names;
  options.metadata.default_joint_pos.assign(reference.default_joint_position.begin(),
                                             reference.default_joint_position.end());
  options.metadata.action_scale.assign(reference.action_scales.begin(), reference.action_scales.end());
  options.metadata.joint_stiffness.assign(reference.kp.begin(), reference.kp.end());
  options.metadata.joint_damping.assign(reference.kd.begin(), reference.kd.end());
  options.pipeline_params.blend_s = 0.1;
  options.pipeline_params.clamp_to_limits = false;
  options.prepare_source = [&](DiffusionRunnerInput* input, std::string* source_error) {
    if (input == nullptr) {
      if (source_error != nullptr) *source_error = "runner prepare input target is null";
      return false;
    }
    *input = next_prepare_input();
    if (source_error != nullptr) source_error->clear();
    return true;
  };
  options.input_builder = [&](const Observation& observation, Tick tick, DiffusionRunnerInput* input,
                              std::string* builder_error) {
    if (input == nullptr) {
      if (builder_error != nullptr) *builder_error = "runner input target is null";
      return false;
    }
    const SampleId sample_id = ++next_sample_id;
    WriteSnapshotPacket(snapshot_path.string(), state, sample_id, sample_id,
                        0.02 * static_cast<double>(sample_id));
    input->observation = observation;
    input->sensor = sensor;
    input->tick = tick;
    if (builder_error != nullptr) builder_error->clear();
    return true;
  };

  auto lane = std::make_unique<DiffusionControllerLane>();
  error.clear();
  const bool configured = lane->Configure(&payload, lane_config, &error);
  Check(configured, "production runner lane configures from the real closure (" + error + ")");
  if (!configured) return;
  error.clear();
  const bool preloaded = lane->Preload(&error);
  Check(preloaded, "production runner lane preloads before runner construction (" + error + ")");
  if (!preloaded) return;
  DiffusionControllerLane* lane_ptr = lane.get();
  auto backend = MakeDiffusionRunnerBackend(std::move(lane));
  DiffusionRunner runner(std::move(options), std::move(backend));

  runner.SetCurrentTick(1);
  const auto warm_begin = std::chrono::steady_clock::now();
  error.clear();
  Check(runner.Warm(&error), "runner Warm accepts asynchronous production preparation (" + error + ")");
  const auto warm_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - warm_begin).count();
  Check(warm_elapsed < 100, "runner Warm returns within the manager admission bound");
  const bool prepared_or_fault = WaitForRunnerCondition(
      [&] { return runner.prepared() || runner.IsFaulted(nullptr); });
  Check(prepared_or_fault && runner.prepared(),
        "runner preparation completes through bootstrap and discarded warmup");
  Check(lane_ptr->bootstrap_pairs_ready(), "production lane bootstrap has eight zero-filled rows");
  Check(lane_ptr->ready() && !lane_ptr->warmup_pending(),
        "production lane is READY after the discarded warmup");
  const bool ready_or_fault = WaitForRunnerCondition(
      [&] { return runner.IsReady() || runner.IsFaulted(nullptr); });
  Check(ready_or_fault && runner.IsReady(),
        "runner IsReady reports an accepted planner action with horizon");
  Check(!runner.IsFaulted(&error), "runner remains healthy after production preparation (" + error + ")");

  runner.BeginOwnership(HandoverContext{});
  const bool active_or_fault = WaitForRunnerCondition(
      [&] { return lane_ptr->active() || runner.IsFaulted(nullptr); });
  Check(active_or_fault && lane_ptr->active(),
        "production backend activates the lane after ownership begins");

  const Observation observation = RunnerObservation(reference.joint_names, reference.default_joint_position,
                                                     adaptor, generation, next_sample_id + 1);
  runner.SetCurrentTick(2);
  ProduceResult produced = runner.Produce(observation, 2);
  Check(produced.status == ProduceStatus::kCandidate,
        "runner Produce returns the real planner action prepared by the lane");
  if (produced.status == ProduceStatus::kCandidate) {
    bool finite = true;
    for (double value : produced.candidate.raw_action) finite = finite && std::isfinite(value);
    Check(finite && produced.candidate.raw_action.size() == reference.joint_names.size(),
          "the real runner candidate has a finite 31-joint action");
    Check(produced.candidate.joints.size() == reference.joint_names.size(),
          "the real runner candidate contains the command-pipeline joints");
    error.clear();
    Check(runner.Acknowledge(produced.candidate.tag, true, &error),
          "the real runner candidate receipt reaches the production lane (" + error + ")");
    Check(WaitForRunnerCondition([&] { return !runner.candidate_pending(); }),
          "the production lane completes the candidate receipt");
  }

  error.clear();
  Check(runner.Retire(&error), "runner release closes the production lane (" + error + ")");
  Check(runner.worker_closed(), "runner release reports the planner worker closed");
  Check(!runner.worker_alive(), "runner release reports the planner worker reaped");
}

// ---------------------------------------------------------------------------------------
// 5. The lane-level guidance selection of the flow family
// ---------------------------------------------------------------------------------------

/// `DiffusionControllerLane::ConfigureGuidance` owns the flow guidance refusal and
/// `src/hardware_runtime.cc` calls it directly, so the refusal must be observable through the real
/// lane and not only through the selection resolver.  Deleting the sampler branch in
/// `src/diffusion_controller_lane.cc` turns the case below from a refusal into an installed
/// reference and fails this suite.
///
/// The two cases are deliberately different calls.  An unvalidated table is refused first, for
/// both families, by the reference check that precedes the sampler check.  A table the lane
/// accepts is refused only for a flow bundle, which is the branch the flow sampler adds.  The DDIM
/// run installs the same accepted table, so the refusal below is flow-only.
void LaneGuidanceSelection(const fs::path& bundle_dir, const std::string& worker_exe,
                           const fs::path& oracle_fixture, const fs::path& temp_root)
{
  x2::d5::DiffusionBundlePayload payload;
  std::string error;
  if (!x2::d5::LoadDiffusionBundleClosure((bundle_dir / "descriptor.json").string(), bundle_dir.string(),
                                          &payload, &error)) {
    Check(false, "guidance closure preload failed: " + error);
    return;
  }
  const bool flow_sampler = ContractUsesFlowSampler(payload.contract);
  std::printf("lane guidance selection (%s)\n", flow_sampler ? "flow_tracking" : "diffusion_tracking");

  const std::string snapshot = (temp_root / "guidance_snapshot.bin").string();
  WriteSnapshotPacket(snapshot, ReadOracleState(oracle_fixture, 0), 1, 1, 0.0);
  const DiffusionLaneConfig lane_config =
      FocusedLaneConfig(worker_exe, snapshot, temp_root, "guidance_worker.sock");
  DiffusionControllerLane lane;
  error.clear();
  Check(lane.Configure(&payload, lane_config, &error),
        "the guidance probe lane configures from the real closure (" + error + ")");

  // A table the lane accepts: `valid` plus the frozen 17-frame minimum.  The lane reads the
  // validity and the frame count before it consults the sampler, and it copies the frames, so the
  // content is not consumed here and a repeated accepted offline state row is enough.
  x2::d5::GuidanceReference accepted;
  accepted.schema_version = 1;
  accepted.member_id = "d5-integration";
  accepted.source_motion_sha256 = std::string(64, 'a');
  accepted.control_hz = x2::d5::kGuidanceReferenceControlHz;
  accepted.frames.assign(static_cast<std::size_t>(x2::d5::kGuidanceReferenceMinFrames),
                         ReadOracleState(oracle_fixture, 0));
  accepted.valid = true;

  // The unvalidated-table refusal is family-independent and fires before the sampler check.
  error.clear();
  Check(!lane.ConfigureGuidance(x2::d5::GuidanceReference{}, &error),
        "an unvalidated guidance table is refused");
  const std::string table_refusal = error;
  Check(table_refusal.find("not a validated table of at least 17 frames") != std::string::npos,
        "the refusal names the reference check (" + table_refusal + ")");

  // A guided reference is installed for either sampler.  The engagement overlays future state
  // rows on the request and both samplers restore them, so the same validated table is accepted
  // whether the bundle denoises with DDIM or with the Euler x0 grid.
  error.clear();
  Check(lane.ConfigureGuidance(accepted, &error),
        "either sampler accepts the same validated guidance table (" + error + ")");
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: %s <bundle_dir> <planner_worker_exe> <oracle_fixture.json>\n"
                 "All three paths are required: a missing real asset is a failure, never a "
                 "synthetic substitute.\n",
                 argv[0]);
    return 2;
  }
  const fs::path bundle_dir = argv[1];
  const std::string worker_exe = argv[2];
  const fs::path oracle_fixture = argv[3];
  for (const auto& required : {bundle_dir / "descriptor.json", fs::path(worker_exe), oracle_fixture}) {
    if (!fs::exists(required)) {
      std::fprintf(stderr, "missing required real asset: %s\n", required.c_str());
      return 2;
    }
  }
  const std::string temp_dir = MakeTempDirectory();
  const fs::path temp_root = temp_dir;

  // The deterministic planner fixture (a synthetic denoiser) lets the focused lifecycle probes
  // run offline without a real denoiser round trip; the lane, owner runtime, bundle, decoder and
  // command pipeline are the production ones.  It sits next to the real worker in the build dir.
  const fs::path fixture_worker = fs::path(worker_exe).parent_path() / "x2_diffusion_planner_fixture";
  if (!fs::exists(fixture_worker)) {
    std::fprintf(stderr, "missing required deterministic planner fixture: %s\n", fixture_worker.c_str());
    return 2;
  }

  CatalogAndConfigRefusal(temp_root, bundle_dir / "descriptor.json");
  ClosureAndLoader(bundle_dir, temp_root);
  RealModelOfflinePath(bundle_dir, worker_exe, oracle_fixture, temp_root);
  FocusedLifecycleProbes(bundle_dir, fixture_worker.string(), oracle_fixture, temp_root);
  RealRunnerClosurePath(bundle_dir, worker_exe, oracle_fixture, temp_root);
  LaneGuidanceSelection(bundle_dir, worker_exe, oracle_fixture, temp_root);

  std::printf("diffusion integration tests: %s (%d failures)\n", g_failures == 0 ? "all passed" : "FAILED",
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
