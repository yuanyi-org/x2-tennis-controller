// Fixtures and helpers for the hardware standing-release logic tests (plan section 11).
// No ROS, no robot: adapter, pipeline, safety, latch, config loader.
//
// The suite's cases live in three translation units by subject: hardware_logic_core_tests.cc
// (kinematics, metadata, adapters, pipeline), hardware_logic_safety_tests.cc (safety, latch,
// watchdog, sensor groups, the hand-over gate) and hardware_logic_config_tests.cc (config,
// catalog, CLI, recovery).  This header owns everything they share: the policy-metadata
// fixtures, the config and evidence-file helpers, the suite's CHECK_NEAR form, and the
// declarations of the sections that tests/hardware_logic_core_tests.cc's main() calls.
//
// Build: x2_hardware_logic_tests (see CMakeLists.txt).

#ifndef X2_RL_DEPLOY_CONTROLLER_TESTS_HARDWARE_LOGIC_FIXTURES_H
#define X2_RL_DEPLOY_CONTROLLER_TESTS_HARDWARE_LOGIC_FIXTURES_H

#include <algorithm>
#include <cmath>
#include <limits>

#include "x2_rl_deploy_controller/controller_cli.h"
#include "x2_rl_deploy_controller/evidence_log.h"
#include "x2_rl_deploy_controller/hardware_config.h"
#include "x2_rl_deploy_controller/joint_command_pipeline.h"
#include "x2_rl_deploy_controller/json_util.h"
#include "x2_rl_deploy_controller/native_profile.h"
#include "x2_rl_deploy_controller/observation_plan.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_adapter.h"
#include "x2_rl_deploy_controller/safety_supervisor.h"
#include "x2_rl_deploy_controller/runtime_policy_logic.h"
#include "x2_rl_deploy_controller/tracking_adapter.h"
#include "x2_rl_deploy_controller/vendor_tracking_adapter.h"
#include "x2_rl_deploy_controller/velocity_adapter.h"
#include "x2_rl_deploy_controller/x2_kinematics.h"
#include "x2_rl_deploy_controller/anchor_contract.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include "test_support.h"

// The suite's near-equality form: `!(|a - b| <= tol)`, reported as `|%f - %f| > %f`.
#define CHECK_NEAR(a, b, tol) X2_TEST_CHECK_NEAR_MAGNITUDE_6F(a, b, tol)

namespace
{
/// Comma count + 1: the evidence CSV has no quoted fields, so this is the column count.
inline size_t CountFields(const std::string &line)
{
  size_t n = 1;
  for (const char c : line) {
    if (c == ',') ++n;
  }
  return n;
}

/// samples_<run>.csv is named by the run stamp, which is not exposed; find it by prefix.
inline std::string FirstSamplesFile(const std::string &dir)
{
  DIR *d = ::opendir(dir.c_str());
  if (d == nullptr) return std::string();
  std::string found;
  while (struct dirent *e = ::readdir(d)) {
    const std::string name = e->d_name;
    if (name.rfind("samples_", 0) == 0 && name.size() > 4 && name.compare(name.size() - 4, 4, ".csv") == 0) {
      found = dir + "/" + name;
      break;
    }
  }
  ::closedir(d);
  return found;
}

/// manifest_<run>.json is named by the same run stamp; find it by prefix.
inline std::string FirstManifestFile(const std::string &dir)
{
  DIR *d = ::opendir(dir.c_str());
  if (d == nullptr) return std::string();
  std::string found;
  while (struct dirent *e = ::readdir(d)) {
    const std::string name = e->d_name;
    if (name.rfind("manifest_", 0) == 0 && name.size() > 5 && name.compare(name.size() - 5, 5, ".json") == 0) {
      found = dir + "/" + name;
      break;
    }
  }
  ::closedir(d);
  return found;
}

/// Column index of one header name (the evidence CSV has no quoted fields). -1 when absent.
inline int CsvColumn(const std::string &header, const std::string &name)
{
  size_t pos   = 0;
  int    index = 0;
  while (pos <= header.size()) {
    const size_t      comma = header.find(',', pos);
    const std::string key =
        header.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (key == name) return index;
    if (comma == std::string::npos) break;
    pos = comma + 1;
    ++index;
  }
  return -1;
}

inline std::string CsvField(const std::string &row, int column)
{
  if (column < 0) return std::string();
  size_t pos = 0;
  for (int i = 0; i < column; ++i) {
    const size_t comma = row.find(',', pos);
    if (comma == std::string::npos) return std::string();
    pos = comma + 1;
  }
  const size_t comma = row.find(',', pos);
  return row.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
}

inline PolicyMetadata TestMetadata(int n = 31)
{
  PolicyMetadata md;
  for (int i = 0; i < n; ++i) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "joint_%02d", i);
    md.joint_names.push_back(buf);
    md.default_joint_pos.push_back(0.1 * (i % 3));
    md.joint_stiffness.push_back(100.0);
    md.joint_damping.push_back(2.0);
    md.action_scale.push_back(0.25);
  }
  md.observation_names         = {"base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command"};
  md.observation_terms_scale   = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  md.command_names             = {"twist"};
  // The helper is also reused for the seven-term tracking fixtures below; velocity ignores
  // these declarations, while each tracking fixture replaces its term order explicitly.
  md.observation_terms_history_length.assign(7, 0);
  md.observation_terms_flatten_history_dim.assign(7, true);
  md.has_supported_observation_contract = true;
  md.observation_contract_profile = MetadataCompatibilityProfile::LEGACY_X2_OBSERVATION_V1;
  return md;
}

inline std::map<std::string, std::string> TestMetadataStrings()
{
  PolicyMetadata md = TestMetadata();
  std::map<std::string, std::string> raw;
  auto join = [](const std::vector<double> &v) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + std::to_string(v[i]);
    return out;
  };
  auto join_names = [](const std::vector<std::string> &v) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + v[i];
    return out;
  };
  raw["joint_names"]            = join_names(md.joint_names);
  raw["default_joint_pos"]      = join(md.default_joint_pos);
  raw["joint_stiffness"]        = join(md.joint_stiffness);
  raw["joint_damping"]          = join(md.joint_damping);
  raw["action_scale"]           = join(md.action_scale);
  raw["observation_names"]      = join_names(md.observation_names);
  raw["observation_terms_scale"] = join(md.observation_terms_scale);
  raw["command_names"]          = "twist";
  return raw;
}

inline std::string WriteTempConfig(const std::string &body)
{
  const std::string path = "/tmp/x2_hw_test_config.yaml";
  std::ofstream     f(path, std::ios::trunc);
  f << body;
  return path;
}
}  // namespace

// The sections, in the order main() calls them.
void TestX2TorsoKinematics();
void TestMetadataParsing();
void TestVelocityAdapter();
void TestVelocityBallObservation();
void TestPipeline();
void TestSafetyLatch();
void TestHardwareConfig();
void TestNativeProfile();
void TestTrackingAdapter();
void TestVendorTrackingAdapter();
void TestVendorMetadataLoader();
void TestNamedPolicyCatalog();
void TestSimRecoveryConfig();
/// The tennis ball's world weld is released independently of the harness band, so its config
/// block has its own contract: mode is one of three words, and a key must be a free printable
/// byte because a colliding byte would silently shadow a console command.
void TestSimBallReleaseConfig();
/// `command.twist` names the only writer of the operator velocity intent.  Absent must mean the
/// zero source, and a keyboard table must be validated by the source at load, so a bad speed or
/// hold window fails the launch instead of saturating at the first key press.
void TestTwistCommandConfig();
void TestShadowObservation();
void TestAnchorContractResolver();
void TestImuSourceResolver();
void TestContractDrivenMeasuredAnchor();
void TestAdapterRejectsTorsoImuGravity();
void TestExtractReferenceQuaternion();
void TestComputeMeasuredAnchorOrientation();
void TestUpdateReferenceValidation();
void TestBeginTrackingValidation();
void TestSharedValidatorInValidate();
void TestYawAlignmentQuaternionNormalization();
void TestPelvisBuildObservation();
void TestGuidanceReferenceMenu();
void TestHardwareStateHandoverGate();
void TestVelocityGuidanceConsole();

#endif  // X2_RL_DEPLOY_CONTROLLER_TESTS_HARDWARE_LOGIC_FIXTURES_H
