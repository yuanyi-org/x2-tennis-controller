#pragma once

#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "x2_rl_deploy_controller/diffusion_bundle.h"
#include "x2_rl_deploy_controller/hardware_config.h"
#include "x2_rl_deploy_controller/joint_pose_bundle.h"
#include "x2_rl_deploy_controller/observation_plan.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_adapter.h"
#include "x2_rl_deploy_controller/vae_tracking_adapter.h"

/// A session and its validated, immutable contract.  The model is read once into
/// `model_bytes`; ORT constructs the session from those exact bytes, so a validation/run
/// time-of-check/time-of-use replacement cannot select different weights.
struct LoadedPolicy
{
  ResolvedPolicySpec spec;
  PolicyMetadata metadata;
  ObservationPlan observation_plan;
  std::vector<unsigned char> model_bytes;
  std::unique_ptr<Ort::Session> session;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  std::string input_name;
  std::string time_step_name;
  std::string output_name;
  std::vector<std::string> body_names;
  std::string anchor_body_name;
  int anchor_body_index{-1};
  std::string anchor_orientation_source;  ///< "pelvis_imu", "pelvis_imu_plus_waist_fk", "torso_imu", or ""
  std::string base_ang_vel_source;        ///< "pelvis_imu" or "torso_imu" (the resolved IMU source)
  VaeBundlePayload vae;
  std::unique_ptr<Ort::Session> vae_encoder_session;
  std::unique_ptr<Ort::Session> vae_decoder_session;
  /// D5 simulation closure: descriptor, verified asset bytes, frozen statistics and the
  /// reused bootstrap VAE payload.  Loaded only for PolicyFamily::DIFFUSION_TRACKING.
  x2::d5::DiffusionBundlePayload diffusion;
  /// The same D5 closure for PolicyFamily::FLOW_TRACKING.  Each family owns its payload member
  /// so a flow bundle is never reported or adopted from the diffusion slot.
  x2::d5::DiffusionBundlePayload flow;
  /// The verified joint-pose closure for PolicyFamily::JOINT_POSE_TRACKING.  It owns its own
  /// descriptor, statistics, graph bytes and optional recorded reference; no D5 slot is reused.
  x2::joint_pose::JointPoseBundlePayload joint_pose;
  int vendor_end_frame{0};
  int vendor_warmup_frames{0};
};

/// Read/hash/load/validate one ONNX contract.  `environment` may be shared by all loaded
/// sessions in one process.  Tracking requests use the strict exported metadata profile;
/// vendor requests use their SDK YAML authority.  No ROS object is constructed here.
bool LoadResolvedPolicy(const ResolvedPolicySpec &spec, const HardwareConfig &config,
                        const std::shared_ptr<Ort::Env> &environment, LoadedPolicy *loaded,
                        std::string *error);

/// Construct a legacy standing spec and validate its velocity ONNX contract using the same
/// in-memory loader as a named runtime.  This is intentionally not a named tracking load.
bool LoadStandingPolicy(const HardwareConfig &config, const std::shared_ptr<Ort::Env> &environment,
                        LoadedPolicy *loaded, std::string *error);

/// Load the optional `standing_policy` export that the 'a' then '3' lane engages instead of
/// `policy`.  Same construction and CPU probe as `LoadStandingPolicy`, plus two refusals that
/// describe this lane: no ball term, and every joint commanded.
bool LoadStandingOverridePolicy(const HardwareConfig &config,
                               const std::shared_ptr<Ort::Env> &environment,
                               LoadedPolicy *loaded, std::string *error);

struct PreparedLaunch
{
  HardwareConfigLoad config_load;
  bool named_policy_mode{false};
  ResolvedPolicySpec selected_policy_spec;
  std::shared_ptr<Ort::Env> environment;
  std::unique_ptr<LoadedPolicy> standing;
  /// The optional 'a'+3 override declared by `standing_policy`; null when the config has none.
  std::unique_ptr<LoadedPolicy> standing_override;
  std::unique_ptr<LoadedPolicy> tracking;
  std::unique_ptr<LoadedPolicy> vendor;
  std::unique_ptr<LoadedPolicy> vae;
  /// The D5 simulation bundle when the selected policy is a diffusion_tracking bundle.
  std::unique_ptr<LoadedPolicy> diffusion;
  /// The D5 simulation bundle when the selected policy is a flow_tracking bundle.
  std::unique_ptr<LoadedPolicy> flow;
  /// The joint-pose bundle when the selected policy is a joint_pose_tracking bundle.
  std::unique_ptr<LoadedPolicy> joint_pose;
  bool command_ready{false};
  std::vector<std::string> command_reasons;
};

/// The single ROS-free preparation boundary used by check and runtime. It resolves every
/// selected policy, validates byte-backed sessions, and evaluates known command readiness.
bool PrepareControllerLaunch(const std::string &config_path, const std::string &tracking_policy,
                             const std::string &policy_dir, PreparedLaunch *prepared,
                             std::string *error);

/// Stable machine-readable record used by --check-config/--list-policies.  The returned
/// object is a complete JSON value with no ROS/DDS side effects.
int LoadedPolicyObservationWidth(const LoadedPolicy &loaded);
std::string LoadedPolicyJson(const LoadedPolicy &loaded);

/// Apply the same known offline command prerequisites used at runtime to already checked
/// policies. It adds native-profile coverage and robot joint mapping errors to `reasons`.
/// Two shapes accept the same policies: by value for check/test call sites that own the
/// LoadedPolicy vector, and by pointer for the shared PrepareControllerLaunch payload whose
/// policies are held in separate unique_ptr slots. Both delegate to one implementation.
bool ValidateLoadedPoliciesCommandReady(const HardwareConfig &config,
                                       const std::vector<LoadedPolicy> &loaded,
                                       std::vector<std::string> *reasons);
bool ValidateLoadedPoliciesCommandReady(const HardwareConfig &config,
                                       const std::vector<const LoadedPolicy *> &loaded,
                                       std::vector<std::string> *reasons);
