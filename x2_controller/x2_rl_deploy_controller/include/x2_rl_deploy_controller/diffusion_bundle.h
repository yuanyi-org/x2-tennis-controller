#pragma once

// P0 frozen declarations for the simulation-only D5 bundle closure.
//
// The bundle is a self-contained descriptor plus the exact bytes it declares.  The loader
// hashes the bytes it actually consumes, enforces canonical path containment and duplicate
// rejection, and refuses any descriptor that is not simulation_only.  Existing VAE v2/v3
// descriptor semantics are NOT redefined: the bootstrap encoder/decoder/motion/action contract
// is carried in a reused VaeBundlePayload, and the diffusion-specific fields live here.
//
// Descriptor field schema (compact JSON, readable with the existing json_util / yaml-cpp;
// no new dependency).  Required keys:
//   family: "diffusion_tracking" (schema_version 1) or "flow_tracking" (schema_version 2)
//   schema_version: 1 for the frozen DDIM family, 2 for the flow family
//   simulation_only: true
//   task: { contract_identity, vae_identity, projection_identity, model_identity,
//           source_revision_x2, source_revision_mjlab,
//           task_mode: "unguided_continuation" }        <- guided modes must be rejected
//   backend: { name: "cpu_ort", ort_version }
//   bootstrap_member: the unique member of the source VAE descriptor that supplies the action
//                   contract, the reference motion and the provenance hashes (for example
//                   "tennis_001"); not frozen to a single name
//   dimensions: { state: 135, latent: 32, token: 167, conditioning: 99, action: 31,
//                 window: 41, current_row: 8, past: 8, future: 32,
//                 control_period_seconds: 0.02 }, plus EXACTLY ONE of:
//                 schema 1: ddim_updates: 20 (the frozen 20-jump DDIM cost)
//                 schema 2: step_updates: N (must equal sampler.steps)
//                 A schema-2 descriptor with ddim_updates, and a schema-1 descriptor with
//                 step_updates, are both refused: the declared cost must not be a falsehood.
//   assets: { denoiser_onnx, encoder_onnx, decoder_onnx, stats_json, motion_json,
//             vae_contract_json, vae_descriptor_json } each { path, sha256 }
//   action_contract: { joint_names[31], default_joint_position[31], action_scales[31],
//                      kp[31], kd[31], imu_source, anchor_name, normalized_action_semantics }
//   statistics: { state_mean[135], state_std[135], latent_mean[32], latent_std[32] }
//   schedule: { alpha_bar[1001], eta: 0.0 }   REQUIRED in schema 1, refused in schema 2
//   sampler: { method: "euler_x0", max_level: 1..1000, steps: 1..64,
//              levels: [steps + 1 integers] }   REQUIRED in schema 2, refused in schema 1
//                 The declared levels must EQUAL BuildFlowGrid(max_level, steps): the grid is a
//                 function of the pair, so a merely plausible ladder is refused.  One frozen
//                 update rule per bundle; there is no runtime step-count override.
//   defaults: { fallback_warning_ticks: 4, max_source_age_seconds: 0.5,
//               max_future_skew_seconds: 0.0 }
//   guidance_references (OPTIONAL, ordered): each { id, member_id, path, sha256 }
//                   is a display id, a VAE cohort member, a bundle-relative full world-state
//                   reference table and its digest.  Absent (or empty) means the bundle
//                   installs no guided references and the unguided `a+7` path stays available.
//                   The contents are validated by diffusion_guidance.{h,cc}; the closure loader
//                   owns the canonical path containment, the digest check, the display-id
//                   alphabet and the member association with the unchanged source descriptor:
//                   the bootstrap member needs no extra field, any other cohort member must
//                   embed its exact member_contract_json so the closure can bind those bytes to
//                   that member's `files.contract.json` digest.
//
// The vae_descriptor_json asset is an UNCHANGED source VAE descriptor, retained as provenance.
// Its source encoder/decoder digests are not the runtime D5 re-export digests. Bind the source
// model ID and selected member's contract/motion; V3 root contract_id is the cohort ID.
// Current D5 graph bytes are bound separately by denoiser_onnx/encoder_onnx/decoder_onnx assets.
// Rejected on load: simulation_only != true; unsupported/guided task_mode; any dimension that
// differs from the frozen constants; missing/non-finite means or non-positive standard deviations; a
// family/schema/sampler contradiction (schema 1 requires diffusion_tracking + schedule and
// refuses sampler; schema 2 requires flow_tracking + sampler and refuses schedule); a schedule
// that is not the frozen 20-update grid; a sampler whose method, ranges or declared levels
// disagree with BuildFlowGrid; a declared hash that does not match the loaded bytes; a path that
// escapes the bundle directory or aliases another asset.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/anchor_contract.h"
#include "x2_rl_deploy_controller/diffusion_types.h"
#include "x2_rl_deploy_controller/vae_tracking_adapter.h"

namespace x2::d5 {

/// One declared asset: bundle-relative canonical path plus the SHA-256 of the exact bytes.
struct DiffusionAssetRef
{
  std::string canonical_path;
  std::string sha256;
};

/// One optional guided-reference declaration: a display id for the operator menu, the VAE
/// cohort member the table belongs to, and the reference table asset.  The table itself is
/// validated by `diffusion_guidance.{h,cc}`.  The display id is a plain file-name token
/// (`[A-Za-z0-9._-]`, not `.`/`..`) because bundle tooling writes `references/<id>.json`.
struct GuidanceReferenceRef
{
  std::string display_id;
  std::string member_id;
  DiffusionAssetRef asset;
  /// Optional member motion table (`q`, `dq`, `anchor_quat_wxyz` per frame) that supplies the
  /// reference half of an injected history.  Declared per reference so the clip and the table that
  /// must agree frame by frame travel together.  Absent means the bundle cannot inject a history.
  DiffusionAssetRef motion_asset;
};

/// Parsed and structurally validated D5 descriptor.  `valid` is set only after the full
/// structural/semantic check; identity compatibility is checked against the loaded bytes.
struct DiffusionBundleContract
{
  std::string family;  ///< "diffusion_tracking" (schema 1) or "flow_tracking" (schema 2)
  int schema_version{0};
  bool simulation_only{false};

  TaskIdentity task;        ///< immutable identity; task_mode must be UNGUIDED_CONTINUATION
  std::string backend;      ///< "cpu_ort"
  std::string ort_version;
  std::string bootstrap_member{"tennis_001"};

  // Frozen dimensions, declared in the descriptor and checked against the constants.
  int state_dim{0};
  int latent_dim{0};
  int token_dim{0};
  int conditioning_dim{0};
  int action_dim{0};
  int window_rows{0};
  int current_row{0};
  int past_steps{0};
  int future_steps{0};
  int ddim_updates{0};  ///< schema 1 only; zero for a flow schema (use sampler.steps there)
  double control_period_seconds{0.0};

  // Declared asset closure.
  DiffusionAssetRef denoiser_onnx;
  DiffusionAssetRef encoder_onnx;
  DiffusionAssetRef decoder_onnx;
  DiffusionAssetRef stats_json;
  DiffusionAssetRef motion_json;
  DiffusionAssetRef vae_contract_json;
  DiffusionAssetRef vae_descriptor_json;

  // Action / frame contract, reusing the frozen VAE deployment semantics.
  std::vector<std::string> joint_names;  ///< 31, action order and joint order
  std::vector<float> default_joint_position;
  std::vector<float> action_scales;
  std::vector<float> kp;
  std::vector<float> kd;
  ImuSource imu_source{ImuSource::PELVIS};
  std::string anchor_name;
  std::string normalized_action_semantics;

  // Frozen statistics and schedule.
  std::vector<double> state_mean;
  std::vector<double> state_std;
  std::vector<double> latent_mean;
  std::vector<double> latent_std;
  std::array<float, kScheduleLevels> alpha_bars{};
  float ddim_eta{kDdimEta};

  // Frozen update rule.  A schema-1 bundle keeps DDIM and an invalid grid; a schema-2 bundle
  // declares EULER_X0 and the grid parsed from its `sampler` block.  The runtime and the worker
  // dispatch on `sampler_method` and never substitute one rule for the other.
  SamplerMethod sampler_method{SamplerMethod::DDIM};
  FlowGrid flow_grid{};

  // Reference defaults.
  int fallback_warning_ticks{kFallbackWarningTicks};
  double max_source_age_seconds{kMaxSourceAgeSeconds};
  double max_future_skew_seconds{kMaxFutureSkewSeconds};

  // Optional ordered guided-reference declarations (empty when the bundle installs none).
  std::vector<GuidanceReferenceRef> guidance_references;

  bool valid{false};
};

/// One loaded guidance-reference asset: its bundle declaration plus the exact verified bytes.
/// The world-state table is parsed and bound to the member contract by `diffusion_guidance.
/// {h,cc}` (LoadGuidanceReferences); the closure already bound a non-bootstrap table's embedded
/// member contract to the matching source-descriptor `files.contract.json` digest.
struct GuidanceReferenceAsset
{
  std::string display_id;
  std::string member_id;
  std::string sha256;
  std::vector<unsigned char> bytes;
  /// Loaded member motion table bytes and digest, empty when the declaration omitted them.
  std::string motion_sha256;
  std::vector<unsigned char> motion_bytes;
};

/// Loaded, verified closure: the parsed contract plus the exact consumed bytes and the reused
/// bootstrap VAE payload.  `closure_verified` is true only after every declared hash matched.
struct DiffusionBundlePayload
{
  DiffusionBundleContract contract;
  VaeBundlePayload bootstrap_vae;  ///< frozen encoder/decoder/motion/contract (tennis_001)
  std::vector<unsigned char> descriptor_bytes;
  std::vector<unsigned char> denoiser_bytes;
  std::vector<unsigned char> stats_bytes;
  std::string descriptor_sha256;
  std::string denoiser_sha256;
  std::string stats_sha256;
  std::vector<GuidanceReferenceAsset> guidance_references;  ///< descriptor order, empty when none
  bool closure_verified{false};
};

/// Parse and strictly validate the descriptor JSON bytes.  Does not read any asset.
bool ParseDiffusionBundleContract(const std::string& json_bytes, DiffusionBundleContract* contract,
                                  std::string* error);

/// Read, hash and validate the full simulation-only closure.  `descriptor_path` must live
/// inside `bundle_directory`; every referenced asset is loaded from that directory with path
/// containment and duplicate-name rejection, and its declared hash is checked against the
/// bytes actually consumed.  A missing artifact is a load error, not a substitution.
bool LoadDiffusionBundleClosure(const std::string& descriptor_path, const std::string& bundle_directory,
                                DiffusionBundlePayload* payload, std::string* error);

}  // namespace x2::d5
