#pragma once

// The joint-pose bundle closure: one descriptor plus the exact bytes it declares.
//
// Schema (schema_version 1, family `joint_pose_tracking`).  Unknown fields are refused at every
// level, so a descriptor can only say what this loader understands:
//
//   {
//     "family": "joint_pose_tracking",
//     "schema_version": 1,
//     "task": { "denoiser_identity", "tracker_identity", "dataset_identity",
//               "source_revision_x2", "source_revision_mjlab",
//               "mode": "generated_reference" | "recorded_reference" },
//     "dimensions": { "channels": 68, "window": 41, "past": 8, "lookahead_steps": 10,
//                     "joint": 31, "action": 31, "observation": 226,
//                     "control_period_seconds": 0.02 },
//     "channel_layout": { "root_rot6d": [0, 6], "joint_positions": [6, 37],
//                         "joint_velocities": [37, 68] },
//     "sampler": { "method": "euler_x0", "max_level": N, "steps": 6, "levels": [7 integers] },
//     "regeneration": { "period_ticks": K },
//     "assets": { "denoiser_onnx": { "path", "sha256" },
//                 "reference_stats_json": { "path", "sha256" },
//                 "tracker_onnx": { "path", "sha256" },
//                 "recorded_reference_json": { "path", "sha256" } },  // last one OPTIONAL
//     "defaults": { "max_source_age_seconds": 0.5, "history_gap_ticks": 2,
//                   "exhaustion_fallback_ticks": 20, "yaw_jump_warn_deg": 15.0 }
//   }
//
// There is no `action_contract` and no `statistics` block.  The tracker ONNX metadata already owns
// the joint names, the default positions, the gains, the action scale, the term order and the term
// scales; `reference_stats_json` holds the 68 channel means and the 68 channel stds, which
// `stats.json` alone does not carry.  There is no `simulation_only` field by decision of record:
// this family's descriptor states nothing about the state source.
//
// Refused on load: an unknown/duplicate field anywhere; a foreign family or schema version; a
// dimension, layout or control period that differs from the frozen constants; a sampler that is not
// `euler_x0`; a step count that is not 6; a declared ladder that does not equal
// `BuildFlowGrid(max_level, steps)`; a regeneration period below 1 or above
// `kMaxRegenerationTicks`; a declared hash that does not match the bytes actually loaded; a path
// that escapes the bundle directory or aliases another asset or the descriptor; statistics that are
// not 68 finite means with 68 positive finite stds; and a tracker ONNX whose own
// `motion_lookahead_steps` metadata disagrees with the declared `dimensions.lookahead_steps`.

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_flow_grid.h"
#include "x2_rl_deploy_controller/joint_pose_types.h"

namespace x2::joint_pose
{
inline constexpr char kJointPoseBundleFamily[] = "joint_pose_tracking";
inline constexpr int kJointPoseBundleSchemaVersion = 1;
inline constexpr char kJointPoseGeneratedMode[] = "generated_reference";
inline constexpr char kJointPoseRecordedMode[] = "recorded_reference";

/// One declared asset: bundle-relative canonical path plus the SHA-256 of the exact bytes.
struct JointPoseAssetRef
{
  std::string canonical_path;
  std::string sha256;
};

/// Immutable identity of the graphs, the dataset and the two source revisions.
struct JointPoseTaskIdentity
{
  std::string denoiser_identity;
  std::string tracker_identity;
  std::string dataset_identity;
  std::string source_revision_x2;
  std::string source_revision_mjlab;
  std::string mode;
};

/// Parsed and structurally validated descriptor.  `valid` is set only after every check.
struct JointPoseBundleContract
{
  std::string family;
  int schema_version{0};
  JointPoseTaskIdentity task;

  int channels{0};
  int window_rows{0};
  int past_steps{0};
  int lookahead_steps{0};
  int joint_count{0};
  int action_dim{0};
  int observation_dim{0};
  double control_period_seconds{0.0};

  /// [begin, end) per block: root rotation, joint positions, joint velocities.
  std::array<std::array<int, 2>, 3> channel_layout{};

  x2::d5::SamplerMethod sampler_method{x2::d5::SamplerMethod::DDIM};
  x2::d5::FlowGrid flow_grid{};

  int period_ticks{0};

  JointPoseAssetRef denoiser_onnx;
  JointPoseAssetRef reference_stats_json;
  JointPoseAssetRef tracker_onnx;
  JointPoseAssetRef recorded_reference_json;  ///< empty unless the control arm is bundled
  bool has_recorded_reference{false};

  double max_source_age_seconds{0.5};
  int history_gap_ticks{kHistoryGapTicks};
  int exhaustion_fallback_ticks{0};
  double yaw_jump_warn_deg{0.0};

  bool valid{false};
};

/// Loaded, verified closure: the parsed contract, the parsed statistics and the exact consumed
/// bytes with their digests.  `closure_verified` is true only after every declared hash matched.
///
/// The optional recorded table is hashed and returned but not parsed here: its frame schema is
/// validated by `RecordedReferenceSource::Load`, which needs the tracker's own joint order from
/// the graph metadata.  The 68-channel statistics artifact is parsed here, because every
/// consumer of a generated row divides by those std values.
struct JointPoseBundlePayload
{
  JointPoseBundleContract contract;
  JointPoseStats stats;
  std::vector<unsigned char> descriptor_bytes;
  std::vector<unsigned char> denoiser_bytes;
  std::vector<unsigned char> stats_bytes;
  std::vector<unsigned char> tracker_bytes;
  std::vector<unsigned char> recorded_reference_bytes;
  std::string descriptor_sha256;
  std::string denoiser_sha256;
  std::string stats_sha256;
  std::string tracker_sha256;
  std::string recorded_reference_sha256;
  bool has_recorded_reference{false};
  bool closure_verified{false};
};

/// Parse and strictly validate the descriptor JSON bytes.  Reads no asset.
bool ParseJointPoseBundleContract(const std::string &json_bytes, JointPoseBundleContract *contract,
                                  std::string *error);

/// Read, hash and validate the full closure.  `descriptor_path` must live inside
/// `bundle_directory`; every referenced asset is loaded from that directory with canonical path
/// containment and duplicate-path rejection, and its declared hash is checked against the bytes
/// actually consumed.  A missing artifact is a load error, not a substitution.
///
/// The tracker graph is opened once here to read its own `motion_lookahead_steps` metadata: the
/// declared lookahead decides the tracker's observation width, so a bundle whose graph and
/// descriptor disagree must not load.
bool LoadJointPoseBundleClosure(const std::string &descriptor_path, const std::string &bundle_directory,
                                JointPoseBundlePayload *payload, std::string *error);

}  // namespace x2::joint_pose
