#pragma once

// Lane A: reference world-state assets and the pure keyframe-guidance helpers.
//
// This module is ROS-free and ORT-free.  It owns exactly three things:
//   1. the schema and validation of one optional guidance-reference world-state table
//      (`x2-d5-guidance-reference-v1`), loaded once before an engagement;
//   2. the one-time horizontal alignment that maps the reference frame-zero pelvis onto the
//      measured engagement snapshot (XY translation and yaw; height preserved);
//   3. the target selection at the frozen offsets 16 and 30 with the 2 -> 1 -> finished bound.
//
// It deliberately does NOT pack the normalized 135-D state.  Lane B reuses the existing
// world_to_hybrid / normalization equations for both the measured and the target rows, so the
// packing convention has exactly one implementation and is not copied here.
//
// Reference table schema (`x2-d5-guidance-reference-v1`, compact JSON; JSON is read with the
// existing yaml-cpp reader, no new dependency):
//
//   {
//     "format": "x2-d5-guidance-reference",
//     "schema_version": 1,
//     "member_id": "<VAE cohort member id>",
//     "source_motion_sha256": "<64 lowercase hex: SHA-256 of the source tracking NPZ>",
//     "control_hz": 50.0,
//     "body_names": ["pelvis", ...],          // exactly 20, contract order, slot 0 the pelvis
//     "member_contract_json": "<OPTIONAL exact member contract.json text>",
//     "frames": [
//       {
//         "root_position": [x, y, z],
//         "root_quaternion_wxyz": [w, x, y, z],
//         "root_linear_velocity": [x, y, z],
//         "root_angular_velocity": [x, y, z],
//         "body_positions": [[x, y, z], ...],           // 20 entries
//         "body_linear_velocities": [[x, y, z], ...]    // 20 entries
//       }, ...
//     ]
//   }
//
// Rules: at least 17 frames (the minimum that can supply the near `f+16` keyframe), 50 Hz, all
// values finite, every root quaternion non-degenerate, `member_id` a member of the same frozen
// VAE cohort (the bootstrap member needs no extra field), `body_names` the diffusion bootstrap
// contract order, and the root pose/twist the same pelvis body as body slot 0 (exact float32
// equality).  A non-bootstrap member carries its original exact `member_contract_json` so the
// loader can bind it to the matching cohort member; the bundle closure owns the digest check
// against the unchanged source VAE descriptor.  Frames stay in the source world frame;
// `AlignReferenceFrame` places them in the engagement world frame.  Export with
// `tools/diffusion_d5/export_guidance_reference.py`.

#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_bundle.h"
#include "x2_rl_deploy_controller/diffusion_types.h"

namespace x2::d5 {

// ---------------------------------------------------------------------------
// Frozen engagement schedule
// ---------------------------------------------------------------------------

/// The reference frame index offsets constrained during denoising and the window rows they fix.
/// The sampler and the runtime read these instead of hardcoding 16/30 or 24/38.
inline constexpr int kKeyframeNearOffset = 16;
inline constexpr int kKeyframeFarOffset = 30;
inline constexpr int kKeyframeNearRow = kCurrentRow + kKeyframeNearOffset;  ///< 24
inline constexpr int kKeyframeFarRow = kCurrentRow + kKeyframeFarOffset;    ///< 38

inline constexpr int kGuidanceReferenceSchemaVersion = 1;
inline constexpr int kGuidanceReferenceMinFrames = 17;
inline constexpr double kGuidanceReferenceControlHz = 50.0;

// ---------------------------------------------------------------------------
// Reference table
// ---------------------------------------------------------------------------

/// Immutable identity a reference table must bind to: the member identity, the shared VAE
/// cohort/student model, the tracked-body order and the source motion digest.
struct GuidanceReferenceBinding
{
  std::string member_id;
  std::string model_id;                 ///< shared VAE cohort/student identity
  std::string source_motion_sha256;
  std::vector<std::string> body_names;  ///< kBodyCount names, slot 0 the pelvis
};

/// One validated world-state reference clip.  `frames` are the raw frozen reference motion in
/// the source world frame; `AlignReferenceFrame` moves them into the engagement world frame.
struct GuidanceReference
{
  int schema_version{0};
  std::string member_id;
  std::string source_motion_sha256;
  double control_hz{0.0};
  std::vector<std::string> body_names;  ///< kBodyCount names, slot 0 the pelvis
  /// Exact member contract text when the table embeds it; empty when absent.
  std::string member_contract_json;
  std::vector<WorldState> frames;       ///< >= kGuidanceReferenceMinFrames, source world frame
  bool valid{false};
};

/// One validated, bound reference asset: its bundle display id, its member id and its table.
struct LoadedGuidanceReference
{
  std::string display_id;
  std::string member_id;
  GuidanceReference reference;
  /// The member's VAE motion table bytes (`q`, `dq`, `anchor_quat_wxyz` per frame), empty when the
  /// bundle declared none.  This is the encoder's reference source for an injected history; the
  /// clip's own frames carry no joint angles.  Its frame count is already checked against the clip at
  /// closure load.
  std::vector<unsigned char> member_motion_bytes;
};

/// Extract the binding (member, shared model, source digest, tracked bodies) from one member
/// `contract.json`.  Fails when the contract has no shared model_id, no source motion digest or
/// no 20-name tracked body list whose slot 0 is the pelvis.
bool ExtractGuidanceBinding(const std::string& member_contract_json, GuidanceReferenceBinding* binding,
                            std::string* error);

/// Parse and validate one reference table against the member binding.
bool ParseGuidanceReference(const std::string& json_bytes, const GuidanceReferenceBinding& binding,
                            GuidanceReference* reference, std::string* error);

/// Validate every declared reference asset of a loaded bundle closure, in descriptor order.  A
/// bootstrap-member table binds to the loaded bundle contract; a table for any other cohort
/// member binds to its embedded exact member contract (the bundle closure bound those bytes to
/// the unchanged source descriptor).  The shared model identity and the diffusion bootstrap body
/// order are enforced for every table.  A bundle that declares no references returns an empty
/// vector and succeeds.
bool LoadGuidanceReferences(const DiffusionBundlePayload& payload,
                            std::vector<LoadedGuidanceReference>* references, std::string* error);

// ---------------------------------------------------------------------------
// One-time alignment
// ---------------------------------------------------------------------------

/// Yaw (rotation about world +Z) of a wxyz quaternion, in radians.
float YawFromQuaternionWxyz(const QuaternionWxyz& quaternion);

/// Fixed engagement alignment: rotate the whole reference clip about world +Z through its
/// frame-zero pelvis, then translate horizontally so frame-zero pelvis XY equals the measured
/// snapshot XY.  The vertical axis is untouched, so the reference ground height and the
/// reference's own height profile are preserved exactly.
/// Vertical convention of the fixed engagement alignment.  The two conventions place the same
/// reference clip in the engagement frame differently, and the choice follows the measured state:
/// a simulator state carries an absolute world z, a hardware state carries a relative height.
///
/// This is a COORDINATE-ORIGIN alignment only.  It is not an absolute-height estimate, not a
/// ground estimate and not a support matching of the reference onto the terrain.
enum class GuidanceHeightFrame
{
  /// The aligned frames keep the reference clip's ABSOLUTE z profile (today's behaviour, and the
  /// correct one when the measured z shares that coordinate frame, as the simulator's world z
  /// does).  The vertical translation of the alignment is exactly zero.
  REFERENCE_ABSOLUTE = 0,
  /// The reference's frame-zero root height is mapped onto the measured engagement root height,
  /// so the aligned frames carry the reference's own RELATIVE height profile
  /// `ref_z(t) - ref_z(frame 0)` in the measured state's vertical frame.  Every reference root and
  /// body position is translated by the same constant vertical offset, height DIFFERENCES are
  /// preserved, and no velocity is touched.  Required when the measured z is a relative height
  /// with no absolute meaning (the hardware inertial height).
  MEASURED_RELATIVE = 1,
};

/// The vertical convention of one measured-state source: a hardware relative height uses the
/// coordinate-origin alignment, a simulator absolute world z keeps the reference-absolute
/// convention.  This is the single spelling the lane's guided entry uses.
inline constexpr GuidanceHeightFrame GuidanceHeightFrameForSource(bool hardware_state_source)
{
  return hardware_state_source ? GuidanceHeightFrame::MEASURED_RELATIVE
                               : GuidanceHeightFrame::REFERENCE_ABSOLUTE;
}

struct GuidanceAlignment
{
  float yaw_rotation{0.0f};      ///< delta yaw applied to every reference frame
  Vector3 origin_position{};     ///< reference frame-zero root position (rotation pivot)
  /// The measured engagement XY, and the vertical target selected by `height_frame`: either the
  /// reference frame-zero root z (REFERENCE_ABSOLUTE) or the measured engagement root z
  /// (MEASURED_RELATIVE).
  Vector3 target_position{};
  GuidanceHeightFrame height_frame{GuidanceHeightFrame::REFERENCE_ABSOLUTE};
  bool valid{false};
};

/// Build the fixed alignment from the reference frame-zero pelvis and the measured snapshot.
/// This entry keeps today's REFERENCE_ABSOLUTE convention, so every existing caller is unchanged.
bool ComputeEngagementAlignment(const GuidanceReference& reference, const Vector3& measured_position,
                                float measured_yaw, GuidanceAlignment* alignment, std::string* error);

/// Same, with the explicit vertical convention.  `MEASURED_RELATIVE` maps the reference's
/// frame-zero root height onto `measured_position[2]` and leaves x, y, yaw and every velocity
/// unchanged; `REFERENCE_ABSOLUTE` is identical to the default entry above.
bool ComputeEngagementAlignment(const GuidanceReference& reference, const Vector3& measured_position,
                                float measured_yaw, GuidanceHeightFrame height_frame,
                                GuidanceAlignment* alignment, std::string* error);

/// Apply the fixed alignment to one reference frame, returning a world-frame state.
WorldState AlignReferenceFrame(const WorldState& frame, const GuidanceAlignment& alignment);

// ---------------------------------------------------------------------------
// Target selection
// ---------------------------------------------------------------------------

/// The phase of the frozen 16/30 schedule for one reference frame index.
enum class KeyframePhase
{
  BOTH = 0,   ///< f+30 is in range: fix the near and the far target
  NEAR_ONLY,  ///< f+16 is in range but f+30 is not: fix the near target only
  FINISHED,   ///< f+16 is out of range: request standing and stop issuing new plans
};

/// One selected keyframe target: the reference index, the window row it fixes and the aligned
/// world-frame state to pack.
struct KeyframeTarget
{
  int reference_index{-1};
  int window_row{-1};
  WorldState aligned_state{};
};

/// The selected targets for one reference frame index.  `near` is valid for BOTH and NEAR_ONLY;
/// `far` is valid only for BOTH.
struct KeyframeSelection
{
  KeyframePhase phase{KeyframePhase::FINISHED};
  KeyframeTarget near{};
  KeyframeTarget far{};
};

/// Select the aligned keyframe targets for reference frame index `frame_index`.
/// `frame_index` must be non-negative; the reference and the alignment must be valid.
bool SelectKeyframeTargets(const GuidanceReference& reference, const GuidanceAlignment& alignment,
                           int frame_index, KeyframeSelection* selection, std::string* error);

}  // namespace x2::d5
