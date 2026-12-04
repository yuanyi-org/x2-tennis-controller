#pragma once

// Motion capture as a ball source: one `/optitrack/frames` payload in, one ball centre in the
// pelvis body frame out.
//
// The rigid body that carries the markers is bolted to the pelvis, so the ball's position relative
// to the robot needs one measured rotation and one measured translation - no camera mount, no head
// or waist hinge, no root pose, and no joint angle at all:
//
//   p_pelvis = R_body_to_pelvis * R_body_in_world^T * (p_ball_world - p_body_world) + t
//
// That independence from the camera chain is the reason this source exists.  This unit is ROS-free
// on purpose - no rclcpp, no node, no clock, no logger - so the whole conversion is testable
// against a captured payload.  JSON is read with yaml-cpp, already the config parser and a JSON
// superset, so no new library and no schema type is added.
//
// WHAT IS DELIBERATELY NOT READ: `mean_error_m`.  It is a rigid-body fit residual, so on a moving
// ball it measures the solver's fit, not the ball's position.  It is not read from the payload, not
// thresholded, not averaged and not logged; a config key for it is refused.  A frame is judged on
// `tracking_valid`, finite values, a present body, the quaternion norm and `frame_id` only.

#include <array>
#include <string>

#include <Eigen/Core>

#include "x2_rl_deploy_controller/ball_history.h"

namespace x2::d5 {

/// Where the two rigid bodies are and how the marker body is mounted on the robot.  Every value
/// comes from the config: the rotation and the translation belong to ONE robot at ONE marker
/// mounting, so neither has a code default, and a re-measurement is a config edit.
struct MocapBallConfig
{
  std::string          topic{"/optitrack/frames"};
  std::string          robot_body;         ///< the rigid body bolted to the pelvis
  std::string          ball_body;          ///< the rigid body on the ball
  double               capture_offset_s{0.0};
  std::array<double, 3> rotation_body_to_pelvis_rpy_deg{};
  std::array<double, 3> translation_body_origin_in_pelvis_m{};
  /// Opt-in history selector.  The default is the shipped latest-three retention; `kSpaced` is the
  /// simulation A/B profile, and no source other than motion capture exposes it today.
  BallHistoryMode      history{BallHistoryMode::kLatestThree};
};

/// One rigid body of a decoded frame.  `orientation_xyzw` is normalised by the decoder, so
/// anything that reads it may treat it as a unit quaternion.
struct MocapRigidBody
{
  std::array<double, 3> position_m{};
  std::array<double, 4> orientation_xyzw{};
  bool                  tracking_valid{false};
};

/// One decoded payload.  `robot` is filled only when the payload carried it, which is why
/// `tracking_valid` is false by default: an untouched body is not a measurement.
struct MocapFrame
{
  long long    frame_id{-1};
  MocapRigidBody robot;   ///< only filled when the payload carried it
  MocapRigidBody ball;
};

/// The robot body of one payload with the payload's own `frame_id`, decoded independently of the
/// ball.  A frame with no ball is still a measurement of the pelvis, and the warning-only frame
/// self-check needs that measurement while the robot stands still - the normal case has the ball
/// out of view.  `body.tracking_valid` is false when the payload did not measure the robot body.
struct MocapRobotBody
{
  long long     frame_id{-1};
  MocapRigidBody body;
};

/// Stable reason identifiers, one spelling per refusal, exactly as `ball_observation_reason` does
/// it for the stereo source.  A caller compares against these and the evidence log records them
/// verbatim, so the text of one identifier must not change once it is released.
namespace mocap_ball_reason {
/// The text is not YAML at all, or is not the object this payload is.
inline constexpr const char* kPayloadUnparsable = "mocap_ball.payload_unparsable";
/// `schema_version` is absent or is not 1: the only payload shape this unit decodes.
inline constexpr const char* kSchemaVersion = "mocap_ball.schema_version";
/// `frame_id` is absent, is not an integer, or is negative.  It orders frames and counts gaps.
inline constexpr const char* kFrameId = "mocap_ball.frame_id";
/// One of the two configured bodies is not in `rigid_bodies` at all.
inline constexpr const char* kBodyAbsent = "mocap_ball.body_absent";
/// The body is present but `tracking_valid` is false or missing: the solver had no fix.
inline constexpr const char* kTrackingInvalid = "mocap_ball.tracking_invalid";
/// A value is not finite.  A NaN is not a measurement, in any frame.
inline constexpr const char* kNonFiniteValue = "mocap_ball.nonfinite_value";
/// A quaternion's norm is not within 1e-2 of 1.
inline constexpr const char* kQuaternionNorm = "mocap_ball.quaternion_norm";
/// `MocapBallToPelvis` was handed a frame that `DecodeMocapFrame` did not produce.
inline constexpr const char* kFrameNotDecoded = "mocap_ball.frame_not_decoded";
/// The provider refused the frame before the conversion: its `frame_id` is not newer than the last
/// accepted one, and it did not jump far enough backwards to be a counter restart.  Refused by the
/// provider, not by this unit, because only the provider keeps the last accepted `frame_id`.
inline constexpr const char* kFrameIdNotNewer = "mocap_ball.frame_id_not_newer";

/// Config invariants, checked once at load by `ValidateMocapConfig`.
inline constexpr const char* kConfigNonFinite = "mocap_ball.config_nonfinite";
inline constexpr const char* kConfigEmptyName = "mocap_ball.config_empty_body_name";
/// `robot_body` and `ball_body` name the same rigid body.  Both lookups then hit one body, so
/// `p_ball - p_body` is zero and every sample is exactly the translation: a silent stationary ball.
inline constexpr const char* kConfigSameBody = "mocap_ball.config_same_body";
inline constexpr const char* kConfigRotationNotOrthonormal =
    "mocap_ball.config_rotation_not_orthonormal";
inline constexpr const char* kConfigRotationNegativeDeterminant =
    "mocap_ball.config_rotation_negative_determinant";
}  // namespace mocap_ball_reason

/// Decode one `/optitrack/frames` payload (std_msgs/String, JSON) for the two bodies `cfg` names.
///
/// Refuses, with the identifier above: a payload that is not YAML/JSON or is not a map; a
/// `schema_version` other than 1; a `frame_id` that is absent, non-integer or negative; either
/// configured body absent from `rigid_bodies`; `tracking_valid` false or missing for either body; a
/// non-finite position or quaternion component; and a quaternion whose norm is not within 1e-2 of
/// 1 (the accepted quaternion is normalised, so every reader sees a unit one).
///
/// `*out` is untouched on a refusal: a caller never reads a half-filled frame.  `mean_error_m` is
/// in the payload and is never read - see the file comment.
///
/// `robot`, when not null, is reset at entry and receives the configured robot body and the
/// payload's `frame_id` as soon as THAT body has decoded, EVEN WHEN THE FUNCTION THEN REFUSES THE
/// FRAME because of the ball.  `robot->body.tracking_valid` is the flag that says whether this
/// payload measured the robot body, so the warning-only frame self-check can run from a frame whose
/// ball is out of view while the ball path keeps refusing that frame exactly as before.
bool DecodeMocapFrame(const std::string& json, const MocapBallConfig& cfg, MocapFrame* out,
                      MocapRobotBody* robot, std::string* reason);

/// Ball centre in the pelvis BODY frame: R_body_to_pelvis * R_body_in_world^T *
/// (p_ball_world - p_body_world) + t_body_origin_in_pelvis.
///
/// `R_body_in_world` is the robot body's own orientation in the motion-capture world, so its
/// transpose rotates a world VECTOR into the body frame; the measured config rotation then takes
/// that vector to the pelvis axes, and the measured translation moves the origin from the body to
/// the pelvis.  `frame.robot.tracking_valid` and `frame.ball.tracking_valid` must be true, and the
/// rotation composes with `x2::tennis::urdf_rpy_to_quaternion`, the one rpy convention in this
/// repository (`R = Rz * Ry * Rx`, the same order `tools/mocap_calibrate.py` writes), so no second
/// convention exists.  The arithmetic is double and the result is cast to float, the unit the rest
/// of the transform chain (`tennis_frame`) uses.
///
/// `cfg` must have passed `ValidateMocapConfig`; this function does not repeat that check at frame
/// rate.  It does refuse an invalid frame (untracked, non-finite, unusable quaternion) rather than
/// return a point that is not a measurement.
bool MocapBallToPelvis(const MocapFrame& frame, const MocapBallConfig& cfg, Eigen::Vector3f* out,
                       std::string* reason);

/// The rotation invariant on its own: `rotation` is finite, orthonormal within 1e-6, and has a
/// positive determinant.  Refuses with `kConfigRotationNotOrthonormal` or
/// `kConfigRotationNegativeDeterminant`.
///
/// It is extracted from `ValidateMocapConfig` so it is testable on an arbitrary matrix.  Through the
/// config that validator never fails it - a composed rpy triple is a unit quaternion by
/// construction - so the invariant would otherwise be unreachable code with no test at all, and the
/// next input path that supplies a matrix directly (a calibration file, say) would be the first to
/// exercise it in service.
bool ValidateRotationMatrix(const Eigen::Matrix3d& rotation, std::string* reason);

/// The config rotation once, at load: orthonormal within 1e-6 and determinant positive.  A wrong
/// transform is a silent wrong measurement, which is the same reason the adapter refuses a frame it
/// cannot express.
///
/// WHAT THIS IS, AND WHAT IT IS NOT.  It is an invariant on the value that will actually be used,
/// not a plausibility gate on a measured transform: it checks that the body names are not empty and
/// are not the SAME body, that every number is finite and convertible to the microsecond stamp the
/// provider builds, and that the composed rotation really is a rotation (`ValidateRotationMatrix`).
/// The finiteness check is load-bearing rather than ceremonial, because
/// `x2::tennis::urdf_rpy_to_quaternion` returns the IDENTITY quaternion for a non-finite angle:
/// without the check a NaN pitch would silently become a zero mounting rotation, which is exactly
/// the silent wrong transform this source exists to remove.
///
/// There is deliberately NO plausibility bound on the angles or the translation.  They are one
/// robot at one marker mounting, measured outside this code; a re-measurement must be a config
/// edit and must not need a code change, so a number that merely looks large is accepted.  (A
/// composed rpy triple is a unit quaternion by construction, so the rotation assertion that
/// `ValidateRotationMatrix` makes is one that no finite input of this struct violates - it fails
/// only for a matrix supplied directly, which is why it is tested on one.)
bool ValidateMocapConfig(const MocapBallConfig& cfg, std::string* reason);

}  // namespace x2::d5
