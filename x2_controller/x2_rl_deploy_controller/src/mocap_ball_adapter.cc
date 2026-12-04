// Motion capture as a ball source: payload decode, the pelvis transform and the config invariant.
//
// ROS-free on purpose (see the header): no node, no subscription, no clock and no logger, so the
// whole conversion runs against a captured payload in a plain unit test.

#include "x2_rl_deploy_controller/mocap_ball_adapter.h"

#include <cmath>
#include <cstddef>
#include <string>

#include <yaml-cpp/yaml.h>

#include "x2_rl_deploy_controller/tennis_frame.h"

namespace x2::d5 {
namespace {

/// Degrees to radians.  The measured calibration is written in degrees (`rpy deg` in the report and
/// in the config), while every rotation this package composes is in radians.
constexpr double kDegToRad = 3.14159265358979323846 / 180.0;

/// The largest `capture_offset_s` the provider can turn into whole microseconds.  This is an
/// arithmetic domain limit, not a plausibility bound: the offset is stamped as an int64 microsecond
/// subtraction, and a larger magnitude would make that conversion undefined rather than wrong.  No
/// realistic measurement is remotely near it (9e12 s is about 285 000 years).
constexpr double kMaxCaptureOffsetS = 9.0e12;

bool Fail(std::string* reason, const char* identifier)
{
  if (reason != nullptr) { *reason = identifier; }
  return false;
}

/// One scalar of a sequence, as a finite double.  Returns the refusal identifier, or nullptr.
const char* ReadFiniteNumber(const YAML::Node& node, double* out)
{
  if (!node || !node.IsScalar()) { return mocap_ball_reason::kPayloadUnparsable; }
  double value = 0.0;
  try {
    value = node.as<double>();
  } catch (const YAML::Exception&) {
    // A scalar that is not a number ("true", "abc") is the wrong shape for this field.
    return mocap_ball_reason::kPayloadUnparsable;
  }
  if (!std::isfinite(value)) { return mocap_ball_reason::kNonFiniteValue; }
  *out = value;
  return nullptr;
}

/// Three finite scalars, in order.  Returns the refusal identifier, or nullptr.
const char* ReadTriple(const YAML::Node& node, std::array<double, 3>* out)
{
  if (!node || !node.IsSequence() || node.size() != 3) {
    return mocap_ball_reason::kPayloadUnparsable;
  }
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (const char* refusal = ReadFiniteNumber(node[axis], &(*out)[axis])) { return refusal; }
  }
  return nullptr;
}

/// Four finite scalars whose norm is within 1e-2 of 1, normalised in place: every reader of
/// `MocapRigidBody` may then treat the value as a unit quaternion.  The norm is checked BEFORE the
/// division, so a zero quaternion is a refusal and not a NaN.
const char* ReadQuaternion(const YAML::Node& node, std::array<double, 4>* out)
{
  if (!node || !node.IsSequence() || node.size() != 4) {
    return mocap_ball_reason::kPayloadUnparsable;
  }
  for (std::size_t axis = 0; axis < 4; ++axis) {
    if (const char* refusal = ReadFiniteNumber(node[axis], &(*out)[axis])) { return refusal; }
  }
  const double norm = std::sqrt((*out)[0] * (*out)[0] + (*out)[1] * (*out)[1] +
                                (*out)[2] * (*out)[2] + (*out)[3] * (*out)[3]);
  if (!std::isfinite(norm) || std::fabs(norm - 1.0) > 1e-2) {
    return mocap_ball_reason::kQuaternionNorm;
  }
  for (double& value : *out) { value /= norm; }
  return nullptr;
}

/// The named body of `rigid_bodies`, if the payload carries it.  A default-constructed
/// `YAML::Node` is DEFINED in yaml-cpp, so "not found" is reported by the return value and never by
/// the emptiness of a node.
bool FindBody(const YAML::Node& bodies, const std::string& name, YAML::Node* out)
{
  for (const YAML::Node& body : bodies) {
    const YAML::Node candidate = body["name"];
    if (!candidate || !candidate.IsScalar()) { continue; }
    try {
      if (candidate.as<std::string>() != name) { continue; }
    } catch (const YAML::Exception&) {
      continue;
    }
    *out = body;
    return true;
  }
  return false;
}

/// One named body: present, tracked, and carrying a finite position and a unit quaternion.
/// `mean_error_m` is in the same object and is deliberately not read (see the header).
const char* ReadBody(const YAML::Node& bodies, const std::string& name, MocapRigidBody* out)
{
  YAML::Node body;
  if (!FindBody(bodies, name, &body)) { return mocap_ball_reason::kBodyAbsent; }
  const YAML::Node tracking = body["tracking_valid"];
  if (!tracking || !tracking.IsScalar()) { return mocap_ball_reason::kTrackingInvalid; }
  bool tracking_valid = false;
  try {
    tracking_valid = tracking.as<bool>();
  } catch (const YAML::Exception&) {
    return mocap_ball_reason::kTrackingInvalid;
  }
  if (!tracking_valid) { return mocap_ball_reason::kTrackingInvalid; }
  if (const char* refusal = ReadTriple(body["position_m"], &out->position_m)) { return refusal; }
  if (const char* refusal = ReadQuaternion(body["orientation_xyzw"], &out->orientation_xyzw)) {
    return refusal;
  }
  out->tracking_valid = true;
  return nullptr;
}

/// The config rotation as the adapter uses it: composed by the ONE rpy convention in this package,
/// in double so the load-time invariant is not measured in float noise.
Eigen::Matrix3d RotationBodyToPelvis(const MocapBallConfig& cfg)
{
  const Eigen::Quaternionf composed = x2::tennis::urdf_rpy_to_quaternion(
      kDegToRad * cfg.rotation_body_to_pelvis_rpy_deg[0],
      kDegToRad * cfg.rotation_body_to_pelvis_rpy_deg[1],
      kDegToRad * cfg.rotation_body_to_pelvis_rpy_deg[2]);
  return composed.cast<double>().toRotationMatrix();
}

}  // namespace

bool DecodeMocapFrame(const std::string& json, const MocapBallConfig& cfg, MocapFrame* out,
                      MocapRobotBody* robot, std::string* reason)
{
  if (robot != nullptr) { *robot = MocapRobotBody{}; }
  YAML::Node root;
  try {
    root = YAML::Load(json);
  } catch (const YAML::Exception&) {
    return Fail(reason, mocap_ball_reason::kPayloadUnparsable);
  }
  if (!root.IsMap()) { return Fail(reason, mocap_ball_reason::kPayloadUnparsable); }

  const YAML::Node schema = root["schema_version"];
  int              version = 0;
  if (!schema || !schema.IsScalar()) { return Fail(reason, mocap_ball_reason::kSchemaVersion); }
  try {
    version = schema.as<int>();
  } catch (const YAML::Exception&) {
    return Fail(reason, mocap_ball_reason::kSchemaVersion);
  }
  if (version != 1) { return Fail(reason, mocap_ball_reason::kSchemaVersion); }

  // `frame_id` is not decoration: the provider orders frames by it and counts the ids that never
  // arrive, so a frame without a usable id cannot participate in either.
  const YAML::Node frame_id_node = root["frame_id"];
  long long        frame_id = -1;
  if (!frame_id_node || !frame_id_node.IsScalar()) {
    return Fail(reason, mocap_ball_reason::kFrameId);
  }
  try {
    frame_id = frame_id_node.as<long long>();
  } catch (const YAML::Exception&) {
    return Fail(reason, mocap_ball_reason::kFrameId);
  }
  if (frame_id < 0) { return Fail(reason, mocap_ball_reason::kFrameId); }

  const YAML::Node bodies = root["rigid_bodies"];
  if (!bodies || !bodies.IsSequence()) {
    return Fail(reason, mocap_ball_reason::kPayloadUnparsable);
  }

  // Both bodies are decoded before anything is written out, so `*out` is either a complete frame or
  // untouched.  The robot body is first only because the transform needs it; the ball is not
  // optional either.  The robot body is handed to `robot` before the ball can refuse the frame:
  // the pelvis measurement is real on its own, and the frame self-check needs it while the ball is
  // out of view.
  MocapFrame decoded;
  decoded.frame_id = frame_id;
  if (const char* refusal = ReadBody(bodies, cfg.robot_body, &decoded.robot)) {
    return Fail(reason, refusal);
  }
  if (robot != nullptr) {
    robot->frame_id = frame_id;
    robot->body     = decoded.robot;
  }
  if (const char* refusal = ReadBody(bodies, cfg.ball_body, &decoded.ball)) {
    return Fail(reason, refusal);
  }
  if (out != nullptr) { *out = decoded; }
  return true;
}

bool MocapBallToPelvis(const MocapFrame& frame, const MocapBallConfig& cfg, Eigen::Vector3f* out,
                       std::string* reason)
{
  if (!frame.robot.tracking_valid || !frame.ball.tracking_valid) {
    return Fail(reason, mocap_ball_reason::kFrameNotDecoded);
  }
  // The decoder leaves a unit quaternion, but this function also refuses a frame built by hand:
  // an unusable orientation has no inverse, and inverting it would return a point in no frame.
  const std::array<double, 4>& q = frame.robot.orientation_xyzw;
  const double                 norm =
      std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (!std::isfinite(norm) || norm < 1e-6) {
    return Fail(reason, mocap_ball_reason::kQuaternionNorm);
  }

  // wxyz for Eigen, xyzw in the payload.  Dividing by the norm makes the conjugate the inverse.
  const Eigen::Quaterniond body_in_world(q[3] / norm, q[0] / norm, q[1] / norm, q[2] / norm);
  const Eigen::Vector3d p_ball(frame.ball.position_m[0], frame.ball.position_m[1],
                               frame.ball.position_m[2]);
  const Eigen::Vector3d p_body(frame.robot.position_m[0], frame.robot.position_m[1],
                               frame.robot.position_m[2]);
  const Eigen::Vector3d translation(cfg.translation_body_origin_in_pelvis_m[0],
                                   cfg.translation_body_origin_in_pelvis_m[1],
                                   cfg.translation_body_origin_in_pelvis_m[2]);

  // R_body_in_world^T applied as the conjugate of the unit quaternion: the vector from the body to
  // the ball, in the body's own axes.  Then the measured mounting rotation and offset.
  const Eigen::Vector3d in_body  = body_in_world.conjugate() * (p_ball - p_body);
  const Eigen::Vector3d in_pelvis = RotationBodyToPelvis(cfg) * in_body + translation;
  if (!in_pelvis.allFinite()) { return Fail(reason, mocap_ball_reason::kNonFiniteValue); }
  if (out != nullptr) { *out = in_pelvis.cast<float>(); }
  return true;
}

bool ValidateRotationMatrix(const Eigen::Matrix3d& rotation, std::string* reason)
{
  const Eigen::Matrix3d deviation = rotation * rotation.transpose() - Eigen::Matrix3d::Identity();
  if (!rotation.allFinite() || deviation.cwiseAbs().maxCoeff() > 1e-6) {
    return Fail(reason, mocap_ball_reason::kConfigRotationNotOrthonormal);
  }
  // A reflection maps a right-handed frame to a left-handed one: the same silence, one sign away.
  if (rotation.determinant() <= 0.0) {
    return Fail(reason, mocap_ball_reason::kConfigRotationNegativeDeterminant);
  }
  return true;
}

bool ValidateMocapConfig(const MocapBallConfig& cfg, std::string* reason)
{
  // An empty name matches no rigid body in any payload, so the source would refuse every frame at
  // message rate.  Refuse the config instead, where the operator can see why.
  if (cfg.robot_body.empty() || cfg.ball_body.empty()) {
    return Fail(reason, mocap_ball_reason::kConfigEmptyName);
  }
  // ONE name for both bodies is worse than an empty one: both lookups hit the same body, so
  // `p_ball - p_body` is zero and every sample is exactly the translation - a stationary ball the
  // actor reads as a real measurement, with nothing in the payload to reveal it.
  if (cfg.robot_body == cfg.ball_body) {
    return Fail(reason, mocap_ball_reason::kConfigSameBody);
  }
  if (!std::isfinite(cfg.capture_offset_s) ||
      std::fabs(cfg.capture_offset_s) > kMaxCaptureOffsetS) {
    return Fail(reason, mocap_ball_reason::kConfigNonFinite);
  }
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (!std::isfinite(cfg.rotation_body_to_pelvis_rpy_deg[axis]) ||
        !std::isfinite(cfg.translation_body_origin_in_pelvis_m[axis])) {
      return Fail(reason, mocap_ball_reason::kConfigNonFinite);
    }
  }

  // The rotation the adapter will actually use, not the values it was given: the finiteness check
  // above is what makes this meaningful, because the rpy helper degrades to the IDENTITY
  // quaternion on a non-finite angle and the checks below would then pass on a zero rotation.
  return ValidateRotationMatrix(RotationBodyToPelvis(cfg), reason);
}

}  // namespace x2::d5
