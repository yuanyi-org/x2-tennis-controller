// Camera optical frame -> pelvis -> plate frame, from the measured hinge angles.
//
// ROS-free, ORT-free and MuJoCo-free: the model data is the package's generated table
// (`x2_body_table_generated.h`, resolved from x2_ultra.xml), and the walk below is the same one
// `x2_body_kinematics.cc` performs, restricted to the one chain a caller asks for:
//
//   pose[b] = pose[parent] * ( offset[b], local_quat[b] * hinge(axis[j], q[j]) )
//
// The offset of body b is applied with the PARENT's orientation, because a hinge anchor sits at
// its own body origin (`jnt_pos` is zero for every hinge in this model) and a joint rotation
// therefore never moves that origin.  Only the fixed mount and the two racket transforms add a
// translation the joint angles do not determine.

#include "x2_rl_deploy_controller/tennis_frame.h"

#include <cmath>
#include <cstddef>

#include "x2_rl_deploy_controller/x2_body_table_generated.h"

namespace x2::tennis
{
namespace
{

namespace table = x2::kinematics::table;

// The named indices this module documents are properties of the generated table, so they are
// checked while compiling: a regenerated table that reorders the bodies cannot repoint them
// silently.
constexpr bool BodyNamed(int index, const char* name)
{
  if (index < 0 || index >= table::kBodyCount) return false;
  const char* const candidate = table::kBodies[index].name;
  for (std::size_t i = 0;; ++i) {
    if (candidate[i] != name[i]) return false;
    if (candidate[i] == '\0') return true;
  }
}

static_assert(BodyNamed(kPelvisBodyIndex, "pelvis"), "kPelvisBodyIndex is not the pelvis body");
static_assert(BodyNamed(kHeadYawBodyIndex, "head_yaw_link"),
              "kHeadYawBodyIndex is not head_yaw_link");
static_assert(BodyNamed(kHeadPitchBodyIndex, "head_pitch_link"),
              "kHeadPitchBodyIndex is not head_pitch_link");
static_assert(BodyNamed(kRightWristRollBodyIndex, "right_wrist_roll_link"),
              "kRightWristRollBodyIndex is not right_wrist_roll_link");
static_assert(table::kBodies[kHeadPitchBodyIndex].parent == kHeadYawBodyIndex,
              "head_pitch_link is not a child of head_yaw_link in the generated table");
static_assert(table::kBodies[kHeadPitchBodyIndex].joint == kHeadPitchJointIndex,
              "kHeadPitchJointIndex does not drive head_pitch_link");
static_assert(table::kBodies[kRightWristRollBodyIndex].joint == kRightWristRollJointIndex,
              "kRightWristRollJointIndex does not drive right_wrist_roll_link");
static_assert(table::kRootBodyIndex == kPelvisBodyIndex,
              "the table's floating root is not the pelvis");

const char* const kReasonPrefix = "x2 tennis frame: ";

bool Fail(std::string* reason, const std::string& message)
{
  if (reason != nullptr) { *reason = std::string(kReasonPrefix) + message; }
  return false;
}

Eigen::Vector3f OffsetOf(const table::BodyDef& body)
{
  return Eigen::Vector3f(body.pos[0], body.pos[1], body.pos[2]);
}

Eigen::Quaternionf LocalOrientationOf(const table::BodyDef& body)
{
  return Eigen::Quaternionf(body.quat_wxyz[0], body.quat_wxyz[1], body.quat_wxyz[2],
                            body.quat_wxyz[3]);
}

Eigen::Quaternionf HingeRotation(const float axis[3], float angle)
{
  const Eigen::Vector3f vector(axis[0], axis[1], axis[2]);
  const float norm = vector.norm();
  if (!std::isfinite(norm) || norm < 1e-12F) { return Eigen::Quaternionf::Identity(); }
  return Eigen::Quaternionf(Eigen::AngleAxisf(angle, vector / norm));
}

/// One measured hinge of the model, looked up by its model joint name.
bool LookupHinge(const std::vector<x2::kinematics::NamedJointValue>& joint_positions, int joint,
                 float* value, std::string* reason)
{
  const char* const name = table::kJointNames[static_cast<std::size_t>(joint)];
  const x2::kinematics::NamedJointValue* found = nullptr;
  int matches = 0;
  for (const x2::kinematics::NamedJointValue& entry : joint_positions) {
    if (entry.name != name) { continue; }
    ++matches;
    found = &entry;
  }
  if (matches == 0) { return Fail(reason, std::string("joint '") + name + "' is missing"); }
  if (matches > 1) {
    return Fail(reason, std::string("joint '") + name + "' appears more than once");
  }
  if (!std::isfinite(found->value)) {
    return Fail(reason, std::string("joint '") + name + "' is not finite");
  }
  *value = found->value;
  return true;
}

/// One fixed transform of the training asset: a translation, and a wxyz quaternion that is
/// normalized here because the published values are unit only to about 1e-6.
RigidPose FixedTransform(double x, double y, double z, const Eigen::Quaternionf& orientation)
{
  RigidPose pose;
  pose.position =
      Eigen::Vector3f(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
  pose.orientation_wxyz = orientation.normalized();
  return pose;
}

RigidPose FixedTransform(const double xyz[3], const double quat_wxyz[4])
{
  return FixedTransform(xyz[0], xyz[1], xyz[2],
                        Eigen::Quaternionf(static_cast<float>(quat_wxyz[0]),
                                           static_cast<float>(quat_wxyz[1]),
                                           static_cast<float>(quat_wxyz[2]),
                                           static_cast<float>(quat_wxyz[3])));
}

/// `child` expressed in the frame of `parent`.
RigidPose Compose(const RigidPose& parent, const RigidPose& child)
{
  RigidPose out;
  out.position = parent.position + parent.orientation_wxyz * child.position;
  out.orientation_wxyz = (parent.orientation_wxyz * child.orientation_wxyz).normalized();
  return out;
}

Eigen::Vector3f FaceSite()
{
  return Eigen::Vector3f(static_cast<float>(kFaceSiteXyzM[0]),
                         static_cast<float>(kFaceSiteXyzM[1]),
                         static_cast<float>(kFaceSiteXyzM[2]));
}

/// The `racket_clamp` and `tennis_racket` chain, in this order, as mjlab declares it.
RigidPose RacketOnWrist()
{
  return Compose(FixedTransform(kClampXyzM, kClampQuatWxyz),
                 FixedTransform(kRacketXyzM, kRacketQuatWxyz));
}

/// The `tennis_racket` body pose from a wrist pose: the two fixed transforms only.  This is the
/// pose training calls the plate origin and orientation (`_plate_origin_and_quat`).
RigidPose RacketFromWrist(const RigidPose& wrist) { return Compose(wrist, RacketOnWrist()); }

/// The plate frame as a pose: the racket pose with the origin moved to the centre of the plate's
/// top surface.  The axes stay the `tennis_racket` body's axes.
RigidPose PlateFromRacket(const RigidPose& racket)
{
  RigidPose plate = racket;
  plate.position += plate.orientation_wxyz * FaceSite();
  return plate;
}

/// The ball centre in the plate frame, from a ball point and the RACKET pose in one shared frame.
///
/// Training's formula, literally (`plate_relative_ball_state`): rotate the vector from the racket
/// origin into the racket axes, THEN subtract FACE_SITE_POS.  Subtracting a vector that is already
/// expressed in the racket axes is what moves the origin from the racket body origin to the centre
/// of the plate's top surface, so the result is the plate-frame position the header defines.
Eigen::Vector3f BallInPlate(const Eigen::Vector3f& p_shared, const RigidPose& racket)
{
  return racket.orientation_wxyz.conjugate() * (p_shared - racket.position) - FaceSite();
}

bool Normalized(const Eigen::Quaternionf& quaternion, Eigen::Quaternionf* out)
{
  if (!quaternion.coeffs().allFinite()) { return false; }
  const float norm = quaternion.norm();
  if (!std::isfinite(norm) || norm < 1e-6F) { return false; }
  *out = Eigen::Quaternionf(quaternion.coeffs() / norm);
  return true;
}

}  // namespace

Eigen::Quaternionf urdf_rpy_to_quaternion(double roll, double pitch, double yaw)
{
  if (!std::isfinite(roll) || !std::isfinite(pitch) || !std::isfinite(yaw)) {
    return Eigen::Quaternionf::Identity();
  }
  const Eigen::Quaternionf about_x(
      Eigen::AngleAxisf(static_cast<float>(roll), Eigen::Vector3f::UnitX()));
  const Eigen::Quaternionf about_y(
      Eigen::AngleAxisf(static_cast<float>(pitch), Eigen::Vector3f::UnitY()));
  const Eigen::Quaternionf about_z(
      Eigen::AngleAxisf(static_cast<float>(yaw), Eigen::Vector3f::UnitZ()));
  return (about_z * about_y * about_x).normalized();
}

bool body_pose_in_pelvis(int body_index,
                         const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                         RigidPose* out, std::string* reason)
{
  if (body_index <= kPelvisBodyIndex || body_index >= table::kBodyCount) {
    return Fail(reason, "body index " + std::to_string(body_index) +
                            " is not a model body below the pelvis");
  }

  // The chain from the pelvis (exclusive) down to the requested body, root first.
  int chain[table::kBodyCount];
  int length = 0;
  for (int body = body_index; body != kPelvisBodyIndex;) {
    if (body <= kPelvisBodyIndex || body >= table::kBodyCount) {
      return Fail(reason, "body index " + std::to_string(body_index) +
                              " does not hang off the pelvis in the model table");
    }
    chain[length++] = body;
    body = table::kBodies[body].parent;
  }

  RigidPose pose;  // the pelvis frame itself: its origin and identity orientation
  for (int index = length - 1; index >= 0; --index) {
    const table::BodyDef& body = table::kBodies[chain[index]];
    pose.position += pose.orientation_wxyz * OffsetOf(body);
    pose.orientation_wxyz = (pose.orientation_wxyz * LocalOrientationOf(body)).normalized();
    if (body.joint >= 0) {
      float angle = 0.0F;
      if (!LookupHinge(joint_positions, body.joint, &angle, reason)) { return false; }
      pose.orientation_wxyz =
          (pose.orientation_wxyz * HingeRotation(table::kJoints[body.joint].axis, angle))
              .normalized();
    }
  }
  *out = pose;
  return true;
}

bool head_pitch_pose_in_pelvis(
    const std::vector<x2::kinematics::NamedJointValue>& joint_positions, RigidPose* out,
    std::string* reason)
{
  return body_pose_in_pelvis(kHeadPitchBodyIndex, joint_positions, out, reason);
}

bool camera_pose_in_pelvis(const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                           RigidPose* out, std::string* reason)
{
  RigidPose head_pitch;
  if (!head_pitch_pose_in_pelvis(joint_positions, &head_pitch, reason)) { return false; }
  const RigidPose mount =
      FixedTransform(kCameraMountXyzM[0], kCameraMountXyzM[1], kCameraMountXyzM[2],
                     urdf_rpy_to_quaternion(kCameraMountRpyRad[0], kCameraMountRpyRad[1],
                                         kCameraMountRpyRad[2]));
  *out = Compose(head_pitch, mount);
  return true;
}

bool right_wrist_roll_pose_in_pelvis(
    const std::vector<x2::kinematics::NamedJointValue>& joint_positions, RigidPose* out,
    std::string* reason)
{
  return body_pose_in_pelvis(kRightWristRollBodyIndex, joint_positions, out, reason);
}

bool plate_pose_in_pelvis(const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                          RigidPose* out, std::string* reason)
{
  RigidPose wrist;
  if (!right_wrist_roll_pose_in_pelvis(joint_positions, &wrist, reason)) { return false; }
  *out = PlateFromRacket(RacketFromWrist(wrist));
  return true;
}

bool camera_point_to_pelvis(const Eigen::Vector3f& p_camera_m,
                            const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                            Eigen::Vector3f* out_pelvis_m, std::string* reason)
{
  if (!p_camera_m.allFinite()) { return Fail(reason, "camera point is not finite"); }
  RigidPose camera;
  if (!camera_pose_in_pelvis(joint_positions, &camera, reason)) { return false; }
  *out_pelvis_m = camera.position + camera.orientation_wxyz * p_camera_m;
  return true;
}

bool pelvis_point_to_plate(const Eigen::Vector3f& p_pelvis_m,
                           const Eigen::Quaternionf& pelvis_quat_w, const RigidPose& wrist_pose,
                           Eigen::Vector3f* out_plate_m, std::string* reason)
{
  if (!p_pelvis_m.allFinite()) { return Fail(reason, "pelvis point is not finite"); }
  if (!wrist_pose.position.allFinite()) { return Fail(reason, "wrist position is not finite"); }
  Eigen::Quaternionf pelvis_wxyz;
  if (!Normalized(pelvis_quat_w, &pelvis_wxyz)) {
    return Fail(reason, "pelvis orientation is not a usable quaternion");
  }
  Eigen::Quaternionf wrist_wxyz;
  if (!Normalized(wrist_pose.orientation_wxyz, &wrist_wxyz)) {
    return Fail(reason, "wrist orientation is not a usable quaternion");
  }

  // `wrist_pose.orientation_wxyz` is the wrist in the world; the pelvis orientation brings it into
  // the pelvis frame, which is the frame the ball point and the wrist position already share.
  RigidPose wrist;
  wrist.position = wrist_pose.position;
  wrist.orientation_wxyz = (pelvis_wxyz.conjugate() * wrist_wxyz).normalized();
  *out_plate_m = BallInPlate(p_pelvis_m, RacketFromWrist(wrist));
  return true;
}

bool camera_point_to_plate(const Eigen::Vector3f& p_camera_m,
                           const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                           Eigen::Vector3f* out_plate_m, std::string* reason)
{
  Eigen::Vector3f p_pelvis;
  if (!camera_point_to_pelvis(p_camera_m, joint_positions, &p_pelvis, reason)) { return false; }
  RigidPose wrist;
  if (!right_wrist_roll_pose_in_pelvis(joint_positions, &wrist, reason)) { return false; }
  // Both chains come from the same joint measurement and stay in the pelvis frame, so the pelvis
  // orientation passed here is the identity by construction, not a guessed attitude.
  return pelvis_point_to_plate(p_pelvis, Eigen::Quaternionf::Identity(), wrist, out_plate_m,
                               reason);
}

bool ball_point_to_pelvis(const Eigen::Vector3f& p_m, x2::d5::BallFrame frame,
                          const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                          Eigen::Vector3f* out, std::string* reason)
{
  // The finiteness check is here, before the dispatch, so both frames refuse the same way: a
  // non-finite value is not a measurement in any frame.
  if (!p_m.allFinite()) { return Fail(reason, "ball point is not finite"); }
  if (frame == x2::d5::BallFrame::kPelvisBody) {
    // Already pelvis-relative.  No joint is read at all, which is the point: the camera mount and
    // the head and waist hinges do not belong to this sample's chain, and applying them would add
    // a transform the measurement never went through.
    *out = p_m;
    return true;
  }
  if (frame == x2::d5::BallFrame::kCameraOptical) {
    return camera_point_to_pelvis(p_m, joint_positions, out, reason);
  }
  // A frame this module does not know cannot be honoured, and a silently wrong measurement is
  // worse than a refusal the caller must handle.
  return Fail(reason, "ball point declares an unknown frame");
}

bool ball_point_to_plate(const Eigen::Vector3f& p_m, x2::d5::BallFrame frame,
                         const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                         Eigen::Vector3f* out, std::string* reason)
{
  Eigen::Vector3f p_pelvis;
  if (!ball_point_to_pelvis(p_m, frame, joint_positions, &p_pelvis, reason)) { return false; }
  RigidPose wrist;
  if (!right_wrist_roll_pose_in_pelvis(joint_positions, &wrist, reason)) { return false; }
  // Only the pelvis -> plate stage runs for BOTH frames: a pelvis-frame sample reaches the plate
  // without touching the camera mount, and a camera sample arrives here already in the pelvis
  // frame.  The pelvis orientation is the identity by construction, exactly as in
  // `camera_point_to_plate`, because both chains come from the same joint measurement.
  return pelvis_point_to_plate(p_pelvis, Eigen::Quaternionf::Identity(), wrist, out, reason);
}

}  // namespace x2::tennis
