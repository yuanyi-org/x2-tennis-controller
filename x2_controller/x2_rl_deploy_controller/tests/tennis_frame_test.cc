// ROS-free tests for the camera -> pelvis -> plate transform (tennis_frame.h).
//
// The package's existing style is used: the shared assertion macros of tests/test_support.h and a
// hand-written main that counts failures.
//
// The numeric expectations are not re-derived here from the module. They come from two
// independent oracles, and each block below names the one it uses:
//
//   1. MuJoCo, on the exported TRAINING scene
//      `x2_references/x2_tennis/model/scene.xml` (the same assembly the mjlab tennis task builds
//      from tennis_constants.py).  The joint configuration is set by name, `mj_forward` runs, and
//      the pelvis / head_pitch_link / right_wrist_roll_link / tennis_racket poses are read from
//      `data.xpos` / `data.xquat` and expressed in the pelvis frame.  The expected ball position
//      is then the training formula itself, `R_racket^T * (p_ball - p_racket) - FACE_SITE_POS`,
//      evaluated in MuJoCo's world frame.  This checks the model indices, the hinge order and the
//      racket chain against the model training uses, not against this implementation.
//   2. NumPy/SciPy, for the two quantities the scene does not contain: the URDF camera mount
//      (rpy -> quaternion by R = Rz(yaw)*Ry(pitch)*Rx(roll)) and its composition with the head
//      pitch pose read from MuJoCo.
//
// The zero-angle pelvis->head_pitch_link value is also asserted against the live-TF-verified
// figure (v1.3.0, 0.0000 mm agreement), so the test fails if the FK drifts, not only if it
// disagrees with itself.
//
// The frame-dispatch block is different in kind: it asserts an identity, not a measured number.  A
// `kPelvisBody` sample must come back unchanged and must convert with no camera-chain hinge at all,
// and a `kCameraOptical` sample must give exactly the camera-chain call the dispatcher forwards to,
// so the dispatch cannot introduce an answer of its own.

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "test_support.h"
#include "x2_rl_deploy_controller/tennis_frame.h"

using x2_test::g_assertions;
using x2_test::g_failures;

#define CHECK_NEAR(actual, expected, tolerance) X2_TEST_CHECK_NEAR_WITH_TOLERANCE_17G(actual, expected, tolerance)

namespace
{

using x2::kinematics::NamedJointValue;
using x2::tennis::RigidPose;

/// The twelve hinges the two chains need, at the angles of one test configuration.  A hinge that
/// is not on either chain (`left_shoulder_pitch_joint`) is included on purpose: a caller passes
/// every measured hinge and the module must ignore the ones it does not need.
struct JointConfiguration
{
  const char* name;
  float       value;
};

/// All twelve chain hinges at zero, plus one hinge off both chains.
const JointConfiguration kZeroJoints[] = {
    {"waist_yaw_joint", 0.0F},
    {"waist_pitch_joint", 0.0F},
    {"waist_roll_joint", 0.0F},
    {"head_yaw_joint", 0.0F},
    {"head_pitch_joint", 0.0F},
    {"right_shoulder_pitch_joint", 0.0F},
    {"right_shoulder_roll_joint", 0.0F},
    {"right_shoulder_yaw_joint", 0.0F},
    {"right_elbow_joint", 0.0F},
    {"right_wrist_yaw_joint", 0.0F},
    {"right_wrist_pitch_joint", 0.0F},
    {"right_wrist_roll_joint", 0.0F},
    {"left_shoulder_pitch_joint", 0.0F},
};

/// The same twelve hinges at a configuration that exercises every chain link and every hinge
/// axis, so a swapped sign or a skipped body cannot pass.
const JointConfiguration kMixedJoints[] = {
    {"waist_yaw_joint", 0.10F},
    {"waist_pitch_joint", -0.20F},
    {"waist_roll_joint", 0.05F},
    {"head_yaw_joint", 0.15F},
    {"head_pitch_joint", -0.12F},
    {"right_shoulder_pitch_joint", 0.30F},
    {"right_shoulder_roll_joint", -0.25F},
    {"right_shoulder_yaw_joint", 0.20F},
    {"right_elbow_joint", 0.60F},
    {"right_wrist_yaw_joint", 0.10F},
    {"right_wrist_pitch_joint", -0.15F},
    {"right_wrist_roll_joint", 0.40F},
    {"left_shoulder_pitch_joint", -0.30F},
};

std::vector<NamedJointValue> Joints(const JointConfiguration* entries, std::size_t count)
{
  std::vector<NamedJointValue> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    NamedJointValue entry;
    entry.name = entries[i].name;
    entry.value = entries[i].value;
    out.push_back(entry);
  }
  return out;
}

template <std::size_t N>
std::vector<NamedJointValue> Joints(const JointConfiguration (&entries)[N])
{
  return Joints(entries, N);
}

Eigen::Vector3f Vec(float x, float y, float z) { return Eigen::Vector3f(x, y, z); }

/// Quaternion comparison that ignores the sign: q and -q are the same rotation.
void CheckQuaternion(const Eigen::Quaternionf& actual, double w, double x, double y, double z,
                     double tolerance)
{
  const double candidates[2] = {1.0, -1.0};
  double best = std::numeric_limits<double>::infinity();
  for (const double sign : candidates) {
    const double deviation =
        std::max(std::max(std::fabs(actual.w() - sign * w), std::fabs(actual.x() - sign * x)),
                 std::max(std::fabs(actual.y() - sign * y), std::fabs(actual.z() - sign * z)));
    best = std::min(best, deviation);
  }
  CHECK_NEAR(best, 0.0, tolerance);
}

void CheckPosition(const Eigen::Vector3f& actual, double x, double y, double z, double tolerance)
{
  CHECK_NEAR(actual.x(), x, tolerance);
  CHECK_NEAR(actual.y(), y, tolerance);
  CHECK_NEAR(actual.z(), z, tolerance);
}

// ---------------------------------------------------------------- URDF rpy -------------------

void CheckUrdfRpy()
{
  // rpy -> quaternion is the fixed-axis composition R = Rz(yaw) * Ry(pitch) * Rx(roll).  The
  // expected values come from NumPy/SciPy: Rotation.from_euler('z', yaw) * ... * Rotation
  // .from_euler('x', roll), i.e. an implementation that shares no code with this module.
  {
    const Eigen::Quaternionf identity = x2::tennis::urdf_rpy_to_quaternion(0.0, 0.0, 0.0);
    CheckQuaternion(identity, 1.0, 0.0, 0.0, 0.0, 1e-9);
  }
  {
    // A pure roll of +pi/2 is a rotation about +x: (cos 45, sin 45, 0, 0).
    const Eigen::Quaternionf quaternion =
        x2::tennis::urdf_rpy_to_quaternion(1.5708, 0.0, 0.0);
    CheckQuaternion(quaternion, 0.707105483, 0.707108080, 0.0, 0.0, 1e-7);
  }
  {
    // A pure yaw of +pi/2 is a rotation about +z: (cos 45, 0, 0, sin 45).  Together with the roll
    // case above it pins which argument is which.
    const Eigen::Quaternionf quaternion =
        x2::tennis::urdf_rpy_to_quaternion(0.0, 0.0, 1.5708);
    CheckQuaternion(quaternion, 0.707105483, 0.0, 0.0, 0.707108080, 1e-7);
  }
  {
    // An asymmetric triple, so the ORDER of the three rotations is checked and not only their
    // axes: swapping roll and yaw would change this quaternion.
    const Eigen::Quaternionf quaternion = x2::tennis::urdf_rpy_to_quaternion(0.1, 0.2, 0.3);
    CheckQuaternion(quaternion, 0.983347443, 0.034270799, 0.106020511, 0.143572175, 1e-7);
  }
  {
    // Non-finite angles are refused rather than propagated: the identity is returned, never a NaN.
    const Eigen::Quaternionf quaternion = x2::tennis::urdf_rpy_to_quaternion(
        std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0);
    CheckQuaternion(quaternion, 1.0, 0.0, 0.0, 0.0, 1e-9);
  }
}

// ---------------------------------------------------------------- pelvis -> head pitch --------

void CheckPelvisToHeadPitch()
{
  // The live-TF-verified value: v1.3.0 agrees with the robot's own TF to 0.0000 mm at zero joint
  // angles.  A change here means the model table or the walk changed, not that the constant
  // should be edited to match.
  const std::vector<NamedJointValue> joints = Joints(kZeroJoints);
  std::string reason;
  RigidPose head_pitch;
  CHECK(x2::tennis::head_pitch_pose_in_pelvis(joints, &head_pitch, &reason));
  CheckPosition(head_pitch.position, 0.008348, 0.0, 0.553368, 1e-6);
  // Zero joint angles leave every body of the chain unrotated.
  CheckQuaternion(head_pitch.orientation_wxyz, 1.0, 0.0, 0.0, 0.0, 1e-6);

  // MuJoCo, same configuration: pelvis -> head_pitch_link is (0.00834773, 0, 0.5533676) m.
  CheckPosition(head_pitch.position, 0.00834773, 0.0, 0.5533676, 1e-5);

  // Only the five hinges on the head chain are needed: the module must not demand the arm.
  std::vector<NamedJointValue> head_only;
  for (const char* name : {"waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
                           "head_yaw_joint", "head_pitch_joint"}) {
    head_only.push_back(NamedJointValue{name, 0.0F});
  }
  RigidPose from_head_only;
  CHECK(x2::tennis::head_pitch_pose_in_pelvis(head_only, &from_head_only, &reason));
  CheckPosition(from_head_only.position, 0.00834773, 0.0, 0.5533676, 1e-5);
}

// ---------------------------------------------------------------- plate geometry --------------

/// Zero joint angles.  MuJoCo scene.xml: the plate's top-surface centre in the pelvis frame is
/// (0.42822484, -0.29577013, -0.07606599) with the racket axes (0.777146914, 0.629319210,
/// 4.8459e-05, -5.9841e-05) wxyz.
void CheckPlateAtZero()
{
  const std::vector<NamedJointValue> joints = Joints(kZeroJoints);
  std::string reason;
  RigidPose plate;
  CHECK(x2::tennis::plate_pose_in_pelvis(joints, &plate, &reason));
  CheckPosition(plate.position, 0.42822484, -0.29577013, -0.07606599, 1e-5);
  CheckQuaternion(plate.orientation_wxyz, 0.777146914, 0.629319210, 0.000048459, -0.000059841,
                  1e-5);
  // The plate frame is a rigid frame, not a scaled one.
  CHECK_NEAR(plate.orientation_wxyz.norm(), 1.0, 1e-6);

  // A ball at the centre of the plate's top surface is the plate frame's origin.  The 515 mm
  // between the racket body origin and that centre is the distance a wrong convention shifts
  // every observation by, so it is asserted here and again off-centre in CheckPlateConvention.
  RigidPose wrist;
  CHECK(x2::tennis::right_wrist_roll_pose_in_pelvis(joints, &wrist, &reason));
  Eigen::Vector3f out;
  CHECK(x2::tennis::pelvis_point_to_plate(plate.position, Eigen::Quaternionf::Identity(), wrist,
                                          &out, &reason));
  CheckPosition(out, 0.0, 0.0, 0.0, 1e-6);
}

/// The real assertions of the plate convention: build ball positions from the PLATE pose, then
/// require the module to give back the plate-frame coordinates they were built from.  A ball
/// resting on the strings reads +0.0327 m along the plate normal, the ITF ball radius.
void CheckPlateConvention(const std::vector<NamedJointValue>& joints, double x_expected_origin,
                          double y_expected_origin, double z_expected_origin)
{
  std::string reason;
  RigidPose wrist;
  RigidPose plate;
  CHECK(x2::tennis::right_wrist_roll_pose_in_pelvis(joints, &wrist, &reason));
  CHECK(x2::tennis::plate_pose_in_pelvis(joints, &plate, &reason));

  const Eigen::Vector3f normal = plate.orientation_wxyz * Vec(0.0F, 0.0F, 1.0F);
  const Eigen::Vector3f shaft = plate.orientation_wxyz * Vec(1.0F, 0.0F, 0.0F);
  const Eigen::Vector3f across = plate.orientation_wxyz * Vec(0.0F, 1.0F, 0.0F);

  // (a) the top-surface centre maps to the origin.
  {
    Eigen::Vector3f out;
    CHECK(x2::tennis::pelvis_point_to_plate(plate.position, Eigen::Quaternionf::Identity(), wrist,
                                            &out, &reason));
    CheckPosition(out, 0.0, 0.0, 0.0, 1e-6);
  }
  // (b) a ball one radius along the plate normal reads (0, 0, +0.0327): the resting-ball
  // convention the reward and the actor were trained with.
  {
    Eigen::Vector3f out;
    CHECK(x2::tennis::pelvis_point_to_plate(plate.position + normal * 0.0327F,
                                            Eigen::Quaternionf::Identity(), wrist, &out, &reason));
    CheckPosition(out, 0.0, 0.0, 0.0327, 1e-6);
  }
  // (c) an off-centre ball keeps the plate axes: 50 mm along the shaft, -20 mm across it, 110 mm
  // along the normal.  This is the assertion that catches a FACE_SITE_POS subtraction applied in
  // the wrong frame or at the wrong point of the expression.
  {
    const Eigen::Vector3f ball =
        plate.position + shaft * 0.05F + across * -0.02F + normal * 0.11F;
    Eigen::Vector3f out;
    CHECK(x2::tennis::pelvis_point_to_plate(ball, Eigen::Quaternionf::Identity(), wrist, &out,
                                            &reason));
    CheckPosition(out, 0.05, -0.02, 0.11, 1e-6);
  }
  // (d) round trip: the pelvis origin expressed in the plate frame, from MuJoCo.
  {
    Eigen::Vector3f out;
    CHECK(x2::tennis::pelvis_point_to_plate(Eigen::Vector3f::Zero(),
                                            Eigen::Quaternionf::Identity(), wrist, &out, &reason));
    CheckPosition(out, x_expected_origin, y_expected_origin, z_expected_origin, 1e-5);
  }
}

// ---------------------------------------------------------------- camera optical frame -------

void CheckCameraOpticalFrame()
{
  const std::vector<NamedJointValue> joints = Joints(kZeroJoints);
  std::string reason;
  RigidPose camera;
  CHECK(x2::tennis::camera_pose_in_pelvis(joints, &camera, &reason));
  // NumPy: head_pitch_link at zero angles is (0.00834773, 0, 0.5533676) with an identity
  // orientation, so the mount adds its own xyz (0.067995, 0.029784, 0.05) unchanged.
  CheckPosition(camera.position, 0.076342730, 0.029784000, 0.603367600, 1e-6);
  CheckQuaternion(camera.orientation_wxyz, 0.499197524, -0.499199357, 0.500801196, -0.500799357,
                  1e-6);

  // The mount is optical-aligned: +z forward, +x right, +y down, to within 0.18 deg of yaw.  The
  // three optical axes are the three unit points pushed through the same transform, so this is
  // also the assertion that the point transform uses the camera orientation and not only its
  // position.
  Eigen::Vector3f along_x;
  Eigen::Vector3f along_y;
  Eigen::Vector3f along_z;
  CHECK(x2::tennis::camera_point_to_pelvis(Vec(1.0F, 0.0F, 0.0F), joints, &along_x, &reason));
  CHECK(x2::tennis::camera_point_to_pelvis(Vec(0.0F, 1.0F, 0.0F), joints, &along_y, &reason));
  CHECK(x2::tennis::camera_point_to_pelvis(Vec(0.0F, 0.0F, 1.0F), joints, &along_z, &reason));
  const Eigen::Vector3f axis_x = along_x - camera.position;
  const Eigen::Vector3f axis_y = along_y - camera.position;
  const Eigen::Vector3f axis_z = along_z - camera.position;
  // Forward is the pelvis +x axis, right is the pelvis -y axis, down is the pelvis -z axis.
  CHECK(axis_z.dot(Eigen::Vector3f::UnitX()) > 0.9999F);
  CHECK(axis_x.dot(-Eigen::Vector3f::UnitY()) > 0.9999F);
  CHECK(axis_y.dot(-Eigen::Vector3f::UnitZ()) > 0.9999F);
  // And they are orthonormal, so no axis is silently scaled or sheared.
  CHECK_NEAR(axis_x.norm(), 1.0, 1e-6);
  CHECK_NEAR(axis_y.norm(), 1.0, 1e-6);
  CHECK_NEAR(axis_z.norm(), 1.0, 1e-6);
  CHECK_NEAR(axis_x.dot(axis_y), 0.0, 1e-6);
  CHECK_NEAR(axis_x.dot(axis_z), 0.0, 1e-6);
  CHECK_NEAR(axis_y.dot(axis_z), 0.0, 1e-6);
  // The residual yaw of the mount is -0.0032 rad: right is very nearly -y, and the tiny x
  // component has the sign of that residual.  1e-5 is the float resolution of a composed pair of
  // rotations here, not a tuning knob: a real axis mistake is off by several percent.
  CheckPosition(axis_x, -0.003203668, -0.999994868, 0.0, 1e-5);
  CheckPosition(axis_z, 0.999994868, -0.003203668, 0.0, 1e-5);

  // A ball one metre down the camera's optical axis lands 1 m in front of the camera.
  const Eigen::Vector3f p_camera = Vec(0.0F, 0.0F, 1.0F);
  Eigen::Vector3f p_pelvis;
  CHECK(x2::tennis::camera_point_to_pelvis(p_camera, joints, &p_pelvis, &reason));
  const Eigen::Vector3f expected_front = camera.position + axis_z;
  CheckPosition(p_pelvis, expected_front.x(), expected_front.y(), expected_front.z(), 1e-6);
}

// ---------------------------------------------------------------- mixed configuration --------

void CheckMixedConfiguration()
{
  const std::vector<NamedJointValue> joints = Joints(kMixedJoints);
  std::string reason;
  RigidPose head_pitch;
  RigidPose camera;
  RigidPose wrist;
  RigidPose plate;
  CHECK(x2::tennis::head_pitch_pose_in_pelvis(joints, &head_pitch, &reason));
  CHECK(x2::tennis::camera_pose_in_pelvis(joints, &camera, &reason));
  CHECK(x2::tennis::right_wrist_roll_pose_in_pelvis(joints, &wrist, &reason));
  CHECK(x2::tennis::plate_pose_in_pelvis(joints, &plate, &reason));

  // MuJoCo scene.xml, same joint configuration, expressed in the pelvis frame.
  CheckPosition(head_pitch.position, -0.06850789, -0.02688022, 0.54659877, 1e-5);
  CheckQuaternion(head_pitch.orientation_wxyz, 0.97882584, 0.02991449, -0.15937389, 0.12492022,
                  1e-5);
  CheckPosition(wrist.position, -0.15582931, -0.37878554, 0.08017489, 1e-5);
  CheckQuaternion(wrist.orientation_wxyz, 0.94879447, -0.01338817, 0.30784846, 0.06956387, 1e-5);
  CheckPosition(plate.position, 0.13376086, -0.33364284, -0.23979882, 1e-5);
  CheckQuaternion(plate.orientation_wxyz, 0.68036587, 0.66143214, 0.26687081, -0.16849265, 1e-5);
  // NumPy: the URDF mount composed with the MuJoCo head pitch pose above.
  CheckPosition(camera.position, -0.02888309, 0.01298175, 0.61625008, 1e-5);
  CheckQuaternion(camera.orientation_wxyz, 0.64593533, -0.45644184, 0.36325917, -0.49241362,
                  1e-5);

  // The same training-formula assertion as at zero angles, now with every chain link rotated.
  CheckPlateConvention(joints, -0.20635114, 0.13913745, -0.35323217);
}

// ---------------------------------------------------------------- convenience call ------------

void CheckConvenienceCall()
{
  const std::vector<std::vector<NamedJointValue>> configurations = {Joints(kZeroJoints),
                                                                   Joints(kMixedJoints)};
  for (const std::vector<NamedJointValue>& joints : configurations) {
    std::string reason;
    RigidPose wrist;
    CHECK(x2::tennis::right_wrist_roll_pose_in_pelvis(joints, &wrist, &reason));
    const Eigen::Vector3f camera_points[3] = {Vec(0.0F, 0.0F, 1.0F), Vec(0.1F, -0.2F, 2.5F),
                                              Vec(-0.05F, 0.3F, 0.4F)};
    for (const Eigen::Vector3f& p_camera : camera_points) {
      Eigen::Vector3f composed;
      CHECK(x2::tennis::camera_point_to_plate(p_camera, joints, &composed, &reason));
      // The convenience call must be exactly the two steps it names, so no stage-2 caller can
      // get a different answer from the pieces.
      Eigen::Vector3f p_pelvis;
      Eigen::Vector3f stepwise;
      CHECK(x2::tennis::camera_point_to_pelvis(p_camera, joints, &p_pelvis, &reason));
      CHECK(x2::tennis::pelvis_point_to_plate(p_pelvis, Eigen::Quaternionf::Identity(), wrist,
                                              &stepwise, &reason));
      CheckPosition(composed, stepwise.x(), stepwise.y(), stepwise.z(), 1e-6);
    }
  }
}

// ---------------------------------------------------------------- frame dispatch ----------------

/// A ball sample declares the frame it is in, and `ball_point_to_pelvis`/`ball_point_to_plate` are
/// the only place that dispatches on it.  The assertions below are the two properties the dispatch
/// must have: a `kPelvisBody` sample is the point unchanged and needs no camera-chain hinge at all,
/// and a `kCameraOptical` sample gives exactly the result of the camera-chain call it forwards to,
/// so no caller can get a third answer from the same sample.
void CheckBallFrameDispatch()
{
  const std::vector<NamedJointValue> joints = Joints(kMixedJoints);
  // The right arm chain only: the waist hinges and the whole arm, WITHOUT the two head hinges the
  // camera chain needs.  A pelvis-frame sample must convert with this set, which is the assertion
  // that it never touches the camera mount or the head kinematics.
  std::vector<NamedJointValue> arm_only;
  for (const NamedJointValue& entry : joints) {
    if (entry.name != "head_yaw_joint" && entry.name != "head_pitch_joint") {
      arm_only.push_back(entry);
    }
  }
  const std::vector<NamedJointValue> no_joints;
  std::string reason;
  RigidPose wrist;
  CHECK(x2::tennis::right_wrist_roll_pose_in_pelvis(joints, &wrist, &reason));

  const Eigen::Vector3f samples[3] = {Vec(0.0F, 0.0F, 0.0F), Vec(0.11F, -0.22F, 0.33F),
                                      Vec(-0.4F, 0.05F, 1.7F)};
  for (const Eigen::Vector3f& sample : samples) {
    // (a) The pelvis frame: unchanged, bit for bit, and with no hinge supplied at all.
    Eigen::Vector3f pelvis;
    CHECK(x2::tennis::ball_point_to_pelvis(sample, x2::d5::BallFrame::kPelvisBody, no_joints,
                                           &pelvis, &reason));
    CheckPosition(pelvis, sample.x(), sample.y(), sample.z(), 0.0);

    // (b) The camera frame is exactly the existing chain, so the dispatch adds no arithmetic of
    // its own to the path the stereo source already used.
    Eigen::Vector3f from_camera;
    Eigen::Vector3f camera_reference;
    CHECK(x2::tennis::ball_point_to_pelvis(sample, x2::d5::BallFrame::kCameraOptical, joints,
                                           &from_camera, &reason));
    CHECK(x2::tennis::camera_point_to_pelvis(sample, joints, &camera_reference, &reason));
    CheckPosition(from_camera, camera_reference.x(), camera_reference.y(), camera_reference.z(),
                  0.0);

    // (c) The plate dispatcher: a camera-frame sample is exactly `camera_point_to_plate`.
    Eigen::Vector3f plate_from_camera;
    Eigen::Vector3f plate_reference;
    CHECK(x2::tennis::ball_point_to_plate(sample, x2::d5::BallFrame::kCameraOptical, joints,
                                          &plate_from_camera, &reason));
    CHECK(x2::tennis::camera_point_to_plate(sample, joints, &plate_reference, &reason));
    CheckPosition(plate_from_camera, plate_reference.x(), plate_reference.y(),
                  plate_reference.z(), 0.0);

    // (d) A pelvis-frame sample composes pelvis -> plate ONLY: it converts with the arm chain
    // without the head hinges, and the result is the two-step composition the caller would write.
    Eigen::Vector3f plate_from_pelvis;
    CHECK(x2::tennis::ball_point_to_plate(sample, x2::d5::BallFrame::kPelvisBody, arm_only,
                                          &plate_from_pelvis, &reason));
    Eigen::Vector3f stepwise;
    CHECK(x2::tennis::pelvis_point_to_plate(sample, Eigen::Quaternionf::Identity(), wrist,
                                            &stepwise, &reason));
    CheckPosition(plate_from_pelvis, stepwise.x(), stepwise.y(), stepwise.z(), 0.0);

    // The same arm-only set CANNOT serve the camera frame, which is what proves (d) skipped the
    // camera mount and the head hinges rather than quietly using them anyway.
    reason.clear();
    Eigen::Vector3f refused;
    CHECK(!x2::tennis::ball_point_to_plate(sample, x2::d5::BallFrame::kCameraOptical, arm_only,
                                           &refused, &reason));
    CHECK(reason.find("head_yaw_joint") != std::string::npos);
  }

  // (e) A non-finite value is not a measurement in any frame, so every dispatcher refuses it
  // before it can reach a chain.
  {
    const Eigen::Vector3f nonfinite[2] = {
        Vec(std::numeric_limits<float>::quiet_NaN(), 0.0F, 1.0F),
        Vec(0.0F, std::numeric_limits<float>::infinity(), 1.0F)};
    for (const Eigen::Vector3f& bad : nonfinite) {
      Eigen::Vector3f out;
      for (const x2::d5::BallFrame frame :
           {x2::d5::BallFrame::kCameraOptical, x2::d5::BallFrame::kPelvisBody}) {
        reason.clear();
        CHECK(!x2::tennis::ball_point_to_pelvis(bad, frame, joints, &out, &reason));
        CHECK(reason.find("finite") != std::string::npos);
        reason.clear();
        CHECK(!x2::tennis::ball_point_to_plate(bad, frame, joints, &out, &reason));
        CHECK(reason.find("finite") != std::string::npos);
      }
    }
  }
}

// ---------------------------------------------------------------- refusals --------------------

void CheckRefusals()
{
  const std::vector<NamedJointValue> joints = Joints(kMixedJoints);
  std::string reason;
  RigidPose plate;
  CHECK(x2::tennis::plate_pose_in_pelvis(joints, &plate, &reason));
  const RigidPose untouched = plate;

  // A hinge the chain needs that the caller did not supply is refused, and named.
  {
    std::vector<NamedJointValue> missing;
    for (const NamedJointValue& entry : joints) {
      if (entry.name != "head_pitch_joint") { missing.push_back(entry); }
    }
    reason.clear();
    CHECK(!x2::tennis::camera_pose_in_pelvis(missing, &plate, &reason));
    CHECK(reason.find("head_pitch_joint") != std::string::npos);
    CHECK(reason.find("missing") != std::string::npos);
    CHECK(reason.rfind("x2 tennis frame: ", 0) == 0);
    // A refused call must not have written a partial pose.
    CheckPosition(plate.position, untouched.position.x(), untouched.position.y(),
                  untouched.position.z(), 0.0);
  }
  // A repeated hinge is ambiguous and is refused, and named.
  {
    std::vector<NamedJointValue> repeated = joints;
    repeated.push_back(NamedJointValue{"right_elbow_joint", 0.0F});
    reason.clear();
    CHECK(!x2::tennis::right_wrist_roll_pose_in_pelvis(repeated, &plate, &reason));
    CHECK(reason.find("right_elbow_joint") != std::string::npos);
    CHECK(reason.find("more than once") != std::string::npos);
  }
  // A non-finite hinge is refused, and named.
  {
    std::vector<NamedJointValue> nonfinite = joints;
    for (NamedJointValue& entry : nonfinite) {
      if (entry.name == "waist_yaw_joint") {
        entry.value = std::numeric_limits<float>::quiet_NaN();
      }
    }
    reason.clear();
    CHECK(!x2::tennis::head_pitch_pose_in_pelvis(nonfinite, &plate, &reason));
    CHECK(reason.find("waist_yaw_joint") != std::string::npos);
    CHECK(reason.find("not finite") != std::string::npos);
  }
  // A body that is not below the pelvis, and the pelvis itself, are refused.
  {
    reason.clear();
    CHECK(!x2::tennis::body_pose_in_pelvis(x2::tennis::kPelvisBodyIndex, joints, &plate, &reason));
    CHECK(!x2::tennis::body_pose_in_pelvis(0, joints, &plate, &reason));
    CHECK(!x2::tennis::body_pose_in_pelvis(33, joints, &plate, &reason));
  }
  // A non-finite camera point is refused.
  {
    Eigen::Vector3f out;
    reason.clear();
    CHECK(!x2::tennis::camera_point_to_pelvis(
        Vec(std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F), joints, &out, &reason));
    CHECK(reason.find("camera point") != std::string::npos);
    CHECK(!x2::tennis::camera_point_to_plate(
        Vec(0.0F, std::numeric_limits<float>::infinity(), 0.0F), joints, &out, &reason));
  }
  // A degenerate pelvis orientation is refused rather than normalized into a rotation.
  {
    Eigen::Vector3f out;
    reason.clear();
    CHECK(!x2::tennis::pelvis_point_to_plate(
        Eigen::Vector3f::Zero(), Eigen::Quaternionf(0, 0, 0, 0), untouched, &out, &reason));
    CHECK(reason.find("pelvis orientation") != std::string::npos);
    // A non-unit but usable quaternion is normalized, so a caller's rounded attitude still works.
    const Eigen::Quaternionf scaled(2.0F, 0.0F, 0.0F, 0.0F);
    CHECK(x2::tennis::pelvis_point_to_plate(Eigen::Vector3f::Zero(), scaled, untouched, &out,
                                            &reason));
  }
  // A null reason pointer is usable.
  {
    Eigen::Vector3f out;
    CHECK(x2::tennis::camera_point_to_plate(Eigen::Vector3f::Zero(), joints, &out, nullptr));
  }
}

}  // namespace

int main()
{
  CheckUrdfRpy();
  CheckPelvisToHeadPitch();
  CheckPlateAtZero();
  CheckPlateConvention(Joints(kZeroJoints), -0.42824576, 0.13583272, -0.27349143);
  CheckCameraOpticalFrame();
  CheckMixedConfiguration();
  CheckConvenienceCall();
  CheckBallFrameDispatch();
  CheckRefusals();

  std::printf("x2 tennis frame tests: assertions=%d failures=%d\n", g_assertions, g_failures);
  return g_failures == 0 ? 0 : 1;
}
