#pragma once

// Ball position in the PLATE frame: the camera optical frame -> pelvis -> plate transform.
//
// Not every ball sample starts in the camera, though.  A motion-capture estimate is already in the
// pelvis body frame, so the conversions below are dispatched on the frame the sample declares
// (`ball_point_to_pelvis`/`ball_point_to_plate`), and only a camera-frame sample runs the mount and
// the head and waist hinges.  The chain descriptions below therefore apply to `kCameraOptical`.
//
// The tennis policy consumes one ball position per control tick, expressed in the plate frame
// exactly as the training task computes it.  On the robot the measurement arrives in the head
// stereo camera's optical frame, so it needs two fixed rigid transforms plus the measured joint
// angles:
//
//   camera_optical  --(fixed mount on head_pitch_link, URDF)-->  head_pitch_link
//   head_pitch_link --(head yaw/pitch, waist roll/pitch/yaw)-->  pelvis
//   pelvis          --(right arm chain, then the fixed clamp and racket)-->  tennis_racket
//
// Both chains hang off the pelvis, so the whole camera-to-plate transform is a function of the
// 31 measured hinge angles alone: no root pose, no estimator state, and no world frame appears
// anywhere in it.  That is why this module is ROS-free and takes no node, clock or TF buffer.
//
// FRAME CONTRACT (matches mjlab `plate_relative_ball_state`,
// src/mjlab/src/mjlab/tasks/velocity/mdp/observations.py).  The plate frame has the
// `tennis_racket` body's axes, its origin is the centre of the plate's TOP SURFACE, and a ball
// resting on the strings reads approximately (0, 0, +0.0327) m (the ITF ball radius).  Training
// computes
//
//   position = R_plate^T * (p_ball - p_racket_origin) - FACE_SITE_POS
//
// so FACE_SITE_POS is subtracted AFTER the rotation into the racket axes, not before.  The
// subtraction is a translation along the racket's own x (the shaft), 0.515 m long; doing it in
// the wrong frame or in the wrong order shifts every observation by that distance.
//
// GEOMETRY PROVENANCE
//   * Camera mount, fixed joint `stereo_head_front` on `head_pitch_link`, from
//     x2_references/agibot_x2_urdf/X2_URDF-v1.3.0/x2_ultra.urdf line 993.
//   * Plate chain, from mjlab `tennis_constants.py` (CLAMP_POS/CLAMP_QUAT, RACKET_POS/
//     RACKET_QUAT, FACE_SITE_POS), in the order right_wrist_roll_link -> racket_clamp ->
//     tennis_racket.
//   * Body and joint indices, from the package's generated model table
//     `x2_body_table_generated.h` (33 bodies, 31 hinges).  They are named constants below and
//     are checked against the table's body and joint names in the implementation file, so a
//     regenerated table cannot silently repoint them.
//
// Units are metres and radians.  Scalars and vectors are float, the way the package's existing
// forward kinematics (`x2_body_kinematics.h`) works; the fixed constants are kept in double as
// they are published and converted once, so a constant is never rounded twice.
//
// Every function refuses rather than guesses: a non-finite input, a hinge the chains need that
// the caller did not supply, a repeated hinge, or an orientation that is not normalisable is
// reported through `reason` and leaves the output unchanged.

#include <array>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

// For `BallFrame`: a sample declares which frame it is in, and this module is the only place that
// knows a sample may already be pelvis-relative.  This header is ROS-free - it only forward-
// declares `rclcpp::Node` - so including it keeps every transform test node-free.
#include "x2_rl_deploy_controller/ball_observation_provider.h"
#include "x2_rl_deploy_controller/x2_body_kinematics.h"  // NamedJointValue

namespace x2::tennis
{

/// One rigid pose: a position in metres and a wxyz orientation, in one named frame.
struct RigidPose
{
  Eigen::Vector3f    position{0.0F, 0.0F, 0.0F};
  Eigen::Quaternionf orientation_wxyz{1.0F, 0.0F, 0.0F, 0.0F};
};

// ---------------------------------------------------------------- model indices -------------
//
// Indices into the generated model table (`x2_body_table_generated.h`).  The pelvis is the
// floating root (table index 1, the body the free joint moves), so the pelvis FRAME is the
// reference frame of every pose this module returns; table index 0 is the MuJoCo world body and
// is never used here.

/// `pelvis`: the root body, and this module's reference frame.
inline constexpr int kPelvisBodyIndex = 1;
/// `head_yaw_link`: parent of the head pitch link.
inline constexpr int kHeadYawBodyIndex = 31;
/// `head_pitch_link`: the camera mount's parent link.
inline constexpr int kHeadPitchBodyIndex = 32;
/// `head_pitch_joint`: hinge `head_pitch_link` carries (axis +y in its own frame).
inline constexpr int kHeadPitchJointIndex = 30;
/// `right_wrist_roll_link`: the last arm link; the plate chain hangs off it.
inline constexpr int kRightWristRollBodyIndex = 30;
/// `right_wrist_roll_joint`: hinge `right_wrist_roll_link` carries (axis +x).
inline constexpr int kRightWristRollJointIndex = 28;

// ---------------------------------------------------------------- fixed geometry -------------

/// `stereo_head_front` fixed joint on `head_pitch_link`: offset in the head pitch frame [m].
/// URDF v1.3.0, x2_ultra.urdf line 993.  This is the APPROVED nominal mount, and it is a prior
/// value, not a calibration: two other numbers exist for the same camera and must not be adopted
/// silently.  x2_references/agibot_x2_urdf/X2_URDF-v1.4.0/X2-Ultra.urdf moves it to
/// (0.066348, -0.002750, 0.050000) / (-1.5708, 0, -1.5708), and the training task's own
/// `tennis_constants.CAMERA_MOUNT_XYZ` (the vendor `camera_mount_162.json`) is
/// (0.05058, 0.03013, 0.032504) / (-1.5903, 0.0087267, -1.5709).  The spread is about 25 mm and
/// 1.2 deg, which is 20 mm of ball position at 1 m.  See
/// ESS/x2/docs/operator/TENNIS-CAMERA-CALIBRATION.md (job B) for the hand-eye procedure meant to
/// replace these numbers.
inline constexpr double kCameraMountXyzM[3] = {0.067995, 0.029784, 0.05};
/// The same joint's rpy [rad], fixed-axis roll-pitch-yaw.  The frame is already optical
/// (+x right, +y down, +z forward) apart from 0.18 deg of residual yaw (-1.574 against -pi/2).
inline constexpr double kCameraMountRpyRad[3] = {-1.5708, 0.0, -1.574};

/// `racket_clamp` in `right_wrist_roll_link` [m] (mjlab tennis_constants.CLAMP_POS).
inline constexpr double kClampXyzM[3] = {-0.0143531, -0.0252336, -0.0375};
/// `racket_clamp` orientation, wxyz (mjlab tennis_constants.CLAMP_QUAT, rpy 180, 0, 90 deg).
/// The published values are unit to 1e-6 and are normalized before use, as MuJoCo normalizes a
/// compiled body quaternion.
inline constexpr double kClampQuatWxyz[4] = {0.0, 0.707107, 0.707107, 0.0};

/// `tennis_racket` in `racket_clamp` [m] (mjlab tennis_constants.RACKET_POS).
inline constexpr double kRacketXyzM[3] = {0.0252336, -0.0756469, 0.05};
/// `tennis_racket` orientation, wxyz (mjlab tennis_constants.RACKET_QUAT).
inline constexpr double kRacketQuatWxyz[4] = {0.5, -0.5, -0.5, 0.5};

/// Centre of the plate's top surface in the `tennis_racket` frame [m]
/// (mjlab tennis_constants.FACE_SITE_POS: (BED_CENTER_X, 0, BED_HALF_THICKNESS)).
inline constexpr double kFaceSiteXyzM[3] = {0.515, 0.0, 0.0015};

// ---------------------------------------------------------------- rotations -----------------

/// URDF fixed-axis roll-pitch-yaw to a wxyz quaternion: R = Rz(yaw) * Ry(pitch) * Rx(roll).
/// A fixed joint's `<origin rpy=...>` is this composition; it is implemented generically so a
/// re-measured mount needs no new matrix, and a non-finite angle yields the identity.
Eigen::Quaternionf urdf_rpy_to_quaternion(double roll, double pitch, double yaw);

// ---------------------------------------------------------------- forward kinematics --------

/// Pose of one model body in the pelvis frame, from the measured hinge angles.
//
/// `body_index` is a table body index that hangs off the pelvis.  Only the hinges on that one
/// chain have to be supplied: a caller that needs the camera does not have to measure the arm.
/// A hinge on the chain that is absent, repeated or non-finite is refused with a reason that
/// names it; hinges not on the chain are ignored, so a caller may pass every measured hinge.
bool body_pose_in_pelvis(int body_index,
                         const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                         RigidPose* out, std::string* reason);

/// Pose of `head_pitch_link` in the pelvis frame (table index kHeadPitchBodyIndex).
bool head_pitch_pose_in_pelvis(
    const std::vector<x2::kinematics::NamedJointValue>& joint_positions, RigidPose* out,
    std::string* reason);

/// Pose of the camera OPTICAL frame in the pelvis frame: `head_pitch_link` composed with the
/// fixed `stereo_head_front` mount.  This is the frame the ball estimate arrives in.
bool camera_pose_in_pelvis(const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                           RigidPose* out, std::string* reason);

/// Pose of `right_wrist_roll_link` in the pelvis frame (table index kRightWristRollBodyIndex).
bool right_wrist_roll_pose_in_pelvis(
    const std::vector<x2::kinematics::NamedJointValue>& joint_positions, RigidPose* out,
    std::string* reason);

/// Pose of the PLATE frame in the pelvis frame: `right_wrist_roll_link` composed with the fixed
/// `racket_clamp` and `tennis_racket` transforms, with the origin moved to the centre of the
/// plate's top surface and the axes kept equal to the `tennis_racket` body axes.
bool plate_pose_in_pelvis(const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                          RigidPose* out, std::string* reason);

// ---------------------------------------------------------------- conversions ---------------

/// Ball centre from the camera optical frame into the pelvis frame.
bool camera_point_to_pelvis(const Eigen::Vector3f& p_camera_m,
                            const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                            Eigen::Vector3f* out_pelvis_m, std::string* reason);

/// Ball centre from the pelvis frame into the plate frame, in the training convention:
/// `R_plate^T * (p_ball - p_plate_origin) - FACE_SITE_POS`.
///
/// `wrist_pose` is the `right_wrist_roll_link` pose as the caller has it.  The ball point and the
/// wrist POSITION are both pelvis-relative (a vector from the pelvis origin, in pelvis axes), so
/// no pelvis world position is needed: the plate transform is relative, and a world position
/// would cancel.  `pelvis_quat_w` is the pelvis orientation in the world and exists for the one
/// world-frame quantity a caller may hold: a wrist ORIENTATION measured in the world.  It converts
/// that orientation into the pelvis frame.  A caller whose forward kinematics is already
/// pelvis-relative (`plate_pose_in_pelvis`, and the convenience call below) passes the identity.
bool pelvis_point_to_plate(const Eigen::Vector3f& p_pelvis_m,
                           const Eigen::Quaternionf& pelvis_quat_w,
                           const RigidPose& wrist_pose, Eigen::Vector3f* out_plate_m,
                           std::string* reason);

/// Convenience call for the control tick: the ball centre in the camera optical frame plus the
/// measured hinge angles, returned in the plate frame.  Composes `camera_point_to_pelvis` with
/// `pelvis_point_to_plate` at the identity pelvis orientation, because both chains come from the
/// same joint measurement and stay in the pelvis frame throughout.
bool camera_point_to_plate(const Eigen::Vector3f& p_camera_m,
                           const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                           Eigen::Vector3f* out_plate_m, std::string* reason);

// ---------------------------------------------------------------- frame dispatch --------------
//
// A ball sample declares the frame its point is expressed in, and these two functions are the only
// place that knows a sample may arrive already in the pelvis frame.  Everything else - the
// observation terms, the evidence line, the policy family - passes the declared frame through.

/// Ball centre in the pelvis body frame, from whichever frame the sample declares.
/// `kCameraOptical` runs the camera mount and the head/waist kinematics; `kPelvisBody` returns the
/// point unchanged, because a mocap sample is already there and converting it again would apply a
/// transform that does not belong to it.  A non-finite value is refused either way, and so is a
/// frame this function does not know: a wrong frame is a silent wrong measurement.
bool ball_point_to_pelvis(const Eigen::Vector3f& p_m, x2::d5::BallFrame frame,
                          const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                          Eigen::Vector3f* out, std::string* reason);

/// The same dispatch into the plate frame.  `kPelvisBody` composes only pelvis -> plate, so a
/// mocap sample reaches the 105-wide export without ever touching the camera mount.
bool ball_point_to_plate(const Eigen::Vector3f& p_m, x2::d5::BallFrame frame,
                         const std::vector<x2::kinematics::NamedJointValue>& joint_positions,
                         Eigen::Vector3f* out, std::string* reason);

}  // namespace x2::tennis
