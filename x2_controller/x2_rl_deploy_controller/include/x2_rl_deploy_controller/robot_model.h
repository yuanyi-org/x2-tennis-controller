#pragma once
#include <map>
#include <string>
#include <vector>

/**
 * @brief Robot model definition
 */
enum class JointArea
{
  HEAD,   // Head joints
  ARM,    // Arm joints
  WAIST,  // Waist joints
  LEG,    // Leg joints
};

/// Stable string name of a joint area ("head", "arm", "waist", "leg").
inline const char *JointAreaName(JointArea area)
{
  switch (area) {
    case JointArea::HEAD:  return "head";
    case JointArea::ARM:   return "arm";
    case JointArea::WAIST: return "waist";
    case JointArea::LEG:   return "leg";
  }
  return "unknown";
}

/**
 * @brief Joint information structure
 */
struct JointInfo
{
  std::string name;         // Joint name
  double      lower_limit;  // Joint angle lower limit
  double      upper_limit;  // Joint angle upper limit
  double      kp;           // Position control gain
  double      kd;           // Velocity control gain
  double      effort_limit;  // Nominal actuator torque limit, N.m
};

/**
 * @brief Robot model configuration
 * Contains parameters for all joints, enabling or disabling specific joints as
 * needed
 */
// Joint position limits are the mjlab training model's, taken from
// mjlab/src/mjlab/asset_zoo/robots/agibot_x2/xmls/x2_ultra.xml.  The vendor simulator enforces the
// same ranges (compiled: 31 hinges, all limited), so the controller can no longer ask for a target
// its own training environment would never reach.  The kp/kd columns are the JOINT_DEFAULT and
// damping-profile gains; they are unrelated to the RL gains, which come from the policy metadata.
//
// The previous set was hand-authored with a "mirror every right-side joint" rule.  That rule is
// correct for the hips and shoulders, whose mechanical ranges do mirror, and wrong for the elbow,
// whose ranges do not: it gave the right elbow [0, +2.4435] while both the model and the simulator
// allow only [-2.3556, 0], so the JOINT_DEFAULT clamp turned the carry pose's -1.051 into 0.000 and
// started every run with a straight right arm.
//
// `effort_limit` is the joint's rating from the flagship URDF (X2_URDF-v1.3.0), identical to the
// mjlab training plant table in
// mjlab/src/mjlab/asset_zoo/robots/agibot_x2/x2_constants.py (X2_ACTUATOR_GROUPS).  The plant
// clamps every actuator to +/- this value on every 1 ms physics step, so it is the ceiling the
// deploy path must reproduce (see command_composition.h:ApplyTorqueLimit).
inline std::map<JointArea, std::vector<JointInfo>> robot_model = {
    {JointArea::LEG,
     {
         // Left leg joint configuration
         {"left_hip_pitch_joint", -2.7040, 2.5560, 40.0, 4.0, 120.0},       // Left hip pitch
         {"left_hip_roll_joint", -0.2350, 2.9060, 40.0, 4.0, 120.0},       // Left hip roll
         {"left_hip_yaw_joint", -1.6840, 3.4300, 30.0, 3.0, 120.0},         // Left hip yaw
         {"left_knee_joint", 0.0000, 2.4073, 80.0, 8.0, 120.0},           // Left knee
         {"left_ankle_pitch_joint", -0.8030, 0.4530, 40.0, 4.0, 36.0},   // Left ankle pitch
         {"left_ankle_roll_joint", -0.2620, 0.2620, 20.0, 2.0, 24.0},      // Left ankle roll
                                                                     // Right leg joint configuration
         {"right_hip_pitch_joint", -2.7040, 2.5560, 40.0, 4.0, 120.0},      // Right hip pitch
         {"right_hip_roll_joint", -2.9060, 0.2350, 40.0, 4.0, 120.0},      // Right hip roll
         {"right_hip_yaw_joint", -3.4300, 1.6840, 30.0, 3.0, 120.0},        // Right hip yaw
         {"right_knee_joint", 0.0000, 2.4073, 80.0, 8.0, 120.0},          // Right knee
         {"right_ankle_pitch_joint", -0.8030, 0.4530, 40.0, 4.0, 36.0},  // Right ankle pitch
         {"right_ankle_roll_joint", -0.2625, 0.2625, 20.0, 2.0, 24.0},     // Right ankle roll
     }},

    {JointArea::WAIST,
     {
         // Waist joint configuration
         {"waist_yaw_joint", -3.4300, 2.3820, 20.0, 4.0, 120.0},      // Waist yaw
         {"waist_pitch_joint", -0.3140, 0.3140, 20.0, 4.0, 48.0},  // Waist pitch
         {"waist_roll_joint", -0.4880, 0.4880, 20.0, 4.0, 48.0},   // Waist roll
     }},
    {JointArea::ARM,
     {
         // Left arm joint configuration
         {"left_shoulder_pitch_joint", -3.0800, 2.0400, 20.0, 2.0, 36.0},   // Left shoulder pitch
         {"left_shoulder_roll_joint", -0.0610, 2.9930, 20.0, 2.0, 36.0},   // Left shoulder roll
         {"left_shoulder_yaw_joint", -2.5560, 2.5560, 20.0, 2.0, 24.0},     // Left shoulder yaw
         {"left_elbow_joint", -2.3556, 0.0000, 20.0, 2.0, 24.0},               // Left elbow pitch
         {"left_wrist_roll_joint", -1.5710, 0.7240, 20.0, 2.0, 4.8},       // Left elbow roll
         {"left_wrist_pitch_joint", -0.5580, 0.5580, 20.0, 2.0, 4.8},      // Left wrist pitch
         {"left_wrist_yaw_joint", -2.5560, 2.5560, 20.0, 2.0, 24.0},        // Left wrist yaw
                                                                      // Right arm joint configuration
         {"right_shoulder_pitch_joint", -3.0800, 2.0400, 20.0, 2.0, 36.0},  // Right shoulder pitch
         {"right_shoulder_roll_joint", -2.9930, 0.0610, 20.0, 2.0, 36.0},  // Right shoulder roll
         {"right_shoulder_yaw_joint", -2.5560, 2.5560, 20.0, 2.0, 24.0},    // Right shoulder yaw
         {"right_elbow_joint", -2.3556, 0.0000, 20.0, 2.0, 24.0},               // Right elbow pitch
         {"right_wrist_roll_joint", -0.7240, 1.5710, 20.0, 2.0, 4.8},      // Right elbow roll
         {"right_wrist_pitch_joint", -0.5580, 0.5580, 20.0, 2.0, 4.8},     // Right wrist pitch
         {"right_wrist_yaw_joint", -2.5560, 2.5560, 20.0, 2.0, 24.0},       // Right wrist yaw
     }},
    {JointArea::HEAD,
     {
         // Head joint configuration
         {"head_pitch_joint", -0.3838, 0.3838, 20.0, 2.0, 0.6},  // Head pitch
         {"head_yaw_joint", -0.3660, 0.3660, 20.0, 2.0, 2.6},    // Head yaw
     }},
};
