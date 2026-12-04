#pragma once

#include <map>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/hardware_sensor_types.h"

/// One joint after the ROS-free command composition step.
///
/// The live publisher fills the same five numeric command fields.  Velocity and effort are
/// deliberately values, rather than vectors, because the current ROS message emits one scalar
/// zero for each joint.
struct ComposedJointCommand
{
  std::string name;
  double position{0.0};
  double velocity{0.0};
  double effort{0.0};
  double stiffness{0.0};
  double damping{0.0};
};

/// Commands for one dispatch group.  `joints` is in the configured metadata order.
struct ComposedGroupCommand
{
  std::string name;
  std::vector<ComposedJointCommand> joints;
};

/// Result of one full-model composition, in dispatch-group order.
struct CommandComposition
{
  std::vector<ComposedGroupCommand> groups;
};

/// The X2 HAL dispatch order is part of the command contract, not a map-order side effect.
extern const std::vector<std::string> kCommandDispatchGroupOrder;

/// Compose the full robot-model command from a source's declared maps and the last published
/// values.  The output order never comes from map iteration:
///
///   arm, head, leg, waist
///   then each group's supplied metadata order.
///
/// A declared position owns that joint for this composition.  Its missing stiffness or damping
/// is emitted as zero, exactly as the live publisher does.  An undeclared joint uses the last
/// published position and gains.  If no previous position exists, the joint is omitted.  The
/// emitted velocity and effort are always zero.
CommandComposition ComposeCommandGroups(
    const std::map<std::string, std::vector<std::string>> &group_names,
    const std::map<std::string, double> &position,
    const std::map<std::string, double> &stiffness,
    const std::map<std::string, double> &damping,
    const std::map<std::string, double> &last_published_position,
    const std::map<std::string, double> &last_published_stiffness,
    const std::map<std::string, double> &last_published_damping);

/// Remove the position loop from every locked joint, in place.
///
/// A locked joint is one whose measurement the operator does not trust (see
/// `HardwareConfig::JointLock`).  Its target becomes the locked angle so the command trace states
/// the intent, its stiffness becomes zero and its damping is kept, or zero when the caller
/// supplied none.  The joint is therefore commanded in damping only, and a sensor that reports a
/// wrong angle cannot drive it into a stop.
///
/// An empty lock leaves every map untouched, which is why a config without `joint_lock` produces
/// the same command stream as a build that never had the feature.
void ApplyJointLock(const std::map<std::string, double> &lock_angle,
                    std::map<std::string, double> *position,
                    std::map<std::string, double> *stiffness,
                    std::map<std::string, double> *damping);

/// Project the position target of every driven joint onto its actuator torque ceiling, in place.
///
/// The training plant clamps every actuator to +/- its effort limit on every 1 ms physics step.
/// The HAL does not clamp, and this controller publishes position with kp and kd and zero
/// feedforward, so the torque a joint applies is
///
///   tau = kp * (p - q) - kd * qd
///
/// where `p` is the published position, `q` the measured position and `qd` the measured velocity.
/// An over-limit demand therefore cannot be met by dropping stiffness or damping - those are the
/// gains the policy was trained with - and effort is not a channel this controller owns.  The one
/// handle is the position setpoint, so the demand is replaced by the setpoint that reaches the
/// limit exactly:
///
///   clamp(tau, -lim, +lim) = kp * (p' - q) - kd * qd
///   p' = q + (clamp(tau, -lim, +lim) + kd * qd) / kp
///
/// The damping term moves with the setpoint, so `p'` is the position at which the published
/// controller delivers the clamped torque; it is not `q + lim / kp`, which would ignore `kd * qd`.
/// Because that term is inside the limit too, a joint with a large `kd` against its ceiling binds
/// on velocity alone: above `|qd| = lim / kd` the position loop is replaced by a velocity damper
/// that moves the setpoint by `kd * qd / kp`.  With the exported tennis gains the tightest joint is
/// the wrist pitch/roll pair (`kd` 2, ceiling 4.8 N.m, 2.4 rad/s) and the knee needs 24 rad/s
/// (`kd` 5, ceiling 120 N.m).
///
/// Because the projection is exact at the limit, applying it twice changes nothing.
///
/// A joint is skipped when it publishes no position loop (`stiffness <= 0`: a locked head joint,
/// damping mode, the latch), when it is absent from `measured` or from `limit_nm`, when its limit
/// is negative or not finite (a ceiling is a magnitude; the config ratio clamp keeps it inside
/// [0, 1.5] x nominal), and when any other input is not finite - a NaN must never become a target.
/// An empty `limit_nm` therefore leaves every map untouched, which is what a caller without a
/// ceiling gets.
void ApplyTorqueLimit(const std::map<std::string, double> &limit_nm,
                      const std::map<std::string, x2::JointSample> &measured,
                      std::map<std::string, double> *position,
                      const std::map<std::string, double> &stiffness,
                      const std::map<std::string, double> &damping);
