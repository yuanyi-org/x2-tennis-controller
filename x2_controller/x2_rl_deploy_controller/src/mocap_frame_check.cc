// Warning-only self-check of the configured motion-capture body -> pelvis transform.
// See `mocap_frame_check.h` for the maths and the frame contract.

#include "x2_rl_deploy_controller/mocap_frame_check.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string_view>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "x2_rl_deploy_controller/ball_source.h"  // RobotBodyPose, the check's only input type
#include "x2_rl_deploy_controller/tennis_frame.h"
#include "x2_rl_deploy_controller/x2_body_table_generated.h"
#include "x2_rl_deploy_controller/x2_sole_plane_generated.h"

namespace x2::d5
{
namespace
{

namespace table = x2::kinematics::table;
namespace sole = x2::kinematics::sole;

constexpr float kRadToDeg = 57.29577951308232F;
constexpr double kDegToRad = 0.017453292519943295;

/// The largest number of hinges a sole chain can carry: six per leg in this model.  The array is
/// sized with headroom so a regenerated table with a longer chain refuses instead of overflowing.
constexpr int kSoleChainJointCapacity = 12;

/// Index of a model body by name, usable at compile time: the table is generated constant data.
constexpr int BodyIndexByName(std::string_view name)
{
  for (int body = 0; body < table::kBodyCount; ++body) {
    if (std::string_view(table::kBodies[body].name) == name) return body;
  }
  return -1;
}

/// The two sole body indices, resolved at COMPILE TIME.  The check looks them up every tick, and
/// both tables are generated constants, so there is no run-time cache to go stale and no `strcmp`
/// on the 500 Hz path.
constexpr std::array<int, sole::kSoleCount> kSoleBodyIndex = {
    BodyIndexByName(sole::kSolePlanes[0].body_name),
    BodyIndexByName(sole::kSolePlanes[1].body_name)};
static_assert(kSoleBodyIndex[0] >= 0 && kSoleBodyIndex[1] >= 0,
              "the generated sole table names a body the generated model table does not have");

/// The configured transform as a rotation and a translation.  Everything here is load-time data,
/// but the checker refuses an unusable value instead of trusting it: a silently wrong transform is
/// the one failure mode that would make this check pass for the wrong reason.
bool BuildTransform(const MocapFrameCheckConfig &config, Eigen::Matrix3f *rotation,
                    Eigen::Vector3f *translation)
{
  for (std::size_t i = 0; i < 3; ++i) {
    if (!std::isfinite(config.rotation_body_to_pelvis_rpy_deg[i]) ||
        !std::isfinite(config.translation_body_origin_in_pelvis_m[i])) {
      return false;
    }
  }
  const Eigen::Quaternionf composed = x2::tennis::urdf_rpy_to_quaternion(
      kDegToRad * config.rotation_body_to_pelvis_rpy_deg[0],
      kDegToRad * config.rotation_body_to_pelvis_rpy_deg[1],
      kDegToRad * config.rotation_body_to_pelvis_rpy_deg[2]);
  const Eigen::Matrix3f candidate = composed.toRotationMatrix();
  const Eigen::Matrix3f deviation =
      candidate * candidate.transpose() - Eigen::Matrix3f::Identity();
  if (!candidate.allFinite() || deviation.cwiseAbs().maxCoeff() > 1.0e-3F) { return false; }
  if (!std::isfinite(candidate.determinant()) ||
      std::fabs(candidate.determinant() - 1.0F) > 1.0e-3F) {
    return false;
  }
  *rotation = candidate;
  *translation = Eigen::Vector3f(static_cast<float>(config.translation_body_origin_in_pelvis_m[0]),
                                 static_cast<float>(config.translation_body_origin_in_pelvis_m[1]),
                                 static_cast<float>(config.translation_body_origin_in_pelvis_m[2]));
  return true;
}

/// The model hinge indices between the pelvis and `body_index`, root first.  False when the body
/// does not hang off the pelvis in the generated table, or when the chain is longer than the array.
bool SoleChainJoints(int body_index, std::array<int, kSoleChainJointCapacity> *joints, int *count)
{
  int chain[table::kBodyCount];
  int length = 0;
  for (int body = body_index; body != table::kRootBodyIndex;) {
    if (body <= table::kRootBodyIndex || body >= table::kBodyCount) { return false; }
    chain[length++] = body;
    body = table::kBodies[body].parent;
  }
  int found = 0;
  for (int index = length - 1; index >= 0; --index) {
    const int joint = table::kBodies[chain[index]].joint;
    if (joint < 0) { continue; }
    if (found >= kSoleChainJointCapacity) { return false; }
    (*joints)[static_cast<std::size_t>(found++)] = joint;
  }
  *count = found;
  return true;
}

/// Refuse a missing, repeated or non-finite chain velocity, then apply the rest gate.  A hinge
/// that is not on the chain is ignored, so the caller may pass every measured hinge.
bool RestGate(const std::vector<x2::kinematics::NamedJointValue> &joint_velocities,
              const std::array<int, kSoleChainJointCapacity> &joints, int count, float limit,
              std::string *reason)
{
  std::array<bool, kSoleChainJointCapacity> seen{};
  std::array<float, kSoleChainJointCapacity> value{};
  for (const x2::kinematics::NamedJointValue &entry : joint_velocities) {
    for (int i = 0; i < count; ++i) {
      if (entry.name != table::kJointNames[static_cast<std::size_t>(joints[static_cast<std::size_t>(i)])]) {
        continue;
      }
      const std::size_t index = static_cast<std::size_t>(i);
      if (seen[index]) {
        *reason = "vel repeated";
        return false;
      }
      if (!std::isfinite(entry.value)) {
        *reason = "vel nonfinite";
        return false;
      }
      seen[index] = true;
      value[index] = entry.value;
    }
  }
  for (int i = 0; i < count; ++i) {
    const std::size_t index = static_cast<std::size_t>(i);
    if (!seen[index]) {
      *reason = "vel missing";
      return false;
    }
    if (std::fabs(value[index]) > limit) {
      *reason = "legs moving";
      return false;
    }
  }
  return true;
}

/// The angle between a vector and +Z, in degrees.  A zero vector has no direction and fails.
bool AngleFromUpDeg(const Eigen::Vector3f &normal, float *degrees)
{
  const float length = normal.norm();
  if (!std::isfinite(length) || length < 1e-6F) { return false; }
  const float cosine = std::max(-1.0F, std::min(1.0F, normal.z() / length));
  *degrees = std::acos(cosine) * kRadToDeg;
  return true;
}

/// The two sole planes in the pelvis frame, from the measured hinges.
struct SolePlanes
{
  std::array<int, sole::kSoleCount>             body{};
  std::array<Eigen::Vector3f, sole::kSoleCount> normal{};
  std::array<Eigen::Vector3f, sole::kSoleCount> origin{};
};

bool ComputeSolePlanes(const std::vector<x2::kinematics::NamedJointValue> &joint_positions,
                       SolePlanes *out, std::string *reason)
{
  for (int foot = 0; foot < sole::kSoleCount; ++foot) {
    const int body_index = kSoleBodyIndex[static_cast<std::size_t>(foot)];
    const std::size_t index = static_cast<std::size_t>(foot);
    out->body[index]        = body_index;
    x2::tennis::RigidPose pose;
    std::string          fk_reason;
    if (!x2::tennis::body_pose_in_pelvis(body_index, joint_positions, &pose, &fk_reason)) {
      *reason = fk_reason.empty() ? "joints" : fk_reason;
      return false;
    }
    const sole::SolePlaneDef &plane = sole::kSolePlanes[foot];
    const Eigen::Vector3f     local(plane.normal[0], plane.normal[1], plane.normal[2]);
    const Eigen::Vector3f     normal = pose.orientation_wxyz * local;
    const float               length = normal.norm();
    if (!std::isfinite(length) || length < 1e-6F) {
      *reason = "normal";
      return false;
    }
    out->normal[index] = normal / length;
    out->origin[index] = pose.position;
  }
  return true;
}

/// The inverse of the calibration's forward relation on both feet.
struct FloorPrediction
{
  float normal_deg{0.0F};
  float offset_mm{0.0F};
};

bool PredictFloor(const SolePlanes &planes, const Eigen::Matrix3f &pelvis_to_world,
                  const Eigen::Vector3f &body_position, const Eigen::Vector3f &translation,
                  const MocapFrameCheckConfig &config,
                  std::array<FloorPrediction, sole::kSoleCount> *out, std::string *reason)
{
  for (int foot = 0; foot < sole::kSoleCount; ++foot) {
    const std::size_t index = static_cast<std::size_t>(foot);
    const float d_pelvis = planes.normal[index].dot(planes.origin[index]) +
                           sole::kSolePlanes[foot].offset;
    const Eigen::Vector3f normal_world = pelvis_to_world * planes.normal[index];
    float                 normal_deg = 0.0F;
    if (!AngleFromUpDeg(normal_world, &normal_deg)) {
      *reason = "normal";
      return false;
    }
    const float offset_world = d_pelvis + normal_world.dot(body_position) -
                               planes.normal[index].dot(translation);
    const float offset_mm = (offset_world - config.expected_floor_offset_m) * 1000.0F;
    if (!std::isfinite(normal_deg) || !std::isfinite(offset_mm)) {
      *reason = "normal";
      return false;
    }
    (*out)[index].normal_deg = normal_deg;
    (*out)[index].offset_mm  = offset_mm;
  }
  return true;
}

}  // namespace

MocapFrameCheckResult CheckMocapFrame(
    const std::vector<x2::kinematics::NamedJointValue> &joint_positions,
    const std::vector<x2::kinematics::NamedJointValue> &joint_velocities,
    const RobotBodyPose &body, const MocapFrameCheckConfig &config)
{
  MocapFrameCheckResult result;

  Eigen::Matrix3f body_to_pelvis;
  Eigen::Vector3f body_origin_in_pelvis;
  if (!BuildTransform(config, &body_to_pelvis, &body_origin_in_pelvis)) {
    result.reason = "transform";
    return result;
  }
  if (!body.valid || !body.position.allFinite() || !body.orientation_wxyz.coeffs().allFinite()) {
    result.reason = "body pose";
    return result;
  }
  const float orientation_norm = body.orientation_wxyz.norm();
  if (!std::isfinite(orientation_norm) || orientation_norm < 1e-6F) {
    result.reason = "body pose";
    return result;
  }
  const Eigen::Quaternionf body_orientation(body.orientation_wxyz.coeffs() / orientation_norm);
  // R_body * R^T: the rotation that takes a pelvis-frame vector into the capture world.
  const Eigen::Matrix3f pelvis_to_world = body_orientation.toRotationMatrix() * body_to_pelvis.transpose();

  // The two foot poses in the pelvis frame.  `body_pose_in_pelvis` walks exactly the six hinges of
  // one leg chain, never the 33-body table, and refuses a missing or unusable hinge by name.
  SolePlanes planes;
  if (!ComputeSolePlanes(joint_positions, &planes, &result.reason)) { return result; }

  // A pose whose two feet disagree is not a floor measurement: one foot is not flat, or the model
  // does not match the robot.  Do not run, do not count.
  const float spread_cosine = std::max(
      -1.0F, std::min(1.0F, planes.normal[0].dot(planes.normal[1])));
  result.sole_spread_deg = std::acos(spread_cosine) * kRadToDeg;
  if (result.sole_spread_deg > config.max_sole_spread_deg) {
    result.reason = "sole spread";
    return result;
  }

  std::array<int, kSoleChainJointCapacity> chain_joints{};
  for (int foot = 0; foot < sole::kSoleCount; ++foot) {
    int count = 0;
    if (!SoleChainJoints(planes.body[static_cast<std::size_t>(foot)], &chain_joints, &count)) {
      result.reason = "table";
      return result;
    }
    if (!RestGate(joint_velocities, chain_joints, count, config.rest_joint_speed_rad_s,
                  &result.reason)) {
      return result;
    }
  }

  // The inverse of the calibration's forward relation, on both feet; gate on the worst one.
  std::array<FloorPrediction, sole::kSoleCount> predictions{};
  if (!PredictFloor(planes, pelvis_to_world, body.position, body_origin_in_pelvis, config,
                    &predictions, &result.reason)) {
    return result;
  }
  float worst_normal_deg = 0.0F;
  float worst_offset_mm  = 0.0F;
  float worst_offset_abs = -1.0F;
  bool  passed           = true;
  for (const FloorPrediction &prediction : predictions) {
    worst_normal_deg = std::max(worst_normal_deg, prediction.normal_deg);
    if (std::fabs(prediction.offset_mm) > worst_offset_abs) {
      worst_offset_abs = std::fabs(prediction.offset_mm);
      worst_offset_mm  = prediction.offset_mm;
    }
    if (!(prediction.normal_deg <= config.max_normal_deg)) { passed = false; }
    if (!(std::fabs(prediction.offset_mm) <= config.max_offset_mm)) { passed = false; }
  }

  result.ran        = true;
  result.passed     = passed;
  result.normal_deg = worst_normal_deg;
  result.offset_mm  = worst_offset_mm;
  if (!passed) {
    // The first gate in the documented order: the worst normal, then the worst offset.
    result.reason = (worst_normal_deg > config.max_normal_deg) ? "normal" : "offset";
  }
  return result;
}

MocapFrameCheckWindow::MocapFrameCheckWindow(const MocapFrameCheckConfig &config)
{
  Configure(config);
}

void MocapFrameCheckWindow::Configure(const MocapFrameCheckConfig &config)
{
  config_   = config;
  report_   = MocapFrameCheckReport{};
  running_  = false;
  start_ns_ = 0;
}

bool MocapFrameCheckWindow::Start(std::int64_t now_ns)
{
  // A config that bypassed the parser cannot open a window of non-positive or non-finite length.
  if (!std::isfinite(config_.measure_duration_s) || !(config_.measure_duration_s > 0.0F)) {
    return false;
  }
  if (running_) { return false; }
  report_   = MocapFrameCheckReport{};
  running_  = true;
  start_ns_ = now_ns;
  return true;
}

bool MocapFrameCheckWindow::Observe(std::int64_t now_ns, const MocapFrameCheckTick &tick,
                                    const MocapFrameCheckResult &result)
{
  if (!running_) { return false; }
  report_.elapsed_s = static_cast<float>(static_cast<double>(now_ns - start_ns_) / 1.0e9);

  // Leaving the a+3 lane closes the window instead of counting a tick that measures another lane.
  // The report is still emitted, marked interrupted, so a truncated count is never read as a
  // complete one.
  if (!tick.enabled || !tick.standing_lane) {
    report_.interrupted = true;
    running_            = false;
    return true;
  }

  ++report_.ticks;
  if (!tick.pose_available || !result.ran) {
    ++report_.skipped;
  } else {
    if (result.passed) {
      ++report_.passed;
    } else {
      ++report_.failed;
      if (report_.first_reason.empty()) { report_.first_reason = result.reason; }
    }
    // The worst values cover every MEASURED tick, passing or failing, so the report states how
    // close a passing window sat to its limits as well.
    report_.worst_normal_deg = std::max(report_.worst_normal_deg, result.normal_deg);
    report_.worst_sole_spread_deg =
        std::max(report_.worst_sole_spread_deg, result.sole_spread_deg);
    if (std::fabs(result.offset_mm) > std::fabs(report_.worst_offset_mm)) {
      report_.worst_offset_mm = result.offset_mm;
    }
  }

  const std::int64_t window_ns = static_cast<std::int64_t>(
      std::llround(static_cast<double>(config_.measure_duration_s) * 1.0e9));
  if (now_ns - start_ns_ < window_ns) { return false; }
  running_ = false;
  return true;
}

}  // namespace x2::d5
