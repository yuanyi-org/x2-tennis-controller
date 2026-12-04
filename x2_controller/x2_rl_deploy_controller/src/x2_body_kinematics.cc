// Pure C++ port of tools/x2_kinematics/x2_fk.py.  See that file for the validated
// reference implementation, and tools/x2_kinematics/README.md for the frame contract.
//
// The walk is the MuJoCo one, in table (topological) order:
//
//   xpos[b] = xpos[parent] + R(xquat[parent]) * pos[b]
//   xquat[b] = xquat[parent] * quat[b] * Quat(axis[j], q[j])
//
// The root body takes its pose from the caller: MuJoCo reads a free joint from `qpos`, so
// the root's own table offset and orientation are unused.  Every hinge anchor sits at its
// own body origin (`jnt_pos` is zero for every hinge in this model), so a joint rotation
// never moves that body origin and only the parent's rotation moves it.
//
// The velocity pass follows the same order.  Body b's origin velocity is the parent's
// origin velocity plus the parent's angular velocity crossed with the offset; the hinge
// adds angular velocity only.  Angular velocities stay in the world frame.

#include "x2_rl_deploy_controller/x2_body_kinematics.h"

#include <cmath>
#include <cstddef>
#include <cstring>

#include "x2_rl_deploy_controller/x2_body_table_generated.h"

namespace x2::kinematics
{
namespace
{

namespace table = x2::kinematics::table;

static_assert(table::kTrackedBodyCount == kTrackedBodyCount,
              "generated table and interface disagree on the tracked body count");
static_assert(table::kJointCount == kJointCount,
              "generated table and interface disagree on the joint count");

constexpr int kBodyCount = table::kBodyCount;

/// The table must stay a tree in topological order that hangs off the world body, and the
/// root body must be the unhinged floating base.  These are properties of the generated
/// data, so they are checked while compiling rather than once per control tick.
constexpr bool TableIsTopologicalTree()
{
  if (table::kBodies[0].parent != 0 || table::kBodies[0].joint >= 0) return false;
  for (int b = 1; b < kBodyCount; ++b) {
    if (table::kBodies[b].parent >= b || table::kBodies[b].parent < 0) return false;
  }
  return table::kBodies[table::kRootBodyIndex].parent == 0 &&
         table::kBodies[table::kRootBodyIndex].joint < 0;
}

/// Every body that names a hinge must be the body that hinge moves.
constexpr bool JointLinksAgree()
{
  for (int b = 0; b < kBodyCount; ++b) {
    const int j = table::kBodies[b].joint;
    if (j < 0) continue;
    if (j >= table::kJointCount || table::kJoints[j].body != b) return false;
  }
  return true;
}

constexpr bool EachHingeHasOneBody()
{
  int driven = 0;
  for (int b = 0; b < kBodyCount; ++b) {
    if (table::kBodies[b].joint >= 0) ++driven;
  }
  return driven == table::kJointCount;
}

constexpr bool TrackedIndicesAreInRange()
{
  for (int i = 0; i < kTrackedBodyCount; ++i) {
    if (table::kTrackedBodyIndices[i] <= 0 || table::kTrackedBodyIndices[i] >= kBodyCount) {
      return false;
    }
  }
  return true;
}

static_assert(TableIsTopologicalTree(), "generated table is not a topological tree on the world body");
static_assert(JointLinksAgree(), "generated table links a hinge to the wrong body");
static_assert(EachHingeHasOneBody(), "generated table has an unhinged or doubly hinged joint");
static_assert(TrackedIndicesAreInRange(), "generated table has an out-of-range tracked body index");
static_assert(table::kTrackedBodyIndices[0] == table::kRootBodyIndex,
              "the first tracked body must be the root body");

const char *const kReasonPrefix = "x2 body kinematics: ";

void Fail(std::string *error, const std::string &reason)
{
  if (error) *error = std::string(kReasonPrefix) + reason;
}

/// Index of a model joint by name, or -1 when the name is not a model joint.
int JointIndexByName(const std::string &name)
{
  for (int j = 0; j < table::kJointCount; ++j) {
    if (name == table::kJointNames[static_cast<std::size_t>(j)]) return j;
  }
  return -1;
}

Eigen::Vector3f OffsetOf(const table::BodyDef &body)
{
  return Eigen::Vector3f(body.pos[0], body.pos[1], body.pos[2]);
}

Eigen::Quaternionf LocalOrientationOf(const table::BodyDef &body)
{
  return Eigen::Quaternionf(body.quat_wxyz[0], body.quat_wxyz[1], body.quat_wxyz[2],
                            body.quat_wxyz[3]);
}

/// Map named measurements onto the table's joint vector.  Returns false with a reason when a
/// model joint is missing, repeated or non-finite.  Unknown names are ignored on purpose: a
/// caller may pass a superset of the HAL joints, and a wrong name set still fails as missing.
bool BuildJointVector(const std::vector<NamedJointValue> &measured, const char *quantity,
                      std::array<float, kJointCount> *values, std::string *error)
{
  std::array<bool, kJointCount> seen{};
  for (const NamedJointValue &entry : measured) {
    const int j = JointIndexByName(entry.name);
    if (j < 0) continue;
    const std::size_t index = static_cast<std::size_t>(j);
    if (seen[index]) {
      Fail(error, std::string(quantity) + " '" + entry.name + "' appears more than once");
      return false;
    }
    if (!std::isfinite(entry.value)) {
      Fail(error, std::string(quantity) + " '" + entry.name + "' is not finite");
      return false;
    }
    seen[index] = true;
    (*values)[index] = entry.value;
  }
  for (int j = 0; j < table::kJointCount; ++j) {
    if (!seen[static_cast<std::size_t>(j)]) {
      Fail(error, std::string(quantity) + " '" + table::kJointNames[static_cast<std::size_t>(j)] +
                      "' is missing");
      return false;
    }
  }
  return true;
}

/// Rotation of a hinge angle about its axis, as a wxyz quaternion.  A zero-magnitude axis
/// (impossible in this table) yields the identity instead of a NaN.
Eigen::Quaternionf HingeRotation(const float axis[3], float angle)
{
  const Eigen::Vector3f vector(axis[0], axis[1], axis[2]);
  const float norm = vector.norm();
  if (!std::isfinite(norm) || norm < 1e-12F) return Eigen::Quaternionf::Identity();
  return Eigen::Quaternionf(Eigen::AngleAxisf(angle, vector / norm));
}

}  // namespace

const std::array<const char *, kTrackedBodyCount> &TrackedBodyNames()
{
  return table::kTrackedBodyNames;
}

const std::array<const char *, kJointCount> &JointNames() { return table::kJointNames; }

bool ComputeTrackedBodyState(const RootState &root,
                             const std::vector<NamedJointValue> &joint_positions,
                             const std::vector<NamedJointValue> &joint_velocities,
                             TrackedBodyState *out, std::string *error)
{
  if (out == nullptr) {
    Fail(error, "output state is null");
    return false;
  }
  if (!root.position.allFinite()) {
    Fail(error, "root position is not finite");
    return false;
  }
  if (!root.orientation_wxyz.coeffs().allFinite()) {
    Fail(error, "root orientation is not finite");
    return false;
  }
  const float quat_norm = root.orientation_wxyz.norm();
  if (!std::isfinite(quat_norm) || quat_norm < 1e-6F) {
    Fail(error, "root orientation is degenerate");
    return false;
  }
  if (!root.linear_velocity.allFinite()) {
    Fail(error, "root linear velocity is not finite");
    return false;
  }
  if (!root.angular_velocity.allFinite()) {
    Fail(error, "root angular velocity is not finite");
    return false;
  }

  std::array<float, kJointCount> q{};
  std::array<float, kJointCount> dq{};
  if (!BuildJointVector(joint_positions, "joint position", &q, error)) return false;
  if (!BuildJointVector(joint_velocities, "joint velocity", &dq, error)) return false;

  std::array<Eigen::Vector3f, kBodyCount> positions{};
  std::array<Eigen::Quaternionf, kBodyCount> orientations;
  positions[0].setZero();
  orientations[0] = Eigen::Quaternionf::Identity();  // the world body
  orientations[static_cast<std::size_t>(table::kRootBodyIndex)] =
      root.orientation_wxyz.normalized();
  positions[static_cast<std::size_t>(table::kRootBodyIndex)] = root.position;

  for (int b = 1; b < kBodyCount; ++b) {
    if (b == table::kRootBodyIndex) continue;
    const table::BodyDef &body = table::kBodies[b];
    const std::size_t index = static_cast<std::size_t>(b);
    const std::size_t parent = static_cast<std::size_t>(body.parent);
    Eigen::Quaternionf orientation = orientations[parent] * LocalOrientationOf(body);
    if (body.joint >= 0) {
      orientation = orientation * HingeRotation(table::kJoints[body.joint].axis,
                                                q[static_cast<std::size_t>(body.joint)]);
    }
    positions[index] = positions[parent] + orientations[parent] * OffsetOf(body);
    orientations[index] = orientation;
  }

  std::array<Eigen::Vector3f, kBodyCount> linear_velocities{};
  std::array<Eigen::Vector3f, kBodyCount> angular_velocities{};
  linear_velocities[static_cast<std::size_t>(table::kRootBodyIndex)] = root.linear_velocity;
  angular_velocities[static_cast<std::size_t>(table::kRootBodyIndex)] = root.angular_velocity;

  for (int b = 1; b < kBodyCount; ++b) {
    if (b == table::kRootBodyIndex) continue;
    const table::BodyDef &body = table::kBodies[b];
    const std::size_t index = static_cast<std::size_t>(b);
    const std::size_t parent = static_cast<std::size_t>(body.parent);
    const Eigen::Vector3f parent_offset = orientations[parent] * OffsetOf(body);
    linear_velocities[index] =
        linear_velocities[parent] + angular_velocities[parent].cross(parent_offset);
    if (body.joint < 0) {
      angular_velocities[index] = angular_velocities[parent];
      continue;
    }
    const table::JointDef &joint = table::kJoints[body.joint];
    const Eigen::Vector3f axis_world =
        (orientations[parent] * LocalOrientationOf(body)) *
        Eigen::Vector3f(joint.axis[0], joint.axis[1], joint.axis[2]);
    angular_velocities[index] =
        angular_velocities[parent] + axis_world * dq[static_cast<std::size_t>(body.joint)];
  }

  TrackedBodyState result;
  for (int i = 0; i < kTrackedBodyCount; ++i) {
    const std::size_t body = static_cast<std::size_t>(table::kTrackedBodyIndices[i]);
    result.positions[static_cast<std::size_t>(i)] = positions[body];
    result.linear_velocities[static_cast<std::size_t>(i)] = linear_velocities[body];
  }
  *out = result;
  if (error) error->clear();
  return true;
}

}  // namespace x2::kinematics
