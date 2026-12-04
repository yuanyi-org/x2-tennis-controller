// The two reference sources of the joint-pose family.
//
// The six-channel root decoding follows mjlab
// `tasks/tracking/joint_pose/evaluate.py::rot6d_matrix`: the packed columns are z-scored, so they
// are neither orthogonal nor unit length, and Gram-Schmidt restores a rotation.  The matrix to
// quaternion branch is a copy of the file-local helper in `diffusion_numerics.cc` (positive-w
// convention), which is frozen for this lane.

#include "x2_rl_deploy_controller/joint_pose_reference.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "x2_rl_deploy_controller/x2_kinematics.h"

namespace x2::joint_pose
{
namespace
{
bool Fail(std::string *error, const std::string &text)
{
  if (error) *error = text;
  return false;
}

bool ValidQuaternion(const Eigen::Quaternionf &quat)
{
  return quat.coeffs().allFinite() && std::isfinite(quat.norm()) && quat.norm() > 1e-6F;
}

double YawOf(const Eigen::Quaterniond &quat)
{
  return std::atan2(2.0 * (quat.w() * quat.z() + quat.x() * quat.y()),
                    1.0 - 2.0 * (quat.y() * quat.y() + quat.z() * quat.z()));
}

/// Copy of `diffusion_numerics.cc::MatrixToQuaternion`: stable branch selection with the
/// positive-w scalar convention used by mjlab state.py.  `matrix` is row-major.
Eigen::Quaterniond QuaternionFromMatrix(const double matrix[9])
{
  Eigen::Quaterniond quat;
  const double trace = matrix[0] + matrix[4] + matrix[8];
  if (trace > 0.0) {
    const double s = std::sqrt(std::max(trace + 1.0, 1e-15)) * 2.0;
    quat.w() = 0.25 * s;
    quat.x() = (matrix[7] - matrix[5]) / s;
    quat.y() = (matrix[2] - matrix[6]) / s;
    quat.z() = (matrix[3] - matrix[1]) / s;
  } else if (matrix[0] > matrix[4] && matrix[0] > matrix[8]) {
    const double s = std::sqrt(std::max(1.0 + matrix[0] - matrix[4] - matrix[8], 1e-15)) * 2.0;
    quat.w() = (matrix[7] - matrix[5]) / s;
    quat.x() = 0.25 * s;
    quat.y() = (matrix[1] + matrix[3]) / s;
    quat.z() = (matrix[2] + matrix[6]) / s;
  } else if (matrix[4] > matrix[8]) {
    const double s = std::sqrt(std::max(1.0 + matrix[4] - matrix[0] - matrix[8], 1e-15)) * 2.0;
    quat.w() = (matrix[2] - matrix[6]) / s;
    quat.x() = (matrix[1] + matrix[3]) / s;
    quat.y() = 0.25 * s;
    quat.z() = (matrix[5] + matrix[7]) / s;
  } else {
    const double s = std::sqrt(std::max(1.0 + matrix[8] - matrix[0] - matrix[4], 1e-15)) * 2.0;
    quat.w() = (matrix[3] - matrix[1]) / s;
    quat.x() = (matrix[2] + matrix[6]) / s;
    quat.y() = (matrix[5] + matrix[7]) / s;
    quat.z() = 0.25 * s;
  }
  quat.normalize();
  if (quat.w() < 0.0) quat.coeffs() = -quat.coeffs();
  return quat;
}

/// mjlab `evaluate.py::rot6d_matrix`: Gram-Schmidt on the two packed columns.  A degenerate
/// column is refused instead of being divided by one, because a reference row that cannot be
/// re-orthonormalized is a prediction fault, not a row to repair silently.
bool Rot6DToQuaternion(const double six[6], Eigen::Quaterniond *quat, std::string *error)
{
  double first[3] = {six[0], six[1], six[2]};
  double second[3] = {six[3], six[4], six[5]};
  const double first_norm = std::sqrt(first[0] * first[0] + first[1] * first[1] + first[2] * first[2]);
  if (!std::isfinite(first_norm) || !(first_norm > 1e-8)) {
    return Fail(error, "generated root rotation first column is degenerate");
  }
  for (double &value : first) value /= first_norm;
  const double projection = second[0] * first[0] + second[1] * first[1] + second[2] * first[2];
  for (int i = 0; i < 3; ++i) second[i] -= projection * first[i];
  const double second_norm = std::sqrt(second[0] * second[0] + second[1] * second[1] + second[2] * second[2]);
  if (!std::isfinite(second_norm) || !(second_norm > 1e-8)) {
    return Fail(error, "generated root rotation second column is degenerate");
  }
  for (double &value : second) value /= second_norm;
  const double third[3] = {first[1] * second[2] - first[2] * second[1],
                           first[2] * second[0] - first[0] * second[2],
                           first[0] * second[1] - first[1] * second[0]};
  // Columns: axis one, axis two, axis three.  Row-major 3x3.
  const double matrix[9] = {first[0], second[0], third[0],
                            first[1], second[1], third[1],
                            first[2], second[2], third[2]};
  *quat = QuaternionFromMatrix(matrix);
  return true;
}

bool WindowIsFinite(const JointPoseWindow &window)
{
  for (const JointPoseRow &row : window) {
    for (const float value : row.values) {
      if (!std::isfinite(value)) return false;
    }
  }
  return true;
}
}  // namespace

bool RecordedReferenceSource::Load(const std::string &motion_json_bytes,
                                  const std::vector<std::string> &joint_order, std::string *error)
{
  return motion_.Load(motion_json_bytes, joint_order, error);
}

bool RecordedReferenceSource::Begin(const Eigen::Quaternionf &robot_anchor_w, std::string *error)
{
  if (motion_.frame_count() <= 0) return Fail(error, "recorded reference holds no frames");
  if (!ValidQuaternion(robot_anchor_w)) return Fail(error, "recorded reference robot anchor is invalid");
  if (!motion_.SetEntryAlignment(robot_anchor_w, error, 0)) return false;
  motion_.Reset();
  if (error) error->clear();
  return true;
}

bool RecordedReferenceSource::FrameAt(long long index, JointPoseFrame *frame, bool *clamped,
                                     std::string *error) const
{
  if (frame == nullptr) return Fail(error, "recorded frame output is null");
  if (clamped != nullptr) *clamped = false;
  if (motion_.frame_count() <= 0) return Fail(error, "recorded reference holds no frames");
  if (index < 0) return Fail(error, "recorded reference index is negative");
  const long long tail = installed_tail();
  long long selected = index;
  if (selected > tail) {
    selected = tail;
    if (clamped != nullptr) *clamped = true;
  }
  MotionReference::Frame reference;
  if (!motion_.FrameAt(static_cast<int>(selected), &reference, error)) return false;
  frame->q = reference.q;
  frame->dq = reference.dq;
  frame->anchor = reference.anchor;
  return true;
}

long long RecordedReferenceSource::installed_tail() const
{
  return static_cast<long long>(motion_.frame_count()) - 1LL;
}

void GeneratedReference::Clear()
{
  std::lock_guard<std::mutex> lock(mutex_);
  frames_ = std::array<JointPoseFrame, kGeneratedRows>{};
  base_ = 0;
  generation_index_ = 0;
  installed_ = false;
  last_yaw_delta_rad_ = 0.0F;
  last_centre_heading_ = Eigen::Quaternionf::Identity();
}

bool GeneratedReference::Begin(const Eigen::Quaternionf &robot_anchor_w, std::string *error)
{
  if (!ValidQuaternion(robot_anchor_w)) return Fail(error, "generated reference robot anchor is invalid");
  Clear();
  if (error) error->clear();
  return true;
}

bool GeneratedReference::InstallWindow(const JointPoseWindow &window, const JointPoseStats &stats,
                                      const std::vector<std::string> &joint_names, const WaistIndices &waist,
                                      const Eigen::Quaternionf &centre_heading, long long generation_index,
                                      float *yaw_delta_rad, std::string *error)
{
  if (yaw_delta_rad == nullptr) return Fail(error, "generated reference yaw delta output is null");
  if (!stats.valid) return Fail(error, "generated reference statistics are not valid");
  if (!WindowIsFinite(window)) return Fail(error, "generated reference window contains a non-finite value");
  if (static_cast<int>(joint_names.size()) != kJointCount) {
    return Fail(error, "generated reference joint order has " + std::to_string(joint_names.size()) +
                           " entries, expected 31");
  }
  if (waist.yaw < 0 || waist.pitch < 0 || waist.roll < 0) {
    return Fail(error, "generated reference requires the waist yaw, pitch and roll joint indices");
  }
  if (waist.yaw >= kJointCount || waist.pitch >= kJointCount || waist.roll >= kJointCount) {
    return Fail(error, "generated reference waist joint index is outside the 31-joint order");
  }
  if (generation_index < 0) return Fail(error, "generated reference generation index is negative");
  if (!ValidQuaternion(centre_heading)) {
    return Fail(error, "generated reference centre heading quaternion is invalid");
  }
  for (int channel = 0; channel < kChannels; ++channel) {
    const float deviation = stats.std[static_cast<std::size_t>(channel)];
    if (!std::isfinite(stats.mean[static_cast<std::size_t>(channel)]) || !std::isfinite(deviation) ||
        !(deviation > 0.0F)) {
      return Fail(error, "generated reference statistics channel " + std::to_string(channel) +
                             " is not a finite mean with a positive finite std");
    }
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (installed_ && generation_index < base_) {
      return Fail(error, "generated reference generation index " + std::to_string(generation_index) +
                             " is below the installed base " + std::to_string(base_));
    }
  }

  // Build the whole table before the swap, so a refusal leaves the installed rows untouched.
  std::array<JointPoseFrame, kGeneratedRows> frames{};
  const Eigen::Quaterniond heading(static_cast<double>(centre_heading.w()), static_cast<double>(centre_heading.x()),
                                   static_cast<double>(centre_heading.y()), static_cast<double>(centre_heading.z()));
  for (int row = 0; row < kGeneratedRows; ++row) {
    const JointPoseRow &normalized = window[static_cast<std::size_t>(kCurrentRow + row)];
    double raw[kChannels];
    for (int channel = 0; channel < kChannels; ++channel) {
      const std::size_t index = static_cast<std::size_t>(channel);
      raw[channel] = static_cast<double>(stats.mean[index]) +
                     static_cast<double>(stats.std[index]) * static_cast<double>(normalized.values[index]);
    }
    double root_six[6];
    for (int channel = 0; channel < 6; ++channel) root_six[channel] = raw[channel];
    Eigen::Quaterniond local;
    if (!Rot6DToQuaternion(root_six, &local, error)) {
      if (error) *error = "generated row " + std::to_string(row) + ": " + *error;
      return false;
    }
    const Eigen::Quaterniond root = heading * local;
    JointPoseFrame &frame = frames[static_cast<std::size_t>(row)];
    frame.q = Eigen::VectorXf(kJointCount);
    frame.dq = Eigen::VectorXf(kJointCount);
    for (int joint = 0; joint < kJointCount; ++joint) {
      frame.q[joint] = static_cast<float>(raw[kJointPositionOffset + joint]);
      frame.dq[joint] = static_cast<float>(raw[kJointVelocityOffset + joint]);
    }
    const Eigen::Quaternionf root_world(static_cast<float>(root.w()), static_cast<float>(root.x()),
                                        static_cast<float>(root.y()), static_cast<float>(root.z()));
    const Eigen::Vector3f waist_ypr(frame.q[waist.yaw], frame.q[waist.pitch], frame.q[waist.roll]);
    if (!ComputeX2TorsoOrientation(root_world, waist_ypr, &frame.anchor, error)) {
      if (error) *error = "generated row " + std::to_string(row) + ": " + *error;
      return false;
    }
  }

  float delta = 0.0F;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (installed_) {
      const double previous = YawOf(Eigen::Quaterniond(
          static_cast<double>(last_centre_heading_.w()), static_cast<double>(last_centre_heading_.x()),
          static_cast<double>(last_centre_heading_.y()), static_cast<double>(last_centre_heading_.z())));
      const double change = YawOf(heading) - previous;
      delta = static_cast<float>(std::atan2(std::sin(change), std::cos(change)));
    }
    frames_ = frames;
    base_ = generation_index;
    generation_index_ = generation_index;
    installed_ = true;
    last_yaw_delta_rad_ = delta;
    last_centre_heading_ = centre_heading;
  }
  *yaw_delta_rad = delta;
  if (error) error->clear();
  return true;
}

bool GeneratedReference::FrameAt(long long index, JointPoseFrame *frame, bool *clamped,
                                std::string *error) const
{
  if (frame == nullptr) return Fail(error, "generated frame output is null");
  if (clamped != nullptr) *clamped = false;
  std::lock_guard<std::mutex> lock(mutex_);
  if (!installed_) return Fail(error, "generated reference holds no installed window");
  if (index < base_) {
    return Fail(error, "generated reference index " + std::to_string(index) +
                           " is below the installed base " + std::to_string(base_));
  }
  const long long tail = base_ + kFutureSteps;
  long long selected = index;
  if (selected > tail) {
    selected = tail;
    if (clamped != nullptr) *clamped = true;
  }
  *frame = frames_[static_cast<std::size_t>(selected - base_)];
  return true;
}

long long GeneratedReference::installed_tail() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!installed_) return -1;
  return base_ + kFutureSteps;
}

bool GeneratedReference::installed() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return installed_;
}

long long GeneratedReference::installed_base() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return base_;
}

long long GeneratedReference::generation_index() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return generation_index_;
}

float GeneratedReference::last_yaw_delta_rad() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return last_yaw_delta_rad_;
}

}  // namespace x2::joint_pose
