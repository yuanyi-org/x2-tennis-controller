// Heading-local window encoding for the joint-pose flow family.
//
// The arithmetic mirrors prepare.py::segment_windows step by step and evaluates it in float64
// before the single float32 store, which is where the Python code casts too:
//   yaw    = atan2(2 (w z + x y), 1 - 2 (y^2 + z^2))          (yaw_of, unit or not)
//   rotate = (cos(-yaw/2), 0, 0, sin(-yaw/2))                  (quat_from_yaw(-yaw))
//   local  = rotate * root_quat_w                              (quat_mul, Hamilton)
//   six    = m00, m10, m20, m01, m11, m21                      (quat_to_6d, column major pair)
// The root quaternion enters unnormalized, exactly as the dataset's stored quaternions do: a
// normalization here would re-derive the frame instead of reproducing it.

#include "x2_rl_deploy_controller/joint_pose_window.h"

#include <cmath>
#include <string>

namespace x2::joint_pose
{
namespace
{
bool Fail(std::string *error, const std::string &text)
{
  if (error) *error = text;
  return false;
}

bool RowIsFinite(const MeasuredRow &row)
{
  if (!row.root_quat_w.coeffs().allFinite()) return false;
  if (!std::isfinite(row.root_quat_w.norm())) return false;
  for (Eigen::Index i = 0; i < row.q.size(); ++i) {
    if (!std::isfinite(row.q[i])) return false;
  }
  for (Eigen::Index i = 0; i < row.dq.size(); ++i) {
    if (!std::isfinite(row.dq[i])) return false;
  }
  return true;
}

/// prepare.py `quat_to_6d`, in the order the six channels are packed.
void QuatTo6D(const Eigen::Quaterniond &quat, double six[6])
{
  const double w = quat.w(), x = quat.x(), y = quat.y(), z = quat.z();
  const double xx = x * x, yy = y * y, zz = z * z;
  const double xy = x * y, xz = x * z, yz = y * z;
  const double wx = w * x, wy = w * y, wz = w * z;
  six[0] = 1.0 - 2.0 * (yy + zz);
  six[1] = 2.0 * (xy + wz);
  six[2] = 2.0 * (xz - wy);
  six[3] = 2.0 * (xy - wz);
  six[4] = 1.0 - 2.0 * (xx + zz);
  six[5] = 2.0 * (yz + wx);
}
}  // namespace

bool EncodeMeasuredWindow(const std::array<MeasuredRow, kMeasuredRows> &rows, const JointPoseStats &stats,
                          JointPoseWindow *window, Eigen::Quaternionf *centre_heading, std::string *error)
{
  if (window == nullptr) return Fail(error, "joint-pose window output is null");
  if (centre_heading == nullptr) return Fail(error, "joint-pose centre heading output is null");
  if (!stats.valid) return Fail(error, "joint-pose reference statistics are not valid");
  for (int channel = 0; channel < kChannels; ++channel) {
    const float mean = stats.mean[static_cast<std::size_t>(channel)];
    const float deviation = stats.std[static_cast<std::size_t>(channel)];
    if (!std::isfinite(mean) || !std::isfinite(deviation) || !(deviation > 0.0F)) {
      return Fail(error, "joint-pose reference statistics channel " + std::to_string(channel) +
                             " is not a finite mean with a positive finite std");
    }
  }
  // Validate every consumed row before any write, so a refusal leaves the output untouched.
  for (int index = 0; index < kMeasuredRows; ++index) {
    const MeasuredRow &row = rows[static_cast<std::size_t>(index)];
    if (row.q.size() != kJointCount || row.dq.size() != kJointCount) {
      return Fail(error, "measured row " + std::to_string(index) + " has " +
                             std::to_string(row.q.size()) + " positions and " +
                             std::to_string(row.dq.size()) +
                             " velocities, expected 31 and 31");
    }
    if (!RowIsFinite(row)) {
      return Fail(error, "measured row " + std::to_string(index) + " contains a non-finite value");
    }
    if (!(row.root_quat_w.norm() > 1e-6F)) {
      return Fail(error, "measured row " + std::to_string(index) + " has a degenerate root quaternion");
    }
  }

  const Eigen::Quaternionf &centre = rows[kPastSteps].root_quat_w;
  const double yaw = std::atan2(
      2.0 * (static_cast<double>(centre.w()) * centre.z() + static_cast<double>(centre.x()) * centre.y()),
      1.0 - 2.0 * (static_cast<double>(centre.y()) * centre.y() +
                   static_cast<double>(centre.z()) * centre.z()));
  const double half = -yaw * 0.5;
  const Eigen::Quaterniond rotate(std::cos(half), 0.0, 0.0, std::sin(half));

  JointPoseWindow encoded{};
  for (int index = 0; index < kPastSteps; ++index) {
    const MeasuredRow &row = rows[static_cast<std::size_t>(index)];
    const Eigen::Quaterniond root(static_cast<double>(row.root_quat_w.w()), static_cast<double>(row.root_quat_w.x()),
                                  static_cast<double>(row.root_quat_w.y()), static_cast<double>(row.root_quat_w.z()));
    double six[6];
    QuatTo6D(rotate * root, six);
    JointPoseRow &target = encoded[static_cast<std::size_t>(index)];
    double raw[kChannels];
    for (int channel = 0; channel < 6; ++channel) raw[channel] = six[channel];
    for (int joint = 0; joint < kJointCount; ++joint) {
      raw[kJointPositionOffset + joint] = static_cast<double>(row.q[joint]);
      raw[kJointVelocityOffset + joint] = static_cast<double>(row.dq[joint]);
    }
    for (int channel = 0; channel < kChannels; ++channel) {
      const double mean = static_cast<double>(stats.mean[static_cast<std::size_t>(channel)]);
      const double deviation = static_cast<double>(stats.std[static_cast<std::size_t>(channel)]);
      target.values[static_cast<std::size_t>(channel)] = static_cast<float>((raw[channel] - mean) / deviation);
    }
  }

  const double heading_half = yaw * 0.5;
  *centre_heading =
      Eigen::Quaternionf(static_cast<float>(std::cos(heading_half)), 0.0F, 0.0F,
                         static_cast<float>(std::sin(heading_half)));
  *window = encoded;
  if (error) error->clear();
  return true;
}

MeasuredHistory::MeasuredHistory(int gap_tolerance_ticks)
: gap_tolerance_ticks_(gap_tolerance_ticks < 0 ? kHistoryGapTicks : gap_tolerance_ticks)
{
}

void MeasuredHistory::Clear()
{
  rows_ = std::array<MeasuredRow, kMeasuredRows>{};
  ticks_ = std::array<long long, kMeasuredRows>{};
  filled_ = 0;
}

void MeasuredHistory::Push(const MeasuredRow &row, long long tick, int gap_ticks)
{
  if (filled_ > 0) {
    const bool gap_too_large = gap_ticks > gap_tolerance_ticks_;
    const bool tick_did_not_advance = tick <= ticks_[static_cast<std::size_t>(filled_ - 1)];
    if (gap_too_large || tick_did_not_advance) Clear();
  }
  if (filled_ == kMeasuredRows) {
    for (int i = 1; i < kMeasuredRows; ++i) {
      rows_[static_cast<std::size_t>(i - 1)] = rows_[static_cast<std::size_t>(i)];
      ticks_[static_cast<std::size_t>(i - 1)] = ticks_[static_cast<std::size_t>(i)];
    }
    --filled_;
  }
  rows_[static_cast<std::size_t>(filled_)] = row;
  ticks_[static_cast<std::size_t>(filled_)] = tick;
  ++filled_;
}

long long MeasuredHistory::newest_tick() const
{
  if (filled_ == 0) return -1;
  return ticks_[static_cast<std::size_t>(filled_ - 1)];
}

bool MeasuredHistory::BuildWindow(const JointPoseStats &stats, JointPoseWindow *window,
                                 Eigen::Quaternionf *heading, std::string *error) const
{
  if (!Complete()) {
    return Fail(error, "measured history holds " + std::to_string(filled_) + " of " +
                           std::to_string(kMeasuredRows) + " gap-free rows");
  }
  return EncodeMeasuredWindow(rows_, stats, window, heading, error);
}

}  // namespace x2::joint_pose
