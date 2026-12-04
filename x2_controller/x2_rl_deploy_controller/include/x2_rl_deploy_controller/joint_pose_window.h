#pragma once

// Heading-local encoding of measured control ticks into the 68-channel window, plus the
// gap-checked ring of measured rows the encoder consumes.
//
// Behaviour authority: mjlab `scripts/experiments/joint_space_prepare/prepare.py`
// (`quat_from_yaw`, `quat_mul`, `yaw_of`, `quat_to_6d`, `segment_windows`).  The encoder is
// the inverse-free first half of that function: rotate every row by `Rz(-yaw(centre))` with the
// Hamilton product, pack the first matrix column then the second, append `q` then `dq`, and
// z-score each of the 68 channels.  No projection, no clip and no clamp is applied.

#include <array>
#include <string>

#include <Eigen/Geometry>

#include "x2_rl_deploy_controller/joint_pose_types.h"

namespace x2::joint_pose
{
/// Encode the measured block of one window.
///
/// `rows[0..7]` become window rows 0..7 (the clean history).  `rows[8]` is the centre row: it
/// supplies the heading of the frame and writes no window row, because window row 8 is the
/// generation row and is sampled, not measured.  `centre_heading` receives `Rz(yaw(rows[8]))`,
/// the heading that was removed, so a consumer composes it back with
/// `world = centre_heading * local`.  Window rows 8..40 are left zero.
///
/// Refused, with the output untouched: a null output, invalid statistics, a row whose `q` or
/// `dq` is not 31 wide, any non-finite value, or a degenerate/non-finite root quaternion.
bool EncodeMeasuredWindow(const std::array<MeasuredRow, kMeasuredRows> &rows, const JointPoseStats &stats,
                          JointPoseWindow *window, Eigen::Quaternionf *centre_heading, std::string *error);

/// The ring of measured rows one window encoding needs, filled once per control tick.
///
/// `Complete()` is true after `kMeasuredRows` gap-free pushes.  A push whose `gap_ticks` exceeds
/// the tolerance, and a push whose tick does not advance, discard the ring first: a window built
/// across a gap would state a history the robot never had.
class MeasuredHistory
{
 public:
  explicit MeasuredHistory(int gap_tolerance_ticks = kHistoryGapTicks);

  void Clear();

  /// Append one measured tick.  `gap_ticks` is the number of control ticks between this row and
  /// the previous accepted row (1 for two consecutive ticks).
  void Push(const MeasuredRow &row, long long tick, int gap_ticks);

  bool Complete() const { return filled_ == kMeasuredRows; }

  /// Tick of the newest accepted row, or -1 before the first push.
  long long newest_tick() const;

  /// Encode the ring through `EncodeMeasuredWindow`.  Refuses an incomplete ring.
  bool BuildWindow(const JointPoseStats &stats, JointPoseWindow *window, Eigen::Quaternionf *heading,
                   std::string *error) const;

 private:
  int gap_tolerance_ticks_{kHistoryGapTicks};
  std::array<MeasuredRow, kMeasuredRows> rows_{};
  std::array<long long, kMeasuredRows> ticks_{};
  int filled_{0};
};

}  // namespace x2::joint_pose
