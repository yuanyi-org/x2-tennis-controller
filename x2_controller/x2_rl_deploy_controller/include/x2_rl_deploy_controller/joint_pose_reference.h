#pragma once

// The tracker's reference behind one interface, with the two sources the joint-pose family uses:
// a recorded clip (the control arm) and the generated window (the lane).
//
// Both answer `FrameAt(absolute_index)` in the world frame, so the observation builder and the
// runner never branch on which source is installed.  `Begin` is the entry gesture: the recorded
// source captures the entry yaw alignment there, and the generated source validates the anchor
// and drops any previous install.
//
// GeneratedReference is written by the regenerator thread and read by the manager thread, so its
// frame table is replaced under one lock: a reader sees either the previous install or the new
// one, never a half-written table.

#include <array>
#include <mutex>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "x2_rl_deploy_controller/joint_pose_types.h"
#include "x2_rl_deploy_controller/vae_tracking_adapter.h"

namespace x2::joint_pose
{
class JointPoseReferenceSource
{
 public:
  virtual ~JointPoseReferenceSource() = default;

  /// Entry gesture: called once when the lane takes ownership, before any `FrameAt`.
  virtual bool Begin(const Eigen::Quaternionf &robot_anchor_w, std::string *error) = 0;

  /// One reference frame at an absolute tick index.  `clamped` reports that the index passed the
  /// installed tail and the tail row was returned instead.
  virtual bool FrameAt(long long index, JointPoseFrame *frame, bool *clamped, std::string *error) const = 0;

  /// Highest absolute index this source can serve.
  virtual long long installed_tail() const = 0;

  /// Source name for evidence: "recorded" or "generated".
  virtual const char *kind() const = 0;
};

/// The recorded control arm over a bundled `mjlab-vae-motion` v2 table.  `Begin` applies the
/// entry yaw alignment the table needs (all later frames are returned aligned), so the frames this
/// source returns are already comparable with the measured world anchor.
class RecordedReferenceSource : public JointPoseReferenceSource
{
 public:
  /// Load and validate the motion table against the tracker's joint order.  Called once.
  bool Load(const std::string &motion_json_bytes, const std::vector<std::string> &joint_order,
            std::string *error);

  bool Begin(const Eigen::Quaternionf &robot_anchor_w, std::string *error) override;
  bool FrameAt(long long index, JointPoseFrame *frame, bool *clamped, std::string *error) const override;
  long long installed_tail() const override;
  const char *kind() const override { return "recorded"; }

  const MotionReference &motion() const { return motion_; }

 private:
  MotionReference motion_;
};

/// The generated arm: the denoised window converted to world-frame reference rows.
class GeneratedReference : public JointPoseReferenceSource
{
 public:
  /// Convert the 33 generated rows (window rows 8..40) of one denoised window and install them
  /// at absolute indices `generation_index + 0 .. generation_index + 32`.
  ///
  /// Each row is denormalized with `stats`, its six root channels are re-orthonormalized with
  /// Gram-Schmidt, the result is composed with `centre_heading`, and the anchor quaternion is the
  /// torso orientation built from that root and the row's own waist angles:
  /// `ComputeX2TorsoOrientation(root, [q[yaw], q[pitch], q[roll]])`.
  ///
  /// `yaw_delta_rad` receives the wrapped heading change against the previous install, and 0 on
  /// the first install.  Refused, with the previous install intact: a null output, invalid
  /// statistics, a non-finite window, a missing waist index, a waist index outside the joint
  /// order, a non-finite/degenerate centre heading, and a generation index below the installed
  /// base.
  bool InstallWindow(const JointPoseWindow &window, const JointPoseStats &stats,
                     const std::vector<std::string> &joint_names, const WaistIndices &waist,
                     const Eigen::Quaternionf &centre_heading, long long generation_index,
                     float *yaw_delta_rad, std::string *error);

  bool Begin(const Eigen::Quaternionf &robot_anchor_w, std::string *error) override;
  bool FrameAt(long long index, JointPoseFrame *frame, bool *clamped, std::string *error) const override;
  long long installed_tail() const override;
  const char *kind() const override { return "generated"; }

  /// Drop every installed row.  Called when the lane ends ownership.
  void Clear();

  bool installed() const;
  long long installed_base() const;
  long long generation_index() const;
  float last_yaw_delta_rad() const;

 private:
  mutable std::mutex mutex_;
  std::array<JointPoseFrame, kGeneratedRows> frames_{};
  long long base_{0};
  long long generation_index_{0};
  bool installed_{false};
  float last_yaw_delta_rad_{0.0F};
  Eigen::Quaternionf last_centre_heading_{Eigen::Quaternionf::Identity()};
};

}  // namespace x2::joint_pose
