#pragma once

// The joint-pose family's reference-free tracker adapter.
//
// The adapter owns the four things the tracker's 226-wide observation needs from the family
// rather than from the graph: the compiled ObservationPlan, the gap-checked measured history, the
// installed reference source and the reference index.  It is a PolicyAdapter, so the runner can
// hand it to SourceRunnerBase unchanged, and it is the only place that assembles the observation.
//
// Two measured frames, two different sources:
//   - `ctx.pelvis_quat_w` is the ROOT of the 68-channel window.  The training windows were built
//     from `root_link_quat_w`, so the torso anchor must never be substituted here.
//   - `ctx.robot_anchor_quat_w` is the TORSO anchor the `motion_anchor_ori_b` term is measured
//     against.  The reference frame supplies the other side of that error.
// A context without a received pelvis IMU is refused, never patched from the torso.
//
// The measured-row clock follows the manager's source stamps: `imu_source_stamp_us` when it is
// valid, otherwise the newest `joint_receive_mono_us`.  Two consecutive rows more than
// `history_gap_ticks` control periods apart discard the ring, so a window never states a history
// the robot did not have.  The adapter has no manager tick, and it does not invent one.

#include <atomic>
#include <mutex>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "x2_rl_deploy_controller/joint_pose_reference.h"
#include "x2_rl_deploy_controller/joint_pose_window.h"
#include "x2_rl_deploy_controller/observation_plan.h"
#include "x2_rl_deploy_controller/policy_adapter.h"

/// The joint-pose tracker's adapter.  One instance per runner.
class JointPoseReferenceAdapter final : public PolicyAdapter
{
 public:
  /// Copy the metadata and the reference statistics, and record the preview offset the plan must
  /// compile with.  `Validate` compiles the plan; a successful `Init` alone does not.
  void Init(const PolicyMetadata &metadata, int lookahead_steps,
            const x2::joint_pose::JointPoseStats &stats);

  /// Compile the reference-free tracking plan.  Refuses an invalid statistics block, a
  /// non-positive lookahead, or any plan whose width is not the tracker's 226 values.
  bool Validate(std::string *error) override;

  /// Fill the history ring from `context`, then assemble one observation.  Before the reference
  /// can serve the current index the observation is zero-filled and `ready()` stays false: the
  /// ring must keep filling while an engagement is being prepared, and the runner never runs its
  /// engine until `ready()` is true.
  bool BuildObservation(const AdapterObsContext &context, Eigen::VectorXf *observation,
                        std::string *error) override;

  /// Convert the raw action with the tracker metadata's own scales and gains.
  bool BuildTarget(const Eigen::VectorXf &raw_action, double gain_multiplier, AdapterTarget *target,
                   std::string *error) override;

  /// Bind the reference source.  The adapter borrows it; the runner owns it.
  bool AttachReference(x2::joint_pose::JointPoseReferenceSource *reference, std::string *error);
  void ClearReference();

  /// True when a reference can serve the current index.  Updated by every observation build.
  bool ready() const;

  long long reference_index() const;
  int lookahead_steps() const { return lookahead_steps_; }

  /// Advance exactly one step.  The runner calls this only for an accepted receipt.
  void AdvanceIndex();

  /// History, index and entry alignment for the next engagement.  The attached source is kept.
  void ResetEpisode();

  bool HistoryComplete() const;

  /// Encode the ring into a clean 41 x 68 window plus the centre heading.  Refuses an incomplete
  /// ring.  The window's rows 8..40 are zero: they are sampled, not measured.
  bool BuildHistoryWindow(x2::joint_pose::JointPoseWindow *window, Eigen::Quaternionf *centre_heading,
                          std::string *error) const;

  /// Record the entry yaw alignment `YawOnly(robot_anchor) * YawOnly(reference frame 0).conjugate()`.
  /// For the recorded source this is the same value `RecordedReferenceSource::Begin` applies, so a
  /// fresh source records the exact alignment; `Begin` remains the authority on re-engagement.
  void SetEntryAlignment(const Eigen::Quaternionf &robot_anchor, std::string *error);
  const Eigen::Quaternionf &entry_alignment() const { return entry_alignment_; }

  // --- runner seam ---------------------------------------------------------------------
  /// The entry gesture of the attached source, serialized against observation builds.
  bool BeginReference(const Eigen::Quaternionf &robot_anchor, std::string *error);
  x2::joint_pose::JointPoseReferenceSource *reference() const { return reference_; }
  /// Latest measured torso anchor seen by `BuildObservation`.
  Eigen::Quaternionf measured_anchor() const;

  /// Descriptor defaults.  The adoption sets them from the verified bundle contract.
  void SetHistoryGapTicks(int gap_ticks);
  void SetMaxSourceAgeSeconds(double seconds);

 private:
  bool PushMeasured(const x2::joint_pose::MeasuredRow &row, const AdapterObsContext &context,
                    std::string *error);

  mutable std::mutex history_mutex_;
  x2::joint_pose::MeasuredHistory history_;
  bool has_last_clock_{false};
  bool last_clock_valid_{false};
  bool last_clock_was_source_stamp_{false};
  long long last_clock_{0};
  long long synthetic_tick_{0};
  double max_source_age_seconds_{0.5};

  mutable std::mutex index_mutex_;
  long long reference_index_{0};

  mutable std::mutex reference_mutex_;
  x2::joint_pose::JointPoseReferenceSource *reference_{nullptr};
  std::atomic<bool> frames_ready_{false};

  mutable std::mutex measured_mutex_;
  Eigen::Quaternionf measured_anchor_{Eigen::Quaternionf::Identity()};
  bool has_measured_anchor_{false};

  int lookahead_steps_{0};
  Eigen::VectorXf default_joint_pos_{0, 1};
  x2::joint_pose::JointPoseStats stats_{};
  ObservationPlan plan_{};
  Eigen::Quaternionf entry_alignment_{Eigen::Quaternionf::Identity()};
  bool validated_{false};
};
