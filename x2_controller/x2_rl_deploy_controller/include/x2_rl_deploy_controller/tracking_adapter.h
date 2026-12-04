#pragma once

#include <string>
#include <vector>

#include "x2_rl_deploy_controller/anchor_contract.h"
#include "x2_rl_deploy_controller/observation_plan.h"
#include "x2_rl_deploy_controller/policy_adapter.h"

/**
 * @brief Adapter for the motion-tracking policy (obs + time_step -> actions + reference).
 *
 * The tracking export (x2_qianghuo_dr.onnx) bundles the motion reference: the model takes
 * the observation AND a scalar motion time step, and besides the actions it outputs the
 * reference joint positions/velocities and body tables AT that time step (the buffers are
 * indexed by time_step, independent of the observation - mjlab's _OnnxMotionModel). The
 * controller therefore closes the loop as:
 *   obs uses the reference from the previous inference; inference advances the motion clock.
 *
 * Observation layout of the deployed export (verified against the ONNX metadata, n = 31):
 *   command(2n) motion_lookahead(0) motion_anchor_ori_b(6) base_ang_vel(3)
 *   joint_pos(n) joint_vel(n) actions(n)                                    = 164
 *
 *   command           = cat(reference joint_pos, joint_vel) at the current motion frame
 *   motion_lookahead  = empty: the training run used lookahead_s = 0.0, so the export
 *                       contributes nothing here. A future export with lookahead enabled
 *                       changes the layout and must be rejected, not guessed around.
 *   motion_anchor_ori_b = first two columns of the rotation matrix of the motion anchor in
 *                       the selected robot anchor frame, flattened row-major:
 *                       [m00, m01, m10, m11, m20, m21] (same convention as mjlab's
 *                       motion_anchor_ori_b and the simulator path).
 *   base_ang_vel      = gyro of the resolved IMU source: the pelvis gyro from
 *                       /imu/torso/state by default, or the torso gyro from
 *                       /imu/chest/state when the export declares the torso IMU
 *   joint_pos         = measured - default_joint_pos (tracking metadata defaults)
 *   joint_vel         = measured
 *   actions           = previous accepted raw action
 *
 * The motion's world yaw is aligned onto the robot's yaw at engagement (yaw-only), exactly
 * like the simulator path: the motion keeps its authored roll/pitch and is rotated to face
 * the same direction the robot faces.
 *
 * The reference state (current frame's joint_pos/vel + anchor quaternion) is single-writer:
 * the control loop thread owns BeginTracking/UpdateReference/BuildObservation.
 *
 * The anchor frame and the IMU source are both resolved from the ONNX metadata, never from
 * the caller: `anchor_body_name` selects the reference frame, and the declared sensor
 * provenance of the `base_ang_vel` term selects which physical IMU the runtime must read.
 * There is no launch flag and no per-policy YAML override for either.
 */
/// The adapter's pre-probe state: the reference is seeded by the engagement probe, so this
/// answer is normal until an RL request arrives.  It is a named constant so a caller can tell
/// "not ready yet, by design" from a real observation failure without matching prose; the text
/// is unchanged because it is what the manager prints.
inline constexpr char kTrackingReferenceNotSeeded[] =
    "tracking reference has not been seeded (RL must start after the probe)";
class TrackingAdapter : public PolicyAdapter
{
 public:
  /// Store the parsed metadata, the expected signature, and the anchor body selection from
  /// the ONNX metadata (anchor_body_name / body_names custom keys).  The anchor contract
  /// is resolved here but validated by Validate(); gravity-only plans resolve to
  /// NONE/index -1 regardless of unused anchor metadata.
  void Init(const PolicyMetadata &metadata, const std::string &expect_input, const std::string &expect_output,
            const std::string &anchor_body_name, const std::vector<std::string> &body_names);

  bool Validate(std::string *error) override;
  bool BuildObservation(const AdapterObsContext &ctx, Eigen::VectorXf *obs, std::string *error) override;
  bool BuildTarget(const Eigen::VectorXf &raw_action, double gain_multiplier, AdapterTarget *target,
                   std::string *error) override;

  /// Reset the motion clock and reference at RL engagement.  `robot_anchor_quat_w`
  /// is the actual selected anchor body-to-world orientation (the pelvis IMU directly
  /// for a pelvis anchor, the pelvis IMU + waist FK for a torso anchor read from the
  /// pelvis IMU, or the measured torso IMU for a torso anchor read from the torso IMU
  /// - see the resolved contract).
  /// probe_ref_pos/_vel are the reference tables at the start frame; probe_anchor is
  /// the reference anchor's world orientation.
  /// Captures the yaw-only alignment motion -> robot anchor.
  /// Returns false and preserves cached state when any input is invalid (non-finite,
  /// degenerate or size mismatch).  Error details are exposed via begin_tracking_failed()
  /// / begin_tracking_error().
  bool BeginTracking(const Eigen::Quaternionf &robot_anchor_quat_w, const Eigen::VectorXf &probe_ref_pos,
                     const Eigen::VectorXf &probe_ref_vel, const Eigen::Quaternionf &probe_anchor_quat_w,
                     double start_frame, double frames_per_tick);

  /// Consume one inference's reference outputs and advance the motion clock.
  /// Returns false when body_quat_w is malformed or the selected reference quaternion
  /// is invalid (non-finite or degenerate).  On failure the cached reference state and
  /// motion clock are preserved unchanged and the error is exposed via
  /// reference_update_error() / reference_update_failed().
  bool UpdateReference(const Eigen::VectorXf &joint_pos_out, const Eigen::VectorXf &joint_vel_out,
                       const Eigen::MatrixXf &body_quat_w, double lookup_time_step);
  bool UpdateReference(const Eigen::VectorXf &joint_pos_out, const Eigen::VectorXf &joint_vel_out,
                       const Eigen::MatrixXf &body_quat_w)
  {
    return UpdateReference(joint_pos_out, joint_vel_out, body_quat_w, time_step_);
  }



  /// Pin the motion clock (settle hold): while held, UpdateReference still refreshes the
  /// reference tables at the current frame but does NOT advance the clock — the harness
  /// release window in the simulator uses this so the clip does not advance while the
  /// robot drops out of the bands. Idempotent; released by HoldReference(false).
  void HoldReference(bool hold)
  {
    hold_reference_ = hold;
  }

  bool reference_held() const { return hold_reference_; }
  bool reference_update_failed() const { return reference_update_failed_; }
  std::string reference_update_error() const { return reference_update_error_; }
  bool begin_tracking_failed() const { return begin_tracking_failed_; }
  std::string begin_tracking_error() const { return begin_tracking_error_; }

  TrackingAnchor selected_anchor() const { return anchor_contract_.anchor; }
  /// The resolved immutable anchor contract.  body_index is -1 for NONE anchors.
  const AnchorContract &anchor_contract() const { return anchor_contract_; }
  /// Physical IMU backing the IMU-derived terms (resolved from the export's declared
  /// sensor provenance; PELVIS for a legacy export that declares none).
  ImuSource imu_source() const { return anchor_contract_.imu_source; }
  const std::string &orientation_source() const { return anchor_contract_.orientation_source; }

  struct DiagnosticReference
  {
    bool valid{false};
    double cached_lookup_time_step{0.0};
    bool effective_table_frame_known{false};
    double effective_table_frame{0.0};

    Eigen::VectorXf pos{0, 1};
    Eigen::VectorXf vel{0, 1};
    Eigen::Quaternionf reference_anchor{Eigen::Quaternionf::Identity()};
    Eigen::Quaternionf yaw_alignment{Eigen::Quaternionf::Identity()};
  };
  DiagnosticReference diagnostic_reference() const
  {
    DiagnosticReference d;
    d.valid = reference_valid_; d.cached_lookup_time_step = reference_frame_;
    d.effective_table_frame_known = false; d.effective_table_frame = 0.0;
    d.pos = ref_pos_; d.vel = ref_vel_;
    d.reference_anchor = ref_anchor_quat_; d.yaw_alignment = align_rot_; return d;
  }

  double time_step() const { return time_step_; }
  int    anchor_body_index() const { return anchor_contract_.body_index; }
  const std::string &anchor_body_name() const { return anchor_contract_.body_name; }
  const std::vector<std::string> &body_names() const { return body_names_; }

  /// Compiled startup contract for the selected export. Runtime integration must use
  /// observation_plan().total_width(), not ObsSize(), for loaded tracking policies.
  const ObservationPlan &observation_plan() const { return observation_plan_; }
  int observation_size() const { return observation_plan_.total_width(); }
  /// Legacy layout helper retained only until runtime fixed-width call sites are replaced.
  /// It names the old anchor-only 164 contract and must not select a loaded policy's width.
  static int ObsSize(int joint_count) { return 5 * joint_count + 9; }

 private:
  ObservationPlan      observation_plan_;
  Eigen::VectorXf      defaults_{0, 1};
  Eigen::VectorXf      observation_buffer_{0, 1};

  std::string              expect_input_{"obs"};
  std::string              expect_output_{"actions"};

  std::string              anchor_body_name_;
  std::vector<std::string> body_names_;

  double start_frame_{0.0};
  double frames_per_tick_{1.0};
  double time_step_{0.0};
  double reference_frame_{0.0};
  // Settle hold: when true, UpdateReference refreshes the tables but freezes the clock.
  bool hold_reference_{false};

  // Single resolved source of truth for frame, reference row and sensor source.
  // Resolved shared contract (populated by Init; validated by Validate).
  AnchorContract    anchor_contract_;

  // Reference at the frame used to build the observation (from the previous inference).
  Eigen::VectorXf ref_pos_{0, 1};
  Eigen::VectorXf ref_vel_{0, 1};
  // Motion anchor orientation (world) at that frame; aligned onto the robot by align_rot_.
  Eigen::Quaternionf ref_anchor_quat_{Eigen::Quaternionf::Identity()};
  Eigen::Quaternionf align_rot_{Eigen::Quaternionf::Identity()};  // yaw-only: motion -> robot
  bool               aligned_{false};
  bool               reference_valid_{false};
  // Reference update error state; set false at the start of every UpdateReference.
  bool               reference_update_failed_{false};
  std::string        reference_update_error_;
  // Begin tracking error state; set false at the start of every BeginTracking.
  bool               begin_tracking_failed_{false};
  std::string        begin_tracking_error_;
};
