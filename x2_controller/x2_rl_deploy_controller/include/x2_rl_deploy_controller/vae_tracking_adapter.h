#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <Eigen/Geometry>

#include "x2_rl_deploy_controller/anchor_contract.h"
#include "x2_rl_deploy_controller/policy_adapter.h"

/// Immutable motion samples loaded from a VAE bundle. Lookup is deliberately pure: it never
/// advances a clock; the runtime advances the accepted-step token separately.
class MotionReference
{
 public:
  struct Frame { Eigen::VectorXf q; Eigen::VectorXf dq; Eigen::Quaternionf anchor{Eigen::Quaternionf::Identity()}; };
  bool Load(const std::string &json_bytes, const std::vector<std::string> &expected_joint_order,
            std::string *error);
  /// `entry_frame` selects which reference frame supplies the yaw the alignment targets.  Frame zero
  /// is right for a motion played from its start; a prepared history that begins at a later frame
  /// must align on that frame instead, or the injected prefix and the plan share the wrong yaw.
  bool SetEntryAlignment(const Eigen::Quaternionf &robot_anchor, std::string *error,
                         int entry_frame = 0);
  bool FrameAt(int index, Frame *frame, std::string *error) const;
  bool Current(Frame *frame, std::string *error) const { return FrameAt(current_frame_, frame, error); }
  void Reset() { current_frame_ = 0; endpoint_emitted_ = false; }
  void AcceptStep() { if (current_frame_ + 1 < frame_count_) ++current_frame_; else endpoint_emitted_ = true; }
  int frame_count() const { return frame_count_; }
  int current_frame() const { return current_frame_; }
  double fps() const { return fps_; }
  bool at_endpoint() const { return frame_count_ > 0 && current_frame_ == frame_count_ - 1; }
  bool endpoint_emitted() const { return endpoint_emitted_; }
  const Eigen::Quaternionf &yaw_alignment() const { return alignment_; }
  const std::string &teacher_id() const { return teacher_id_; }
  void set_teacher_id(const std::string &id) { teacher_id_ = id; }

 private:
  std::vector<Frame> frames_;
  std::vector<std::string> joint_order_;
  std::string teacher_id_;
  int frame_count_{0};
  int current_frame_{0};
  double fps_{0.0};
  Eigen::Quaternionf alignment_{Eigen::Quaternionf::Identity()};
  bool aligned_{false};
  bool endpoint_emitted_{false};
};

struct VaeDeploymentContract
{
  std::string policy_id, model_id, contract_id, teacher_id;
  int version{0};
  int reference_dim{0}, conditioning_dim{0}, latent_dim{0}, action_dim{0};
  /// Seconds the `motion_lookahead` block reaches past the current reference frame.  Zero for a
  /// version-1 contract; a wider reference layout requires a positive value because the lane
  /// assembles that block from the reference motion.
  double lookahead_s{0.0};
  double control_hz{0.0}, control_period_s{0.0}, reference_fps{0.0};
  std::string endpoint;
  std::vector<std::string> joint_names;
  std::vector<float> default_joint_position, action_scales, kp, kd;
  std::string normalized_action_semantics;
  std::string anchor_name, anchor_source, deployment_measurement_requirement;
  int anchor_body_index{-1};
  ImuSource imu_source{ImuSource::PELVIS};
  AnchorContract anchor_contract;
  bool valid{false};
};

/// One member (teacher motion) of a multi-teacher VAE bundle. The cohort student is shared:
/// one encoder/decoder pair governs every member, while each member carries its own
/// deployment contract, motion table, parity fixture and teacher identity.
struct VaeMemberPayload
{
  MotionReference motion;  ///< loader-validated motion table (never advanced by the loader)
  /// This member's own validated deployment contract. Members agree on the shared student and
  /// on the control action shape, but each contract names its own contract_id and provenance;
  /// evidence that names the member must read this, never the bundle's member-0 contract.
  VaeDeploymentContract contract;
  std::string contract_sha256;  ///< this member's contract.json bytes, as declared by the descriptor
  std::string motion_sha256, parity_sha256;
  std::string teacher_id;
  int motion_frames{0};
  double motion_fps{0.0};
};

struct VaeBundlePayload
{
  VaeDeploymentContract contract;  ///< member 0's contract (the graphs/gains every member shares)
  MotionReference motion;         ///< display alias of member 0's motion (runtime uses its own copy)
  std::vector<unsigned char> descriptor_bytes, contract_bytes, motion_bytes, parity_bytes;
  std::vector<unsigned char> encoder_bytes, decoder_bytes;
  std::string descriptor_sha256, contract_sha256, motion_sha256, parity_sha256;
  std::string encoder_sha256, decoder_sha256;
  /// Every bundle exposes at least one member: a v2 bundle synthesizes member 0 from its
  /// single motion/parity pair, a v3 bundle lists one member per teacher. The runtime never
  /// mutates these; it copies the selected member's motion into its own active reference.
  std::vector<VaeMemberPayload> members;
  int descriptor_version{2};
  int member_count() const { return static_cast<int>(members.size()); }
  /// Return the member at `member_index`. Out-of-range and negative indices wrap modulo the
  /// member count; an empty member list yields null (never dereferenced: a loaded bundle always
  /// has at least one member).
  const VaeMemberPayload *SelectedMember(int member_index) const;
};

struct VaeSensorSnapshot
{
  Eigen::Vector3f projected_gravity{Eigen::Vector3f::Zero()};
  Eigen::Vector3f gyro{Eigen::Vector3f::Zero()};
  Eigen::VectorXf joint_position{0, 1};
  Eigen::VectorXf joint_velocity{0, 1};
  Eigen::Quaternionf pelvis_quat_w{Eigen::Quaternionf::Identity()};
  Eigen::Quaternionf torso_quat_w{Eigen::Quaternionf::Identity()};
  Eigen::Vector3f waist_ypr{Eigen::Vector3f::Zero()};
};

/// A generation-tagged request. Reference, conditioning and previous action are immutable
/// copies from one sensor snapshot; inference code must pass this object to both graphs.
struct VaeInferenceRequest
{
  std::string policy_id, model_id, contract_id;
  uint64_t engagement_generation{0};
  uint64_t policy_step_token{0};
  int reference_frame{0};
  int64_t source_time_us{0};
  std::vector<float> reference;
  std::vector<float> conditioning;
  std::vector<float> previous_action;
};

/// Ordinal `member_index + 1` rendered shortlex base-7 over the digit alphabet {3..9}, prefixed
/// with `r`. Member 0 is `r3`, member 6 is `r9`, member 7 is `r33`.
std::string VaeMemberRid(int member_index);

/// Strict inverse of VaeMemberRid. Accepts only a leading `r` followed by one or more digits in
/// [3..9], and a value in [1, member_count]. On success writes the 0-based member index.
bool ParseVaeMemberRid(std::string_view text, int member_count, int *member_index, std::string *error);

class VaeTrackingAdapter
{
 public:
  bool Init(const VaeDeploymentContract &contract, MotionReference *motion, std::string *error);
  /// `entry_frame` is the reference frame the entry yaw alignment targets.  It is frame zero for a
  /// motion played from its start, and the prepared-history start frame when a reference history is
  /// injected (`DiffusionLaneConfig::history_injection`).
  bool Begin(const Eigen::Quaternionf &robot_anchor, std::string *error, int entry_frame = 0);
  bool BuildRequest(const VaeSensorSnapshot &sensor, const std::vector<float> &previous_action,
                    uint64_t generation, uint64_t step_token, int64_t source_time_us,
                    VaeInferenceRequest *request, std::string *error) const;
  bool BuildTarget(const std::vector<float> &raw_action, double gain_multiplier,
                   AdapterTarget *target, std::string *error) const;
  const VaeDeploymentContract &contract() const { return contract_; }
  const AnchorContract &anchor_contract() const { return contract_.anchor_contract; }
  MotionReference *motion() const { return motion_; }

 private:
  VaeDeploymentContract contract_;
  MotionReference *motion_{nullptr};
  /// Reference frames the `motion_lookahead` block reaches past the current frame.  Zero when the
  /// contract declares the version-1 reference layout.
  int lookahead_steps_{0};
  bool initialized_{false};
  bool begun_{false};
};

/// Parse and strictly validate the producer's exact v2 contract JSON.
bool ParseVaeDeploymentContract(const std::string &json_bytes, VaeDeploymentContract *contract,
                                std::string *error);
