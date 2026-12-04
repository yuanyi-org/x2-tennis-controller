#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include <Eigen/Dense>

/**
 * @brief Command targets produced from a raw action (metadata-driven conversion).
 */
struct AdapterTarget
{
  // q = default + a * action_scale, already ordered by joint_names.
  Eigen::VectorXd position;
  Eigen::VectorXd stiffness;
  Eigen::VectorXd damping;
};

/// Compatibility is intentionally explicit.  Existing path-based deployments used metadata
/// before the history/flatten/clip declarations existed; only this named legacy profile may
/// synthesize the known zero-history/unbounded-clip values.  New named-policy loading must
/// pass REQUIRE_EXPORTED_OBSERVATION_CONTRACT.
enum class MetadataCompatibilityProfile
{
  LEGACY_X2_OBSERVATION_V1,
  REQUIRE_EXPORTED_OBSERVATION_CONTRACT,
};

/**
 * @brief Metadata embedded in the exported policy ONNX (mjlab export_metadata).
 *
 * The velocity export carries everything the controller needs to build observations and
 * commands: joint names and order, default positions, PD gains, the action order and its
 * per-action scales, the actor observation term order and per-term scales, and the command names.
 * The action order is optional; without it one action drives each joint, which is what every export
 * written before the key existed declares.  Missing or malformed metadata is an actionable load
 * error naming the key - the controller never guesses an ordering.
 */
struct PolicyMetadata
{
  std::vector<std::string> joint_names;            // 31: joint_pos/joint_vel term order AND the gain order
  // Optional action order: one entry per value of the raw action vector.  Every export written
  // before this key existed declares no action order, and then the action width IS the joint count
  // - which is the 102- and 105-wide layouts, one action per joint.  A tennis export that leaves
  // `head_yaw_joint` and `head_pitch_joint` uncommanded names the 29 joints it does drive, so the
  // `actions` observation term and the ONNX output are 29 wide over the same 31 joints.  The vector
  // order is the action order: index i of the raw action belongs to entry i.
  std::vector<std::string> action_joint_names;
  // Action index -> index in `joint_names`, one entry per ACTION, built by ParsePolicyMetadata in
  // the pass that validates the action order.  The conversion runs on every control cycle, so it
  // reads this map instead of comparing 29 action names against 31 joint names per call;
  // BuildAdapterTarget re-checks it in one linear pass, because a hand-built metadata never went
  // through the parser.  Empty when the metadata was built by hand, and identity (action i ->
  // joint i) when the export declares no action order.
  std::vector<int>         action_joint_indices;
  std::vector<double>      default_joint_pos;      // per JOINT (31)
  std::vector<double>      joint_stiffness;        // per JOINT (31)
  std::vector<double>      joint_damping;          // per JOINT (31)
  std::vector<double>      action_scale;           // per ACTION (31, or 29 when action_joint_names is declared)
  std::vector<std::string> observation_names;      // actor term order
  std::vector<double>      observation_terms_scale;// one per observation term
  std::vector<std::string> command_names;          // e.g. ["twist"] -> 3 values

  // Optional per-term sensor provenance written by the exporter, aligned with
  // observation_names: one entry per term, empty for a term not backed by a sensor.
  // All three are empty for an export that does not declare them, which is every model
  // exported before this metadata existed. They are the authority for which physical IMU
  // backs `base_ang_vel` (see ResolveImuSource); a partly-declared set is a load error.
  std::vector<std::string> observation_terms_sensor_name;
  std::vector<std::string> observation_terms_sensor_site;
  std::vector<std::string> observation_terms_sensor_body;

  // Preview offset, in control ticks, that the export declares for its `motion_lookahead`
  // term.  0 -- the value every export written before the key existed keeps -- means the term
  // is disabled and has width 0.  A positive value widens the term to 2 * joint_count values:
  // one reference frame of joint positions followed by its joint velocities.  It is an offset,
  // not a count: the graph reads one preview frame, not a stack of frames.
  int motion_lookahead_steps{0};

  // Per-term element counts derived only for recognized terms. Unknown terms are -1;
  // callers must compile an adapter-family observation plan rather than guess a joint size.
  std::map<std::string, int> term_sizes;

  // Validated v1 deployment declarations.  The only implemented behavior is zero history,
  // flatten-history=true, and unbounded [-inf, inf] clipping for every term.
  std::vector<int>  observation_terms_history_length;
  std::vector<bool> observation_terms_flatten_history_dim;
  bool              has_supported_observation_contract{false};
  MetadataCompatibilityProfile observation_contract_profile{
      MetadataCompatibilityProfile::REQUIRE_EXPORTED_OBSERVATION_CONTRACT};
};

/// Element count of the raw action vector the export declares: the number of names in
/// `action_joint_names` when the export declares one, and the joint count otherwise (every export
/// that drives all of its joints, i.e. the 102- and 105-wide layouts).
int PolicyActionWidth(const PolicyMetadata &metadata);

/// Element count of one recognized actor observation term, or -1 for an unknown term.  This is
/// the same rule that fills `PolicyMetadata::term_sizes`; it is exposed so a caller can locate a
/// term inside an adapter-built observation without duplicating the layout.
///
/// `motion_lookahead` is `2 * joint_count` when the export declares a positive preview offset
/// and 0 otherwise, so every export that declares none keeps the disabled term and an identical
/// layout.  The default argument is that zero declaration.
///
/// `action_count` is the declared action width (`PolicyActionWidth`), and decides the width of the
/// `actions` term.  0 means "this caller has no declared action order", which is the same as the
/// joint count: every export that names no `action_joint_names` drives one action per joint.
int RecognizedTermSize(const std::string &term, int joint_count, const std::vector<std::string> &command_names,
                       int motion_lookahead_steps = 0, int action_count = 0);

/// Keys the velocity adapter requires in the ONNX metadata.
extern const char *const kRequiredMetadataKeys[];

/// Element count of the velocity adapter's observation for one export, derived from the model's own
/// `observation_names` and the recognised width of each term, summed in that order.
///
/// Three layouts are accepted, because these are the three the adapter can assemble:
///
///   * the six standing terms, in order:
///     base_ang_vel, projected_gravity, joint_pos, joint_vel, actions, command
///     -> base_ang_vel(3) projected_gravity(3) joint_pos(31) joint_vel(31) actions(31) command(3)
///     = 102 for the 31-joint X2, one action per joint;
///   * the same six terms in the same order, followed by the tennis term `ball_pos` LAST
///     (ball centre in the plate frame, three values) -> 105 for the 31-joint X2;
///   * the same six terms followed by the tennis history term `ball_hist_pelvis` LAST (three ball
///     samples in the pelvis frame, four values each, 12 wide) -> 112 for the 31-joint X2.
///     That layout is the one whose export also names 29 action joints, so its `actions` term and
///     its ONNX output are 29 wide, not the joint count: base_ang_vel(3) projected_gravity(3)
///     joint_pos(31) joint_vel(31) actions(29) command(3) ball_hist_pelvis(12) = 112.
///
/// Any other layout returns -1: a missing, repeated, reordered or extra term, and a ball term
/// anywhere but last.  Every width comes from the names - the joint count for the joint terms, the
/// declared action order for `actions`, the fixed sample count for the ball terms - so the call
/// never reads a configuration flag.  A caller that sizes an ONNX input or a runner from this
/// value must refuse an export that returns -1 rather than guess a width.
int VelocityObservationWidth(const PolicyMetadata &metadata);

/// The tennis ball term a velocity export ends with, derived from the last name in
/// `observation_names`.  The two layouts are distinct terms with different widths, so callers ask
/// which one the export declares instead of testing "has a ball term".
enum class VelocityBallTerm
{
  NONE,      ///< no ball term: the 102-wide standing layout
  POSITION,  ///< `ball_pos` last: the ball centre in the plate frame, 3 values (the 105-wide layout)
  HISTORY    ///< `ball_hist_pelvis` last: three ball samples in the pelvis frame, 12 values (112 wide)
};

/// Which ball term the export declares, as its LAST observation term.  `NONE` for every layout
/// without one.
VelocityBallTerm VelocityObservationBallTerm(const PolicyMetadata &metadata);

/// True when the export's velocity layout carries the tennis `ball_pos` term, i.e. it is the
/// 105-wide layout.  `ball_pos` is accepted only as the LAST term, so its presence in
/// `observation_names` is the whole test; the 112-wide history layout declares `ball_hist_pelvis`
/// instead and does NOT answer true here (ask `VelocityObservationDeclaresBallHistory`).  Derived
/// from the metadata alone, never from a configuration flag: the runtime that fills the term and
/// the evidence record that counts its absences cannot disagree about whether the model reads it.
bool VelocityObservationDeclaresBall(const PolicyMetadata &metadata);

/// True when the export's velocity layout carries the tennis `ball_hist_pelvis` term, i.e. it is
/// the 112-wide layout.  Same rule as `VelocityObservationDeclaresBall`, for the other term.
bool VelocityObservationDeclaresBallHistory(const PolicyMetadata &metadata);

/// True when the export declares either ball term, i.e. it is a tennis layout (105 or 112 wide).
/// This is the test for "the loaded export reads a ball", not for which term it reads.
bool VelocityObservationDeclaresBallTerm(const PolicyMetadata &metadata);

/// Which ONNX session the inference worker should run this tick.
enum class InferenceLane
{
  SKIP,      ///< transient layout/policy mismatch at a mid-RL switch: retry next tick
  STANDING,  ///< velocity/standing session (plain obs -> actions)
  TRACKING   ///< tracking session (obs + time_step -> actions + reference)
};

/// Pure per-tick lane decision for the inference worker, extracted for unit tests.
///
/// Consistency rule: the session is chosen by the OBSERVATION LAYOUT, and the layout
/// must agree with the active policy. The two can disagree for up to one control period
/// after a mid-RL policy switch: the keyboard thread flips `tracking_active` immediately,
/// while the control loop rewrites the observation snapshot at 500 Hz. Feeding the stale
/// layout to the new policy's session makes ONNX Runtime throw (the standing model
/// rejects a 164-wide tracking observation with "Got invalid dimensions for input:
/// obs"), which latches the robot (2026-09-22 run 20260922T070117Z, stop_reason
/// inference_exception). A mismatch is transient: skip the tick and let the next
/// control cycle rewrite the snapshot (one 20 ms tick, inside the 100 ms action
/// timeout; the control loop bridges it with the has_reference filter + damping).
inline InferenceLane DecideInferenceLane(bool tracking_active, bool tracking_configured, long long obs_size,
                                         long long standing_obs_size, long long tracking_obs_size)
{
  if (tracking_active) {
    if (tracking_configured && obs_size == tracking_obs_size) return InferenceLane::TRACKING;
    return InferenceLane::SKIP;  // tracking active, but the snapshot is not tracking-shaped yet
  }
  if (obs_size == standing_obs_size) return InferenceLane::STANDING;
  return InferenceLane::SKIP;  // standing active, but a tracking-shaped snapshot is still live
}

/// Parse the standard key=value ONNX metadata pairs into a PolicyMetadata.
/// Returns false and fills `error` (naming the offending key) when a required key is
/// missing or a value does not match the joint count / term structure.
/// `profile` controls only the three v1 observation-processing declarations (history,
/// flatten-history, clipping). It never supplies a term layout, scales, joints, or commands.
bool ParsePolicyMetadata(const std::map<std::string, std::string> &metadata, PolicyMetadata *out, std::string *error,
                         MetadataCompatibilityProfile profile = MetadataCompatibilityProfile::LEGACY_X2_OBSERVATION_V1);

/// Convert a raw action into command targets using metadata values, ordered by `joint_names`:
///   position  = default_joint_pos + action * action_scale   (for every joint an action drives)
///   stiffness = joint_stiffness * gain_multiplier
///   damping   = joint_damping   * gain_multiplier
///
/// The action-to-joint mapping is by name when the export declares `action_joint_names`: action i
/// drives the joint with that name, `action_scale` is indexed by ACTION, and the per-joint vectors
/// (`default_joint_pos`, `joint_stiffness`, `joint_damping`) by JOINT.  An export that names no
/// action order keeps the one-action-per-joint mapping, so the 102- and 105-wide layouts convert
/// exactly as before.
///
/// `hold_position`, when non-null, is the operator's hold target in `joint_names` order - the same
/// target `JointCommandPipeline::Params::jd_pose` carries for JOINT_DEFAULT.  Every joint the
/// export does not command is held at it, with that joint's own exported gains.  Such a joint has
/// no other source of position, so a named action subset without a hold target is refused rather
/// than given a made-up value.
/// Returns false on size mismatch, an unknown or repeated action name, a missing hold target, or
/// any non-finite value (the caller latches).
bool BuildAdapterTarget(const PolicyMetadata &metadata, const Eigen::VectorXf &raw_action, double gain_multiplier,
                        AdapterTarget *target, std::string *error,
                        const Eigen::VectorXd *hold_position = nullptr);

/// One ball-history sample of the `ball_hist_pelvis` term: the ball centre in the PELVIS frame and
/// the age of that sample.  The term carries `kBallHistorySampleCount` of them, in wire order.
struct BallHistorySample
{
  Eigen::Vector3f ball_center_pelvis{Eigen::Vector3f::Zero()};
  // Seconds between the sample's measurement and this observation, so 0 means "measured on this
  // tick" and a stale sample keeps a large value.
  float age_s{0.0F};
};

/// Three samples, so the history term is 12 values wide: each sample contributes its three pelvis-
/// frame coordinates followed by its age.
inline constexpr int kBallHistorySampleCount = 3;
inline constexpr int kBallHistoryValuesPerSample = 4;
inline constexpr int kBallHistoryWidth = kBallHistorySampleCount * kBallHistoryValuesPerSample;

/// The twelve values of the `ball_hist_pelvis` term in wire order, plus the flag that says whether
/// they are measurements.  With `values_valid` false the values are zeros and the adapter writes
/// zeros, exactly as it does for an absent `ball_pos`.
struct BallHistoryObservation
{
  Eigen::Matrix<float, kBallHistoryWidth, 1> values{Eigen::Matrix<float, kBallHistoryWidth, 1>::Zero()};
  bool values_valid{false};
};

/**
 * @brief Adapter interface: turns runtime state into observations and raw actions into
 * command targets, driven entirely by the model's own metadata.
 */
struct AdapterObsContext
{
  // Body-frame angular velocity of the resolved IMU source: the pelvis gyro by default, or
  // the torso gyro when the policy's metadata declares the torso IMU.
  Eigen::Vector3f ang_vel{Eigen::Vector3f::Zero()};
  // Quaternion-derived projected gravity (unit gravity rotated into the body frame).
  // Always the pelvis (root) measurement: it is the trained frame in every export.
  Eigen::Vector3f projected_gravity{Eigen::Vector3f::Zero()};
  // Actual tracking anchor's body-to-world orientation, reconstructed by the
  // runtime from the contract-selected source (pelvis IMU directly for a pelvis
  // anchor, pelvis IMU + waist FK for a torso anchor with the pelvis IMU, or the
  // measured torso IMU directly for a torso anchor with the torso IMU). It is
  // independent of the pelvis-frame gyro/gravity above and unused by velocity.
  Eigen::Quaternionf robot_anchor_quat_w{Eigen::Quaternionf::Identity()};

  // HAL joint state indexed by PolicyMetadata::joint_names position (already mapped).
  Eigen::VectorXf joint_pos{0, 1};   // absolute positions
  Eigen::VectorXf joint_vel{0, 1};

  // Previous accepted raw action (zeroed at RL entry / reset), `PolicyActionWidth` values wide: one
  // value per labelled action, so 29 for the 112-wide tennis layout and 31 for the others.
  Eigen::VectorXf prev_action{0, 1};

  // Velocity command (lin_x, lin_y, ang_z). Fixed zero for the standing release.
  Eigen::Vector3f command{Eigen::Vector3f::Zero()};

  // Ball CENTRE in the PLATE frame, metres: the term the tennis export appends to the velocity
  // observation as `ball_pos`.  The plate frame has the `tennis_racket` body axes and its origin at
  // the centre of the plate's top surface; the value is produced by
  // `x2::tennis::camera_point_to_plate` from the camera-frame estimate and the measured joints.
  // `has_ball_pos` is the validity flag: with it false the adapter writes zeros and never treats
  // the default below as a measurement.
  Eigen::Vector3f ball_pos_plate{Eigen::Vector3f::Zero()};
  bool has_ball_pos{false};

  // The tennis history term `ball_hist_pelvis`: three samples of the ball centre in the PELVIS
  // frame, each with its own age.  The runtime is the only writer; it fills them from the
  // perception history through the camera-to-pelvis forward kinematics, newest FIRST, so sample 0
  // is the freshest and the ages increase with the sample index.  The adapter reads them through
  // BallHistoryObs() and writes zeros while `has_ball_history` is false.
  std::array<BallHistorySample, kBallHistorySampleCount> ball_history_samples{};
  bool has_ball_history{false};

  /// The twelve values the `ball_hist_pelvis` term carries, in wire order: each sample's three
  /// pelvis-frame coordinates then its age, newest sample first.  The adapter reads only this
  /// accessor, so the wire layout of the term lives in one place.  Without a history the values are
  /// zeros and `values_valid` is false, the same fail-closed shape as an absent `ball_pos`.
  BallHistoryObservation BallHistoryObs() const;

  // Immutable source provenance captured with this assembly (not sampled again at logging time).
  int64_t imu_source_stamp_us{0};
  bool imu_source_stamp_valid{false};

  int64_t imu_receive_mono_us{0};
  std::vector<int64_t> joint_source_stamp_us;
  std::vector<uint8_t> joint_source_stamp_valid;
  std::vector<int64_t> joint_receive_mono_us;

  // Raw IMU orientations actually held for this tick, independent of which one the contract
  // selected. The raw pelvis quaternion is preserved for consumers that need the pelvis
  // frame regardless of the anchor; the runtime report on real IMU frames asks for exactly
  // that. has_* say whether the corresponding topic has been received at all, so an absent
  // sensor is never read as an identity rotation.
  Eigen::Quaternionf pelvis_quat_w{Eigen::Quaternionf::Identity()};
  bool has_pelvis_imu{false};
  // Raw torso (chest) IMU orientation; identity until the chest topic is received.
  Eigen::Quaternionf torso_quat_w{Eigen::Quaternionf::Identity()};
  bool has_torso_imu{false};
};

class PolicyAdapter
{
 public:
  virtual ~PolicyAdapter() = default;

  /// Validate the model signature and metadata. Fills `error` and returns false on
  /// mismatch - the caller must treat that as an integrity fault.
  virtual bool Validate(std::string *error) = 0;

  /// Assemble the flat observation vector in metadata order. Returns false on any
  /// non-finite value or size mismatch (caller latches).
  virtual bool BuildObservation(const AdapterObsContext &ctx, Eigen::VectorXf *obs, std::string *error) = 0;

  /// Convert a raw action vector into command targets with metadata gains.
  /// `gain_multiplier` scales stiffness/damping (standing commissioning only).
  virtual bool BuildTarget(const Eigen::VectorXf &raw_action, double gain_multiplier, AdapterTarget *target,
                           std::string *error) = 0;

  const PolicyMetadata &metadata() const { return metadata_; }

 protected:
  PolicyMetadata metadata_;
};
