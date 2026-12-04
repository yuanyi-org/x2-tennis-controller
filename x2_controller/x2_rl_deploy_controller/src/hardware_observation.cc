// HardwareRuntime: observation assembly and the policy-manager observation feed.
//
// The observation vector the policy reads, the manager's own observation, the per-group metadata
// map and the accepted raw action read-back.
//
// This is a partial-class split: every hardware_*.cc file in this package defines members of
// the one class declared in hardware_runtime.h.

#include "x2_rl_deploy_controller/hardware_runtime.h"
#include "x2_rl_deploy_controller/anchor_contract.h"
#include "x2_rl_deploy_controller/ball_observation_provider.h"
#include "x2_rl_deploy_controller/ball_source.h"
#include "x2_rl_deploy_controller/joint_history.h"
#include "x2_rl_deploy_controller/joint_pose_runner.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"
#include "x2_rl_deploy_controller/tracking_adapter.h"
#include "x2_rl_deploy_controller/ort_value_guard.h"
#include "x2_rl_deploy_controller/runtime_policy_logic.h"
#include "x2_rl_deploy_controller/ort_policy_engine.h"
#include "x2_rl_deploy_controller/tennis_frame.h"
#include "x2_rl_deploy_controller/x2_body_kinematics.h"
#include "x2_rl_deploy_controller/x2_kinematics.h"
#include "x2_rl_deploy_controller/frame_timing.h"
#include "x2_rl_deploy_controller/detail/hardware_runtime_internal.h"

#include <onnxruntime_cxx_api.h>

#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <sstream>
#include <thread>

// The receive diagnostics live in their own namespace; this translation unit names them
// directly.  These using-declarations are file-local.
using x2_rl_deploy_controller::CallbackTicket;
using x2_rl_deploy_controller::ReceiveDebug;
using x2_rl_deploy_controller::ReceiveCallbackProbe;
using x2_rl_deploy_controller::ReceiveSnapshot;
using x2_rl_deploy_controller::ReceiveTopic;
using x2_rl_deploy_controller::ReceiveTopicName;
using x2_rl_deploy_controller::SourceStampState;
using x2_rl_deploy_controller::TopicDiagnostics;
using x2_rl_deploy_controller::kReceiveTopicCount;

// The file-local helpers of the partial-class split live in one detail header; this
// translation unit names the ones it uses.
using x2::detail::ProjectedGravity;
using x2::detail::EncodeSensorSnapshot;

// The provider retains exactly as many estimates as the `ball_hist_pelvis` term carries; a change
// on one side must not silently truncate or duplicate the term.
static_assert(x2::d5::kBallHistoryDepth == kBallHistorySampleCount,
              "ball history retention depth must match the ball_hist_pelvis term width");

namespace
{
/// Where a tick that wrote zeros for its ball term is counted, where the one console line for a
/// missing estimate goes, and where the capture-time joint-match evidence is recorded.
/// References, not copies: the counters belong to the runtime.
struct BallTermDiagnostics
{
  std::atomic<std::uint64_t> &without_estimate;
  std::atomic<bool>          &missing_logged;
  x2::BallJointMatchEvidence     &joint_match;
  const rclcpp::Logger       &logger;
  const std::string          &topic;
};

/// The topic the configured source really subscribes to.  `source: mocap` refuses a block-level
/// `topic`, so `cfg.topic` still holds the STEREO default on a motion-capture run and naming it in
/// the "no ball estimate" line would send the operator to a topic this launch never reads.
const std::string& ActiveBallTopic(const HardwareConfig::BallObservation& ball)
{
  return ball.source == HardwareConfig::BallSourceKind::kMocap ? ball.mocap.topic : ball.topic;
}

/// The canonical ring index of each metadata joint name, or -1 when the ring does not carry it.
/// `JointHistory` is keyed by the generated model order; the observation metadata order is a
/// different order and must never be used as a ring index.
std::vector<int> RingIndexByMetadataJoint(const PolicyMetadata& metadata)
{
  const auto& canonical = x2::kinematics::JointNames();
  std::vector<int> index(metadata.joint_names.size(), -1);
  for (std::size_t i = 0; i < metadata.joint_names.size(); ++i) {
    for (std::size_t j = 0; j < canonical.size(); ++j) {
      if (metadata.joint_names[i] == canonical[j]) {
        index[i] = static_cast<int>(j);
        break;
      }
    }
  }
  return index;
}

/// The named joint vector at `stamp_us` from the ring, in metadata order.  False when the ring
/// cannot answer or when a metadata joint is not one of the ring's canonical joints; the caller
/// then keeps this tick's measured vector.
bool JointsAtCapture(const x2::JointHistory& history, std::int64_t stamp_us,
                     const PolicyMetadata& metadata, const std::vector<int>& ring_index,
                     std::vector<x2::kinematics::NamedJointValue>* out,
                     x2::JointHistory::Match* match)
{
  std::array<float, x2::JointHistory::kJointCount> position{};
  // A metadata joint the model does not carry cannot be served from the ring.  Check that BEFORE
  // `At()`, because a ring hit is counted inside `At()` and the caller would then record both a
  // hit and a fallback for the same sample.
  for (std::size_t i = 0; i < metadata.joint_names.size(); ++i) {
    if (ring_index[i] < 0) {
      *match = x2::JointHistory::Match::kEmpty;
      return false;
    }
  }
  if (!history.At(stamp_us, &position, match)) return false;
  out->clear();
  out->reserve(metadata.joint_names.size());
  for (std::size_t i = 0; i < metadata.joint_names.size(); ++i) {
    const int ring = ring_index[i];
    out->push_back({metadata.joint_names[i], position[static_cast<std::size_t>(ring)]});
  }
  return true;
}

/// Record one ball sample's outcome in the evidence.  `newest` marks the slot whose outcome and
/// age the 1 Hz line reports: the newest history slot, or the single `ball_pos` sample.  Every
/// slot still contributes to the fallback/future counters.
void RecordJointMatch(x2::BallJointMatchEvidence& evidence, bool used_ring,
                      x2::JointHistory::Match match, long long capture_age_us, bool newest)
{
  if (!used_ring) {
    evidence.fallback.fetch_add(1, std::memory_order_relaxed);
    if (newest) {
      evidence.last.store(x2::BallJointMatch::kFallback, std::memory_order_relaxed);
      evidence.capture_age_us.store(capture_age_us, std::memory_order_relaxed);
    }
    return;
  }
  switch (match) {
    case x2::JointHistory::Match::kExact:
      if (newest) evidence.last.store(x2::BallJointMatch::kExact, std::memory_order_relaxed);
      break;
    case x2::JointHistory::Match::kInterpolated:
      if (newest) evidence.last.store(x2::BallJointMatch::kInterpolated, std::memory_order_relaxed);
      break;
    case x2::JointHistory::Match::kFuture:
      evidence.future.fetch_add(1, std::memory_order_relaxed);
      if (newest) evidence.last.store(x2::BallJointMatch::kFuture, std::memory_order_relaxed);
      break;
    default:
      // At() returns true only for the three cases above.
      break;
  }
  if (newest) evidence.capture_age_us.store(capture_age_us, std::memory_order_relaxed);
}

Eigen::Vector3f CameraPoint(const x2::d5::BallObservation& estimate)
{
  return Eigen::Vector3f(static_cast<float>(estimate.point_m[0]),
                         static_cast<float>(estimate.point_m[1]),
                         static_cast<float>(estimate.point_m[2]));
}

/// The two joint vectors one ball term can convert with: THIS tick's measured vector, and the
/// vector at the sample's capture time when the ring can answer.
struct BallTermJoints
{
  const x2::JointHistory*                                     history{nullptr};
  const std::vector<x2::kinematics::NamedJointValue>*         measured{nullptr};
  const std::vector<int>*                                     ring_index{nullptr};
  const PolicyMetadata*                                       metadata{nullptr};
  long long                                                   now_ros_us{0};

  bool AtCapture(const x2::d5::BallObservation& estimate,
                 std::vector<x2::kinematics::NamedJointValue>* at_stamp,
                 x2::JointHistory::Match* match) const
  {
    if (history == nullptr) {
      *match = x2::JointHistory::Match::kEmpty;
      return false;
    }
    return JointsAtCapture(*history, estimate.capture_stamp_us, *metadata, *ring_index, at_stamp,
                           match);
  }

  const std::vector<x2::kinematics::NamedJointValue>& Joints(
      bool used_ring, const std::vector<x2::kinematics::NamedJointValue>& at_stamp) const
  {
    return used_ring ? at_stamp : *measured;
  }

  void Record(x2::BallJointMatchEvidence& evidence, const x2::d5::BallObservation& estimate,
              bool used_ring, x2::JointHistory::Match match, bool newest) const
  {
    RecordJointMatch(evidence, used_ring, match, now_ros_us - estimate.capture_stamp_us, newest);
  }
};

/// `ball_pos`: one ball centre in the PLATE frame, composed from whichever frame the sample
/// declares and from ONE joint vector, so both ends of the difference are at the sample's capture
/// instant.  A camera-frame sample runs camera -> pelvis -> plate; a pelvis-frame sample runs
/// pelvis -> plate only.
bool FillBallPosTerm(const BallTermJoints& joints, const x2::d5::BallObservation& estimate,
                     BallTermDiagnostics& diagnostics, AdapterObsContext* context,
                     std::string* error)
{
  std::vector<x2::kinematics::NamedJointValue> at_stamp;
  x2::JointHistory::Match                      match = x2::JointHistory::Match::kEmpty;
  const bool used_ring = joints.AtCapture(estimate, &at_stamp, &match);
  joints.Record(diagnostics.joint_match, estimate, used_ring, match, /*newest=*/true);
  Eigen::Vector3f plate_point;
  std::string     frame_error;
  if (!x2::tennis::ball_point_to_plate(CameraPoint(estimate), estimate.frame,
                                       joints.Joints(used_ring, at_stamp), &plate_point,
                                       &frame_error)) {
    if (error != nullptr) {
      *error = "ball position is not convertible to the plate frame: " + frame_error;
    }
    return false;
  }
  context->ball_pos_plate = plate_point;
  context->has_ball_pos   = true;
  return true;
}

/// `ball_hist_pelvis`: the retained samples NEWEST FIRST, each expressed in the pelvis frame OF
/// ITS OWN CAPTURE TIME, which is the frame training stored.  The conversion is dispatched on each
/// sample's own declared frame, so a camera-frame sample runs the camera chain and a pelvis-frame
/// sample is copied, and neither can be mistaken for the other.  The age still tells the actor how
/// old that frame is at this read.  Until three samples have arrived, the unfilled slots repeat the
/// OLDEST available sample WITH THAT SAMPLE'S OWN AGE, so the duplicates carry identical ages and
/// cannot be mistaken for fresh measurements.
bool FillBallHistoryTerm(const BallTermJoints& joints,
                         const x2::d5::BallObservationHistory& history,
                         BallTermDiagnostics& diagnostics, AdapterObsContext* context,
                         std::string* error)
{
  int converted = 0;
  for (int sample = 0; sample < history.count; ++sample) {
    const x2::d5::AgedBallObservation& entry = history.entries[static_cast<std::size_t>(sample)];
    std::vector<x2::kinematics::NamedJointValue> at_stamp;
    x2::JointHistory::Match                      match = x2::JointHistory::Match::kEmpty;
    const bool used_ring = joints.AtCapture(entry.estimate, &at_stamp, &match);
    joints.Record(diagnostics.joint_match, entry.estimate, used_ring, match,
                  /*newest=*/sample == 0);
    Eigen::Vector3f pelvis_point;
    std::string     frame_error;
    if (!x2::tennis::ball_point_to_pelvis(CameraPoint(entry.estimate), entry.estimate.frame,
                                         joints.Joints(used_ring, at_stamp), &pelvis_point,
                                         &frame_error)) {
      if (error != nullptr) {
        *error = "ball history is not convertible to the pelvis frame: " + frame_error;
      }
      return false;
    }
    BallHistorySample& slot = context->ball_history_samples[static_cast<std::size_t>(sample)];
    slot.ball_center_pelvis  = pelvis_point;
    slot.age_s               = static_cast<float>(entry.age_s);
    ++converted;
  }
  if (converted > 0) {
    for (int sample = converted; sample < kBallHistorySampleCount; ++sample) {
      context->ball_history_samples[static_cast<std::size_t>(sample)] =
          context->ball_history_samples[static_cast<std::size_t>(converted - 1)];
    }
    context->has_ball_history = true;
  }
  return true;
}

/// Fill the ball term of one manager observation: `ball_pos` (105-wide layout) or
/// `ball_hist_pelvis` (112-wide layout), whichever the loaded export declares.  A velocity layout
/// declares at most one ball term and only as its LAST term, so at most one branch runs; a layout
/// that declares none, and any non-velocity lane, is left untouched and returns true.
///
/// FRAME CHAIN, both terms (`tennis_frame.h`): the SAMPLE declares which frame its point is in, and
/// the term dispatches on it instead of assuming one.
///
///   * a STEREO sample is `kCameraOptical`: camera_optical -> head_pitch_link is the fixed
///     `stereo_head_front` mount, a NOMINAL CAD value from URDF v1.3.0 and NOT a calibration;
///     head_pitch_link -> pelvis is forward kinematics over the measured head and waist hinges.
///   * a MOTION-CAPTURE sample is already `kPelvisBody`, because the markers are bolted to the
///     pelvis.  It skips the camera mount and the head and waist hinges ENTIRELY: `ball_pos` runs
///     only pelvis -> plate, and `ball_hist_pelvis` only copies the point.  Running the camera
///     chain on it would apply the mount twice and add a 0.6 m head lever to a measurement that
///     never passed either.
///
/// No odometry, no base position and no world frame enters either path: the pelvis is the root body
/// every chain hangs off.  The IMU attitude is not part of it either -- the forward kinematics
/// already expresses the ball in the pelvis BODY frame, which is the frame the term is trained in,
/// so composing the world attitude would rotate twice.  A frame the term cannot honour is a
/// refusal, never a silently unconverted value.
///
/// CAPTURE-TIME JOINTS.  A ball sample is stamped at the camera CAPTURE instant, so its point is
/// converted with the joint angles at that instant, not with the angles of the tick that reads
/// it.  `joint_history` supplies them: an exact entry or a linear interpolation between the two
/// entries that bracket the stamp.  When the ring cannot answer (`kTooOld`, `kGap`, `kEmpty`, or
/// a metadata joint it does not carry) the term keeps the historical behaviour and uses THIS
/// tick's joints; the ball-term counter records the fallback.  `kFuture` (a stamp ahead of the
/// newest entry, i.e. clock skew) uses the newest entry's angles and is counted separately, so a
/// persistent skew is visible instead of hiding behind the fallback.
///
/// A missing estimate is not a refusal: the term stays zero and the tick proceeds.  A present
/// estimate that cannot be expressed in the declared frame is, because a wrong frame is a silent
/// wrong measurement.
bool FillBallObservationTerm(const PolicyMetadata& metadata, bool velocity_layout,
                             const std::string& runner_id, const x2::d5::BallSource* provider,
                             const x2::JointHistory* joint_history, long long now_ros_us,
                             BallTermDiagnostics diagnostics, AdapterObsContext* context,
                             std::string* error)
{
  const bool declares_ball_pos = VelocityObservationDeclaresBall(metadata) && velocity_layout &&
                                 runner_id != policy_family_owner::kJointDefault;
  const bool declares_ball_history = VelocityObservationDeclaresBallHistory(metadata) &&
                                     velocity_layout &&
                                     runner_id != policy_family_owner::kJointDefault;
  if (!declares_ball_pos && !declares_ball_history) return true;

  if (provider != nullptr) {
    std::vector<x2::kinematics::NamedJointValue> measured;
    measured.reserve(metadata.joint_names.size());
    for (std::size_t i = 0; i < metadata.joint_names.size(); ++i) {
      measured.push_back({metadata.joint_names[i], context->joint_pos(static_cast<Eigen::Index>(i))});
    }
    const std::vector<int> ring_index = RingIndexByMetadataJoint(metadata);
    const BallTermJoints   joints{joint_history, &measured, &ring_index, &metadata, now_ros_us};
    if (declares_ball_pos) {
      x2::d5::BallObservation estimate;
      std::string            estimate_reason;
      if (provider->Latest(&estimate, &estimate_reason) &&
          !FillBallPosTerm(joints, estimate, diagnostics, context, error)) {
        return false;
      }
    }
    if (declares_ball_history) {
      x2::d5::BallObservationHistory history;
      std::string                   history_reason;
      if (provider->History(&history, &history_reason) &&
          !FillBallHistoryTerm(joints, history, diagnostics, context, error)) {
        return false;
      }
    }
  }
  if ((declares_ball_pos && !context->has_ball_pos) ||
      (declares_ball_history && !context->has_ball_history)) {
    // No estimate has EVER arrived, or the configuration declares no provider: the adapter writes
    // zeros for the term and the tick still proceeds, so a missing perception process cannot stop
    // the standing holder.  A zero ball vector must never reach the policy in practice - the tennis
    // family refuses engagement until the provider has a value (stage 2b).  Counted once per tick
    // for the velocity lane the manager fed, and logged ONCE, so a misspelled topic or a stopped
    // estimator is visible in evidence without flooding the console at 50 Hz.
    diagnostics.without_estimate.fetch_add(1);
    if (!diagnostics.missing_logged.exchange(true)) {
      const char* const source = provider != nullptr
                                     ? diagnostics.topic.c_str()
                                     : "hardware.ball_observation is not declared in this config";
      RCLCPP_WARN(diagnostics.logger,
                  "policy observation term '%s' has no ball estimate: writing zeros. "
                  "Source: %s. The tennis family refuses engagement until one arrives, and reads "
                  "zeros for the ticks between an engagement and the next estimate.",
                  declares_ball_pos ? "ball_pos" : "ball_hist_pelvis", source);
    }
  }
  return true;
}
}  // namespace

bool HardwareRuntime::MapMetadataToGroups(std::string *error)
{
  (void)error;
  return true;  // mapping is fixed at startup (BuildJointTables); nothing to do per cycle
}

void HardwareRuntime::FeedJointHistory()
{
  // One board copy per 50 Hz inference tick, before any observation is built and independent of
  // the mode, so the ring is already full when an operator engages.
  SensorBoard board;
  CopySensorBoard(&board);
  const auto&      names       = x2::kinematics::JointNames();
  const long long  now_mono_us = NowUs();
  std::array<float, x2::JointHistory::kJointCount> position{};
  long long        worst_receipt_age_us = 0;
  bool             every_receipt_known  = true;
  for (std::size_t i = 0; i < names.size(); ++i) {
    const auto it = board.joints.find(names[i]);
    if (it == board.joints.end()) {
      // A partial board cannot be interpolated joint by joint.  Skip the entry rather than push
      // zeros; the gap is counted and a later lookup across it reports kGap.
      joint_history_.NoteSkippedPush();
      return;
    }
    position[i] = static_cast<float>(it->second.position);
    if (it->second.receive_mono_us <= 0) {
      every_receipt_known = false;
    } else {
      worst_receipt_age_us =
          std::max(worst_receipt_age_us, now_mono_us - it->second.receive_mono_us);
    }
  }
  const long long now_ros_us = this->now().nanoseconds() / 1000;
  if (!every_receipt_known) {
    // One missing receipt time makes the whole board's measurement instant unknowable.  Stamp the
    // entry with the read time and count it, so a mixed-timestamp entry never passes silently.
    joint_history_.NoteUnstampedPush();
    joint_history_.Push(now_ros_us, position);
    return;
  }
  if (worst_receipt_age_us < 0) worst_receipt_age_us = 0;  // receipt ahead of the read: clamp
  joint_history_.Push(now_ros_us - worst_receipt_age_us, position);
}
bool HardwareRuntime::BuildManagerObservation(const std::string& runner_id,
                                                ActivePolicy policy,
                                                std::string* error)
{
  if (policy_manager_ == nullptr) {
    if (error != nullptr) *error = "policy manager is not configured";
    return false;
  }
  const PolicyMetadata* metadata = nullptr;
  std::size_t joint_count = 0;
  ImuSource imu_source = ImuSource::PELVIS;
  const AnchorContract* anchor_contract = nullptr;
  // The tennis family runs the velocity layout over the standing metadata; only the runner id and
  // the previous-action source differ, so every arm below that names STANDING names TENNIS too.
  const bool velocity_layout = policy == ActivePolicy::STANDING || policy == ActivePolicy::TENNIS;
  // The standing lane may run a different export from `policy` (a config's `standing_policy`),
  // with its own layout: 102 wide and every joint commanded, against 112 wide and 29 actions.  A
  // swap is therefore a metadata change, and the observation is built from the metadata of the
  // lane that is running.  The JOINT_DEFAULT hold keeps `metadata_`: it holds the pose of the
  // export the launch was validated against.
  const bool standing_override_lane = policy == ActivePolicy::STANDING &&
                                      runner_id != policy_family_owner::kJointDefault &&
                                      standing_export_configured_;
  if (velocity_layout || runner_id == policy_family_owner::kJointDefault) {
    metadata = standing_override_lane ? &standing_export_metadata_ : &metadata_;
  } else if (policy == ActivePolicy::TRACKING) {
    metadata = &tracking_metadata_;
    imu_source = tracking_adapter_.imu_source();
    anchor_contract = &tracking_adapter_.anchor_contract();
  } else if (policy == ActivePolicy::VENDOR_TRACKING) {
    metadata = &vendor_tracking_metadata_;
  } else if (policy == ActivePolicy::VAE_TRACKING) {
    metadata = &vae_metadata_;
    imu_source = vae_bundle_.contract.imu_source;
    anchor_contract = &vae_bundle_.contract.anchor_contract;
  } else if (ActiveIsPlanLane(policy)) {
    metadata = &diffusion_metadata_;
    imu_source = diffusion_payload_.bootstrap_vae.contract.imu_source;
    anchor_contract = &diffusion_payload_.bootstrap_vae.contract.anchor_contract;
  } else if (policy == ActivePolicy::JOINT_POSE_TRACKING) {
    metadata = &joint_pose_metadata_;
    imu_source = joint_pose_anchor_contract_.imu_source;
    anchor_contract = &joint_pose_anchor_contract_;
  }
  if (metadata == nullptr || metadata->joint_names.empty()) {
    if (error != nullptr) *error = "manager observation metadata is not configured";
    return false;
  }
  joint_count = metadata->joint_names.size();

  AdapterObsContext context;
  VaeSensorSnapshot sensor;
  // The previous-action history is exactly as wide as the action vector: 29 for the 112-wide tennis
  // layout, whose 29 actions span 31 joints, and the joint count for every equal-width layout.  A
  // 31-wide history for a 29-action export is refused by the adapter on every tick.
  const std::size_t action_count =
      velocity_layout ? static_cast<std::size_t>(PolicyActionWidth(*metadata)) : joint_count;
  Eigen::VectorXf previous_action = Eigen::VectorXf::Zero(static_cast<Eigen::Index>(action_count));
  StandingRunner* velocity_runner = policy == ActivePolicy::TENNIS ? tennis_runner_ : standing_runner_;
  if (velocity_layout && runner_id != policy_family_owner::kJointDefault && velocity_runner != nullptr) {
    const std::vector<double> previous = velocity_runner->PreviousActionCopy();
    if (previous.size() == action_count) {
      for (std::size_t i = 0; i < action_count; ++i) previous_action(static_cast<Eigen::Index>(i)) = static_cast<float>(previous[i]);
    }
  } else if (policy == ActivePolicy::TRACKING && tracking_runner_ != nullptr) {
    const std::vector<double> previous = tracking_runner_->PreviousActionCopy();
    if (previous.size() == joint_count) {
      for (std::size_t i = 0; i < joint_count; ++i) previous_action(static_cast<Eigen::Index>(i)) = static_cast<float>(previous[i]);
    }
  } else if (policy == ActivePolicy::VENDOR_TRACKING && vendor_runner_ != nullptr) {
    const std::vector<double> previous = vendor_runner_->PreviousActionCopy();
    if (previous.size() == joint_count) {
      for (std::size_t i = 0; i < joint_count; ++i) previous_action(static_cast<Eigen::Index>(i)) = static_cast<float>(previous[i]);
    }
  } else if (policy == ActivePolicy::JOINT_POSE_TRACKING && joint_pose_runner_ != nullptr) {
    const std::vector<double> previous = joint_pose_runner_->PreviousActionCopy();
    if (previous.size() == joint_count) {
      for (std::size_t i = 0; i < joint_count; ++i) previous_action(static_cast<Eigen::Index>(i)) = static_cast<float>(previous[i]);
    }
  }

  {
    SensorBoard board; CopySensorBoard(&board);  // one stream lock at a time, none held after
    const double* gyro = imu_source == ImuSource::TORSO ? board.chest_ang_vel : board.ang_vel;
    context.ang_vel = Eigen::Vector3f(static_cast<float>(gyro[0]), static_cast<float>(gyro[1]),
                                       static_cast<float>(gyro[2]));
    context.projected_gravity = ProjectedGravity(board.quat[0], board.quat[1],
                                                 board.quat[2], board.quat[3]);
    context.pelvis_quat_w = Eigen::Quaternionf(static_cast<float>(board.quat[0]),
                                               static_cast<float>(board.quat[1]),
                                               static_cast<float>(board.quat[2]),
                                               static_cast<float>(board.quat[3]));
    context.torso_quat_w = Eigen::Quaternionf(static_cast<float>(board.chest_quat[0]),
                                              static_cast<float>(board.chest_quat[1]),
                                              static_cast<float>(board.chest_quat[2]),
                                              static_cast<float>(board.chest_quat[3]));
    context.has_pelvis_imu = board.has_imu;
    context.has_torso_imu = board.has_chest_imu;
    context.joint_pos = Eigen::VectorXf::Zero(static_cast<Eigen::Index>(joint_count));
    context.joint_vel = Eigen::VectorXf::Zero(static_cast<Eigen::Index>(joint_count));
    for (std::size_t i = 0; i < joint_count; ++i) {
      const std::string &joint_name = metadata->joint_names[i];
      const auto lock = cfg_.joint_lock.angle.find(joint_name);
      if (lock != cfg_.joint_lock.angle.end()) {
        // A locked joint's measurement is not trusted: the policy reads the locked angle and zero
        // velocity, and no receipt is required because the lock, not the sensor, is the authority.
        // The command side removes this joint's position loop in PublishGroupCommands.
        context.joint_pos(static_cast<Eigen::Index>(i)) = static_cast<float>(lock->second);
        context.joint_vel(static_cast<Eigen::Index>(i)) = 0.0F;
        continue;
      }
      const auto it = board.joints.find(joint_name);
      if (it == board.joints.end()) {
        if (error != nullptr) *error = "joint '" + joint_name + "' has not been received yet";
        return false;
      }
      context.joint_pos(static_cast<Eigen::Index>(i)) = static_cast<float>(it->second.position);
      context.joint_vel(static_cast<Eigen::Index>(i)) = static_cast<float>(it->second.velocity);
    }
    // The tennis ball term this export declares, if any (`ball_pos` in the plate frame or
    // `ball_hist_pelvis` in the pelvis frame); the frame chain and the missing-estimate rule are
    // stated in `FillBallObservationTerm`.
    const BallTermDiagnostics ball_diagnostics{ball_observations_without_estimate_,
                                               ball_missing_logged_, ball_joint_match_,
                                               this->get_logger(),
                                               ActiveBallTopic(cfg_.ball_observation)};
    if (!FillBallObservationTerm(*metadata, velocity_layout, runner_id, ball_provider_.get(),
                                 &joint_history_, this->now().nanoseconds() / 1000,
                                 ball_diagnostics, &context, error)) {
      return false;
    }
    // The joint-pose window is clocked by the measured source stamps: the resolved IMU's own
    // stamp when it is valid, and otherwise the newest joint receive time.  The rows carry the
    // same clocks so the adapter can discard a history that spans a gap.
    if (policy == ActivePolicy::JOINT_POSE_TRACKING) {
      const bool torso_imu = imu_source == ImuSource::TORSO;
      context.imu_source_stamp_us = torso_imu ? board.chest_imu_stamp_us : board.imu_stamp_us;
      context.imu_source_stamp_valid =
          torso_imu ? board.chest_imu_source_stamp_valid : board.imu_source_stamp_valid;
      context.imu_receive_mono_us =
          torso_imu ? board.chest_imu_receive_mono_us : board.imu_receive_mono_us;
      context.joint_source_stamp_us.assign(joint_count, 0);
      context.joint_source_stamp_valid.assign(joint_count, 0U);
      context.joint_receive_mono_us.assign(joint_count, 0);
      for (std::size_t i = 0; i < joint_count; ++i) {
        const auto joint_it = board.joints.find(metadata->joint_names[i]);
        if (joint_it == board.joints.end()) continue;
        context.joint_source_stamp_us[i] = joint_it->second.stamp_us;
        context.joint_source_stamp_valid[i] = joint_it->second.source_stamp_valid ? 1U : 0U;
        context.joint_receive_mono_us[i] = joint_it->second.receive_mono_us;
      }
    }
    context.prev_action = previous_action;
    if (anchor_contract != nullptr) {
      std::string anchor_error;
      if (!ReadTrackingAnchorOrientation(board, *anchor_contract, &context.robot_anchor_quat_w,
                                              &anchor_error)) {
        if (error != nullptr) *error = anchor_error;
        return false;
      }
    }

    sensor.projected_gravity = context.projected_gravity;
    sensor.gyro = context.ang_vel;
    sensor.joint_position = context.joint_pos;
    sensor.joint_velocity = context.joint_vel;
    sensor.pelvis_quat_w = context.pelvis_quat_w;
    sensor.torso_quat_w = context.torso_quat_w;
    for (int i = 0; i < 3; ++i) {
      const char* const names[] = {"waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"};
      const auto it = board.joints.find(names[i]);
      if (it == board.joints.end()) {
        if (policy == ActivePolicy::VAE_TRACKING || ActiveIsPlanLane(policy)) {
          if (error != nullptr) *error = std::string("joint '") + names[i] + "' has not been received yet";
          return false;
        }
        sensor.waist_ypr(i) = 0.0F;
      } else {
        sensor.waist_ypr(i) = static_cast<float>(it->second.position);
      }
    }
  }

  ObservationAdapterInput input;
  input.joints.reserve(joint_count);
  for (std::size_t i = 0; i < joint_count; ++i) {
    input.joints.push_back(JointObservation{metadata->joint_names[i], context.joint_pos(static_cast<Eigen::Index>(i)),
                                            context.joint_vel(static_cast<Eigen::Index>(i))});
  }
  ImuObservation pelvis;
  pelvis.name = "pelvis";
  for (int i = 0; i < 3; ++i) {
    pelvis.angular_velocity[static_cast<std::size_t>(i)] = context.ang_vel(i);
    pelvis.projected_gravity[static_cast<std::size_t>(i)] = context.projected_gravity(i);
  }
  input.imus.push_back(pelvis);
  const std::vector<double> sensor_values = EncodeSensorSnapshot(sensor);
  if (runner_id == policy_family_owner::kJointDefault) {
    input.values = sensor_values;
  } else if (policy == ActivePolicy::VAE_TRACKING || ActiveIsPlanLane(policy)) {
    input.values = sensor_values;
  } else if (policy == ActivePolicy::STANDING || policy == ActivePolicy::TENNIS) {
    Eigen::VectorXf values;
    if (velocity_runner == nullptr || !velocity_runner->BuildObservation(context, &values, error)) return false;
    input.values.assign(values.data(), values.data() + values.size());
  } else if (policy == ActivePolicy::TRACKING) {
    Eigen::VectorXf values;
    if (tracking_runner_ == nullptr || !tracking_runner_->BuildObservation(context, &values, error)) return false;
    input.values.assign(values.data(), values.data() + values.size());
  } else if (policy == ActivePolicy::VENDOR_TRACKING) {
    Eigen::VectorXf values;
    if (vendor_runner_ == nullptr || !vendor_runner_->BuildObservation(context, &values, error)) return false;
    input.values.assign(values.data(), values.data() + values.size());
  } else if (policy == ActivePolicy::JOINT_POSE_TRACKING) {
    Eigen::VectorXf values;
    if (joint_pose_runner_ == nullptr || !joint_pose_runner_->BuildObservation(context, &values, error)) return false;
    input.values.assign(values.data(), values.data() + values.size());
  }

  const long long captured_us = NowUs();
  std::string submit_error;
  const bool cache_input = policy == ActivePolicy::VAE_TRACKING || ActiveIsPlanLane(policy);
  Observation stored;
  if (!policy_manager_->SubmitObservation(runner_id, input, captured_us, &submit_error,
                                          cache_input ? &stored : nullptr)) {
    if (error != nullptr) *error = submit_error;
    return false;
  }
  if (cache_input) {
    // Cache the exact manager-tagged input, not a separately numbered copy.
    std::lock_guard<std::mutex> lock(manager_observation_mutex_);
    if (policy == ActivePolicy::VAE_TRACKING) {
      manager_vae_observation_ = std::move(stored);
      manager_vae_observation_valid_ = true;
    } else {
      manager_diffusion_observation_ = std::move(stored);
      manager_diffusion_observation_valid_ = true;
    }
  }
  // Evidence: cache this tick's runner input per lane. The recorder never writes evidence here:
  // TickManager selects the owner AFTER the tick and builds the coherent record from this cache,
  // so a handover tick can never pair the predecessor's observation/identity with the
  // successor's action or generation. An entry is valid only for the tick that wrote it: the
  // cache is cleared at the start of every manager tick.
  if (!input.values.empty()) {
    std::lock_guard<std::mutex> elock(manager_evidence_mutex_);
    manager_evidence_cache_.Set(runner_id, input.values);
  }
  if (error != nullptr) error->clear();
  return true;
}

bool HardwareRuntime::FeedManagerObservations(std::string* error)
{
  std::lock_guard<std::mutex> manager_lock(policy_manager_mutex_);
  bool any = false;
  const std::string velocity_owner =
      policy_manager_ != nullptr ? policy_manager_->owner() : std::string();
  const std::string velocity_warming =
      policy_manager_ != nullptr ? policy_manager_->warming_runner() : std::string();
  const std::string tracking_runner = PolicyFamilyOwnerName(PolicyFamilyId::TRACKING);
  // The legacy tracking lane is fed on every tick even when it is not engaged, and its reference
  // is seeded by the engagement probe.  Before any tracking engagement its observation therefore
  // answers "reference has not been seeded" on every tick: that is the lane's normal state, not a
  // missing input.  Propagating it printed "manager observation not ready: tracking reference has
  // not been seeded" every two seconds for the whole life of a standing or tennis launch, where
  // the lane is never used.  It stays an error while that lane is the owner or the warming
  // successor, because then the reference really is a required input this tick.
  const bool tracking_lane_wanted =
      velocity_owner == tracking_runner || velocity_warming == tracking_runner;
  const auto feed = [this, &any, error, tracking_runner, tracking_lane_wanted](
                        const std::string& id, ActivePolicy policy) {
    if (policy == ActivePolicy::STANDING && standing_runner_ == nullptr) return;
    if (policy == ActivePolicy::TENNIS && tennis_runner_ == nullptr) return;
    if (id == policy_family_owner::kJointDefault && joint_default_runner_ == nullptr) return;
    if (policy == ActivePolicy::TRACKING && tracking_runner_ == nullptr) return;
    if (policy == ActivePolicy::VENDOR_TRACKING && vendor_runner_ == nullptr) return;
    if (policy == ActivePolicy::VAE_TRACKING && vae_runner_ == nullptr) return;
    if (policy == ActivePolicy::DIFFUSION_TRACKING && diffusion_runner_ == nullptr) return;
    if (policy == ActivePolicy::FLOW_TRACKING && flow_runner_ == nullptr) return;
    if (policy == ActivePolicy::JOINT_POSE_TRACKING && joint_pose_runner_ == nullptr) return;
    std::string local_error;
    if (BuildManagerObservation(id, policy, &local_error)) {
      any = true;
      if (PolicyFamilyIdFromOwner(id) == PolicyFamilyId::DIFFUSION_TRACKING ||
          PolicyFamilyIdFromOwner(id) == PolicyFamilyId::FLOW_TRACKING) {
        std::lock_guard<std::mutex> olock(manager_observation_mutex_);
        manager_diffusion_observation_error_.clear();
      }
    } else {
      if (PolicyFamilyIdFromOwner(id) == PolicyFamilyId::DIFFUSION_TRACKING ||
          PolicyFamilyIdFromOwner(id) == PolicyFamilyId::FLOW_TRACKING) {
        std::lock_guard<std::mutex> olock(manager_observation_mutex_);
        manager_diffusion_observation_error_ = local_error;
      }
      const bool not_seeded_by_design =
          id == tracking_runner && local_error == kTrackingReferenceNotSeeded &&
          !tracking_lane_wanted;
      if (error != nullptr && error->empty() && !not_seeded_by_design) *error = local_error;
    }
  };
  // Only a velocity lane the manager can use this tick is fed.  The manager produces an action
  // for the owner and, during a handover, for the warming successor; every engage warms its
  // runner in RequestManagerOwnership, and this runs before TickManager in the same iteration,
  // so a lane engaged during this tick already has a this-tick observation.  Feeding both
  // unconditionally built two full 105-wide observations, and converted the ball estimate to the
  // plate frame twice, in a launch where only one of them could produce a command.
  const auto feed_velocity_lane = [&](const std::string& id) {
    // Without a manager nothing ticks, so keep the historical behaviour rather than silently
    // dropping the lane an operator may be about to engage.
    if (policy_manager_ == nullptr) return true;
    return velocity_owner == id || velocity_warming == id;
  };
  if (feed_velocity_lane(policy_family_owner::kStandingPolicy)) {
    feed(policy_family_owner::kStandingPolicy, ActivePolicy::STANDING);
  }
  if (feed_velocity_lane(policy_family_owner::kTennis)) {
    feed(policy_family_owner::kTennis, ActivePolicy::TENNIS);
  }
  feed(PolicyFamilyOwnerName(PolicyFamilyId::TRACKING), ActivePolicy::TRACKING);
  feed(PolicyFamilyOwnerName(PolicyFamilyId::VENDOR_TRACKING), ActivePolicy::VENDOR_TRACKING);
  feed(policy_family_owner::kJointDefault, ActivePolicy::STANDING);
  feed(PolicyFamilyOwnerName(PolicyFamilyId::VAE_TRACKING), ActivePolicy::VAE_TRACKING);
  feed(PolicyFamilyOwnerName(PolicyFamilyId::DIFFUSION_TRACKING), ActivePolicy::DIFFUSION_TRACKING);
  feed(PolicyFamilyOwnerName(PolicyFamilyId::FLOW_TRACKING), ActivePolicy::FLOW_TRACKING);
  feed(PolicyFamilyOwnerName(PolicyFamilyId::JOINT_POSE_TRACKING), ActivePolicy::JOINT_POSE_TRACKING);
  return any;
}

std::vector<double> HardwareRuntime::OwnerAcceptedRawAction(const std::string &owner) const
{
  if (owner == policy_family_owner::kStandingPolicy && standing_runner_ != nullptr) return standing_runner_->PreviousActionCopy();
  if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::TENNIS && tennis_runner_ != nullptr) return tennis_runner_->PreviousActionCopy();
  // The JOINT_DEFAULT hold runs a trajectory, not a policy step: it has no raw action, so the
  // recorder must report an empty action rather than a fabricated zero vector.
  if (owner == policy_family_owner::kJointDefault) return std::vector<double>();
  if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::TRACKING && tracking_runner_ != nullptr) return tracking_runner_->PreviousActionCopy();
  if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::VENDOR_TRACKING && vendor_runner_ != nullptr) return vendor_runner_->PreviousActionCopy();
  if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::VAE_TRACKING && vae_runner_ != nullptr) return vae_runner_->PreviousActionCopy();
  if (PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::JOINT_POSE_TRACKING && joint_pose_runner_ != nullptr) return joint_pose_runner_->PreviousActionCopy();
  if ((PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::DIFFUSION_TRACKING ||
       PolicyFamilyIdFromOwner(owner) == PolicyFamilyId::FLOW_TRACKING) &&
      diffusion_lane_ != nullptr) {
    const x2::d5::Action &action = diffusion_lane_->previous_action();
    return std::vector<double>(action.begin(), action.end());
  }
  return std::vector<double>();
}
