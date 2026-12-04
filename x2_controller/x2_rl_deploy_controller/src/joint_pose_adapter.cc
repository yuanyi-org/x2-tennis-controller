#include "x2_rl_deploy_controller/joint_pose_adapter.h"

#include "x2_rl_deploy_controller/joint_pose_observation.h"

#include <cmath>
#include <utility>

namespace
{

bool Fail(std::string *error, const std::string &text)
{
  if (error != nullptr) *error = text;
  return false;
}

bool ValidQuaternion(const Eigen::Quaternionf &quat)
{
  return quat.coeffs().allFinite() && std::isfinite(quat.norm()) && quat.norm() > 1e-6F;
}

/// The yaw-only part of one orientation, with the same convention as the tracking adapter's entry
/// alignment.
Eigen::Quaternionf YawOnly(const Eigen::Quaternionf &q)
{
  const double yaw = std::atan2(2.0 * (static_cast<double>(q.w()) * q.z() + static_cast<double>(q.x()) * q.y()),
                                1.0 - 2.0 * (static_cast<double>(q.y()) * q.y() + static_cast<double>(q.z()) * q.z()));
  return Eigen::Quaternionf(static_cast<float>(std::cos(yaw / 2.0)), 0.0F, 0.0F,
                            static_cast<float>(std::sin(yaw / 2.0)));
}

}  // namespace

void JointPoseReferenceAdapter::Init(const PolicyMetadata &metadata, int lookahead_steps,
                                     const x2::joint_pose::JointPoseStats &stats)
{
  metadata_ = metadata;
  lookahead_steps_ = lookahead_steps;
  stats_ = stats;
  validated_ = false;
  plan_ = ObservationPlan{};
  default_joint_pos_ = Eigen::VectorXf(static_cast<Eigen::Index>(metadata_.default_joint_pos.size()));
  for (Eigen::Index i = 0; i < default_joint_pos_.size(); ++i) {
    default_joint_pos_(i) = static_cast<float>(metadata_.default_joint_pos[static_cast<std::size_t>(i)]);
  }
}

bool JointPoseReferenceAdapter::Validate(std::string *error)
{
  validated_ = false;
  if (metadata_.joint_names.size() != static_cast<std::size_t>(x2::joint_pose::kJointCount)) {
    return Fail(error, "joint-pose tracker declares " + std::to_string(metadata_.joint_names.size()) +
                           " joints, expected " + std::to_string(x2::joint_pose::kJointCount));
  }
  if (!stats_.valid) return Fail(error, "joint-pose reference statistics are not valid");
  if (!x2::joint_pose::CompileReferenceFreeTracking(metadata_, lookahead_steps_, &plan_, error)) {
    return false;
  }
  validated_ = true;
  return true;
}

bool JointPoseReferenceAdapter::AttachReference(x2::joint_pose::JointPoseReferenceSource *reference,
                                                std::string *error)
{
  if (reference == nullptr) return Fail(error, "joint-pose reference source is null");
  {
    std::lock_guard<std::mutex> lock(reference_mutex_);
    reference_ = reference;
  }
  frames_ready_.store(false, std::memory_order_release);
  if (error != nullptr) error->clear();
  return true;
}

void JointPoseReferenceAdapter::ClearReference()
{
  {
    std::lock_guard<std::mutex> lock(reference_mutex_);
    reference_ = nullptr;
  }
  frames_ready_.store(false, std::memory_order_release);
}

bool JointPoseReferenceAdapter::ready() const
{
  std::lock_guard<std::mutex> lock(reference_mutex_);
  return validated_ && reference_ != nullptr && frames_ready_.load(std::memory_order_acquire);
}

long long JointPoseReferenceAdapter::reference_index() const
{
  std::lock_guard<std::mutex> lock(index_mutex_);
  return reference_index_;
}

void JointPoseReferenceAdapter::AdvanceIndex()
{
  std::lock_guard<std::mutex> lock(index_mutex_);
  ++reference_index_;
}

void JointPoseReferenceAdapter::ResetEpisode()
{
  {
    std::lock_guard<std::mutex> lock(history_mutex_);
    history_.Clear();
    has_last_clock_ = false;
    last_clock_valid_ = false;
    last_clock_was_source_stamp_ = false;
    last_clock_ = 0;
    synthetic_tick_ = 0;
  }
  {
    std::lock_guard<std::mutex> lock(index_mutex_);
    reference_index_ = 0;
  }
  {
    std::lock_guard<std::mutex> lock(measured_mutex_);
    measured_anchor_ = Eigen::Quaternionf::Identity();
    has_measured_anchor_ = false;
  }
  entry_alignment_ = Eigen::Quaternionf::Identity();
  frames_ready_.store(false, std::memory_order_release);
}

bool JointPoseReferenceAdapter::HistoryComplete() const
{
  std::lock_guard<std::mutex> lock(history_mutex_);
  return history_.Complete();
}

bool JointPoseReferenceAdapter::BuildHistoryWindow(x2::joint_pose::JointPoseWindow *window,
                                                   Eigen::Quaternionf *centre_heading,
                                                   std::string *error) const
{
  std::lock_guard<std::mutex> lock(history_mutex_);
  if (!stats_.valid) return Fail(error, "joint-pose reference statistics are not valid");
  return history_.BuildWindow(stats_, window, centre_heading, error);
}

void JointPoseReferenceAdapter::SetHistoryGapTicks(int gap_ticks)
{
  std::lock_guard<std::mutex> lock(history_mutex_);
  history_ = x2::joint_pose::MeasuredHistory(gap_ticks);
}

void JointPoseReferenceAdapter::SetMaxSourceAgeSeconds(double seconds)
{
  std::lock_guard<std::mutex> lock(history_mutex_);
  max_source_age_seconds_ = seconds > 0.0 ? seconds : 0.5;
}

bool JointPoseReferenceAdapter::PushMeasured(const x2::joint_pose::MeasuredRow &row,
                                             const AdapterObsContext &context,
                                             std::string *error)
{
  // The row clock is the newest valid source stamp of this tick.  A source stamp is preferred
  // because it is the measurement's own time; the joint receive clock is the only fallback and is
  // also the only clock an age bound can be checked against.
  long long clock = 0;
  bool valid_clock = false;
  bool from_source_stamp = false;
  if (context.imu_source_stamp_valid && context.imu_source_stamp_us > 0) {
    clock = context.imu_source_stamp_us;
    valid_clock = true;
    from_source_stamp = true;
  } else {
    for (const long long stamp : context.joint_receive_mono_us) {
      if (stamp > 0 && (!valid_clock || stamp > clock)) {
        clock = stamp;
        valid_clock = true;
      }
    }
  }
  double age_seconds = 0.0;
  if (valid_clock && !from_source_stamp && context.imu_receive_mono_us > clock) {
    age_seconds = static_cast<double>(context.imu_receive_mono_us - clock) / 1e6;
  }

  std::lock_guard<std::mutex> lock(history_mutex_);
  if (valid_clock && !from_source_stamp && age_seconds > max_source_age_seconds_) {
    return Fail(error, "joint-pose measured row is " + std::to_string(age_seconds) +
                           " s old, above the bundle's max_source_age_seconds");
  }
  // A switch between the source-stamp and receive clocks is not a measurable interval; start the
  // ring again rather than compare two clock domains.
  if (has_last_clock_ && last_clock_was_source_stamp_ != from_source_stamp) history_.Clear();
  int gap_ticks = 1;
  if (valid_clock && last_clock_valid_ && last_clock_was_source_stamp_ == from_source_stamp) {
    const long long delta = clock - last_clock_;
    if (delta <= 0) {
      history_.Clear();
    } else {
      const long long period_us =
          static_cast<long long>(x2::joint_pose::kControlPeriodSeconds * 1e6);
      gap_ticks = static_cast<int>((delta + period_us - 1) / period_us);
    }
  }
  const long long tick = valid_clock ? clock : synthetic_tick_++;
  history_.Push(row, tick, gap_ticks);
  has_last_clock_ = true;
  last_clock_valid_ = valid_clock;
  last_clock_was_source_stamp_ = from_source_stamp;
  last_clock_ = clock;
  return true;
}

bool JointPoseReferenceAdapter::BuildObservation(const AdapterObsContext &context,
                                                 Eigen::VectorXf *observation,
                                                 std::string *error)
{
  if (observation == nullptr) return Fail(error, "joint-pose observation output is null");
  if (!validated_) return Fail(error, "joint-pose adapter is not validated");
  const Eigen::Index joint_count = static_cast<Eigen::Index>(x2::joint_pose::kJointCount);
  if (context.joint_pos.size() != joint_count || context.joint_vel.size() != joint_count) {
    return Fail(error, "joint-pose context joint position/velocity width must be 31");
  }
  if (!context.joint_pos.allFinite() || !context.joint_vel.allFinite()) {
    return Fail(error, "joint-pose context joint state contains a non-finite value");
  }
  if (!context.has_pelvis_imu || !ValidQuaternion(context.pelvis_quat_w)) {
    // The window's root channel is the measured pelvis (root_link) orientation.  A torso anchor
    // is a different frame and is never substituted here.
    return Fail(error, "joint-pose measured window requires a valid pelvis IMU orientation");
  }

  x2::joint_pose::MeasuredRow row;
  row.root_quat_w = context.pelvis_quat_w.normalized();
  row.q = context.joint_pos;
  row.dq = context.joint_vel;
  if (!PushMeasured(row, context, error)) return false;

  {
    std::lock_guard<std::mutex> lock(measured_mutex_);
    measured_anchor_ = context.robot_anchor_quat_w;
    has_measured_anchor_ = true;
  }

  const long long index = reference_index();
  x2::joint_pose::JointPoseFrame current;
  x2::joint_pose::JointPoseFrame lookahead;
  bool have_frames = false;
  {
    std::lock_guard<std::mutex> lock(reference_mutex_);
    if (reference_ != nullptr) {
      bool clamped = false;
      std::string frame_error;
      if (reference_->FrameAt(index, &current, &clamped, &frame_error) &&
          reference_->FrameAt(index + lookahead_steps_, &lookahead, &clamped, &frame_error)) {
        have_frames = true;
      }
    }
  }
  frames_ready_.store(have_frames, std::memory_order_release);
  if (!have_frames) {
    // Entry is still being prepared: the ring must fill every tick, and the runner does not run
    // its engine until `ready()` is true, so a zero observation cannot become a command.
    observation->setZero(plan_.total_width());
    if (error != nullptr) error->clear();
    return true;
  }
  return x2::joint_pose::BuildJointPoseObservation(plan_, default_joint_pos_, current, lookahead,
                                                    context, observation, error);
}

bool JointPoseReferenceAdapter::BuildTarget(const Eigen::VectorXf &raw_action, double gain_multiplier,
                                            AdapterTarget *target, std::string *error)
{
  return BuildAdapterTarget(metadata_, raw_action, gain_multiplier, target, error);
}

void JointPoseReferenceAdapter::SetEntryAlignment(const Eigen::Quaternionf &robot_anchor,
                                                  std::string *error)
{
  if (!ValidQuaternion(robot_anchor)) {
    Fail(error, "joint-pose entry robot anchor is non-finite or degenerate");
    return;
  }
  std::lock_guard<std::mutex> lock(reference_mutex_);
  if (reference_ == nullptr) {
    Fail(error, "joint-pose reference is not attached");
    return;
  }
  x2::joint_pose::JointPoseFrame frame0;
  bool clamped = false;
  if (!reference_->FrameAt(0, &frame0, &clamped, error)) return;
  if (!ValidQuaternion(frame0.anchor)) {
    Fail(error, "joint-pose reference frame 0 anchor is non-finite or degenerate");
    return;
  }
  entry_alignment_ = YawOnly(robot_anchor.normalized()) * YawOnly(frame0.anchor.normalized()).conjugate();
  if (error != nullptr) error->clear();
}

bool JointPoseReferenceAdapter::BeginReference(const Eigen::Quaternionf &robot_anchor,
                                               std::string *error)
{
  if (!ValidQuaternion(robot_anchor)) {
    return Fail(error, "joint-pose entry robot anchor is non-finite or degenerate");
  }
  std::lock_guard<std::mutex> lock(reference_mutex_);
  if (reference_ == nullptr) return Fail(error, "joint-pose reference is not attached");
  frames_ready_.store(false, std::memory_order_release);
  return reference_->Begin(robot_anchor, error);
}

Eigen::Quaternionf JointPoseReferenceAdapter::measured_anchor() const
{
  std::lock_guard<std::mutex> lock(measured_mutex_);
  return has_measured_anchor_ ? measured_anchor_ : Eigen::Quaternionf::Identity();
}
