#include "x2_rl_deploy_controller/tracking_adapter.h"

#include "x2_rl_deploy_controller/anchor_contract.h"

#include <algorithm>
#include <cmath>

namespace
{
Eigen::Quaternionf YawOnly(const Eigen::Quaternionf &q)
{
  const double yaw = std::atan2(2.0 * (static_cast<double>(q.w()) * q.z() + static_cast<double>(q.x()) * q.y()),
                                1.0 - 2.0 * (static_cast<double>(q.y()) * q.y() + static_cast<double>(q.z()) * q.z()));
  return Eigen::Quaternionf(static_cast<float>(std::cos(yaw / 2.0)), 0.0F, 0.0F, static_cast<float>(std::sin(yaw / 2.0)));
}

bool ValidUnitGravity(const Eigen::Vector3f &gravity)
{
  return gravity.allFinite() && std::abs(gravity.norm() - 1.0F) <= 0.05F;
}
}  // namespace

void TrackingAdapter::Init(const PolicyMetadata &metadata, const std::string &expect_input,
                           const std::string &expect_output, const std::string &anchor_body_name,
                           const std::vector<std::string> &body_names)
{
  metadata_ = metadata;
  expect_input_ = expect_input;
  expect_output_ = expect_output;
  anchor_body_name_ = anchor_body_name;
  body_names_ = body_names;
  anchor_contract_ = AnchorContract{};
  observation_plan_ = ObservationPlan();
  defaults_.resize(0);
  observation_buffer_.resize(0);
  reference_valid_ = false;
  aligned_ = false;
  begin_tracking_failed_ = false;
  begin_tracking_error_.clear();
  reference_update_failed_ = false;
  reference_update_error_.clear();

  // Legacy Init/Begin/Build callers get the same validation as the loader path.
  // A failed initialization leaves no usable observation plan or anchor contract.
  std::string ignored_error;
  Validate(&ignored_error);
}

bool TrackingAdapter::Validate(std::string *error)
{
  ObservationPlan plan;
  if (!ObservationPlan::CompileTracking(metadata_, &plan, error)) return false;

  AnchorContract contract;
  if (!ResolveAnchorContract(anchor_body_name_, body_names_,
                             plan.requirements().reference_anchor_orientation,
                             &contract, error)) return false;

  // Which physical IMU the export expects.  The export's declared sensor provenance is the
  // only authority: no flag, no filename, no per-policy override.
  ImuSource imu_source = ImuSource::PELVIS;
  if (!ResolveImuSource(metadata_.observation_names, metadata_.observation_terms_sensor_name,
                        metadata_.observation_terms_sensor_site, metadata_.observation_terms_sensor_body,
                        &imu_source, error)) return false;
  if (!ApplyImuSource(imu_source, &contract, error)) return false;

  // The trained gravity term is the root/pelvis measurement in every existing export.  A
  // torso-IMU policy that also consumes projected_gravity would be silently fed
  // pelvis-frame gravity, so that contract is rejected instead of approximated.
  if (!RejectTorsoImuGravity(contract, plan.requirements().projected_gravity, error)) return false;
  anchor_contract_ = std::move(contract);

  observation_plan_ = std::move(plan);
  const int n = static_cast<int>(metadata_.joint_names.size());
  defaults_.resize(n);
  for (int i = 0; i < n; ++i) defaults_(i) = static_cast<float>(metadata_.default_joint_pos[static_cast<size_t>(i)]);
  observation_buffer_.setZero(observation_plan_.total_width());
  if (error) error->clear();
  return true;
}

bool TrackingAdapter::BuildObservation(const AdapterObsContext &ctx, Eigen::VectorXf *obs, std::string *error)
{
  auto fail = [error](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (obs == nullptr) return fail("tracking observation output is null");
  const int n = static_cast<int>(metadata_.joint_names.size());
  const ObservationSensorRequirements &requirements = observation_plan_.requirements();
  if (observation_plan_.total_width() == 0 || defaults_.size() != n || observation_buffer_.size() != observation_plan_.total_width()) {
    return fail("tracking observation plan has not been validated");
  }
  if (ctx.joint_pos.size() != n) return fail("joint_pos has " + std::to_string(ctx.joint_pos.size()) + " values, expected " + std::to_string(n));
  if (ctx.joint_vel.size() != n) return fail("joint_vel has " + std::to_string(ctx.joint_vel.size()) + " values, expected " + std::to_string(n));
  if (ctx.prev_action.size() != n) return fail("prev_action has " + std::to_string(ctx.prev_action.size()) + " values, expected " + std::to_string(n));
  if (requirements.reference_joint_state && (ref_pos_.size() != n || ref_vel_.size() != n || !reference_valid_)) {
    return fail(kTrackingReferenceNotSeeded);
  }
  if (requirements.base_ang_vel && !ctx.ang_vel.allFinite()) return fail("base_ang_vel contains a non-finite value");
  if (requirements.projected_gravity && !ValidUnitGravity(ctx.projected_gravity)) {
    return fail("projected_gravity is non-finite or not a unit vector");
  }
  if (requirements.joint_pos && !ctx.joint_pos.allFinite()) return fail("joint_pos contains a non-finite value");
  if (requirements.joint_vel && !ctx.joint_vel.allFinite()) return fail("joint_vel contains a non-finite value");
  if (requirements.previous_action && !ctx.prev_action.allFinite()) return fail("prev_action contains a non-finite value");
  if (requirements.reference_joint_state && (!ref_pos_.allFinite() || !ref_vel_.allFinite())) return fail("tracking reference contains a non-finite value");

  Eigen::Quaternionf aligned;
  if (requirements.robot_anchor_orientation) {
    const float robot_norm = ctx.robot_anchor_quat_w.norm();
    if (!ctx.robot_anchor_quat_w.coeffs().allFinite() || !std::isfinite(robot_norm) || robot_norm < 1e-6F) {
      return fail("robot anchor quaternion is non-finite or degenerate");
    }
    // If the contract was never validated (direct Init/Begin/Build path that skipped
    // Validate), fail closed for invalid anchors rather than silently proceeding.
    if (anchor_contract_.body_index < 0) {
      return fail("tracking anchor contract is invalid: body_index=" +
                  std::to_string(anchor_contract_.body_index));
    }
    const float reference_norm = ref_anchor_quat_.norm();
    if (!ref_anchor_quat_.coeffs().allFinite() || !std::isfinite(reference_norm) || reference_norm < 1e-6F) {
      return fail("tracking reference anchor quaternion is non-finite or degenerate");
    }
    aligned = aligned_ ? (align_rot_ * ref_anchor_quat_).normalized() : ref_anchor_quat_.normalized();
  }

  for (const ObservationTermSpec &term : observation_plan_.terms()) {
    if (term.width == 0) continue;
    auto segment = observation_buffer_.segment(term.offset, term.width);
    switch (term.kind) {
      case ObservationTermKind::COMMAND:
        segment.head(n) = ref_pos_;
        segment.tail(n) = ref_vel_;
        break;
      case ObservationTermKind::MOTION_LOOKAHEAD:
        break;
      case ObservationTermKind::PROJECTED_GRAVITY:
        segment = ctx.projected_gravity;
        break;
      case ObservationTermKind::MOTION_ANCHOR_ORI_B: {
        const Eigen::Matrix3f mat = (ctx.robot_anchor_quat_w.normalized().conjugate() * aligned).toRotationMatrix();
        segment << mat(0, 0), mat(0, 1), mat(1, 0), mat(1, 1), mat(2, 0), mat(2, 1);
        break;
      }
      case ObservationTermKind::BASE_ANG_VEL:
        segment = ctx.ang_vel;
        break;
      case ObservationTermKind::JOINT_POS:
        segment = ctx.joint_pos - defaults_;
        break;
      case ObservationTermKind::JOINT_VEL:
        segment = ctx.joint_vel;
        break;
      case ObservationTermKind::ACTIONS:
        segment = ctx.prev_action;
        break;
    }
    segment *= term.scale;
  }
  if (!observation_buffer_.allFinite()) return fail("tracking observation assembly contains a non-finite value");
  obs->resize(observation_buffer_.size());
  *obs = observation_buffer_;
  if (error) error->clear();
  return true;
}

bool TrackingAdapter::BuildTarget(const Eigen::VectorXf &raw_action, double gain_multiplier, AdapterTarget *target,
                                  std::string *error)
{
  return BuildAdapterTarget(metadata_, raw_action, gain_multiplier, target, error);
}

bool TrackingAdapter::BeginTracking(const Eigen::Quaternionf &robot_anchor_quat_w, const Eigen::VectorXf &probe_ref_pos,
                                    const Eigen::VectorXf &probe_ref_vel, const Eigen::Quaternionf &probe_anchor_quat_w,
                                    double start_frame, double frames_per_tick)
{
  begin_tracking_failed_ = false;
  begin_tracking_error_.clear();
  if (observation_plan_.total_width() == 0) {
    begin_tracking_failed_ = true;
    begin_tracking_error_ = "tracking observation/anchor contract is invalid";
    return false;
  }

  const int n = static_cast<int>(metadata_.joint_names.size());
  if (probe_ref_pos.size() != n || probe_ref_vel.size() != n) {
    begin_tracking_failed_ = true;
    begin_tracking_error_ = "probe reference joint pos/vel size mismatch";
    return false;
  }
  if (!probe_ref_pos.allFinite() || !probe_ref_vel.allFinite()) {
    begin_tracking_failed_ = true;
    begin_tracking_error_ = "probe reference joint pos/vel contains non-finite values";
    return false;
  }
  const bool needs_anchor = observation_plan_.requirements().robot_anchor_orientation;
  if (needs_anchor && (!robot_anchor_quat_w.coeffs().allFinite() ||
      !std::isfinite(robot_anchor_quat_w.norm()) || robot_anchor_quat_w.norm() < 1e-6F)) {
    begin_tracking_failed_ = true;
    begin_tracking_error_ = "robot anchor quaternion is non-finite or degenerate";
    return false;
  }
  if (needs_anchor && (!probe_anchor_quat_w.coeffs().allFinite() ||
      !std::isfinite(probe_anchor_quat_w.norm()) || probe_anchor_quat_w.norm() < 1e-6F)) {
    begin_tracking_failed_ = true;
    begin_tracking_error_ = "reference probe anchor quaternion is non-finite or degenerate";
    return false;
  }

  ref_pos_ = probe_ref_pos;
  ref_vel_ = probe_ref_vel;
  ref_anchor_quat_ = Eigen::Quaternionf::Identity();
  align_rot_ = Eigen::Quaternionf::Identity();
  if (needs_anchor) {
    ref_anchor_quat_ = probe_anchor_quat_w.normalized();
    // Preserve authored roll/pitch; capture only the selected anchor's entry yaw.
    align_rot_ = YawOnly(robot_anchor_quat_w.normalized()) *
                 YawOnly(ref_anchor_quat_).conjugate();
  }
  aligned_ = needs_anchor;
  start_frame_ = start_frame;
  frames_per_tick_ = frames_per_tick;
  time_step_ = start_frame;
  reference_frame_ = start_frame;
  reference_valid_ = true;
  return true;
}

bool TrackingAdapter::UpdateReference(const Eigen::VectorXf &joint_pos_out, const Eigen::VectorXf &joint_vel_out,
                                      const Eigen::MatrixXf &body_quat_w, double lookup_time_step)
{
  reference_update_failed_ = false;
  reference_update_error_.clear();

  const int n = static_cast<int>(metadata_.joint_names.size());
  if (joint_pos_out.size() != n || joint_vel_out.size() != n) {
    reference_update_failed_ = true;
    reference_update_error_ = "reference joint pos/vel size mismatch";
    return false;
  }
  if (!joint_pos_out.allFinite() || !joint_vel_out.allFinite()) {
    reference_update_failed_ = true;
    reference_update_error_ = "reference joint pos/vel contains non-finite values";
    return false;
  }

  // Safe extraction of the selected reference quaternion using the shared helper.
  // Validate BEFORE any state mutation so failures preserve the cached reference,
  // the motion clock and reference_valid_.
  Eigen::Quaternionf q = Eigen::Quaternionf::Identity();
  if (anchor_contract_.body_index >= 0) {
    std::string q_error;
    if (!ExtractReferenceQuaternion(body_quat_w, anchor_contract_.body_index, &q, &q_error)) {
      reference_update_failed_ = true;
      reference_update_error_ = "reference quaternion extraction failed: " + q_error;
      return false;
    }
  }

  ref_pos_ = joint_pos_out;
  ref_vel_ = joint_vel_out;
  if (anchor_contract_.body_index >= 0) ref_anchor_quat_ = q.normalized();
  reference_valid_ = true;
  reference_frame_ = static_cast<double>(static_cast<float>(lookup_time_step));
  if (!hold_reference_) time_step_ += frames_per_tick_;
  return true;
}
