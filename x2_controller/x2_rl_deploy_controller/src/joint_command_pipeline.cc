#include "x2_rl_deploy_controller/joint_command_pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

void JointCommandPipeline::Init(const PolicyMetadata &metadata, const Params &params, SafetySupervisor * /*safety*/)
{
  metadata_ = metadata;
  params_   = params;
  const int n = static_cast<int>(metadata_.joint_names.size());
  blend_from_position_ = Eigen::VectorXd::Zero(n);
  blend_from_stiffness_ = Eigen::VectorXd::Zero(n);
  blend_from_damping_  = Eigen::VectorXd::Zero(n);
  jd_from_ = Eigen::VectorXd::Zero(n);
  jd_to_   = Eigen::VectorXd::Zero(n);
  blend_active_     = false;
  jd_active_        = false;
  jd_complete_      = false;

  // Resolve the slew-limit exemption once, against the metadata joint order the caller emits in.
  // A name that is not a policy joint is a configuration error the caller refuses at load; here
  // it simply matches nothing, so the joint stays limited (fail-closed).
  rate_exempt_.assign(static_cast<size_t>(n), 0);
  for (const std::string &exempt : params_.rate_limit_exempt_joints) {
    for (int i = 0; i < n; ++i) {
      if (metadata_.joint_names[static_cast<size_t>(i)] == exempt) rate_exempt_[static_cast<size_t>(i)] = 1;
    }
  }
  rate_last_ = Eigen::VectorXd::Zero(n);
  rate_last_valid_ = false;
}

JointCommandPipeline::Params JointCommandPipeline::RateLimitedParams(const Params &params, double max_rad_s,
                                                                  const std::vector<std::string> &exempt_joints,
                                                                  const std::vector<std::string> &joint_names)
{
  Params out = params;
  if (!(max_rad_s > 0.0)) return out;  // not configured: the lane stays unclamped
  for (const std::string &exempt : exempt_joints) {
    if (std::find(joint_names.begin(), joint_names.end(), exempt) == joint_names.end()) {
      throw std::runtime_error("safety.tennis_joint_rate_limit.exempt_joints names unknown policy joint '" +
                               exempt + "'");
    }
  }
  out.rate_limit_rad_s         = max_rad_s;
  out.rate_limit_exempt_joints = exempt_joints;
  return out;
}

void JointCommandPipeline::BeginEngagement(const Eigen::VectorXd &measured, const Eigen::VectorXd &measured_stiffness,
                                           const Eigen::VectorXd &measured_damping)
{
  const int n = static_cast<int>(metadata_.joint_names.size());
  if (measured.size() == n && measured_stiffness.size() == n && measured_damping.size() == n) {
    blend_from_position_  = measured;
    blend_from_stiffness_ = measured_stiffness;
    blend_from_damping_   = measured_damping;
    blend_elapsed_s_      = 0.0;
    blend_active_         = params_.blend_s > 0.0;
    // The first slewed command is the pose the joints are in, so the ramp starts from reality and
    // the first cycle after engagement cannot itself be a step.
    rate_last_       = measured;
    rate_last_valid_ = true;
  } else {
    blend_active_ = false;
    rate_last_valid_ = false;
  }
}

void JointCommandPipeline::Reset()
{
  blend_active_ = false;
  blend_elapsed_s_ = 0.0;
  jd_active_    = false;
  jd_complete_  = false;
  jd_elapsed_s_ = 0.0;
  // A fresh engagement re-seeds the slew-limit state from the measured pose; carrying it across a
  // lane switch would compare two different targets.
  rate_last_valid_ = false;
}

void JointCommandPipeline::Emit(const Eigen::VectorXd &position, const Eigen::VectorXd &stiffness,
                                const Eigen::VectorXd &damping, const std::vector<std::string> &group_names,
                                std::map<std::string, double> *out_position, std::map<std::string, double> *out_stiffness,
                                std::map<std::string, double> *out_damping)
{
  (void)group_names;  // the caller dispatches by group; we emit per joint name
  out_position->clear();
  out_stiffness->clear();
  out_damping->clear();
  const int n = static_cast<int>(metadata_.joint_names.size());
  for (int i = 0; i < n; ++i) {
    const std::string &name = metadata_.joint_names[static_cast<size_t>(i)];
    (*out_position)[name]  = position(i);
    (*out_stiffness)[name] = stiffness(i);
    (*out_damping)[name]   = damping(i);
  }
}

bool JointCommandPipeline::Step(const Eigen::VectorXf &raw_action, const Eigen::VectorXd & /*measured*/, double dt_s,
                                double gain_multiplier, const std::vector<std::string> &group_names,
                                std::map<std::string, double> *out_position, std::map<std::string, double> *out_stiffness,
                                std::map<std::string, double> *out_damping, std::string *error)
{
  AdapterTarget target;
  std::string   adapter_error;
  // The operator hold target (config `joint_default.pose`, or the measured native pose) is also the
  // position of every joint the export does not command, so the 112-wide tennis layout holds the
  // head at the pose tuned for the carry instead of inventing one.
  const Eigen::VectorXd *hold_position =
      params_.jd_pose.size() == static_cast<Eigen::Index>(metadata_.joint_names.size()) ? &params_.jd_pose : nullptr;
  if (!BuildAdapterTarget(metadata_, raw_action, gain_multiplier, &target, &adapter_error, hold_position)) {
    if (error) *error = adapter_error;
    return false;
  }

  const int n = static_cast<int>(metadata_.joint_names.size());

  // No joint-limit clamp on the policy target: the policy output is an intermediate
  // variable shaping the desired torque, not a position plan to track with precision
  // (BeyondMimic sec. 4.4: "intentionally not clipped by joint kinematic limits").
  // Only guard against non-finite values (the adapters already fail closed on
  // non-finite raw actions).
  if (!target.position.allFinite()) {
    if (error) *error = "policy target contains a non-finite value";
    return false;
  }

  // Engagement blend: measured positions -> live targets over blend_s, gains from the
  // damping values the joints were last commanded into the policy gains.
  Eigen::VectorXd position = target.position;
  Eigen::VectorXd stiffness = target.stiffness;
  Eigen::VectorXd damping   = target.damping;
  if (blend_active_) {
    // Emit at the elapsed time from engagement: the first cycle publishes the measured
    // pose exactly (t = 0), the cycle at blend_s publishes the live target (t = 1).
    const double t = std::clamp(blend_elapsed_s_ / params_.blend_s, 0.0, 1.0);
    // Smoothstep so the blend starts and ends with zero rate.
    const double s = t * t * (3.0 - 2.0 * t);
    for (int i = 0; i < n; ++i) {
      position(i)  = blend_from_position_(i) + (target.position(i) - blend_from_position_(i)) * s;
      stiffness(i) = blend_from_stiffness_(i) + (target.stiffness(i) - blend_from_stiffness_(i)) * s;
      damping(i)   = blend_from_damping_(i) + (target.damping(i) - blend_from_damping_(i)) * s;
    }
    blend_elapsed_s_ += std::max(0.0, dt_s);
    if (t >= 1.0) blend_active_ = false;
  }

  if (!position.allFinite() || !stiffness.allFinite() || !damping.allFinite()) {
    if (error) *error = "pipeline produced a non-finite command";
    return false;
  }

  // Target slew limit (rad/s per joint), applied to the emitted position only.  Gains pass
  // through: a limit on the position target must not change the controller's stiffness.
  // The step is measured from the last EMITTED target, so consecutive cycles compose into a
  // ramp at exactly the configured rate whatever the period is.  An exempt joint keeps the
  // unclamped target: the tennis racket arm is the one that has to move quickly.
  if (params_.rate_limit_rad_s > 0.0) {
    const double max_step = params_.rate_limit_rad_s * std::max(0.0, dt_s);
    if (!rate_last_valid_ || rate_last_.size() != position.size()) {
      // No seed (a lane that never called BeginEngagement): adopt the first target rather than
      // clamp it against an unknown origin.
      rate_last_       = position;
      rate_last_valid_ = true;
    } else {
      for (int i = 0; i < n; ++i) {
        if (rate_exempt_.size() == static_cast<size_t>(n) && rate_exempt_[static_cast<size_t>(i)] != 0) continue;
        position(i) = std::clamp(position(i), rate_last_(i) - max_step, rate_last_(i) + max_step);
      }
    }
  }
  // Track the emitted target whether or not the limit is on, so a lane that enables it later
  // still starts from what the robot was last told.
  rate_last_       = position;
  rate_last_valid_ = true;

  Emit(position, stiffness, damping, group_names, out_position, out_stiffness, out_damping);
  if (error) error->clear();
  return true;
}

bool JointCommandPipeline::JointDefaultStep(const Eigen::VectorXd &measured, double dt_s, double min_duration_s,
                                            double gain_multiplier, const std::vector<std::string> &group_names,
                                            std::map<std::string, double> *out_position,
                                            std::map<std::string, double> *out_stiffness,
                                            std::map<std::string, double> *out_damping, std::string *error)
{
  const int n = static_cast<int>(metadata_.joint_names.size());

  // Measured native JOINT_DEFAULT gains/pose when the profile supplied them.
  const bool use_native_gains = params_.jd_stiffness.size() == n && params_.jd_damping.size() == n;
  const bool use_native_pose  = params_.jd_pose.size() == n;

  // Hold the completed pose. The runtime keeps calling this in JOINT_DEFAULT_HOLD, and the
  // start block below would restart a fresh trajectory and clear jd_complete_ on every cycle -
  // RequestStandingPolicy reads that flag as its engagement gate, so restarting here made the
  // standing policy impossible to arm (the walk completed, then the flag was cleared again).
  if (jd_complete_) {
    Eigen::VectorXd position = jd_to_;
    Eigen::VectorXd stiffness(n), damping(n);
    for (int i = 0; i < n; ++i) {
      stiffness(i) = use_native_gains ? params_.jd_stiffness(i)
                                      : metadata_.joint_stiffness[static_cast<size_t>(i)] * gain_multiplier;
      damping(i)   = use_native_gains ? params_.jd_damping(i)
                                      : metadata_.joint_damping[static_cast<size_t>(i)] * gain_multiplier;
    }
    Emit(position, stiffness, damping, group_names, out_position, out_stiffness, out_damping);
    if (error) error->clear();
    return true;
  }

  if (!jd_active_) {
    // Keep the existing minimum-jerk transition, with its configured duration.
    jd_from_ = measured;
    jd_to_.resize(n);
    for (int i = 0; i < n; ++i) {
      const std::string &name = metadata_.joint_names[static_cast<size_t>(i)];
      jd_to_(i) = use_native_pose ? params_.jd_pose(i)
                                  : metadata_.default_joint_pos[static_cast<size_t>(i)];
      const auto it = params_.limits.find(name);
      if (it != params_.limits.end()) jd_to_(i) = std::clamp(jd_to_(i), it->second.lower, it->second.upper);
    }
    jd_duration_s_ = min_duration_s;
    jd_elapsed_s_  = 0.0;
    jd_active_     = true;
    jd_complete_   = false;
  }

  jd_elapsed_s_ += std::max(0.0, dt_s);
  // Emit at the elapsed time so the first cycle publishes the measured pose (t = 0).
  const double t = std::clamp(jd_elapsed_s_ / std::max(1e-6, jd_duration_s_), 0.0, 1.0);
  // Minimum-jerk: 10t^3 - 15t^4 + 6t^5 has zero velocity and acceleration at both ends.
  const double s = t * t * t * (10.0 + t * (-15.0 + 6.0 * t));

  Eigen::VectorXd position(n), stiffness(n), damping(n);
  for (int i = 0; i < n; ++i) {
    position(i)  = jd_from_(i) + (jd_to_(i) - jd_from_(i)) * s;
    stiffness(i) = use_native_gains ? params_.jd_stiffness(i)
                                    : metadata_.joint_stiffness[static_cast<size_t>(i)] * gain_multiplier;
    damping(i)   = use_native_gains ? params_.jd_damping(i)
                                    : metadata_.joint_damping[static_cast<size_t>(i)] * gain_multiplier;
  }

  if (t >= 1.0) {
    jd_active_   = false;
    jd_complete_ = true;
  }
  if (!position.allFinite()) {
    if (error) *error = "JOINT_DEFAULT trajectory produced a non-finite position";
    return false;
  }

  Emit(position, stiffness, damping, group_names, out_position, out_stiffness, out_damping);
  if (error) error->clear();
  return true;
}
