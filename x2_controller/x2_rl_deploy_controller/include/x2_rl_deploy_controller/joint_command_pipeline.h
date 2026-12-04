#pragma once

#include <map>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/policy_adapter.h"
#include "x2_rl_deploy_controller/safety_supervisor.h"

/**
 * @brief Policy-to-motor dataflow (design section 5), evaluated at 500 Hz.
 *
 * Order of operations per joint:
 *   raw action -> finite guard -> q = default + a * scale
 *   -> optional engagement blend -> optional target slew limit -> command (velocity = effort = 0)
 * Policy targets are not joint-limit clipped (BeyondMimic sec. 4.4).  The slew limit is off
 * unless a lane enables it: `rate_limit_rad_s` <= 0 keeps the previous behaviour, where every
 * finite target passes straight to publication.  See `safety.tennis_joint_rate_limit`.
 *
 * Gain selection: 1.0 x metadata kp/kd, the exported training gains. The blend
 * ramps measured positions into live targets (and gains from damping values into policy
 * gains) over blend_s when RL engages. A latch bypasses everything and the caller emits
 * the damping profile directly.
 */
class JointCommandPipeline
{
 public:
  struct Limits
  {
    double lower{0.0};
    double upper{0.0};
  };

  struct Params
  {
    // Per-joint limits from robot_model.h, keyed by joint name.
    std::map<std::string, Limits> limits;
    // Engagement blend duration (design: 0.5 s).
    double           blend_s{0.5};
    bool             clamp_to_limits{true};

    // Target slew limit in rad/s, applied to the EMITTED position of every joint except those
    // named in `rate_limit_exempt_joints`.  <= 0 (the default) disables it, which is the
    // behaviour every lane had before the tennis family asked for one: the 2026-09 removal of
    // slew limiting (commit 6ce2200) reasoned from a validated policy whose legitimate
    // landing motion was 24 rad/s, so no lane is limited unless its configuration asks.
    //
    // This bounds the COMMANDED target, not the measured joint speed: the PD still pulls toward
    // the target, so a large target error remains possible and the torque saturation counter is
    // still the evidence for it.  The seed is the measured pose at engagement, so the first
    // cycle cannot jump.
    double                   rate_limit_rad_s{0.0};
    std::vector<std::string> rate_limit_exempt_joints;

    // Measured JOINT_DEFAULT overrides (native profile), aligned with the metadata joint
    // order. Empty means "use the exported kp/kd x gain_multiplier", which is the unmeasured
    // fallback. The pose override selects the hold target; empty keeps the exported default
    // pose (so the RL observation starts near nominal).
    Eigen::VectorXd jd_stiffness;
    Eigen::VectorXd jd_damping;
    Eigen::VectorXd jd_pose;
  };

  void Init(const PolicyMetadata &metadata, const Params &params, SafetySupervisor *safety);

  /// The lane parameters with the target slew limit enabled.  `max_rad_s` <= 0 returns `params`
  /// unchanged (no lane pays for a feature it did not ask for).  Throws std::runtime_error when
  /// `exempt_joints` names a joint the export does not drive: a silently ignored exemption would
  /// limit the racket arm, and a silently ignored limit would not limit at all.  Throwing matches
  /// this startup path's other refusals.  Plain values only, so this header stays free of the
  /// configuration schema.
  static Params RateLimitedParams(const Params &params, double max_rad_s,
                                  const std::vector<std::string> &exempt_joints,
                                  const std::vector<std::string> &joint_names);

  /// Called when RL engages: snapshot measured positions and start the blend.
  /// `measured` is indexed by metadata joint order; `measured_stiffness`/`_damping` are the
  /// gains the joints were last commanded with (damping profile values) to blend from.
  void BeginEngagement(const Eigen::VectorXd &measured, const Eigen::VectorXd &measured_stiffness,
                       const Eigen::VectorXd &measured_damping);

  /// Reset any active blend and joint-default transition (mode exit).
  void Reset();

  /// Advance the pipeline for one 500 Hz cycle. `dt_s` is the elapsed control period.
  /// Returns false on invalid targets; the caller handles the damping latch.
  bool Step(const Eigen::VectorXf &raw_action, const Eigen::VectorXd &measured, double dt_s, double gain_multiplier,
            const std::vector<std::string> &group_names, std::map<std::string, double> *out_position,
            std::map<std::string, double> *out_stiffness, std::map<std::string, double> *out_damping,
            std::string *error);

  /// JOINT_DEFAULT: minimum-jerk trajectory from measured positions to the hold target
  /// (params_.jd_pose when set, else the metadata default pose). Returns true while the
  /// trajectory is running or holding its completed target. Duration is min_duration_s;
  /// there is no target-rate limiter or rate-based duration extension. Gains are
  /// params_.jd_stiffness/_damping when set (measured), else metadata gains x gain_multiplier.
  bool JointDefaultStep(const Eigen::VectorXd &measured, double dt_s, double min_duration_s,
                        double gain_multiplier, const std::vector<std::string> &group_names,
                        std::map<std::string, double> *out_position, std::map<std::string, double> *out_stiffness,
                        std::map<std::string, double> *out_damping, std::string *error);

  /// True once the JOINT_DEFAULT trajectory has completed (RL may be requested).
  bool joint_default_complete() const { return jd_complete_; }
  /// Walk progress for the operator status line (seconds elapsed / planned duration).
  double joint_default_elapsed_s() const { return jd_elapsed_s_; }
  double joint_default_duration_s() const { return jd_duration_s_; }

 private:
  void   Emit(const Eigen::VectorXd &position, const Eigen::VectorXd &stiffness, const Eigen::VectorXd &damping,
              const std::vector<std::string> &group_names, std::map<std::string, double> *out_position,
              std::map<std::string, double> *out_stiffness, std::map<std::string, double> *out_damping);

  PolicyMetadata metadata_;
  Params         params_;

  // Engagement blend state.
  bool            blend_active_{false};
  double          blend_elapsed_s_{0.0};
  Eigen::VectorXd blend_from_position_;
  Eigen::VectorXd blend_from_stiffness_;
  Eigen::VectorXd blend_from_damping_;

  // JOINT_DEFAULT trajectory state.
  bool            jd_active_{false};
  bool            jd_complete_{false};
  double          jd_elapsed_s_{0.0};
  double          jd_duration_s_{0.0};
  Eigen::VectorXd jd_from_;
  Eigen::VectorXd jd_to_;

  // Target slew-limit state.  `rate_exempt_` is resolved from params_.rate_limit_exempt_joints
  // against the metadata joint order in Init(), so Step() does no string lookup.  `rate_last_`
  // is the last EMITTED position, seeded from the measured pose at engagement; the first cycle
  // after a reset seeds rather than clamps, so enabling the limit can never manufacture a step.
  std::vector<char> rate_exempt_;
  Eigen::VectorXd   rate_last_;
  bool              rate_last_valid_{false};
};
