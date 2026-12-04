#pragma once

#include <string>

#include "x2_rl_deploy_controller/policy_adapter.h"

/**
 * @brief Adapter for the plain obs -> actions velocity policy (the standing release and its tennis
 * variant).
 *
 * Observation layout (taken from the model's own metadata, never from a controller flag):
 *
 *   base_ang_vel(3) projected_gravity(3) joint_pos(31) joint_vel(31) actions(31) command(3)
 *   = 102, the standing export (verified against the 2026-09-15_15-16-56 export)
 *
 *   ... the same six terms followed by ball_pos(3) = 105, the tennis export.  `ball_pos` is the
 *   ball centre in the plate frame (metres), the LAST term; `VelocityObservationWidth` accepts that
 *   one position and no other, so a policy trained on a different order is refused at load.
 *
 *   ... the same six terms followed by the ball history term ball_hist_pelvis(12) = 112, the
 *   tennis history export.  Its export names 29 action joints (`action_joint_names`, without
 *   `head_yaw_joint` and `head_pitch_joint`), so its `actions` term is 29 wide and the full layout
 *   is: base_ang_vel(3) projected_gravity(3) joint_pos(31) joint_vel(31) actions(29) command(3)
 *   ball_hist_pelvis(12).  The history term is three ball samples in the PELVIS frame, four values
 *   each: three coordinates then that sample's age.
 *
 * joint_pos is (measured - default_joint_pos); joint_vel is the HAL-reported velocity;
 * actions is the previous accepted raw action, one value per labelled action; command is the twist
 * command (zero for the standing test).  ball_pos comes from
 * `AdapterObsContext::ball_pos_plate`; with no estimate the validity flag is false and zeros are
 * written, which stage 2b's engagement gate keeps from the policy.  ball_hist_pelvis comes from
 * `AdapterObsContext::BallHistoryObs()`, which the runtime fills with three ball samples in the
 * pelvis frame, newest first, each with its age at the read; it returns zeros plus
 * `values_valid == false` while there is no history.  All observation_terms_scale values must be
 * 1.0: the actor normalizer is baked into the model and the controller adds no scaling of its own.
 */
class VelocityAdapter : public PolicyAdapter
{
 public:
  /// Store the parsed metadata and the expected input/output signature.  `hold_position` is the
  /// operator hold target in `joint_names` order: the runtime copies `joint_default.pose` here (the
  /// same target JOINT_DEFAULT holds) because an export that names fewer actions than joints leaves
  /// the rest to be held.  Empty means no hold target, which every equal-width export is fine with.
  void Init(const PolicyMetadata &metadata, const std::string &expect_input, const std::string &expect_output,
            const Eigen::VectorXd &hold_position = Eigen::VectorXd());

  bool Validate(std::string *error) override;
  bool BuildObservation(const AdapterObsContext &ctx, Eigen::VectorXf *obs, std::string *error) override;
  bool BuildTarget(const Eigen::VectorXf &raw_action, double gain_multiplier, AdapterTarget *target,
                   std::string *error) override;

  /// Signature the ONNX session must present (checked against the loaded session).
  const std::string &expected_input() const { return expect_input_; }
  const std::string &expected_output() const { return expect_output_; }

 private:
  std::string expect_input_{"obs"};
  std::string expect_output_{"actions"};
  Eigen::VectorXd hold_position_;
};
