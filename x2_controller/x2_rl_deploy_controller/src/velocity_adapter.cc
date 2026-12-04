#include "x2_rl_deploy_controller/velocity_adapter.h"

#include <algorithm>
#include <cmath>

void VelocityAdapter::Init(const PolicyMetadata &metadata, const std::string &expect_input, const std::string &expect_output,
                          const Eigen::VectorXd &hold_position)
{
  metadata_    = metadata;
  expect_input_  = expect_input;
  expect_output_ = expect_output;
  hold_position_ = hold_position;
}

bool VelocityAdapter::Validate(std::string *error)
{
  auto fail = [&error](const std::string &message) {
    if (error) *error = message;
    return false;
  };

  // The accepted layouts are derived from the model's own `observation_names`: the six standing
  // terms in order, or those six followed by either tennis ball term last (`ball_pos` for the
  // 105-wide export, `ball_hist_pelvis` for the 112-wide one).  The same call yields the width the
  // loader's ONNX input-shape gate and the runner use, so the check and the two sizes cannot
  // disagree about which layout the export declares.  Any other layout means the export does not
  // match what this adapter assembles, and guessing is forbidden.
  if (VelocityObservationWidth(metadata_) < 0) {
    std::string got;
    for (const auto &term : metadata_.observation_names) got += (got.empty() ? "" : ",") + term;
    return fail("policy observation terms do not match the velocity adapter (got: " + got + ")");
  }

  for (size_t i = 0; i < metadata_.observation_terms_scale.size(); ++i) {
    if (std::abs(metadata_.observation_terms_scale[i] - 1.0) > 1e-6) {
      return fail("observation term '" + metadata_.observation_names[i] + "' has scale " +
                  std::to_string(metadata_.observation_terms_scale[i]) +
                  "; the velocity adapter only supports 1.0 (normalizer must stay inside the model)");
    }
  }

  if (metadata_.command_names.size() != 1 || metadata_.command_names[0] != "twist") {
    return fail("metadata command_names must be ['twist'] for the velocity adapter");
  }

  if (error) error->clear();
  return true;
}

bool VelocityAdapter::BuildObservation(const AdapterObsContext &ctx, Eigen::VectorXf *obs, std::string *error)
{
  auto fail = [&error](const std::string &message) {
    if (error) *error = message;
    return false;
  };

  const int n = static_cast<int>(metadata_.joint_names.size());
  // The action term is the previous raw action, so its width is the export's action width, not the
  // joint count: 29 for the 112-wide tennis layout, `joint_names.size()` for every other export.
  const int action_count = PolicyActionWidth(metadata_);

  if (ctx.joint_pos.size() != n) return fail("joint_pos has " + std::to_string(ctx.joint_pos.size()) + " values, expected " + std::to_string(n));
  if (ctx.joint_vel.size() != n) return fail("joint_vel has " + std::to_string(ctx.joint_vel.size()) + " values, expected " + std::to_string(n));
  if (ctx.prev_action.size() != action_count) return fail("prev_action has " + std::to_string(ctx.prev_action.size()) + " values, expected " + std::to_string(action_count));

  // Fail closed on non-finite sensor values rather than clamping or zeroing them.
  if (!ctx.ang_vel.allFinite()) return fail("base_ang_vel contains a non-finite value");
  if (!ctx.projected_gravity.allFinite()) return fail("projected_gravity contains a non-finite value");
  if (!ctx.joint_pos.allFinite()) return fail("joint_pos contains a non-finite value");
  if (!ctx.joint_vel.allFinite()) return fail("joint_vel contains a non-finite value");
  if (!ctx.prev_action.allFinite()) return fail("prev_action contains a non-finite value");
  if (!ctx.command.allFinite()) return fail("command contains a non-finite value");
  if (ctx.has_ball_pos && !ctx.ball_pos_plate.allFinite()) return fail("ball_pos contains a non-finite value");
  const BallHistoryObservation ball_history = ctx.BallHistoryObs();
  if (ball_history.values_valid && !ball_history.values.allFinite()) return fail("ball_hist_pelvis contains a non-finite value");

  // Projected gravity must stay a unit vector (within tolerance): it is a rotated unit
  // gravity, and a bad quaternion shows up here first.
  const float norm = ctx.projected_gravity.norm();
  if (std::abs(norm - 1.0F) > 0.05F) {
    return fail("projected_gravity norm is " + std::to_string(norm) + ", expected ~1 (check the IMU quaternion)");
  }

  // The width is the one the export's own names declare (102 standing, 105 with `ball_pos` last,
  // 112 with the `ball_hist_pelvis` history last).  Validate() refuses any other layout at load
  // time; a direct caller gets the same refusal here rather than a guessed width.
  const int width = VelocityObservationWidth(metadata_);
  if (width < 0) return fail("policy observation terms do not match the velocity adapter");
  obs->resize(width);
  int offset = 0;
  for (const auto &term : metadata_.observation_names) {
    if (term == "base_ang_vel") {
      obs->segment(offset, 3) = ctx.ang_vel;
      offset += 3;
    } else if (term == "projected_gravity") {
      obs->segment(offset, 3) = ctx.projected_gravity;
      offset += 3;
    } else if (term == "joint_pos") {
      // measured - default_joint_pos, converted from the metadata doubles.
      Eigen::VectorXf defaults(n);
      for (int i = 0; i < n; ++i) defaults(i) = static_cast<float>(metadata_.default_joint_pos[static_cast<size_t>(i)]);
      obs->segment(offset, n) = ctx.joint_pos - defaults;
      offset += n;
    } else if (term == "joint_vel") {
      obs->segment(offset, n) = ctx.joint_vel;
      offset += n;
    } else if (term == "actions") {
      obs->segment(offset, action_count) = ctx.prev_action;
      offset += action_count;
    } else if (term == "command") {
      obs->segment(offset, 3) = ctx.command;
      offset += 3;
    } else if (term == "ball_pos") {
      // The tennis export's last term: the ball centre in the plate frame, metres.  With no
      // estimate the adapter writes zeros and keeps going, so a missing perception process cannot
      // stop the standing holder.  A zero ball vector must never reach the policy in practice: the
      // tennis family refuses engagement until the provider has a value (stage 2b), and the
      // runtime counts and logs every observation built without one.  Reusing a previous tick's
      // value here instead would fabricate a measurement the estimator never made.
      obs->segment(offset, 3) = ctx.has_ball_pos ? ctx.ball_pos_plate : Eigen::Vector3f::Zero();
      offset += 3;
    } else if (term == "ball_hist_pelvis") {
      // The 112-wide export's last term: three ball samples in the PELVIS frame, each with its own
      // age (12 values).  The adapter writes whatever the context's accessor returns, which is
      // zeros plus `values_valid == false` while the runtime has no history; the width and the order
      // are fixed here, so the layout is complete and testable without a perception stream.  As with
      // `ball_pos`, zeros never reach the policy in practice because the tennis family keeps its
      // ball gate.
      obs->segment(offset, kBallHistoryWidth) = ball_history.values;
      offset += kBallHistoryWidth;
    } else {
      return fail("unknown observation term '" + term + "'");
    }
  }

  if (error) error->clear();
  return true;
}

bool VelocityAdapter::BuildTarget(const Eigen::VectorXf &raw_action, double gain_multiplier, AdapterTarget *target,
                                  std::string *error)
{
  // The metadata-driven conversion is shared with the pipeline's direct path, including the mapping
  // of a named action subset onto the joints it drives and the hold target for the rest.
  const Eigen::VectorXd *hold_position = hold_position_.size() == static_cast<Eigen::Index>(metadata_.joint_names.size())
                                             ? &hold_position_
                                             : nullptr;
  return BuildAdapterTarget(metadata_, raw_action, gain_multiplier, target, error, hold_position);
}
