#pragma once

// The reference-free tracker's 226-wide actor observation.
//
// The tracker is the multi-motion teacher export whose reference is an input, not an output.  It
// has no reference head, no time_step input and no body-position term, so every one of its seven
// terms is assembled from the caller: the reference frames come from a JointPoseReferenceSource,
// and the robot terms come from the per-tick AdapterObsContext.  That is the whole point of the
// family: the reference can be replaced without touching the graph.
//
// The plan itself is the ordinary ObservationPlan (reused, never subclassed).  Only the
// `motion_lookahead` width rule differs, and it is switched on by the metadata's own
// `motion_lookahead_steps` declaration, so an export that declares nothing keeps width zero and
// identical behaviour.

#include <string>

#include <Eigen/Core>

#include "x2_rl_deploy_controller/joint_pose_types.h"
#include "x2_rl_deploy_controller/observation_plan.h"
#include "x2_rl_deploy_controller/policy_adapter.h"

namespace x2::joint_pose
{
/// Compile the tracker's plan with the widened `motion_lookahead` term.
///
/// `lookahead_steps` is the preview offset the family runs (`kLookaheadSteps` for this
/// contract); the metadata must declare the same value, because two disagreeing sources of truth
/// would silently shift or shorten the term.  Refused: a null output, a non-positive offset, a
/// metadata declaration that disagrees, any plan whose compiled width is not `kObservationDim`,
/// and any plan that does not consume the reference joint state and the reference anchor
/// orientation (a tracker that read those from its own outputs could not be re-referenced).
bool CompileReferenceFreeTracking(const PolicyMetadata &metadata, int lookahead_steps, ObservationPlan *plan,
                                  std::string *error);

/// Assemble the observation in the plan's exported order, applying each term's scale.
///
/// `current` is the reference frame at the current tick and `lookahead` the frame at
/// `current + lookahead_steps`; both are world-frame rows from the installed source, so no extra
/// alignment is applied here.  Refused, with the output untouched: a plan that was not compiled,
/// a joint-order width mismatch, any wrong reference/frame width, a non-finite or degenerate
/// anchor, non-finite context values, and any non-finite assembled value.
bool BuildJointPoseObservation(const ObservationPlan &plan, const Eigen::VectorXf &default_joint_pos,
                               const JointPoseFrame &current, const JointPoseFrame &lookahead,
                               const AdapterObsContext &ctx, Eigen::VectorXf *obs, std::string *error);

}  // namespace x2::joint_pose
