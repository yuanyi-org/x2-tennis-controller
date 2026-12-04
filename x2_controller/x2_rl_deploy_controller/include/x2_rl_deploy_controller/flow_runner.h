#pragma once

// Flow-tracking runner.  The manager-facing lifecycle, the preparation thread and the
// candidate/receipt protocol live in PlanRunner; this class binds the flow family identity and
// the flow backend factory to that shared lifecycle.

#include <memory>

#include "x2_rl_deploy_controller/plan_runner.h"

class DiffusionControllerLane;

using FlowRunnerBackend = PlanRunnerBackend;
using FlowRunnerOptions = PlanRunnerOptions;

/// Wrap the already configured and preloaded D5 lane of a flow bundle.  This factory never calls
/// Preload(); startup preload happens before any runner thread exists.  A missing, non-preloaded
/// or non-flow lane is refused explicitly by Prepare().
std::unique_ptr<FlowRunnerBackend> MakeFlowRunnerBackend(
    std::unique_ptr<DiffusionControllerLane> lane);
/// Runtime adoption may retain the lane for diagnostics and reset handling.  The returned
/// backend borrows it; the caller keeps the lane alive until the runner is destroyed.
std::unique_ptr<FlowRunnerBackend> MakeFlowRunnerBackend(DiffusionControllerLane* lane);

/// FLOW_TRACKING runner.  The public behaviour is the PlanRunner lifecycle; the constructor sets
/// the runner and adaptor identity to the flow family owner name.
class FlowRunner final : public PlanRunner
{
 public:
  FlowRunner(FlowRunnerOptions options, std::unique_ptr<FlowRunnerBackend> backend);
};
