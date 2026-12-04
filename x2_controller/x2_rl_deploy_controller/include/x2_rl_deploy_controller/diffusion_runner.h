#pragma once

// D5 DIFFUSION_TRACKING runner.  The manager-facing lifecycle, the preparation thread and the
// candidate/receipt protocol live in PlanRunner; this class binds the diffusion family identity
// and the diffusion backend factory to that shared lifecycle.

#include <memory>
#include <string>

#include "x2_rl_deploy_controller/plan_runner.h"

class DiffusionControllerLane;

using DiffusionRunnerBackend = PlanRunnerBackend;
using DiffusionRunnerOptions = PlanRunnerOptions;

/// Wrap the already configured and preloaded D5 lane.  This factory never calls Preload(); G3a
/// performs startup preload before any runner thread exists.  A missing or non-preloaded lane is
/// refused explicitly by Prepare().
std::unique_ptr<DiffusionRunnerBackend> MakeDiffusionRunnerBackend(
    std::unique_ptr<DiffusionControllerLane> lane);
/// Runtime adoption may retain the lane for diagnostics and reset handling.  The returned
/// backend borrows it; the caller keeps the lane alive until the runner is destroyed.
std::unique_ptr<DiffusionRunnerBackend> MakeDiffusionRunnerBackend(DiffusionControllerLane* lane);

/// D5 DIFFUSION_TRACKING runner.  The public behaviour is the PlanRunner lifecycle.
class DiffusionRunner final : public PlanRunner
{
 public:
  DiffusionRunner(DiffusionRunnerOptions options,
                  std::unique_ptr<DiffusionRunnerBackend> backend);
};
