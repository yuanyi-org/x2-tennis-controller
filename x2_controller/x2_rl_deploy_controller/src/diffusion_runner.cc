#include "x2_rl_deploy_controller/diffusion_runner.h"

#include <utility>

DiffusionRunner::DiffusionRunner(DiffusionRunnerOptions options,
                                 std::unique_ptr<DiffusionRunnerBackend> backend)
: PlanRunner(std::move(options), std::move(backend))
{
}
