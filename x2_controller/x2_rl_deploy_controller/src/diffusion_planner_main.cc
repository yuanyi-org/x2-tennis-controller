// Entry point of the production D5 planner worker executable.
//
// The worker is a persistent child process spawned by SpawnedPlannerExecutor: argv[1] is the
// private channel path and `--denoiser <asset>` names the frozen denoiser.  This file adds no
// behavior to the worker main; it exists so the package can build the executable the runtime
// names in PlannerWorkerBootParams (installed beside the controller binary).
//
// The worker creates its denoiser session only after exec and never decodes an action.

#include "x2_rl_deploy_controller/diffusion_runtime.h"

int main(int argc, char** argv)
{
  return x2::d5::RunDiffusionPlannerWorkerMain(argc, argv);
}
