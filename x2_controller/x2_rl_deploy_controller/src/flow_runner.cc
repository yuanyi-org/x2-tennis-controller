#include "x2_rl_deploy_controller/flow_runner.h"

#include <utility>

#include "x2_rl_deploy_controller/policy_family_owner.h"

namespace
{

/// The flow family owns one manager runner and one adaptor, both named by its owner name.  The
/// identity is set here rather than defaulted in PlanRunnerOptions, whose defaults name the
/// diffusion family that shares the plan lifecycle.
FlowRunnerOptions WithFlowIdentity(FlowRunnerOptions options)
{
  const char* owner = PolicyFamilyOwnerName(PolicyFamilyId::FLOW_TRACKING);
  options.runner_id = owner;
  options.adaptor_name = owner;
  return options;
}

}  // namespace

FlowRunner::FlowRunner(FlowRunnerOptions options, std::unique_ptr<FlowRunnerBackend> backend)
: PlanRunner(WithFlowIdentity(std::move(options)), std::move(backend))
{
}
