#include "x2_rl_deploy_controller/flow_runner.h"

#include "x2_rl_deploy_controller/diffusion_controller_lane.h"
#include "x2_rl_deploy_controller/diffusion_runner.h"

#include <memory>
#include <string>
#include <utility>

namespace
{

/// A flow bundle is the schema-2 family: its `sampler` block declares the Euler x0 grid and its
/// frozen step count, and it carries no DDIM schedule.  The shared lane already copies that block
/// into the runtime request (sampler method, `flow_grid`) when it starts; this backend refuses a
/// lane whose contract is not that bundle rather than letting a diffusion lane run under the flow
/// identity.
bool ValidateFlowContract(const DiffusionControllerLane& lane, std::string* error)
{
  const auto fail = [error](const std::string& text) {
    if (error != nullptr) *error = text;
    return false;
  };
  if (!lane.configured()) {
    return fail("the flow runner requires a D5 lane configured from a flow bundle");
  }
  const x2::d5::DiffusionBundleContract& contract = lane.contract();
  if (contract.family != "flow_tracking" ||
      contract.sampler_method != x2::d5::SamplerMethod::EULER_X0 ||
      !contract.flow_grid.valid) {
    return fail("the flow runner requires the bundle's schema-2 euler_x0 sampler block");
  }
  // The bundle is the only source of the step count: the descriptor parser already cross-checks
  // `step_updates` against `flow_grid.steps`.  A valid diffusion schedule would mean a second
  // update rule travelled with the flow grid.
  if (contract.flow_grid.steps < 1 || contract.ddim_updates != 0) {
    return fail("the flow runner requires the bundle's frozen Euler step count and no schedule");
  }
  for (float alpha_bar : contract.alpha_bars) {
    if (alpha_bar != 0.0F) {
      return fail("a flow bundle must not carry a diffusion schedule");
    }
  }
  // A guided selection is a request overlay, not a sampler feature: the engagement fixes future
  // state rows and both samplers restore them after every update, so the flow grid serves it
  // unchanged.  The runner therefore accepts the selection and the shared lane owns the clock.
  if (error != nullptr) error->clear();
  return true;
}

/// Flow-family backend over the shared D5 lane.  The lane implementation is the one
/// src/diffusion_lane_backend.cc wraps: this class adds the flow contract admission and then
/// forwards every lifecycle call unchanged.
class FlowPlanBackend final : public FlowRunnerBackend
{
 public:
  explicit FlowPlanBackend(std::unique_ptr<DiffusionControllerLane> lane)
  : owned_lane_(std::move(lane)), lane_(owned_lane_.get()),
    lane_backend_(MakeDiffusionRunnerBackend(lane_))
  {
  }

  explicit FlowPlanBackend(DiffusionControllerLane* lane)
  : lane_(lane), lane_backend_(MakeDiffusionRunnerBackend(lane_))
  {
  }

  bool Prepare(const Eigen::Quaternionf& robot_anchor, const DiffusionRunnerInputSource& source,
               DiffusionStepResult* first_action, DiffusionRunnerInput* action_input,
               std::string* error) override
  {
    if (lane_ == nullptr) {
      return Fail(error, "the flow runner backend requires a D5 lane");
    }
    if (!ValidateFlowContract(*lane_, error)) return false;
    return lane_backend_->Prepare(robot_anchor, source, first_action, action_input, error);
  }

  bool Step(const DiffusionRunnerInput& input, DiffusionStepResult* result,
            std::string* error) override
  {
    return lane_backend_->Step(input, result, error);
  }

  bool Acknowledge(const DiffusionStepResult& result, bool accepted,
                   std::string* error) override
  {
    return lane_backend_->Acknowledge(result, accepted, error);
  }

  bool Activate(std::string* error) override { return lane_backend_->Activate(error); }

  bool Standby(std::string* error) override { return lane_backend_->Standby(error); }

  bool SetGeneration(Generation generation, std::string* error) override
  {
    return lane_backend_->SetGeneration(generation, error);
  }

  bool IsFaulted(std::string* why) const override { return lane_backend_->IsFaulted(why); }

  bool Retire(std::string* error) override { return lane_backend_->Retire(error); }

  bool worker_closed() const override { return lane_backend_->worker_closed(); }
  bool worker_alive() const override { return lane_backend_->worker_alive(); }

  std::string PreparationDiagnostic() const override
  {
    return lane_backend_->PreparationDiagnostic();
  }

 private:
  static bool Fail(std::string* error, const std::string& text)
  {
    if (error != nullptr) *error = text;
    return false;
  }

  // Destruction order matters: the delegate borrows the lane, so it is declared last and is
  // destroyed before the owned lane.
  std::unique_ptr<DiffusionControllerLane> owned_lane_;
  DiffusionControllerLane* lane_{nullptr};
  std::unique_ptr<FlowRunnerBackend> lane_backend_;
};

}  // namespace

std::unique_ptr<FlowRunnerBackend> MakeFlowRunnerBackend(
    std::unique_ptr<DiffusionControllerLane> lane)
{
  return std::make_unique<FlowPlanBackend>(std::move(lane));
}

std::unique_ptr<FlowRunnerBackend> MakeFlowRunnerBackend(DiffusionControllerLane* lane)
{
  return std::make_unique<FlowPlanBackend>(lane);
}
