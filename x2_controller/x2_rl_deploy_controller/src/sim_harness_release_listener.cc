#include "x2_rl_deploy_controller/sim_harness_release_listener.h"

#include <utility>

#include "x2_rl_deploy_controller/policy_family_owner.h"
#include "x2_rl_deploy_controller/runtime_policy_logic.h"

SimHarnessReleaseListener::SimHarnessReleaseListener(SimHarnessReleaseListenerOptions options)
: options_(std::move(options))
{
}

bool SimHarnessReleaseListener::OnOwnershipChange(const OwnershipChangeEvent& event)
{
  // JOINT_DEFAULT is the pre-RL hold. Its ownership is manager-visible but it is not an RL
  // engagement event, so it must not release the simulation harness.
  if (event.to_runner == policy_family_owner::kJointDefault) return false;
  const bool due = SimHarnessReleaseDue(options_.sim_configured, options_.observe_only,
                                        release_attempted(), event.reference_family,
                                        event.unique_step_accepted);
  if (!due) return false;

  // SimReleaseHarness exchanges its own one-shot flag before it attempts the file operation.
  // Exchange first here as well.  A failed write is therefore not retried by a later owner.
  bool expected = false;
  if (!release_attempted_.compare_exchange_strong(expected, true, std::memory_order_acq_rel,
                                                   std::memory_order_acquire)) {
    return false;
  }

  bool succeeded = false;
  try {
    succeeded = options_.release && options_.release();
  } catch (...) {
    succeeded = false;
  }
  release_succeeded_.store(succeeded, std::memory_order_release);
  return true;
}
