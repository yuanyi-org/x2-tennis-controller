#include "x2_rl_deploy_controller/runtime_policy_logic.h"

// ActivePolicy numeric values are deliberately mirrored here to keep this helper ROS-free:
// standing=0, tracking=1, vendor_tracking=2.
double ResolveRuntimeGainMultiplier(bool named_policy_mode, int active_policy,
                                   double standing_gain, double named_experiment_gain,
                                   double legacy_vendor_gain)
{
  if (named_policy_mode && active_policy != 0) return named_experiment_gain;
  if (active_policy == 2) return legacy_vendor_gain;
  return standing_gain;
}

bool SimHarnessReleaseDue(bool sim_configured, bool observe_only, bool already_released)
{
  if (!sim_configured) return false;   // robot configs never write the sim control file
  if (observe_only) return false;      // observe-only never releases the harness
  if (already_released) return false;  // one-shot per process
  return true;
}
