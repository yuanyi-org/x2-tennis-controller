#pragma once

/// Pure gain-selection helper for the pipeline path. `named_experiment_gain` is consulted
/// only for the selected named experimental lane; legacy local tracking intentionally keeps
/// standing_gain for historical safety behavior.
double ResolveRuntimeGainMultiplier(bool named_policy_mode, int active_policy,
                                   double standing_gain, double named_experiment_gain,
                                   double legacy_vendor_gain);

/// One-shot simulation harness-release gate (the bandhook control-file write). Inert for a robot
/// config, never fires in observe-only, and fires once per process. The policy manager reports the
/// ownership event that asks for the check.
bool SimHarnessReleaseDue(bool sim_configured, bool observe_only, bool already_released);
