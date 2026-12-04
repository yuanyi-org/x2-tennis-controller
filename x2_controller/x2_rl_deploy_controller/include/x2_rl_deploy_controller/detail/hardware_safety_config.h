#pragma once

// The `safety` block of a hardware configuration, parsed away from the rest of the schema.
//
// This lives in its own translation unit because the block is the largest and most
// validation-heavy part of the file: timeouts, the two sensor-group lists, the tilt watchdog and
// the tennis target slew limit.  Splitting it keeps `hardware_config.cc` and
// `LoadHardwareConfigBase` inside the repository's structure limits without changing either the
// accepted keys or the error text.
//
// The caller owns the error sink so that every message lands in the same `HardwareConfigLoad`
// error list, in file order, exactly as before the split.

#include <functional>
#include <string>

#include <yaml-cpp/yaml.h>

#include "x2_rl_deploy_controller/hardware_config.h"

namespace x2::config_detail
{

/// Parse `safety` into `out`.  Every value is validated fail-closed: an unusable value appends one
/// message through `err` and leaves the previous default in place, so a rejected key can never
/// quietly contribute a permissive setting.
void ParseSafetyBlock(const YAML::Node &safety, HardwareConfig::Safety *out,
                      const std::function<void(const std::string &)> &err);

}  // namespace x2::config_detail
