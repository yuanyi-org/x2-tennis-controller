#pragma once

// Retired policy-lane blocks of a hardware configuration.
//
// The VAE-tracking, diffusion-tracking and flow-tracking lanes were removed.  A configuration
// file that still declares `diffusion:` or `recovery:` (or `sim.diffusion` / `sim.measured_state`)
// is refused instead of ignored: the operator would otherwise launch believing a lane is wired
// that this build cannot run.
//
// This lives in its own translation unit, beside `ParseSafetyBlock`, so that
// `LoadHardwareConfigBase` stays inside the repository's structure limits.  The caller owns the
// error sink, so every message lands in the same `HardwareConfigLoad` list.

#include <functional>
#include <string>

#include <yaml-cpp/yaml.h>

namespace x2::config_detail
{

/// Append one message per removed-lane block found in `root`.  Absent keys append nothing, and a
/// key that is present but null still counts: the operator wrote it, so the file is refused.
void AppendRetiredLaneBlockErrors(const YAML::Node &root,
                                  const std::function<void(const std::string &)> &err);

}  // namespace x2::config_detail
