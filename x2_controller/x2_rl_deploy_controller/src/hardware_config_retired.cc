// Retired policy-lane configuration blocks.  See detail/hardware_retired_blocks.h for the contract.

#include "x2_rl_deploy_controller/detail/hardware_retired_blocks.h"

#include <string>

namespace x2::config_detail
{
namespace
{
/// Blocks the removed lanes owned at the top level of the document.
constexpr const char *kRetiredTopLevel[] = {"diffusion", "recovery"};
/// Blocks they owned inside `sim`.  `sim.recovery` is kept: it belongs to the harness release.
constexpr const char *kRetiredSim[] = {"diffusion", "measured_state"};

bool Declared(const YAML::Node &node, const char *key)
{
  // A present-but-null key counts as declared: `diffusion:` with nothing under it is still a file
  // written for the removed lane.
  return node[key].IsDefined() && !node[key].IsNull();
}
}  // namespace

void AppendRetiredLaneBlockErrors(const YAML::Node &root,
                                  const std::function<void(const std::string &)> &err)
{
  for (const char *key : kRetiredTopLevel) {
    if (Declared(root, key)) {
      err(std::string("'") + key +
          "' is no longer supported: the VAE and diffusion policy lanes were removed");
    }
  }
  if (const YAML::Node sim = root["sim"]; sim && sim.IsMap()) {
    for (const char *key : kRetiredSim) {
      if (Declared(sim, key)) {
        err(std::string("sim.") + key +
            " is no longer supported: the diffusion policy lane was removed");
      }
    }
  }
}

}  // namespace x2::config_detail
