#pragma once

// One place that turns a `hardware.ball_observation` block into the ball source it selects.
//
// The runtime asks for "the source this config names" and never a concrete provider, so adding a
// source is a change here and in the config parser, not in the runtime.  The factory also owns the
// block's evidence: the source actually selected, the topic it subscribes to, the require_ready
// flag, and - for motion capture - the measured rotation, translation and capture offset that were
// used.  Keeping that list in one function means the manifest cannot describe a source the runtime
// did not build, and the runtime's `ConstructRuntime` names no manifest field of this block.
//
// `set_manifest` is the runtime's manifest sink.  It is called once per field, with the field name
// and its text value, in the same shape `EvidenceLog::SetManifestField` takes.

#include <functional>
#include <memory>
#include <string>

#include "x2_rl_deploy_controller/ball_source.h"
#include "x2_rl_deploy_controller/hardware_config.h"

namespace rclcpp
{
class Node;
}

namespace x2::d5 {

/// Build the source the config selects: `stereo` (the default) or `mocap`.
///
/// Returns nullptr when `cfg.configured` is false, and writes nothing in that case: a config that
/// declares no `hardware.ball_observation` block keeps exactly its old node graph and evidence.
/// The config has already been validated at load, so a `source: mocap` block that reaches here has
/// a complete, orthonormal transform; this function does not repeat that check.
///
/// Writes one console line naming the source and the topic, and for motion capture the two rigid
/// body names and the capture offset.
std::unique_ptr<BallSource> MakeBallSource(rclcpp::Node* node,
                                           const HardwareConfig::BallObservation& cfg,
                                           const std::function<void(std::string, std::string)>&
                                               set_manifest);

}  // namespace x2::d5
