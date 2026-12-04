#pragma once

// The `hardware.ball_observation` block, parsed apart from the rest of the hardware config.
//
// The block is what creates the ball source: the camera subscription (the default), or the
// motion-capture relay when `source: mocap`.  It also records `require_ready` in the evidence
// manifest, declares the measured motion-capture transform that source converts with, and (since
// the measured-joint ring landed) toggles the optional 1 Hz ring dump.  It is a cohesive unit, so it
// lives here rather than in the file-wide parser: that file is inside the structure limit and this
// block would put it over.
//
// Everything the block names is checked, and nothing is defaulted except `topic` (the approved
// camera topic), `require_ready`, `log_joint_history` and the motion-capture `topic`.  A transform
// has no code default: the measured values belong to one robot at one marker mounting, so a block
// that omits them is refused rather than filled in.

#include <functional>

#include <yaml-cpp/yaml.h>

#include "x2_rl_deploy_controller/hardware_config.h"
#include "x2_rl_deploy_controller/mocap_ball_adapter.h"
#include "x2_rl_deploy_controller/mocap_frame_check.h"

/// Parse the block.  `node` may be undefined; `log_joint_history` defaults to false, so a config
/// that names only `topic` and `require_ready` keeps the evidence volume it had.  Unknown keys are
/// refused rather than ignored: a misspelt key would otherwise look wired.
///
/// `source` decides which keys are legal.  `mocap:` under `source: stereo` (or with no `source`) and
/// a block-level `topic` under `source: mocap` are both refused, so a leftover block or topic cannot
/// look wired while the other source runs.  `source: mocap` requires the `mocap:` block, and that
/// block requires `robot_body`, `ball_body`, `capture_offset_s`,
/// `rotation_body_to_pelvis_rpy_deg` and `translation_body_origin_in_pelvis_m`; the rotation is
/// validated with `x2::d5::ValidateMocapConfig` here, at load, and never at message rate.
/// `mocap.history` is optional: absent or `latest` is the shipped latest-three selector, and
/// `spaced` is the simulation A/B selector.  Any other value is refused at load.
void ParseBallObservationBlock(const YAML::Node &node,
                               HardwareConfig::BallObservation *out,
                               const std::function<void(const std::string &)> &err);

/// The adapter's view of the same block: one field list, so the parser and the source factory
/// cannot drift apart.  The parser refuses a motion-capture block that `ValidateMocapConfig` rejects,
/// so no wrong transform can reach a subscription.
x2::d5::MocapBallConfig MocapBallConfigFrom(const HardwareConfig::BallObservation &cfg);

/// The checker's view of the same block: the `frame_check:` tunables plus the measured transform
/// copied out of `MocapBallConfigFrom` above, so the checker and the ball source can never use
/// different transforms and no second parser exists.  The runtime maps it once at startup.
x2::d5::MocapFrameCheckConfig MocapFrameCheckConfigFrom(const HardwareConfig::BallObservation &cfg);
