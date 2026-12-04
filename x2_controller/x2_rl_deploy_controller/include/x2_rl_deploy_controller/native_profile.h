#pragma once

#include <map>
#include <string>
#include <vector>

/**
 * @brief Measured joint profile of the robot's *native* motion controller.
 *
 * Source: `native_capture/` (Stage A) switches the native controller through
 * DAMPING_DEFAULT / JOINT_DEFAULT / STAND_DEFAULT while recording every joint command, and
 * `emit_hardware_profile.py` turns the analysis into the file this loader reads
 * (`config/hardware/x2_native_profile.yaml`).
 *
 * What each table is for:
 *   - `damping`       the latched-stop / startup command: the vendor holds stiffness 0 and
 *                     position 0 with a per-joint damping value (torque = -Kd * qdot).
 *   - `joint_default` the vendor's position-control stand (`JOINT_DEFAULT`): the gains our
 *                     JOINT_DEFAULT path should hold with, while the *target pose* stays the
 *                     policy's exported default (config `joint_default.pose_source`).
 *   - `standing`      the vendor's stable stand (`STAND_DEFAULT`), recorded for reference
 *                     and comparison. It is deliberately NOT a gain source for the RL path:
 *                     those gains must stay inside the policy's training PD randomization
 *                     (0.7-1.3x of the exported kp/kd), which the native values exceed.
 *
 * The file is machine-generated and carries provenance (bag SHA-256, firmware, AimDK
 * version, capture time). Load() rejects a profile whose provenance points into the
 * simulator workspace, and the caller is expected to require complete joint coverage
 * before command mode starts.
 */
struct NativeJointProfile
{
  double position{0.0};
  double velocity{0.0};
  double effort{0.0};
  double stiffness{0.0};
  double damping{0.0};
  int    samples{0};
};

struct NativeProfileProvenance
{
  std::string capture_dir;
  std::string captured_utc;
  std::string host;
  std::string firmware;
  std::string aimdk_version;
  std::string bag_file;
  std::string bag_sha256;
  std::string source_tool;
  long long   bag_bytes{0};
  std::vector<std::string> notes;
};

struct NativeProfile
{
  std::string schema;
  NativeProfileProvenance provenance;
  // Joint names in the file's order (HAL group order: leg, waist, arm, head).
  std::vector<std::string> joints;
  std::map<std::string, NativeJointProfile> damping;
  std::map<std::string, NativeJointProfile> joint_default;
  std::map<std::string, NativeJointProfile> standing;

  bool HasDamping() const { return !damping.empty(); }
  bool HasJointDefault() const { return !joint_default.empty(); }
};

struct NativeProfileLoad
{
  NativeProfile             profile;
  std::vector<std::string>  errors;
  std::vector<std::string>  warnings;
};

/// Parse a generated profile. Returns false when `errors` is non-empty.
bool LoadNativeProfile(const std::string &path, NativeProfileLoad *out);

/// Joints of `joint_names` that `table` does not cover, in the given order.
std::vector<std::string> NativeProfileMissingJoints(
  const std::map<std::string, NativeJointProfile> &table, const std::vector<std::string> &joint_names);
