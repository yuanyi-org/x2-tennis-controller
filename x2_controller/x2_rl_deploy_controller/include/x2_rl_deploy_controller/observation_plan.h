#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/policy_adapter.h"

/// The only observation terms implemented by the X2 mjlab embedded-motion export family.
/// This is deliberately a closed set: an unknown term is a contract error, never a
/// joint-sized fallback.
enum class ObservationTermKind
{
  COMMAND,
  MOTION_LOOKAHEAD,
  PROJECTED_GRAVITY,
  MOTION_ANCHOR_ORI_B,
  BASE_ANG_VEL,
  JOINT_POS,
  JOINT_VEL,
  ACTIONS,
};

struct ObservationTermSpec
{
  ObservationTermKind kind;
  std::string         exported_name;
  int                 offset{0};
  int                 width{0};
  float               scale{1.0F};
};

struct ObservationSensorRequirements
{
  bool reference_joint_state{false};
  bool reference_anchor_orientation{false};
  bool projected_gravity{false};
  bool robot_anchor_orientation{false};
  bool base_ang_vel{false};
  bool joint_pos{false};
  bool joint_vel{false};
  bool previous_action{false};
};

/// Startup-compiled, allocation-free-in-the-control-loop contract for one tracking export.
/// The plan preserves the metadata's term ordering while resolving every width and offset
/// once from the supported X2 tracking family (31 joints, embedded reference I/O).
class ObservationPlan
{
 public:
  static bool CompileTracking(const PolicyMetadata &metadata, ObservationPlan *out, std::string *error);

  int total_width() const { return total_width_; }
  const std::vector<ObservationTermSpec> &terms() const { return terms_; }
  const ObservationSensorRequirements &requirements() const { return requirements_; }

  /// Returns -1 when the term is absent.  `motion_lookahead` may be present at a zero-width
  /// offset, so callers must use this to distinguish it from a missing term.
  int OffsetOf(ObservationTermKind kind) const;
  int WidthOf(ObservationTermKind kind) const;

 private:
  std::vector<ObservationTermSpec> terms_;
  ObservationSensorRequirements requirements_;
  int total_width_{0};
};
