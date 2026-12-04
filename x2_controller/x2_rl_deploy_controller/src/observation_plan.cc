#include "x2_rl_deploy_controller/observation_plan.h"

#include <cmath>
#include <set>
#include <sstream>

namespace
{
const char *TermName(ObservationTermKind kind)
{
  switch (kind) {
    case ObservationTermKind::COMMAND: return "command";
    case ObservationTermKind::MOTION_LOOKAHEAD: return "motion_lookahead";
    case ObservationTermKind::PROJECTED_GRAVITY: return "projected_gravity";
    case ObservationTermKind::MOTION_ANCHOR_ORI_B: return "motion_anchor_ori_b";
    case ObservationTermKind::BASE_ANG_VEL: return "base_ang_vel";
    case ObservationTermKind::JOINT_POS: return "joint_pos";
    case ObservationTermKind::JOINT_VEL: return "joint_vel";
    case ObservationTermKind::ACTIONS: return "actions";
  }
  return "unknown";
}

bool ParseTrackingTerm(const std::string &name, ObservationTermKind *kind)
{
  if (name == "command") *kind = ObservationTermKind::COMMAND;
  else if (name == "motion_lookahead") *kind = ObservationTermKind::MOTION_LOOKAHEAD;
  else if (name == "projected_gravity") *kind = ObservationTermKind::PROJECTED_GRAVITY;
  else if (name == "motion_anchor_ori_b") *kind = ObservationTermKind::MOTION_ANCHOR_ORI_B;
  else if (name == "base_ang_vel") *kind = ObservationTermKind::BASE_ANG_VEL;
  else if (name == "joint_pos") *kind = ObservationTermKind::JOINT_POS;
  else if (name == "joint_vel") *kind = ObservationTermKind::JOINT_VEL;
  else if (name == "actions") *kind = ObservationTermKind::ACTIONS;
  else return false;
  return true;
}

int TrackingTermWidth(ObservationTermKind kind, int joint_count, int motion_lookahead_steps)
{
  switch (kind) {
    case ObservationTermKind::COMMAND: return 2 * joint_count;
    // One preview reference frame (positions then velocities) when the export declares a positive
    // offset.  An export that declares none keeps the disabled zero-width term, which is every
    // export written before the key existed.
    case ObservationTermKind::MOTION_LOOKAHEAD: return motion_lookahead_steps > 0 ? 2 * joint_count : 0;
    case ObservationTermKind::PROJECTED_GRAVITY: return 3;
    case ObservationTermKind::MOTION_ANCHOR_ORI_B: return 6;
    case ObservationTermKind::BASE_ANG_VEL: return 3;
    case ObservationTermKind::JOINT_POS:
    case ObservationTermKind::JOINT_VEL:
    case ObservationTermKind::ACTIONS: return joint_count;
  }
  return -1;
}
}  // namespace

bool ObservationPlan::CompileTracking(const PolicyMetadata &metadata, ObservationPlan *out, std::string *error)
{
  auto fail = [error](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("observation plan output is null");
  const int joint_count = static_cast<int>(metadata.joint_names.size());
  if (joint_count != 31) {
    return fail("tracking observation plan requires the X2 31-joint metadata contract (got " +
                std::to_string(joint_count) + ")");
  }
  if (metadata.command_names != std::vector<std::string>{"motion"}) {
    return fail("tracking observation plan requires metadata command_names ['motion']");
  }
  if (metadata.observation_names.size() != metadata.observation_terms_scale.size()) {
    return fail("tracking observation plan has mismatched observation names/scales");
  }
  if (!metadata.has_supported_observation_contract) {
    return fail("tracking observation metadata lacks the supported zero-history/unbounded-clip contract");
  }
  if (metadata.observation_terms_history_length.size() != metadata.observation_names.size() ||
      metadata.observation_terms_flatten_history_dim.size() != metadata.observation_names.size()) {
    return fail("tracking observation metadata has malformed history/flatten declarations");
  }
  for (const int history : metadata.observation_terms_history_length) {
    if (history != 0) return fail("tracking observation metadata supports only zero history");
  }
  for (const bool flatten : metadata.observation_terms_flatten_history_dim) {
    if (!flatten) return fail("tracking observation metadata supports only flattened current-frame history");
  }

  ObservationPlan candidate;
  std::set<ObservationTermKind> seen;
  int offset = 0;
  for (size_t i = 0; i < metadata.observation_names.size(); ++i) {
    ObservationTermKind kind;
    const std::string &name = metadata.observation_names[i];
    if (!ParseTrackingTerm(name, &kind)) return fail("unsupported tracking observation term '" + name + "'");
    if (!seen.insert(kind).second) return fail("duplicate tracking observation term '" + name + "'");
    const double raw_scale = metadata.observation_terms_scale[i];
    if (!std::isfinite(raw_scale)) return fail("tracking observation term '" + name + "' has a non-finite scalar scale");
    const int width = TrackingTermWidth(kind, joint_count, metadata.motion_lookahead_steps);
    if (width < 0) return fail("unsupported tracking observation term '" + name + "'");
    candidate.terms_.push_back({kind, name, offset, width, static_cast<float>(raw_scale)});
    offset += width;

    switch (kind) {
      case ObservationTermKind::COMMAND:
        candidate.requirements_.reference_joint_state = true;
        break;
      case ObservationTermKind::PROJECTED_GRAVITY:
        candidate.requirements_.projected_gravity = true;
        break;
      case ObservationTermKind::MOTION_ANCHOR_ORI_B:
        candidate.requirements_.reference_anchor_orientation = true;
        candidate.requirements_.robot_anchor_orientation = true;
        break;
      case ObservationTermKind::BASE_ANG_VEL:
        candidate.requirements_.base_ang_vel = true;
        break;
      case ObservationTermKind::JOINT_POS:
        candidate.requirements_.joint_pos = true;
        break;
      case ObservationTermKind::JOINT_VEL:
        candidate.requirements_.joint_vel = true;
        break;
      case ObservationTermKind::ACTIONS:
        candidate.requirements_.previous_action = true;
        break;
      case ObservationTermKind::MOTION_LOOKAHEAD:
        break;
    }
  }

  const std::vector<ObservationTermKind> required = {
      ObservationTermKind::COMMAND, ObservationTermKind::MOTION_LOOKAHEAD, ObservationTermKind::BASE_ANG_VEL,
      ObservationTermKind::JOINT_POS, ObservationTermKind::JOINT_VEL, ObservationTermKind::ACTIONS};
  for (const auto kind : required) {
    if (seen.find(kind) == seen.end()) return fail("tracking observation is missing required term '" + std::string(TermName(kind)) + "'");
  }
  if (seen.find(ObservationTermKind::PROJECTED_GRAVITY) == seen.end() &&
      seen.find(ObservationTermKind::MOTION_ANCHOR_ORI_B) == seen.end()) {
    return fail("tracking observation requires projected_gravity or motion_anchor_ori_b");
  }
  candidate.total_width_ = offset;
  *out = std::move(candidate);
  if (error) error->clear();
  return true;
}

int ObservationPlan::OffsetOf(ObservationTermKind kind) const
{
  for (const auto &term : terms_) if (term.kind == kind) return term.offset;
  return -1;
}

int ObservationPlan::WidthOf(ObservationTermKind kind) const
{
  for (const auto &term : terms_) if (term.kind == kind) return term.width;
  return -1;
}
