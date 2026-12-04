#include "x2_rl_deploy_controller/policy_adapter.h"

#include <algorithm>
#include <cmath>
#include <sstream>

#include "x2_rl_deploy_controller/detail/numeric_checks.h"

const char *const kRequiredMetadataKeys[] = {
    "joint_names",
    "default_joint_pos",
    "joint_stiffness",
    "joint_damping",
    "action_scale",
    "observation_names",
    "observation_terms_scale",
    "command_names",
};

namespace
{
using x2::detail::AllFinite;

/// Largest ball age the actor may read, in seconds.  Training clips at the same value
/// (`BALL_HISTORY_AGE_CLIP_S = 1.0` in mjlab's `tennis_constants.py`), so a bigger number is state
/// the export was never trained on: the age is an INPUT, not a warning flag, and an unbounded value
/// from a stalled publisher is out of distribution rather than merely large.  The provider keeps
/// reporting the true latency - this is the boundary where "how stale it really is" becomes "what
/// the policy may read".
constexpr float kBallHistoryAgeClipS = 1.0F;

/// Upper bound on a declared `motion_lookahead_steps` preview offset.  The widened term is
/// `2 * joint_count` wide whatever the offset is, so this only keeps an absurd value from being
/// accepted as a plausible declaration.
constexpr int kMaxMotionLookaheadSteps = 1024;

std::vector<double> ParseDoubles(const std::string &value, bool *ok)
{
  std::vector<double> out;
  *ok = false;
  if (value.empty()) return out;
  std::stringstream ss(value);
  std::string item;
  while (std::getline(ss, item, ',')) {
    try {
      size_t idx = 0;
      const double v = std::stod(item, &idx);
      if (idx != item.size()) return out;
      out.push_back(v);
    } catch (const std::exception &) {
      return out;
    }
  }
  *ok = true;
  return out;
}

std::vector<std::string> ParseStrings(const std::string &value)
{
  std::vector<std::string> out;
  std::stringstream ss(value);
  std::string item;
  while (std::getline(ss, item, ',')) {
    while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) item.erase(item.begin());
    while (!item.empty() && (item.back() == ' ' || item.back() == '\t' || item.back() == '\r')) item.pop_back();
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

/// Comma-separated list that KEEPS empty entries. The exporter writes one entry per
/// observation term and leaves it empty for terms without a sensor, so dropping empties
/// would silently shift every later term. A trailing delimiter is a real (empty) final
/// entry; std::getline would drop it.
std::vector<std::string> ParseStringsPreservingEmpty(const std::string &value)
{
  std::vector<std::string> out;
  if (value.empty()) return out;
  size_t start = 0;
  while (true) {
    const size_t comma = value.find(',', start);
    const std::string item = comma == std::string::npos ? value.substr(start)
                                                       : value.substr(start, comma - start);
    std::string trimmed = item;
    while (!trimmed.empty() && (trimmed.front() == ' ' || trimmed.front() == '\t')) trimmed.erase(trimmed.begin());
    while (!trimmed.empty() && (trimmed.back() == ' ' || trimmed.back() == '\t' || trimmed.back() == '\r')) trimmed.pop_back();
    out.push_back(trimmed);
    if (comma == std::string::npos) return out;
    start = comma + 1;
  }
}

bool ParseCurrentObservationContract(const std::map<std::string, std::string> &metadata, PolicyMetadata *out,
                                     MetadataCompatibilityProfile profile, std::string *error)
{
  constexpr const char *kHistory = "observation_terms_history_length";
  constexpr const char *kFlatten = "observation_terms_flatten_history_dim";
  constexpr const char *kClip = "observation_terms_clip";
  const bool history_present = metadata.find(kHistory) != metadata.end();
  const bool flatten_present = metadata.find(kFlatten) != metadata.end();
  const bool clip_present = metadata.find(kClip) != metadata.end();
  const size_t count = out->observation_names.size();

  if (!history_present && !flatten_present && !clip_present) {
    if (profile != MetadataCompatibilityProfile::LEGACY_X2_OBSERVATION_V1) {
      if (error) *error = "policy metadata is missing required key 'observation_terms_history_length' for the exported observation contract";
      return false;
    }
    out->observation_terms_history_length.assign(count, 0);
    out->observation_terms_flatten_history_dim.assign(count, true);
    out->has_supported_observation_contract = true;
    return true;
  }
  if (!history_present || !flatten_present || !clip_present) {
    if (error) *error = "policy metadata observation contract requires observation_terms_history_length, "
                        "observation_terms_flatten_history_dim, and observation_terms_clip together";
    return false;
  }

  bool numeric_ok = false;
  const std::vector<double> history = ParseDoubles(metadata.at(kHistory), &numeric_ok);
  if (!numeric_ok || history.size() != count) {
    if (error) *error = "metadata observation_terms_history_length must contain one numeric value per observation term";
    return false;
  }
  out->observation_terms_history_length.clear();
  for (double value : history) {
    if (!std::isfinite(value) || value != std::floor(value) || value != 0.0) {
      if (error) *error = "metadata observation_terms_history_length supports only zero history";
      return false;
    }
    out->observation_terms_history_length.push_back(0);
  }

  const std::vector<double> flatten = ParseDoubles(metadata.at(kFlatten), &numeric_ok);
  if (!numeric_ok || flatten.size() != count) {
    if (error) *error = "metadata observation_terms_flatten_history_dim must contain one scalar per observation term";
    return false;
  }
  out->observation_terms_flatten_history_dim.clear();
  for (double value : flatten) {
    if (!std::isfinite(value) || value != 1.0) {
      if (error) *error = "metadata observation_terms_flatten_history_dim supports only 1 (flattened current frame)";
      return false;
    }
    out->observation_terms_flatten_history_dim.push_back(true);
  }

  std::stringstream clip_stream(metadata.at(kClip));
  std::string clip;
  size_t clip_count = 0;
  while (std::getline(clip_stream, clip, ',')) {
    const size_t sep = clip.find(';');
    if (sep == std::string::npos || clip.find(';', sep + 1) != std::string::npos) {
      if (error) *error = "metadata observation_terms_clip must contain low;high pairs";
      return false;
    }
    try {
      size_t low_end = 0, high_end = 0;
      const double low = std::stod(clip.substr(0, sep), &low_end);
      const std::string high_text = clip.substr(sep + 1);
      const double high = std::stod(high_text, &high_end);
      if (low_end != sep || high_end != high_text.size() || !std::isinf(low) || !std::isinf(high) || low >= 0.0 || high <= 0.0) {
        if (error) *error = "metadata observation_terms_clip supports only unbounded -inf;inf values";
        return false;
      }
    } catch (const std::exception &) {
      if (error) *error = "metadata observation_terms_clip has an invalid bound";
      return false;
    }
    ++clip_count;
  }
  if (clip_count != count) {
    if (error) *error = "metadata observation_terms_clip must contain one low;high pair per observation term";
    return false;
  }
  out->has_supported_observation_contract = true;
  return true;
}

/// Optional action order, in the same pass that validates it: the declared names, and the map
/// action index -> index in `joint_names` that the per-tick conversion reads.  Absent means the
/// export drives every declared joint, which is the 102- and 105-wide layouts and every export
/// written before the key existed, and then action i drives joint i.  Rejecting a name that is not
/// a declared joint, or a repeated one, is what keeps the map a bijection onto the joints it drives.
bool ParseActionOrder(const std::map<std::string, std::string> &metadata, PolicyMetadata *out, std::string *error)
{
  auto fail = [error](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  const auto declared = metadata.find("action_joint_names");
  if (declared != metadata.end()) {
    out->action_joint_names = ParseStrings(declared->second);
    if (out->action_joint_names.empty()) return fail("metadata action_joint_names is empty");
    std::vector<std::string> unique = out->action_joint_names;
    std::sort(unique.begin(), unique.end());
    if (std::adjacent_find(unique.begin(), unique.end()) != unique.end()) {
      return fail("metadata action_joint_names contains duplicate entries");
    }
    for (const std::string &name : out->action_joint_names) {
      if (std::find(out->joint_names.begin(), out->joint_names.end(), name) == out->joint_names.end()) {
        return fail("metadata action_joint_names names '" + name + "', which is not in joint_names");
      }
    }
  }
  const std::size_t count =
      out->action_joint_names.empty() ? out->joint_names.size() : out->action_joint_names.size();
  out->action_joint_indices.assign(count, -1);
  for (std::size_t action = 0; action < count; ++action) {
    const std::string &name = out->action_joint_names.empty() ? out->joint_names[action]
                                                              : out->action_joint_names[action];
    out->action_joint_indices[action] =
        static_cast<int>(std::find(out->joint_names.begin(), out->joint_names.end(), name) -
                         out->joint_names.begin());
  }
  return true;
}

/// `action_scale` is the one per-ACTION vector, so it follows the action width and not the joint
/// count: 31 entries when the export declares no action order, 29 when it declares the 29 joints it
/// drives.  The per-joint vectors (`default_joint_pos`, `joint_stiffness`, `joint_damping`) stay per
/// JOINT, because they describe joints the policy reads and holds, not values it computes.
bool ParseActionScale(const std::map<std::string, std::string> &metadata, int action_count,
                      std::vector<double> *out, std::string *error)
{
  bool ok = false;
  *out = ParseDoubles(metadata.at("action_scale"), &ok);
  if (!ok) {
    if (error) *error = "metadata action_scale is not a list of numbers";
    return false;
  }
  if (static_cast<int>(out->size()) != action_count) {
    if (error) {
      *error = "metadata action_scale has " + std::to_string(out->size()) + " values, expected " +
               std::to_string(action_count) + " (one per action)";
    }
    return false;
  }
  if (!AllFinite(*out)) {
    if (error) *error = "metadata action_scale contains a non-finite value";
    return false;
  }
  return true;
}

}  // namespace

int PolicyActionWidth(const PolicyMetadata &metadata)
{
  if (!metadata.action_joint_names.empty()) return static_cast<int>(metadata.action_joint_names.size());
  return static_cast<int>(metadata.joint_names.size());
}

int RecognizedTermSize(const std::string &term, int joint_count, const std::vector<std::string> &command_names,
                       int motion_lookahead_steps, int action_count)
{
  if (term == "base_ang_vel" || term == "projected_gravity") return 3;
  if (term == "motion_anchor_ori_b") return 6;
  // One preview reference frame, not a stack: the export's declared offset decides whether the
  // term exists at all, and an export that declares nothing keeps the disabled zero-width term.
  if (term == "motion_lookahead") return motion_lookahead_steps > 0 ? 2 * joint_count : 0;
  if (term == "joint_pos" || term == "joint_vel" || term == "reference_joint_pos" ||
      term == "reference_joint_vel") return joint_count;
  // The action term is the previous raw action, so it is as wide as the export's action vector: the
  // declared action order when the export names one, the joint count otherwise.
  if (term == "actions") return action_count > 0 ? action_count : joint_count;
  if (term == "command") {
    if (command_names == std::vector<std::string>{"twist"}) return 3;
    if (command_names == std::vector<std::string>{"motion"}) return 2 * joint_count;
  }
  // A tennis export appends exactly one ball term, LAST: the current ball centre in the plate frame
  // (`ball_pos`, 3 values) or the three-sample pelvis-frame history with an age per sample
  // (`ball_hist_pelvis`, 12 values).  Neither is ever inserted before `command`.
  if (term == "ball_pos") return 3;
  if (term == "ball_hist_pelvis") return kBallHistoryWidth;
  return -1;
}

int VelocityObservationWidth(const PolicyMetadata &metadata)
{
  const int joint_count = static_cast<int>(metadata.joint_names.size());
  if (joint_count <= 0) return -1;
  const int action_count = PolicyActionWidth(metadata);
  if (action_count <= 0) return -1;
  const std::vector<std::string> &names = metadata.observation_names;
  // The six standing terms, in the only order this adapter assembles.  A ball term is accepted as a
  // seventh term AFTER `command` and nowhere else: it is appended, and an export that trained it in
  // another position is not this adapter's contract.
  static const std::vector<std::string> kStandingOrder = {"base_ang_vel", "projected_gravity", "joint_pos",
                                                          "joint_vel",    "actions",           "command"};
  if (names.size() != kStandingOrder.size() && names.size() != kStandingOrder.size() + 1) return -1;
  if (!std::equal(kStandingOrder.begin(), kStandingOrder.end(), names.begin())) return -1;
  if (names.size() == kStandingOrder.size() + 1 && VelocityObservationBallTerm(metadata) == VelocityBallTerm::NONE) return -1;
  int width = 0;
  for (const std::string &term : names) {
    const int term_width =
        RecognizedTermSize(term, joint_count, metadata.command_names, metadata.motion_lookahead_steps, action_count);
    if (term_width <= 0) return -1;
    width += term_width;
  }
  return width;
}

VelocityBallTerm VelocityObservationBallTerm(const PolicyMetadata &metadata)
{
  const std::vector<std::string> &names = metadata.observation_names;
  if (names.empty()) return VelocityBallTerm::NONE;
  if (names.back() == "ball_pos") return VelocityBallTerm::POSITION;
  if (names.back() == "ball_hist_pelvis") return VelocityBallTerm::HISTORY;
  return VelocityBallTerm::NONE;
}

bool VelocityObservationDeclaresBall(const PolicyMetadata &metadata)
{
  return VelocityObservationBallTerm(metadata) == VelocityBallTerm::POSITION;
}

bool VelocityObservationDeclaresBallHistory(const PolicyMetadata &metadata)
{
  return VelocityObservationBallTerm(metadata) == VelocityBallTerm::HISTORY;
}

bool VelocityObservationDeclaresBallTerm(const PolicyMetadata &metadata)
{
  return VelocityObservationBallTerm(metadata) != VelocityBallTerm::NONE;
}

BallHistoryObservation AdapterObsContext::BallHistoryObs() const
{
  BallHistoryObservation observation;
  observation.values_valid = has_ball_history;
  if (!has_ball_history) return observation;
  for (int sample = 0; sample < kBallHistorySampleCount; ++sample) {
    const BallHistorySample &source = ball_history_samples[static_cast<size_t>(sample)];
    const Eigen::Index base = static_cast<Eigen::Index>(sample * kBallHistoryValuesPerSample);
    observation.values.segment<3>(base) = source.ball_center_pelvis;
    observation.values(base + 3) = std::min(source.age_s, kBallHistoryAgeClipS);
  }
  return observation;
}

bool ParsePolicyMetadata(const std::map<std::string, std::string> &metadata, PolicyMetadata *out, std::string *error,
                         MetadataCompatibilityProfile profile)
{
  auto fail = [error](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("policy metadata output is null");
  for (const char *key : kRequiredMetadataKeys) {
    if (metadata.find(key) == metadata.end()) return fail(std::string("policy metadata is missing required key '") + key + "'");
  }

  PolicyMetadata candidate;
  candidate.observation_contract_profile = profile;
  candidate.joint_names = ParseStrings(metadata.at("joint_names"));
  if (candidate.joint_names.empty()) return fail("metadata joint_names is empty");
  {
    std::vector<std::string> unique = candidate.joint_names;
    std::sort(unique.begin(), unique.end());
    if (std::adjacent_find(unique.begin(), unique.end()) != unique.end()) return fail("metadata joint_names contains duplicate entries");
  }
  const int n = static_cast<int>(candidate.joint_names.size());

  // Optional action order plus the action -> joint map the per-tick conversion reads.
  if (!ParseActionOrder(metadata, &candidate, error)) return false;
  const int action_count = PolicyActionWidth(candidate);

  auto parse_n = [&](const char *key, std::vector<double> *dst) -> bool {
    bool ok = false;
    *dst = ParseDoubles(metadata.at(key), &ok);
    if (!ok) return fail(std::string("metadata ") + key + " is not a list of numbers");
    if (static_cast<int>(dst->size()) != n) return fail(std::string("metadata ") + key + " has " + std::to_string(dst->size()) +
                                                           " values, expected " + std::to_string(n));
    if (!AllFinite(*dst)) return fail(std::string("metadata ") + key + " contains a non-finite value");
    return true;
  };
  if (!parse_n("default_joint_pos", &candidate.default_joint_pos) || !parse_n("joint_stiffness", &candidate.joint_stiffness) ||
      !parse_n("joint_damping", &candidate.joint_damping)) return false;
  if (!ParseActionScale(metadata, action_count, &candidate.action_scale, error)) return false;
  for (double value : candidate.joint_stiffness) if (value < 0.0) return fail("metadata joint_stiffness contains a negative value");
  for (double value : candidate.joint_damping) if (value < 0.0) return fail("metadata joint_damping contains a negative value");

  candidate.observation_names = ParseStrings(metadata.at("observation_names"));
  if (candidate.observation_names.empty()) return fail("metadata observation_names is empty");
  bool scale_ok = false;
  candidate.observation_terms_scale = ParseDoubles(metadata.at("observation_terms_scale"), &scale_ok);
  if (!scale_ok) return fail("metadata observation_terms_scale is not a scalar list (per-element scales are unsupported)");
  if (candidate.observation_terms_scale.size() != candidate.observation_names.size()) {
    return fail("metadata observation_terms_scale has " + std::to_string(candidate.observation_terms_scale.size()) + " values, expected " +
                std::to_string(candidate.observation_names.size()));
  }
  if (!AllFinite(candidate.observation_terms_scale)) return fail("metadata observation_terms_scale contains a non-finite value");

  candidate.command_names = ParseStrings(metadata.at("command_names"));
  if (candidate.command_names.empty()) return fail("metadata command_names is empty");
  // Optional preview offset of the `motion_lookahead` term.  Absent means the term is disabled,
  // which is every export written before the key existed; a declared value must be a
  // non-negative integer so a malformed offset can never silently resize the observation.
  {
    const auto declared = metadata.find("motion_lookahead_steps");
    if (declared != metadata.end()) {
      bool lookahead_ok = false;
      const std::vector<double> parsed = ParseDoubles(declared->second, &lookahead_ok);
      if (!lookahead_ok || parsed.size() != 1) {
        return fail("metadata motion_lookahead_steps must be one integer");
      }
      const double value = parsed.front();
      if (!std::isfinite(value) || value != std::floor(value) || value < 0.0 || value > kMaxMotionLookaheadSteps) {
        return fail("metadata motion_lookahead_steps must be an integer in [0, " +
                    std::to_string(kMaxMotionLookaheadSteps) + "]");
      }
      candidate.motion_lookahead_steps = static_cast<int>(value);
    }
  }
  // Optional IMU sensor provenance. The exporter writes all three together; a partial set
  // is an actionable load error rather than a silent "no provenance" fallback.
  {
    static const char *const kSensorKeys[] = {"observation_terms_sensor_name",
                                              "observation_terms_sensor_site",
                                              "observation_terms_sensor_body"};
    bool any_present = false;
    bool all_present = true;
    for (const char *key : kSensorKeys) {
      const bool present = metadata.find(key) != metadata.end();
      any_present = any_present || present;
      all_present = all_present && present;
    }
    if (any_present && !all_present) {
      return fail("metadata IMU sensor provenance requires observation_terms_sensor_name, "
                  "observation_terms_sensor_site and observation_terms_sensor_body together");
    }
    if (all_present) {
      const size_t term_count = candidate.observation_names.size();
      std::vector<std::string> *const targets[] = {&candidate.observation_terms_sensor_name,
                                                   &candidate.observation_terms_sensor_site,
                                                   &candidate.observation_terms_sensor_body};
      for (size_t i = 0; i < 3; ++i) {
        *targets[i] = ParseStringsPreservingEmpty(metadata.at(kSensorKeys[i]));
        if (targets[i]->size() != term_count) {
          return fail(std::string("metadata ") + kSensorKeys[i] + " has " +
                      std::to_string(targets[i]->size()) + " entries, expected " +
                      std::to_string(term_count) + " (one per observation term)");
        }
      }
    }
  }
  if (!ParseCurrentObservationContract(metadata, &candidate, profile, error)) return false;
  for (const auto &term : candidate.observation_names) candidate.term_sizes[term] = RecognizedTermSize(term, n, candidate.command_names, candidate.motion_lookahead_steps, action_count);

  *out = std::move(candidate);
  if (error) error->clear();
  return true;
}

bool BuildAdapterTarget(const PolicyMetadata &metadata, const Eigen::VectorXf &raw_action, double gain_multiplier,
                        AdapterTarget *target, std::string *error, const Eigen::VectorXd *hold_position)
{
  auto fail = [error](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (target == nullptr) return fail("adapter target output is null");
  const int n = static_cast<int>(metadata.joint_names.size());
  const int action_count = PolicyActionWidth(metadata);
  if (static_cast<int>(metadata.action_scale.size()) != action_count) {
    return fail("metadata action_scale has " + std::to_string(metadata.action_scale.size()) +
                " values, expected " + std::to_string(action_count) + " (one per action)");
  }
  if (raw_action.size() != action_count) return fail("raw action has " + std::to_string(raw_action.size()) + " values, expected " + std::to_string(action_count));
  if (!raw_action.allFinite()) return fail("raw action contains a non-finite value");
  if (!std::isfinite(gain_multiplier) || gain_multiplier <= 0.0) return fail("gain multiplier is not a positive finite number");

  // Action -> joint.  Without a declared action order action i moves joint i, which is the 102- and
  // 105-wide mapping.  With one, the NAME decides: the 112-wide tennis layout drives 29 of the 31
  // joints and leaves the head to the operator's hold target.  The map is built once by
  // ParsePolicyMetadata, because this conversion runs on every control cycle and resolving 29 names
  // against 31 by string comparison on every call cost ~899 comparisons; the single linear re-check
  // below keeps a hand-built metadata from reaching the mapping unchecked - one silently wrong index
  // would command the wrong joint.
  std::vector<int> built_joint_of_action;
  const std::vector<int> *joint_of_action = &metadata.action_joint_indices;
  if (joint_of_action->size() != static_cast<std::size_t>(action_count)) {
    // Not parsed here (a hand-built metadata): resolve the names once, and use the result.
    const bool named_order = !metadata.action_joint_names.empty();
    built_joint_of_action.assign(static_cast<std::size_t>(action_count), -1);
    for (int i = 0; i < action_count; ++i) {
      built_joint_of_action[static_cast<std::size_t>(i)] = i;
      if (!named_order) continue;
      const std::string &name = metadata.action_joint_names[static_cast<std::size_t>(i)];
      const auto         it   = std::find(metadata.joint_names.begin(), metadata.joint_names.end(), name);
      if (it == metadata.joint_names.end()) {
        return fail("metadata action_joint_names names '" + name + "', which is not in joint_names");
      }
      built_joint_of_action[static_cast<std::size_t>(i)] = static_cast<int>(it - metadata.joint_names.begin());
    }
    joint_of_action = &built_joint_of_action;
  }
  std::vector<bool> commanded(static_cast<size_t>(n), false);
  for (int i = 0; i < action_count; ++i) {
    const int joint = (*joint_of_action)[static_cast<std::size_t>(i)];
    if (joint < 0 || joint >= n) {
      return fail("metadata action_joint_indices has " + std::to_string(joint) + " at action " +
                  std::to_string(i) + ", which is not a joint index");
    }
    if (commanded[static_cast<size_t>(joint)]) {
      return fail("metadata action_joint_names names '" + metadata.joint_names[static_cast<size_t>(joint)] +
                  "' twice; one joint takes one action");
    }
    commanded[static_cast<size_t>(joint)] = true;
  }

  // Every joint needs a position on every tick.  The joints the export does not command are held,
  // never guessed: the position is the operator's hold target and the gains are that joint's own
  // exported kp/kd, exactly as the JOINT_DEFAULT hold uses them.
  const bool hold_required = std::find(commanded.begin(), commanded.end(), false) != commanded.end();
  if (hold_required && (hold_position == nullptr || hold_position->size() != n)) {
    return fail("policy commands " + std::to_string(action_count) + " of " + std::to_string(n) +
                " joints; the rest are held at the operator hold target and no hold target is "
                "configured for them (set joint_default.pose_source: config with a pose entry per joint)");
  }
  if (hold_required && !hold_position->allFinite()) return fail("hold target contains a non-finite value");

  target->position = Eigen::VectorXd(n);
  target->stiffness = Eigen::VectorXd(n);
  target->damping = Eigen::VectorXd(n);
  for (int j = 0; j < n; ++j) {
    const size_t joint = static_cast<size_t>(j);
    target->stiffness(j) = metadata.joint_stiffness[joint] * gain_multiplier;
    target->damping(j) = metadata.joint_damping[joint] * gain_multiplier;
    target->position(j) = commanded[joint] ? metadata.default_joint_pos[joint] : (*hold_position)(j);
  }
  for (int i = 0; i < action_count; ++i) {
    const size_t joint = static_cast<size_t>((*joint_of_action)[static_cast<size_t>(i)]);
    target->position(static_cast<Eigen::Index>(joint)) =
        metadata.default_joint_pos[joint] + static_cast<double>(raw_action(i)) * metadata.action_scale[static_cast<size_t>(i)];
  }
  if (error) error->clear();
  return true;
}
