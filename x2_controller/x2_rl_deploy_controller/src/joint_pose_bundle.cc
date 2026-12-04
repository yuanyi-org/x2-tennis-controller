// The joint-pose bundle closure.
//
// The loader consumes one descriptor plus the bytes it declares.  It hashes exactly the bytes it
// reads, refuses any path that escapes the bundle directory or aliases another asset, and rebuilds
// the Euler grid from `(max_level, steps)` instead of trusting a declared ladder.
//
// The SHA-256 implementation, the canonical-path containment rule and the bounded file reader are
// copies of the file-local helpers in `diffusion_bundle.cc`, which is frozen for this lane: they
// are small, self-contained and must produce the identical digest and the identical refusal.

#include "x2_rl_deploy_controller/joint_pose_bundle.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "x2_rl_deploy_controller/detail/yaml_fields.h"
#include "x2_rl_deploy_controller/ort_session_options.h"

namespace x2::joint_pose
{
namespace
{
using x2::detail::Fail;
using x2::detail::FloatSequence;
using x2::detail::IsSha256Hex;
using x2::detail::StrictMap;
using x2::detail::StringField;

constexpr std::size_t kDescriptorBoundBytes = 16u * 1024u * 1024u;
constexpr std::size_t kStatsBoundBytes = 16u * 1024u * 1024u;
constexpr std::size_t kTrackerBoundBytes = 1024u * 1024u * 1024u;
constexpr std::size_t kDenoiserBoundBytes = 1024u * 1024u * 1024u;
constexpr std::size_t kRecordedReferenceBoundBytes = 128u * 1024u * 1024u;

std::string Lowercase(std::string value)
{
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

/// SHA-256 over the exact bytes the loader consumes.  Copy of the `diffusion_bundle.cc` helper,
/// which is file-local and frozen; the closure must not depend on the policy loader.
class Sha256
{
 public:
  void Update(const std::uint8_t *data, std::size_t length)
  {
    bits_ += static_cast<std::uint64_t>(length) * 8U;
    while (length != 0) {
      const std::size_t n = std::min(length, block_.size() - used_);
      std::copy(data, data + n, block_.begin() + static_cast<std::ptrdiff_t>(used_));
      used_ += n;
      data += n;
      length -= n;
      if (used_ == block_.size()) {
        Transform(block_.data());
        used_ = 0;
      }
    }
  }

  std::string FinalHex()
  {
    const std::uint64_t bits = bits_;
    const std::uint8_t one = 0x80;
    const std::uint8_t zero = 0;
    Update(&one, 1);
    while (used_ != 56) Update(&zero, 1);
    std::uint8_t length[8];
    for (int i = 0; i < 8; ++i) length[i] = static_cast<std::uint8_t>(bits >> (56 - 8 * i));
    Update(length, sizeof(length));
    std::ostringstream out;
    for (const std::uint32_t word : state_) {
      for (int shift = 24; shift >= 0; shift -= 8) {
        out << std::hex << std::setw(2) << std::setfill('0') << ((word >> shift) & 0xffU);
      }
    }
    return out.str();
  }

 private:
  static std::uint32_t RotateRight(std::uint32_t value, int count)
  {
    return (value >> count) | (value << (32 - count));
  }

  void Transform(const std::uint8_t *p)
  {
    static constexpr std::uint32_t k[64] = {
      0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
      0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
      0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
      0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
      0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
      0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
      0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
      0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U};
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<std::uint32_t>(p[4 * i]) << 24) |
             (static_cast<std::uint32_t>(p[4 * i + 1]) << 16) |
             (static_cast<std::uint32_t>(p[4 * i + 2]) << 8) |
             static_cast<std::uint32_t>(p[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = RotateRight(w[i - 15], 7) ^ RotateRight(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = RotateRight(w[i - 2], 17) ^ RotateRight(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    std::uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t s1 = RotateRight(e, 6) ^ RotateRight(e, 11) ^ RotateRight(e, 25);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t t1 = h + s1 + ch + k[i] + w[i];
      const std::uint32_t s0 = RotateRight(a, 2) ^ RotateRight(a, 13) ^ RotateRight(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = s0 + maj;
      h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
  }

  std::array<std::uint32_t, 8> state_{{0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
                                        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U}};
  std::array<std::uint8_t, 64> block_{};
  std::size_t used_{0};
  std::uint64_t bits_{0};
};

std::string Sha256Hex(const std::vector<unsigned char> &bytes)
{
  Sha256 sha;
  if (!bytes.empty()) sha.Update(bytes.data(), bytes.size());
  return sha.FinalHex();
}

// ---------------------------------------------------------------------------
// Strict field readers (the two the shared header does not carry)
// ---------------------------------------------------------------------------

bool ScalarField(const YAML::Node &node, const std::string &where, double *value, std::string *error)
{
  if (!node || !node.IsScalar()) return Fail(error, where + " must be numeric");
  double number = 0.0;
  try {
    number = node.as<double>();
  } catch (const YAML::Exception &) {
    return Fail(error, where + " must be numeric");
  }
  if (!std::isfinite(number)) return Fail(error, where + " must be finite");
  *value = number;
  return true;
}

bool IntegerField(const YAML::Node &node, const std::string &where, int *value, std::string *error)
{
  double number = 0.0;
  if (!ScalarField(node, where, &number, error)) return false;
  if (number != std::floor(number) || number < std::numeric_limits<int>::min() ||
      number > std::numeric_limits<int>::max()) {
    return Fail(error, where + " must be an integer");
  }
  *value = static_cast<int>(number);
  return true;
}

bool FiniteFloatSequence(const YAML::Node &node, const std::string &where, std::size_t count,
                         std::array<float, kChannels> *out, std::string *error)
{
  std::vector<float> values;
  if (!FloatSequence(node, where, count, &values, error)) return false;
  std::copy(values.begin(), values.end(), out->begin());
  return true;
}

// ---------------------------------------------------------------------------
// Path containment and byte loading
// ---------------------------------------------------------------------------

bool ContainedIn(const std::filesystem::path &base, const std::filesystem::path &candidate)
{
  const std::string base_text = base.generic_string();
  const std::string candidate_text = candidate.generic_string();
  if (candidate_text == base_text) return true;
  if (candidate_text.size() <= base_text.size()) return false;
  if (candidate_text.compare(0, base_text.size(), base_text) != 0) return false;
  return base_text.back() == '/' || candidate_text[base_text.size()] == '/';
}

bool NormalizeAssetPath(const std::string &declared, const std::filesystem::path &base,
                        const std::filesystem::path &descriptor, const std::string &where,
                        std::filesystem::path *resolved, std::string *error)
{
  const std::filesystem::path relative(declared);
  if (relative.is_absolute()) return Fail(error, where + " must be bundle-relative, got an absolute path");
  for (const auto &part : relative) {
    if (part == "..") return Fail(error, where + " escapes the bundle directory");
  }
  std::error_code ec;
  const std::filesystem::path candidate = std::filesystem::weakly_canonical(base / relative, ec);
  if (ec) return Fail(error, where + " cannot be resolved");
  if (!ContainedIn(base, candidate)) return Fail(error, where + " escapes the bundle directory");
  if (candidate == descriptor) return Fail(error, where + " aliases the bundle descriptor");
  *resolved = candidate;
  return true;
}

bool ReadBoundedFile(const std::filesystem::path &path, std::size_t bound, std::vector<unsigned char> *bytes,
                     std::string *error)
{
  std::error_code ec;
  if (!std::filesystem::exists(path, ec) || ec) return Fail(error, "bundle file is missing: " + path.string());
  if (!std::filesystem::is_regular_file(path, ec) || ec) {
    return Fail(error, "bundle entry is not a regular file: " + path.string());
  }
  const std::uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec) return Fail(error, "cannot size bundle file: " + path.string());
  if (size == 0) return Fail(error, "bundle file is empty: " + path.string());
  if (size > bound) return Fail(error, "bundle file exceeds its bounded loader size: " + path.string());
  std::ifstream stream(path, std::ios::binary);
  if (!stream) return Fail(error, "cannot read bundle file: " + path.string());
  bytes->resize(static_cast<std::size_t>(size));
  stream.read(reinterpret_cast<char *>(bytes->data()), static_cast<std::streamsize>(size));
  if (!stream) return Fail(error, "cannot read bundle file: " + path.string());
  return true;
}

// ---------------------------------------------------------------------------
// Descriptor sections
// ---------------------------------------------------------------------------

bool ParseTask(const YAML::Node &node, JointPoseTaskIdentity *task, std::string *error)
{
  if (!StrictMap(node,
                 {"denoiser_identity", "tracker_identity", "dataset_identity", "source_revision_x2",
                  "source_revision_mjlab", "mode"},
                 "task", error)) {
    return false;
  }
  if (!StringField(node["denoiser_identity"], "task.denoiser_identity", &task->denoiser_identity, error) ||
      !StringField(node["tracker_identity"], "task.tracker_identity", &task->tracker_identity, error) ||
      !StringField(node["dataset_identity"], "task.dataset_identity", &task->dataset_identity, error) ||
      !StringField(node["source_revision_x2"], "task.source_revision_x2", &task->source_revision_x2, error) ||
      !StringField(node["source_revision_mjlab"], "task.source_revision_mjlab",
                   &task->source_revision_mjlab, error) ||
      !StringField(node["mode"], "task.mode", &task->mode, error)) {
    return false;
  }
  if (task->mode != kJointPoseGeneratedMode && task->mode != kJointPoseRecordedMode) {
    return Fail(error, "unsupported task.mode '" + task->mode + "': expected '" +
                           std::string(kJointPoseGeneratedMode) + "' or '" +
                           std::string(kJointPoseRecordedMode) + "'");
  }
  return true;
}

bool ParseDimensions(const YAML::Node &node, JointPoseBundleContract *contract, std::string *error)
{
  if (!StrictMap(node,
                 {"channels", "window", "past", "lookahead_steps", "joint", "action", "observation",
                  "control_period_seconds"},
                 "dimensions", error)) {
    return false;
  }
  const int frozen[7] = {kChannels, kWindowRows, kPastSteps, kLookaheadSteps, kJointCount, kActionDim,
                         kObservationDim};
  static const char *const keys[7] = {"channels", "window", "past", "lookahead_steps", "joint", "action",
                                      "observation"};
  for (int i = 0; i < 7; ++i) {
    int value = 0;
    if (!IntegerField(node[keys[i]], std::string("dimensions.") + keys[i], &value, error)) return false;
    if (value != frozen[i]) {
      return Fail(error, std::string("dimensions.") + keys[i] + " must be " + std::to_string(frozen[i]) +
                             " (frozen dimension), got " + std::to_string(value));
    }
  }
  double period = 0.0;
  if (!ScalarField(node["control_period_seconds"], "dimensions.control_period_seconds", &period, error)) {
    return false;
  }
  if (period != kControlPeriodSeconds) {
    return Fail(error, "dimensions.control_period_seconds must be 0.02 (50 Hz)");
  }
  contract->channels = kChannels;
  contract->window_rows = kWindowRows;
  contract->past_steps = kPastSteps;
  contract->lookahead_steps = kLookaheadSteps;
  contract->joint_count = kJointCount;
  contract->action_dim = kActionDim;
  contract->observation_dim = kObservationDim;
  contract->control_period_seconds = kControlPeriodSeconds;
  return true;
}

/// The channel layout is a frozen convention, not a tunable: the encoder, the decoder and the
/// trained graph all assume these three blocks, so a descriptor may only restate them.
bool ParseChannelLayout(const YAML::Node &node, JointPoseBundleContract *contract, std::string *error)
{
  if (!StrictMap(node, {"root_rot6d", "joint_positions", "joint_velocities"}, "channel_layout", error)) {
    return false;
  }
  const std::array<std::array<int, 2>, 3> frozen = {{{kRootRotationOffset, kJointPositionOffset},
                                                     {kJointPositionOffset, kJointVelocityOffset},
                                                     {kJointVelocityOffset, kChannels}}};
  static const char *const keys[3] = {"root_rot6d", "joint_positions", "joint_velocities"};
  for (int block = 0; block < 3; ++block) {
    const std::string where = std::string("channel_layout.") + keys[block];
    const YAML::Node entry = node[keys[block]];
    if (!entry || !entry.IsSequence() || entry.size() != 2) {
      return Fail(error, where + " must be a two-entry [begin, end] pair");
    }
    int begin = 0;
    int end = 0;
    if (!IntegerField(entry[0], where + "[0]", &begin, error) ||
        !IntegerField(entry[1], where + "[1]", &end, error)) {
      return false;
    }
    if (begin != frozen[static_cast<std::size_t>(block)][0] ||
        end != frozen[static_cast<std::size_t>(block)][1]) {
      return Fail(error, where + " must be [" + std::to_string(frozen[static_cast<std::size_t>(block)][0]) +
                             ", " + std::to_string(frozen[static_cast<std::size_t>(block)][1]) +
                             "] (frozen layout), got [" + std::to_string(begin) + ", " +
                             std::to_string(end) + "]");
    }
    contract->channel_layout[static_cast<std::size_t>(block)] = {begin, end};
  }
  return true;
}

/// The sampler must be the frozen `euler_x0` rule with the frozen step count, and the declared
/// ladder must EQUAL `BuildFlowGrid(max_level, steps)`: the grid is a function of the pair, so a
/// merely plausible ladder is refused.
bool ParseSampler(const YAML::Node &node, JointPoseBundleContract *contract, std::string *error)
{
  if (!StrictMap(node, {"method", "max_level", "steps", "levels"}, "sampler", error)) return false;
  std::string method;
  if (!StringField(node["method"], "sampler.method", &method, error)) return false;
  if (method != x2::d5::SamplerMethodName(x2::d5::SamplerMethod::EULER_X0)) {
    return Fail(error, "sampler.method must be '" +
                           std::string(x2::d5::SamplerMethodName(x2::d5::SamplerMethod::EULER_X0)) + "', got '" +
                           method + "'");
  }
  int max_level = 0;
  int steps = 0;
  if (!IntegerField(node["max_level"], "sampler.max_level", &max_level, error)) return false;
  if (!IntegerField(node["steps"], "sampler.steps", &steps, error)) return false;
  if (steps != kEulerSteps) {
    return Fail(error, "sampler.steps must be " + std::to_string(kEulerSteps) +
                           " (frozen step count), got " + std::to_string(steps));
  }
  x2::d5::FlowGrid derived;
  if (!x2::d5::BuildFlowGrid(max_level, steps, &derived, error)) return false;
  const YAML::Node levels = node["levels"];
  if (!levels || !levels.IsSequence() || static_cast<int>(levels.size()) != steps + 1) {
    return Fail(error, "sampler.levels must have exactly " + std::to_string(steps + 1) + " entries");
  }
  for (int i = 0; i <= steps; ++i) {
    int level = 0;
    if (!IntegerField(levels[i], "sampler.levels[" + std::to_string(i) + "]", &level, error)) return false;
    if (level != derived.levels[static_cast<std::size_t>(i)]) {
      return Fail(error, "sampler.levels does not equal the grid derived from max_level " +
                             std::to_string(max_level) + " and steps " + std::to_string(steps) +
                             " at index " + std::to_string(i) + ": declared " + std::to_string(level) +
                             ", derived " + std::to_string(derived.levels[static_cast<std::size_t>(i)]));
    }
  }
  contract->sampler_method = x2::d5::SamplerMethod::EULER_X0;
  contract->flow_grid = derived;
  return true;
}

/// One generation must still leave one installed row at `t + lookahead_steps`, so the period is
/// bounded by the generated span.
bool ParseRegeneration(const YAML::Node &node, JointPoseBundleContract *contract, std::string *error)
{
  if (!StrictMap(node, {"period_ticks"}, "regeneration", error)) return false;
  int period = 0;
  if (!IntegerField(node["period_ticks"], "regeneration.period_ticks", &period, error)) return false;
  if (period < 1) return Fail(error, "regeneration.period_ticks must be at least 1");
  if (period > kMaxRegenerationTicks) {
    return Fail(error, "regeneration.period_ticks must be at most " + std::to_string(kMaxRegenerationTicks) +
                           " (the generated span minus the " + std::to_string(kLookaheadSteps) +
                           "-tick lookahead), got " + std::to_string(period));
  }
  contract->period_ticks = period;
  return true;
}

bool ParsePathAndSha(const YAML::Node &node, const std::string &where, JointPoseAssetRef *ref,
                     std::string *error)
{
  if (!StrictMap(node, {"path", "sha256"}, where, error)) return false;
  if (!StringField(node["path"], where + ".path", &ref->canonical_path, error)) return false;
  const std::filesystem::path relative(ref->canonical_path);
  if (relative.is_absolute()) {
    return Fail(error, where + ".path must be bundle-relative, got an absolute path");
  }
  for (const auto &part : relative) {
    if (part == "..") return Fail(error, where + ".path escapes the bundle directory");
  }
  std::string hash;
  if (!StringField(node["sha256"], where + ".sha256", &hash, error)) return false;
  hash = Lowercase(hash);
  if (!IsSha256Hex(hash)) return Fail(error, where + ".sha256 must be a 64-character hex digest");
  ref->sha256 = hash;
  return true;
}

bool ParseAssets(const YAML::Node &node, JointPoseBundleContract *contract, std::string *error)
{
  if (!node || !node.IsMap()) return Fail(error, "assets must be an object");
  std::set<std::string> allowed = {"denoiser_onnx", "reference_stats_json", "tracker_onnx"};
  if (node["recorded_reference_json"]) allowed.insert("recorded_reference_json");
  if (!StrictMap(node, allowed, "assets", error)) return false;
  if (!ParsePathAndSha(node["denoiser_onnx"], "assets.denoiser_onnx", &contract->denoiser_onnx, error) ||
      !ParsePathAndSha(node["reference_stats_json"], "assets.reference_stats_json",
                       &contract->reference_stats_json, error) ||
      !ParsePathAndSha(node["tracker_onnx"], "assets.tracker_onnx", &contract->tracker_onnx, error)) {
    return false;
  }
  // Two assets that name one file would let one declaration vouch for another's bytes, so the
  // declared paths must be distinct before any bytes are read.
  std::set<std::string> paths = {contract->denoiser_onnx.canonical_path,
                                 contract->reference_stats_json.canonical_path,
                                 contract->tracker_onnx.canonical_path};
  if (paths.size() != 3) return Fail(error, "assets declares one file under two names");
  contract->has_recorded_reference = static_cast<bool>(node["recorded_reference_json"]);
  if (contract->has_recorded_reference) {
    if (!ParsePathAndSha(node["recorded_reference_json"], "assets.recorded_reference_json",
                         &contract->recorded_reference_json, error)) {
      return false;
    }
    if (!paths.insert(contract->recorded_reference_json.canonical_path).second) {
      return Fail(error, "assets declares one file under two names");
    }
  }
  return true;
}

bool ParseDefaults(const YAML::Node &node, JointPoseBundleContract *contract, std::string *error)
{
  if (!StrictMap(node,
                 {"max_source_age_seconds", "history_gap_ticks", "exhaustion_fallback_ticks",
                  "yaw_jump_warn_deg"},
                 "defaults", error)) {
    return false;
  }
  double age = 0.0;
  double warn = 0.0;
  int gap = 0;
  int fallback = 0;
  if (!ScalarField(node["max_source_age_seconds"], "defaults.max_source_age_seconds", &age, error) ||
      !IntegerField(node["history_gap_ticks"], "defaults.history_gap_ticks", &gap, error) ||
      !IntegerField(node["exhaustion_fallback_ticks"], "defaults.exhaustion_fallback_ticks", &fallback, error) ||
      !ScalarField(node["yaw_jump_warn_deg"], "defaults.yaw_jump_warn_deg", &warn, error)) {
    return false;
  }
  if (!(age > 0.0)) return Fail(error, "defaults.max_source_age_seconds must be positive");
  if (gap < 0) return Fail(error, "defaults.history_gap_ticks must be non-negative");
  if (fallback < 0) return Fail(error, "defaults.exhaustion_fallback_ticks must be non-negative");
  if (!(warn > 0.0)) return Fail(error, "defaults.yaw_jump_warn_deg must be positive");
  contract->max_source_age_seconds = age;
  contract->history_gap_ticks = gap;
  contract->exhaustion_fallback_ticks = fallback;
  contract->yaw_jump_warn_deg = warn;
  return true;
}

/// `reference_stats_json` carries exactly the 68 channel means and the 68 channel standard
/// deviations.  The std is a divisor in three places, so a non-positive value is refused here
/// rather than at the first division.
bool ParseReferenceStats(const std::string &text, JointPoseStats *stats, std::string *error)
{
  YAML::Node root;
  try {
    root = YAML::Load(text);
  } catch (const YAML::Exception &e) {
    return Fail(error, "cannot parse reference statistics: " + std::string(e.what()));
  }
  if (!StrictMap(root, {"mean", "std"}, "reference_stats", error)) return false;
  JointPoseStats parsed;
  if (!FiniteFloatSequence(root["mean"], "reference_stats.mean", kChannels, &parsed.mean, error) ||
      !FiniteFloatSequence(root["std"], "reference_stats.std", kChannels, &parsed.std, error)) {
    return false;
  }
  for (int channel = 0; channel < kChannels; ++channel) {
    if (!(parsed.std[static_cast<std::size_t>(channel)] > 0.0F)) {
      return Fail(error, "reference_stats.std channel " + std::to_string(channel) +
                             " must be positive and finite");
    }
  }
  parsed.valid = true;
  *stats = parsed;
  return true;
}

/// Read the tracker graph's own `motion_lookahead_steps` declaration.
///
/// The tracker's observation width is `2 * joint_count` wide only when this key is positive, so
/// the bandwidth the descriptor plans for and the graph's trained layout must agree before the
/// bundle can load.  This is the one load-time ONNX Runtime use in the closure: reading ONNX
/// metadata needs a session, and a descriptor declaration is not evidence about the bytes.
bool CheckTrackerLookahead(const std::vector<unsigned char> &bytes, int declared_steps, std::string *error)
{
  if (bytes.empty()) return Fail(error, "tracker ONNX bytes are empty");
  try {
    OrtSessionOptionsConfig config;
    config.execution_provider = OrtExecutionProviderConfig{};
    Ort::SessionOptions options;
    if (!CreateOrtSessionOptions(config, &options, error)) return false;
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "x2_joint_pose_bundle");
    Ort::Session session(env, bytes.data(), bytes.size(), options);
    Ort::AllocatorWithDefaultOptions allocator;
    const auto value = session.GetModelMetadata().LookupCustomMetadataMapAllocated("motion_lookahead_steps",
                                                                                   allocator);
    if (!value) {
      return Fail(error, "the tracker ONNX does not declare motion_lookahead_steps, so its "
                         "motion_lookahead term width is unknown");
    }
    const std::string text(value.get());
    std::size_t consumed = 0;
    long long parsed = 0;
    try {
      parsed = std::stoll(text, &consumed);
    } catch (const std::exception &) {
      return Fail(error, "the tracker ONNX motion_lookahead_steps value '" + text + "' is not an integer");
    }
    if (consumed != text.size()) {
      return Fail(error, "the tracker ONNX motion_lookahead_steps value '" + text + "' is not an integer");
    }
    if (parsed != static_cast<long long>(declared_steps)) {
      return Fail(error, "the tracker ONNX declares motion_lookahead_steps " + std::to_string(parsed) +
                             " but the descriptor declares " + std::to_string(declared_steps));
    }
  } catch (const Ort::Exception &exception) {
    return Fail(error, std::string("tracker ONNX metadata could not be read: ") + exception.what());
  }
  return true;
}
}  // namespace

bool ParseJointPoseBundleContract(const std::string &json_bytes, JointPoseBundleContract *contract,
                                  std::string *error)
{
  if (contract == nullptr) return Fail(error, "joint-pose bundle contract output is null");
  *contract = JointPoseBundleContract{};
  if (error) error->clear();
  if (json_bytes.empty()) return Fail(error, "joint-pose bundle descriptor is empty");

  YAML::Node root;
  try {
    root = YAML::Load(json_bytes);
  } catch (const YAML::Exception &e) {
    return Fail(error, "cannot parse joint-pose bundle descriptor: " + std::string(e.what()));
  }
  if (!StrictMap(root,
                 {"family", "schema_version", "task", "dimensions", "channel_layout", "sampler",
                  "regeneration", "assets", "defaults"},
                 "joint-pose bundle descriptor", error)) {
    return false;
  }
  if (!StringField(root["family"], "family", &contract->family, error)) return false;
  if (contract->family != kJointPoseBundleFamily) {
    return Fail(error, "unsupported bundle family '" + contract->family + "'");
  }
  int schema_version = 0;
  if (!IntegerField(root["schema_version"], "schema_version", &schema_version, error)) return false;
  if (schema_version != kJointPoseBundleSchemaVersion) {
    return Fail(error, "unsupported joint-pose bundle schema_version " + std::to_string(schema_version));
  }
  contract->schema_version = schema_version;

  if (!ParseTask(root["task"], &contract->task, error)) return false;
  if (!ParseDimensions(root["dimensions"], contract, error)) return false;
  if (!ParseChannelLayout(root["channel_layout"], contract, error)) return false;
  if (!ParseSampler(root["sampler"], contract, error)) return false;
  if (!ParseRegeneration(root["regeneration"], contract, error)) return false;
  if (!ParseAssets(root["assets"], contract, error)) return false;
  if (!ParseDefaults(root["defaults"], contract, error)) return false;

  contract->valid = true;
  return true;
}

bool LoadJointPoseBundleClosure(const std::string &descriptor_path, const std::string &bundle_directory,
                                JointPoseBundlePayload *payload, std::string *error)
{
  if (payload == nullptr) return Fail(error, "joint-pose bundle payload output is null");
  *payload = JointPoseBundlePayload{};
  if (error) error->clear();
  if (bundle_directory.empty()) return Fail(error, "bundle directory is empty");
  if (descriptor_path.empty()) return Fail(error, "bundle descriptor path is empty");

  std::error_code ec;
  const std::filesystem::path base = std::filesystem::weakly_canonical(std::filesystem::path(bundle_directory), ec);
  if (ec) return Fail(error, "cannot resolve the bundle directory");
  const std::filesystem::path descriptor = std::filesystem::weakly_canonical(std::filesystem::path(descriptor_path), ec);
  if (ec) return Fail(error, "cannot resolve the bundle descriptor path");
  if (!ContainedIn(base, descriptor)) return Fail(error, "bundle descriptor path escapes the bundle directory");

  if (!ReadBoundedFile(descriptor, kDescriptorBoundBytes, &payload->descriptor_bytes, error)) return false;
  payload->descriptor_sha256 = Sha256Hex(payload->descriptor_bytes);
  const std::string descriptor_text(payload->descriptor_bytes.begin(), payload->descriptor_bytes.end());
  if (!ParseJointPoseBundleContract(descriptor_text, &payload->contract, error)) return false;

  const JointPoseBundleContract &contract = payload->contract;

  std::map<std::string, std::string> claimed;  // canonical path -> asset key
  const auto load_asset = [&](const char *key, const JointPoseAssetRef &ref, std::size_t bound,
                              const char *role, std::vector<unsigned char> *bytes, std::string *sha) -> bool {
    const std::string where = std::string("assets.") + key;
    std::filesystem::path resolved;
    if (!NormalizeAssetPath(ref.canonical_path, base, descriptor, where, &resolved, error)) return false;
    const std::string canonical = resolved.generic_string();
    const auto existing = claimed.find(canonical);
    if (existing != claimed.end()) {
      return Fail(error, where + " duplicates " + existing->second + " (one path may declare one asset)");
    }
    claimed.emplace(canonical, where);
    if (!ReadBoundedFile(resolved, bound, bytes, error)) return false;
    const std::string actual = Sha256Hex(*bytes);
    if (actual != ref.sha256) {
      return Fail(error, where + " declared sha256 does not match the bytes actually loaded (" + role + ")");
    }
    *sha = actual;
    return true;
  };

  if (!load_asset("denoiser_onnx", contract.denoiser_onnx, kDenoiserBoundBytes, "denoiser",
                  &payload->denoiser_bytes, &payload->denoiser_sha256) ||
      !load_asset("reference_stats_json", contract.reference_stats_json, kStatsBoundBytes, "reference statistics",
                  &payload->stats_bytes, &payload->stats_sha256) ||
      !load_asset("tracker_onnx", contract.tracker_onnx, kTrackerBoundBytes, "tracker",
                  &payload->tracker_bytes, &payload->tracker_sha256)) {
    return false;
  }
  if (contract.has_recorded_reference) {
    if (!load_asset("recorded_reference_json", contract.recorded_reference_json, kRecordedReferenceBoundBytes,
                    "recorded reference", &payload->recorded_reference_bytes,
                    &payload->recorded_reference_sha256)) {
      return false;
    }
    payload->has_recorded_reference = true;
  }

  if (!ParseReferenceStats(std::string(payload->stats_bytes.begin(), payload->stats_bytes.end()), &payload->stats,
                           error)) {
    return false;
  }
  if (!CheckTrackerLookahead(payload->tracker_bytes, contract.lookahead_steps, error)) return false;

  payload->closure_verified = true;
  return true;
}

}  // namespace x2::joint_pose
