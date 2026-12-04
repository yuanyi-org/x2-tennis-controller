#include "x2_rl_deploy_controller/diffusion_bundle.h"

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
#include <vector>

#include "x2_rl_deploy_controller/detail/yaml_fields.h"

// Strict simulation-only diffusion bundle closure.
//
// ParseDiffusionBundleContract validates the descriptor alone: family and schema version (a
// schema-1 DDIM family or a schema-2 flow family), simulation_only, immutable task identity, the
// frozen dimensions, the 31-joint action contract, finite/positive statistics, the frozen
// 1001-level schedule (schema 1) or the derived Euler grid (schema 2), and the reference
// warning/age/skew defaults.  LoadDiffusionBundleClosure then reads the declared bytes from
// one directory, rejects path escape and duplicate names, hashes exactly the bytes consumed,
// cross-checks the reused VAE contract/motion/descriptor identity and returns the verified
// closure.  No ONNX session is created here: the numerics lane opens the graphs from these
// exact bytes.  There is no compatibility matrix and no hash allowlist.

namespace x2::d5 {
namespace {

using x2::detail::Fail;
using x2::detail::FloatSequence;
using x2::detail::IsSha256Hex;
using x2::detail::StrictMap;
using x2::detail::StringField;
using x2::detail::StringSequence;

constexpr int kBundleSchemaVersion = 1;
constexpr int kFlowSchemaVersion = 2;
constexpr char kBundleFamily[] = "diffusion_tracking";
constexpr char kFlowFamily[] = "flow_tracking";
constexpr char kFlowSamplerMethod[] = "euler_x0";
constexpr char kCpuOrtBackend[] = "cpu_ort";
constexpr char kUnguidedTaskMode[] = "unguided_continuation";
constexpr double kFrozenStdFloor = 1.0e-6;

constexpr std::size_t kStatsBoundBytes = 16u * 1024u * 1024u;
constexpr std::size_t kDescriptorBoundBytes = 16u * 1024u * 1024u;
constexpr std::size_t kOnnxBoundBytes = 1024u * 1024u * 1024u;
constexpr std::size_t kMotionBoundBytes = 128u * 1024u * 1024u;
// A full world-state reference table is a compact JSON array; the statistics bound is a
// generous, bounded ceiling for it.
constexpr std::size_t kGuidanceReferenceBoundBytes = kStatsBoundBytes;

std::string Lowercase(std::string value)
{
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

/// SHA-256 over the exact bytes the loader consumes.  Self-contained on purpose: the existing
/// hash implementations are file-local and the closure must not depend on the policy loader.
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
// Strict YAML/JSON field readers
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

bool BoolField(const YAML::Node &node, const std::string &where, bool *value, std::string *error)
{
  if (!node || !node.IsScalar()) return Fail(error, where + " must be boolean");
  try {
    *value = node.as<bool>();
  } catch (const YAML::Exception &) {
    return Fail(error, where + " must be boolean");
  }
  return true;
}

/// Source statistics keep their full double precision: the P0 headers store means/standard
/// deviations as `std::vector<double>`, and the runtime applies the 1e-6 floor in double before any
/// graph token is cast to float32.
bool DoubleSequence(const YAML::Node &node, const std::string &where, std::size_t count,
                    std::vector<double> *out, std::string *error)
{
  if (!node || !node.IsSequence() || node.size() != count) {
    return Fail(error, where + " must have exactly " + std::to_string(count) + " entries");
  }
  out->clear();
  out->reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    double number = 0.0;
    if (!ScalarField(node[i], where + "[" + std::to_string(i) + "]", &number, error)) return false;
    out->push_back(number);
  }
  return true;
}

bool SameDoubles(const std::vector<double> &left, const std::vector<double> &right)
{
  return left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin());
}

bool SameFloats(const std::vector<float> &left, const std::vector<float> &right)
{
  return left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin());
}

// ---------------------------------------------------------------------------
// Descriptor sections
// ---------------------------------------------------------------------------

bool ParseTask(const YAML::Node &node, const std::string &where, TaskIdentity *task, std::string *error)
{
  if (!StrictMap(node, {"contract_identity", "vae_identity", "projection_identity", "model_identity",
                        "source_revision_x2", "source_revision_mjlab", "task_mode"},
                 where, error)) {
    return false;
  }
  if (!StringField(node["contract_identity"], where + ".contract_identity", &task->contract_identity, error) ||
      !StringField(node["vae_identity"], where + ".vae_identity", &task->vae_identity, error) ||
      !StringField(node["projection_identity"], where + ".projection_identity", &task->projection_identity, error) ||
      !StringField(node["model_identity"], where + ".model_identity", &task->model_identity, error) ||
      !StringField(node["source_revision_x2"], where + ".source_revision_x2", &task->source_revision_x2, error) ||
      !StringField(node["source_revision_mjlab"], where + ".source_revision_mjlab", &task->source_revision_mjlab, error)) {
    return false;
  }
  std::string mode;
  if (!StringField(node["task_mode"], where + ".task_mode", &mode, error)) return false;
  if (mode != kUnguidedTaskMode) {
    return Fail(error, "unsupported diffusion task_mode '" + mode + "': guided/task modes are rejected");
  }
  task->task_mode = kFrozenTaskMode;
  task->unguided = true;
  return true;
}

bool ParseDimensions(const YAML::Node &node, const std::string &where, DiffusionBundleContract *contract,
                     std::string *error)
{
  // The declared cost field is schema-specific and mutually exclusive: schema 1 names the frozen
  // 20 DDIM jumps, schema 2 names the flow step count.  A flow descriptor that declared
  // `ddim_updates` would state a falsehood, and a diffusion descriptor that declared
  // `step_updates` would name a rule it does not run, so both are refused as unknown fields.
  const bool flow = contract->schema_version == kFlowSchemaVersion;
  std::set<std::string> allowed = {"state", "latent", "token", "conditioning", "action", "window",
                                   "current_row", "past", "future", "control_period_seconds"};
  allowed.insert(flow ? "step_updates" : "ddim_updates");
  if (!StrictMap(node, allowed, where, error)) return false;
  const int declared[9] = {kStateDim, kLatentDim, kTokenDim, kConditioningDim, kActionDim,
                           kWindowRows, kCurrentRow, kPastSteps, kFutureSteps};
  static const char *const keys[9] = {"state", "latent", "token", "conditioning", "action", "window",
                                      "current_row", "past", "future"};
  for (int i = 0; i < 9; ++i) {
    int value = 0;
    if (!IntegerField(node[keys[i]], where + "." + keys[i], &value, error)) return false;
    if (value != declared[i]) {
      return Fail(error, where + "." + keys[i] + " must be " + std::to_string(declared[i]) +
                            " (frozen dimension), got " + std::to_string(value));
    }
  }
  if (flow) {
    int step_updates = 0;
    if (!IntegerField(node["step_updates"], where + ".step_updates", &step_updates, error)) return false;
    if (step_updates != contract->flow_grid.steps) {
      return Fail(error, where + ".step_updates must equal sampler.steps (" +
                            std::to_string(contract->flow_grid.steps) + "), got " +
                            std::to_string(step_updates));
    }
  } else {
    int ddim_updates = 0;
    if (!IntegerField(node["ddim_updates"], where + ".ddim_updates", &ddim_updates, error)) return false;
    if (ddim_updates != kDdimUpdates) {
      return Fail(error, where + ".ddim_updates must be " + std::to_string(kDdimUpdates) +
                            " (frozen dimension), got " + std::to_string(ddim_updates));
    }
  }
  double period = 0.0;
  if (!ScalarField(node["control_period_seconds"], where + ".control_period_seconds", &period, error)) return false;
  if (period != kControlPeriodSeconds) {
    return Fail(error, where + ".control_period_seconds must be 0.02 (50 Hz)");
  }
  contract->state_dim = kStateDim;
  contract->latent_dim = kLatentDim;
  contract->token_dim = kTokenDim;
  contract->conditioning_dim = kConditioningDim;
  contract->action_dim = kActionDim;
  contract->window_rows = kWindowRows;
  contract->current_row = kCurrentRow;
  contract->past_steps = kPastSteps;
  contract->future_steps = kFutureSteps;
  contract->ddim_updates = flow ? 0 : kDdimUpdates;
  contract->control_period_seconds = kControlPeriodSeconds;
  return true;
}

bool ParseActionContract(const YAML::Node &node, const std::string &where, DiffusionBundleContract *contract,
                         std::string *error)
{
  if (!StrictMap(node, {"joint_names", "default_joint_position", "action_scales", "kp", "kd",
                        "imu_source", "anchor_name", "normalized_action_semantics"},
                 where, error)) {
    return false;
  }
  if (!StringSequence(node["joint_names"], where + ".joint_names", kActionDim, &contract->joint_names, error) ||
      !FloatSequence(node["default_joint_position"], where + ".default_joint_position", kActionDim,
                     &contract->default_joint_position, error) ||
      !FloatSequence(node["action_scales"], where + ".action_scales", kActionDim, &contract->action_scales, error) ||
      !FloatSequence(node["kp"], where + ".kp", kActionDim, &contract->kp, error) ||
      !FloatSequence(node["kd"], where + ".kd", kActionDim, &contract->kd, error)) {
    return false;
  }
  for (std::size_t i = 0; i < kActionDim; ++i) {
    if (!(contract->action_scales[i] > 0.0f)) return Fail(error, where + ".action_scales must be positive");
    if (!(contract->kp[i] > 0.0f)) return Fail(error, where + ".kp must be positive");
    if (contract->kd[i] < 0.0f) return Fail(error, where + ".kd must be nonnegative");
  }
  std::string imu;
  if (!StringField(node["imu_source"], where + ".imu_source", &imu, error)) return false;
  if (imu == "pelvis_imu") contract->imu_source = ImuSource::PELVIS;
  else if (imu == "torso_imu") contract->imu_source = ImuSource::TORSO;
  else return Fail(error, where + ".imu_source must be 'pelvis_imu' or 'torso_imu'");
  if (!StringField(node["anchor_name"], where + ".anchor_name", &contract->anchor_name, error) ||
      !StringField(node["normalized_action_semantics"], where + ".normalized_action_semantics",
                   &contract->normalized_action_semantics, error)) {
    return false;
  }
  return true;
}

bool ParseStatistics(const YAML::Node &node, const std::string &where, DiffusionBundleContract *contract,
                     std::string *error)
{
  if (!StrictMap(node, {"state_mean", "state_std", "latent_mean", "latent_std"}, where, error)) return false;
  if (!DoubleSequence(node["state_mean"], where + ".state_mean", kStateDim, &contract->state_mean, error) ||
      !DoubleSequence(node["state_std"], where + ".state_std", kStateDim, &contract->state_std, error) ||
      !DoubleSequence(node["latent_mean"], where + ".latent_mean", kLatentDim, &contract->latent_mean, error) ||
      !DoubleSequence(node["latent_std"], where + ".latent_std", kLatentDim, &contract->latent_std, error)) {
    return false;
  }
  // The floor is applied in double: exactly 1e-6 passes, one double ulp below it is rejected.
  const auto positive = [&](const std::vector<double> &values, const char *name) -> bool {
    for (const double value : values) {
      if (!(value >= kFrozenStdFloor)) {
        return Fail(error, std::string(where) + "." + name +
                               " must be finite and at least the frozen std floor 1e-6 (double)");
      }
    }
    return true;
  };
  return positive(contract->state_std, "state_std") && positive(contract->latent_std, "latent_std");
}

bool ParseSchedule(const YAML::Node &node, const std::string &where, DiffusionBundleContract *contract,
                   std::string *error)
{
  if (!StrictMap(node, {"alpha_bar", "eta"}, where, error)) return false;
  const YAML::Node alpha = node["alpha_bar"];
  if (!alpha || !alpha.IsSequence() || alpha.size() != kScheduleLevels) {
    return Fail(error, where + ".alpha_bar must have exactly 1001 entries");
  }
  for (int i = 0; i < kScheduleLevels; ++i) {
    double number = 0.0;
    if (!ScalarField(alpha[i], where + ".alpha_bar[" + std::to_string(i) + "]", &number, error)) return false;
    const float value = static_cast<float>(number);
    if (!std::isfinite(value)) {
      return Fail(error, where + ".alpha_bar[" + std::to_string(i) + "] overflows float32");
    }
    if (!(value > 0.0f) || value > 1.0f) {
      return Fail(error, where + ".alpha_bar[" + std::to_string(i) + "] must be in (0,1]");
    }
    contract->alpha_bars[i] = value;
  }
  if (contract->alpha_bars[0] != 1.0f) {
    return Fail(error, where + ".alpha_bar[0] must be exactly 1.0 (frozen clean level)");
  }
  for (int i = 1; i < kScheduleLevels; ++i) {
    if (!(contract->alpha_bars[i] < contract->alpha_bars[i - 1])) {
      return Fail(error, where + ".alpha_bar must be strictly decreasing");
    }
  }
  double eta = 0.0;
  if (!ScalarField(node["eta"], where + ".eta", &eta, error)) return false;
  if (eta != 0.0) return Fail(error, where + ".eta must be exactly 0.0");
  contract->ddim_eta = kDdimEta;
  return true;
}

/// Parse the schema-2 `sampler` block.  Strict keys {method, max_level, steps, levels}; the
/// method is exactly `euler_x0`, the ranges are the ones BuildFlowGrid enforces, and the DECLARED
/// levels must equal the grid BuildFlowGrid derives from `(max_level, steps)`.  The grid is a
/// function of the pair, so a merely plausible ladder (distinct, descending, starts at the
/// maximum, ends at zero) is still refused: the descriptor must be reproducible, not merely
/// well-formed.  Range failures reuse the builder's message so the descriptor and the runtime
/// share one rule.
bool ParseSampler(const YAML::Node &node, const std::string &where, DiffusionBundleContract *contract,
                  std::string *error)
{
  if (!StrictMap(node, {"method", "max_level", "steps", "levels"}, where, error)) return false;
  std::string method;
  if (!StringField(node["method"], where + ".method", &method, error)) return false;
  if (method != kFlowSamplerMethod) {
    return Fail(error, where + ".method must be '" + std::string(kFlowSamplerMethod) + "', got '" +
                          method + "'");
  }
  int max_level = 0;
  int steps = 0;
  if (!IntegerField(node["max_level"], where + ".max_level", &max_level, error)) return false;
  if (!IntegerField(node["steps"], where + ".steps", &steps, error)) return false;
  FlowGrid derived;
  if (!BuildFlowGrid(max_level, steps, &derived, error)) return false;
  const YAML::Node levels = node["levels"];
  if (!levels || !levels.IsSequence() || static_cast<int>(levels.size()) != steps + 1) {
    return Fail(error, where + ".levels must have exactly " + std::to_string(steps + 1) + " entries");
  }
  FlowGrid declared;
  declared.max_level = max_level;
  declared.steps = steps;
  for (int i = 0; i <= steps; ++i) {
    int level = 0;
    if (!IntegerField(levels[i], where + ".levels[" + std::to_string(i) + "]", &level, error)) return false;
    declared.levels[i] = level;
  }
  // Structural refusals first, each with its own message, then the equality that makes the grid
  // reproducible.  These properties are implied by equality, but a targeted message is clearer
  // and the checks are independent of the derived-grid comparison below.
  if (declared.levels[0] != max_level) {
    return Fail(error, where + ".levels must start at max_level " + std::to_string(max_level) + ", got " +
                          std::to_string(declared.levels[0]));
  }
  if (declared.levels[steps] != 0) {
    return Fail(error, where + ".levels must end at level 0, got " + std::to_string(declared.levels[steps]));
  }
  for (int i = 1; i <= steps; ++i) {
    if (declared.levels[i] >= declared.levels[i - 1]) {
      return Fail(error, where + ".levels must be strictly descending and distinct at index " +
                            std::to_string(i) + ": " + std::to_string(declared.levels[i - 1]) + " then " +
                            std::to_string(declared.levels[i]));
    }
  }
  for (int i = 0; i <= steps; ++i) {
    if (declared.levels[i] != derived.levels[i]) {
      return Fail(error, where + ".levels does not equal the grid derived from max_level " +
                            std::to_string(max_level) + " and steps " + std::to_string(steps) +
                            " at index " + std::to_string(i) + ": declared " +
                            std::to_string(declared.levels[i]) + ", derived " +
                            std::to_string(derived.levels[i]));
    }
  }
  contract->sampler_method = SamplerMethod::EULER_X0;
  contract->flow_grid = derived;
  return true;
}

bool ParseDefaults(const YAML::Node &node, const std::string &where, DiffusionBundleContract *contract,
                   std::string *error)
{
  if (!StrictMap(node, {"fallback_warning_ticks", "max_source_age_seconds", "max_future_skew_seconds"},
                 where, error)) {
    return false;
  }
  int warning = 0;
  double age = 0.0;
  double skew = 0.0;
  if (!IntegerField(node["fallback_warning_ticks"], where + ".fallback_warning_ticks", &warning, error) ||
      !ScalarField(node["max_source_age_seconds"], where + ".max_source_age_seconds", &age, error) ||
      !ScalarField(node["max_future_skew_seconds"], where + ".max_future_skew_seconds", &skew, error)) {
    return false;
  }
  if (warning != kFallbackWarningTicks || age != kMaxSourceAgeSeconds || skew != kMaxFutureSkewSeconds) {
    return Fail(error, where + " must be the frozen reference defaults (4, 0.5, 0.0)");
  }
  contract->fallback_warning_ticks = kFallbackWarningTicks;
  contract->max_source_age_seconds = kMaxSourceAgeSeconds;
  contract->max_future_skew_seconds = kMaxFutureSkewSeconds;
  return true;
}

/// Validate one `{path, sha256}` pair and fill the asset reference.  Shared by the core asset
/// closure and the optional guidance-reference declarations so both enforce the same canonical
/// relative-path and digest rules.
bool ParsePathAndSha(const YAML::Node &node, const std::string &where, DiffusionAssetRef *ref,
                     std::string *error)
{
  if (!node || !node.IsMap()) return Fail(error, where + " must be an object");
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

bool ParseAssetRef(const YAML::Node &node, const std::string &where, DiffusionAssetRef *ref, std::string *error)
{
  if (!StrictMap(node, {"path", "sha256"}, where, error)) return false;
  return ParsePathAndSha(node, where, ref, error);
}

/// A display id is also the bundle-relative reference file base name (`references/<id>.json`), so
/// it must be a plain file-name token: letters, digits, '_', '-', '.', not '.' or '..'.
bool IsDisplayId(const std::string &value)
{
  if (value.empty() || value.size() > 64) return false;
  if (value == "." || value == "..") return false;
  for (const char c : value) {
    const bool alnum = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    if (!alnum && c != '_' && c != '-' && c != '.') return false;
  }
  return true;
}

/// Parse the OPTIONAL ordered `guidance_references` list.  Each entry binds a display id and a VAE
/// cohort member to one bundle-relative world-state table asset.  Absent or empty means the
/// bundle installs no guided references; membership in the source cohort is checked when the
/// closure loads the table bytes.
bool ParseGuidanceReferences(const YAML::Node &node, std::vector<GuidanceReferenceRef> *out,
                             std::string *error)
{
  out->clear();
  if (!node) return true;
  if (node.IsNull()) return true;
  if (!node.IsSequence()) return Fail(error, "guidance_references must be an array");
  std::set<std::string> ids;
  std::set<std::string> paths;
  for (std::size_t i = 0; i < node.size(); ++i) {
    const std::string where = "guidance_references[" + std::to_string(i) + "]";
    if (!StrictMap(node[i], {"id", "member_id", "path", "sha256", "motion_path", "motion_sha256"}, where, error)) return false;
    GuidanceReferenceRef ref;
    if (!StringField(node[i]["id"], where + ".id", &ref.display_id, error) ||
        !StringField(node[i]["member_id"], where + ".member_id", &ref.member_id, error)) {
      return false;
    }
    if (!IsDisplayId(ref.display_id)) {
      return Fail(error, where + ".id '" + ref.display_id +
                             "' must be a plain file-name id ([A-Za-z0-9._-], not '.' or '..')");
    }
    if (!ParsePathAndSha(node[i], where, &ref.asset, error)) return false;
    // The member motion table is optional, but when it is declared it must obey the same
    // bundle-relative path and digest rules.  Re-key the two fields so one implementation owns the
    // rules for every asset in the descriptor.
    if (node[i]["motion_path"] || node[i]["motion_sha256"]) {
      YAML::Node motion_node(YAML::NodeType::Map);
      motion_node["path"] = node[i]["motion_path"];
      motion_node["sha256"] = node[i]["motion_sha256"];
      if (!ParsePathAndSha(motion_node, where + ".motion", &ref.motion_asset, error)) return false;
      if (!paths.insert(ref.motion_asset.canonical_path).second) {
        return Fail(error, where + ".motion_path duplicates '" + ref.motion_asset.canonical_path + "'");
      }
    }
    if (!ids.insert(ref.display_id).second) {
      return Fail(error, where + ".id duplicates '" + ref.display_id + "'");
    }
    if (!paths.insert(ref.asset.canonical_path).second) {
      return Fail(error, where + ".path duplicates '" + ref.asset.canonical_path + "'");
    }
    out->push_back(std::move(ref));
  }
  return true;
}

/// Collect the v3 source-descriptor member contract digests: teacher_id -> files.contract.json
/// sha256.  A v2 descriptor has no members list and yields an empty map; a member without a
/// declared contract entry is skipped and is reported as "not a member" by the caller lookup.
bool CollectCohortMemberContracts(const std::string &descriptor_text,
                                  std::map<std::string, std::string> *out, std::string *error)
{
  out->clear();
  YAML::Node node;
  try {
    node = YAML::Load(descriptor_text);
  } catch (const YAML::Exception &e) {
    return Fail(error, "cannot parse the source VAE descriptor for the guidance cohort: " +
                           std::string(e.what()));
  }
  if (!node.IsMap()) return Fail(error, "source VAE descriptor must be an object");
  int version = 0;
  if (!IntegerField(node["version"], "VAE descriptor.version", &version, error)) return false;
  if (version != 3) return true;
  const YAML::Node members = node["members"];
  if (!members || !members.IsSequence()) {
    return Fail(error, "VAE descriptor v3 requires a members list");
  }
  for (std::size_t i = 0; i < members.size(); ++i) {
    const YAML::Node member = members[i];
    if (!member.IsMap()) continue;
    const YAML::Node teacher = member["teacher_id"];
    if (!teacher || !teacher.IsScalar()) continue;
    const YAML::Node files = member["files"];
    if (!files || !files.IsMap() || !files["contract.json"]) continue;
    const YAML::Node sha = files["contract.json"]["sha256"];
    if (!sha || !sha.IsScalar()) continue;
    const std::string digest = Lowercase(sha.as<std::string>());
    if (!IsSha256Hex(digest)) continue;
    const std::string teacher_id = teacher.as<std::string>();
    if (!out->emplace(teacher_id, digest).second) {
      return Fail(error, "VAE descriptor has a duplicate member teacher_id '" + teacher_id + "'");
    }
  }
  return true;
}

bool ParseAssets(const YAML::Node &node, const std::string &where, DiffusionBundleContract *contract,
                 std::string *error)
{
  static const char *const keys[7] = {"denoiser_onnx", "encoder_onnx", "decoder_onnx", "stats_json",
                                      "motion_json", "vae_contract_json", "vae_descriptor_json"};
  if (!StrictMap(node, {keys[0], keys[1], keys[2], keys[3], keys[4], keys[5], keys[6]}, where, error)) {
    return false;
  }
  DiffusionAssetRef *slots[7] = {&contract->denoiser_onnx, &contract->encoder_onnx, &contract->decoder_onnx,
                                 &contract->stats_json, &contract->motion_json, &contract->vae_contract_json,
                                 &contract->vae_descriptor_json};
  for (int i = 0; i < 7; ++i) {
    if (!ParseAssetRef(node[keys[i]], where + "." + keys[i], slots[i], error)) return false;
  }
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
// Cross-asset identity checks (identity only: no compatibility matrix)
// ---------------------------------------------------------------------------

bool ValidateStatisticsArtifact(const std::string &text, const DiffusionBundleContract &contract,
                                std::string *error)
{
  YAML::Node node;
  try {
    node = YAML::Load(text);
  } catch (const YAML::Exception &e) {
    return Fail(error, "cannot parse statistics artifact: " + std::string(e.what()));
  }
  // The artifact carries the four statistics arrays plus an optional `statistics_sha256`.
  // That digest is the SOURCE statistics identity, not a self-hash of this JSON; the closure
  // identity of the artifact is the asset SHA-256 computed over the bytes actually loaded.
  if (!StrictMap(node, {"state_mean", "state_std", "latent_mean", "latent_std", "statistics_sha256"},
                 "statistics", error)) {
    return false;
  }
  if (node["statistics_sha256"]) {
    std::string source_identity;
    if (!StringField(node["statistics_sha256"], "statistics.statistics_sha256", &source_identity, error)) {
      return false;
    }
    if (!IsSha256Hex(Lowercase(source_identity))) {
      return Fail(error, "statistics.statistics_sha256 must be a 64-character hex digest");
    }
  }
  YAML::Node arrays(YAML::NodeType::Map);
  for (const char *key : {"state_mean", "state_std", "latent_mean", "latent_std"}) {
    if (!node[key]) return Fail(error, std::string("statistics artifact is missing ") + key);
    arrays[key] = node[key];
  }
  DiffusionBundleContract parsed;
  if (!ParseStatistics(arrays, "statistics", &parsed, error)) return false;
  if (!SameDoubles(parsed.state_mean, contract.state_mean) || !SameDoubles(parsed.state_std, contract.state_std) ||
      !SameDoubles(parsed.latent_mean, contract.latent_mean) ||
      !SameDoubles(parsed.latent_std, contract.latent_std)) {
    return Fail(error, "statistics artifact values disagree with the descriptor's declared statistics");
  }
  return true;
}

bool ValidateVaeContract(const VaeDeploymentContract &vae, const DiffusionBundleContract &contract,
                         std::string *error)
{
  if (!vae.valid) return Fail(error, "loaded VAE contract is not valid");
  if (vae.model_id != contract.task.vae_identity) {
    return Fail(error, "VAE contract model_id does not match the declared vae_identity");
  }
  if (vae.contract_id != contract.task.contract_identity) {
    return Fail(error, "VAE contract contract_id does not match the declared contract_identity");
  }
  if (vae.teacher_id != contract.bootstrap_member) {
    return Fail(error, "VAE contract teacher_id does not match the declared bootstrap member");
  }
  // The reference width is not frozen here: the encoder graph is bound to it once, on creation.
  if (vae.conditioning_dim != kConditioningDim || vae.latent_dim != kLatentDim || vae.action_dim != kActionDim) {
    return Fail(error, "VAE contract tensor dimensions do not match the frozen diffusion dimensions");
  }
  if (vae.control_hz != 50.0 || vae.control_period_s != kControlPeriodSeconds || vae.reference_fps != 50.0) {
    return Fail(error, "VAE contract control rate does not match the frozen 50 Hz period");
  }
  if (vae.joint_names != contract.joint_names) {
    return Fail(error, "VAE contract joint order does not match the diffusion action contract");
  }
  if (!SameFloats(vae.default_joint_position, contract.default_joint_position) ||
      !SameFloats(vae.action_scales, contract.action_scales) || !SameFloats(vae.kp, contract.kp) ||
      !SameFloats(vae.kd, contract.kd)) {
    return Fail(error, "VAE contract default/scales/gains do not match the diffusion action contract");
  }
  if (vae.normalized_action_semantics != contract.normalized_action_semantics) {
    return Fail(error, "VAE contract action semantics do not match the diffusion action contract");
  }
  if (vae.anchor_name != contract.anchor_name) {
    return Fail(error, "VAE contract anchor does not match the declared anchor_name");
  }
  if (vae.imu_source != contract.imu_source) {
    return Fail(error, "VAE contract IMU source does not match the declared imu_source");
  }
  return true;
}

/// Source legacy VAE descriptor identity check (identity only, no compatibility matrix).
///
/// The descriptor bytes are copied UNCHANGED from the frozen source bundle, so they are treated
/// as provenance:
///   - `model_id` is the VAE student/cohort identity and must equal the declared `vae_identity`;
///   - for a v2 descriptor the root `contract_id` IS the selected member's action/frame contract
///     identity and must equal the declared `contract_identity`;
///   - for a v3 descriptor the root `contract_id` is the COHORT identity and is deliberately NOT
///     compared with the member contract: the selected member is the unique entry whose
///     `teacher_id` equals the bootstrap member, and that member's `contract_id` must equal the
///     declared `contract_identity`;
///   - the selected member's `contract.json`/`motion.json` hashes must equal the loaded assets;
///   - the source `encoder.onnx`/`decoder.onnx` hashes are validated STRUCTURALLY only: they name
///     the original legacy exports (the legacy decoder output is `actions`), not the re-exported
///     D5 runtime graphs (the D5 decoder output is `action`).  The D5 runtime graph bytes are
///     hashed strictly by the D5 asset closure and validated by the D5 ONNX path; they are never
///     required to equal the source hashes, and the source descriptor is never rewritten.
bool ValidateVaeDescriptorIdentity(const std::string &text, const DiffusionBundleContract &contract,
                                   const std::string &vae_contract_sha, const std::string &motion_sha,
                                   int *descriptor_version, std::string *error)
{
  YAML::Node node;
  try {
    node = YAML::Load(text);
  } catch (const YAML::Exception &e) {
    return Fail(error, "cannot parse VAE descriptor: " + std::string(e.what()));
  }
  if (!node.IsMap()) return Fail(error, "VAE descriptor must be an object");
  try {
    int version = 0;
  if (!IntegerField(node["version"], "VAE descriptor.version", &version, error)) return false;
  if (version != 2 && version != 3) return Fail(error, "VAE descriptor.version must be 2 or 3");
  std::string format;
  std::string family;
  std::string model_id;
  std::string root_contract_id;
  if (!StringField(node["format"], "VAE descriptor.format", &format, error) ||
      !StringField(node["family"], "VAE descriptor.family", &family, error) ||
      !StringField(node["model_id"], "VAE descriptor.model_id", &model_id, error) ||
      !StringField(node["contract_id"], "VAE descriptor.contract_id", &root_contract_id, error)) {
    return false;
  }
  if (format != "mjlab-vae-tracking" || family != "vae_tracking") {
    return Fail(error, "VAE descriptor identity is not the supported mjlab-vae-tracking family");
  }
  if (model_id != contract.task.vae_identity) {
    return Fail(error, "VAE descriptor model_id does not match the declared vae_identity");
  }
  const YAML::Node files = node["files"];
  if (!files || !files.IsMap()) return Fail(error, "VAE descriptor.files must be an object");

  // Structural check of one `{path, sha256}` entry; the digest is validated for form only.
  const auto structural_entry = [&](const YAML::Node &entry, const std::string &where) -> bool {
    if (!entry || !entry.IsMap()) return Fail(error, where + " is missing");
    std::string declared;
    if (!StringField(entry["sha256"], where + ".sha256", &declared, error)) return false;
    if (!IsSha256Hex(Lowercase(declared))) {
      return Fail(error, where + ".sha256 must be a 64-character hex digest");
    }
    return true;
  };
  // Exact identity check for the selected member's contract/motion bytes.
  const auto exact_entry = [&](const YAML::Node &entry, const std::string &where,
                               const std::string &expected) -> bool {
    if (!structural_entry(entry, where)) return false;
    const std::string declared = Lowercase(entry["sha256"].as<std::string>());
    if (declared != expected) {
      return Fail(error, where + " sha256 does not match the loaded source asset");
    }
    return true;
  };

  // Source legacy student graphs: provenance only, never compared with the D5 runtime graphs.
  if (!structural_entry(files["encoder.onnx"], "VAE descriptor.files.encoder.onnx") ||
      !structural_entry(files["decoder.onnx"], "VAE descriptor.files.decoder.onnx")) {
    return false;
  }

  if (version == 2) {
    if (root_contract_id != contract.task.contract_identity) {
      return Fail(error, "VAE descriptor v2 contract_id does not match the declared contract_identity");
    }
    if (!exact_entry(files["contract.json"], "VAE descriptor.files.contract.json", vae_contract_sha) ||
        !exact_entry(files["motion.json"], "VAE descriptor.files.motion.json", motion_sha)) {
      return false;
    }
  } else {
    // The v3 root contract_id is the cohort identity; the member contract binds the action/frame
    // contract, so the two are intentionally different.
    const YAML::Node members = node["members"];
    if (!members || !members.IsSequence() || members.size() == 0) {
      return Fail(error, "VAE descriptor v3 requires a non-empty members list");
    }
    // `members[i]` handles are copied by value: a reference into the range-for temporary must
    // never be retained across iterations.
    int selected_index = -1;
    int matches = 0;
    for (std::size_t i = 0; i < members.size(); ++i) {
      const YAML::Node member = members[i];
      if (!member.IsMap()) continue;
      const YAML::Node teacher = member["teacher_id"];
      if (!teacher || !teacher.IsScalar()) continue;
      if (teacher.as<std::string>() != contract.bootstrap_member) continue;
      ++matches;
      selected_index = static_cast<int>(i);
    }
    if (matches == 0) {
      return Fail(error, "VAE descriptor v3 has no member entry for the declared bootstrap member " +
                            contract.bootstrap_member);
    }
    if (matches > 1) {
      return Fail(error, "VAE descriptor v3 has a duplicated member entry for the declared bootstrap "
                          "member " + contract.bootstrap_member);
    }
    const YAML::Node selected = members[static_cast<std::size_t>(selected_index)];
    std::string member_contract_id;
    if (!StringField(selected["contract_id"], "VAE descriptor member.contract_id",
                     &member_contract_id, error)) {
      return false;
    }
    if (member_contract_id != contract.task.contract_identity) {
      return Fail(error, "VAE descriptor member contract_id does not match the declared "
                          "contract_identity (the v3 root contract_id is the cohort identity)");
    }
    const YAML::Node member_files = selected["files"];
    if (!member_files || !member_files.IsMap()) {
      return Fail(error, "VAE descriptor member files must be an object");
    }
    if (!exact_entry(member_files["contract.json"], "VAE descriptor member files.contract.json",
                     vae_contract_sha) ||
        !exact_entry(member_files["motion.json"], "VAE descriptor member files.motion.json",
                     motion_sha)) {
      return false;
    }
    if (member_files["parity.json"]) {
      if (!structural_entry(member_files["parity.json"], "VAE descriptor member files.parity.json")) {
        return false;
      }
    }
  }
  *descriptor_version = version;
  return true;
  } catch (const std::exception &exception) {
    // A malformed legacy descriptor must be rejected, never propagated as a crash.
    return Fail(error, "malformed VAE descriptor: " + std::string(exception.what()));
  }
}

}  // namespace

bool ParseDiffusionBundleContract(const std::string &json_bytes, DiffusionBundleContract *contract,
                                  std::string *error)
{
  if (contract == nullptr) return Fail(error, "diffusion bundle contract output is null");
  *contract = DiffusionBundleContract{};
  if (error) error->clear();
  if (json_bytes.empty()) return Fail(error, "diffusion bundle descriptor is empty");

  YAML::Node root;
  try {
    root = YAML::Load(json_bytes);
  } catch (const YAML::Exception &e) {
    return Fail(error, "cannot parse diffusion bundle descriptor: " + std::string(e.what()));
  }
  if (!StrictMap(root, {"family", "schema_version", "simulation_only", "task", "backend", "bootstrap_member",
                        "dimensions", "assets", "action_contract", "statistics", "schedule", "sampler",
                        "defaults", "guidance_references"},
                 "diffusion bundle descriptor", error)) {
    return false;
  }

  if (!StringField(root["family"], "family", &contract->family, error)) return false;
  int schema_version = 0;
  if (!IntegerField(root["schema_version"], "schema_version", &schema_version, error)) return false;
  // An unknown family keeps the pre-existing message; a known family paired with the other schema
  // is the new contradiction refusal below.
  if (contract->family != kBundleFamily && contract->family != kFlowFamily) {
    return Fail(error, "unsupported bundle family '" + contract->family + "'");
  }
  if (schema_version != kBundleSchemaVersion && schema_version != kFlowSchemaVersion) {
    return Fail(error, "unsupported diffusion bundle schema_version " + std::to_string(schema_version));
  }
  contract->schema_version = schema_version;

  // The family and the schema are one choice, not two: schema 1 is the frozen DDIM
  // diffusion_tracking family and schema 2 is the flow_tracking family.  Each requires its own
  // sampler block and refuses the other's, so a bundle can never declare one rule and run the
  // other.  The checks are ordered family, then the foreign block, then the missing block.
  if (schema_version == kFlowSchemaVersion) {
    if (contract->family != kFlowFamily) {
      return Fail(error, "schema_version 2 requires family '" + std::string(kFlowFamily) + "', got '" +
                            contract->family + "': a schema/family contradiction is refused");
    }
    if (root["schedule"]) {
      return Fail(error, "schema_version 2 (flow_tracking) refuses a 'schedule' block; the DDIM "
                          "schedule belongs to schema_version 1");
    }
    if (!root["sampler"]) {
      return Fail(error, "schema_version 2 (flow_tracking) requires a 'sampler' block");
    }
  } else {
    if (contract->family != kBundleFamily) {
      return Fail(error, "schema_version 1 requires family '" + std::string(kBundleFamily) + "', got '" +
                            contract->family + "': a schema/family contradiction is refused");
    }
    if (root["sampler"]) {
      return Fail(error, "schema_version 1 (diffusion_tracking) refuses a 'sampler' block; the "
                          "euler_x0 sampler belongs to schema_version 2");
    }
    if (!root["schedule"]) {
      return Fail(error, "schema_version 1 (diffusion_tracking) requires a 'schedule' block");
    }
  }
  bool simulation_only = false;
  if (!BoolField(root["simulation_only"], "simulation_only", &simulation_only, error)) return false;
  if (!simulation_only) return Fail(error, "diffusion bundle must declare simulation_only: true");
  contract->simulation_only = true;

  if (!ParseTask(root["task"], "task", &contract->task, error)) return false;

  if (!StrictMap(root["backend"], {"name", "ort_version"}, "backend", error)) return false;
  std::string backend;
  if (!StringField(root["backend"]["name"], "backend.name", &backend, error)) return false;
  if (backend != kCpuOrtBackend) return Fail(error, "backend.name must be '" + std::string(kCpuOrtBackend) + "'");
  if (!StringField(root["backend"]["ort_version"], "backend.ort_version", &contract->ort_version, error)) return false;
  contract->backend = backend;

  if (!StringField(root["bootstrap_member"], "bootstrap_member", &contract->bootstrap_member, error)) return false;
  // The declared bootstrap member must be the unique member of the source VAE descriptor that
  // supplies the action contract, the reference motion and the provenance hashes; that lookup is
  // enforced when the source descriptor is read.  It is NOT frozen to one name: a cohort may use
  // its own member ids (for example vgk000..vgk007 in the vendor-gains cohort).
  if (contract->bootstrap_member.empty()) {
    return Fail(error, "bootstrap_member must not be empty");
  }

  if (!ParseGuidanceReferences(root["guidance_references"], &contract->guidance_references, error)) {
    return false;
  }

  // The schema-2 sampler block must be parsed before `dimensions`, because `dimensions`
  // cross-checks `step_updates` against `sampler.steps`.  A schema-1 bundle parses the schedule
  // instead; the pairing check above guarantees exactly one of the two blocks is present.
  if (contract->schema_version == kFlowSchemaVersion) {
    if (!ParseSampler(root["sampler"], "sampler", contract, error)) return false;
  }

  if (!ParseDimensions(root["dimensions"], "dimensions", contract, error)) return false;
  if (!ParseAssets(root["assets"], "assets", contract, error)) return false;
  if (!ParseActionContract(root["action_contract"], "action_contract", contract, error)) return false;
  if (!ParseStatistics(root["statistics"], "statistics", contract, error)) return false;
  if (contract->schema_version == kBundleSchemaVersion) {
    if (!ParseSchedule(root["schedule"], "schedule", contract, error)) return false;
  }
  if (!ParseDefaults(root["defaults"], "defaults", contract, error)) return false;

  contract->valid = true;
  return true;
}

bool LoadDiffusionBundleClosure(const std::string &descriptor_path, const std::string &bundle_directory,
                                DiffusionBundlePayload *payload, std::string *error)
{
  if (payload == nullptr) return Fail(error, "diffusion bundle payload output is null");
  *payload = DiffusionBundlePayload{};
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
  if (!ParseDiffusionBundleContract(descriptor_text, &payload->contract, error)) return false;

  const DiffusionBundleContract &contract = payload->contract;

  std::map<std::string, std::string> claimed;  // canonical path -> asset key
  const auto load_named_asset = [&](const std::string &where, const DiffusionAssetRef &ref,
                                    std::size_t bound, const char *role,
                                    std::vector<unsigned char> *bytes, std::string *sha) -> bool {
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
  const auto load_asset = [&](const char *key, const DiffusionAssetRef &ref, std::size_t bound,
                              const char *role, std::vector<unsigned char> *bytes, std::string *sha) -> bool {
    return load_named_asset(std::string("assets.") + key, ref, bound, role, bytes, sha);
  };

  if (!load_asset("denoiser_onnx", contract.denoiser_onnx, kOnnxBoundBytes, "denoiser", &payload->denoiser_bytes,
                  &payload->denoiser_sha256)) {
    return false;
  }
  if (!load_asset("stats_json", contract.stats_json, kStatsBoundBytes, "statistics", &payload->stats_bytes,
                  &payload->stats_sha256)) {
    return false;
  }
  std::vector<unsigned char> encoder_bytes;
  std::vector<unsigned char> decoder_bytes;
  std::vector<unsigned char> motion_bytes;
  std::vector<unsigned char> vae_contract_bytes;
  std::vector<unsigned char> vae_descriptor_bytes;
  std::string encoder_sha;
  std::string decoder_sha;
  std::string motion_sha;
  std::string vae_contract_sha;
  std::string vae_descriptor_sha;
  if (!load_asset("encoder_onnx", contract.encoder_onnx, kOnnxBoundBytes, "bootstrap encoder", &encoder_bytes,
                  &encoder_sha) ||
      !load_asset("decoder_onnx", contract.decoder_onnx, kOnnxBoundBytes, "deployment decoder", &decoder_bytes,
                  &decoder_sha) ||
      !load_asset("motion_json", contract.motion_json, kMotionBoundBytes, "motion table", &motion_bytes,
                  &motion_sha) ||
      !load_asset("vae_contract_json", contract.vae_contract_json, kStatsBoundBytes, "VAE contract",
                  &vae_contract_bytes, &vae_contract_sha) ||
      !load_asset("vae_descriptor_json", contract.vae_descriptor_json, kStatsBoundBytes, "VAE descriptor",
                  &vae_descriptor_bytes, &vae_descriptor_sha)) {
    return false;
  }

  // The statistics artifact and the descriptor's statistics block must be the same values.
  if (!ValidateStatisticsArtifact(std::string(payload->stats_bytes.begin(), payload->stats_bytes.end()), contract,
                                  error)) {
    return false;
  }

  // The reused VAE contract must carry the declared identity and the same action/frame contract.
  VaeDeploymentContract vae_contract;
  if (!ParseVaeDeploymentContract(std::string(vae_contract_bytes.begin(), vae_contract_bytes.end()),
                                  &vae_contract, error)) {
    return false;
  }
  if (!ValidateVaeContract(vae_contract, contract, error)) return false;

  // The bootstrap member's motion table must load against the diffusion joint order.
  MotionReference motion;
  if (!motion.Load(std::string(motion_bytes.begin(), motion_bytes.end()), contract.joint_names, error)) {
    return false;
  }

  // The source legacy VAE descriptor is copied unchanged as provenance; only its model identity,
  // selected member contract/motion hashes and structural graph-hash fields are checked.  The D5
  // runtime encoder/decoder bytes were already hashed strictly as D5 assets above.
  int descriptor_version = 0;
  if (!ValidateVaeDescriptorIdentity(std::string(vae_descriptor_bytes.begin(), vae_descriptor_bytes.end()),
                                     contract, vae_contract_sha, motion_sha,
                                     &descriptor_version, error)) {
    return false;
  }

  VaeBundlePayload &vae = payload->bootstrap_vae;
  vae.contract = vae_contract;
  vae.motion = motion;
  vae.descriptor_bytes = vae_descriptor_bytes;
  vae.descriptor_sha256 = vae_descriptor_sha;
  vae.descriptor_version = descriptor_version;
  vae.contract_bytes = vae_contract_bytes;
  vae.motion_bytes = motion_bytes;
  vae.encoder_bytes = encoder_bytes;
  vae.decoder_bytes = decoder_bytes;
  vae.contract_sha256 = vae_contract_sha;
  vae.motion_sha256 = motion_sha;
  vae.encoder_sha256 = encoder_sha;
  vae.decoder_sha256 = decoder_sha;
  // The simulation-only closure declares no parity fixture; per-member parity evidence stays a
  // separate packaging record and is not fabricated here.
  VaeMemberPayload member;
  member.contract = vae_contract;
  member.motion = motion;
  member.teacher_id = contract.bootstrap_member;
  member.contract_sha256 = vae_contract_sha;
  member.motion_sha256 = motion_sha;
  member.motion_frames = motion.frame_count();
  member.motion_fps = motion.fps();
  vae.members.clear();
  vae.members.push_back(std::move(member));

  // Optional guided-reference assets: canonical path containment, duplicate rejection and the
  // declared digest are enforced exactly like the core closure.  Every table is additionally
  // bound to the unchanged source cohort: the bootstrap member needs no extra bytes, any other
  // member must embed its exact member_contract_json, and those bytes must hash to that member's
  // `files.contract.json` digest in the source VAE descriptor.  The table schema itself is
  // validated by diffusion_guidance (LoadGuidanceReferences).
  std::map<std::string, std::string> cohort_member_contracts;
  bool cohort_collected = false;
  for (std::size_t i = 0; i < contract.guidance_references.size(); ++i) {
    const GuidanceReferenceRef &declared = contract.guidance_references[i];
    GuidanceReferenceAsset asset;
    asset.display_id = declared.display_id;
    asset.member_id = declared.member_id;
    const std::string where = "guidance_references[" + std::to_string(i) + "]";
    if (!load_named_asset(where, declared.asset, kGuidanceReferenceBoundBytes, "guidance reference",
                          &asset.bytes, &asset.sha256)) {
      return false;
    }
    if (!declared.motion_asset.canonical_path.empty()) {
      if (!load_named_asset(where + ".motion", declared.motion_asset, kGuidanceReferenceBoundBytes,
                            "member motion table", &asset.motion_bytes, &asset.motion_sha256)) {
        return false;
      }
    }
    YAML::Node table;
    try {
      table = YAML::Load(std::string(asset.bytes.begin(), asset.bytes.end()));
    } catch (const YAML::Exception &e) {
      return Fail(error, where + " guidance reference table is not valid JSON: " + e.what());
    }
    if (!table.IsMap()) return Fail(error, where + " guidance reference table must be an object");
    std::string table_member;
    if (!StringField(table["member_id"], where + ".member_id", &table_member, error)) return false;
    if (table_member != declared.member_id) {
      return Fail(error, where + " declaration member_id '" + declared.member_id +
                             "' does not match the table member_id '" + table_member + "'");
    }
    if (!asset.motion_bytes.empty()) {
      // The injected history pairs this clip with this table frame by frame, so a frame-count
      // mismatch would silently pair the wrong frames.  Refuse it here, at load time.
      YAML::Node motion_table;
      try {
        motion_table = YAML::Load(std::string(asset.motion_bytes.begin(), asset.motion_bytes.end()));
      } catch (const YAML::Exception &e) {
        return Fail(error, where + ".motion is not valid JSON: " + e.what());
      }
      int motion_frames = 0;
      if (!IntegerField(motion_table["frames"], where + ".motion.frames", &motion_frames, error)) {
        return false;
      }
      const YAML::Node clip_frames = table["frames"];
      const int clip_count =
          (clip_frames && clip_frames.IsSequence()) ? static_cast<int>(clip_frames.size()) : 0;
      if (motion_frames != clip_count) {
        return Fail(error, where + ".motion records " + std::to_string(motion_frames) +
                               " frames but the reference table has " + std::to_string(clip_count));
      }
    }
    std::string embedded;
    const YAML::Node embedded_node = table["member_contract_json"];
    const bool has_embedded = static_cast<bool>(embedded_node) && !embedded_node.IsNull();
    if (has_embedded &&
        !StringField(embedded_node, where + ".member_contract_json", &embedded, error)) {
      return false;
    }
    const std::vector<unsigned char> embedded_bytes(embedded.begin(), embedded.end());
    if (table_member == contract.bootstrap_member) {
      if (has_embedded && Sha256Hex(embedded_bytes) != vae_contract_sha) {
        return Fail(error, where + " embedded member_contract_json is not the selected bundle "
                               "contract");
      }
    } else {
      if (!has_embedded) {
        return Fail(error, where + " member '" + table_member +
                               "' requires the exact member_contract_json bytes");
      }
      if (!cohort_collected) {
        if (!CollectCohortMemberContracts(
                std::string(vae_descriptor_bytes.begin(), vae_descriptor_bytes.end()),
                &cohort_member_contracts, error)) {
          return false;
        }
        cohort_collected = true;
      }
      const auto found = cohort_member_contracts.find(table_member);
      if (found == cohort_member_contracts.end()) {
        return Fail(error, where + " member_id '" + table_member +
                               "' is not a member of the source VAE cohort");
      }
      if (Sha256Hex(embedded_bytes) != found->second) {
        return Fail(error, where + " embedded member_contract_json does not match the source "
                               "cohort member contract.json");
      }
    }
    payload->guidance_references.push_back(std::move(asset));
  }

  payload->closure_verified = true;
  return true;
}

}  // namespace x2::d5
