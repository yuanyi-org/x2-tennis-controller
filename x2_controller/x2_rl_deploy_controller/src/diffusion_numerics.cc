// D5 numerical seam: hybrid packing, statistics-only normalization, the frozen clean mask, the
// two samplers and the byte-backed ONNX Runtime model wrappers.  The denoiser provider is
// controller-configured; the encoder and decoder stay CPU.
//
// Behaviour authority: mjlab tasks/tracking/diffusion/{state,projection,sampler,schedule}.py at the
// frozen revision.  Root position/velocity subtract the current row's root then rotate by its yaw,
// body blocks subtract their own row's root first, and the internal transform is float64 cast to
// float32 at the boundary so a float64 Python oracle stays inside the accepted 1e-5 tolerance.

#include "x2_rl_deploy_controller/diffusion_numerics.h"
#include "x2_rl_deploy_controller/diffusion_velocity_guidance.h"
#include "x2_rl_deploy_controller/ort_session_options.h"

#include <onnxruntime_cxx_api.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "x2_rl_deploy_controller/detail/numeric_checks.h"

namespace x2::d5 {
namespace {

using x2::detail::AllFinite;

bool Fail(std::string* error, const std::string& text)
{
  if (error) *error = text;
  return false;
}

// The frozen source floor is a JSON/float64 quantity: a source standard deviation of exactly
// 1.0e-6 must pass.  Validate it at source precision before any float32 storage, because
// float32(1e-6) == 9.999999974752427e-07 compares below the 1.0e-6 double threshold.
constexpr double kSourceStdFloor = 1.0e-6;

// ---------------------------------------------------------------------------
// Row-major 3x3 rotation helpers (float64 internal arithmetic)
// ---------------------------------------------------------------------------

// m00,m01,m02, m10,m11,m12, m20,m21,m22
void QuaternionToMatrix(const double q[4], double m[9])
{
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  m[0] = 1.0 - 2.0 * (y * y + z * z);
  m[1] = 2.0 * (x * y - z * w);
  m[2] = 2.0 * (x * z + y * w);
  m[3] = 2.0 * (x * y + z * w);
  m[4] = 1.0 - 2.0 * (x * x + z * z);
  m[5] = 2.0 * (y * z - x * w);
  m[6] = 2.0 * (x * z - y * w);
  m[7] = 2.0 * (y * z + x * w);
  m[8] = 1.0 - 2.0 * (x * x + y * y);
}

void YawToMatrix(double yaw, double m[9])
{
  const double c = std::cos(yaw), s = std::sin(yaw);
  m[0] = c; m[1] = -s; m[2] = 0.0;
  m[3] = s; m[4] = c;  m[5] = 0.0;
  m[6] = 0.0; m[7] = 0.0; m[8] = 1.0;
}

// Stable branch conversion with the positive-w scalar convention used by mjlab state.py.
void MatrixToQuaternion(const double m[9], double q[4])
{
  const double trace = m[0] + m[4] + m[8];
  if (trace > 0.0) {
    const double s = std::sqrt(std::max(trace + 1.0, 1e-15)) * 2.0;
    q[0] = 0.25 * s;
    q[1] = (m[7] - m[5]) / s;
    q[2] = (m[2] - m[6]) / s;
    q[3] = (m[3] - m[1]) / s;
  } else if (m[0] > m[4] && m[0] > m[8]) {
    const double s = std::sqrt(std::max(1.0 + m[0] - m[4] - m[8], 1e-15)) * 2.0;
    q[0] = (m[7] - m[5]) / s;
    q[1] = 0.25 * s;
    q[2] = (m[1] + m[3]) / s;
    q[3] = (m[2] + m[6]) / s;
  } else if (m[4] > m[8]) {
    const double s = std::sqrt(std::max(1.0 + m[4] - m[0] - m[8], 1e-15)) * 2.0;
    q[0] = (m[2] - m[6]) / s;
    q[1] = (m[1] + m[3]) / s;
    q[2] = 0.25 * s;
    q[3] = (m[5] + m[7]) / s;
  } else {
    const double s = std::sqrt(std::max(1.0 + m[8] - m[0] - m[4], 1e-15)) * 2.0;
    q[0] = (m[3] - m[1]) / s;
    q[1] = (m[2] + m[6]) / s;
    q[2] = (m[5] + m[7]) / s;
    q[3] = 0.25 * s;
  }
  const double norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (int i = 0; i < 4; ++i) q[i] /= norm;
  if (q[0] < 0.0)
    for (int i = 0; i < 4; ++i) q[i] = -q[i];
}

// Gram-Schmidt reconstruction of the first two columns, matching mjlab _rot6d_matrix.
bool Rot6DToMatrix(const float six[6], double m[9], std::string* error)
{
  double first[3] = {six[0], six[1], six[2]};
  double second[3] = {six[3], six[4], six[5]};
  double first_norm = std::sqrt(first[0] * first[0] + first[1] * first[1] + first[2] * first[2]);
  if (!(first_norm > 0.0)) return Fail(error, "root Rot6D first column is degenerate");
  for (double& value : first) value /= first_norm;
  const double projection = second[0] * first[0] + second[1] * first[1] + second[2] * first[2];
  for (int i = 0; i < 3; ++i) second[i] -= projection * first[i];
  const double second_norm = std::sqrt(second[0] * second[0] + second[1] * second[1] + second[2] * second[2]);
  if (!(second_norm > 0.0)) return Fail(error, "root Rot6D second column is degenerate");
  for (double& value : second) value /= second_norm;
  const double third[3] = {
      first[1] * second[2] - first[2] * second[1],
      first[2] * second[0] - first[0] * second[2],
      first[0] * second[1] - first[1] * second[0]};
  for (int row = 0; row < 3; ++row) {
    m[row * 3 + 0] = first[row];
    m[row * 3 + 1] = second[row];
    m[row * 3 + 2] = third[row];
  }
  return true;
}

// q_out = R_c^T * R_row, with R_c the current row's yaw matrix.
void RelativeRotation(const double yaw_matrix[9], const double row[9], double out[9])
{
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) {
      double sum = 0.0;
      for (int k = 0; k < 3; ++k) sum += yaw_matrix[k * 3 + a] * row[k * 3 + b];
      out[a * 3 + b] = sum;
    }
}

// ---------------------------------------------------------------------------
// JSON helpers (the bundle emits plain JSON, which is a YAML subset)
// ---------------------------------------------------------------------------

bool ReadScalar(const YAML::Node& node, const std::string& where, double* value, std::string* error)
{
  if (!node || !node.IsScalar()) return Fail(error, where + " must be a number");
  try {
    *value = node.as<double>();
  } catch (const YAML::Exception&) {
    return Fail(error, where + " must be a number");
  }
  if (!std::isfinite(*value)) return Fail(error, where + " must be finite");
  return true;
}

bool ReadScalarSequence(const YAML::Node& node, std::size_t expected, const std::string& where,
                        std::vector<double>* out, std::string* error)
{
  if (!node || !node.IsSequence()) return Fail(error, where + " must be an array");
  if (node.size() != expected) {
    std::ostringstream text;
    text << where << " must have " << expected << " values, got " << node.size();
    return Fail(error, text.str());
  }
  out->assign(expected, 0.0);
  for (std::size_t i = 0; i < expected; ++i)
    if (!ReadScalar(node[i], where + "[" + std::to_string(i) + "]", &(*out)[i], error)) return false;
  return true;
}

bool SameCleanMask(const CleanMask& a, const CleanMask& b)
{
  return a.state_clean == b.state_clean && a.latent_clean == b.latent_clean;
}

void ApplyCleanMask(TokenWindow* tokens, const TokenWindow& clean, const CleanMask& mask)
{
  for (int row = 0; row < kWindowRows; ++row) {
    if (mask.state_clean[row])
      for (int col = 0; col < kStateDim; ++col) (*tokens)[row][col] = clean[row][col];
    if (mask.latent_clean[row])
      for (int col = 0; col < kLatentDim; ++col) (*tokens)[row][kStateDim + col] = clean[row][kStateDim + col];
  }
}

// ---------------------------------------------------------------------------
// ONNX Runtime signature helpers
// ---------------------------------------------------------------------------

const char* ElementTypeName(ONNXTensorElementDataType type)
{
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "float32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "int64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return "float64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return "int32";
    default: return "an unsupported element type";
  }
}

Ort::SessionOptions NumericSessionOptions(const OrtExecutionProviderConfig& provider = {})
{
  OrtSessionOptionsConfig config;
  config.intra_op_threads = 1;
  config.inter_op_threads = 1;
  config.graph_optimization_level = GraphOptimizationLevel::ORT_ENABLE_EXTENDED;
  config.execution_provider = provider;
  Ort::SessionOptions options;
  std::string error;
  if (!CreateOrtSessionOptions(config, &options, &error)) {
    throw Ort::Exception(std::string(error), ORT_FAIL);
  }
  return options;
}

/// Stage marker for a denoiser session that dies during construction.  Enabled only by X2_D5_DIAG,
/// so production logging is unchanged: the last stage names the step that never returned.
bool SessionStageDiagEnabled()
{
  return std::getenv("X2_D5_DIAG") != nullptr;
}

void SessionStageDiag(const char* stage)
{
  if (!SessionStageDiagEnabled()) return;
  std::fprintf(stderr, "[D5-session] %s\n", stage);
}

std::vector<std::string> SessionNames(Ort::Session& session, bool input)
{
  Ort::AllocatorWithDefaultOptions allocator;
  std::vector<std::string> names;
  const std::size_t count = input ? session.GetInputCount() : session.GetOutputCount();
  names.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    names.emplace_back(input ? session.GetInputNameAllocated(i, allocator).get()
                             : session.GetOutputNameAllocated(i, allocator).get());
  }
  return names;
}

// Every axis after the batch axis must be static and exact.  Axis zero may be dynamic or one.
bool CheckBatchTensor(Ort::Session& session, bool input, const std::string& name,
                      ONNXTensorElementDataType type, const std::vector<int64_t>& tail, std::string* error)
{
  const std::vector<std::string> names = SessionNames(session, input);
  const auto found = std::find(names.begin(), names.end(), name);
  if (found == names.end()) return Fail(error, "graph is missing " + std::string(input ? "input" : "output") + " '" + name + "'");
  const std::size_t index = static_cast<std::size_t>(found - names.begin());
  const Ort::TypeInfo info = input ? session.GetInputTypeInfo(index) : session.GetOutputTypeInfo(index);
  const auto tensor = info.GetTensorTypeAndShapeInfo();
  const std::string label = std::string(input ? "input '" : "output '") + name + "'";
  if (tensor.GetElementType() != type)
    return Fail(error, label + " must be " + ElementTypeName(type) + ", got " + ElementTypeName(tensor.GetElementType()));
  const std::vector<int64_t> shape = tensor.GetShape();
  if (shape.size() != tail.size() + 1) return Fail(error, label + " rank is unsupported");
  if (shape[0] != -1 && shape[0] != 1)
    return Fail(error, label + " batch axis must be dynamic (-1) or one");
  for (std::size_t i = 0; i < tail.size(); ++i) {
    if (shape[i + 1] != tail[i]) return Fail(error, label + " shape must be [batch," + std::to_string(tail[0]) + ",...] as declared");
  }
  return true;
}

bool ExactNames(const std::vector<std::string>& actual, const std::vector<std::string>& expected,
                const std::string& where, std::string* error)
{
  if (actual.size() != expected.size())
    return Fail(error, where + " count is unsupported");
  for (const std::string& name : expected)
    if (std::find(actual.begin(), actual.end(), name) == actual.end())
      return Fail(error, where + " is missing '" + name + "'");
  return true;
}

bool CopyFloatOutput(const Ort::Value& value, const std::vector<int64_t>& shape, const std::string& label,
                     float* destination, std::size_t count, std::string* error)
{
  if (!value.IsTensor()) return Fail(error, label + " is not a tensor");
  const auto info = value.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    return Fail(error, label + " is not float32");
  if (info.GetShape() != shape) return Fail(error, label + " has an unexpected shape");
  if (info.GetElementCount() != count) return Fail(error, label + " has an unexpected element count");
  const float* data = value.GetTensorData<float>();
  for (std::size_t i = 0; i < count; ++i)
    if (!std::isfinite(data[i])) return Fail(error, label + " contains non-finite values");
  std::memcpy(destination, data, count * sizeof(float));
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Statistics-only normalization
// ---------------------------------------------------------------------------

bool ParseStateLatentStats(const std::string& stats_json_bytes, StateLatentStats* stats, std::string* error)
{
  if (!stats) return Fail(error, "statistics output is null");
  if (stats_json_bytes.empty()) return Fail(error, "statistics JSON is empty");
  YAML::Node document;
  try {
    document = YAML::Load(stats_json_bytes);
  } catch (const YAML::Exception& exception) {
    return Fail(error, std::string("cannot parse statistics JSON: ") + exception.what());
  }
  if (!document.IsMap()) return Fail(error, "statistics JSON must be an object");
  static const std::set<std::string> kAllowed = {
      "state_mean", "state_std", "latent_mean", "latent_std", "statistics_sha256"};
  std::set<std::string> seen;
  for (const auto& item : document) {
    if (!item.first.IsScalar()) return Fail(error, "statistics JSON has a non-string key");
    const std::string key = item.first.as<std::string>();
    if (!seen.insert(key).second) return Fail(error, "statistics JSON duplicates key '" + key + "'");
    if (kAllowed.find(key) == kAllowed.end())
      return Fail(error, "statistics JSON has unknown key '" + key + "'");
  }
  if (seen.find("state_mean") == seen.end() || seen.find("state_std") == seen.end() ||
      seen.find("latent_mean") == seen.end() || seen.find("latent_std") == seen.end())
    return Fail(error, "statistics JSON is missing a required mean/std array");

  // Validate means/stds at source precision, then cast the accepted values to the frozen
  // float32 statistics interface.  Means need only be finite; stds must meet the source floor.
  std::vector<double> state_mean, state_std, latent_mean, latent_std;
  if (!ReadScalarSequence(document["state_mean"], kStateDim, "state_mean", &state_mean, error) ||
      !ReadScalarSequence(document["state_std"], kStateDim, "state_std", &state_std, error) ||
      !ReadScalarSequence(document["latent_mean"], kLatentDim, "latent_mean", &latent_mean, error) ||
      !ReadScalarSequence(document["latent_std"], kLatentDim, "latent_std", &latent_std, error))
    return false;
  for (const double value : state_std)
    if (value < kSourceStdFloor) return Fail(error, "state_std must be at least 1e-6");
  for (const double value : latent_std)
    if (value < kSourceStdFloor) return Fail(error, "latent_std must be at least 1e-6");
  StateLatentStats parsed;
  parsed.state.mean.assign(state_mean.begin(), state_mean.end());
  parsed.state.std.assign(state_std.begin(), state_std.end());
  parsed.latent.mean.assign(latent_mean.begin(), latent_mean.end());
  parsed.latent.std.assign(latent_std.begin(), latent_std.end());
  if (const YAML::Node digest = document["statistics_sha256"]) {
    if (!digest.IsScalar()) return Fail(error, "statistics_sha256 must be a string");
    parsed.statistics_sha256 = digest.as<std::string>();
  }
  parsed.state.valid = true;
  parsed.latent.valid = true;
  parsed.valid = true;
  *stats = std::move(parsed);
  return true;
}

// ---------------------------------------------------------------------------
// Hybrid window packing
// ---------------------------------------------------------------------------

CleanMask FrozenCleanMask()
{
  CleanMask mask;
  for (int row = 0; row <= kCurrentRow; ++row) mask.state_clean[row] = 1;
  for (int row = 0; row < kLatentHistoryRows; ++row) mask.latent_clean[row] = 1;
  return mask;
}

CleanMask FrozenUnknownHistoryCleanMask()
{
  CleanMask mask = FrozenCleanMask();
  for (int row = 0; row < kCurrentRow; ++row) mask.state_clean[row] = 0;
  for (int row = 0; row < kLatentHistoryRows; ++row) mask.latent_clean[row] = 0;
  return mask;
}

bool ValidateRequestCleanMask(const CleanMask& mask, DiffusionTaskMode mode, std::string* error,
                              bool allow_unknown_history)
{
  if (!IsSupportedGuidanceMode(mode))
    return Fail(error, "request guidance mode is not supported");
  for (int row = 0; row < kWindowRows; ++row) {
    if (mask.state_clean[row] > 1u || mask.latent_clean[row] > 1u)
      return Fail(error, "request clean mask is not a 0/1 mask");
  }
  // Classify the eight past rows of both blocks so the history-fill gate below can tell a fully
  // cleared prefix from a partly cleared one: the fill is classified structurally, not by whole-mask
  // equality, because a guided request also fixes future keyframe rows that say nothing about the
  // history.  A partly cleared prefix is deliberately permitted -- no training window held one, but
  // refusing it made the mode unobservable.  Do not re-add that refusal; measure instead.
  bool history_unknown = true;
  for (int row = 0; row < kCurrentRow; ++row) {
    if (mask.state_clean[row] != 0u || mask.latent_clean[row] != 0u) history_unknown = false;
  }
  if (history_unknown && !allow_unknown_history) {
    return Fail(error,
                "request clean mask clears the measured history rows; enable the history fill to "
                "send the training K=1000 level instead of packed rows");
  }
  // The current measured row stays clean under either fill: it conditions every request.
  if (mask.state_clean[kCurrentRow] == 0u)
    return Fail(error, "request clean mask clears a required measured state row");
  for (int row = kLatentHistoryRows; row < kWindowRows; ++row)
    if (mask.latent_clean[row] != 0u)
      return Fail(error, "request clean mask fixes a generated future latent row");
  if (mode == DiffusionTaskMode::UNGUIDED_CONTINUATION || mode == DiffusionTaskMode::VELOCITY_GUIDANCE) {
    for (int row = kCurrentRow + 1; row < kWindowRows; ++row)
      if (mask.state_clean[row] != 0u)
        return Fail(error, mode == DiffusionTaskMode::UNGUIDED_CONTINUATION
                               ? "the unguided request clean mask must be the frozen clean mask"
                               : "the velocity guidance request clean mask must be the frozen clean mask");
    return true;
  }
  // KEYFRAME_INPAINTING: complete future state rows may be fixed in addition to the frozen
  // measured rows.  Nothing else may differ, and no latent rule has been relaxed.
  return true;
}

struct HybridStatePacker::Impl
{
  StateLatentStats stats;
};

HybridStatePacker::HybridStatePacker() = default;
HybridStatePacker::~HybridStatePacker() = default;
HybridStatePacker::HybridStatePacker(HybridStatePacker&&) noexcept = default;
HybridStatePacker& HybridStatePacker::operator=(HybridStatePacker&&) noexcept = default;

bool HybridStatePacker::Init(const StateLatentStats& stats, std::string* error)
{
  if (!stats.valid || !stats.state.valid || !stats.latent.valid)
    return Fail(error, "state/latent statistics are not valid");
  if (stats.state.mean.size() != kStateDim || stats.state.std.size() != kStateDim)
    return Fail(error, "state statistics must have width 135");
  if (stats.latent.mean.size() != kLatentDim || stats.latent.std.size() != kLatentDim)
    return Fail(error, "latent statistics must have width 32");
  impl_ = std::make_unique<Impl>();
  impl_->stats = stats;
  return true;
}

const StateLatentStats& HybridStatePacker::Statistics() const
{
  static const StateLatentStats kUninitialized;
  return impl_ ? impl_->stats : kUninitialized;
}

bool HybridStatePacker::NormalizeState(const HybridState& state, HybridState* normalized, std::string* error) const
{
  if (!impl_) return Fail(error, "packer is not initialized");
  if (!normalized) return Fail(error, "normalized state output is null");
  const FeatureStats& stats = impl_->stats.state;
  for (int i = 0; i < kStateDim; ++i) {
    if (!std::isfinite(state[i])) return Fail(error, "state contains non-finite values");
    (*normalized)[i] = static_cast<float>((static_cast<double>(state[i]) - stats.mean[i]) / stats.std[i]);
  }
  return true;
}

bool HybridStatePacker::NormalizeLatent(const RawLatent& latent, RawLatent* normalized, std::string* error) const
{
  if (!impl_) return Fail(error, "packer is not initialized");
  if (!normalized) return Fail(error, "normalized latent output is null");
  const FeatureStats& stats = impl_->stats.latent;
  for (int i = 0; i < kLatentDim; ++i) {
    if (!std::isfinite(latent[i])) return Fail(error, "latent contains non-finite values");
    (*normalized)[i] = static_cast<float>((static_cast<double>(latent[i]) - stats.mean[i]) / stats.std[i]);
  }
  return true;
}

bool HybridStatePacker::DenormalizeLatent(const RawLatent& normalized, RawLatent* latent, std::string* error) const
{
  if (!impl_) return Fail(error, "packer is not initialized");
  if (!latent) return Fail(error, "latent output is null");
  const FeatureStats& stats = impl_->stats.latent;
  for (int i = 0; i < kLatentDim; ++i) {
    if (!std::isfinite(normalized[i])) return Fail(error, "normalized latent contains non-finite values");
    (*latent)[i] = static_cast<float>(static_cast<double>(normalized[i]) * stats.std[i] + stats.mean[i]);
  }
  return true;
}

bool HybridStatePacker::DenormalizeState(const HybridState& normalized, HybridState* state, std::string* error) const
{
  if (!impl_) return Fail(error, "packer is not initialized");
  if (!state) return Fail(error, "state output is null");
  const FeatureStats& stats = impl_->stats.state;
  for (int i = 0; i < kStateDim; ++i) {
    if (!std::isfinite(normalized[i])) return Fail(error, "normalized state contains non-finite values");
    (*state)[i] = static_cast<float>(static_cast<double>(normalized[i]) * stats.std[i] + stats.mean[i]);
  }
  return true;
}

bool HybridStatePacker::Pack(const WorldStateHistory& measured_states, const RawLatentHistory& latent_history,
                             const Conditioning& conditioning, HybridWindow* window, std::string* error,
                             const SyntheticRowMask* synthetic_rows,
                             HybridRebaseFrame* rebase_frame,
                             const HybridRebaseFrame* frozen_rebase) const
{
  if (!impl_ || !impl_->stats.valid) return Fail(error, "packer is not initialized");
  if (!window) return Fail(error, "hybrid window output is null");
  for (int i = 0; i < kConditioningDim; ++i)
    if (!std::isfinite(conditioning[i])) return Fail(error, "conditioning contains non-finite values");

  // Absent past rows carry no stated value at all: they are neither validated nor derived from
  // the caller's placeholder state.  The mask is the only input that decides this.
  const SyntheticRowMask no_synthetic = NoSyntheticRows();
  const SyntheticRowMask& synthetic = synthetic_rows != nullptr ? *synthetic_rows : no_synthetic;
  // The current row is the live measured state by construction: it can never be absent.  A mask
  // that marks it is an internal wiring error, not a legal window.
  if (synthetic[kCurrentRow] != 0) {
    return Fail(error, "the current row cannot be absent: it is the live measured state");
  }

  // Measured rows: validate finiteness and non-degenerate quaternions, and keep the current
  // row's root pose/twist that the world context and the rebase frame need.
  std::array<std::array<double, 3>, kStateHistoryRows> root_p{};
  std::array<std::array<double, 4>, kStateHistoryRows> root_q{};
  std::array<std::array<double, 3>, kStateHistoryRows> root_v{};
  for (int row = 0; row < kStateHistoryRows; ++row) {
    if (synthetic[row] != 0) continue;  // absent pair: no validation, zero-fill token below
    const WorldState& state = measured_states[row];
    for (int i = 0; i < 3; ++i) {
      root_p[row][i] = state.root_position[i];
      root_v[row][i] = state.root_linear_velocity[i];
    }
    for (int i = 0; i < 4; ++i) root_q[row][i] = state.root_quaternion_wxyz[i];
    if (!AllFinite(state.root_position.data(), 3) || !AllFinite(state.root_quaternion_wxyz.data(), 4) ||
        !AllFinite(state.root_linear_velocity.data(), 3) || !AllFinite(state.root_angular_velocity.data(), 3))
      return Fail(error, "measured state row " + std::to_string(row) + " has non-finite root values");
    double norm = 0.0;
    for (int i = 0; i < 4; ++i) norm += root_q[row][i] * root_q[row][i];
    if (!(std::sqrt(norm) >= 1e-12)) return Fail(error, "measured state row " + std::to_string(row) + " has a degenerate quaternion");
    for (int i = 0; i < 4; ++i) root_q[row][i] /= std::sqrt(norm);
    for (int body = 0; body < kBodyCount; ++body) {
      if (!AllFinite(state.body_positions[body].data(), 3) ||
          !AllFinite(state.body_linear_velocities[body].data(), 3))
        return Fail(error, "measured state row " + std::to_string(row) + " body " + std::to_string(body) + " has non-finite values");
    }
  }
  for (int row = 0; row < kLatentHistoryRows; ++row)
    if (!AllFinite(latent_history[row].data(), kLatentDim))
      return Fail(error, "raw latent history row " + std::to_string(row) + " has non-finite values");

  // Per-row rotations and the current row's yaw rebase.  An absent row contributes no
  // rotation: its token comes from the zero-fill rule, never from the placeholder state.
  std::array<std::array<double, 9>, kStateHistoryRows> rows{};
  std::array<double, kStateHistoryRows> yaws{};
  for (int row = 0; row < kStateHistoryRows; ++row) {
    if (synthetic[row] != 0) continue;
    QuaternionToMatrix(root_q[row].data(), rows[row].data());
    yaws[row] = std::atan2(rows[row][3], rows[row][0]);
  }
  const double center_yaw = yaws[kCurrentRow];

  // The frame every measured row and every guidance target row is packed against.  A frozen frame
  // comes from the caller instead of the current row: the same 135-D row then holds its root block
  // against that origin, which is what lets a row copied from one plan into the next keep it.
  HybridRebaseFrame rebase;
  if (frozen_rebase != nullptr) {
    rebase = *frozen_rebase;
  } else {
    for (int a = 0; a < 3; ++a) {
      rebase.position[a] = root_p[kCurrentRow][a];
      rebase.linear_velocity[a] = root_v[kCurrentRow][a];
    }
    rebase.yaw = center_yaw;
  }

  window->tokens = TokenWindow{};
  window->mask = FrozenCleanMask();
  // The context is the frame the tokens were packed against, so the retained world rows are the
  // rows of THIS window and an inversion cannot mix two frames.
  window->context = WorldFrameContext{};
  window->context.center_position = {static_cast<float>(rebase.position[0]), static_cast<float>(rebase.position[1]),
                                     static_cast<float>(rebase.position[2])};
  window->context.center_yaw = static_cast<float>(rebase.yaw);
  window->context.center_linear_velocity = {static_cast<float>(rebase.linear_velocity[0]),
                                            static_cast<float>(rebase.linear_velocity[1]),
                                            static_cast<float>(rebase.linear_velocity[2])};
  if (rebase_frame != nullptr) *rebase_frame = rebase;

  const FeatureStats& state_stats = impl_->stats.state;
  const FeatureStats& latent_stats = impl_->stats.latent;

  for (int row = 0; row < kStateHistoryRows; ++row) {
    if (synthetic[row] != 0) {
      // Absent pair: the token is the exact raw zero after the frozen normalization.  Nothing
      // is read from measured_states[row], so the caller's placeholder cannot leak in.
      for (int i = 0; i < kStateDim; ++i)
        window->tokens[row][i] = static_cast<float>((0.0 - state_stats.mean[i]) / state_stats.std[i]);
      continue;
    }
    // Measured and guidance target rows share one packing implementation, so they can never
    // disagree about the world-to-hybrid convention.
    HybridState normalized_row;
    if (!NormalizeWorldStateRow(measured_states[row], rebase, &normalized_row, error)) return false;
    for (int i = 0; i < kStateDim; ++i) window->tokens[row][i] = normalized_row[i];
    window->context.root_positions[row] = {static_cast<float>(root_p[row][0]), static_cast<float>(root_p[row][1]),
                                           static_cast<float>(root_p[row][2])};
    window->context.root_linear_velocities[row] = {static_cast<float>(root_v[row][0]), static_cast<float>(root_v[row][1]),
                                                   static_cast<float>(root_v[row][2])};
    window->context.root_yaws[row] = static_cast<float>(yaws[row]);
  }
  for (int row = 0; row < kLatentHistoryRows; ++row) {
    if (synthetic[row] != 0) {
      for (int i = 0; i < kLatentDim; ++i)
        window->tokens[row][kStateDim + i] =
            static_cast<float>((0.0 - latent_stats.mean[i]) / latent_stats.std[i]);
      continue;
    }
    for (int i = 0; i < kLatentDim; ++i) {
      const double raw = latent_history[row][i];
      window->tokens[row][kStateDim + i] =
          static_cast<float>((raw - latent_stats.mean[i]) / latent_stats.std[i]);
    }
  }
  return true;
}

bool HybridStatePacker::NormalizeWorldStateRow(const WorldState& row, const HybridRebaseFrame& rebase,
                                               HybridState* normalized, std::string* error) const
{
  if (!impl_ || !impl_->stats.valid) return Fail(error, "packer is not initialized");
  if (normalized == nullptr) return Fail(error, "normalized row output is null");
  if (!std::isfinite(rebase.yaw)) return Fail(error, "the rebase yaw is not finite");
  for (int i = 0; i < 3; ++i)
    if (!std::isfinite(rebase.position[i]) || !std::isfinite(rebase.linear_velocity[i]))
      return Fail(error, "the rebase frame is not finite");
  // Measured-row rules: every value finite and the root quaternion non-degenerate.  The
  // normalized quaternion feeds both rotation matrices below.
  if (!AllFinite(row.root_position.data(), 3) || !AllFinite(row.root_quaternion_wxyz.data(), 4) ||
      !AllFinite(row.root_linear_velocity.data(), 3) || !AllFinite(row.root_angular_velocity.data(), 3))
    return Fail(error, "state row has non-finite root values");
  double root_q[4];
  for (int i = 0; i < 4; ++i) root_q[i] = row.root_quaternion_wxyz[i];
  double norm = 0.0;
  for (int i = 0; i < 4; ++i) norm += root_q[i] * root_q[i];
  if (!(std::sqrt(norm) >= 1e-12)) return Fail(error, "state row has a degenerate quaternion");
  for (int i = 0; i < 4; ++i) root_q[i] /= std::sqrt(norm);
  for (int body = 0; body < kBodyCount; ++body) {
    if (!AllFinite(row.body_positions[body].data(), 3) ||
        !AllFinite(row.body_linear_velocities[body].data(), 3))
      return Fail(error, "state row body " + std::to_string(body) + " has non-finite values");
  }

  double row_r[9];
  QuaternionToMatrix(root_q, row_r);
  const double row_yaw = std::atan2(row_r[3], row_r[0]);
  double center_r[9];
  YawToMatrix(rebase.yaw, center_r);
  // The raw hybrid stays float64: it is only rounded to float32 in the final normalized token.
  // Rounding it first would divide the float32 rounding by a std as small as 1e-6 and amplify
  // it 1e6x, which differs from the float64 Python pipeline.
  std::array<double, kStateDim> hybrid{};
  // Root position/velocity: subtract the current row, rotate by the current row's yaw.
  for (int a = 0; a < 3; ++a) {
    double position = 0.0, velocity = 0.0, angular = 0.0;
    for (int k = 0; k < 3; ++k) {
      position += center_r[k * 3 + a] * (row.root_position[k] - rebase.position[k]);
      velocity += center_r[k * 3 + a] * (row.root_linear_velocity[k] - rebase.linear_velocity[k]);
      angular += center_r[k * 3 + a] * row.root_angular_velocity[k];
    }
    hybrid[a] = position;
    hybrid[9 + a] = velocity;
    hybrid[12 + a] = angular;
  }
  double relative[9];
  RelativeRotation(center_r, row_r, relative);
  hybrid[3] = relative[0];
  hybrid[4] = relative[3];
  hybrid[5] = relative[6];
  hybrid[6] = relative[1];
  hybrid[7] = relative[4];
  hybrid[8] = relative[7];
  // Body blocks: subtract the SAME row's root, then rotate by that row's own yaw.  The subtraction
  // is float64 (the source values are promoted first), exactly as the measured-row packing has
  // always done it; subtracting in float32 first would round differently.
  double yaw_matrix[9];
  YawToMatrix(row_yaw, yaw_matrix);
  for (int body = 0; body < kBodyCount; ++body) {
    for (int a = 0; a < 3; ++a) {
      double position = 0.0, velocity = 0.0;
      for (int k = 0; k < 3; ++k) {
        const double body_offset = static_cast<double>(row.body_positions[body][k]) -
                                   static_cast<double>(row.root_position[k]);
        const double velocity_offset = static_cast<double>(row.body_linear_velocities[body][k]) -
                                       static_cast<double>(row.root_linear_velocity[k]);
        position += yaw_matrix[k * 3 + a] * body_offset;
        velocity += yaw_matrix[k * 3 + a] * velocity_offset;
      }
      hybrid[15 + 3 * body + a] = position;
      hybrid[75 + 3 * body + a] = velocity;
    }
  }
  const FeatureStats& stats = impl_->stats.state;
  for (int i = 0; i < kStateDim; ++i)
    (*normalized)[i] = static_cast<float>((hybrid[i] - stats.mean[i]) / stats.std[i]);
  return true;
}

bool HybridStatePacker::HybridToWorld(const HybridState& hybrid, const WorldFrameContext& context,
                                      WorldState* out, std::string* error) const
{
  if (!impl_) return Fail(error, "packer is not initialized");
  if (!out) return Fail(error, "world state output is null");
  if (!AllFinite(hybrid.data(), kStateDim)) return Fail(error, "hybrid state contains non-finite values");
  if (!std::isfinite(context.center_yaw) || !std::isfinite(context.root_yaws[kCurrentRow]))
    return Fail(error, "world frame context is not finite");

  // The single-row signature has no row index, so this inverts the CURRENT row (kCurrentRow) with the
  // yaw that defined the rebase; for a packed window that row's own yaw IS center_yaw.  A cost that
  // needs another row inverts its own (hybrid, yaw) pair.
  double center_r[9];
  YawToMatrix(context.center_yaw, center_r);
  double relative[9];
  if (!Rot6DToMatrix(&hybrid[3], relative, error)) return false;
  double row_r[9];
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) {
      double sum = 0.0;
      for (int k = 0; k < 3; ++k) sum += center_r[a * 3 + k] * relative[k * 3 + b];
      row_r[a * 3 + b] = sum;
    }
  double row_q[4];
  MatrixToQuaternion(row_r, row_q);
  WorldState state;
  for (int a = 0; a < 3; ++a) {
    double position = context.center_position[a], velocity = context.center_linear_velocity[a], angular = 0.0;
    for (int k = 0; k < 3; ++k) {
      position += center_r[a * 3 + k] * hybrid[k];
      velocity += center_r[a * 3 + k] * hybrid[9 + k];
      angular += center_r[a * 3 + k] * hybrid[12 + k];
    }
    state.root_position[a] = static_cast<float>(position);
    state.root_linear_velocity[a] = static_cast<float>(velocity);
    state.root_angular_velocity[a] = static_cast<float>(angular);
  }
  for (int i = 0; i < 4; ++i) state.root_quaternion_wxyz[i] = static_cast<float>(row_q[i]);
  double row_yaw_matrix[9];
  YawToMatrix(context.root_yaws[kCurrentRow], row_yaw_matrix);
  for (int body = 0; body < kBodyCount; ++body) {
    for (int a = 0; a < 3; ++a) {
      double position = state.root_position[a], velocity = state.root_linear_velocity[a];
      for (int k = 0; k < 3; ++k) {
        position += row_yaw_matrix[a * 3 + k] * hybrid[15 + 3 * body + k];
        velocity += row_yaw_matrix[a * 3 + k] * hybrid[75 + 3 * body + k];
      }
      state.body_positions[body][a] = static_cast<float>(position);
      state.body_linear_velocities[body][a] = static_cast<float>(velocity);
    }
  }
  *out = state;
  return true;
}

// ---------------------------------------------------------------------------
// Frozen schedule and DDIM sampler
// ---------------------------------------------------------------------------

bool BuildFrozenSchedule(const std::array<float, kScheduleLevels>& alpha_bar, DiffusionSchedule* schedule,
                         std::string* error)
{
  if (!schedule) return Fail(error, "schedule output is null");
  if (!std::isfinite(alpha_bar[0]) || alpha_bar[0] != 1.0f)
    return Fail(error, "alpha_bar[0] must be exactly 1.0");
  for (int i = 1; i < kScheduleLevels; ++i) {
    const float value = alpha_bar[i];
    if (!std::isfinite(value)) return Fail(error, "alpha_bar contains non-finite values");
    if (!(value > 0.0f) || !(value < 1.0f)) return Fail(error, "alpha_bar must lie strictly inside (0, 1)");
    if (!(value < alpha_bar[i - 1])) return Fail(error, "alpha_bar must be strictly decreasing");
  }
  DiffusionSchedule built;
  built.alpha_bar = alpha_bar;
  for (int i = 0; i < kDdimUpdates; ++i) {
    built.source_levels[i] = 1000 - 50 * i;
    built.destination_levels[i] = 950 - 50 * i;
  }
  if (built.source_levels[0] != 1000 || built.source_levels[kDdimUpdates - 1] != 50 ||
      built.destination_levels[0] != 950 || built.destination_levels[kDdimUpdates - 1] != 0)
    return Fail(error, "frozen inference grid is malformed");
  built.valid = true;
  *schedule = built;
  return true;
}

bool RunDenoiserWarmCall(const DenoiserCall& denoiser, std::string* error)
{
  if (!denoiser) return Fail(error, "denoiser callback is empty");
  const TokenWindow zeros{};
  const StepIds step_ids{};
  TokenWindow prediction{};
  if (!denoiser(zeros, step_ids, &prediction, error)) {
    if (error != nullptr && error->empty()) *error = "denoiser warm call failed";
    return false;
  }
  if (!AllFinite(&prediction[0][0], static_cast<std::size_t>(kWindowRows) * kTokenDim))
    return Fail(error, "denoiser warm call returned non-finite tokens");
  if (error != nullptr) error->clear();
  return true;
}

bool RunDdimSampler(const DenoiserCall& denoiser, const DiffusionSchedule& schedule,
                    const SamplerConditions& conditions, const TokenWindow& initial_noise,
                    TokenWindow* tokens_out, DdimDiagnostics* diagnostics, std::string* error)
{
  if (!schedule.valid) return Fail(error, "schedule is not valid");
  if (!denoiser) return Fail(error, "denoiser callback is empty");
  if (!tokens_out) return Fail(error, "token output is null");
  if (!AllFinite(&conditions.clean_tokens[0][0], static_cast<std::size_t>(kWindowRows) * kTokenDim))
    return Fail(error, "clean tokens contain non-finite values");
  if (!AllFinite(&initial_noise[0][0], static_cast<std::size_t>(kWindowRows) * kTokenDim))
    return Fail(error, "initial noise contains non-finite values");
  // The request's own mask decides every fixed entry: measured rows stay fixed, a future latent row can
  // never be fixed, and only a keyframe request may fix a future state row.  Both frozen shapes pass.
  if (!ValidateRequestCleanMask(conditions.clean_mask, conditions.task_mode, error,
                                /*allow_unknown_history=*/true))
    return false;
  // The grid is frozen: 1000 -> 950 -> ... -> 50 -> 0, 20 deterministic x0 jumps.
  for (int update = 0; update < kDdimUpdates; ++update) {
    if (schedule.source_levels[update] != 1000 - 50 * update ||
        schedule.destination_levels[update] != 950 - 50 * update)
      return Fail(error, "schedule update grid is not the frozen 20-jump grid");
  }

  TokenWindow sample = initial_noise;
  ApplyCleanMask(&sample, conditions.clean_tokens, conditions.clean_mask);
  DdimDiagnostics diag;
  for (int update = 0; update < kDdimUpdates; ++update) {
    const int source = schedule.source_levels[update];
    const int destination = schedule.destination_levels[update];
    if (source <= destination) return Fail(error, "DDIM update requires source > destination");
    if (source <= 0) return Fail(error, "the denoiser must never be called at level zero");
    if (source >= kScheduleLevels || destination < 0) return Fail(error, "DDIM levels are outside the schedule");
    StepIds step_ids{};
    for (int row = 0; row < kWindowRows; ++row) {
      step_ids[row][0] = conditions.clean_mask.state_clean[row] ? 0 : source;
      step_ids[row][1] = conditions.clean_mask.latent_clean[row] ? 0 : source;
    }
    TokenWindow x0_hat{};
    if (!denoiser(sample, step_ids, &x0_hat, error)) {
      if (error && error->empty()) *error = "denoiser call failed at level " + std::to_string(source);
      return false;
    }
    if (!AllFinite(&x0_hat[0][0], static_cast<std::size_t>(kWindowRows) * kTokenDim))
      return Fail(error, "denoiser returned non-finite tokens at level " + std::to_string(source));
    diag.source_ids_seen[update] = source;
    ++diag.denoiser_calls;

    // Root-velocity guidance: clean fixed rows, one clipped closed-form x0 update, then the frozen jump.
    if (conditions.velocity_guidance.active) {
      ApplyCleanMask(&x0_hat, conditions.clean_tokens, conditions.clean_mask);
      if (!ApplyVelocityGuidanceUpdate(&x0_hat, conditions.clean_mask, conditions.velocity_guidance,
                                       DdimGuidanceSigmaSquared(schedule.alpha_bar, source),
                                       conditions.velocity_guidance.gradient_clip_norm, nullptr,
                                       error))
        return false;
    }

    TokenWindow jumped{};
    if (destination == 0) {
      jumped = x0_hat;
    } else {
      // Frozen source behaviour: mjlab ddim_jump evaluates in the sample dtype (float32).
      // Computing in float64 here would round differently and diverge from the Python oracle.
      const float alpha_source = schedule.alpha_bar[source];
      const float alpha_destination = schedule.alpha_bar[destination];
      const float source_noise = std::sqrt(1.0f - alpha_source);
      if (!(source_noise > 0.0f)) return Fail(error, "alpha_bar at the source level leaves no noise");
      const float source_signal = std::sqrt(alpha_source);
      const float destination_signal = std::sqrt(alpha_destination);
      const float destination_noise = std::sqrt(1.0f - alpha_destination);
      for (int row = 0; row < kWindowRows; ++row)
        for (int col = 0; col < kTokenDim; ++col) {
          const float epsilon = (sample[row][col] - source_signal * x0_hat[row][col]) / source_noise;
          jumped[row][col] = destination_signal * x0_hat[row][col] + destination_noise * epsilon;
        }
    }
    sample = jumped;
    ApplyCleanMask(&sample, conditions.clean_tokens, conditions.clean_mask);
    ++diag.jumps;
  }
  diag.final_index = 0;
  *tokens_out = sample;
  if (diagnostics) *diagnostics = diag;
  return true;
}

// ---------------------------------------------------------------------------
// Flow-matching (x0 Euler) sampler
// ---------------------------------------------------------------------------
//
// The grid types live inline in diffusion_flow_grid.h; only the sampler is defined here.

bool RunEulerFlowSampler(const DenoiserCall& denoiser, const FlowGrid& grid,
                         const SamplerConditions& conditions, const TokenWindow& initial_noise,
                         TokenWindow* tokens_out, FlowDiagnostics* diagnostics, std::string* error)
{
  if (!grid.valid) return Fail(error, "flow grid is not valid");
  if (!denoiser) return Fail(error, "denoiser callback is empty");
  if (!tokens_out) return Fail(error, "token output is null");
  // Re-validate the ladder: a structurally plausible but malformed grid is refused before any call.
  if (grid.steps < 1 || grid.steps > kMaxFlowUpdates)
    return Fail(error, "flow grid step count is outside the frozen bound");
  if (grid.max_level < 1 || grid.max_level > kScheduleLevels - 1)
    return Fail(error, "the flow process max level is outside the frozen range");
  if (grid.levels[0] != grid.max_level)
    return Fail(error, "the flow grid must start at the process max level");
  if (grid.levels[grid.steps] != 0)
    return Fail(error, "the flow grid must end at level zero");
  for (int i = 1; i <= grid.steps; ++i) {
    if (grid.levels[i] >= grid.levels[i - 1])
      return Fail(error, "the flow grid must be strictly descending and distinct");
  }
  if (!AllFinite(&conditions.clean_tokens[0][0], static_cast<std::size_t>(kWindowRows) * kTokenDim))
    return Fail(error, "clean tokens contain non-finite values");
  if (!AllFinite(&initial_noise[0][0], static_cast<std::size_t>(kWindowRows) * kTokenDim))
    return Fail(error, "initial noise contains non-finite values");
  // Same mask rule and call as the DDIM sampler: the request's own mask decides every fixed entry.
  if (!ValidateRequestCleanMask(conditions.clean_mask, conditions.task_mode, error,
                                /*allow_unknown_history=*/true))
    return false;

  TokenWindow sample = initial_noise;
  ApplyCleanMask(&sample, conditions.clean_tokens, conditions.clean_mask);
  FlowDiagnostics diag;
  const float scale = static_cast<float>(grid.max_level);
  for (int update = 0; update < grid.steps; ++update) {
    const int source = grid.levels[update];
    const int destination = grid.levels[update + 1];
    // Defence-in-depth, not a reachable refusal: the pre-loop ladder validation above already
    // guarantees both conditions; the branches stay for a caller that bypasses it.  No test hits them.
    if (source <= 0) return Fail(error, "the denoiser must never be called at source level 0");
    if (destination >= source)
      return Fail(error, "flow updates must descend: destination level must be below source level");
    StepIds step_ids{};
    for (int row = 0; row < kWindowRows; ++row) {
      step_ids[row][0] = conditions.clean_mask.state_clean[row] ? 0 : source;
      step_ids[row][1] = conditions.clean_mask.latent_clean[row] ? 0 : source;
    }
    TokenWindow x0_hat{};
    if (!denoiser(sample, step_ids, &x0_hat, error)) {
      if (error && error->empty()) *error = "denoiser call failed at level " + std::to_string(source);
      return false;
    }
    if (!AllFinite(&x0_hat[0][0], static_cast<std::size_t>(kWindowRows) * kTokenDim))
      return Fail(error, "denoiser returned non-finite tokens at level " + std::to_string(source));
    diag.source_ids_seen[update] = source;
    ++diag.denoiser_calls;

    // Same seam as the DDIM sampler, before the frozen flow step written below.
    if (conditions.velocity_guidance.active) {
      ApplyCleanMask(&x0_hat, conditions.clean_tokens, conditions.clean_mask);
      if (!ApplyVelocityGuidanceUpdate(&x0_hat, conditions.clean_mask, conditions.velocity_guidance,
                                       FlowGuidanceSigmaSquared(source, grid.max_level),
                                       conditions.velocity_guidance.gradient_clip_norm, nullptr,
                                       error))
        return false;
    }

    // Frozen source behaviour (mjlab `euler_x0_update`): two separate divisions by the same scale,
    // in the float32 sample dtype.  Do not fold them into `destination / source` and do not add a
    // `destination == 0` special case: the ratio is exactly zero there, so the general expression
    // already returns `x0_hat` exactly.  The DDIM-only special case stays where it is.
    const float ratio =
        (static_cast<float>(destination) / scale) / (static_cast<float>(source) / scale);
    TokenWindow stepped{};
    for (int row = 0; row < kWindowRows; ++row)
      for (int col = 0; col < kTokenDim; ++col)
        stepped[row][col] = ratio * sample[row][col] + (1.0f - ratio) * x0_hat[row][col];
    sample = stepped;
    ApplyCleanMask(&sample, conditions.clean_tokens, conditions.clean_mask);
    ++diag.updates;
  }
  diag.method = SamplerMethod::EULER_X0;
  diag.final_level = grid.levels[grid.steps];
  *tokens_out = sample;
  if (diagnostics) *diagnostics = diag;
  return true;
}

// ---------------------------------------------------------------------------
// CPU ONNX Runtime model wrappers
// ---------------------------------------------------------------------------

struct DenoiserModel::Impl
{
  Ort::Env env;
  Ort::Session session;

  explicit Impl(const std::vector<unsigned char>& bytes, const OrtExecutionProviderConfig& provider)
      : env(ORT_LOGGING_LEVEL_WARNING, "x2_d5_denoiser"),
        session(env, bytes.data(), bytes.size(), NumericSessionOptions(provider)) {}
};

DenoiserModel::DenoiserModel() = default;
DenoiserModel::~DenoiserModel() = default;
DenoiserModel::DenoiserModel(DenoiserModel&&) noexcept = default;
DenoiserModel& DenoiserModel::operator=(DenoiserModel&&) noexcept = default;

std::unique_ptr<DenoiserModel> DenoiserModel::CreateFromBytes(const std::vector<unsigned char>& onnx_bytes,
                                                              std::string* error)
{
  return CreateFromBytes(onnx_bytes, OrtExecutionProviderConfig{}, error);
}

std::unique_ptr<DenoiserModel> DenoiserModel::CreateFromBytes(
    const std::vector<unsigned char>& onnx_bytes, const OrtExecutionProviderConfig& provider,
    std::string* error)
{
  if (onnx_bytes.empty()) {
    Fail(error, "denoiser ONNX bytes are empty");
    return nullptr;
  }
  std::unique_ptr<DenoiserModel> model(new DenoiserModel());
  SessionStageDiag("constructing session");
  try {
    model->impl_ = std::make_unique<Impl>(onnx_bytes, provider);
  } catch (const Ort::Exception& exception) {
    Fail(error, std::string("denoiser ONNX load failed: ") + exception.what());
    return nullptr;
  }
  Ort::Session& session = model->impl_->session;
  SessionStageDiag("session constructed; reading names");
  const std::vector<std::string> inputs = SessionNames(session, true);
  const std::vector<std::string> outputs = SessionNames(session, false);
  SessionStageDiag("names read; checking contracts");
  if (!ExactNames(inputs, {"noisy_tokens", "step_ids"}, "denoiser inputs", error) ||
      !ExactNames(outputs, {"x0_hat"}, "denoiser outputs", error) ||
      !CheckBatchTensor(session, true, "noisy_tokens", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {41, 167}, error) ||
      !CheckBatchTensor(session, true, "step_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {41, 2}, error) ||
      !CheckBatchTensor(session, false, "x0_hat", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {41, 167}, error)) {
    return nullptr;
  }
  SessionStageDiag("contracts checked; verifying provider");
  if (!VerifyOrtSessionProvider(session, provider, error)) return nullptr;
  SessionStageDiag("provider verified");
  return model;
}

bool DenoiserModel::Run(const TokenWindow& tokens, const StepIds& step_ids, TokenWindow* x0_hat,
                        std::string* error) const
{
  if (!impl_) return Fail(error, "denoiser session is not loaded");
  if (!x0_hat) return Fail(error, "denoiser output is null");
  const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  int64_t token_shape[3] = {1, kWindowRows, kTokenDim};
  int64_t step_shape[3] = {1, kWindowRows, 2};
  std::array<Ort::Value, 2> inputs = {
      Ort::Value::CreateTensor<float>(memory, const_cast<float*>(&tokens[0][0]),
                                      static_cast<std::size_t>(kWindowRows) * kTokenDim, token_shape, 3),
      Ort::Value::CreateTensor<int64_t>(memory, const_cast<std::int64_t*>(&step_ids[0][0]),
                                        static_cast<std::size_t>(kWindowRows) * 2, step_shape, 3)};
  const char* input_names[] = {"noisy_tokens", "step_ids"};
  const char* output_names[] = {"x0_hat"};
  try {
    auto outputs = impl_->session.Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(),
                                      output_names, 1);
    if (outputs.size() != 1)
      return Fail(error, "denoiser returned an unexpected number of outputs");
    return CopyFloatOutput(outputs[0], {1, kWindowRows, kTokenDim}, "denoiser x0_hat", &(*x0_hat)[0][0],
                           static_cast<std::size_t>(kWindowRows) * kTokenDim, error);
  } catch (const Ort::Exception& exception) {
    return Fail(error, std::string("denoiser inference failed: ") + exception.what());
  }
}

struct DecoderModel::Impl
{
  Ort::Env env;
  Ort::Session session;

  explicit Impl(const std::vector<unsigned char>& bytes)
      : env(ORT_LOGGING_LEVEL_WARNING, "x2_d5_decoder"),
        session(env, bytes.data(), bytes.size(), NumericSessionOptions()) {}
};

DecoderModel::DecoderModel() = default;
DecoderModel::~DecoderModel() = default;
DecoderModel::DecoderModel(DecoderModel&&) noexcept = default;
DecoderModel& DecoderModel::operator=(DecoderModel&&) noexcept = default;

std::unique_ptr<DecoderModel> DecoderModel::CreateFromBytes(const std::vector<unsigned char>& onnx_bytes,
                                                            std::string* error)
{
  if (onnx_bytes.empty()) {
    Fail(error, "decoder ONNX bytes are empty");
    return nullptr;
  }
  std::unique_ptr<DecoderModel> model(new DecoderModel());
  try {
    model->impl_ = std::make_unique<Impl>(onnx_bytes);
  } catch (const Ort::Exception& exception) {
    Fail(error, std::string("decoder ONNX load failed: ") + exception.what());
    return nullptr;
  }
  Ort::Session& session = model->impl_->session;
  const std::vector<std::string> inputs = SessionNames(session, true);
  const std::vector<std::string> outputs = SessionNames(session, false);
  if (!ExactNames(inputs, {"latent", "conditioning"}, "decoder inputs", error) ||
      !ExactNames(outputs, {"action"}, "decoder outputs", error) ||
      !CheckBatchTensor(session, true, "latent", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {kLatentDim}, error) ||
      !CheckBatchTensor(session, true, "conditioning", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {kConditioningDim}, error) ||
      !CheckBatchTensor(session, false, "action", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {kActionDim}, error)) {
    return nullptr;
  }
  return model;
}

bool DecoderModel::Run(const RawLatent& latent, const Conditioning& conditioning, Action* action,
                       std::string* error) const
{
  if (!impl_) return Fail(error, "decoder session is not loaded");
  if (!action) return Fail(error, "decoder output is null");
  const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  int64_t latent_shape[2] = {1, kLatentDim};
  int64_t conditioning_shape[2] = {1, kConditioningDim};
  std::array<Ort::Value, 2> inputs = {
      Ort::Value::CreateTensor<float>(memory, const_cast<float*>(latent.data()), kLatentDim, latent_shape, 2),
      Ort::Value::CreateTensor<float>(memory, const_cast<float*>(conditioning.data()), kConditioningDim,
                                      conditioning_shape, 2)};
  const char* input_names[] = {"latent", "conditioning"};
  const char* output_names[] = {"action"};
  try {
    auto outputs = impl_->session.Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(),
                                      output_names, 1);
    if (outputs.size() != 1)
      return Fail(error, "decoder returned an unexpected number of outputs");
    return CopyFloatOutput(outputs[0], {1, kActionDim}, "decoder action", action->data(), kActionDim, error);
  } catch (const Ort::Exception& exception) {
    return Fail(error, std::string("decoder inference failed: ") + exception.what());
  }
}

struct BootstrapEncoderModel::Impl
{
  Ort::Env env;
  Ort::Session session;
  std::size_t reference_dim{0};  ///< the graph's declared input width, equal to the contract's
  Impl(const std::vector<unsigned char>& bytes, std::size_t width)
      : env(ORT_LOGGING_LEVEL_WARNING, "x2_d5_bootstrap_encoder"),
        session(env, bytes.data(), bytes.size(), NumericSessionOptions()), reference_dim(width) {}
};

BootstrapEncoderModel::BootstrapEncoderModel() = default;
BootstrapEncoderModel::~BootstrapEncoderModel() = default;
BootstrapEncoderModel::BootstrapEncoderModel(BootstrapEncoderModel&&) noexcept = default;
BootstrapEncoderModel& BootstrapEncoderModel::operator=(BootstrapEncoderModel&&) noexcept = default;

std::unique_ptr<BootstrapEncoderModel> BootstrapEncoderModel::CreateFromBytes(
    const std::vector<unsigned char>& onnx_bytes, int reference_dim, std::string* error)
{
  if (onnx_bytes.empty() || reference_dim <= 0 || reference_dim > kBootstrapEncoderInputCapacity) {
    Fail(error, onnx_bytes.empty() ? "bootstrap encoder ONNX bytes are empty"
                                   : "bootstrap encoder reference width exceeds the staging capacity");
    return nullptr;
  }
  std::unique_ptr<BootstrapEncoderModel> model(new BootstrapEncoderModel());
  try {
    model->impl_ = std::make_unique<Impl>(onnx_bytes, static_cast<std::size_t>(reference_dim));
  } catch (const Ort::Exception& exception) {
    Fail(error, std::string("bootstrap encoder ONNX load failed: ") + exception.what());
    return nullptr;
  }
  Ort::Session& session = model->impl_->session;
  const std::vector<std::string> inputs = SessionNames(session, true);
  const std::vector<std::string> outputs = SessionNames(session, false);
  // The one width binding, and the only place the encoder graph and the loaded contract are
  // compared: the graph's reference columns must equal the contract's declared reference_dim.
  if (!ExactNames(inputs, {"reference"}, "bootstrap encoder inputs", error) ||
      !ExactNames(outputs, {"latent"}, "bootstrap encoder outputs", error) ||
      !CheckBatchTensor(session, true, "reference", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {reference_dim}, error) ||
      !CheckBatchTensor(session, false, "latent", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {kLatentDim}, error)) {
    if (error != nullptr) *error += " (contract reference_dim " + std::to_string(reference_dim) + ")";
    return nullptr;
  }
  return model;
}

bool BootstrapEncoderModel::Encode(const BootstrapEncoderInput& reference, std::size_t reference_width,
                                   RawLatent* latent, std::string* error) const
{
  if (!impl_) return Fail(error, "bootstrap encoder session is not loaded");
  if (!latent) return Fail(error, "bootstrap encoder output is null");
  if (reference_width != impl_->reference_dim) return Fail(error, "bootstrap encoder reference width disagrees with the loaded graph");
  const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  int64_t shape[2] = {1, static_cast<int64_t>(reference_width)};
  std::array<Ort::Value, 1> inputs = {Ort::Value::CreateTensor<float>(
      memory, const_cast<float*>(reference.data()), reference_width, shape, 2)};
  const char* input_names[] = {"reference"};
  const char* output_names[] = {"latent"};
  try {
    auto outputs = impl_->session.Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(),
                                      output_names, 1);
    if (outputs.size() != 1)
      return Fail(error, "bootstrap encoder returned an unexpected number of outputs");
    return CopyFloatOutput(outputs[0], {1, kLatentDim}, "bootstrap encoder latent", latent->data(), kLatentDim,
                           error);
  } catch (const Ort::Exception& exception) {
    return Fail(error, std::string("bootstrap encoder inference failed: ") + exception.what());
  }
}

DenoiserFactory MakeOrtDenoiserFactory(const OrtExecutionProviderConfig& provider)
{
  return [provider](const std::vector<unsigned char>& onnx_bytes, DenoiserCall* out,
                    std::string* error) {
    if (!out) return Fail(error, "denoiser factory output is null");
    std::shared_ptr<DenoiserModel> model = DenoiserModel::CreateFromBytes(onnx_bytes, provider, error);
    if (!model) return false;
    *out = [model](const TokenWindow& tokens, const StepIds& step_ids, TokenWindow* x0_hat,
                   std::string* call_error) {
      return model->Run(tokens, step_ids, x0_hat, call_error);
    };
    return true;
  };
}

DenoiserFactory MakeOrtDenoiserFactory()
{
  return MakeOrtDenoiserFactory(OrtExecutionProviderConfig{});
}

}  // namespace x2::d5
