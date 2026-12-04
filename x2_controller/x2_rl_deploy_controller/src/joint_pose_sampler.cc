// Bounded x0 Euler sampling and the ONNX Runtime denoiser wrapper for the joint-pose family.
//
// Two helpers below are copies of file-local code in `diffusion_numerics.cc`, which is frozen for
// this lane: `JointPoseSessionOptions` (one intra/inter-op thread, extended graph optimisation,
// controller-selected provider) and the four session-contract readers.  The copies stay local on
// purpose; extracting them would edit a frozen unit.

#include "x2_rl_deploy_controller/joint_pose_sampler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>

#include <onnxruntime_cxx_api.h>

#include "x2_rl_deploy_controller/detail/numeric_checks.h"
#include "x2_rl_deploy_controller/ort_session_options.h"

namespace x2::joint_pose
{
namespace
{
using x2::detail::AllFinite;

bool Fail(std::string *error, const std::string &text)
{
  if (error) *error = text;
  return false;
}

// A denoiser session with one intra-op and one inter-op thread, extended graph optimisation and
// the controller-selected execution provider.  Copied from `diffusion_numerics.cc`, whose helper
// is file-local and frozen.
Ort::SessionOptions JointPoseSessionOptions(const OrtExecutionProviderConfig &provider)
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

std::vector<std::string> SessionNames(Ort::Session &session, bool input)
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

bool ExactNames(const std::vector<std::string> &actual, const std::vector<std::string> &expected,
                const std::string &where, std::string *error)
{
  if (actual.size() != expected.size()) return Fail(error, where + " count is unsupported");
  for (const std::string &name : expected) {
    if (std::find(actual.begin(), actual.end(), name) == actual.end()) {
      return Fail(error, where + " is missing '" + name + "'");
    }
  }
  return true;
}

// Every axis after the batch axis must be static and exact.  Axis zero may be dynamic or one.
bool CheckBatchTensor(Ort::Session &session, bool input, const std::string &name,
                      ONNXTensorElementDataType type, const std::vector<int64_t> &tail, std::string *error)
{
  const std::vector<std::string> names = SessionNames(session, input);
  const auto found = std::find(names.begin(), names.end(), name);
  if (found == names.end()) {
    return Fail(error, "graph is missing " + std::string(input ? "input" : "output") + " '" + name + "'");
  }
  const std::size_t index = static_cast<std::size_t>(found - names.begin());
  const Ort::TypeInfo info = input ? session.GetInputTypeInfo(index) : session.GetOutputTypeInfo(index);
  const auto tensor = info.GetTensorTypeAndShapeInfo();
  const std::string label = std::string(input ? "input '" : "output '") + name + "'";
  if (tensor.GetElementType() != type) {
    return Fail(error, label + " has an unsupported element type");
  }
  const std::vector<int64_t> shape = tensor.GetShape();
  if (shape.size() != tail.size() + 1) return Fail(error, label + " rank is unsupported");
  if (shape[0] != -1 && shape[0] != 1) return Fail(error, label + " batch axis must be dynamic (-1) or one");
  for (std::size_t i = 0; i < tail.size(); ++i) {
    if (shape[i + 1] != tail[i]) {
      return Fail(error, label + " declares axis " + std::to_string(i + 1) + " as " +
                            std::to_string(shape[i + 1]) + ", expected " + std::to_string(tail[i]));
    }
  }
  return true;
}

bool CopyFloatOutput(const Ort::Value &value, const std::vector<int64_t> &shape, const std::string &label,
                     float *destination, std::size_t count, std::string *error)
{
  if (!value.IsTensor()) return Fail(error, label + " is not a tensor");
  const auto info = value.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return Fail(error, label + " is not float32");
  if (info.GetShape() != shape) return Fail(error, label + " has an unexpected shape");
  if (info.GetElementCount() != count) return Fail(error, label + " has an unexpected element count");
  const float *data = value.GetTensorData<float>();
  if (!AllFinite(data, count)) return Fail(error, label + " contains non-finite values");
  std::memcpy(destination, data, count * sizeof(float));
  return true;
}
}  // namespace

bool RunJointPoseEuler(const JointPoseDenoiserCall &denoiser, const x2::d5::FlowGrid &grid,
                       const JointPoseWindow &clean_history, const JointPoseWindow &initial_noise,
                       JointPoseWindow *window_out, std::string *error)
{
  if (!grid.valid) return Fail(error, "joint-pose flow grid is not valid");
  if (!denoiser) return Fail(error, "joint-pose denoiser callback is empty");
  if (window_out == nullptr) return Fail(error, "joint-pose window output is null");
  // Re-validate the ladder: a structurally plausible but malformed grid is refused before any call.
  if (grid.steps < 1 || grid.steps > x2::d5::kMaxFlowUpdates) {
    return Fail(error, "joint-pose flow step count is outside the frozen bound");
  }
  if (grid.max_level < 1 || grid.max_level > x2::d5::kMaxFlowLevel) {
    return Fail(error, "joint-pose flow max level is outside the frozen range");
  }
  if (grid.levels[0] != grid.max_level) return Fail(error, "the flow grid must start at the process max level");
  if (grid.levels[grid.steps] != 0) return Fail(error, "the flow grid must end at level zero");
  for (int step = 1; step <= grid.steps; ++step) {
    if (grid.levels[step] >= grid.levels[step - 1]) {
      return Fail(error, "the flow grid must be strictly descending and distinct");
    }
  }
  if (!AllFinite(&clean_history[0].values[0], static_cast<std::size_t>(kWindowRows) * kChannels)) {
    return Fail(error, "the joint-pose clean history contains a non-finite value");
  }
  if (!AllFinite(&initial_noise[0].values[0], static_cast<std::size_t>(kWindowRows) * kChannels)) {
    return Fail(error, "the joint-pose initial noise contains a non-finite value");
  }

  JointPoseWindow sample{};
  for (int row = 0; row < kPastSteps; ++row) sample[static_cast<std::size_t>(row)] = clean_history[static_cast<std::size_t>(row)];
  for (int row = kPastSteps; row < kWindowRows; ++row) sample[static_cast<std::size_t>(row)] = initial_noise[static_cast<std::size_t>(row)];

  const float scale = static_cast<float>(grid.max_level);
  for (int update = 0; update < grid.steps; ++update) {
    const int source = grid.levels[update];
    const int destination = grid.levels[update + 1];
    // Defence in depth: the pre-loop ladder validation already guarantees both conditions.
    if (source <= 0) return Fail(error, "the denoiser must never be called at source level 0");
    if (destination >= source) {
      return Fail(error, "joint-pose flow updates must descend: destination level must be below source level");
    }
    JointPoseStepIds step_ids{};
    for (int row = 0; row < kWindowRows; ++row) {
      const long long level = row < kPastSteps ? 0LL : static_cast<long long>(source);
      step_ids[static_cast<std::size_t>(row)][0] = level;
      step_ids[static_cast<std::size_t>(row)][1] = level;
    }
    JointPoseWindow x0_hat{};
    if (!denoiser(sample, step_ids, &x0_hat, error)) {
      if (error && error->empty()) *error = "joint-pose denoiser call failed at level " + std::to_string(source);
      return false;
    }
    if (!AllFinite(&x0_hat[0].values[0], static_cast<std::size_t>(kWindowRows) * kChannels)) {
      return Fail(error, "joint-pose denoiser returned a non-finite value at level " + std::to_string(source));
    }

    // Frozen source order (`euler_x0_update`): two separate divisions by the same scale, in
    // float32.  Do not fold them into destination / source and do not special-case
    // destination == 0: the ratio is exactly zero there, so the general expression already
    // returns x0_hat exactly.
    const float ratio = (static_cast<float>(destination) / scale) / (static_cast<float>(source) / scale);
    const float keep = 1.0F - ratio;
    for (int row = kPastSteps; row < kWindowRows; ++row) {
      for (int channel = 0; channel < kChannels; ++channel) {
        const std::size_t index = static_cast<std::size_t>(channel);
        float &value = sample[static_cast<std::size_t>(row)].values[index];
        value = ratio * value + keep * x0_hat[static_cast<std::size_t>(row)].values[index];
      }
    }
    // Rows 0..7 are clean at level 0 and are never touched, exactly as the source re-concatenates
    // its unchanged clean history before every call.
  }

  *window_out = sample;
  if (error) error->clear();
  return true;
}

struct JointPoseDenoiserModel::Impl
{
  Ort::Env env;
  Ort::Session session;

  Impl(const std::vector<unsigned char> &bytes, const OrtExecutionProviderConfig &provider)
  : env(ORT_LOGGING_LEVEL_WARNING, "x2_joint_pose_denoiser"),
    session(env, bytes.data(), bytes.size(), JointPoseSessionOptions(provider))
  {
  }
};

JointPoseDenoiserModel::JointPoseDenoiserModel() = default;
JointPoseDenoiserModel::~JointPoseDenoiserModel() = default;
JointPoseDenoiserModel::JointPoseDenoiserModel(JointPoseDenoiserModel &&) noexcept = default;
JointPoseDenoiserModel &JointPoseDenoiserModel::operator=(JointPoseDenoiserModel &&) noexcept = default;

std::unique_ptr<JointPoseDenoiserModel> JointPoseDenoiserModel::CreateFromBytes(
    const std::vector<unsigned char> &onnx_bytes, const OrtExecutionProviderConfig &provider, std::string *error)
{
  if (onnx_bytes.empty()) {
    Fail(error, "joint-pose denoiser ONNX bytes are empty");
    return nullptr;
  }
  std::unique_ptr<JointPoseDenoiserModel> model(new JointPoseDenoiserModel());
  try {
    model->impl_ = std::make_unique<Impl>(onnx_bytes, provider);
  } catch (const Ort::Exception &exception) {
    Fail(error, std::string("joint-pose denoiser ONNX load failed: ") + exception.what());
    return nullptr;
  }
  Ort::Session &session = model->impl_->session;
  const std::vector<std::string> inputs = SessionNames(session, true);
  const std::vector<std::string> outputs = SessionNames(session, false);
  if (!ExactNames(inputs, {"noisy_tokens", "step_ids"}, "joint-pose denoiser inputs", error) ||
      !ExactNames(outputs, {"x0_hat"}, "joint-pose denoiser outputs", error) ||
      !CheckBatchTensor(session, true, "noisy_tokens", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                        {kWindowRows, kChannels}, error) ||
      !CheckBatchTensor(session, true, "step_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                        {kWindowRows, 2}, error) ||
      !CheckBatchTensor(session, false, "x0_hat", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                        {kWindowRows, kChannels}, error)) {
    return nullptr;
  }
  if (!VerifyOrtSessionProvider(session, provider, error)) return nullptr;
  if (error) error->clear();
  return model;
}

bool JointPoseDenoiserModel::Run(const JointPoseWindow &tokens, const JointPoseStepIds &step_ids,
                                JointPoseWindow *x0_hat, std::string *error) const
{
  if (!impl_) return Fail(error, "joint-pose denoiser session is not loaded");
  if (x0_hat == nullptr) return Fail(error, "joint-pose denoiser output is null");
  if (!AllFinite(&tokens[0].values[0], static_cast<std::size_t>(kWindowRows) * kChannels)) {
    return Fail(error, "joint-pose denoiser input contains a non-finite value");
  }
  // The graph declares int64; `long long` is the call type of the sampler, so the ids are copied
  // into the tensor's own type rather than reinterpreted.
  std::array<std::array<int64_t, 2>, kWindowRows> ids{};
  for (int row = 0; row < kWindowRows; ++row) {
    ids[static_cast<std::size_t>(row)][0] = static_cast<int64_t>(step_ids[static_cast<std::size_t>(row)][0]);
    ids[static_cast<std::size_t>(row)][1] = static_cast<int64_t>(step_ids[static_cast<std::size_t>(row)][1]);
  }
  const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  int64_t token_shape[3] = {1, kWindowRows, kChannels};
  int64_t step_shape[3] = {1, kWindowRows, 2};
  std::array<Ort::Value, 2> inputs = {
      Ort::Value::CreateTensor<float>(memory, const_cast<float *>(&tokens[0].values[0]),
                                      static_cast<std::size_t>(kWindowRows) * kChannels, token_shape, 3),
      Ort::Value::CreateTensor<int64_t>(memory, &ids[0][0], static_cast<std::size_t>(kWindowRows) * 2,
                                        step_shape, 3)};
  const char *input_names[] = {"noisy_tokens", "step_ids"};
  const char *output_names[] = {"x0_hat"};
  try {
    auto outputs = impl_->session.Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(),
                                      output_names, 1);
    if (outputs.size() != 1) return Fail(error, "joint-pose denoiser returned an unexpected number of outputs");
    return CopyFloatOutput(outputs[0], {1, kWindowRows, kChannels}, "joint-pose denoiser x0_hat",
                           &(*x0_hat)[0].values[0], static_cast<std::size_t>(kWindowRows) * kChannels, error);
  } catch (const Ort::Exception &exception) {
    return Fail(error, std::string("joint-pose denoiser inference failed: ") + exception.what());
  }
}

}  // namespace x2::joint_pose
