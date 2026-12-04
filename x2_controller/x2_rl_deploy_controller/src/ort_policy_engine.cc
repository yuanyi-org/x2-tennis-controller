#include "x2_rl_deploy_controller/ort_policy_engine.h"

#include <exception>
#include <limits>
#include <utility>

#include "x2_rl_deploy_controller/detail/numeric_checks.h"

namespace
{

using x2::detail::Finite;

std::size_t TensorElementCount(const std::vector<int64_t>& shape, bool* valid)
{
  std::size_t count = 1;
  *valid = true;
  for (int64_t dimension : shape) {
    if (dimension < 0) {
      *valid = false;
      return 0;
    }
    if (dimension != 0 && count > std::numeric_limits<std::size_t>::max() /
                                      static_cast<std::size_t>(dimension)) {
      *valid = false;
      return 0;
    }
    count *= static_cast<std::size_t>(dimension);
  }
  return count;
}

}  // namespace

OrtPolicyEngine::OrtPolicyEngine(OrtPolicyEngineConfig config) : config_(std::move(config))
{
}

void OrtPolicyEngine::SetError(std::string* error, const std::string& text) const
{
  if (error != nullptr) *error = text;
}

bool OrtPolicyEngine::Prepare(std::string* error)
{
  if (config_.session == nullptr && config_.borrowed_session == nullptr) {
    SetError(error, "ONNX Runtime session is null");
    return false;
  }
  if (config_.prepare_observation.empty()) {
    SetError(error, std::string());
    return true;
  }
  EngineInput input;
  input.observation = config_.prepare_observation;
  input.time_step = config_.prepare_time_step;
  EngineOutput ignored;
  return RunOnce(input, &ignored, error);
}

bool OrtPolicyEngine::ReadFloatTensor(const Ort::Value& value, std::size_t expected_size,
                                      std::vector<float>* output, std::string* error) const
{
  if (output == nullptr || !value.IsTensor()) {
    SetError(error, "ONNX output is not a tensor");
    return false;
  }
  const auto info = value.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    SetError(error, "ONNX output tensor is not float");
    return false;
  }
  bool shape_valid = false;
  const std::size_t count = TensorElementCount(info.GetShape(), &shape_valid);
  if (!shape_valid || count != expected_size) {
    SetError(error, "ONNX output tensor width does not match the configured contract");
    return false;
  }
  const float* data = value.GetTensorData<float>();
  output->assign(data, data + count);
  if (!Finite(*output)) {
    SetError(error, "ONNX output tensor contains a non-finite value");
    return false;
  }
  return true;
}

bool OrtPolicyEngine::ReadQuaternionTensor(const Ort::Value& value, std::vector<float>* output,
                                           std::string* error) const
{
  if (output == nullptr || !value.IsTensor()) {
    SetError(error, "ONNX body quaternion output is not a tensor");
    return false;
  }
  const auto info = value.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    SetError(error, "ONNX body quaternion output is not float");
    return false;
  }
  const std::vector<int64_t> shape = info.GetShape();
  bool shape_valid = false;
  const std::size_t count = TensorElementCount(shape, &shape_valid);
  if (!shape_valid || shape.empty() || shape.back() != 4 ||
      (config_.body_count != 0 && count != config_.body_count * 4)) {
    SetError(error, "ONNX body quaternion shape does not match the configured contract");
    return false;
  }
  const float* data = value.GetTensorData<float>();
  output->assign(data, data + count);
  if (!Finite(*output)) {
    SetError(error, "ONNX body quaternion output contains a non-finite value");
    return false;
  }
  return true;
}

bool OrtPolicyEngine::Run(const EngineInput& input, EngineOutput* output, std::string* error)
{
  return RunOnce(input, output, error);
}

bool OrtPolicyEngine::RunOnce(const EngineInput& input, EngineOutput* output, std::string* error)
{
  if (output == nullptr) {
    SetError(error, "ONNX engine output is null");
    return false;
  }
  if (config_.session == nullptr && config_.borrowed_session == nullptr) {
    SetError(error, "ONNX Runtime session is null");
    return false;
  }
  if (input.observation.empty()) {
    SetError(error, "ONNX engine observation is empty");
    return false;
  }
  if (config_.observation_input.empty()) {
    SetError(error, "ONNX observation input name is empty");
    return false;
  }
  const bool has_time = !config_.time_step_input.empty();
  const std::size_t expected_outputs =
      config_.kind == OrtPolicyEngineKind::kActionOnly ? 1U :
      (config_.kind == OrtPolicyEngineKind::kTracking ? 7U : 3U);
  if (config_.output_names.size() != expected_outputs || config_.action_size == 0) {
    SetError(error, "ONNX engine output contract is incomplete");
    return false;
  }
  if (config_.kind != OrtPolicyEngineKind::kActionOnly && config_.reference_size == 0) {
    SetError(error, "ONNX reference width is missing");
    return false;
  }
  if (config_.kind == OrtPolicyEngineKind::kTracking && config_.body_count == 0) {
    SetError(error, "ONNX tracking body count is missing");
    return false;
  }

  try {
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<float> observation = input.observation;
    const std::vector<int64_t> observation_shape = {1, static_cast<int64_t>(observation.size())};
    std::vector<Ort::Value> inputs;
    std::vector<const char*> input_names;
    inputs.push_back(Ort::Value::CreateTensor<float>(memory_info, observation.data(), observation.size(),
                                                      observation_shape.data(), observation_shape.size()));
    input_names.push_back(config_.observation_input.c_str());
    float time_step = input.time_step;
    if (has_time) {
      const std::vector<int64_t> time_shape = {1, 1};
      inputs.push_back(Ort::Value::CreateTensor<float>(memory_info, &time_step, 1,
                                                        time_shape.data(), time_shape.size()));
      input_names.push_back(config_.time_step_input.c_str());
    }
    std::vector<const char*> output_names;
    output_names.reserve(config_.output_names.size());
    for (const std::string& name : config_.output_names) output_names.push_back(name.c_str());
    Ort::Session* const session = config_.borrowed_session != nullptr
                                      ? config_.borrowed_session
                                      : config_.session.get();
    std::vector<Ort::Value> outputs = session->Run(
        Ort::RunOptions{nullptr}, input_names.data(), inputs.data(), inputs.size(), output_names.data(),
        output_names.size());
    if (outputs.size() != expected_outputs) {
      SetError(error, "ONNX Runtime returned an unexpected output count");
      return false;
    }

    EngineOutput result;
    if (!ReadFloatTensor(outputs[0], config_.action_size, &result.action, error)) return false;
    if (config_.kind != OrtPolicyEngineKind::kActionOnly) {
      if (!ReadFloatTensor(outputs[1], config_.reference_size, &result.reference_position, error) ||
          !ReadFloatTensor(outputs[2], config_.reference_size, &result.reference_velocity, error)) {
        return false;
      }
    }
    if (config_.kind == OrtPolicyEngineKind::kTracking) {
      if (!ReadQuaternionTensor(outputs[4], &result.reference_body_quaternion, error)) return false;
      result.body_count = config_.body_count;
    }
    *output = std::move(result);
    SetError(error, std::string());
    return true;
  } catch (const Ort::Exception& exception) {
    SetError(error, std::string("ONNX Runtime inference failed: ") + exception.what());
    return false;
  } catch (const std::exception& exception) {
    SetError(error, std::string("ONNX engine failed: ") + exception.what());
    return false;
  }
}
