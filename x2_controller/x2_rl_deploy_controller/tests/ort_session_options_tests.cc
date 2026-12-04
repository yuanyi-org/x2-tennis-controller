// G3a ORT session-options factory tests.
//
// The provider-use assertion reads the provider assigned to the constructed session inputs.
// It does not inspect the option string that requested the provider.  The fail-closed case
// uses a TensorRT request against the CPU-only ORT package used by this host.

#include "x2_rl_deploy_controller/ort_session_options.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace
{
int failures = 0;

void Check(bool condition, const std::string& message)
{
  if (!condition) {
    ++failures;
    std::cerr << "FAIL: " << message << "\n";
  }
}

std::vector<unsigned char> ReadFile(const std::string& path)
{
  std::ifstream stream(path, std::ios::binary);
  if (!stream) return {};
  return std::vector<unsigned char>((std::istreambuf_iterator<char>(stream)),
                                    std::istreambuf_iterator<char>());
}

std::vector<int64_t> ConcreteShape(const Ort::TypeInfo& type_info)
{
  std::vector<int64_t> shape = type_info.GetTensorTypeAndShapeInfo().GetShape();
  for (int64_t& dim : shape) {
    if (dim < 0) dim = 1;
  }
  return shape;
}

std::size_t ElementCount(const std::vector<int64_t>& shape)
{
  std::size_t count = 1;
  for (const int64_t dim : shape) {
    if (dim <= 0) return 0;
    count *= static_cast<std::size_t>(dim);
  }
  return count;
}

std::vector<float> RunStanding(Ort::Session& session)
{
  Ort::AllocatorWithDefaultOptions allocator;
  const auto input_name = session.GetInputNameAllocated(0, allocator);
  const auto output_name = session.GetOutputNameAllocated(0, allocator);
  const std::vector<int64_t> input_shape = ConcreteShape(session.GetInputTypeInfo(0));
  const std::size_t input_count = ElementCount(input_shape);
  std::vector<float> input(input_count, 0.0F);
  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value value = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(),
                                                      input_shape.data(), input_shape.size());
  const char* input_names[] = {input_name.get()};
  const char* output_names[] = {output_name.get()};
  auto output = session.Run(Ort::RunOptions{nullptr}, input_names, &value, 1, output_names, 1);
  if (output.size() != 1) return {};
  const auto info = output[0].GetTensorTypeAndShapeInfo();
  const float* data = output[0].GetTensorData<float>();
  return std::vector<float>(data, data + info.GetElementCount());
}
}  // namespace

int main(int argc, char** argv)
{
  const std::string model_path = argc > 1 ? argv[1] : "x2_velocity_standing.onnx";
  const std::vector<unsigned char> model = ReadFile(model_path);
  Check(!model.empty(), "standing test model is readable: " + model_path);
  if (model.empty()) return 1;

  try {
    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "g3a_factory_test");

    // The CPU path uses the shared factory and must assign CPU independently of the option
    // spelling.  The input-provider observation is ORT's constructed-session result.
    OrtSessionOptionsConfig shared_config;
    shared_config.execution_provider.name = "cpu";
    Ort::SessionOptions shared_options;
    std::string error;
    Check(CreateOrtSessionOptions(shared_config, &shared_options, &error),
          "CPU options factory succeeds (" + error + ")");
    Ort::Session shared_session(environment, model.data(), model.size(), shared_options);
    std::vector<std::string> providers;
    Check(ReadOrtSessionInputProviders(shared_session, &providers, &error),
          "constructed CPU session reports an input provider (" + error + ")");
    Check(std::find(providers.begin(), providers.end(), "CPUExecutionProvider") != providers.end(),
          "constructed CPU session uses CPUExecutionProvider");
    Check(VerifyOrtSessionProvider(shared_session, shared_config.execution_provider, &error),
          "provider verification observes CPU independently of the option string (" + error + ")");

    // Compare the shared CPU options with the pre-factory site settings.  This is the
    // non-denoiser byte-identity guard: both sessions consume the same model and input.
    Ort::SessionOptions old_options;
    old_options.SetIntraOpNumThreads(1);
    old_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    Ort::Session old_session(environment, model.data(), model.size(), old_options);
    const std::vector<float> old_output = RunStanding(old_session);
    const std::vector<float> shared_output = RunStanding(shared_session);
    Check(old_output.size() == shared_output.size(), "CPU factory output width is unchanged");
    Check(old_output.size() == shared_output.size() &&
              std::memcmp(old_output.data(), shared_output.data(), old_output.size() * sizeof(float)) == 0,
          "CPU factory output is byte-identical to the pre-factory session");

    // Unknown provider names are rejected before a session can be constructed.
    OrtSessionOptionsConfig unknown = shared_config;
    unknown.execution_provider.name = "not_a_provider";
    Ort::SessionOptions unused;
    error.clear();
    Check(!CreateOrtSessionOptions(unknown, &unused, &error), "unknown provider fails closed");
    Check(error.find("one of 'cpu', 'cuda' or 'tensorrt'") != std::string::npos,
          "unknown provider error names the accepted values");

    // TensorRT must fail explicitly on a CPU-only build.  This is the required unavailable-EP
    // proof.  A GPU-enabled host is outside this test's acceptance environment.
    const auto available = Ort::GetAvailableProviders();
    if (std::find(available.begin(), available.end(), "TensorrtExecutionProvider") == available.end()) {
      OrtSessionOptionsConfig unavailable = shared_config;
      unavailable.execution_provider.name = "tensorrt";
      error.clear();
      Check(!CreateOrtSessionOptions(unavailable, &unused, &error),
            "unavailable TensorRT provider fails closed instead of falling back to CPU");
      Check(error.find("not available") != std::string::npos ||
                error.find("could not be appended") != std::string::npos,
            "unavailable TensorRT error is explicit");
    } else {
      std::cout << "TensorRT unavailable-provider test: not-run (host exposes TensorRT)\n";
    }

    OrtSessionOptionsConfig tf32_disabled = shared_config;
    tf32_disabled.execution_provider.name = "tensorrt";
    tf32_disabled.execution_provider.trt_tf32_enable = false;
    error.clear();
    Check(!CreateOrtSessionOptions(tf32_disabled, &unused, &error),
          "TensorRT TF32 disable request is rejected");
    Check(error.find("cannot be disabled") != std::string::npos,
          "TensorRT TF32 trap is reported explicitly");
  } catch (const std::exception& exception) {
    ++failures;
    std::cerr << "FAIL: unexpected exception: " << exception.what() << "\n";
  }

  if (failures == 0) std::cout << "ORT session-options factory tests: all passed\n";
  return failures == 0 ? 0 : 1;
}
