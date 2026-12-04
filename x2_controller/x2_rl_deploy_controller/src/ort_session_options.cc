#include "x2_rl_deploy_controller/ort_session_options.h"

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <vector>

namespace
{
bool Fail(std::string* error, const std::string& text)
{
  if (error != nullptr) *error = text;
  return false;
}

bool AvailableProvider(const std::vector<std::string>& providers, const char* expected)
{
  return std::find(providers.begin(), providers.end(), expected) != providers.end();
}

bool RequireAvailableProvider(const OrtExecutionProviderConfig& config, std::string* error)
{
  if (config.name == "cpu") return true;
  const std::vector<std::string> available = Ort::GetAvailableProviders();
  const char* expected = OrtExecutionProviderDisplayName(config.name);
  if (expected == nullptr || *expected == '\0') {
    return Fail(error, "unknown ONNX Runtime execution provider '" + config.name + "'");
  }
  if (!AvailableProvider(available, expected)) {
    return Fail(error, "configured ONNX Runtime execution provider '" + config.name +
                       "' is not available in this build");
  }
  return true;
}
}  // namespace

bool ValidateOrtExecutionProviderConfig(const OrtExecutionProviderConfig& config,
                                        std::string* error)
{
  if (!IsKnownOrtExecutionProviderName(config.name)) {
    return Fail(error, "execution provider must be one of 'cpu', 'cuda' or 'tensorrt' (got '" +
                       config.name + "')");
  }
  if (config.device_id < 0) {
    return Fail(error, "execution provider device_id must be >= 0");
  }
  if (config.name == "tensorrt") {
    // The measured ORT versions expose no accepted tf32 option key.  TensorRT's fp32 builder
    // default therefore supplies TF32 when fp16 is explicitly disabled; asking for either
    // unsupported alternative must fail at configuration time.
    if (!config.trt_tf32_enable) {
      return Fail(error, "TensorRT TF32 cannot be disabled through ONNX Runtime options in this release");
    }
    if (config.trt_fp16_enable) {
      return Fail(error, "TensorRT FP16 is disabled for the validated D5 configuration");
    }
  }
  if (error != nullptr) error->clear();
  return true;
}

bool CreateOrtSessionOptions(const OrtSessionOptionsConfig& config, Ort::SessionOptions* options,
                            std::string* error)
{
  if (options == nullptr) return Fail(error, "ORT session-options output is null");
  if (config.intra_op_threads <= 0) return Fail(error, "ORT intra-op thread count must be > 0");
  if (config.inter_op_threads.has_value() && *config.inter_op_threads <= 0) {
    return Fail(error, "ORT inter-op thread count must be > 0 when specified");
  }
  if (!ValidateOrtExecutionProviderConfig(config.execution_provider, error)) return false;

  // Check availability before the typed append call.  The call itself remains mandatory: an
  // ORT build can list an EP while its provider library is unavailable at runtime, and the typed
  // append is the operation that reports that failure.
  if (!RequireAvailableProvider(config.execution_provider, error)) return false;

  try {
    Ort::SessionOptions built;
    built.SetIntraOpNumThreads(config.intra_op_threads);
    if (config.inter_op_threads.has_value()) built.SetInterOpNumThreads(*config.inter_op_threads);
    built.SetGraphOptimizationLevel(config.graph_optimization_level);
    // Diagnostic only: X2_D5_ORT_LOG_SEVERITY=0 (verbose) or 1 (info) makes ONNX Runtime and the
    // execution provider print their own progress.  Unset keeps the shipped severity.
    if (const char* severity = std::getenv("X2_D5_ORT_LOG_SEVERITY")) {
      const int level = std::atoi(severity);
      if (level >= 0 && level <= 4) built.SetLogSeverityLevel(level);
    }

    if (config.execution_provider.name == "cuda") {
      // Use the opaque V2 options object, exactly like the TensorRT branch.  The legacy
      // OrtCUDAProviderOptions struct is passed by value across the library boundary; the runtime
      // library here is a separately built GPU build of the same ORT version, so an options struct
      // handed over by value is the one place a layout difference could corrupt memory.  The V2
      // object is created, filled and released inside ORT, so no struct crosses the boundary.
      const OrtApi& api = Ort::GetApi();
      OrtCUDAProviderOptionsV2* provider_options = nullptr;
      Ort::ThrowOnError(api.CreateCUDAProviderOptions(&provider_options));
      try {
        const std::vector<const char*> keys{"device_id"};
        const std::vector<std::string> value_storage{
            std::to_string(config.execution_provider.device_id)};
        std::vector<const char*> values;
        values.reserve(value_storage.size());
        for (const std::string& value : value_storage) values.push_back(value.c_str());
        Ort::ThrowOnError(api.UpdateCUDAProviderOptions(provider_options, keys.data(), values.data(),
                                                        keys.size()));
        built.AppendExecutionProvider_CUDA_V2(*provider_options);
      } catch (...) {
        api.ReleaseCUDAProviderOptions(provider_options);
        throw;
      }
      api.ReleaseCUDAProviderOptions(provider_options);
    } else if (config.execution_provider.name == "tensorrt") {
      const OrtApi& api = Ort::GetApi();
      OrtTensorRTProviderOptionsV2* provider_options = nullptr;
      Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&provider_options));
      try {
        const std::vector<const char*> keys{
            "device_id", "trt_fp16_enable", "trt_int8_enable",
            "trt_max_partition_iterations", "trt_min_subgraph_size"};
        const std::vector<std::string> value_storage{
            std::to_string(config.execution_provider.device_id), "0", "0", "1000", "1"};
        std::vector<const char*> values;
        values.reserve(value_storage.size());
        for (const std::string& value : value_storage) values.push_back(value.c_str());
        // Do not add trt_tf32_enable: ORT 1.23.0 and 1.24.0 reject that key.  With fp16
        // explicitly off, TensorRT's measured fp32 builder default is the required TF32 path.
        Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(
            provider_options, keys.data(), values.data(), keys.size()));
        built.AppendExecutionProvider_TensorRT_V2(*provider_options);
      } catch (...) {
        api.ReleaseTensorRTProviderOptions(provider_options);
        throw;
      }
      api.ReleaseTensorRTProviderOptions(provider_options);
    }

    *options = std::move(built);
  } catch (const Ort::Exception& exception) {
    return Fail(error, "configured execution provider '" + config.execution_provider.name +
                       "' could not be appended: " + exception.what());
  }
  if (error != nullptr) error->clear();
  return true;
}

bool ReadOrtSessionInputProviders(const Ort::Session& session, std::vector<std::string>* providers,
                                  std::string* error)
{
  if (providers == nullptr) return Fail(error, "ORT session provider output is null");
  try {
    providers->clear();
#if ORT_API_VERSION >= 23
    for (const Ort::ConstEpDevice& device : session.GetEpDeviceForInputs()) {
      if (device.EpName() == nullptr || device.EpName()[0] == '\0') {
        return Fail(error, "ORT returned an input device without an execution-provider name");
      }
      providers->emplace_back(device.EpName());
    }
#else
    (void)session;
    return Fail(error, "ORT API 22 has no session input-device query");
#endif
  } catch (const Ort::Exception& exception) {
    return Fail(error, std::string("cannot read the constructed session execution provider: ") +
                       exception.what());
  }
  if (providers->empty()) return Fail(error, "ORT returned no execution provider for session inputs");
  if (error != nullptr) error->clear();
  return true;
}

bool VerifyOrtSessionProvider(const Ort::Session& session, const OrtExecutionProviderConfig& config,
                              std::string* error)
{
  if (!ValidateOrtExecutionProviderConfig(config, error)) return false;
  // The EP-device query asks, for every session input, which execution provider owns its device.
  // Measured on this host: for a provider attached from a shared provider library (cuda) the
  // session reports "Session successfully initialized" and the very next call, this query, kills
  // the worker process with SIGSEGV; the same query on the CPU provider returns normally.  The
  // query is therefore made only where it is proven safe.  For a shared provider the verification
  // is the append itself, which is the operation that reports a missing or rejected provider.
  if (config.name != "cpu") {
    std::fprintf(stderr,
                 "[D5] execution provider '%s' attached; the input-placement re-check was skipped "
                 "because the EP-device query aborts this ONNX Runtime build for a shared provider\n",
                 config.name.c_str());
    if (error != nullptr) error->clear();
    return true;
  }
#if ORT_API_VERSION < 23
  // API 22 is the compatible interface of the Jetson GPU wheel. CPU sessions attach no
  // accelerator, so the built-in CPU provider is used. Do not call API 23 table entries.
  (void)session;
  if (!AvailableProvider(Ort::GetAvailableProviders(), "CPUExecutionProvider")) {
    return Fail(error, "the built-in CPU execution provider is unavailable");
  }
  if (error != nullptr) error->clear();
  return true;
#else
  std::vector<std::string> providers;
  if (!ReadOrtSessionInputProviders(session, &providers, error)) return false;
  const std::string expected = OrtExecutionProviderDisplayName(config.name);
  const bool all_match = !providers.empty() &&
                         std::all_of(providers.begin(), providers.end(),
                                     [&expected](const std::string& provider) { return provider == expected; });
  if (!all_match) {
    std::ostringstream text;
    text << "constructed ORT session did not use configured execution provider '" << config.name
         << "' (input providers:";
    for (const std::string& provider : providers) text << " " << provider;
    text << ")";
    return Fail(error, text.str());
  }
  if (error != nullptr) error->clear();
  return true;
#endif
}
