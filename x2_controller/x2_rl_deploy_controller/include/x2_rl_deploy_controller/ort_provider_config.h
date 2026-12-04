#pragma once

#include <string>

/// Configuration for one ONNX Runtime execution provider selection.
///
/// The name is intentionally a controller-config value, not a bundle value.  The D5 lane
/// converts this value to the typed ONNX Runtime append call in ort_session_options.cc.
struct OrtExecutionProviderConfig
{
  /// Supported values are exactly "cpu", "cuda" and "tensorrt".
  std::string name{"cpu"};
  int device_id{0};

  /// TensorRT is deliberately fixed to the measured TF32 configuration.  ONNX Runtime 1.23
  /// and 1.24 reject the tf32 option name, so false is a malformed request rather than an
  /// option that the factory tries to pass through.
  bool trt_tf32_enable{true};
  bool trt_fp16_enable{false};
};

inline bool IsKnownOrtExecutionProviderName(const std::string& name)
{
  return name == "cpu" || name == "cuda" || name == "tensorrt";
}

inline const char* OrtExecutionProviderDisplayName(const std::string& name)
{
  if (name == "cpu") return "CPUExecutionProvider";
  if (name == "cuda") return "CUDAExecutionProvider";
  if (name == "tensorrt") return "TensorrtExecutionProvider";
  return "";
}
