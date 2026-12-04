#pragma once

#include <optional>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "x2_rl_deploy_controller/ort_provider_config.h"

/// The small set of session-option differences that already exists in this controller.
///
/// `inter_op_threads` is optional because the established CPU sites intentionally differ:
/// the policy-loader sessions leave it at ONNX Runtime's default, while the D5 numerical
/// wrappers set it to one.  The factory preserves that distinction instead of normalising
/// it away.
struct OrtSessionOptionsConfig
{
  int intra_op_threads{1};
  std::optional<int> inter_op_threads;
  GraphOptimizationLevel graph_optimization_level{GraphOptimizationLevel::ORT_ENABLE_EXTENDED};
  OrtExecutionProviderConfig execution_provider;
};

/// Validate the controller-facing provider selection and its measured TensorRT traps.
bool ValidateOrtExecutionProviderConfig(const OrtExecutionProviderConfig& config,
                                        std::string* error);

/// Build one ORT session-options object.  This is the only production location that appends
/// an execution provider.  Provider append errors are returned to the caller; callers must not
/// construct a session after a false result.
bool CreateOrtSessionOptions(const OrtSessionOptionsConfig& config, Ort::SessionOptions* options,
                            std::string* error);

/// Return the provider names ORT assigned to the model inputs.  This is an observation of the
/// constructed session, not a copy of the option string, and is used by the D5 factory check.
bool ReadOrtSessionInputProviders(const Ort::Session& session, std::vector<std::string>* providers,
                                  std::string* error);

/// Verify that a constructed session actually exposes the configured provider on its inputs.
/// This prevents an appended but unavailable provider from being mistaken for a successful
/// configuration.  CPU remains the default provider and is also checked explicitly here.
bool VerifyOrtSessionProvider(const Ort::Session& session, const OrtExecutionProviderConfig& config,
                              std::string* error);
