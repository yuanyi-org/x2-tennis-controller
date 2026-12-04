#pragma once

// ONNX-Runtime-backed production engine.  This header is deliberately separate from
// policy_engine.h and source_runners.h so the offline runner target remains ORT-free.

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "x2_rl_deploy_controller/policy_engine.h"

enum class OrtPolicyEngineKind
{
  kActionOnly,
  kTracking,
  kVendor,
};

struct OrtPolicyEngineConfig
{
  std::shared_ptr<Ort::Env> environment;
  // Production runtime may retain the checked session for startup probes and diagnostics. When
  // set, the engine borrows that session and never destroys it; offline and standalone callers
  // continue to use `session` ownership.
  Ort::Session* borrowed_session{nullptr};
  std::unique_ptr<Ort::Session> session;
  OrtPolicyEngineKind kind{OrtPolicyEngineKind::kActionOnly};
  std::string observation_input{"obs"};
  std::string time_step_input;
  std::vector<std::string> output_names;
  std::size_t action_size{0};
  std::size_t reference_size{0};
  std::size_t body_count{0};

  // Optional fixed zero input for first-call preparation.  The runtime factory may leave this
  // empty when the already-created session does not have a safe warmup input.
  std::vector<float> prepare_observation;
  float prepare_time_step{0.0F};
};

class OrtPolicyEngine final : public PolicyEngine
{
 public:
  explicit OrtPolicyEngine(OrtPolicyEngineConfig config);

  bool Prepare(std::string* error) override;
  bool Run(const EngineInput& input, EngineOutput* output, std::string* error) override;

 private:
  bool RunOnce(const EngineInput& input, EngineOutput* output, std::string* error);
  bool ReadFloatTensor(const Ort::Value& value, std::size_t expected_size,
                       std::vector<float>* output, std::string* error) const;
  bool ReadQuaternionTensor(const Ort::Value& value, std::vector<float>* output,
                            std::string* error) const;
  void SetError(std::string* error, const std::string& text) const;

  OrtPolicyEngineConfig config_;
};
