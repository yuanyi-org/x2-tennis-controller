// Controller-configuration tests for the ONNX Runtime execution-provider selection.
// These tests do not load a bundle. They prove that the `joint_pose` block retains a valid
// provider and that unknown or malformed provider values fail before a runtime can select an
// execution provider.

#include "x2_rl_deploy_controller/hardware_config.h"

#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>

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

std::string Config(const std::string& provider)
{
  return "policy:\n  path: /tmp/not-loaded.onnx\n"
         "joint_pose:\n" +
         provider;
}

HardwareConfigLoad Load(const std::string& text, const std::string& suffix)
{
  const std::string path = "/tmp/x2-g3a-provider-config-" + std::to_string(static_cast<long long>(::getpid())) +
                           suffix + ".yaml";
  std::ofstream output(path);
  output << text;
  output.close();
  HardwareConfigLoad loaded;
  (void)LoadHardwareConfigBase(path, &loaded);
  ::unlink(path.c_str());
  return loaded;
}

std::string Errors(const HardwareConfigLoad& loaded)
{
  std::string result;
  for (const std::string& error : loaded.errors) result += error + "\n";
  return result;
}
}  // namespace

int main()
{
  {
    const HardwareConfigLoad loaded = Load(Config("  execution_provider: cpu\n"), "-cpu");
    Check(loaded.errors.empty(), "cpu provider config is accepted (" + Errors(loaded) + ")");
    Check(loaded.config.joint_pose.configured, "joint_pose block is retained");
    Check(loaded.config.joint_pose.execution_provider.name == "cpu",
          "cpu provider is retained in controller config");
  }
  {
    const HardwareConfigLoad loaded = Load(Config("  execution_provider: tensorrt\n"), "-trt");
    Check(loaded.errors.empty(), "TensorRT provider config is structurally accepted (" + Errors(loaded) + ")");
    Check(loaded.config.joint_pose.execution_provider.name == "tensorrt",
          "TensorRT provider is retained in controller config");
    Check(loaded.config.joint_pose.execution_provider.trt_tf32_enable,
          "TensorRT defaults to the validated TF32 path");
    Check(!loaded.config.joint_pose.execution_provider.trt_fp16_enable,
          "TensorRT defaults to fp16 disabled");
  }
  {
    const HardwareConfigLoad loaded = Load(Config("  execution_provider: made_up\n"), "-unknown");
    Check(!loaded.errors.empty(), "unknown provider is refused by config validation");
    Check(Errors(loaded).find("joint_pose.execution_provider is unknown ('made_up')") != std::string::npos,
          "unknown provider error names the key and the value");
  }
  {
    const HardwareConfigLoad loaded = Load(Config("  execution_provider: [tensorrt]\n"), "-malformed");
    Check(!loaded.errors.empty(), "sequence provider value is refused");
    Check(Errors(loaded).find("must be 'cpu', 'cuda' or 'tensorrt'") != std::string::npos,
          "malformed provider error names the required shape");
  }
  {
    const HardwareConfigLoad loaded = Load(Config("  unexpected: true\n"), "-field");
    Check(!loaded.errors.empty(), "unknown joint_pose field is refused");
    Check(Errors(loaded).find("unknown field 'unexpected'") != std::string::npos,
          "unknown joint_pose field is named");
  }
  {
    const HardwareConfigLoad loaded = Load(Config("  device_id: -1\n"), "-device");
    Check(!loaded.errors.empty(), "negative device id is refused");
    Check(Errors(loaded).find("joint_pose.device_id must be >= 0") != std::string::npos,
          "negative device id error names the key");
  }
  {
    const HardwareConfigLoad loaded = Load("policy:\n  path: /tmp/not-loaded.onnx\n", "-absent");
    Check(loaded.errors.empty(), "an absent block is accepted (" + Errors(loaded) + ")");
    Check(!loaded.config.joint_pose.configured, "an absent block leaves the provider at the CPU default");
    Check(loaded.config.joint_pose.execution_provider.name == "cpu",
          "an absent block keeps the cpu provider");
  }

  if (failures == 0) std::cout << "ORT provider config tests: all passed\n";
  return failures == 0 ? 0 : 1;
}
