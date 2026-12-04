// Controller-configuration tests for the D5 execution-provider selection.
// These tests do not load a bundle. They prove unknown and malformed provider values fail
// before a runtime can select an execution provider.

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
         "sim:\n"
         "  diffusion:\n"
         "    snapshot: /tmp/d5-snapshot.bin\n"
         "    expected_bodies: [pelvis, left_hip_roll_link, left_knee_link, left_ankle_roll_link, "
         "right_hip_roll_link, right_knee_link, right_ankle_roll_link, torso_link, "
         "left_shoulder_roll_link, left_elbow_link, left_wrist_yaw_link, left_wrist_pitch_link, "
         "left_wrist_roll_link, right_shoulder_roll_link, right_elbow_link, right_wrist_yaw_link, "
         "right_wrist_pitch_link, right_wrist_roll_link, head_yaw_link, head_pitch_link]\n" +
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
    const HardwareConfigLoad loaded = Load(Config("    execution_provider: cpu\n"), "-cpu");
    Check(loaded.errors.empty(), "cpu provider config is accepted (" + Errors(loaded) + ")");
    Check(loaded.config.sim.diffusion.execution_provider.name == "cpu",
          "cpu provider is retained in controller config");
  }
  {
    const HardwareConfigLoad loaded = Load(Config("    execution_provider: tensorrt\n"), "-trt");
    Check(loaded.errors.empty(), "TensorRT provider config is structurally accepted (" + Errors(loaded) + ")");
    Check(loaded.config.sim.diffusion.execution_provider.name == "tensorrt",
          "TensorRT provider is retained in controller config");
    Check(loaded.config.sim.diffusion.execution_provider.trt_tf32_enable,
          "TensorRT defaults to the validated TF32 path");
    Check(!loaded.config.sim.diffusion.execution_provider.trt_fp16_enable,
          "TensorRT defaults to fp16 disabled");
  }
  {
    const HardwareConfigLoad loaded = Load(Config("    execution_provider: made_up\n"), "-unknown");
    Check(!loaded.errors.empty(), "unknown provider is refused by config validation");
    Check(Errors(loaded).find("one of 'cpu', 'cuda' or 'tensorrt'") != std::string::npos,
          "unknown provider error names the accepted values");
  }
  {
    const HardwareConfigLoad loaded = Load(Config("    execution_provider: [tensorrt]\n"), "-malformed");
    Check(!loaded.errors.empty(), "sequence provider value is refused");
    Check(Errors(loaded).find("must be 'cpu', 'cuda' or 'tensorrt'") != std::string::npos,
          "malformed provider error names the required shape");
  }
  {
    const HardwareConfigLoad loaded = Load(
        Config("    execution_provider:\n      name: tensorrt\n      trt_tf32_enable: false\n"), "-tf32");
    Check(!loaded.errors.empty(), "TensorRT TF32 disable request is refused by config validation");
    Check(Errors(loaded).find("cannot disable TensorRT TF32") != std::string::npos,
          "TensorRT TF32 trap is explicit in config validation");
  }
  {
    const HardwareConfigLoad loaded = Load(
        Config("    execution_provider:\n      name: cpu\n      unexpected: true\n"), "-field");
    Check(!loaded.errors.empty(), "unknown provider mapping field is refused");
    Check(Errors(loaded).find("unknown field 'unexpected'") != std::string::npos,
          "unknown provider mapping field is named");
  }

  if (failures == 0) std::cout << "ORT provider config tests: all passed\n";
  return failures == 0 ? 0 : 1;
}
