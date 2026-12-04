// verify-onnx.cpp — offline ONNX smoke test for the X2 policy controller.
//
// Built inside the arm64 builder container against /opt/onnxruntime-1.23.2 and run
// under QEMU. It loads the packaged model, validates the input/output contract the
// selected adapter relies on, runs inference on synthetic observations, and checks that
// outputs are finite and correctly shaped.
//
// Contracts:
//   tracking  inputs  obs[1,N] + time_step[1,1]
//             outputs actions[1,31] + body_pos_w[1,B,3]/body_quat_w[1,B,4] reference tables
//             inference is stepped across motion time steps
//   velocity  input   obs[1,102] only (no time_step)
//             output  actions[1,31]
//             inference is run on several synthetic observation vectors
//
// Usage:
//   verify-onnx <model.onnx> <obs_dim> <action_dim> <motion_frames-or-0> [--contract tracking|velocity]
//
// A zero motion-frame value is an honest "unknown" declaration: only bounded synthetic
// time steps 0 and 1 are probed, not an invented clip boundary.
//   verify-onnx ... [--dump-json <out.json>]
//
// Exit code 0 = pass; 1 = any contract/finiteness failure; 2 = usage error.
#include <onnxruntime_cxx_api.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace
{
// Pretty-print a shape vector.
std::string shapeStr(const std::vector<int64_t> &shape)
{
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) s += ",";
    if (shape[i] < 0) {
      s += "?";
    } else {
      s += std::to_string(shape[i]);
    }
  }
  return s + "]";
}

// Shape of a tensor info value returned by the ORT 1.23 C++ API.
template <typename InfoT>
std::vector<int64_t> shapeOf(const InfoT &info)
{
  return info.GetShape();
}

std::string shapeOfStr(const std::vector<int64_t> &s)
{
  return shapeStr(s);
}

bool isFinite(const float *p, size_t n)
{
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(p[i])) return false;
  }
  return true;
}

void appendFloatValues(const Ort::Value &v, std::vector<float> &out)
{
  const auto info = v.GetTensorTypeAndShapeInfo();
  const auto shape = info.GetShape();
  // Guard against absurd/negative dynamic dims that would overflow the vector.
  size_t     n = 1;
  for (const auto d : shape) {
    if (d <= 0) return;  // dynamic/unknown dim: nothing safe to validate
    n *= static_cast<size_t>(d);
    if (n > (1u << 24)) return;  // unreasonably large; skip rather than OOM
  }
  const float *p = v.GetTensorData<float>();
  out.insert(out.end(), p, p + n);
}
}  // namespace

int main(int argc, char **argv)
{
  bool        dumpJson = false;
  char       *jsonPath = nullptr;
  std::string contract = "tracking";
  int         pos = 1;
  std::vector<std::string> positional;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dump-json") == 0) {
      dumpJson = true;
      if (i + 1 >= argc) {
        std::fprintf(stderr, "verify-onnx: --dump-json needs a path\n");
        return 2;
      }
      jsonPath = argv[++i];
    } else if (std::strcmp(argv[i], "--contract") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "verify-onnx: --contract needs a value\n");
        return 2;
      }
      contract = argv[++i];
    } else {
      positional.push_back(argv[i]);
    }
  }
  (void)pos;

  if (contract != "tracking" && contract != "velocity") {
    std::fprintf(stderr, "verify-onnx: unknown --contract '%s' (tracking|velocity)\n", contract.c_str());
    return 2;
  }
  const bool velocity = (contract == "velocity");

  if (positional.size() < 4) {
    std::fprintf(stderr, "usage: verify-onnx <model> <obs_dim> <action_dim> <motion_frames> [--contract tracking|velocity] [--dump-json <out>]\n");
    return 2;
  }
  const std::string modelPath = positional[0];
  const int64_t     obsDim = std::stoll(positional[1]);
  const int64_t     actDim = std::stoll(positional[2]);
  const int64_t     motionFrames = std::stoll(positional[3]);
  if (motionFrames < 0) {
    std::fprintf(stderr, "verify-onnx: motion_frames must be >= 0 (0 means unknown)\n");
    return 2;
  }

  std::string report;
  bool        allPass = true;
  auto        fail = [&](const std::string &m) {
    allPass = false;
    report += "FAIL: " + m + "\n";
  };
  auto ok = [&](const std::string &m) { report += "ok: " + m + "\n"; };

  try {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "verify-onnx");
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(1);
    so.SetGraphOptimizationLevel(ORT_ENABLE_BASIC);
    Ort::Session session(env, modelPath.c_str(), so);

    Ort::AllocatorWithDefaultOptions allocator;

    const size_t nIn = session.GetInputCount();
    const size_t nOut = session.GetOutputCount();
    std::vector<std::string> inNames, outNames;
    std::vector<std::vector<int64_t>> inShapes, outShapes;
    for (size_t i = 0; i < nIn; ++i) {
      auto n = session.GetInputNameAllocated(i, allocator);
      inNames.emplace_back(n.get());
      // Keep the TypeInfo alive: GetTensorTypeAndShapeInfo() is a view into it.
      auto typeInfo = session.GetInputTypeInfo(i);
      auto info = typeInfo.GetTensorTypeAndShapeInfo();
      inShapes.push_back(info.GetShape());
      ok("input[" + std::to_string(i) + "]=" + inNames.back() + " shape" + shapeOfStr(info.GetShape()));
    }
    for (size_t i = 0; i < nOut; ++i) {
      auto n = session.GetOutputNameAllocated(i, allocator);
      outNames.emplace_back(n.get());
      auto typeInfo = session.GetOutputTypeInfo(i);
      auto info = typeInfo.GetTensorTypeAndShapeInfo();
      outShapes.push_back(info.GetShape());
      ok("output[" + std::to_string(i) + "]=" + outNames.back() + " shape" + shapeOfStr(info.GetShape()));
    }

    // Contract: inputs are exactly ["obs","time_step"] for tracking and just ["obs"]
    // (obs = [1,obsDim]) for velocity; obs is [1,obsDim] in both.
    bool sawObs = false, sawTimeStep = false;
    for (size_t i = 0; i < nIn; ++i) {
      if (inNames[i] == "obs") {
        sawObs = true;
        const auto &s = inShapes[i];
        if (s.size() == 2 && s[0] == 1 && s[1] == obsDim) {
          ok("obs contract [1," + std::to_string(obsDim) + "]");
        } else {
          fail("obs shape " + shapeOfStr(s) + " != [1," + std::to_string(obsDim) + "]");
        }
      } else if (inNames[i] == "time_step") {
        sawTimeStep = true;
      } else {
        fail("unexpected extra input '" + inNames[i] + "'");
      }
    }
    if (!sawObs) fail("model has no 'obs' input");
    if (velocity && sawTimeStep) {
      fail("velocity contract must not have a 'time_step' input");
    }
    if (!velocity && !sawTimeStep) fail("model has no 'time_step' input");

    // Contract: 'actions' output exists and is [1,actDim].
    bool sawActions = false;
    for (size_t i = 0; i < nOut; ++i) {
      if (outNames[i] == "actions") {
        sawActions = true;
        const auto &s = outShapes[i];
        if (s.size() == 2 && s[0] == 1 && s[1] == actDim) {
          ok("actions contract [1," + std::to_string(actDim) + "]");
        } else {
          fail("actions shape != [1," + std::to_string(actDim) + "]");
        }
      }
    }
    if (!sawActions) fail("model has no 'actions' output");

    // Inference. tracking: walk the motion time steps (frame 0, last frame, and one
    // beyond the end, which must stay finite because the controller clamps). velocity:
    // there is no time_step, so exercise several synthetic observation vectors instead
    // (zeros, a small positive bias, and a mixed +/- pattern) and require finite,
    // correctly sized actions for each.
    const std::vector<int64_t> obsShape = {1, obsDim};
    std::vector<std::vector<float>> obsCases;
    std::vector<std::string>       caseNames;
    std::vector<float>             timeSteps;
    if (velocity) {
      std::vector<float> zeros(static_cast<size_t>(obsDim), 0.0F);
      std::vector<float> bias(static_cast<size_t>(obsDim), 0.01F);
      std::vector<float> mixed(static_cast<size_t>(obsDim));
      for (size_t i = 0; i < mixed.size(); ++i) mixed[i] = (i % 2 == 0) ? 0.05F : -0.05F;
      obsCases = {zeros, bias, mixed};
      caseNames = {"obs=zeros", "obs=+0.01", "obs=+/-0.05"};
    } else {
      std::vector<float> bias(static_cast<size_t>(obsDim), 0.01F);
      obsCases = {bias};
      caseNames = {""};
      // A verified length permits boundary probing. ONNX metadata commonly has no length;
      // in that case do not infer one from body count/export names and probe only bounded
      // ordinary inputs.
      timeSteps = motionFrames > 0
                      ? std::vector<float>{0.0F, static_cast<float>(motionFrames - 1), static_cast<float>(motionFrames + 100)}
                      : std::vector<float>{0.0F, 1.0F};
    }
    const std::vector<int64_t> tsShape = {1, 1};

    const size_t nCases = velocity ? obsCases.size() : timeSteps.size();
    for (size_t ci = 0; ci < nCases; ++ci) {
      const std::vector<float> &obs = obsCases[velocity ? ci : 0];
      const float               ts = velocity ? 0.0F : timeSteps[ci];
      std::vector<float>        tsVec = {ts};
      auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      std::vector<Ort::Value> inputs;
      inputs.emplace_back(Ort::Value::CreateTensor<float>(memInfo, const_cast<float *>(obs.data()), obs.size(), obsShape.data(),
                                                          obsShape.size()));
      if (!velocity) {
        inputs.emplace_back(Ort::Value::CreateTensor<float>(memInfo, tsVec.data(), tsVec.size(), tsShape.data(), tsShape.size()));
      }

      std::vector<const char *> inNamesC, outNamesC;
      for (auto &n : inNames) inNamesC.push_back(n.c_str());
      for (auto &n : outNames) outNamesC.push_back(n.c_str());
      auto outputs = session.Run(Ort::RunOptions{}, inNamesC.data(), inputs.data(), inputs.size(), outNamesC.data(),
                                 outNamesC.size());

      bool        finite = true;
      std::string failReason;
      for (size_t i = 0; i < outputs.size(); ++i) {
        std::vector<float> vals;
        appendFloatValues(outputs[i], vals);
        if (!isFinite(vals.data(), vals.size())) {
          finite = false;
          failReason = "non-finite values in output '" + outNames[i] + "'";
          break;
        }
        if (outNames[i] == "actions" && vals.size() != static_cast<size_t>(actDim)) {
          finite = false;
          failReason = "actions output size " + std::to_string(vals.size()) + " != " + std::to_string(actDim);
          break;
        }
      }
      const std::string what = velocity ? ("inference @" + caseNames[ci]) : ("inference @time_step=" + std::to_string(ts));
      if (finite) {
        ok(what + " finite, shaped outputs");
      } else {
        fail(what + ": " + failReason);
      }
    }

    // Reference tables used by the controller for the motion anchor / command refs.
    // body_pos_w [1,N,3], body_quat_w [1,N,4] — required by the tracking adapter only.
    for (size_t i = 0; i < nOut; ++i) {
      const bool isBodyPos = (outNames[i] == "body_pos_w");
      const bool isBodyQuat = (outNames[i] == "body_quat_w");
      if (!isBodyPos && !isBodyQuat) continue;
      const auto &s = outShapes[i];
      const int   wantCols = isBodyPos ? 3 : 4;
      const char *name = isBodyPos ? "body_pos_w" : "body_quat_w";
      if (s.size() == 3 && s[1] >= 1 && s[2] == wantCols) {
        ok(std::string(name) + " table [" + std::to_string(s[1]) + "," + std::to_string(wantCols) + "]");
      } else {
        fail(std::string(name) + " unexpected shape");
      }
    }
    if (!velocity) {
      bool hasBodyPos = false, hasBodyQuat = false;
      for (const auto &n : outNames) {
        if (n == "body_pos_w") hasBodyPos = true;
        if (n == "body_quat_w") hasBodyQuat = true;
      }
      if (!hasBodyPos) fail("tracking model has no 'body_pos_w' table");
      if (!hasBodyQuat) fail("tracking model has no 'body_quat_w' table");
    }
  } catch (const Ort::Exception &e) {
    fail(std::string("onnxruntime exception: ") + e.what());
  } catch (const std::exception &e) {
    fail(std::string("exception: ") + e.what());
  }

  std::fprintf(stdout, "%s", report.c_str());
  if (dumpJson && jsonPath) {
    std::ofstream f(jsonPath);
    f << "{\n"
      << "  \"contract\": " << "\"" << contract << "\",\n"
      << "  \"model\": " << (modelPath.empty() ? "\"\"" : "\"" + modelPath + "\"") << ",\n"
      << "  \"obs_dim\": " << obsDim << ",\n"
      << "  \"action_dim\": " << actDim << ",\n"
      << "  \"motion_frames\": " << motionFrames << ",\n"
      << "  \"pass\": " << (allPass ? "true" : "false") << ",\n"
      << "  \"report\": " << "\"" << (report.empty() ? "no checks executed" : "see stdout") << "\"\n"
      << "}\n";
  }
  std::fprintf(stdout, "verify-onnx %s\n", allPass ? "PASS" : "FAIL");
  return allPass ? 0 : 1;
}
