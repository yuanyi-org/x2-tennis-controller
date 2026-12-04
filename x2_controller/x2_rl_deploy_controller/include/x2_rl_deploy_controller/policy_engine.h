#pragma once

// ROS-free and ONNX-Runtime-free action-engine boundary for source runners.
//
// An implementation receives and returns plain vectors.  Production supplies an ONNX Runtime
// implementation from ort_policy_engine.h; offline tests supply a scripted implementation.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct EngineInput
{
  // `observation` is the flat input used by the legacy action engines. Reference-family
  // runners may also provide the immutable request pieces below; action-only engines leave
  // them empty.
  std::vector<float> observation;
  std::vector<float> reference;
  std::vector<float> conditioning;
  std::vector<float> previous_action;
  float time_step{0.0F};
  std::uint64_t tick{0};
  std::uint64_t generation{0};
  std::uint64_t step_token{0};
};

struct EngineOutput
{
  std::vector<float> action;
  // Tracking engines return the reference row consumed by the next observation.
  std::vector<float> reference_position;
  std::vector<float> reference_velocity;
  // Row-major [body_count, 4] quaternions in w, x, y, z order.  The vector is empty for
  // engines that do not publish body reference orientation.
  std::vector<float> reference_body_quaternion;
  std::size_t body_count{0};
  // The engine copies the submitted request token into its output. This gives reference-family
  // runners a stable candidate identity without making the engine own runner bookkeeping.
  std::uint64_t step_token{0};
};

class PolicyEngine
{
 public:
  virtual ~PolicyEngine() = default;

  // Called on the runner's private preparation thread when an accepted Warm() request starts
  // preparation. It may perform first-call preparation and may take an arbitrary amount of time.
  // Warm() never calls this method on the manager thread.
  virtual bool Prepare(std::string* error) = 0;

  // Called once per Produce() on the calling manager thread after Prepare() succeeds.
  virtual bool Run(const EngineInput& input, EngineOutput* output, std::string* error) = 0;
};

using ActionEngine = PolicyEngine;
