#pragma once

// Single owner for the two D5 helpers that more than one D5 translation unit needs.
//
// These names used to sit in the anonymous namespace of src/diffusion_runtime.cc.  The runtime
// is now one translation unit per concern, so each helper is defined here exactly once: the
// functions are inline and only the translation units that use them include this header.  The
// bodies are the ones diffusion_runtime.cc had; this header only moved them.
//
// Both names are used by the owner and by one other module, which is why they are shared here:
//   - `IsFinite`: the owner and the worker payload codecs both refuse non-finite input.
//   - `SleepMillis`: the owner warmup wait and the spawned-executor close path both bound a
//     short wait.
// Every other helper of the old anonymous namespace belongs to exactly one module and moved
// into that module instead.

#include "x2_rl_deploy_controller/diffusion_types.h"

#include <chrono>
#include <cmath>
#include <thread>

namespace x2::d5 {

inline bool IsFinite(float value)
{
  return std::isfinite(value);
}

inline bool IsFinite(const Vector3& value)
{
  return IsFinite(value[0]) && IsFinite(value[1]) && IsFinite(value[2]);
}

inline bool IsFinite(const QuaternionWxyz& value)
{
  return IsFinite(value[0]) && IsFinite(value[1]) && IsFinite(value[2]) && IsFinite(value[3]);
}

inline bool IsFinite(const WorldState& state)
{
  if (!IsFinite(state.root_position) || !IsFinite(state.root_quaternion_wxyz) ||
      !IsFinite(state.root_linear_velocity) || !IsFinite(state.root_angular_velocity)) {
    return false;
  }
  for (const Vector3& position : state.body_positions) {
    if (!IsFinite(position)) return false;
  }
  for (const Vector3& velocity : state.body_linear_velocities) {
    if (!IsFinite(velocity)) return false;
  }
  return true;
}

inline bool IsFinite(const Conditioning& conditioning)
{
  for (float value : conditioning) {
    if (!IsFinite(value)) return false;
  }
  return true;
}

inline bool IsFinite(const RawLatent& latent)
{
  for (float value : latent) {
    if (!IsFinite(value)) return false;
  }
  return true;
}

inline bool IsFinite(const TokenWindow& tokens)
{
  for (const DiffusionTokenRow& row : tokens) {
    for (float value : row) {
      if (!IsFinite(value)) return false;
    }
  }
  return true;
}

inline bool IsFinite(const Action& action)
{
  for (float value : action) {
    if (!IsFinite(value)) return false;
  }
  return true;
}

inline bool IsFinite(const LatentPlan& plan)
{
  for (const RawLatent& row : plan) {
    if (!IsFinite(row)) return false;
  }
  return true;
}

inline void SleepMillis(int milliseconds)
{
  if (milliseconds <= 0) return;
  std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
}

}  // namespace x2::d5
