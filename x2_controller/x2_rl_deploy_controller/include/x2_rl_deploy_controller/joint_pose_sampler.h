#pragma once

// Bounded x0 Euler sampling of the 68-channel joint-pose window, and the ONNX Runtime wrapper for
// the graph that predicts `x0_hat`.
//
// The sampler is the joint-pose member of the flow family.  It reuses the shared, ORT-free grid
// (`x2::d5::FlowGrid`, `BuildFlowGrid`) and reproduces mjlab
// `tasks/tracking/joint_pose/runner.py::sample` exactly:
//   rows 0..7  = the clean measured history, level 0, reproduced unchanged;
//   rows 8..40 = the caller's noise at the highest level, then one Euler update per grid step;
//   step ids   = (source, source) on rows 8..40 and (0, 0) on rows 0..7, both id slots equal
//                because this window is one state slice and has no latent slice;
//   update     = x <- ratio * x + (1 - ratio) * x0_hat on rows 8..40 only, where
//                ratio = (destination / scale) / (source / scale) in float32.
//
// The window-level sampler in `x2::d5` is NOT reused and NOT changed: it is hard-wired to the
// 167-channel token window and to the request clean mask, and this family has neither.

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_flow_grid.h"
#include "x2_rl_deploy_controller/joint_pose_types.h"
#include "x2_rl_deploy_controller/ort_provider_config.h"

namespace x2::joint_pose
{
/// Per-row integer level ids: `[row][state, latent]`, both slots equal for this window.
using JointPoseStepIds = std::array<std::array<long long, 2>, kWindowRows>;

/// Owner denoiser call: noisy window + step ids -> x0 prediction.  Production binds
/// `JointPoseDenoiserModel`; a deterministic test binds a pure function.
using JointPoseDenoiserCall = std::function<bool(const JointPoseWindow &tokens,
                                                const JointPoseStepIds &step_ids,
                                                JointPoseWindow *x0_hat, std::string *error)>;

/// Descend `grid` from `clean_history` and `initial_noise`.
///
/// Refused, with the output untouched: a grid that is not valid, a step count or max level
/// outside the shared frozen bounds, a ladder that does not start at the max level, end at zero
/// and strictly descend, an empty denoiser callback, a null output, a non-finite clean history or
/// initial noise, a non-finite prediction, and a source level of zero (the denoiser is never
/// called at level zero).
bool RunJointPoseEuler(const JointPoseDenoiserCall &denoiser, const x2::d5::FlowGrid &grid,
                       const JointPoseWindow &clean_history, const JointPoseWindow &initial_noise,
                       JointPoseWindow *window_out, std::string *error);

/// The denoiser graph: float32 `noisy_tokens[1,41,68]` + int64 `step_ids[1,41,2]` ->
/// float32 `x0_hat[1,41,68]`.  Created from verified bundle bytes with the controller-selected
/// execution provider.  Every declared name, element type and trailing axis is checked at
/// creation; a mismatch is a load error, never a runtime fallback.
class JointPoseDenoiserModel
{
 public:
  ~JointPoseDenoiserModel();
  JointPoseDenoiserModel(JointPoseDenoiserModel &&) noexcept;
  JointPoseDenoiserModel &operator=(JointPoseDenoiserModel &&) noexcept;
  JointPoseDenoiserModel(const JointPoseDenoiserModel &) = delete;
  JointPoseDenoiserModel &operator=(const JointPoseDenoiserModel &) = delete;

  static std::unique_ptr<JointPoseDenoiserModel> CreateFromBytes(const std::vector<unsigned char> &onnx_bytes,
                                                                const OrtExecutionProviderConfig &provider,
                                                                std::string *error);

  /// One inference.  Refuses a non-finite input, a session that is not loaded and a null output.
  bool Run(const JointPoseWindow &tokens, const JointPoseStepIds &step_ids, JointPoseWindow *x0_hat,
           std::string *error) const;

 private:
  JointPoseDenoiserModel();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace x2::joint_pose
