#pragma once

// D5 plan-window row math: the weighted physical distance between the measured pose and one
// reference row, the global walk that chooses the plan row, the measured row conversion, and the
// plan-chaining row copy.  This header exists so that this arithmetic can be read without the
// owner runtime that owns the threads, the planner and the dispatch (src/diffusion_runtime.cc).
//
// The header is package-private.  It stays under detail/, no umbrella header includes it, and
// only the package body (src/) includes it.
//
// `PlanWindowState` is an IN/OUT BUNDLE, not a pure input struct.  It is the mechanical
// replacement for the owner members the moved bodies read, plus three pointers to the owner
// members `SelectRow` writes back.  The field names match the member names, so a moved body
// differs from its owner version only in the `member` -> `state.member` substitution.  Each
// caller fills the fields the function it calls reads; the bundle is never stored.  `packer` and
// `plan_rebase` are shared by `SelectRow` and `ChainedPlanRow`; `plan_token_rows` and
// `plan_frame_frozen` exist only for `ChainedPlanRow`.

#include <array>
#include <string>

#include "x2_rl_deploy_controller/diffusion_guidance.h"
#include "x2_rl_deploy_controller/diffusion_numerics.h"
#include "x2_rl_deploy_controller/diffusion_types.h"

namespace x2::d5 {

/// Diagnostics of one row selection.  Reported through `DiffusionStepResult` only.
struct SelectionTrace
{
  int row{-1};
  int start{-1};
  double error{0.0};
  double start_error{0.0};
  /// The local minimum the walk returned and its distance to the measurement: the robot's
  /// measured phase.  `error` above belongs to the EXECUTED frame, which is this minimum plus
  /// one, so the two together show how far ahead of the pose the command is.
  SourceTick matched_frame{0};
  double matched_error{0.0};
  int open_loop_row{-1};
  double open_loop_error{0.0};
  /// Every candidate row's weighted distance to the current measurement, so one run shows the
  /// whole error landscape and not only the row the walk stopped at.
  std::array<double, kPlanRows> curve{};
  /// Component split of the selected row and of the row that stopped the walk: root
  /// displacement (m), root orientation difference (rad), mean body offset (m).
  double selected_components[3]{0.0, 0.0, 0.0};
  double next_components[3]{0.0, 0.0, 0.0};
};

/// In/out bundle of the plan-window row math.  The names are the owner member names, so a
/// substitution is visible in the moved body.
struct PlanWindowState
{
  // --- read by SelectRow and its helpers -------------------------------------------------
  const HybridStatePacker* packer{nullptr};
  HybridRebaseFrame plan_rebase{};
  bool has_plan_states{false};
  bool has_accepted{false};
  /// The accepted plan's source tick (`accepted.source_tick`).  Read-only by value.
  SourceTick accepted_source_tick{0};
  bool guidance_active{false};
  bool guidance_clock_started{false};
  const GuidanceReference* guidance_reference{nullptr};
  const GuidanceAlignment* guidance_alignment{nullptr};
  bool has_phase{false};
  SourceTick phase_tick{0};
  SourceTick guidance_clock_origin{0};
  double pose_error_root_weight{0.0};
  double pose_error_orientation_weight{0.0};
  double pose_error_body_weight{0.0};
  int phase_lead_rows{0};
  int phase_search_back_rows{0};

  // --- read by ChainedPlanRow ------------------------------------------------------------
  /// The accepted plan's whole token window (`plan_token_rows`), indexed by window row.  Borrowed
  /// read-only: the window is 41 x 167 rows, so the bundle holds its address.
  const TokenWindow* plan_token_rows{nullptr};
  /// `config.plan_frame_frozen`: the row is already in the requested frame, so the copy is
  /// verbatim.
  bool plan_frame_frozen{false};

  // --- written by SelectRow: the owner members it reports through ------------------------
  SourceTick* last_phase_choice{nullptr};
  bool* has_phase_choice{nullptr};
  int* last_selected_row{nullptr};
};

/// Angle between the two root orientations the hybrid root block encodes.  Returns radians.
double RootRotationAngle(const HybridState& a, const HybridState& b);

/// The measured state expressed in the accepted plan's frame, using `packer` and
/// `plan_rebase`.  Both sides of a later comparison are then physical hybrid values in one frame.
bool MeasuredRowInPlanFrame(const PlanWindowState& state, const WorldState& current_state,
                            HybridState* out, std::string* error);

/// Weighted physical distance between the measured pose and one plan row.  The optional
/// `components` receives the root, orientation and body terms.
double PoseError(const PlanWindowState& state, const HybridState& measured, const HybridState& row,
                 double* components = nullptr);

/// Global search of the diffusion window.  Returns the plan row to execute, or -1 when the
/// window cannot be scored.
int SelectRow(const PlanWindowState& state, const WorldState& current_state,
              SourceTick control_tick, SelectionTrace* trace);

/// Express the 15 root dims of a physical hybrid row packed against `from` in the frame `to`.
void RetargetRootBlock(const HybridRebaseFrame& from, const HybridRebaseFrame& to,
                       HybridState* row);

/// The accepted plan's token WINDOW row `source` expressed in the frame `to`.  With
/// `plan_frame_frozen` the row is already in `to` and the copy is verbatim.  With `per_plan`
/// only the 15 root dims are retargeted from the plan's frame; the frame-free joint and body
/// dims and the frame-free latent keep the plan's values.
bool ChainedPlanRow(const PlanWindowState& state, int source, const HybridRebaseFrame& to,
                    DiffusionTokenRow* out, std::string* error);

}  // namespace x2::d5
