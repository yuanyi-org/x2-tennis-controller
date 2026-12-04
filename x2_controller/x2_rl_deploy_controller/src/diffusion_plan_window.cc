// D5 plan-window row math.
//
// The header carries the in/out bundle and the declarations; this file holds the bodies moved
// from src/diffusion_runtime.cc (R5b, R5c), including their tuning notes.  Apart from the
// mechanical access substitutions, these bodies are the originals.

#include "x2_rl_deploy_controller/detail/diffusion_plan_window.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>

namespace x2::d5 {

/// The measured state expressed in the accepted plan's frame: the same world-to-hybrid
/// transform the packer applies to a measured row, with the plan's own rebase frame, then the
/// inverse of the statistics-only normalization.  Both sides of the comparison are then
/// physical hybrid values in one frame: root displacement in metres, body offsets in metres
/// relative to each row's own root, root orientation as a rotation matrix pair.
bool MeasuredRowInPlanFrame(const PlanWindowState& state, const WorldState& current_state,
                            HybridState* out, std::string* error)
{
  if (state.packer == nullptr) {
    if (error != nullptr) *error = "the owner runtime has no state packer";
    return false;
  }
  if (out == nullptr) {
    if (error != nullptr) *error = "the measured row output is null";
    return false;
  }
  HybridState normalized{};
  std::string pack_error;
  if (!state.packer->NormalizeWorldStateRow(current_state, state.plan_rebase, &normalized, &pack_error)) {
    if (error != nullptr) {
      *error = pack_error.empty() ? std::string("the measured row could not be rebased")
                                  : pack_error;
    }
    return false;
  }
  std::string denormalize_error;
  if (!state.packer->DenormalizeState(normalized, out, &denormalize_error)) {
    if (error != nullptr) {
      *error = denormalize_error.empty() ? std::string("the measured row could not be denormalized")
                                         : denormalize_error;
    }
    return false;
  }
  return true;
}

/// Angle between the two root orientations the hybrid root block encodes.  The block is the
/// first matrix column then the second (`diffusion_numerics.h`); the third column is their
/// cross product.  Returns radians.
double RootRotationAngle(const HybridState& a, const HybridState& b)
{
  const auto column = [](const HybridState& s, int offset, double* out) {
    double norm = 0.0;
    for (int i = 0; i < 3; ++i) norm += static_cast<double>(s[offset + i]) * s[offset + i];
    norm = std::sqrt(norm);
    if (!(norm > 0.0)) {
      out[0] = 1.0;
      out[1] = 0.0;
      out[2] = 0.0;
      return;
    }
    for (int i = 0; i < 3; ++i) out[i] = static_cast<double>(s[offset + i]) / norm;
  };
  double a0[3], a1[3], b0[3], b1[3];
  column(a, 3, a0);
  column(a, 6, a1);
  column(b, 3, b0);
  column(b, 6, b1);
  const auto axes = [](const double* c0, const double* c1, double* c2) {
    c2[0] = c0[1] * c1[2] - c0[2] * c1[1];
    c2[1] = c0[2] * c1[0] - c0[0] * c1[2];
    c2[2] = c0[0] * c1[1] - c0[1] * c1[0];
  };
  double a2[3], b2[3];
  axes(a0, a1, a2);
  axes(b0, b1, b2);
  const double* ra[3] = {a0, a1, a2};
  const double* rb[3] = {b0, b1, b2};
  double trace = 0.0;
  for (int i = 0; i < 3; ++i) {
    double sum = 0.0;
    for (int k = 0; k < 3; ++k) sum += ra[k][i] * rb[k][i];
    trace += sum;
  }
  const double cosine = std::min(1.0, std::max(-1.0, (trace - 1.0) * 0.5));
  return std::acos(cosine);
}

/// Weighted physical distance between the measured pose and one plan row.  The body term is
/// the mean per-body offset, as the tracking reward computes it, and carries the largest
/// weight; the two root terms break the phase ties that a repeated posture would leave.
double PoseError(const PlanWindowState& state, const HybridState& measured,
                 const HybridState& row, double* components)
{
  double root = 0.0;
  for (int i = 0; i < 3; ++i) {
    const double delta = static_cast<double>(measured[i]) - static_cast<double>(row[i]);
    root += delta * delta;
  }
  double body = 0.0;
  for (int index = 0; index < kBodyCount; ++index) {
    double square = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
      const std::size_t slot = static_cast<std::size_t>(15 + 3 * index + axis);
      const double delta = static_cast<double>(measured[slot]) - static_cast<double>(row[slot]);
      square += delta * delta;
    }
    body += std::sqrt(square);
  }
  const double root_delta = std::sqrt(root);
  const double angle_delta = RootRotationAngle(measured, row);
  const double body_delta = body / static_cast<double>(kBodyCount);
  if (components != nullptr) {
    components[0] = root_delta;
    components[1] = angle_delta;
    components[2] = body_delta;
  }
  return state.pose_error_root_weight * root_delta +
         state.pose_error_orientation_weight * angle_delta +
         state.pose_error_body_weight * body_delta;
}

/// Global search of the diffusion window.  It starts one frame before the phase reached (at the
/// first frame of the motion on the first selection of an engagement) and scores EVERY candidate
/// up to the end of the window, `kPlanRows` frames, then returns the smallest error.  An early
/// stop at the first increase is not used: it pins the reference once the pose sits at the frame
/// the walk just chose.  ``open_loop_row`` is the row the legacy one-row-per-tick mapping would
/// have taken from the same measurement, kept as the run's own comparison.
int SelectRow(const PlanWindowState& state, const WorldState& current_state, SourceTick control_tick, SelectionTrace* trace)
{
  if (trace != nullptr) *trace = SelectionTrace{};
  if (!state.has_plan_states || !state.has_accepted) return -1;
  // The pose walk needs a FIXED timeline to match against.  The accepted plan is re-anchored to
  // the robot's own measurement every cycle, so its first row is the measurement itself and its
  // later rows belong to the reference trajectory the robot may be off.  Matching against that
  // plan therefore measures the tracking error, not the phase; measured 2026-10-13, the walk
  // locked on row 0 and stretched the reference 2.6x-5x.  The guidance reference table is the
  // fixed timeline: its frames do not move once the engagement alignment is computed.
  if (!state.guidance_active || !state.guidance_clock_started || state.guidance_reference == nullptr ||
      state.guidance_alignment == nullptr || state.guidance_reference->frames.empty()) {
    return -1;
  }
  HybridState measured{};
  if (!MeasuredRowInPlanFrame(state, current_state, &measured, nullptr)) return -1;
  const int frame_count = static_cast<int>(state.guidance_reference->frames.size());
  const auto error_at = [&](int frame, double* out, double* components) -> bool {
    if (frame < 0 || frame >= frame_count) return false;
    const WorldState aligned = AlignReferenceFrame(
        state.guidance_reference->frames[static_cast<std::size_t>(frame)], *state.guidance_alignment);
    HybridState normalized{};
    std::string text;
    if (state.packer == nullptr ||
        !state.packer->NormalizeWorldStateRow(aligned, state.plan_rebase, &normalized, &text)) {
      return false;
    }
    HybridState hybrid{};
    if (!state.packer->DenormalizeState(normalized, &hybrid, &text)) return false;
    *out = PoseError(state, measured, hybrid, components);
    return true;
  };
  // Walk start: `phase_search_back_rows` frames BEFORE the phase reached on the previous tick
  // (1 by default).  The walk may therefore return an earlier frame, and the executed frame is
  // the minimum plus `phase_lead_rows` (see below), so the robot is always asked for a frame its
  // pose does not match yet.  That lead is the only source of
  // tracking drive: executing the frame the pose matches gives a fixed point, because that row
  // commands "stay where you are", so the pose does not move and the next search finds the same
  // frame again (measured 2026-10-13: 0.02 rows per tick, a frozen reference).  The first
  // selection of an engagement starts at the first frame of the motion, so the very first
  // command is already a later frame than the matched one.
  int start_frame = 0;
  if (state.has_phase) {
    const SourceTick reached =
        state.phase_tick > state.guidance_clock_origin ? state.phase_tick - state.guidance_clock_origin : 0;
    start_frame = reached > 0 ? static_cast<int>(reached) - state.phase_search_back_rows : 0;
  }
  if (start_frame < 0) start_frame = 0;
  if (start_frame >= frame_count) start_frame = frame_count - 1;
  double best_error = 0.0;
  double best_components[3] = {0.0, 0.0, 0.0};
  if (!error_at(start_frame, &best_error, best_components)) return -1;
  // GLOBAL search over the whole diffusion window.  The earlier walk stopped at the first
  // increase.  That pins the reference as soon as the pose sits at the frame the walk just
  // chose, because the smallest error in the window is then the walk's own start, so the chosen
  // frame is the previous phase and the reference stops (measured 2026-10-13: four jumps, then
  // 30 s unchanged, 1547 control frames).  The window is the plan's own horizon, `kPlanRows`
  // frames (0.64 s at 50 Hz), which bounds the search: every candidate in it is scored and the
  // smallest error wins.  A better match further ahead is therefore found, and the whole window
  // is reported in the curve, so one run shows the landscape the choice came from.
  int best_frame = start_frame;
  const double start_error = best_error;
  std::array<double, kPlanRows> curve{};
  curve[0] = best_error;
  int curve_length = 1;
  const int window_last = std::min(start_frame + kPlanRows - 1, frame_count - 1);
  for (int frame = start_frame + 1; frame <= window_last; ++frame) {
    double error = 0.0;
    double components[3] = {0.0, 0.0, 0.0};
    if (!error_at(frame, &error, components)) break;
    if (curve_length < kPlanRows) {
      curve[static_cast<std::size_t>(curve_length++)] = error;
    }
    if (error < best_error) {
      best_frame = frame;
      best_error = error;
      for (int i = 0; i < 3; ++i) best_components[i] = components[i];
    }
  }
  // The executed frame is `phase_lead_rows` PAST the matched minimum, clamped to the timeline:
  // the reference must lead the robot.  `best_frame` stays the frame the measurement matches, which is the robot's
  // measured phase and the number that says whether the reference is on schedule or stretched.
  const int selected_frame =
      std::min(best_frame + state.phase_lead_rows, frame_count - 1);
  double selected_error = best_error;
  double selected_components[3] = {best_components[0], best_components[1], best_components[2]};
  double after_components[3] = {0.0, 0.0, 0.0};
  if (selected_frame != best_frame) {
    // The executed frame is the minimum plus one, so its distance to the measurement is not the
    // minimum's; it is what the command asks for, and it is reported as `selected_error`.
    double error = 0.0;
    double components[3] = {0.0, 0.0, 0.0};
    if (error_at(selected_frame, &error, components)) {
      selected_error = error;
      for (int i = 0; i < 3; ++i) selected_components[i] = components[i];
    }
  }
  {
    // The frame after the executed one, best effort: outside the window at the end of the
    // timeline, where it keeps `next_components` empty.
    double after_error = 0.0;
    error_at(selected_frame + 1, &after_error, after_components);
  }
  // The row the wall-clock mapping would execute for this same measurement, so every run carries
  // its own comparison between the measured phase and the on-schedule phase.
  const int clock_frame = static_cast<int>(std::min<SourceTick>(
      control_tick > state.guidance_clock_origin ? control_tick - state.guidance_clock_origin : 0,
      static_cast<SourceTick>(frame_count - 1)));
  double clock_error = 0.0;
  const bool clock_scored = error_at(clock_frame, &clock_error, nullptr);
  const SourceTick clock_phase = state.guidance_clock_origin + static_cast<SourceTick>(clock_frame);
  const SourceTick clock_offset =
      clock_phase > state.accepted_source_tick ? clock_phase - state.accepted_source_tick : 0;
  const SourceTick best_phase = state.guidance_clock_origin + static_cast<SourceTick>(selected_frame);
  *state.last_phase_choice = best_phase;
  *state.has_phase_choice = true;
  const SourceTick row_offset = best_phase > state.accepted_source_tick ? best_phase - state.accepted_source_tick : 0;
  const int row = static_cast<int>(std::min<SourceTick>(row_offset, kPlanRows - 1));
  *state.last_selected_row = row;
  if (trace != nullptr) {
    trace->row = row;
    trace->start = start_frame;
    trace->error = selected_error;
    trace->start_error = start_error;
    trace->matched_frame = state.guidance_clock_origin + static_cast<SourceTick>(best_frame);
    trace->matched_error = best_error;
    trace->open_loop_row = static_cast<int>(std::min<SourceTick>(clock_offset, kPlanRows - 1));
    trace->open_loop_error = clock_scored ? clock_error : 0.0;
    trace->curve = curve;
    for (int i = 0; i < 3; ++i) {
      trace->selected_components[i] = selected_components[i];
      trace->next_components[i] = after_components[i];
    }
  }
  return row;
}

/// Express the 15 root dims (0..14) of a physical hybrid row packed against `from` in the frame
/// `to`.  The packer rebases the root position (dims 0..2) and linear velocity (dims 9..11) as
/// `R^T (world - frame)` and the angular velocity (dims 12..14) as `R^T world`, with the root
/// rotation (dims 3..8) the Rot6D of `R_frame^T R_root`.  Moving the frame therefore translates
/// the two subtracted triplets and pre-rotates the angular velocity and both relative-rotation
/// columns by the yaw difference.  The 120 joint and body dims are frame-free.
void RetargetRootBlock(const HybridRebaseFrame& from, const HybridRebaseFrame& to,
                       HybridState* row)
{
  const double delta = from.yaw - to.yaw;
  const double shift_position[3] = {from.position[0] - to.position[0],
                                    from.position[1] - to.position[1],
                                    from.position[2] - to.position[2]};
  const double shift_velocity[3] = {from.linear_velocity[0] - to.linear_velocity[0],
                                    from.linear_velocity[1] - to.linear_velocity[1],
                                    from.linear_velocity[2] - to.linear_velocity[2]};
  const double c_to = std::cos(to.yaw), s_to = std::sin(to.yaw);
  const double c_delta = std::cos(delta), s_delta = std::sin(delta);
  // Position and linear velocity: R_t^T (v_f - v_t) + R(delta) h.
  const int anchored[2] = {0, 9};
  const double* shifts[2] = {shift_position, shift_velocity};
  for (int group = 0; group < 2; ++group) {
    const int offset = anchored[group];
    const double x = (*row)[static_cast<std::size_t>(offset)];
    const double y = (*row)[static_cast<std::size_t>(offset + 1)];
    const double z = (*row)[static_cast<std::size_t>(offset + 2)];
    (*row)[static_cast<std::size_t>(offset)] =
        static_cast<float>(c_to * shifts[group][0] + s_to * shifts[group][1] + c_delta * x - s_delta * y);
    (*row)[static_cast<std::size_t>(offset + 1)] =
        static_cast<float>(-s_to * shifts[group][0] + c_to * shifts[group][1] + s_delta * x + c_delta * y);
    (*row)[static_cast<std::size_t>(offset + 2)] = static_cast<float>(z);
  }
  // Angular velocity (dims 12..14) and the two relative-rotation columns (dims 3..5, 6..8):
  // R(delta) h, no frame translation.
  const int rotated[3] = {12, 3, 6};
  for (int group = 0; group < 3; ++group) {
    const int offset = rotated[group];
    const double x = (*row)[static_cast<std::size_t>(offset)];
    const double y = (*row)[static_cast<std::size_t>(offset + 1)];
    const double z = (*row)[static_cast<std::size_t>(offset + 2)];
    (*row)[static_cast<std::size_t>(offset)] = static_cast<float>(c_delta * x - s_delta * y);
    (*row)[static_cast<std::size_t>(offset + 1)] = static_cast<float>(s_delta * x + c_delta * y);
    (*row)[static_cast<std::size_t>(offset + 2)] = static_cast<float>(z);
  }
}

/// The accepted plan's token WINDOW row `source` expressed in the frame `to`.  With
/// `plan_frame_frozen` the row is already in `to` and the copy is verbatim.  With `per_plan`
/// only the 15 root dims are retargeted from the plan's frame; the frame-free joint and body
/// dims and the frame-free latent keep the plan's values.
bool ChainedPlanRow(const PlanWindowState& state, int source, const HybridRebaseFrame& to,
                    DiffusionTokenRow* out, std::string* error)
{
  *out = (*state.plan_token_rows)[static_cast<std::size_t>(source)];
  if (state.plan_frame_frozen) return true;
  HybridState token{};
  for (int column = 0; column < kStateDim; ++column)
    token[static_cast<std::size_t>(column)] = (*out)[static_cast<std::size_t>(column)];
  HybridState physical{};
  if (!state.packer->DenormalizeState(token, &physical, error)) return false;
  RetargetRootBlock(state.plan_rebase, to, &physical);
  HybridState normalized{};
  if (!state.packer->NormalizeState(physical, &normalized, error)) return false;
  for (int column = 0; column < 15; ++column)
    (*out)[static_cast<std::size_t>(column)] = normalized[static_cast<std::size_t>(column)];
  return true;
}

}  // namespace x2::d5
