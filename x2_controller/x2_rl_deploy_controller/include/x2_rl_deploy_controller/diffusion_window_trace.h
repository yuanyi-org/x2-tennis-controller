#pragma once

// D5 per-cycle window trace: one fixed-size binary record per owned controller cycle, gated on
// the same `X2_DEBUG` switch and capped by the same `cycle_trace_records` key as the JSON cycle
// trace.  The record carries the whole accepted-plan token window (states AND latents), the
// selected window row and the plan-relative row it came from, the decoder's two inputs and its
// exact output, and the frame the window was packed against.  Little-endian throughout.  The
// writer also stops at a 512 MiB byte ceiling, so a long run cannot fill the disk.
// `tools/diffusion_d5/read_window_trace.py` is the single source of truth for the byte layout;
// the constants below must agree with it.

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_types.h"

namespace x2::d5 {

inline constexpr std::uint32_t kWindowTraceMagic = 0x44355754u;  // "D5WT"
inline constexpr std::uint32_t kWindowTraceVersion = 2u;
inline constexpr std::size_t kWindowTraceHeaderBytes = 64u;
inline constexpr std::uint64_t kWindowTraceByteCeiling = 512ull * 1024ull * 1024ull;
inline constexpr std::size_t kWindowTraceScalarInt32Fields = 7u;
inline constexpr std::size_t kWindowTraceRebaseFields = 7u;
/// Per-row clean-mask bits kept alongside each record (1 = the row is fixed, 0 = generated),
/// one byte per row for the state half and one for the latent half.
inline constexpr std::size_t kWindowTraceMaskRows = kWindowRows;
/// The request's explicit initial noise, one float per token.  Recorded because a sampler run
/// cannot be replayed offline without it: the controller draws it from its own generator, so any
/// re-derivation from noise alone is a different sample by construction.
inline constexpr std::size_t kWindowTraceNoiseFields =
    static_cast<std::size_t>(kWindowRows) * static_cast<std::size_t>(kTokenDim);

/// Byte length of one record, derived from the frozen contract dimensions so the header field,
/// the encoder and the reader can never drift from each other.
inline constexpr std::size_t kWindowTraceRecordBytes =
    sizeof(std::int64_t) +                               // control tick
    kWindowTraceScalarInt32Fields * sizeof(std::int32_t) +  // sequence .. flags
    sizeof(float) +                                      // clamp_ratio
    kWindowTraceRebaseFields * sizeof(float) +           // rebase frame
    static_cast<std::size_t>(kWindowRows) * static_cast<std::size_t>(kTokenDim) * sizeof(float) +
    static_cast<std::size_t>(kLatentDim) * sizeof(float) +        // decoder latent
    static_cast<std::size_t>(kConditioningDim) * sizeof(float) +  // decoder conditioning
    static_cast<std::size_t>(kActionDim) * sizeof(float) +        // decoder action
    sizeof(double) +                                      // wall clock of the record
    2u * kWindowTraceMaskRows * sizeof(std::uint8_t) +     // state and latent clean mask
    kWindowTraceNoiseFields * sizeof(float);              // the request's initial noise

/// Flag bits of the record's `flags` field.
inline constexpr std::int32_t kWindowTraceAcceptedPlan = 1 << 0;
inline constexpr std::int32_t kWindowTraceChained = 1 << 1;
inline constexpr std::int32_t kWindowTraceFrozenOrigin = 1 << 2;
/// Set when the record carries the sampler semantics below (mask and initial noise).  Version-1
/// files never set it, so one reader serves both.
inline constexpr std::int32_t kWindowTraceHasSemantics = 1 << 3;

/// One fixed-size window-trace record.  This is a plain value container; the wire layout is
/// written field by field by `AppendWindowTraceRecord` so no struct padding can leak into it.
struct WindowTraceRecord
{
  std::int64_t control_tick{0};
  std::int32_t step_sequence{0};
  std::int32_t step_status{0};
  std::int32_t selected_window_row{-1};
  std::int32_t chosen_row{-1};
  std::int32_t plan_source_tick{0};
  std::int32_t plan_frame0{0};
  std::int32_t flags{0};
  float clamp_ratio{0.0f};
  std::array<float, kWindowTraceRebaseFields> rebase{};
  std::array<float, static_cast<std::size_t>(kWindowRows) * static_cast<std::size_t>(kTokenDim)>
      window{};
  std::array<float, kLatentDim> decoder_latent{};
  std::array<float, kConditioningDim> decoder_conditioning{};
  std::array<float, kActionDim> decoder_action{};
  // Wall clock of the record.  Chosen over a monotonic counter because `samples_*.csv` already
  // carries an absolute `t_wall`, so a reader joins a plan to its measured pose with one lookup
  // and no tick-base assumption: the tick counters of the controller and the simulator do not
  // share a base, which is what made every earlier join a guess.
  double t_wall{0.0};
  std::array<std::uint8_t, kWindowTraceMaskRows> state_clean{};
  std::array<std::uint8_t, kWindowTraceMaskRows> latent_clean{};
  std::array<float, kWindowTraceNoiseFields> initial_noise{};
};

/// The per-cycle facts the step path fills as they become known.  Everything else the record
/// needs is read from the runtime state when the record is written, so an early return still
/// produces a full-size record with the float fields left at zero.
struct WindowTraceFacts
{
  std::int32_t selected_window_row{-1};
  std::int32_t chosen_row{-1};
  bool have_decoder{false};
  RawLatent decoder_latent{};
  Conditioning decoder_conditioning{};
  Action decoder_action{};
};

/// The process-wide window trace sink.  It is opened on the first traced cycle of the process and
/// truncated then, never reopened per record; the controller runs one runtime per process, so it
/// is one file per controller process.  A runtime caps its own records with `cycle_trace_records`,
/// and the sink also stops at the 512 MiB byte ceiling above.
struct WindowTraceSink
{
  bool open{false};
  std::ofstream stream;
  std::string path;
  std::uint64_t bytes{0};
};

WindowTraceSink& ProcessWindowTraceSink();
bool OpenWindowTraceSink(WindowTraceSink* sink);
void AppendWindowTraceRecord(std::vector<unsigned char>* out, const WindowTraceRecord& record);

}  // namespace x2::d5
