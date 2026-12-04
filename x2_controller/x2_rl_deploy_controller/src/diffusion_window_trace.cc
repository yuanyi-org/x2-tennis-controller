// D5 per-cycle window trace writer.
//
// The header carries the record types and the byte layout constants; this file writes the
// header of the one trace file and encodes one record.  The sink is opened on the first traced
// cycle of the process and truncated then, never reopened per record.

#include "x2_rl_deploy_controller/diffusion_window_trace.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_protocol.h"

namespace x2::d5 {

namespace {

void AppendWindowTraceHeader(std::vector<unsigned char>* out)
{
  AppendU32(out, kWindowTraceMagic);
  AppendU32(out, kWindowTraceVersion);
  AppendU32(out, static_cast<std::uint32_t>(kWindowTraceRecordBytes));
  AppendU32(out, static_cast<std::uint32_t>(kWindowRows));
  AppendU32(out, static_cast<std::uint32_t>(kStateDim));
  AppendU32(out, static_cast<std::uint32_t>(kLatentDim));
  AppendU32(out, static_cast<std::uint32_t>(kConditioningDim));
  AppendU32(out, static_cast<std::uint32_t>(kActionDim));
  out->resize(kWindowTraceHeaderBytes, 0u);
}

}  // namespace

void AppendWindowTraceRecord(std::vector<unsigned char>* out, const WindowTraceRecord& record)
{
  AppendI64(out, record.control_tick);
  AppendU32(out, static_cast<std::uint32_t>(record.step_sequence));
  AppendU32(out, static_cast<std::uint32_t>(record.step_status));
  AppendU32(out, static_cast<std::uint32_t>(record.selected_window_row));
  AppendU32(out, static_cast<std::uint32_t>(record.chosen_row));
  AppendU32(out, static_cast<std::uint32_t>(record.plan_source_tick));
  AppendU32(out, static_cast<std::uint32_t>(record.plan_frame0));
  AppendU32(out, static_cast<std::uint32_t>(record.flags));
  AppendF32(out, record.clamp_ratio);
  AppendFloatArray(out, record.rebase.data(), kWindowTraceRebaseFields);
  AppendFloatArray(out, record.window.data(), record.window.size());
  AppendFloatArray(out, record.decoder_latent.data(), record.decoder_latent.size());
  AppendFloatArray(out, record.decoder_conditioning.data(), record.decoder_conditioning.size());
  AppendFloatArray(out, record.decoder_action.data(), record.decoder_action.size());
  // Version 2: the record's wall clock, the sampler's clean mask and its initial noise.  Written
  // last so a version-1 reader still finds every earlier field at its old offset.
  std::uint64_t wall_bits = 0;
  std::memcpy(&wall_bits, &record.t_wall, sizeof(wall_bits));
  AppendU64(out, wall_bits);
  AppendByteArray(out, record.state_clean.data(), record.state_clean.size());
  AppendByteArray(out, record.latent_clean.data(), record.latent_clean.size());
  AppendFloatArray(out, record.initial_noise.data(), record.initial_noise.size());
}

WindowTraceSink& ProcessWindowTraceSink()
{
  static WindowTraceSink sink;
  return sink;
}

bool OpenWindowTraceSink(WindowTraceSink* sink)
{
  ::mkdir("logs", 0755);
  ::mkdir("logs/hardware_runs", 0755);
  const std::int64_t stamp =
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count();
  sink->path = "logs/hardware_runs/d5-window-" + std::to_string(::getpid()) + "-" +
               std::to_string(stamp) + ".bin";
  sink->stream.open(sink->path, std::ios::binary | std::ios::trunc);
  if (!sink->stream) {
    sink->path.clear();
    return false;
  }
  std::vector<unsigned char> header;
  AppendWindowTraceHeader(&header);
  sink->stream.write(reinterpret_cast<const char*>(header.data()),
                     static_cast<std::streamsize>(header.size()));
  sink->bytes = header.size();
  sink->open = true;
  return true;
}

}  // namespace x2::d5
