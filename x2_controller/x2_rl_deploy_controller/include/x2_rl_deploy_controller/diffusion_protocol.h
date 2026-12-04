#pragma once

// D5 worker protocol: the frozen lifecycle and status names, the immutable task identity, the
// one bounded framing protocol between the owner and the planner worker, the payload codecs it
// carries, and the little-endian payload writer and reader that the codecs and the per-cycle
// window trace share.
//
// All integers and IEEE-754 floats are written little-endian with explicit byte shifts, so the
// channel is portable between the x86 host and any later target build.  No ROS type appears
// here.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_types.h"

namespace x2::d5 {

// ---------------------------------------------------------------------------
// Lifecycle and status
// ---------------------------------------------------------------------------

enum class DiffusionLifecycle
{
  LOADING = 0,
  BOOTSTRAPPING,
  WARMING,
  READY,
  ACTIVE,
  FAULT,
  RELEASED,
  SHUTDOWN,
};

const char* DiffusionLifecycleName(DiffusionLifecycle lifecycle);

/// Explicit per-tick outcome.  Only ACTION returns an action; every other value is
/// fail-closed and must not synthesize a zero/standing action or hold a latent forever.
enum class DiffusionStatus
{
  ACTION = 0,
  WAITING_FOR_PLAN,
  BOOTSTRAP_REQUIRED,
  AWAITING_EXECUTION_ACK,
  PLAN_NOT_YET_VALID,
  PLAN_EXHAUSTED,
  SOURCE_TOO_OLD,
  SOURCE_IN_FUTURE,
  INVALID_PLAN,
  PLANNER_FAILURE,
  DECODE_FAILURE,
  INVALID_INPUT,
  RESET,
  RELEASED,
  SHUTDOWN,
};

const char* DiffusionStatusName(DiffusionStatus status);

// ---------------------------------------------------------------------------
// Wire layout constants
// ---------------------------------------------------------------------------

inline constexpr std::size_t kTokenValueCount =
    static_cast<std::size_t>(kWindowRows) * static_cast<std::size_t>(kTokenDim);
inline constexpr std::size_t kMaxIdentityStringBytes = 4096;
inline constexpr std::size_t kMaxErrorTextBytes = 4096;

/// Wire layout constants of the one worker framing protocol.  All integers and IEEE-754
/// floats are written little-endian with explicit byte shifts, so the channel is portable
/// between the x86 host and any later target build.
inline constexpr std::uint32_t kWorkerFrameMagic = 0x46573544u;  // bytes 'D','5','W','F'
inline constexpr std::uint16_t kWorkerFrameVersion = 1u;
inline constexpr std::size_t kWorkerFrameHeaderBytes = 16u;
// Bumped from 1 to 2 when the planner-request payload gained its guidance mode, from 2 to 3
// when it gained the sampler block after the alpha schedule, from 3 to 4 when it gained the
// fixed velocity-guidance spec block after the guidance mode, and from 4 to 5 when that spec
// gained its gradient-clip field.  An older worker must refuse the frame loudly instead of
// misreading the following fields.
inline constexpr std::uint32_t kPayloadVersion = 5u;

// ---------------------------------------------------------------------------
// Little-endian payload writer and reader
//
// The writer appends to one byte vector.  Every reader accessor leaves the reader in a failed
// state after an overrun, and the codecs reject a payload that is not consumed exactly.
// ---------------------------------------------------------------------------

void AppendU16(std::vector<unsigned char>* out, std::uint16_t value);
void AppendU32(std::vector<unsigned char>* out, std::uint32_t value);
void AppendI32(std::vector<unsigned char>* out, std::int32_t value);
void AppendU64(std::vector<unsigned char>* out, std::uint64_t value);
void AppendI64(std::vector<unsigned char>* out, std::int64_t value);
void AppendF32(std::vector<unsigned char>* out, float value);
void AppendFloatArray(std::vector<unsigned char>* out, const float* values, std::size_t count);
void AppendByteArray(std::vector<unsigned char>* out, const unsigned char* values, std::size_t count);
void AppendString(std::vector<unsigned char>* out, const std::string& value);

/// Strict sequential reader.  Every accessor leaves the reader in a failed state after an
/// overrun, and the codecs reject a payload that is not consumed exactly.
class PayloadReader
{
 public:
  PayloadReader(const unsigned char* data, std::size_t size) : data_(data), size_(size) {}

  bool ok() const { return ok_; }
  bool AtEnd() const { return ok_ && position_ == size_; }
  std::size_t position() const { return position_; }

  std::uint16_t ReadU16()
  {
    if (!Take(2)) return 0;
    return static_cast<std::uint16_t>(data_[position_ - 2]) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(data_[position_ - 1]) << 8);
  }

  std::uint32_t ReadU32()
  {
    if (!Take(4)) return 0;
    std::uint32_t value = 0;
    for (int index = 0; index < 4; ++index) {
      value |= static_cast<std::uint32_t>(data_[position_ - 4 + index]) << (8 * index);
    }
    return value;
  }

  std::uint64_t ReadU64()
  {
    if (!Take(8)) return 0;
    std::uint64_t value = 0;
    for (int index = 0; index < 8; ++index) {
      value |= static_cast<std::uint64_t>(data_[position_ - 8 + index]) << (8 * index);
    }
    return value;
  }

  std::int64_t ReadI64() { return static_cast<std::int64_t>(ReadU64()); }

  /// Signed 32-bit field, the counterpart of `AppendI32`.
  std::int32_t ReadI32() { return static_cast<std::int32_t>(ReadU32()); }

  float ReadF32()
  {
    const std::uint32_t bits = ReadU32();
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  std::string ReadString(std::size_t max_bytes)
  {
    const std::uint32_t size = ReadU32();
    if (!ok_) return std::string();
    if (size > max_bytes) {
      ok_ = false;
      return std::string();
    }
    if (!Take(size)) return std::string();
    const char* begin = reinterpret_cast<const char*>(data_ + position_ - size);
    return std::string(begin, size);
  }

  bool ReadFloatArray(float* values, std::size_t count)
  {
    for (std::size_t index = 0; index < count; ++index) {
      if (!ok_) return false;
      values[index] = ReadF32();
    }
    return ok_;
  }

  bool ReadByteArray(unsigned char* values, std::size_t count)
  {
    if (!Take(count)) return false;
    std::memcpy(values, data_ + position_ - count, count);
    return true;
  }

  void Fail() { ok_ = false; }

 private:
  bool Take(std::size_t count)
  {
    if (!ok_) return false;
    if (count > size_ - position_) {
      ok_ = false;
      return false;
    }
    position_ += count;
    return true;
  }

  const unsigned char* data_{nullptr};
  std::size_t size_{0};
  std::size_t position_{0};
  bool ok_{true};
};

void AppendTokenWindow(std::vector<unsigned char>* out, const TokenWindow& tokens);
bool ReadTokenWindow(PayloadReader* reader, TokenWindow* tokens);

void AppendTaskIdentity(std::vector<unsigned char>* out, const TaskIdentity& task);
bool ReadTaskIdentity(PayloadReader* reader, TaskIdentity* task);

// ---------------------------------------------------------------------------
// Worker framing and payload codecs
// ---------------------------------------------------------------------------

/// One bounded framing protocol for the worker channel.  The frame header is
/// magic/version/kind/payload_bytes; a payload larger than `kMaxWorkerMessageBytes` is a
/// hard error.
enum class WorkerMessageKind : std::uint32_t
{
  READY = 1,
  PLANNER_REQUEST = 2,
  PLANNER_RESULT = 3,
  SHUTDOWN = 4,
};

bool EncodeWorkerFrame(WorkerMessageKind kind, const std::vector<unsigned char>& payload,
                       std::vector<unsigned char>* frame, std::string* error);
bool DecodeWorkerFrame(const unsigned char* data, std::size_t size, WorkerMessageKind* kind,
                       std::vector<unsigned char>* payload, std::string* error);

bool EncodePlannerRequestPayload(const PlannerRequest& request, std::vector<unsigned char>* payload,
                                 std::string* error);
bool DecodePlannerRequestPayload(const unsigned char* data, std::size_t size, PlannerRequest* request,
                                 std::string* error);
bool EncodePlannerResultPayload(const PlannerResult& result, std::vector<unsigned char>* payload,
                                std::string* error);
bool DecodePlannerResultPayload(const unsigned char* data, std::size_t size, PlannerResult* result,
                                std::string* error);

}  // namespace x2::d5
