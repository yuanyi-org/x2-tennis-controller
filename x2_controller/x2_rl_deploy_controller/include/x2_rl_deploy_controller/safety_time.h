#pragma once

#include <cstdint>

// ROS-free strong types for the monotonic time values used at the safety seam.
// The explicit constructors permit values from clock APIs without allowing an integer to
// silently become a time value.  There are no arithmetic operators on these types, so a
// millisecond value cannot be divided and passed as a typed value by accident.
namespace safety_time
{
class MonotonicTimeUs final
{
 public:
  constexpr explicit MonotonicTimeUs(std::int64_t count) noexcept : count_(count) {}

  constexpr std::int64_t count() const noexcept { return count_; }

 private:
  std::int64_t count_;
};

class MonotonicTimeMs final
{
 public:
  constexpr explicit MonotonicTimeMs(std::int64_t count) noexcept : count_(count) {}

  constexpr std::int64_t count() const noexcept { return count_; }

 private:
  std::int64_t count_;
};

/// Convert one monotonic microsecond value to whole monotonic milliseconds.
constexpr MonotonicTimeMs ToMilliseconds(MonotonicTimeUs time_us) noexcept
{
  return MonotonicTimeMs(time_us.count() / 1000);
}
}  // namespace safety_time
