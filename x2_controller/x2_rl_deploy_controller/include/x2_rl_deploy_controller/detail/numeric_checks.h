#pragma once

// Single owner for the numeric predicates and the monotonic clock read that the controller
// translation units used to copy.
//
// Every predicate answers one question: are all covered elements finite?  No tolerance, no
// rounding and no normalization is applied here.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <vector>

namespace x2::detail {

inline bool AllFinite(const float *data, std::size_t count)
{
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(data[i])) return false;
  }
  return true;
}

inline bool AllFinite(const double *values, std::size_t count)
{
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(values[i])) return false;
  }
  return true;
}

inline bool AllFinite(const std::vector<double> &values)
{
  return std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); });
}

inline bool Finite(double value)
{
  return std::isfinite(value);
}

inline bool Finite(float value)
{
  return std::isfinite(value);
}

inline bool Finite(const std::vector<double> &values)
{
  for (double value : values) {
    if (!Finite(value)) return false;
  }
  return true;
}

inline bool Finite(const std::vector<float> &values)
{
  for (float value : values) {
    if (!Finite(value)) return false;
  }
  return true;
}

inline bool Finite(const std::array<double, 3> &values)
{
  for (double value : values) {
    if (!Finite(value)) return false;
  }
  return true;
}

/// Microseconds of CLOCK_MONOTONIC.  A failed read returns 0, which every caller treats as an
/// unusable sample.
inline std::int64_t MonotonicNowUs()
{
  struct timespec ts
  {
  };
  if (::clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
  return static_cast<std::int64_t>(ts.tv_sec) * 1000000LL +
         static_cast<std::int64_t>(ts.tv_nsec) / 1000LL;
}

}  // namespace x2::detail
