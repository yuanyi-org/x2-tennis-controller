// One owner for the test-only assertion helpers and the counters they increment.
//
// Every test executable links its own copy of the counters below, so a suite that splits its
// translation units (the diffusion runtime suite, the hardware logic suite) still reports one
// total.  The names are the spellings the suites already print; each name below is the same
// variable, so `failures` and `g_failures` cannot drift apart.  A test file names the spelling
// it uses with a `using x2_test::<name>;` declaration.
//
// The reported message shape is the one every suite already printed: `FAIL <file>:<line>: <text>`,
// written to stderr (unbuffered, so a failure keeps its place in the output).
//
// CHECK is shared by every suite.  CHECK_NEAR and CHECK_EQ are not: their tolerance expression and
// their message differ per suite, and the difference is part of what the suite asserts.  Each
// distinct form is defined once below; a file that uses a form other than the plain one keeps the
// macro name its call sites already use and names the form:
//
//   #define CHECK_NEAR(a, b, tol) X2_TEST_CHECK_NEAR_MAGNITUDE_6F(a, b, tol)
//
// The tolerance expressions are copied from the suite that owned them, so `!(std::fabs(a - b) <=
// tol)` stays distinct from `std::abs(a - b) > tol` (they differ for a NaN operand).

#ifndef X2_RL_DEPLOY_CONTROLLER_TESTS_TEST_SUPPORT_H
#define X2_RL_DEPLOY_CONTROLLER_TESTS_TEST_SUPPORT_H

#include <cmath>
#include <cstdio>
#include <iostream>

namespace x2_test
{
/// Failed assertions in this test executable.
inline int failure_count = 0;

/// Executed assertions in this test executable (every CHECK form counts once).
inline int check_count = 0;

/// The spellings the suites print.  `failures`/`g_failures` name the failure counter and
/// `checks`/`g_assertions` name the check counter.
inline int& failures = failure_count;
inline int& g_failures = failure_count;
inline int& checks = check_count;
inline int& g_assertions = check_count;
}  // namespace x2_test

/// One failed assertion: the shared message shape, then one failure.
#define X2_TEST_REPORT_FAIL(text) \
  std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, text)

/// The plain assertion every suite uses.
#define CHECK(condition)                 \
  do {                                   \
    ++x2_test::check_count;              \
    if (!(condition)) {                  \
      X2_TEST_REPORT_FAIL(#condition);   \
      ++x2_test::failure_count;          \
    }                                    \
  } while (false)

/// `|actual - expected| > tolerance`, reported as `%.17g != %.17g (tol %.17g)`.
#define X2_TEST_CHECK_NEAR_WITH_TOLERANCE_17G(actual, expected, tolerance)                       \
  do {                                                                                           \
    ++x2_test::check_count;                                                                       \
    const double actual_value = (actual);                                                         \
    const double expected_value = (expected);                                                     \
    if (std::abs(actual_value - expected_value) > (tolerance)) {                                  \
      std::fprintf(stderr, "FAIL %s:%d: %.17g != %.17g (tol %.17g)\n", __FILE__, __LINE__,        \
                   actual_value, expected_value, static_cast<double>(tolerance));                 \
      ++x2_test::failure_count;                                                                   \
    }                                                                                             \
  } while (false)

/// `|actual - expected| > tolerance`, reported as `%.17g != %.17g`.
#define X2_TEST_CHECK_NEAR_WITHOUT_TOLERANCE_17G(actual, expected, tolerance)                 \
  do {                                                                                        \
    ++x2_test::check_count;                                                                    \
    const double actual_value = (actual);                                                      \
    const double expected_value = (expected);                                                   \
    if (std::abs(actual_value - expected_value) > (tolerance)) {                               \
      std::fprintf(stderr, "FAIL %s:%d: %.17g != %.17g\n", __FILE__, __LINE__, actual_value,   \
                   expected_value);                                                             \
      ++x2_test::failure_count;                                                                \
    }                                                                                          \
  } while (false)

/// `!(|actual - expected| <= tolerance)`, reported as `|%f - %f| > %f`.
#define X2_TEST_CHECK_NEAR_MAGNITUDE_6F(actual, expected, tolerance)                            \
  do {                                                                                          \
    ++x2_test::check_count;                                                                     \
    const double _a = (actual), _b = (expected);                                                \
    if (!(std::abs(_a - _b) <= (tolerance))) {                                                  \
      std::fprintf(stderr, "FAIL %s:%d: |%f - %f| > %f\n", __FILE__, __LINE__, _a, _b,          \
                   static_cast<double>(tolerance));                                             \
      ++x2_test::failure_count;                                                                 \
    }                                                                                           \
  } while (false)

/// `!(|actual - expected| <= tolerance)`, reported with both operand expressions.
#define X2_TEST_CHECK_NEAR_WITH_VALUES_STREAM(actual, expected, tolerance)                     \
  do {                                                                                         \
    ++x2_test::check_count;                                                                     \
    if (!(std::fabs((actual) - (expected)) <= (tolerance))) {                                   \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #actual " ~= " #expected " (" \
                << (actual) << " vs " << (expected) << ")\n";                                   \
      ++x2_test::failure_count;                                                                 \
    }                                                                                           \
  } while (false)

/// `actual == expected`, reported with both values as `long long`.
#define X2_TEST_CHECK_EQ_AS_LONG_LONG(actual, expected)                                       \
  do {                                                                                        \
    ++x2_test::check_count;                                                                    \
    const auto actual_value = (actual);                                                        \
    const auto expected_value = (expected);                                                    \
    if (!(actual_value == expected_value)) {                                                   \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #actual                     \
                << " == " #expected << " (got " << static_cast<long long>(actual_value)        \
                << ", expected " << static_cast<long long>(expected_value) << ")\n";            \
      ++x2_test::failure_count;                                                                \
    }                                                                                          \
  } while (false)

/// `actual == expected`, reported as the two expressions only.
#define X2_TEST_CHECK_EQ_PLAIN(actual, expected)                                   \
  do {                                                                             \
    ++x2_test::check_count;                                                        \
    const auto actual_value = (actual);                                            \
    const auto expected_value = (expected);                                        \
    if (!(actual_value == expected_value)) {                                       \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #actual " == " #expected \
                << "\n";                                                           \
      ++x2_test::failure_count;                                                    \
    }                                                                              \
  } while (false)

/// `actual == expected`, reported with both values in their own printed type.
#define X2_TEST_CHECK_EQ_WITH_VALUES_STREAM(actual, expected)                               \
  do {                                                                                      \
    ++x2_test::check_count;                                                                  \
    if (!((actual) == (expected))) {                                                         \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #actual " == " #expected   \
                << " (got " << (actual) << ", expected " << (expected) << ")\n";             \
      ++x2_test::failure_count;                                                              \
    }                                                                                        \
  } while (false)

#endif  // X2_RL_DEPLOY_CONTROLLER_TESTS_TEST_SUPPORT_H
