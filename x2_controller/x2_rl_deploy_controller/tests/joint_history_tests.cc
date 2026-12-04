// Unit tests for the measured-joint ring buffer (joint_history.h) and one end-to-end conversion.
//
// The ring is pure logic, so every case here is deterministic: exact hits, interpolation at a
// midpoint, the bracket-span limit, too-old and empty lookups, clock skew ahead of the newest
// entry, wrap-around after more than kCapacity pushes, and a rejected out-of-order push.
//
// The last case converts a fixed camera point through a ring whose only moving hinge is
// waist_yaw_joint on a linear ramp.  With every other hinge at zero, the waist yaw is a rotation
// about the pelvis z axis through the pelvis origin, so the analytic pelvis point at the midpoint
// is Rz(theta_mid) * p0, where p0 is the zero-pose pelvis point and theta_mid is the linear
// interpolation of the ramp.  The check is the ring + the camera -> pelvis chain against that
// hand-derived rotation, not the module against itself.
//
// Build: x2_joint_history_tests (see CMakeLists.txt).

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "test_support.h"
#include "x2_rl_deploy_controller/joint_history.h"
#include "x2_rl_deploy_controller/tennis_frame.h"

using x2_test::g_assertions;
using x2_test::g_failures;

namespace
{

using x2::JointHistory;

using JointVector = std::array<float, JointHistory::kJointCount>;

constexpr std::int64_t kTickUs = 20000;

/// One vector with every joint at zero except `value` at the named canonical joint.
JointVector VectorAt(const char* joint_name, float value)
{
  JointVector vector{};
  const auto& names = x2::kinematics::table::kJointNames;
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (std::string(names[i]) == joint_name) {
      vector[i] = value;
      return vector;
    }
  }
  std::printf("  test setup failure: joint '%s' is not in the model table\n", joint_name);
  ++g_failures;
  return vector;
}

void CheckEmptyRing()
{
  JointHistory history;
  JointVector  untouched = VectorAt("waist_yaw_joint", 0.7F);
  JointVector  out = untouched;
  JointHistory::Match match = JointHistory::Match::kExact;
  X2_TEST_CHECK_EQ_PLAIN(history.At(1000000, &out, &match), false);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kEmpty);
  CHECK(out == untouched);
  CHECK(history.size() == 0);
  CHECK(history.newest_stamp_us() == 0);
}

void CheckExactHit()
{
  JointHistory history;
  const JointVector first = VectorAt("waist_yaw_joint", -0.2F);
  const JointVector second = VectorAt("waist_yaw_joint", 0.3F);
  history.Push(1000000, first);
  history.Push(1020000, second);

  JointVector out{};
  JointHistory::Match match = JointHistory::Match::kEmpty;
  X2_TEST_CHECK_EQ_PLAIN(history.At(1000000, &out, &match), true);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kExact);
  CHECK(out == first);
  X2_TEST_CHECK_EQ_PLAIN(history.At(1020000, &out, &match), true);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kExact);
  CHECK(out == second);
  CHECK(history.counters().exact_hits == 2);
}

void CheckMidpointInterpolation()
{
  JointHistory history;
  const JointVector first = VectorAt("waist_yaw_joint", -0.2F);
  const JointVector second = VectorAt("waist_yaw_joint", 0.3F);
  history.Push(1000000, first);
  history.Push(1020000, second);

  JointVector out{};
  JointHistory::Match match = JointHistory::Match::kEmpty;
  X2_TEST_CHECK_EQ_PLAIN(history.At(1010000, &out, &match), true);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kInterpolated);
  const auto& names = x2::kinematics::table::kJointNames;
  for (std::size_t i = 0; i < names.size(); ++i) {
    const float expected = 0.5F * (first[i] + second[i]);
    X2_TEST_CHECK_NEAR_MAGNITUDE_6F(out[i], expected, 1e-6);
  }
  CHECK(history.counters().interpolated_hits == 1);
}

void CheckBracketLimit()
{
  // A 60 ms bracket is still interpolated; one microsecond more is a gap.
  JointHistory history;
  const JointVector zero{};
  history.Push(1000000, zero);
  history.Push(1060000, zero);

  JointVector out = VectorAt("waist_yaw_joint", 0.9F);
  const JointVector untouched = out;
  JointHistory::Match match = JointHistory::Match::kEmpty;
  X2_TEST_CHECK_EQ_PLAIN(history.At(1030000, &out, &match), true);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kInterpolated);
  CHECK(history.counters().interpolated_hits == 1);

  // The requirement's own case: an 80 ms bracket is a gap, not a guess.
  JointHistory wide;
  wide.Push(1000000, zero);
  wide.Push(1080000, zero);
  out = untouched;
  X2_TEST_CHECK_EQ_PLAIN(wide.At(1030000, &out, &match), false);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kGap);
  CHECK(out == untouched);
  CHECK(wide.counters().gaps == 1);
}

void CheckBeforeOldestEntry()
{
  JointHistory history;
  history.Push(1000000, VectorAt("waist_yaw_joint", 0.1F));
  history.Push(1020000, VectorAt("waist_yaw_joint", 0.2F));

  JointVector out = VectorAt("waist_yaw_joint", 0.9F);
  const JointVector untouched = out;
  JointHistory::Match match = JointHistory::Match::kEmpty;
  X2_TEST_CHECK_EQ_PLAIN(history.At(999999, &out, &match), false);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kTooOld);
  CHECK(out == untouched);
  CHECK(history.counters().too_old == 1);
}

void CheckFutureStampUsesNewest()
{
  JointHistory history;
  const JointVector first = VectorAt("waist_yaw_joint", 0.1F);
  const JointVector newest = VectorAt("waist_yaw_joint", 0.4F);
  history.Push(1000000, first);
  history.Push(1020000, newest);

  JointVector out{};
  JointHistory::Match match = JointHistory::Match::kEmpty;
  X2_TEST_CHECK_EQ_PLAIN(history.At(1020001, &out, &match), true);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kFuture);
  CHECK(out == newest);
  CHECK(history.counters().future == 1);

  // A stamp far ahead of the newest entry is not clock skew but a stalled joint stream: the entry
  // stamps stop advancing, and answering from the newest entry would serve a pose from before the
  // stall.  Beyond the interpolation span the lookup is refused, so the caller keeps this tick's
  // joints.  The boundary is the same 60 ms `kGap` uses.
  const JointVector last_known = newest;
  JointVector       untouched = last_known;
  const std::int64_t just_inside = 1020000 + JointHistory::kMaxInterpolationSpanUs;
  X2_TEST_CHECK_EQ_PLAIN(history.At(just_inside, &out, &match), true);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kFuture);
  const std::int64_t far_ahead = just_inside + 1;
  X2_TEST_CHECK_EQ_PLAIN(history.At(far_ahead, &untouched, &match), false);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kGap);
  CHECK(untouched == last_known);
  CHECK(history.counters().future == 2);
  CHECK(history.counters().gaps == 1);
}

void CheckWrapAround()
{
  JointHistory history;
  constexpr int kPushes = 70;
  for (int i = 0; i < kPushes; ++i) {
    JointVector vector{};
    vector.fill(0.01F * static_cast<float>(i));
    history.Push(1000000 + static_cast<std::int64_t>(i) * kTickUs, vector);
  }
  CHECK(history.size() == JointHistory::kCapacity);
  CHECK(history.counters().pushes == static_cast<std::uint64_t>(kPushes));
  CHECK(history.counters().rejected == 0);
  // Entries 0..5 were overwritten; 6 is the oldest retained entry.
  CHECK(history.newest_stamp_us() == 1000000 + 69 * kTickUs);
  CHECK(history.oldest_stamp_us() == 1000000 + 6 * kTickUs);
  CHECK(history.span_us() == static_cast<std::int64_t>(JointHistory::kCapacity - 1) * kTickUs);

  JointVector out{};
  JointHistory::Match match = JointHistory::Match::kEmpty;
  X2_TEST_CHECK_EQ_PLAIN(history.At(1000000 + 5 * kTickUs, &out, &match), false);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kTooOld);
  X2_TEST_CHECK_EQ_PLAIN(history.At(1000000 + 6 * kTickUs, &out, &match), true);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kExact);
  X2_TEST_CHECK_NEAR_MAGNITUDE_6F(out[0], 0.06F, 1e-6);
  X2_TEST_CHECK_EQ_PLAIN(history.At(1000000 + 69 * kTickUs, &out, &match), true);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kExact);
}

void CheckOutOfOrderPushRejected()
{
  JointHistory history;
  const JointVector first = VectorAt("waist_yaw_joint", 0.1F);
  const JointVector second = VectorAt("waist_yaw_joint", 0.2F);
  history.Push(1000000, first);
  history.Push(1020000, second);
  history.Push(1020000, first);  // duplicate stamp
  history.Push(990000, first);   // older than the oldest entry

  CHECK(history.size() == 2);
  CHECK(history.newest_stamp_us() == 1020000);
  CHECK(history.counters().pushes == 4);
  CHECK(history.counters().rejected == 2);
  JointVector out{};
  JointHistory::Match match = JointHistory::Match::kEmpty;
  X2_TEST_CHECK_EQ_PLAIN(history.At(1020000, &out, &match), true);
  CHECK(out == second);
}

void CheckCaptureTimeConversion()
{
  // Only waist_yaw_joint moves, on a linear ramp from 0 to 0.2 rad over 40 ms.  The waist yaw
  // hinge is on the pelvis z axis, so every upper-body point is rotated by Rz(theta) about the
  // pelvis origin: the analytic midpoint point is Rz(0.1) * p0.
  JointHistory history;
  const JointVector zero{};
  const JointVector ramp = VectorAt("waist_yaw_joint", 0.2F);
  history.Push(1000000, zero);
  history.Push(1040000, ramp);

  JointVector midpoint{};
  JointHistory::Match match = JointHistory::Match::kEmpty;
  X2_TEST_CHECK_EQ_PLAIN(history.At(1020000, &midpoint, &match), true);
  X2_TEST_CHECK_EQ_PLAIN(match, JointHistory::Match::kInterpolated);

  const auto& names = x2::kinematics::table::kJointNames;
  std::vector<x2::kinematics::NamedJointValue> at_capture;
  std::vector<x2::kinematics::NamedJointValue> at_zero;
  at_capture.reserve(names.size());
  at_zero.reserve(names.size());
  for (std::size_t i = 0; i < names.size(); ++i) {
    at_capture.push_back({names[i], midpoint[i]});
    at_zero.push_back({names[i], 0.0F});
  }

  const Eigen::Vector3f camera_point(0.1F, -0.05F, 0.8F);
  Eigen::Vector3f pelvis_point;
  Eigen::Vector3f zero_point;
  std::string     reason;
  CHECK(x2::tennis::camera_point_to_pelvis(camera_point, at_capture, &pelvis_point, &reason));
  CHECK(reason.empty());
  CHECK(x2::tennis::camera_point_to_pelvis(camera_point, at_zero, &zero_point, &reason));
  const Eigen::Vector3f expected =
      Eigen::AngleAxisf(0.1F, Eigen::Vector3f::UnitZ()) * zero_point;
  X2_TEST_CHECK_NEAR_MAGNITUDE_6F((pelvis_point - expected).norm(), 0.0, 1e-4);
}

}  // namespace

int main()
{
  CheckEmptyRing();
  CheckExactHit();
  CheckMidpointInterpolation();
  CheckBracketLimit();
  CheckBeforeOldestEntry();
  CheckFutureStampUsesNewest();
  CheckWrapAround();
  CheckOutOfOrderPushRejected();
  CheckCaptureTimeConversion();

  std::printf("joint history tests: assertions=%d failures=%d\n", g_assertions, g_failures);
  return g_failures == 0 ? 0 : 1;
}
