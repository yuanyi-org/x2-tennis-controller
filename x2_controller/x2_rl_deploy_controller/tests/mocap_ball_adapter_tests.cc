// Unit tests for the motion-capture ball adapter.
//
// ROS-free and node-free: the fixture is a captured `/optitrack/frames` payload kept in the tree
// (tests/fixtures/mocap_frame_one.json), so every case runs from a string.  The point of the suite is
// the conversion itself - a transposed rotation, a dropped rotation or the wrong rpy order must fail
// here, before anything reaches a robot - plus every refusal the adapter promises.
//
// Covered: the real payload decodes with both bodies and frame_id 358118; the pelvis point for the
// measured transform is the value the calibration tool's own arithmetic gives, within 0.05 mm, and
// changes to the zero-rotation value when the rotation is dropped (so a lost rotation cannot pass);
// the rpy convention reproduces the calibration matrix within 1e-5; a synthetic frame with a 90 deg
// body yaw pins the ORDER of the rotation and the measured translation, where the two framings are
// 42.85 mm apart; and a truncated payload, a wrong schema version, a missing ball body, untracked
// tracking on either body, a non-finite position, a non-unit quaternion, and the config invariants
// (non-finite angle, non-finite translation, non-finite offset, empty body names, one name for both
// bodies, a rotation that is not a rotation) are each refused with their stable identifier.
//
// Build: x2_mocap_ball_adapter_tests (see CMakeLists.txt); the fixture path is argv[1], and a run
// with no argument reads `tests/fixtures/mocap_frame_one.json` relative to the package directory,
// which is how the host gate (`build_controller.sh --test`) runs it.

#include "x2_rl_deploy_controller/mocap_ball_adapter.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "x2_rl_deploy_controller/tennis_frame.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void Check(bool condition, const std::string& what)
{
  ++g_checks;
  std::printf("  [%s] %s\n", condition ? "PASS" : "FAIL", what.c_str());
  if (!condition) { ++g_failures; }
}

void CheckNear(double actual, double expected, double tolerance, const std::string& what)
{
  const bool ok = std::abs(actual - expected) <= tolerance;
  Check(ok, ok ? what : what + " (got " + std::to_string(actual) + ", expected " +
                             std::to_string(expected) + ")");
}

void CheckEq(const std::string& actual, const std::string& expected, const std::string& what)
{
  const bool ok = actual == expected;
  Check(ok, ok ? what : what + " (got '" + actual + "', expected '" + expected + "')");
}

std::string ReadFile(const std::string& path)
{
  std::ifstream file(path);
  std::ostringstream text;
  text << file.rdbuf();
  return text.str();
}

/// Replace one occurrence of `from`; the case fails loudly when the fixture no longer carries it, so
/// a regenerated fixture cannot silently turn a refusal case into a no-op.
std::string Replace(const std::string& text, const std::string& from, const std::string& to,
                    const std::string& what)
{
  const std::size_t at = text.find(from);
  Check(at != std::string::npos, "fixture still contains the text for: " + what);
  if (at == std::string::npos) { return text; }
  std::string replaced = text;
  replaced.replace(at, from.size(), to);
  return replaced;
}

/// The measured transform of docs/reports/REPORT-mocap-frame-calibration.md, session calib_flange:
/// rotation body -> pelvis as rpy degrees and the body origin in the pelvis frame, in metres.
x2::d5::MocapBallConfig MeasuredConfig()
{
  x2::d5::MocapBallConfig cfg;
  cfg.topic                             = "/optitrack/frames";
  cfg.robot_body                        = "robot-234";
  cfg.ball_body                         = "Tennis_10MK";
  cfg.capture_offset_s                  = 0.020;
  cfg.rotation_body_to_pelvis_rpy_deg   = {-9.389553319976487, 3.897787736418677, 97.335440038706};
  cfg.translation_body_origin_in_pelvis_m = {0.0091, -0.0289, 0.0013};
  return cfg;
}

bool Decode(const std::string& json, const x2::d5::MocapBallConfig& cfg, x2::d5::MocapFrame* frame,
            std::string* reason, x2::d5::MocapRobotBody* robot = nullptr)
{
  *reason = "";
  return x2::d5::DecodeMocapFrame(json, cfg, frame, robot, reason);
}

void TestMeasuredFrame(const std::string& fixture)
{
  std::printf("the captured payload decodes and lands where the calibration says\n");
  const x2::d5::MocapBallConfig cfg = MeasuredConfig();
  x2::d5::MocapFrame           frame;
  std::string                  reason;
  Check(Decode(fixture, cfg, &frame, &reason), "the real fixture decodes");
  CheckEq(reason, "", "a decode writes no reason");
  Check(frame.frame_id == 358118, "the payload's frame_id is kept");
  Check(frame.robot.tracking_valid && frame.ball.tracking_valid,
        "both bodies are present and tracked");

  // The payload values, unchanged: the adapter is a transform, not a filter.
  CheckNear(frame.robot.position_m[0], 1.3606992959976196, 1e-12, "robot x is the payload value");
  CheckNear(frame.ball.position_m[2], 0.9157163500785828, 1e-12, "ball z is the payload value");
  const double robot_norm = std::sqrt(
      frame.robot.orientation_xyzw[0] * frame.robot.orientation_xyzw[0] +
      frame.robot.orientation_xyzw[1] * frame.robot.orientation_xyzw[1] +
      frame.robot.orientation_xyzw[2] * frame.robot.orientation_xyzw[2] +
      frame.robot.orientation_xyzw[3] * frame.robot.orientation_xyzw[3]);
  CheckNear(robot_norm, 1.0, 1e-9, "the decoded quaternion is normalised");

  // The expected pelvis point, in millimetres, from the measured transform.  A dropped rotation, a
  // transposed rotation or the wrong rpy order cannot produce this value.  The tolerance is 0.05 mm
  // and not 0.5 mm: the literals are exact to 0.0001 mm and the float output to better than
  // 0.001 mm, while a translation applied in the body frame instead of the pelvis frame moves the
  // point by 45.71 mm here - a 0.5 mm band would not be the thing that rejected it.
  Eigen::Vector3f point;
  Check(x2::d5::MocapBallToPelvis(frame, cfg, &point, &reason),
        "the decoded frame converts to the pelvis frame");
  CheckNear(point.x() * 1000.0, 79.1026, 0.05, "pelvis x is the calibrated value (mm)");
  CheckNear(point.y() * 1000.0, 989.7653, 0.05, "pelvis y is the calibrated value (mm)");
  CheckNear(point.z() * 1000.0, 225.5703, 0.05, "pelvis z is the calibrated value (mm)");

  // With the rotation zeroed the answer is a DIFFERENT point, so the case above is not passing
  // because the rotation happens to be small.  The translation stays applied.
  x2::d5::MocapBallConfig no_rotation = cfg;
  no_rotation.rotation_body_to_pelvis_rpy_deg = {0.0, 0.0, 0.0};
  Check(x2::d5::MocapBallToPelvis(frame, no_rotation, &point, &reason),
        "the same frame converts with a zero rotation");
  CheckNear(point.x() * 1000.0, 992.9289, 0.05, "zero-rotation pelvis x (mm)");
  CheckNear(point.y() * 1000.0, -273.3279, 0.05, "zero-rotation pelvis y (mm)");
  CheckNear(point.z() * 1000.0, 256.6668, 0.05, "zero-rotation pelvis z (mm)");
}

void TestBodyYawTranslationOrder()
{
  std::printf("a 90 deg body yaw separates the two framings of the measured translation\n");
  // A synthetic frame, not a captured one, and the only case that isolates the ORDER of the rotation
  // and the translation.  The mounting rotation is the IDENTITY on purpose: with a non-zero one the
  // two framings of `t` both move the point by tens of mm through it, and the case would no longer
  // say which order the adapter used.  The robot body is yawed exactly 90 deg about the world z
  // axis and the ball sits 1 m along its own x axis, so the world-to-body rotation is exactly
  // Rz(-90) and the expected point can be written down: Rz(-90) * (1, 0, 0.5) = (0, -1, 0.5), plus
  // t = (0.0091, -0.0289, 0.0013) = (9.1, -1028.9, 501.3) mm.
  constexpr double kHalfSqrt2 = 0.7071067811865476;
  x2::d5::MocapBallConfig cfg;
  cfg.robot_body                            = "robot-234";
  cfg.ball_body                             = "Tennis_10MK";
  cfg.rotation_body_to_pelvis_rpy_deg       = {0.0, 0.0, 0.0};
  cfg.translation_body_origin_in_pelvis_m   = {0.0091, -0.0289, 0.0013};
  x2::d5::MocapFrame frame;
  frame.frame_id               = 1;
  frame.robot.position_m       = {0.0, 0.0, 0.0};
  frame.robot.orientation_xyzw = {0.0, 0.0, kHalfSqrt2, kHalfSqrt2};  // +90 deg about world z
  frame.robot.tracking_valid   = true;
  frame.ball.position_m        = {1.0, 0.0, 0.5};
  frame.ball.orientation_xyzw  = {0.0, 0.0, 0.0, 1.0};
  frame.ball.tracking_valid    = true;

  Eigen::Vector3f point;
  std::string     reason;
  Check(x2::d5::MocapBallToPelvis(frame, cfg, &point, &reason),
        "the synthetic frame converts to the pelvis frame");
  CheckNear(point.x() * 1000.0, 9.1, 0.05, "pelvis x is t.x (mm): the ball is on the body x axis");
  CheckNear(point.y() * 1000.0, -1028.9, 0.05, "pelvis y is the yawed ball plus t.y (mm)");
  CheckNear(point.z() * 1000.0, 501.3, 0.05, "pelvis z (mm)");

  // The mutant this case exists for: `t` added to the WORLD point before the world-to-body rotation,
  // i.e. the body-origin offset treated as if it were already a body-frame vector.  Spelled out
  // from the frame and the config above, never from the result, and compared with the value the
  // adapter produced: the two are 42.85 mm apart, so the 0.05 mm band rejects the mutant and a
  // 0.5 mm band would let it through.  If the adapter ever applies the translation there, this
  // distance collapses to 0 and the case fails.
  const Eigen::Quaterniond body_in_world(kHalfSqrt2, 0.0, 0.0, kHalfSqrt2);  // w x y z
  const Eigen::Vector3d    translation(cfg.translation_body_origin_in_pelvis_m[0],
                                       cfg.translation_body_origin_in_pelvis_m[1],
                                       cfg.translation_body_origin_in_pelvis_m[2]);
  const Eigen::Vector3d mis_framed =
      body_in_world.conjugate() * (Eigen::Vector3d(1.0, 0.0, 0.5) + translation);
  const Eigen::Vector3d converted(point.x(), point.y(), point.z());
  CheckNear((mis_framed - converted).norm() * 1000.0, 42.85, 0.01,
            "a translation added before the world-to-body rotation is 42.85 mm away");
}

void TestRotationConvention()
{
  std::printf("the rpy convention is the calibration tool's, matrix for matrix\n");
  // R = Rz(yaw) * Ry(pitch) * Rx(roll), the composition tools/mocap_calibrate.py writes and
  // x2::tennis::urdf_rpy_to_quaternion implements.  If either changed order this matrix would move
  // by whole components, not by rounding.
  const double rpy_deg[3] = {-9.389553319976487, 3.897787736418677, 97.335440038706};
  constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
  const Eigen::Quaternionf composed = x2::tennis::urdf_rpy_to_quaternion(
      rpy_deg[0] * kDegToRad, rpy_deg[1] * kDegToRad, rpy_deg[2] * kDegToRad);
  const Eigen::Matrix3d rotation = composed.cast<double>().toRotationMatrix();
  const double expected[3][3] = {{-0.127382784255, -0.977111267724, -0.170373697393},
                                 {0.989521493039, -0.136966852638, 0.045686935679},
                                 {-0.067976768744, -0.162768706348, 0.984319819543}};
  const char* const row_name[3] = {"row 0", "row 1", "row 2"};
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      CheckNear(rotation(row, column), expected[row][column], 1e-5,
                std::string("matrix ") + row_name[row] + " column " + std::to_string(column));
    }
  }
}

void TestPayloadRefusals(const std::string& fixture)
{
  std::printf("every payload the adapter cannot use is refused, with its own identifier\n");
  const x2::d5::MocapBallConfig cfg = MeasuredConfig();
  x2::d5::MocapFrame           frame;
  std::string                  reason;

  // A truncated payload: the JSON was cut mid-object, as a dropped connection would leave it.
  Check(!Decode(fixture.substr(0, fixture.size() / 2), cfg, &frame, &reason),
        "a truncated payload is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kPayloadUnparsable,
          "the truncated payload's identifier");

  Check(!Decode("[]", cfg, &frame, &reason), "a payload that is not an object is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kPayloadUnparsable, "the non-object identifier");

  const std::string wrong_schema = Replace(fixture, "\"schema_version\":1", "\"schema_version\":2",
                                           "schema_version");
  Check(!Decode(wrong_schema, cfg, &frame, &reason), "schema_version 2 is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kSchemaVersion, "the schema version identifier");

  const std::string no_ball_body =
      Replace(fixture, "\"Tennis_10MK\"", "\"Tennis_9\"", "the ball body name");
  Check(!Decode(no_ball_body, cfg, &frame, &reason), "a payload without the ball body is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kBodyAbsent, "the absent-body identifier");

  // The FIRST `tracking_valid` in the payload belongs to `robot-234`, the second to the ball, so
  // one replacement per case exercises both bodies.
  const std::string robot_untracked =
      Replace(fixture, "\"tracking_valid\":true", "\"tracking_valid\":false", "robot tracking");
  Check(!Decode(robot_untracked, cfg, &frame, &reason),
        "an untracked robot body is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kTrackingInvalid, "the robot tracking identifier");

  std::string ball_untracked = robot_untracked;
  const std::size_t second = ball_untracked.find("\"tracking_valid\":true");
  Check(second != std::string::npos, "the fixture still has a second tracking_valid");
  if (second != std::string::npos) {
    ball_untracked.replace(second, std::string("\"tracking_valid\":true").size(),
                           "\"tracking_valid\":false");
  }
  x2::d5::MocapRobotBody robot_of_untracked_ball;
  Check(!Decode(ball_untracked, cfg, &frame, &reason, &robot_of_untracked_ball),
        "two untracked bodies are refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kTrackingInvalid, "the ball tracking identifier");

  // Only the BALL untracked, the pelvis still tracked: the case the frame self-check runs in while
  // the robot stands still.  The pelvis is a measurement on its own, so the adapter hands it out
  // with its own tracking flag even though the frame itself is refused.
  std::string ball_only_untracked = fixture;
  const std::size_t robot_flag = ball_only_untracked.find("\"tracking_valid\":true");
  const std::size_t ball_flag  = ball_only_untracked.find("\"tracking_valid\":true",
                                                          robot_flag + 1);
  Check(robot_flag != std::string::npos && ball_flag != std::string::npos,
        "the fixture carries both tracking_valid flags");
  if (ball_flag != std::string::npos) {
    ball_only_untracked.replace(ball_flag, std::string("\"tracking_valid\":true").size(),
                                "\"tracking_valid\":false");
  }
  x2::d5::MocapRobotBody robot_of_ball_only_untracked;
  Check(!Decode(ball_only_untracked, cfg, &frame, &reason, &robot_of_ball_only_untracked),
        "a frame whose ball alone is untracked is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kTrackingInvalid, "the ball tracking identifier");
  Check(robot_of_ball_only_untracked.body.tracking_valid,
        "the robot body of a ball-refused frame is still tracked");
  Check(robot_of_ball_only_untracked.frame_id == 358118,
        "the robot body carries the payload's frame_id");

  const std::string nonfinite_position =
      Replace(fixture, "[1.3606992959976196,5.542994022369385,0.6629616022109985]",
              "[.nan,5.542994022369385,0.6629616022109985]", "a non-finite position");
  Check(!Decode(nonfinite_position, cfg, &frame, &reason), "a non-finite position is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kNonFiniteValue, "the non-finite identifier");

  const std::string nonunit_quaternion = Replace(
      fixture, "[0.004220281261950731,0.000274917867500335,0.0001312350359512493,0.9999910593032837]",
      "[0.5,0.0,0.0,0.5]", "a non-unit quaternion");
  Check(!Decode(nonunit_quaternion, cfg, &frame, &reason),
        "a quaternion whose norm is 0.707 is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kQuaternionNorm, "the quaternion norm identifier");

  const std::string negative_frame_id = Replace(fixture, "\"frame_id\":358118", "\"frame_id\":-1",
                                               "a negative frame_id");
  Check(!Decode(negative_frame_id, cfg, &frame, &reason), "a negative frame_id is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kFrameId, "the frame_id identifier");

  // A refusal never half-fills the output: the caller keeps what it had.
  x2::d5::MocapFrame kept;
  kept.frame_id = 7;
  Check(!Decode(wrong_schema, cfg, &kept, &reason), "a refused payload leaves the frame alone");
  Check(kept.frame_id == 7 && !kept.robot.tracking_valid,
        "the refused decode wrote nothing into the frame");
}

void TestConversionRefusals(const std::string& fixture)
{
  std::printf("a frame that is not a measurement is not converted\n");
  const x2::d5::MocapBallConfig cfg = MeasuredConfig();
  x2::d5::MocapFrame           frame;
  std::string                  reason;
  Check(Decode(fixture, cfg, &frame, &reason), "the fixture decodes for the conversion cases");

  // A hand-built frame: no successful decode produced it, so the transform has no orientation to
  // invert and must not invent one.
  x2::d5::MocapFrame undecoded;
  Eigen::Vector3f    point;
  Check(!x2::d5::MocapBallToPelvis(undecoded, cfg, &point, &reason),
        "an undecoded frame is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kFrameNotDecoded,
                    "the undecoded-frame identifier");

  x2::d5::MocapFrame zero_quaternion = frame;
  zero_quaternion.robot.orientation_xyzw = {0.0, 0.0, 0.0, 0.0};
  Check(!x2::d5::MocapBallToPelvis(zero_quaternion, cfg, &point, &reason),
        "a zero robot quaternion is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kQuaternionNorm,
                    "the zero-quaternion identifier");
}

void TestConfigValidation()
{
  std::printf("the config invariants are checked once, and a non-finite angle is not identity\n");
  std::string reason;
  Check(x2::d5::ValidateMocapConfig(MeasuredConfig(), &reason),
        "the measured config is accepted");
  CheckEq(reason, "", "an accepted config writes no reason");

  // The load-bearing case: x2::tennis::urdf_rpy_to_quaternion returns the IDENTITY for a non-finite
  // angle, so without this refusal a NaN pitch would become a zero mounting rotation - a silent
  // wrong transform, which is the failure mode this source exists to remove.
  x2::d5::MocapBallConfig nan_roll = MeasuredConfig();
  nan_roll.rotation_body_to_pelvis_rpy_deg[0] = std::nan("");
  Check(!x2::d5::ValidateMocapConfig(nan_roll, &reason), "a NaN roll is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kConfigNonFinite, "the NaN-roll identifier");

  x2::d5::MocapBallConfig infinite_yaw = MeasuredConfig();
  infinite_yaw.rotation_body_to_pelvis_rpy_deg[2] = HUGE_VAL;
  Check(!x2::d5::ValidateMocapConfig(infinite_yaw, &reason), "an infinite yaw is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kConfigNonFinite, "the infinite-yaw identifier");

  x2::d5::MocapBallConfig nan_translation = MeasuredConfig();
  nan_translation.translation_body_origin_in_pelvis_m[1] = std::nan("");
  Check(!x2::d5::ValidateMocapConfig(nan_translation, &reason),
        "a non-finite translation is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kConfigNonFinite, "the NaN-translation identifier");

  x2::d5::MocapBallConfig nan_offset = MeasuredConfig();
  nan_offset.capture_offset_s = std::nan("");
  Check(!x2::d5::ValidateMocapConfig(nan_offset, &reason),
        "a non-finite capture offset is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kConfigNonFinite, "the NaN-offset identifier");

  x2::d5::MocapBallConfig empty_name = MeasuredConfig();
  empty_name.robot_body.clear();
  Check(!x2::d5::ValidateMocapConfig(empty_name, &reason), "an empty robot body name is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kConfigEmptyName, "the empty-name identifier");

  // ONE name for both bodies: both lookups would hit the same rigid body, `p_ball - p_body` would be
  // zero, and every sample would be exactly the translation - a stationary ball the actor cannot
  // tell from a measurement.
  x2::d5::MocapBallConfig same_body = MeasuredConfig();
  same_body.ball_body = same_body.robot_body;
  Check(!x2::d5::ValidateMocapConfig(same_body, &reason),
        "one name for both bodies is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kConfigSameBody, "the same-body identifier");

  // The invariant checks exist and are documented as unreachable through this struct: a composed
  // rpy triple is a unit quaternion, so its matrix is orthonormal with det +1 for every finite
  // input.  What the suite can pin is the value the checks are made on: the measured rotation is
  // orthonormal to float precision, well inside the 1e-6 the validator allows.
  constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
  const Eigen::Matrix3d rotation =
      x2::tennis::urdf_rpy_to_quaternion(-9.389553319976487 * kDegToRad,
                                         3.897787736418677 * kDegToRad,
                                         97.335440038706 * kDegToRad)
          .cast<double>()
          .toRotationMatrix();
  const double deviation =
      (rotation * rotation.transpose() - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff();
  Check(deviation <= 1e-6, "the measured rotation is orthonormal within the validator's 1e-6");
  Check(rotation.determinant() > 0.0, "the measured rotation has a positive determinant");
}

void TestRotationMatrixInvariant()
{
  std::printf("the rotation invariant is testable on its own: reflections and non-rotations refused\n");
  // Through `ValidateMocapConfig` this check cannot fail - a composed rpy triple is a unit
  // quaternion by construction - so it would be unreachable code with no test at all.  Driving the
  // matrix directly is what makes it a tested invariant rather than a claim.
  std::string reason;
  Check(x2::d5::ValidateRotationMatrix(Eigen::Matrix3d::Identity(), &reason),
        "the identity is a rotation");
  CheckEq(reason, "", "an accepted rotation writes no reason");

  Eigen::Matrix3d reflection = Eigen::Matrix3d::Identity();
  reflection(2, 2) = -1.0;
  Check(!x2::d5::ValidateRotationMatrix(reflection, &reason),
        "a reflection is refused: orthonormal, determinant -1");
  CheckEq(reason, x2::d5::mocap_ball_reason::kConfigRotationNegativeDeterminant,
          "the negative-determinant identifier");

  Eigen::Matrix3d sheared = Eigen::Matrix3d::Identity();
  sheared(0, 1) = 0.01;  // 1e-2 shear: violates orthonormality by 1e-4, a hundred times the 1e-6
  Check(!x2::d5::ValidateRotationMatrix(sheared, &reason),
        "a sheared matrix is refused: not orthonormal");
  CheckEq(reason, x2::d5::mocap_ball_reason::kConfigRotationNotOrthonormal,
          "the non-orthonormal identifier");

  Eigen::Matrix3d scaled = Eigen::Matrix3d::Identity() * 1.001;
  Check(!x2::d5::ValidateRotationMatrix(scaled, &reason), "a scaled matrix is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kConfigRotationNotOrthonormal,
          "the scaled matrix carries the orthonormality identifier");

  Eigen::Matrix3d nonfinite = Eigen::Matrix3d::Identity();
  nonfinite(1, 1) = std::nan("");
  Check(!x2::d5::ValidateRotationMatrix(nonfinite, &reason), "a non-finite matrix is refused");
  CheckEq(reason, x2::d5::mocap_ball_reason::kConfigRotationNotOrthonormal,
          "the non-finite matrix carries the orthonormality identifier");
}

}  // namespace

int main(int argc, char** argv)
{
  // ctest passes the fixture path (see CMakeLists.txt ARGS).  A host run from the package
  // directory - build_controller.sh --test - starts the binary with no argument, so the fixture is
  // also reachable at this fixed relative path; anything else must be passed explicitly.
  const char* const path = argc >= 2 ? argv[1] : "tests/fixtures/mocap_frame_one.json";
  const std::string fixture = ReadFile(path);
  if (fixture.empty()) {
    std::printf("cannot read the fixture %s (pass the path, or run from the package directory)\n",
                path);
    return 2;
  }
  TestMeasuredFrame(fixture);
  TestBodyYawTranslationOrder();
  TestRotationConvention();
  TestPayloadRefusals(fixture);
  TestConversionRefusals(fixture);
  TestConfigValidation();
  TestRotationMatrixInvariant();
  std::printf("mocap ball adapter tests: %d checks, %d failure(s)\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
