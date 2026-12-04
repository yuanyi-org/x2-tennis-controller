// Focused pure tests for the D5 keyframe-guidance helpers.
//
// No fixture file and no model: the tests build one tiny ASYMMETRIC reference table in memory
// (varying translation, yaw and velocities; 40 frames) plus a minimal member contract, then
// exercise the reference validator, the one-time XY/yaw alignment, the 16/30 target selection
// boundaries, and the bundle-closure binding.  All failures are explicit: the process returns
// the number of failed checks through its exit code.

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstddef>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_guidance.h"
#include "test_support.h"

using x2_test::failures;
using x2_test::checks;

namespace {

#define CHECK_NEAR(a, b, tolerance) X2_TEST_CHECK_NEAR_WITH_VALUES_STREAM(a, b, tolerance)

using x2::d5::GuidanceAlignment;
using x2::d5::GuidanceReference;
using x2::d5::GuidanceReferenceBinding;
using x2::d5::KeyframePhase;
using x2::d5::KeyframeSelection;

const char kMember[] = "tennis_001";
const char kModelId[] = "vae_model_fixture";
const char kDigest[] = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
const char kOtherDigest[] = "b1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
const int kFrameCount = 40;

const std::vector<std::string> kBodyNames = {
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link", "left_wrist_pitch_link",
    "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    "right_wrist_pitch_link", "right_wrist_roll_link", "head_yaw_link", "head_pitch_link"};

double RootX(int index) { return 0.10 + 0.03 * index; }
double RootY(int index) { return 0.02 * (index % 3) - 0.01 * index; }
double RootZ(int index) { return 0.90 + 0.005 * index; }
double FrameYaw(int index) { return 0.10 * index; }

void AppendVector(std::ostringstream &out, double x, double y, double z)
{
  out << '[' << x << ',' << y << ',' << z << ']';
}

std::string EscapeJsonString(const std::string &value)
{
  std::string out;
  out.reserve(value.size() + 8);
  for (const char c : value) {
    if (c == '\\' || c == '"') out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

std::vector<unsigned char> Bytes(const std::string &text)
{
  return std::vector<unsigned char>(text.begin(), text.end());
}

void ReplaceFirst(std::string *text, const std::string &from, const std::string &to)
{
  const std::size_t pos = text->find(from);
  if (pos != std::string::npos) text->replace(pos, from.size(), to);
}

std::string MakeReferenceJson(int frame_count = kFrameCount,
                              const std::string &member_id = kMember,
                              const std::string &embedded_contract = "")
{
  std::ostringstream out;
  out << std::setprecision(9);
  out << "{\"format\":\"x2-d5-guidance-reference\",\"schema_version\":1,\"member_id\":\""
      << member_id << "\",\"source_motion_sha256\":\"" << kDigest
      << "\",\"control_hz\":50.0,\"body_names\":[";
  for (std::size_t body = 0; body < kBodyNames.size(); ++body) {
    if (body) out << ',';
    out << '"' << kBodyNames[body] << '"';
  }
  out << "],\"frames\":[";
  for (int index = 0; index < frame_count; ++index) {
    if (index) out << ',';
    const double yaw = FrameYaw(index);
    const double linear[3] = {0.20 + 0.01 * index, -0.05 + 0.02 * index,
                              (index % 2 == 0) ? 0.01 : -0.01};
    out << "{\"root_position\":";
    AppendVector(out, RootX(index), RootY(index), RootZ(index));
    out << ",\"root_quaternion_wxyz\":[" << std::cos(0.5 * yaw) << ",0.0,0.0," << std::sin(0.5 * yaw)
        << "],\"root_linear_velocity\":";
    AppendVector(out, linear[0], linear[1], linear[2]);
    out << ",\"root_angular_velocity\":";
    AppendVector(out, 0.01 * index, 0.02, -0.03 + 0.001 * index);
    out << ",\"body_positions\":[";
    for (std::size_t body = 0; body < kBodyNames.size(); ++body) {
      if (body) out << ',';
      if (body == 0) {
        AppendVector(out, RootX(index), RootY(index), RootZ(index));
      } else {
        AppendVector(out, RootX(index) + 0.05 + 0.01 * static_cast<double>(body),
                     RootY(index) + 0.03 * (static_cast<int>(body) % 5 - 2),
                     RootZ(index) + 0.02 * static_cast<double>(body));
      }
    }
    out << "],\"body_linear_velocities\":[";
    for (std::size_t body = 0; body < kBodyNames.size(); ++body) {
      if (body) out << ',';
      if (body == 0) {
        AppendVector(out, linear[0], linear[1], linear[2]);
      } else {
        AppendVector(out, linear[0] + 0.01 * static_cast<double>(body),
                     linear[1] - 0.005 * static_cast<double>(body), linear[2]);
      }
    }
    out << "]}";
  }
  out << "]";
  if (!embedded_contract.empty()) {
    out << ",\"member_contract_json\":\"" << EscapeJsonString(embedded_contract) << "\"";
  }
  out << "}";
  return out.str();
}

std::string MakeContractJson(const std::string &teacher_id = kMember,
                             const std::string &model_id = kModelId,
                             const std::string &digest = kDigest, bool include_motion = true,
                             bool include_bodies = true)
{
  std::ostringstream out;
  out << "{\"teacher_id\":\"" << teacher_id << "\",\"model_id\":\"" << model_id
      << "\",\"provenance\":{";
  if (include_motion) out << "\"motion_sha256\":\"" << digest << "\",";
  out << "\"sensor_anchor\":{";
  if (include_bodies) {
    out << "\"tracked_bodies\":[";
    for (std::size_t body = 0; body < kBodyNames.size(); ++body) {
      if (body) out << ',';
      out << '"' << kBodyNames[body] << '"';
    }
    out << "],\"tracked_body_indices\":[";
    for (std::size_t body = 0; body < kBodyNames.size(); ++body) {
      if (body) out << ',';
      out << body;
    }
    out << ']';
  } else {
    out << "\"anchor_body\":\"torso_link\"";
  }
  out << "}}}";
  return out.str();
}

GuidanceReferenceBinding MakeBinding()
{
  GuidanceReferenceBinding binding;
  binding.member_id = kMember;
  binding.model_id = kModelId;
  binding.source_motion_sha256 = kDigest;
  binding.body_names = kBodyNames;
  return binding;
}

bool SameState(const x2::d5::WorldState &left, const x2::d5::WorldState &right)
{
  return left.root_position == right.root_position &&
         left.root_quaternion_wxyz == right.root_quaternion_wxyz &&
         left.root_linear_velocity == right.root_linear_velocity &&
         left.root_angular_velocity == right.root_angular_velocity &&
         left.body_positions == right.body_positions &&
         left.body_linear_velocities == right.body_linear_velocities;
}

void ExpectReferenceReject(const std::string &name, const std::string &json,
                           const std::function<void(YAML::Node &)> &mutate,
                           const std::string &expect_error)
{
  ++checks;
  YAML::Node root;
  try {
    root = YAML::Load(json);
  } catch (const YAML::Exception &e) {
    std::cerr << "FAIL " << name << ": reference does not parse: " << e.what() << "\n";
    ++failures;
    return;
  }
  mutate(root);
  GuidanceReference reference;
  std::string error;
  const GuidanceReferenceBinding binding = MakeBinding();
  if (x2::d5::ParseGuidanceReference(YAML::Dump(root), binding, &reference, &error)) {
    std::cerr << "FAIL " << name << ": reference was accepted but must be rejected\n";
    ++failures;
    return;
  }
  if (error.empty() || (!expect_error.empty() && error.find(expect_error) == std::string::npos)) {
    std::cerr << "FAIL " << name << ": error '" << error << "' does not mention '" << expect_error
              << "'\n";
    ++failures;
    return;
  }
  if (reference.valid) {
    std::cerr << "FAIL " << name << ": rejected reference is marked valid\n";
    ++failures;
  }
}

void CheckReferenceValidation(const std::string &json)
{
  const GuidanceReferenceBinding binding = MakeBinding();
  GuidanceReference reference;
  std::string error;
  ++checks;
  if (!x2::d5::ParseGuidanceReference(json, binding, &reference, &error)) {
    std::cerr << "FAIL the canonical reference table was rejected: " << error << "\n";
    ++failures;
    return;
  }
  CHECK(reference.valid);
  CHECK(reference.schema_version == 1);
  CHECK(reference.member_id == kMember);
  CHECK(reference.source_motion_sha256 == kDigest);
  CHECK(reference.control_hz == 50.0);
  CHECK(reference.body_names.size() == 20);
  CHECK(reference.frames.size() == static_cast<std::size_t>(kFrameCount));
  CHECK(reference.frames[3].root_position != reference.frames[4].root_position);
  CHECK(reference.frames[0].root_position == reference.frames[0].body_positions[0]);
  CHECK(reference.frames[7].root_linear_velocity == reference.frames[7].body_linear_velocities[0]);

  ExpectReferenceReject("wrong_member", json,
                        [](YAML::Node &n) { n["member_id"] = "other_member"; }, "member_id");
  ExpectReferenceReject("wrong_digest", json,
                        [](YAML::Node &n) { n["source_motion_sha256"] = kOtherDigest; },
                        "source_motion_sha256");
  ExpectReferenceReject("bad_digest_form", json,
                        [](YAML::Node &n) { n["source_motion_sha256"] = "not-a-digest"; },
                        "source_motion_sha256");
  ExpectReferenceReject("wrong_control_rate", json,
                        [](YAML::Node &n) { n["control_hz"] = 49.0; }, "control_hz");
  ExpectReferenceReject("wrong_body_name", json,
                        [](YAML::Node &n) { n["body_names"][4] = "some_other_link"; }, "body_names");
  ExpectReferenceReject("unknown_field", json,
                        [](YAML::Node &n) { n["extra_field"] = 1.0; }, "unknown field");
  ExpectReferenceReject("missing_field", json,
                        [](YAML::Node &n) { n.remove("control_hz"); }, "control_hz");
  ExpectReferenceReject("degenerate_quaternion", json,
                        [](YAML::Node &n) {
                          n["frames"][0]["root_quaternion_wxyz"][0] = 0.0;
                          n["frames"][0]["root_quaternion_wxyz"][3] = 0.0;
                        },
                        "degenerate");
  ExpectReferenceReject("root_body_disagreement", json,
                        [](YAML::Node &n) { n["frames"][2]["root_position"][0] = 9.0; },
                        "body_positions[0]");
  ExpectReferenceReject("nonfinite_value", json,
                        [](YAML::Node &n) { n["frames"][1]["root_position"][1] = 1.0e40; },
                        "float32");
  ExpectReferenceReject("frame_count", MakeReferenceJson(16),
                        [](YAML::Node &) {}, "17 frames");
}

void CheckContractBinding()
{
  GuidanceReferenceBinding binding;
  std::string error;
  ++checks;
  if (!x2::d5::ExtractGuidanceBinding(MakeContractJson(), &binding, &error)) {
    std::cerr << "FAIL the canonical member contract binding was rejected: " << error << "\n";
    ++failures;
  } else {
    CHECK(binding.member_id == kMember);
    CHECK(binding.model_id == kModelId);
    CHECK(binding.source_motion_sha256 == kDigest);
    CHECK(binding.body_names == kBodyNames);
  }
  ++checks;
  if (x2::d5::ExtractGuidanceBinding(MakeContractJson(kMember, ""), &binding, &error) ||
      error.find("model_id") == std::string::npos) {
    std::cerr << "FAIL a contract without a shared model_id must be rejected\n";
    ++failures;
  }
  ++checks;
  if (x2::d5::ExtractGuidanceBinding(MakeContractJson(kMember, kModelId, kDigest, false, true),
                                     &binding, &error) ||
      error.find("motion_sha256") == std::string::npos) {
    std::cerr << "FAIL a contract without provenance.motion_sha256 must be rejected\n";
    ++failures;
  }
  ++checks;
  if (x2::d5::ExtractGuidanceBinding(MakeContractJson(kMember, kModelId, kDigest, true, false),
                                     &binding, &error) ||
      error.find("tracked_bodies") == std::string::npos) {
    std::cerr << "FAIL a contract without tracked_bodies must be rejected\n";
    ++failures;
  }
}

void CheckAlignment(const GuidanceReference &reference)
{
  const x2::d5::Vector3 measured = {1.50f, -0.70f, 0.85f};
  const float measured_yaw = 0.60f;
  GuidanceAlignment alignment;
  std::string error;
  ++checks;
  if (!x2::d5::ComputeEngagementAlignment(reference, measured, measured_yaw, &alignment, &error)) {
    std::cerr << "FAIL ComputeEngagementAlignment rejected a valid snapshot: " << error << "\n";
    ++failures;
    return;
  }
  CHECK(alignment.valid);
  CHECK_NEAR(alignment.yaw_rotation, measured_yaw - x2::d5::YawFromQuaternionWxyz(
                                             reference.frames[0].root_quaternion_wxyz), 1e-6);

  const x2::d5::WorldState aligned_zero = x2::d5::AlignReferenceFrame(reference.frames[0], alignment);
  // Frame-zero XY is the measured snapshot; the reference frame-zero z is preserved (height).
  CHECK_NEAR(aligned_zero.root_position[0], measured[0], 1e-5);
  CHECK_NEAR(aligned_zero.root_position[1], measured[1], 1e-5);
  CHECK_NEAR(aligned_zero.root_position[2], reference.frames[0].root_position[2], 1e-6);
  CHECK_NEAR(x2::d5::YawFromQuaternionWxyz(aligned_zero.root_quaternion_wxyz), measured_yaw, 1e-5);
  CHECK(aligned_zero.root_position == aligned_zero.body_positions[0]);

  // Every frame keeps its own height exactly and keeps the pelvis alias.
  for (std::size_t frame = 0; frame < reference.frames.size(); ++frame) {
    const x2::d5::WorldState aligned = x2::d5::AlignReferenceFrame(reference.frames[frame], alignment);
    CHECK_NEAR(aligned.root_position[2], reference.frames[frame].root_position[2], 1e-6);
    CHECK_NEAR(aligned.body_positions[5][2], reference.frames[frame].body_positions[5][2], 1e-6);
    CHECK(aligned.root_position == aligned.body_positions[0]);
    CHECK(aligned.root_linear_velocity == aligned.body_linear_velocities[0]);
  }

  // A velocity is a direction: rotation preserves its length and rotates its heading.
  const x2::d5::WorldState aligned_six = x2::d5::AlignReferenceFrame(reference.frames[6], alignment);
  const x2::d5::Vector3 &before = reference.frames[6].root_linear_velocity;
  const x2::d5::Vector3 &after = aligned_six.root_linear_velocity;
  const double before_norm = std::sqrt(before[0] * before[0] + before[1] * before[1]);
  const double after_norm = std::sqrt(after[0] * after[0] + after[1] * after[1]);
  CHECK_NEAR(before_norm, after_norm, 1e-5);
  CHECK_NEAR(after[2], before[2], 1e-6);
  CHECK(std::fabs(after[0] - before[0]) > 1e-4);
}

// The hardware vertical convention.  The measured z of a hardware state is a RELATIVE height with
// no absolute meaning, so the reference clip's frame-zero height is mapped onto the measured
// engagement height: a coordinate-origin alignment, never an absolute-height estimate and never a
// measurement substitution.  The measured state is the caller's value and is not modified here.
void CheckMeasuredRelativeHeightAlignment(const GuidanceReference &reference)
{
  const x2::d5::Vector3 measured = {0.35f, -0.45f, 0.42f};  // a NONZERO measured relative height
  const float measured_yaw = -0.25f;
  std::string error;
  GuidanceAlignment relative;
  CHECK(x2::d5::ComputeEngagementAlignment(reference, measured, measured_yaw,
                                           x2::d5::GuidanceHeightFrame::MEASURED_RELATIVE,
                                           &relative, &error));
  CHECK(relative.valid);
  CHECK(relative.height_frame == x2::d5::GuidanceHeightFrame::MEASURED_RELATIVE);
  CHECK_NEAR(relative.target_position[2], measured[2], 1e-6);
  // x, y and yaw are the same fixed alignment as the reference-absolute convention.
  CHECK_NEAR(relative.target_position[0], measured[0], 1e-6);
  CHECK_NEAR(relative.target_position[1], measured[1], 1e-6);

  // Frame zero lands exactly on the measured engagement height, and its XY is the measured XY.
  const x2::d5::WorldState aligned_zero = x2::d5::AlignReferenceFrame(reference.frames[0], relative);
  CHECK_NEAR(aligned_zero.root_position[0], measured[0], 1e-5);
  CHECK_NEAR(aligned_zero.root_position[1], measured[1], 1e-5);
  CHECK_NEAR(aligned_zero.root_position[2], measured[2], 1e-6);
  CHECK(aligned_zero.root_position == aligned_zero.body_positions[0]);  // root is the pelvis row
  CHECK(aligned_zero.root_linear_velocity == aligned_zero.body_linear_velocities[0]);

  // The reference-absolute alignment of the same clip (the simulation convention, unchanged).
  GuidanceAlignment absolute;
  CHECK(x2::d5::ComputeEngagementAlignment(reference, measured, measured_yaw, &absolute, &error));
  CHECK(absolute.height_frame == x2::d5::GuidanceHeightFrame::REFERENCE_ABSOLUTE);

  // Every later frame keeps the reference's own height DIFFERENCE to frame zero, so the clip's
  // height profile survives the constant vertical translation.
  const double ref_zero_z = reference.frames[0].root_position[2];
  for (std::size_t frame = 0; frame < reference.frames.size(); ++frame) {
    const x2::d5::WorldState aligned = x2::d5::AlignReferenceFrame(reference.frames[frame], relative);
    const x2::d5::WorldState reference_absolute =
        x2::d5::AlignReferenceFrame(reference.frames[frame], absolute);
    const double expected_z =
        static_cast<double>(measured[2]) +
        (static_cast<double>(reference.frames[frame].root_position[2]) - ref_zero_z);
    CHECK_NEAR(aligned.root_position[2], expected_z, 1e-5);
    CHECK(aligned.root_position == aligned.body_positions[0]);
    // The two conventions differ by ONE constant vertical translation: every body's offset from the
    // root and every velocity (root and body) is identical, and only z moves.
    CHECK_NEAR(aligned.root_position[2] - reference_absolute.root_position[2],
               static_cast<double>(measured[2]) - ref_zero_z, 1e-5);
    CHECK_NEAR(aligned.root_position[0], reference_absolute.root_position[0], 1e-6);
    CHECK_NEAR(aligned.root_position[1], reference_absolute.root_position[1], 1e-6);
    CHECK(aligned.root_linear_velocity == reference_absolute.root_linear_velocity);
    CHECK(aligned.root_angular_velocity == reference_absolute.root_angular_velocity);
    for (std::size_t body = 0; body < reference.frames[frame].body_positions.size(); ++body) {
      for (int axis = 0; axis < 3; ++axis) {
        CHECK_NEAR(aligned.body_positions[body][axis] - aligned.root_position[axis],
                   reference_absolute.body_positions[body][axis] -
                       reference_absolute.root_position[axis],
                   1e-6);
      }
      CHECK(aligned.body_linear_velocities[body] ==
            reference_absolute.body_linear_velocities[body]);
    }
  }

  // The packed keyframe root-z channel is `aligned_row.root_z - rebase.root_z` (the packer rebases
  // every row on the current row; a yaw rotation about z leaves z unchanged).  With the measured
  // relative convention that channel must not contain the reference's absolute height: shifting
  // the WHOLE reference vertically must leave it unchanged.
  GuidanceReference shifted = reference;
  for (x2::d5::WorldState &frame : shifted.frames) {
    frame.root_position[2] = static_cast<float>(frame.root_position[2] + 10.0);
    for (x2::d5::Vector3 &body : frame.body_positions) {
      body[2] = static_cast<float>(body[2] + 10.0);
    }
  }
  GuidanceAlignment shifted_relative;
  CHECK(x2::d5::ComputeEngagementAlignment(shifted, measured, measured_yaw,
                                           x2::d5::GuidanceHeightFrame::MEASURED_RELATIVE,
                                           &shifted_relative, &error));
  for (std::size_t frame = 0; frame < reference.frames.size(); ++frame) {
    const x2::d5::WorldState base =
        x2::d5::AlignReferenceFrame(reference.frames[frame], relative);
    const x2::d5::WorldState moved =
        x2::d5::AlignReferenceFrame(shifted.frames[frame], shifted_relative);
    const float base_channel = base.root_position[2] - measured[2];
    const float moved_channel = moved.root_position[2] - measured[2];
    CHECK_NEAR(moved_channel, base_channel, 1e-4);
    // And the channel still carries the reference's own height difference.
    CHECK_NEAR(base_channel,
               static_cast<float>(reference.frames[frame].root_position[2] - ref_zero_z), 1e-5);
  }

  // The same vertical shift under the REFERENCE_ABSOLUTE convention does move the channel by the
  // full 10 m: that convention keeps the clip's absolute height, which is why the hardware source
  // must not use it.
  GuidanceAlignment shifted_absolute;
  CHECK(x2::d5::ComputeEngagementAlignment(reference, measured, measured_yaw, &absolute, &error));
  CHECK(x2::d5::ComputeEngagementAlignment(shifted, measured, measured_yaw, &shifted_absolute,
                                           &error));
  const x2::d5::WorldState absolute_frame =
      x2::d5::AlignReferenceFrame(reference.frames[6], absolute);
  const x2::d5::WorldState shifted_absolute_frame =
      x2::d5::AlignReferenceFrame(shifted.frames[6], shifted_absolute);
  CHECK_NEAR(shifted_absolute_frame.root_position[2] - absolute_frame.root_position[2], 10.0, 1e-3);

  // The lane's guided entry selects the convention from the measured-state source, so a hardware
  // launch passes MEASURED_RELATIVE and a simulation launch keeps today's behaviour.
  CHECK(x2::d5::GuidanceHeightFrameForSource(true) ==
        x2::d5::GuidanceHeightFrame::MEASURED_RELATIVE);
  CHECK(x2::d5::GuidanceHeightFrameForSource(false) ==
        x2::d5::GuidanceHeightFrame::REFERENCE_ABSOLUTE);

  // Both keyframe offsets of the frozen schedule: +16 fixes row 24 and +30 fixes row 38.  Each
  // selected target carries the coordinate-origin alignment, not the clip's absolute height.
  x2::d5::KeyframeSelection selection;
  const int frame_index = 8;  // a frame with both the near and the far target in range
  CHECK(x2::d5::SelectKeyframeTargets(reference, relative, frame_index, &selection, &error));
  CHECK(selection.phase == x2::d5::KeyframePhase::BOTH);
  const x2::d5::KeyframeTarget chosen[2] = {selection.near, selection.far};
  const int expected_rows[2] = {24, 38};  // the frozen +16 and +30 offsets from the current row
  for (std::size_t target = 0; target < 2; ++target) {
    CHECK(chosen[target].window_row == expected_rows[target]);
    const double expected_z =
        static_cast<double>(measured[2]) +
        (static_cast<double>(reference.frames[static_cast<std::size_t>(chosen[target].reference_index)]
                                 .root_position[2]) -
         ref_zero_z);
    CHECK_NEAR(chosen[target].aligned_state.root_position[2], expected_z, 1e-5);
    // The packed keyframe root-z channel: the clip's own height difference, with no absolute term.
    CHECK_NEAR(static_cast<double>(chosen[target].aligned_state.root_position[2] - measured[2]),
               static_cast<double>(
                   reference.frames[static_cast<std::size_t>(chosen[target].reference_index)]
                       .root_position[2] -
                   ref_zero_z),
               1e-5);
    CHECK(chosen[target].aligned_state.root_position ==
          chosen[target].aligned_state.body_positions[0]);
  }

  // A measured height of zero is the nominal hardware case: the clip's frame zero then sits at the
  // measured origin and the channel is the clip's own height difference again.
  GuidanceAlignment zero_relative;
  const x2::d5::Vector3 zero_measured = {0.0f, 0.0f, 0.0f};
  CHECK(x2::d5::ComputeEngagementAlignment(reference, zero_measured, 0.0f,
                                           x2::d5::GuidanceHeightFrame::MEASURED_RELATIVE,
                                           &zero_relative, &error));
  const x2::d5::WorldState zero_aligned =
      x2::d5::AlignReferenceFrame(reference.frames[3], zero_relative);
  CHECK_NEAR(zero_aligned.root_position[2],
             reference.frames[3].root_position[2] - ref_zero_z, 1e-5);
}

void CheckSelection(const GuidanceReference &reference)
{
  GuidanceAlignment alignment;
  std::string error;
  const x2::d5::Vector3 measured = {0.4f, 0.2f, 0.9f};
  if (!x2::d5::ComputeEngagementAlignment(reference, measured, 0.3f, &alignment, &error)) {
    std::cerr << "FAIL alignment for selection: " << error << "\n";
    ++failures;
    return;
  }
  const int n = static_cast<int>(reference.frames.size());  // 40

  struct Case
  {
    int frame_index;
    KeyframePhase phase;
    int near_index;
    int far_index;
  };
  const Case cases[] = {
      {0, KeyframePhase::BOTH, 16, 30},
      {n - 31, KeyframePhase::BOTH, n - 15, n - 1},
      {n - 30, KeyframePhase::NEAR_ONLY, n - 14, -1},
      {n - 17, KeyframePhase::NEAR_ONLY, n - 1, -1},
      {n - 16, KeyframePhase::FINISHED, -1, -1},
      {n - 1, KeyframePhase::FINISHED, -1, -1},
  };
  for (const Case &test : cases) {
    KeyframeSelection selection;
    ++checks;
    if (!x2::d5::SelectKeyframeTargets(reference, alignment, test.frame_index, &selection, &error)) {
      std::cerr << "FAIL selection at frame " << test.frame_index << ": " << error << "\n";
      ++failures;
      continue;
    }
    CHECK(selection.phase == test.phase);
    if (test.phase == KeyframePhase::FINISHED) continue;
    CHECK(selection.near.reference_index == test.near_index);
    CHECK(selection.near.window_row == 24);
    CHECK(SameState(selection.near.aligned_state,
                    x2::d5::AlignReferenceFrame(
                        reference.frames[static_cast<std::size_t>(test.near_index)], alignment)));
    if (test.phase == KeyframePhase::BOTH) {
      CHECK(selection.far.reference_index == test.far_index);
      CHECK(selection.far.window_row == 38);
      CHECK(SameState(selection.far.aligned_state,
                      x2::d5::AlignReferenceFrame(
                          reference.frames[static_cast<std::size_t>(test.far_index)], alignment)));
    }
  }

  // A negative frame index is rejected, never silently treated as finished.
  KeyframeSelection selection;
  ++checks;
  if (x2::d5::SelectKeyframeTargets(reference, alignment, -1, &selection, &error) ||
      error.find("non-negative") == std::string::npos) {
    std::cerr << "FAIL a negative reference frame index must be rejected\n";
    ++failures;
  }
}

void CheckBundleBinding(const std::string &reference_json)
{
  const std::string bootstrap_contract = MakeContractJson();
  const std::string second_contract = MakeContractJson("tennis_000");
  const auto make_asset = [](const std::string &display_id, const std::string &member_id,
                             const std::string &json) {
    x2::d5::GuidanceReferenceAsset asset;
    asset.display_id = display_id;
    asset.member_id = member_id;
    asset.bytes = Bytes(json);
    return asset;
  };

  x2::d5::DiffusionBundlePayload payload;
  payload.closure_verified = true;
  payload.contract.task.vae_identity = kModelId;
  payload.bootstrap_vae.contract_bytes = Bytes(bootstrap_contract);
  payload.guidance_references.push_back(make_asset("serve_l", kMember, reference_json));

  std::vector<x2::d5::LoadedGuidanceReference> loaded;
  std::string error;
  ++checks;
  if (!x2::d5::LoadGuidanceReferences(payload, &loaded, &error)) {
    std::cerr << "FAIL LoadGuidanceReferences rejected the valid bootstrap asset: " << error << "\n";
    ++failures;
  } else {
    CHECK(loaded.size() == 1);
    CHECK(loaded.front().display_id == "serve_l");
    CHECK(loaded.front().member_id == kMember);
    CHECK(loaded.front().reference.valid);
    CHECK(loaded.front().reference.frames.size() == static_cast<std::size_t>(kFrameCount));
    CHECK(loaded.front().reference.member_contract_json.empty());
  }

  // The bootstrap table keeps working when it embeds the exact bootstrap contract, but not when
  // it embeds a different one.
  {
    x2::d5::DiffusionBundlePayload embedded = payload;
    embedded.guidance_references.front().bytes =
        Bytes(MakeReferenceJson(kFrameCount, kMember, bootstrap_contract));
    loaded.clear();
    ++checks;
    if (!x2::d5::LoadGuidanceReferences(embedded, &loaded, &error) || loaded.size() != 1) {
      std::cerr << "FAIL the bootstrap table with the exact embedded contract must be accepted\n";
      ++failures;
    }
  }
  {
    x2::d5::DiffusionBundlePayload wrong = payload;
    wrong.guidance_references.front().bytes =
        Bytes(MakeReferenceJson(kFrameCount, kMember, second_contract));
    loaded.clear();
    ++checks;
    if (x2::d5::LoadGuidanceReferences(wrong, &loaded, &error) ||
        error.find("selected bundle contract") == std::string::npos) {
      std::cerr << "FAIL a bootstrap table embedding another contract must be rejected\n";
      ++failures;
    }
  }

  // A two-member same-cohort bundle: the second member table embeds its exact member contract.
  x2::d5::DiffusionBundlePayload cohort = payload;
  cohort.guidance_references.push_back(make_asset(
      "serve_r", "tennis_000", MakeReferenceJson(kFrameCount, "tennis_000", second_contract)));
  loaded.clear();
  ++checks;
  if (!x2::d5::LoadGuidanceReferences(cohort, &loaded, &error)) {
    std::cerr << "FAIL the two-member cohort references were rejected: " << error << "\n";
    ++failures;
  } else {
    CHECK(loaded.size() == 2);
    CHECK(loaded[1].display_id == "serve_r");
    CHECK(loaded[1].member_id == "tennis_000");
    CHECK(loaded[1].reference.valid);
    CHECK(!loaded[1].reference.member_contract_json.empty());
  }

  // A non-bootstrap member requires the embedded contract.
  {
    x2::d5::DiffusionBundlePayload missing = cohort;
    missing.guidance_references[1].bytes = Bytes(MakeReferenceJson(kFrameCount, "tennis_000"));
    loaded.clear();
    ++checks;
    if (x2::d5::LoadGuidanceReferences(missing, &loaded, &error) ||
        error.find("member_contract_json") == std::string::npos) {
      std::cerr << "FAIL a non-bootstrap table without the embedded contract must be rejected\n";
      ++failures;
    }
  }
  // The declared asset member and the table member must agree.
  {
    x2::d5::DiffusionBundlePayload mismatch = cohort;
    mismatch.guidance_references[1].bytes =
        Bytes(MakeReferenceJson(kFrameCount, kMember, second_contract));
    loaded.clear();
    ++checks;
    if (x2::d5::LoadGuidanceReferences(mismatch, &loaded, &error) ||
        error.find("does not match") == std::string::npos) {
      std::cerr << "FAIL a declared/table member mismatch must be rejected\n";
      ++failures;
    }
  }
  // The embedded contract must share the bundle cohort model.
  {
    const std::string foreign_model = MakeContractJson("tennis_000", "other_model");
    x2::d5::DiffusionBundlePayload bad = cohort;
    bad.guidance_references[1].bytes =
        Bytes(MakeReferenceJson(kFrameCount, "tennis_000", foreign_model));
    loaded.clear();
    ++checks;
    if (x2::d5::LoadGuidanceReferences(bad, &loaded, &error) ||
        error.find("cohort model") == std::string::npos) {
      std::cerr << "FAIL an embedded contract with a foreign model must be rejected\n";
      ++failures;
    }
  }
  // The embedded contract must use the diffusion bootstrap body order.
  {
    std::string swapped = second_contract;
    ReplaceFirst(&swapped, "left_knee_link", "@@TMP@@");
    ReplaceFirst(&swapped, "right_knee_link", "left_knee_link");
    ReplaceFirst(&swapped, "@@TMP@@", "right_knee_link");
    x2::d5::DiffusionBundlePayload bad = cohort;
    bad.guidance_references[1].bytes =
        Bytes(MakeReferenceJson(kFrameCount, "tennis_000", swapped));
    loaded.clear();
    ++checks;
    if (x2::d5::LoadGuidanceReferences(bad, &loaded, &error) ||
        error.find("body order") == std::string::npos) {
      std::cerr << "FAIL an embedded contract with a different body order must be rejected\n";
      ++failures;
    }
  }
  // The embedded contract must declare the table's member id.
  {
    const std::string mislabeled = MakeContractJson(kMember);
    x2::d5::DiffusionBundlePayload bad = cohort;
    bad.guidance_references[1].bytes =
        Bytes(MakeReferenceJson(kFrameCount, "tennis_000", mislabeled));
    loaded.clear();
    ++checks;
    if (x2::d5::LoadGuidanceReferences(bad, &loaded, &error) ||
        error.find("teacher_id") == std::string::npos) {
      std::cerr << "FAIL an embedded contract with a different teacher_id must be rejected\n";
      ++failures;
    }
  }

  // An unverified closure installs no guided references.
  payload.closure_verified = false;
  loaded.clear();
  error.clear();
  ++checks;
  if (x2::d5::LoadGuidanceReferences(payload, &loaded, &error) || error.empty()) {
    std::cerr << "FAIL an unverified closure with declared references must be rejected\n";
    ++failures;
  }

  // A bundle that declares no references loads an empty list.
  x2::d5::DiffusionBundlePayload empty;
  empty.closure_verified = true;
  loaded.assign(1, x2::d5::LoadedGuidanceReference{});
  ++checks;
  if (!x2::d5::LoadGuidanceReferences(empty, &loaded, &error) || !loaded.empty()) {
    std::cerr << "FAIL a bundle with no references must yield an empty list\n";
    ++failures;
  }
}

}  // namespace

int main()
{
  const std::string json = MakeReferenceJson();
  CheckReferenceValidation(json);
  CheckContractBinding();

  GuidanceReference reference;
  std::string error;
  const GuidanceReferenceBinding binding = MakeBinding();
  if (!x2::d5::ParseGuidanceReference(json, binding, &reference, &error)) {
    std::cerr << "FAIL canonical reference parse failed before alignment: " << error << "\n";
    ++failures;
  } else {
    CheckAlignment(reference);
    CheckMeasuredRelativeHeightAlignment(reference);
    CheckSelection(reference);
  }
  CheckBundleBinding(json);

  if (failures == 0) {
    std::cout << "diffusion guidance tests: all passed (" << checks << " checks)\n";
    return 0;
  }
  std::cerr << "diffusion guidance tests: " << failures << " of " << checks << " checks failed\n";
  return 1;
}
