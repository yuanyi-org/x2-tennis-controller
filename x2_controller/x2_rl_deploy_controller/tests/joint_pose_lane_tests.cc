// Joint-pose lane proof: measured-window encoding, the bounded Euler sampler and the generated
// reference table.  The three units are the whole lane between the measured ring and the tracker's
// reference, so this suite drives them directly with synthetic rows.  No ONNX session is created;
// the Euler loop takes the same `JointPoseDenoiserCall` seam that `JointPoseGenerator` binds to the
// real graph.
//
// All failures are explicit: the process returns non-zero when any check failed.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "x2_rl_deploy_controller/diffusion_flow_grid.h"
#include "x2_rl_deploy_controller/joint_pose_reference.h"
#include "x2_rl_deploy_controller/joint_pose_sampler.h"
#include "x2_rl_deploy_controller/joint_pose_window.h"
#include "x2_rl_deploy_controller/x2_kinematics.h"
#include "test_support.h"

using x2_test::failures;
using namespace x2::joint_pose;

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;

#define CHECK_NEAR(actual, expected, tolerance) X2_TEST_CHECK_NEAR_WITH_TOLERANCE_17G(actual, expected, tolerance)

bool Contains(const std::string &haystack, const std::string &needle)
{
  return haystack.find(needle) != std::string::npos;
}

Eigen::Quaternionf YawQuaternion(double yaw)
{
  return Eigen::Quaternionf(static_cast<float>(std::cos(yaw * 0.5)), 0.0F, 0.0F,
                            static_cast<float>(std::sin(yaw * 0.5)));
}

double YawOfQuaternion(const Eigen::Quaternionf &quat)
{
  return std::atan2(2.0 * (static_cast<double>(quat.w()) * quat.z() +
                           static_cast<double>(quat.x()) * quat.y()),
                    1.0 - 2.0 * (static_cast<double>(quat.y()) * quat.y() +
                                 static_cast<double>(quat.z()) * quat.z()));
}

/// Known statistics with every channel distinct, so a mean/std mix-up cannot pass by accident.
JointPoseStats KnownStats()
{
  JointPoseStats stats;
  stats.valid = true;
  for (int channel = 0; channel < kChannels; ++channel) {
    stats.mean[static_cast<std::size_t>(channel)] =
        -0.3F + 0.01F * static_cast<float>(channel);
    stats.std[static_cast<std::size_t>(channel)] =
        0.5F + 0.01F * static_cast<float>(channel);
  }
  return stats;
}

MeasuredRow SyntheticRow(double yaw, float offset)
{
  MeasuredRow row;
  row.root_quat_w = YawQuaternion(yaw);
  row.q = Eigen::VectorXf::Zero(kJointCount);
  row.dq = Eigen::VectorXf::Zero(kJointCount);
  for (int joint = 0; joint < kJointCount; ++joint) {
    row.q[joint] = offset + 0.01F * static_cast<float>(joint);
    row.dq[joint] = -offset + 0.005F * static_cast<float>(joint);
  }
  return row;
}

/// Undo the z-score of one channel: the encoder's single float32 store is the only lossy step.
double RawChannel(const JointPoseRow &row, int channel, const JointPoseStats &stats)
{
  return static_cast<double>(stats.mean[static_cast<std::size_t>(channel)]) +
         static_cast<double>(stats.std[static_cast<std::size_t>(channel)]) *
             static_cast<double>(row.values[static_cast<std::size_t>(channel)]);
}

double EncodedYaw(const JointPoseRow &row, const JointPoseStats &stats)
{
  return std::atan2(RawChannel(row, 1, stats), RawChannel(row, 0, stats));
}

float ExpectedZScore(float value, int channel, const JointPoseStats &stats)
{
  const double mean = static_cast<double>(stats.mean[static_cast<std::size_t>(channel)]);
  const double deviation = static_cast<double>(stats.std[static_cast<std::size_t>(channel)]);
  return static_cast<float>((static_cast<double>(value) - mean) / deviation);
}

void WindowEncoding()
{
  const JointPoseStats stats = KnownStats();
  std::array<MeasuredRow, kMeasuredRows> rows;
  // The same heading on every row: the encoding must remove it, so every clean row is local yaw 0.
  const double heading = 20.0 * kDegToRad;
  for (int index = 0; index < kMeasuredRows; ++index) {
    rows[static_cast<std::size_t>(index)] =
        SyntheticRow(heading, 0.1F * static_cast<float>(index + 1));
  }

  JointPoseWindow window;
  Eigen::Quaternionf centre_heading = Eigen::Quaternionf::Identity();
  std::string error;
  CHECK(EncodeMeasuredWindow(rows, stats, &window, &centre_heading, &error));
  CHECK(error.empty());
  CHECK_NEAR(YawOfQuaternion(centre_heading), heading, 1e-5);

  for (int index = 0; index < kPastSteps; ++index) {
    const JointPoseRow &row = window[static_cast<std::size_t>(index)];
    CHECK(std::abs(EncodedYaw(row, stats)) <= 1e-3);
    const double first_norm = std::sqrt(RawChannel(row, 0, stats) * RawChannel(row, 0, stats) +
                                        RawChannel(row, 1, stats) * RawChannel(row, 1, stats) +
                                        RawChannel(row, 2, stats) * RawChannel(row, 2, stats));
    CHECK_NEAR(first_norm, 1.0, 1e-5);
    for (int joint = 0; joint < kJointCount; ++joint) {
      CHECK(row.values[static_cast<std::size_t>(kJointPositionOffset + joint)] ==
            ExpectedZScore(rows[static_cast<std::size_t>(index)].q[joint],
                           kJointPositionOffset + joint, stats));
      CHECK(row.values[static_cast<std::size_t>(kJointVelocityOffset + joint)] ==
            ExpectedZScore(rows[static_cast<std::size_t>(index)].dq[joint],
                           kJointVelocityOffset + joint, stats));
    }
  }
  // The centre row and the future block are not written by an encoder call.
  for (int index = kPastSteps; index < kWindowRows; ++index) {
    for (float value : window[static_cast<std::size_t>(index)].values) CHECK(value == 0.0F);
  }

  // A turn between the history and the centre row: first row -30 degrees, centre row local 0.
  for (int index = 0; index < kPastSteps; ++index) {
    rows[static_cast<std::size_t>(index)] = SyntheticRow(0.0, 0.0F);
  }
  rows[kPastSteps] = SyntheticRow(30.0 * kDegToRad, 0.0F);
  CHECK(EncodeMeasuredWindow(rows, stats, &window, &centre_heading, &error));
  CHECK_NEAR(EncodedYaw(window[0], stats), -30.0 * kDegToRad, 1e-3);
  CHECK_NEAR(EncodedYaw(window[kPastSteps - 1], stats), -30.0 * kDegToRad, 1e-3);
  CHECK_NEAR(YawOfQuaternion(centre_heading), 30.0 * kDegToRad, 1e-3);
  const Eigen::Quaternionf centre_local = centre_heading.conjugate() * rows[kPastSteps].root_quat_w;
  CHECK_NEAR(YawOfQuaternion(centre_local), 0.0, 1e-6);

  // Refusals leave the output untouched.
  JointPoseWindow sentinel;
  for (JointPoseRow &row : sentinel) row.values.fill(7.0F);
  JointPoseWindow untouched = sentinel;
  rows[2].q = Eigen::VectorXf::Zero(kJointCount - 1);
  CHECK(!EncodeMeasuredWindow(rows, stats, &untouched, &centre_heading, &error));
  CHECK(Contains(error, "31"));
  CHECK(std::memcmp(&untouched[0], &sentinel[0], sizeof(JointPoseWindow)) == 0);

  rows[2] = SyntheticRow(0.0, 0.0F);
  rows[5].dq[3] = std::numeric_limits<float>::quiet_NaN();
  CHECK(!EncodeMeasuredWindow(rows, stats, &untouched, &centre_heading, &error));
  CHECK(Contains(error, "non-finite"));
  CHECK(std::memcmp(&untouched[0], &sentinel[0], sizeof(JointPoseWindow)) == 0);
}

void CheckStepIds(const JointPoseStepIds &ids, int source_level)
{
  for (int row = 0; row < kWindowRows; ++row) {
    const long long expected = row < kPastSteps ? 0LL : static_cast<long long>(source_level);
    CHECK(ids[static_cast<std::size_t>(row)][0] == expected);
    CHECK(ids[static_cast<std::size_t>(row)][1] == expected);
  }
}

double GeneratedDistance(const JointPoseWindow &window, const JointPoseWindow &target)
{
  double distance = 0.0;
  for (int row = kPastSteps; row < kWindowRows; ++row) {
    for (int channel = 0; channel < kChannels; ++channel) {
      distance += std::abs(static_cast<double>(window[static_cast<std::size_t>(row)].values[
                               static_cast<std::size_t>(channel)]) -
                           static_cast<double>(target[static_cast<std::size_t>(row)].values[
                               static_cast<std::size_t>(channel)]));
    }
  }
  return distance;
}

void EulerSampler()
{
  x2::d5::FlowGrid grid;
  std::string error;
  CHECK(x2::d5::BuildFlowGrid(1000, kEulerSteps, &grid, &error));
  CHECK(grid.valid);

  JointPoseWindow clean;
  JointPoseWindow noise;
  for (int row = 0; row < kWindowRows; ++row) {
    for (int channel = 0; channel < kChannels; ++channel) {
      clean[static_cast<std::size_t>(row)].values[static_cast<std::size_t>(channel)] =
          static_cast<float>(100 * row + channel);
      noise[static_cast<std::size_t>(row)].values[static_cast<std::size_t>(channel)] =
          -static_cast<float>(10 * row + channel);
    }
  }
  JointPoseWindow target;
  for (int row = kPastSteps; row < kWindowRows; ++row) {
    for (int channel = 0; channel < kChannels; ++channel) {
      target[static_cast<std::size_t>(row)].values[static_cast<std::size_t>(channel)] =
          0.25F + 0.001F * static_cast<float>(row * kChannels + channel);
    }
  }

  int calls = 0;
  std::vector<double> distances;
  const JointPoseDenoiserCall denoiser =
      [&](const JointPoseWindow &tokens, const JointPoseStepIds &step_ids, JointPoseWindow *x0_hat,
          std::string *call_error) {
        ++calls;
        CheckStepIds(step_ids, grid.levels[static_cast<std::size_t>(calls - 1)]);
        // The clean history reaches every call unchanged.
        CHECK(std::memcmp(&tokens[0], &clean[0], sizeof(JointPoseRow) * kPastSteps) == 0);
        distances.push_back(GeneratedDistance(tokens, target));
        *x0_hat = target;
        if (call_error) call_error->clear();
        return true;
      };

  JointPoseWindow sampled;
  CHECK(RunJointPoseEuler(denoiser, grid, clean, noise, &sampled, &error));
  CHECK(calls == kEulerSteps);
  CHECK(distances.size() == static_cast<std::size_t>(kEulerSteps));
  for (std::size_t index = 1; index < distances.size(); ++index) {
    CHECK(distances[index] < distances[index - 1]);
  }
  CHECK(std::memcmp(&sampled[0], &clean[0], sizeof(JointPoseRow) * kPastSteps) == 0);
  CHECK(std::memcmp(&sampled[kPastSteps], &target[kPastSteps],
                    sizeof(JointPoseRow) * kGeneratedRows) == 0);

  // A denoiser that returns its input: every update is `ratio * x + (1 - ratio) * x`, so the
  // initial noise block survives bit-identically and the clean history is still untouched.
  const JointPoseDenoiserCall identity =
      [](const JointPoseWindow &tokens, const JointPoseStepIds &, JointPoseWindow *x0_hat,
         std::string *call_error) {
        *x0_hat = tokens;
        if (call_error) call_error->clear();
        return true;
      };
  JointPoseWindow kept;
  CHECK(RunJointPoseEuler(identity, grid, clean, noise, &kept, &error));
  CHECK(std::memcmp(&kept[0], &clean[0], sizeof(JointPoseRow) * kPastSteps) == 0);
  // `ratio * x + (1 - ratio) * x` is exact here but is not guaranteed exact for every float, so
  // the generated block is compared with one float tolerance rather than byte equality.
  float identity_error = 0.0F;
  for (int row = kPastSteps; row < kWindowRows; ++row) {
    for (int channel = 0; channel < kChannels; ++channel) {
      identity_error = std::max(
          identity_error,
          std::abs(kept[static_cast<std::size_t>(row)].values[static_cast<std::size_t>(channel)] -
                   noise[static_cast<std::size_t>(row)].values[static_cast<std::size_t>(channel)]));
    }
  }
  CHECK(identity_error <= 1e-5F);

  // A non-descending ladder.
  x2::d5::FlowGrid non_descending;
  non_descending.valid = true;
  non_descending.max_level = 1000;
  non_descending.steps = kEulerSteps;
  non_descending.levels = {1000, 833, 833, 500, 333, 167, 0};
  JointPoseWindow untouched;
  untouched[0].values[0] = 42.0F;
  CHECK(!RunJointPoseEuler(denoiser, non_descending, clean, noise, &untouched, &error));
  CHECK(Contains(error, "strictly descending"));
  CHECK(untouched[0].values[0] == 42.0F);

  // A source level of zero.  The dedicated `source <= 0` guard cannot be reached with a ladder
  // that passes the pre-loop validation (a strictly descending ladder ending at zero has no
  // internal zero), so the earlier "must start at the process max level" guard refuses this grid.
  x2::d5::FlowGrid zero_source;
  zero_source.valid = true;
  zero_source.max_level = 1;
  zero_source.steps = 1;
  zero_source.levels = {0, 0};
  CHECK(!RunJointPoseEuler(denoiser, zero_source, clean, noise, &untouched, &error));
  CHECK(Contains(error, "must start at the process max level"));

  // Non-finite windows.
  JointPoseWindow bad_clean = clean;
  bad_clean[0].values[3] = std::numeric_limits<float>::quiet_NaN();
  CHECK(!RunJointPoseEuler(denoiser, grid, bad_clean, noise, &untouched, &error));
  CHECK(Contains(error, "clean history"));
  JointPoseWindow bad_noise = noise;
  bad_noise[kCurrentRow].values[1] = std::numeric_limits<float>::infinity();
  CHECK(!RunJointPoseEuler(denoiser, grid, clean, bad_noise, &untouched, &error));
  CHECK(Contains(error, "initial noise"));
  CHECK(untouched[0].values[0] == 42.0F);
}

JointPoseStats IdentityStatsWithWaist(float yaw, float pitch, float roll)
{
  JointPoseStats stats;
  stats.valid = true;
  for (int channel = 0; channel < kChannels; ++channel) {
    stats.mean[static_cast<std::size_t>(channel)] = 0.0F;
    stats.std[static_cast<std::size_t>(channel)] = 1.0F;
  }
  // The packed identity rotation: first column (1, 0, 0), second column (0, 1, 0).
  stats.mean[0] = 1.0F;
  stats.mean[4] = 1.0F;
  stats.mean[static_cast<std::size_t>(kJointPositionOffset + 12)] = yaw;
  stats.mean[static_cast<std::size_t>(kJointPositionOffset + 13)] = pitch;
  stats.mean[static_cast<std::size_t>(kJointPositionOffset + 14)] = roll;
  return stats;
}

std::vector<std::string> JointNamesWithWaist()
{
  std::vector<std::string> names;
  for (int joint = 0; joint < kJointCount; ++joint) names.push_back("joint_" + std::to_string(joint));
  names[12] = "waist_yaw_joint";
  names[13] = "waist_pitch_joint";
  names[14] = "waist_roll_joint";
  return names;
}

void GeneratedReferenceTable()
{
  const std::vector<std::string> names = JointNamesWithWaist();
  const WaistIndices waist = FindWaistIndices(names);
  CHECK(waist.yaw == 12);
  CHECK(waist.pitch == 13);
  CHECK(waist.roll == 14);
  const JointPoseStats stats = IdentityStatsWithWaist(0.3F, -0.2F, 0.1F);
  const JointPoseWindow window{};  // every normalized value 0, so the raw row is the mean

  GeneratedReference reference;
  std::string error;
  JointPoseFrame frame;
  bool clamped = false;
  CHECK(!reference.installed());
  CHECK(reference.installed_tail() == -1);
  CHECK(!reference.FrameAt(0, &frame, &clamped, &error));

  float delta = -1.0F;
  CHECK(reference.InstallWindow(window, stats, names, waist, Eigen::Quaternionf::Identity(), 0, &delta,
                                &error));
  CHECK(delta == 0.0F);
  CHECK(reference.installed());
  CHECK(reference.installed_base() == 0);
  CHECK(reference.generation_index() == 0);
  CHECK(reference.installed_tail() == kFutureSteps);
  // The window has 41 rows, but only rows 8..40 are generated rows: the table installs
  // kGeneratedRows = 33 absolute-index rows.
  CHECK(reference.installed_tail() - reference.installed_base() + 1 == kGeneratedRows);

  CHECK(reference.FrameAt(0, &frame, &clamped, &error));
  CHECK(!clamped);
  CHECK(frame.q.size() == kJointCount && frame.dq.size() == kJointCount);
  CHECK_NEAR(frame.q[12], 0.3, 1e-6);
  CHECK_NEAR(frame.q[13], -0.2, 1e-6);
  CHECK_NEAR(frame.q[14], 0.1, 1e-6);
  CHECK_NEAR(frame.anchor.norm(), 1.0, 1e-5);
  CHECK(frame.anchor.angularDistance(Eigen::Quaternionf::Identity()) > 1e-3);
  Eigen::Quaternionf expected_anchor;
  CHECK(ComputeX2TorsoOrientation(Eigen::Quaternionf::Identity(), Eigen::Vector3f(0.3F, -0.2F, 0.1F),
                                  &expected_anchor, &error));
  CHECK_NEAR(frame.anchor.angularDistance(expected_anchor), 0.0, 1e-6);

  JointPoseFrame tail_frame;
  JointPoseFrame clamped_frame;
  CHECK(reference.FrameAt(reference.installed_tail(), &tail_frame, &clamped, &error));
  CHECK(!clamped);
  CHECK(reference.FrameAt(reference.installed_tail() + 8, &clamped_frame, &clamped, &error));
  CHECK(clamped);
  CHECK(tail_frame.anchor.angularDistance(clamped_frame.anchor) <= 1e-6);
  CHECK(tail_frame.q == clamped_frame.q);
  CHECK(tail_frame.dq == clamped_frame.dq);

  // A non-finite window is refused and the previous install stays readable.
  JointPoseFrame before;
  CHECK(reference.FrameAt(0, &before, &clamped, &error));
  JointPoseWindow non_finite = window;
  non_finite[kCurrentRow].values[5] = std::numeric_limits<float>::quiet_NaN();
  CHECK(!reference.InstallWindow(non_finite, stats, names, waist, Eigen::Quaternionf::Identity(), 32,
                                 &delta, &error));
  CHECK(Contains(error, "non-finite"));
  JointPoseFrame after;
  CHECK(reference.FrameAt(0, &after, &clamped, &error));
  CHECK(before.anchor.angularDistance(after.anchor) <= 1e-6);

  // A second install composes the new heading and reports the wrapped yaw change.
  float second_delta = 0.0F;
  CHECK(reference.InstallWindow(window, stats, names, waist, YawQuaternion(10.0 * kDegToRad), 32,
                                &second_delta, &error));
  CHECK_NEAR(second_delta, 10.0 * kDegToRad, 1e-5);
  CHECK(reference.installed_base() == 32);
  CHECK(reference.installed_tail() == 32 + kFutureSteps);
  CHECK_NEAR(std::abs(reference.last_yaw_delta_rad()), 10.0 * kDegToRad, 1e-5);
}

void MeasuredRing()
{
  JointPoseStats stats;
  stats.valid = true;
  stats.mean.fill(0.0F);
  stats.std.fill(1.0F);

  MeasuredHistory history;
  CHECK(!history.Complete());
  CHECK(history.newest_tick() == -1);
  for (int index = 0; index < 7; ++index) {
    history.Push(SyntheticRow(0.0, static_cast<float>(index)), index, 1);
  }
  CHECK(!history.Complete());
  CHECK(history.newest_tick() == 6);
  history.Push(SyntheticRow(0.0, 7.0F), 7, 1);
  CHECK(!history.Complete());  // eight pushes is one short of the nine measured rows
  history.Push(SyntheticRow(0.0, 8.0F), 8, 1);
  CHECK(history.Complete());

  JointPoseWindow window;
  Eigen::Quaternionf heading;
  std::string error;
  CHECK(history.BuildWindow(stats, &window, &heading, &error));
  CHECK(window[0].values[kJointPositionOffset] == 0.0F);
  CHECK(window[kPastSteps - 1].values[kJointPositionOffset] == 7.0F);

  // A gap above the tolerance discards the ring before the new row.
  MeasuredHistory gapped;
  for (int index = 0; index < 5; ++index) {
    gapped.Push(SyntheticRow(0.0, static_cast<float>(index)), index, 1);
  }
  CHECK(gapped.newest_tick() == 4);
  gapped.Push(SyntheticRow(0.0, 99.0F), 20, 3);
  CHECK(!gapped.Complete());
  CHECK(gapped.newest_tick() == 20);
  for (int index = 1; index <= 8; ++index) {
    gapped.Push(SyntheticRow(0.0, static_cast<float>(99 + index)), 20 + index, 1);
  }
  CHECK(gapped.Complete());
  CHECK(gapped.BuildWindow(stats, &window, &heading, &error));
  CHECK(window[0].values[kJointPositionOffset] == 99.0F);
  CHECK(window[kPastSteps - 1].values[kJointPositionOffset] == 106.0F);
}

}  // namespace

int main()
{
  WindowEncoding();
  EulerSampler();
  GeneratedReferenceTable();
  MeasuredRing();
  if (failures != 0) {
    std::fprintf(stderr, "joint pose lane tests: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("joint pose lane tests: PASS\n");
  return 0;
}
