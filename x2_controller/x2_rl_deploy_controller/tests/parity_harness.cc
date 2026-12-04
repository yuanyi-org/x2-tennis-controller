// Observation/action parity harness (plan section 12, finding D). ROS-free, ORT CPU only.
//
// For each supported mjlab tracking contract it: seeds FROZEN NONZERO distinct
// inputs (gyro, projected gravity, torso-anchor and reference-anchor quaternions, reference
// joint pos/vel, measured joint pos/vel, previous action), builds the observation with the
// PRODUCTION TrackingAdapter, runs the observation-sensitive synthetic actor ONNX, and writes
// the observation and resulting action to a text file. check_tracking_numeric_parity.py then
// reproduces the observation from mjlab's own observation functions and the action from the
// shared actor weights, comparing element-by-element. Synthetic models stay in /tmp.
//
// Pelvis coverage (lane C/fixes): starts from raw nonzero pelvis IMU quaternion and mixed
// waist angles, computing the measured anchor through the PRODUCTION
// ComputeMeasuredAnchorOrientation helper dispatched via adapter.selected_anchor().
// Sub-scenarios test re-entry with changed robot heading, waist-motion invariance,
// UpdateReference-based live frame, reordered body_names resolution, and wrong-torso
// wiring. The real x2_qianghuo_dr.onnx loop (torso_link anchor, legacy pelvis-IMU FK)
// provides full observation/action parity at multiple reference frames via independent
// Python ORT validation.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <filesystem>
namespace fs = std::filesystem;

#include <onnxruntime_cxx_api.h>

#include "x2_rl_deploy_controller/anchor_contract.h"
#include "x2_rl_deploy_controller/policy_adapter.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"
#include "x2_rl_deploy_controller/ort_value_guard.h"
#include "x2_rl_deploy_controller/tracking_adapter.h"

namespace
{
constexpr int N = 31;

float FrozenJointPos(int i) { return 0.30f * std::sin(0.7f * i + 0.1f); }
float FrozenJointVel(int i) { return 0.20f * std::cos(0.5f * i + 0.2f); }
float FrozenPrevAction(int i) { return 0.15f * std::sin(0.3f * i + 0.4f); }
float FrozenRefPos(int i) { return 0.25f * std::cos(0.6f * i + 0.3f); }
float FrozenRefVel(int i) { return 0.10f * std::sin(0.4f * i + 0.5f); }

// Copy action data out of an ORT tensor before the Ort::Value goes out of scope.
// For single-inference operations this is not needed (results stays alive), but
// for the waist-change block the inner scope must keep Ort::Values alive.
struct ScopedAction {
  float data[N];
  bool valid{false};
};

ScopedAction CopyAction(Ort::Value &tensor)
{
  ScopedAction out;
  if (!ValidateActualFloatTensor(tensor, {1, N}, "scoped action", nullptr)) return out;
  const float *src = tensor.GetTensorData<float>();
  std::copy(src, src + N, out.data);
  out.valid = true;
  return out;
}
}  // namespace

static int EmitObservationAndAction(std::ofstream &out, const std::string &name,
                                     TrackingAdapter *adapter, AdapterObsContext *ctx,
                                     const Eigen::VectorXf &ref_pos, const Eigen::VectorXf &ref_vel,
                                     const Eigen::Quaternionf &robot_anchor,
                                     const Eigen::Quaternionf &ref_anchor,
                                     Ort::Session &session,
                                     std::string *error)
{
  ctx->robot_anchor_quat_w = robot_anchor;
  if (!adapter->BeginTracking(robot_anchor, ref_pos, ref_vel, ref_anchor, 0.0, 1.0)) {
    std::fprintf(stderr, "BeginTracking %s failed: %s\n", name.c_str(), adapter->begin_tracking_error().c_str());
    return 1;
  }
  Eigen::VectorXf obs;
  if (!adapter->BuildObservation(*ctx, &obs, error)) {
    std::fprintf(stderr, "build %s: %s\n", name.c_str(), error->c_str());
    return 1;
  }

  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<float> obs_data(obs.data(), obs.data() + obs.size());
  int64_t obs_shape[] = {1, static_cast<int64_t>(obs.size())};
  float ts = 0.0f;
  int64_t ts_shape[] = {1, 1};
  std::vector<Ort::Value> inputs;
  inputs.push_back(Ort::Value::CreateTensor<float>(memory, obs_data.data(), obs_data.size(), obs_shape, 2));
  inputs.push_back(Ort::Value::CreateTensor<float>(memory, &ts, 1, ts_shape, 2));
  const char *in_names[] = {"obs", "time_step"};
  const char *out_names[] = {"actions", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"};
  auto results = session.Run(Ort::RunOptions{nullptr}, in_names, inputs.data(), 2, out_names, 7);
  std::string guard_error;
  if (!ValidateActualFloatTensor(results[0], {1, N}, "parity actions", &guard_error)) {
    std::fprintf(stderr, "actor %s: %s\n", name.c_str(), guard_error.c_str());
    return 1;
  }
  const float *action = results[0].GetTensorData<float>();

  out << name << " obs " << obs.size();
  for (int i = 0; i < obs.size(); ++i) out << " " << obs(i);
  out << "\n";
  out << name << " action " << N;
  for (int i = 0; i < N; ++i) out << " " << action[i];
  out << "\n";
  return 0;
}

// Helper to run ONNX inference on a built observation and write output.
// Owns its Ort::Values throughout — no dangling pointers.
static int EmitObservationActionOnly(std::ofstream &out, const std::string &name,
                                      const Eigen::VectorXf &obs,
                                      Ort::Session &session)
{
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<float> obs_data(obs.data(), obs.data() + obs.size());
  int64_t obs_shape[] = {1, static_cast<int64_t>(obs.size())};
  float ts = 0.0f;
  int64_t ts_shape[] = {1, 1};
  std::vector<Ort::Value> inputs;
  inputs.push_back(Ort::Value::CreateTensor<float>(memory, obs_data.data(), obs_data.size(), obs_shape, 2));
  inputs.push_back(Ort::Value::CreateTensor<float>(memory, &ts, 1, ts_shape, 2));
  const char *in_names[] = {"obs", "time_step"};
  const char *out_names[] = {"actions", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"};
  auto results = session.Run(Ort::RunOptions{nullptr}, in_names, inputs.data(), 2, out_names, 7);
  std::string guard_error;
  if (!ValidateActualFloatTensor(results[0], {1, N}, "parity actions", &guard_error)) {
    std::fprintf(stderr, "actor %s: %s\n", name.c_str(), guard_error.c_str());
    return 1;
  }
  // Copy action while Ort::Value is alive.
  ScopedAction sa = CopyAction(results[0]);
  if (!sa.valid) {
    std::fprintf(stderr, "actor %s: invalid action\n", name.c_str());
    return 1;
  }
  out << name << " obs " << obs.size();
  for (int i = 0; i < obs.size(); ++i) out << " " << obs(i);
  out << "\n";
  out << name << " action " << N;
  for (int i = 0; i < N; ++i) out << " " << sa.data[i];
  out << "\n";
  return 0;
}

int main(int argc, char **argv)
{
  if (argc != 4) { std::fprintf(stderr, "usage: parity_harness <hardware-config> <fixture-dir> <out-file>\n"); return 2; }
  HardwareConfigLoad config;
  if (!LoadHardwareConfigBase(argv[1], &config)) { std::fprintf(stderr, "config load failed\n"); return 2; }
  const std::string root = argv[2];
  auto env = std::make_shared<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "parity_harness");
  std::ofstream out(argv[3]);
  if (!out) { std::fprintf(stderr, "cannot open output\n"); return 2; }
  out.precision(9);

  const char *contracts[] = {"baseline164", "gravity161", "anchor167", "scaled164", "pelvis164"};
  for (const char *name : contracts) {
    ResolvedPolicySpec spec;
    spec.name = name;
    spec.model_path = root + "/" + name + ".onnx";
    spec.family = PolicyFamily::TRACKING;
    spec.mode = ResolvedPolicyMode::NAMED;
    spec.effective_gain_multiplier = 1.0;
    LoadedPolicy loaded;
    std::string error;
    if (!LoadResolvedPolicy(spec, config.config, env, &loaded, &error)) {
      std::fprintf(stderr, "load %s failed: %s\n", name, error.c_str());
      return 1;
    }

    // Production adapter, seeded from the checked metadata/plan/body names.
    TrackingAdapter adapter;
    adapter.Init(loaded.metadata, "obs", "actions", loaded.anchor_body_name, loaded.body_names);
    if (!adapter.Validate(&error)) { std::fprintf(stderr, "adapter %s: %s\n", name, error.c_str()); return 1; }

    // Frozen nonzero context.
    AdapterObsContext ctx;
    ctx.ang_vel = Eigen::Vector3f(0.12f, -0.34f, 0.56f);
    Eigen::Vector3f g(0.2f, -0.3f, 0.0f);
    g.z() = -std::sqrt(std::max(0.0f, 1.0f - g.x() * g.x() - g.y() * g.y()));
    ctx.projected_gravity = g.normalized();
    ctx.joint_pos.resize(N); ctx.joint_vel.resize(N); ctx.prev_action.resize(N);
    Eigen::VectorXf ref_pos(N), ref_vel(N);
    for (int i = 0; i < N; ++i) {
      ctx.joint_pos(i) = FrozenJointPos(i);
      ctx.joint_vel(i) = FrozenJointVel(i);
      ctx.prev_action(i) = FrozenPrevAction(i);
      ref_pos(i) = FrozenRefPos(i);
      ref_vel(i) = FrozenRefVel(i);
    }

    if (std::string(name) == "pelvis164") {
      // === Pelvis anchor: compute measured anchor from raw sensor inputs ===
      // Raw pelvis IMU with nonzero roll (~0.15 rad), pitch (~-0.25 rad), yaw (~0.35 rad).
      const Eigen::Quaternionf raw_pelvis_imu =
          Eigen::Quaternionf(0.85f, 0.15f, -0.25f, 0.35f).normalized();
      const Eigen::Vector3f waist_ypr(0.12f, -0.08f, 0.05f);

      // Reference anchor quaternions for pelvis and torso: distinct values.
      const Eigen::Quaternionf ref_pelvis_anchor =
          Eigen::Quaternionf(0.80f, 0.30f, -0.20f, 0.40f).normalized();

      // Use the adapter's selected anchor type for positive cases.
      // The adapter was initialized from pelvis164 metadata.
      const TrackingAnchor anchor_type = adapter.selected_anchor();
      // Sanity: the fixture metadata says "pelvis" — if not, fail loudly.
      if (anchor_type != TrackingAnchor::PELVIS) {
        std::fprintf(stderr, "expected PELVIS anchor for pelvis164, got %s\n",
                    TrackingAnchorName(anchor_type));
        return 1;
      }

      // --- Entry (fresh engagement) ---
      Eigen::Quaternionf robot_anchor;
      if (!ComputeMeasuredAnchorOrientation(anchor_type, raw_pelvis_imu, waist_ypr,
                                            &robot_anchor, &error)) {
        std::fprintf(stderr, "ComputeMeasuredAnchorOrientation pelvis: %s\n", error.c_str());
        return 1;
      }
      if (EmitObservationAndAction(out, "pelvis164", &adapter, &ctx, ref_pos, ref_vel,
                                    robot_anchor, ref_pelvis_anchor, *loaded.session, &error)) return 1;

      // --- Live waist motion: change waist without re-tracking ---
      // Preserves entry yaw alignment (no BeginTracking).
      int waist_yaw_idx = 12, waist_pitch_idx = 13, waist_roll_idx = 14;
      {
        const auto &jnames = adapter.metadata().joint_names;
        for (int i = 0; i < int(jnames.size()); ++i) {
          if (jnames[i] == "waist_yaw_joint") waist_yaw_idx = i;
          if (jnames[i] == "waist_pitch_joint") waist_pitch_idx = i;
          if (jnames[i] == "waist_roll_joint") waist_roll_idx = i;
        }
      }
      ctx.joint_pos(waist_yaw_idx) = FrozenJointPos(waist_yaw_idx) + 0.05f;
      ctx.joint_pos(waist_pitch_idx) = FrozenJointPos(waist_pitch_idx) - 0.03f;
      ctx.joint_pos(waist_roll_idx) = FrozenJointPos(waist_roll_idx) + 0.02f;
      ctx.robot_anchor_quat_w = robot_anchor;
      {
        Eigen::VectorXf obs_waist;
        if (!adapter.BuildObservation(ctx, &obs_waist, &error)) return 1;
        if (EmitObservationActionOnly(out, "pelvis164_waist_change", obs_waist, *loaded.session)) return 1;
      }
      ctx.joint_pos(waist_yaw_idx) = FrozenJointPos(waist_yaw_idx);
      ctx.joint_pos(waist_pitch_idx) = FrozenJointPos(waist_pitch_idx);
      ctx.joint_pos(waist_roll_idx) = FrozenJointPos(waist_roll_idx);

      // --- Live reference change via UpdateReference (preserves entry yaw) ---
      {
        Eigen::MatrixXf new_body_quat_w(8, 4);
        for (int r = 0; r < 8; ++r)
          new_body_quat_w.row(r) = Eigen::Vector4f(1.0f, 0.0f, 0.0f, 0.0f);
        new_body_quat_w.row(0) = Eigen::Vector4f(0.92f, 0.15f, 0.30f, 0.25f).normalized();
        Eigen::VectorXf dummy_joint_pos(N), dummy_joint_vel(N);
        for (int i = 0; i < N; ++i) {
          dummy_joint_pos(i) = FrozenRefPos(i) * 0.8f;
          dummy_joint_vel(i) = FrozenRefVel(i) * 1.2f;
        }
        if (!adapter.UpdateReference(dummy_joint_pos, dummy_joint_vel, new_body_quat_w, 1.0)) return 1;
        Eigen::VectorXf obs_update;
        adapter.BuildObservation(ctx, &obs_update, &error);
        if (EmitObservationActionOnly(out, "pelvis164_update", obs_update, *loaded.session)) return 1;
      }

      // --- Re-entry with different robot heading (changed yaw) ---
      {
        const Eigen::Quaternionf rotated_pelvis =
            Eigen::Quaternionf(0.70f, 0.25f, 0.10f, 0.60f).normalized();
        Eigen::Quaternionf reentry_anchor;
        ComputeMeasuredAnchorOrientation(anchor_type, rotated_pelvis, waist_ypr, &reentry_anchor, &error);
        if (EmitObservationAndAction(out, "pelvis164_reentry", &adapter, &ctx, ref_pos, ref_vel,
                                      reentry_anchor, ref_pelvis_anchor, *loaded.session, &error)) return 1;
      }

      // --- Wrong-torso wiring: feed TORSO anchor instead of PELVIS ---
      // Re-seed BeginTracking first (the adapter state was modified by UpdateReference).
      Eigen::Quaternionf robot_torso;
      if (!ComputeMeasuredAnchorOrientation(TrackingAnchor::TORSO, raw_pelvis_imu, waist_ypr,
                                            &robot_torso, &error)) {
        std::fprintf(stderr, "ComputeMeasuredAnchorOrientation torso: %s\n", error.c_str());
        return 1;
      }
      if (EmitObservationAndAction(out, "pelvis164_wrong_torso", &adapter, &ctx, ref_pos, ref_vel,
                                    robot_torso, ref_pelvis_anchor, *loaded.session, &error)) return 1;
    } else {
      // Existing contracts: use precomputed robot anchor directly.
      Eigen::Quaternionf robot_anchor(0.9239f, 0.0f, 0.0f, 0.3827f);
      Eigen::Quaternionf ref_anchor(0.8536f, 0.1464f, 0.3536f, 0.3536f);
      robot_anchor.normalize();
      ref_anchor.normalize();
      ctx.robot_anchor_quat_w = robot_anchor;
      adapter.BeginTracking(robot_anchor, ref_pos, ref_vel, ref_anchor, 0.0, 1.0);

      Eigen::VectorXf obs;
      if (!adapter.BuildObservation(ctx, &obs, &error)) {
        std::fprintf(stderr, "build %s: %s\n", name, error.c_str());
        return 1;
      }

      auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      std::vector<float> obs_data(obs.data(), obs.data() + obs.size());
      int64_t obs_shape[] = {1, static_cast<int64_t>(obs.size())};
      float ts = 0.0f;
      int64_t ts_shape[] = {1, 1};
      std::vector<Ort::Value> inputs;
      inputs.push_back(Ort::Value::CreateTensor<float>(memory, obs_data.data(), obs_data.size(), obs_shape, 2));
      inputs.push_back(Ort::Value::CreateTensor<float>(memory, &ts, 1, ts_shape, 2));
      const char *in_names[] = {"obs", "time_step"};
      const char *out_names[] = {"actions", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"};
      auto results = loaded.session->Run(Ort::RunOptions{nullptr}, in_names, inputs.data(), 2, out_names, 7);
      std::string guard_error;
      if (!ValidateActualFloatTensor(results[0], {1, N}, "parity actions", &guard_error)) {
        std::fprintf(stderr, "actor %s guard: %s\n", name, guard_error.c_str());
        return 1;
      }
      const float *action = results[0].GetTensorData<float>();

      out << name << " obs " << obs.size();
      for (int i = 0; i < obs.size(); ++i) out << " " << obs(i);
      out << "\n";
      out << name << " action " << N;
      for (int i = 0; i < N; ++i) out << " " << action[i];
      out << "\n";
    }
  }

  // --- Real policy path: x2_qianghuo_dr.onnx (torso_link anchor, legacy pelvis-IMU) ---
  const fs::path config_path = fs::canonical(argv[1]);
  const fs::path real_policy_path = config_path.parent_path().parent_path() / "rl_model" / "x2_qianghuo_dr.onnx";
  if (fs::exists(real_policy_path)) {
    ResolvedPolicySpec real_spec;
    real_spec.name = "x2_qianghuo_dr";
    real_spec.model_path = real_policy_path.string();
    real_spec.family = PolicyFamily::TRACKING;
    real_spec.mode = ResolvedPolicyMode::NAMED;
    real_spec.effective_gain_multiplier = 1.0;
    LoadedPolicy real_loaded;
    std::string real_error;
    if (!LoadResolvedPolicy(real_spec, config.config, env, &real_loaded, &real_error)) {
      std::fprintf(stderr, "load real x2_qianghuo_dr failed: %s\n", real_error.c_str());
      return 1;
    }
    TrackingAdapter real_adapter;
    real_adapter.Init(real_loaded.metadata, "obs", "actions",
                      real_loaded.anchor_body_name, real_loaded.body_names);
    if (!real_adapter.Validate(&real_error)) {
      std::fprintf(stderr, "real adapter validate: %s\n", real_error.c_str());
      return 1;
    }

    AdapterObsContext real_ctx;
    real_ctx.ang_vel = Eigen::Vector3f(0.12f, -0.34f, 0.56f);
    Eigen::Vector3f rg(0.2f, -0.3f, 0.0f);
    rg.z() = -std::sqrt(std::max(0.0f, 1.0f - rg.x() * rg.x() - rg.y() * rg.y()));
    real_ctx.projected_gravity = rg.normalized();
    real_ctx.joint_pos.resize(N); real_ctx.joint_vel.resize(N); real_ctx.prev_action.resize(N);
    for (int i = 0; i < N; ++i) {
      real_ctx.joint_pos(i) = FrozenJointPos(i);
      real_ctx.joint_vel(i) = FrozenJointVel(i);
      real_ctx.prev_action(i) = FrozenPrevAction(i);
    }

    Eigen::Quaternionf raw_pelvis_imu(0.85f, 0.15f, -0.25f, 0.35f);
    raw_pelvis_imu.normalize();
    Eigen::Vector3f waist_ypr(0.12f, -0.08f, 0.05f);
    Eigen::Quaternionf robot_anchor;
    if (!ComputeMeasuredAnchorOrientation(TrackingAnchor::TORSO, raw_pelvis_imu, waist_ypr,
                                          &robot_anchor, &real_error)) {
      std::fprintf(stderr, "real ComputeMeasuredAnchorOrientation: %s\n", real_error.c_str());
      return 1;
    }

    const int obs_width = real_loaded.observation_plan.total_width();
    std::vector<float> zero_obs(obs_width, 0.0f);
    const int num_bodies = static_cast<int>(real_loaded.body_names.size());
    const int anchor_idx = real_loaded.anchor_body_index;
    auto io_memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    for (const double ts : {0.0, 10.0, 50.0}) {
      int64_t obs_shape[] = {1, obs_width};
      int64_t ts_shape[] = {1, 1};
      float ts_f = static_cast<float>(ts);
      std::vector<Ort::Value> ref_inputs;
      ref_inputs.push_back(Ort::Value::CreateTensor<float>(
          io_memory, zero_obs.data(), zero_obs.size(), obs_shape, 2));
      ref_inputs.push_back(Ort::Value::CreateTensor<float>(
          io_memory, &ts_f, 1, ts_shape, 2));
      const char *in_names[] = {"obs", "time_step"};
      const char *ref_out_names[] = {"actions", "joint_pos", "joint_vel",
          "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"};
      auto ref_results = real_loaded.session->Run(
          Ort::RunOptions{nullptr}, in_names, ref_inputs.data(), 2,
          ref_out_names, 7);

      std::string guard_error;
      if (!ValidateActualFloatTensor(ref_results[1], {1, N}, "real ref_pos", &guard_error) ||
          !ValidateActualFloatTensor(ref_results[2], {1, N}, "real ref_vel", &guard_error) ||
          !ValidateActualFloatTensor(ref_results[4], {1, num_bodies, 4}, "real body_quat_w", &guard_error)) {
        std::fprintf(stderr, "real frame %.0f shape mismatch\n", ts);
        return 1;
      }

      const float *ref_pos_data = ref_results[1].GetTensorData<float>();
      const float *ref_vel_data = ref_results[2].GetTensorData<float>();
      const float *body_quat_data = ref_results[4].GetTensorData<float>();

      Eigen::VectorXf frame_ref_pos(N), frame_ref_vel(N);
      for (int i = 0; i < N; ++i) {
        frame_ref_pos(i) = ref_pos_data[i];
        frame_ref_vel(i) = ref_vel_data[i];
      }

      Eigen::Quaternionf frame_ref_anchor(
          body_quat_data[anchor_idx * 4 + 0],
          body_quat_data[anchor_idx * 4 + 1],
          body_quat_data[anchor_idx * 4 + 2],
          body_quat_data[anchor_idx * 4 + 3]);

      real_ctx.robot_anchor_quat_w = robot_anchor;
      if (!real_adapter.BeginTracking(
              robot_anchor, frame_ref_pos, frame_ref_vel,
              frame_ref_anchor, ts, 1.0)) {
        std::fprintf(stderr, "real frame %.0f BeginTracking: %s\n",
                    ts, real_adapter.begin_tracking_error().c_str());
        return 1;
      }

      Eigen::VectorXf frame_obs;
      if (!real_adapter.BuildObservation(real_ctx, &frame_obs, &real_error)) {
        std::fprintf(stderr, "real frame %.0f build: %s\n", ts, real_error.c_str());
        return 1;
      }
      if (!frame_obs.allFinite()) {
        std::fprintf(stderr, "real frame %.0f obs non-finite\n", ts);
        return 1;
      }

      std::vector<float> obs_data(frame_obs.data(), frame_obs.data() + frame_obs.size());
      std::vector<Ort::Value> act_inputs;
      act_inputs.push_back(Ort::Value::CreateTensor<float>(
          io_memory, obs_data.data(), obs_data.size(), obs_shape, 2));
      act_inputs.push_back(Ort::Value::CreateTensor<float>(
          io_memory, &ts_f, 1, ts_shape, 2));
      auto act_results = real_loaded.session->Run(
          Ort::RunOptions{nullptr}, in_names, act_inputs.data(), 2,
          ref_out_names, 7);
      if (!ValidateActualFloatTensor(act_results[0], {1, N}, "real frame action", &guard_error)) {
        std::fprintf(stderr, "real frame %.0f action: %s\n", ts, guard_error.c_str());
        return 1;
      }
      // Copy action while Ort::Value is alive.
      ScopedAction sa = CopyAction(act_results[0]);
      if (!sa.valid) {
        std::fprintf(stderr, "real frame %.0f invalid action\n", ts);
        return 1;
      }

      char name_buf[64];
      std::snprintf(name_buf, sizeof(name_buf), "torso164_real_f%.0f", ts);
      out << name_buf << " obs " << frame_obs.size();
      for (int i = 0; i < frame_obs.size(); ++i) out << " " << frame_obs(i);
      out << "\n";
      out << name_buf << " action " << N;
      for (int i = 0; i < N; ++i) out << " " << sa.data[i];
      out << "\n";
      std::printf("parity harness: real torso frame %.0f (obs=%d, actions=%d, all finite)\n",
                  ts, static_cast<int>(frame_obs.size()), N);
    }
  } else {
    std::fprintf(stderr, "required real-policy model is missing: %s\n", real_policy_path.c_str());
    return 1;
  }

  std::printf("parity harness: wrote observations/actions for %zu contracts (pelvis sub-scenarios incl.)\n", sizeof(contracts)/sizeof(contracts[0]));
  return 0;
}