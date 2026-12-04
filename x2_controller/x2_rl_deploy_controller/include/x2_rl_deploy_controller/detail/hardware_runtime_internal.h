#pragma once

// Single owner for the file-local helpers of the HardwareRuntime partial-class split (plan R4).
//
// These names used to sit in the anonymous namespace of src/hardware_runtime.cc.  The class is
// now defined by several translation units, so each helper is defined here exactly once: the
// functions are inline, the constants are inline constexpr, and the two file-local helper classes
// define their members in the class body (implicitly inline).  Every hardware_*.cc file includes
// this header, so each name has one definition and the link stays single.
//
// The bodies are the ones hardware_runtime.cc had; this header only moved them.

#include "x2_rl_deploy_controller/joint_command_pipeline.h"
#include "x2_rl_deploy_controller/ort_value_guard.h"
#include "x2_rl_deploy_controller/policy_adapter.h"
#include "x2_rl_deploy_controller/policy_engine.h"
#include "x2_rl_deploy_controller/policy_observation_adapter.h"
#include "x2_rl_deploy_controller/receive_diagnostics.h"
#include "x2_rl_deploy_controller/vae_tracking_adapter.h"

#include <onnxruntime_cxx_api.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unistd.h>
#include <vector>

namespace x2::detail
{
// The receive diagnostics live in their own namespace; this header names their stamp state.
using x2_rl_deploy_controller::SourceStampState;

inline constexpr int kMetadataJointCount = 31;

// One receive-diagnostics line per second.  Bounded by construction: a 1 Hz timer, never a
// per-message or per-callback log.
inline constexpr long long kReceiveDiagPeriodUs = 1000000;

/// Printable name of a header-stamp state for the receive-diagnostics line.
inline const char *SourceStampStateName(SourceStampState state)
{
  switch (state) {
    case SourceStampState::kNoSample: return "no-sample";
    case SourceStampState::kMissing:  return "missing";
    case SourceStampState::kOk:       return "ok";
    case SourceStampState::kFuture:   return "future";
    case SourceStampState::kUnknown:  return "unknown";
  }
  return "invalid";
}

/// Unit gravity projected into a frame given the body->world quaternion. The torso IMU
/// reports base_link orientation; the policy was trained with projected gravity from the
/// same convention (validated on hardware to 0.05 deg mean against the accelerometer).
inline Eigen::Vector3f ProjectedGravity(double qw, double qx, double qy, double qz)
{
  // Rotate world -Z into the body frame: R^T * (0, 0, -1) with R = quat(q).
  const Eigen::Quaternionf q(static_cast<float>(qw), static_cast<float>(qx), static_cast<float>(qy),
                             static_cast<float>(qz));
  if (!q.matrix().allFinite() || std::abs(q.norm() - 1.0F) > 0.05F) return Eigen::Vector3f::Zero();
  const Eigen::Vector3f g = q.conjugate() * Eigen::Vector3f(0.0F, 0.0F, -1.0F);
  return g;
}

/// Pelvis tilt in degrees: angle between the body z-axis and world z (rotation-
/// invariant around vertical, so any yaw of the robot reads the same). Feeds the
/// fall watchdog; zero on an invalid quaternion (MarkTilt is skipped instead).
inline double TiltFromQuat(double qw, double qx, double qy, double qz)
{
  const Eigen::Quaternionf q(static_cast<float>(qw), static_cast<float>(qx), static_cast<float>(qy),
                             static_cast<float>(qz));
  if (!q.matrix().allFinite() || std::abs(q.norm() - 1.0F) > 0.05F) return -1.0;
  // Body z-axis in world frame: R * ẑ. Tilt = acos(clamp(R₃₃, -1, 1)).
  const float r33 = q.toRotationMatrix()(2, 2);
  return std::acos(std::clamp(r33, -1.0F, 1.0F)) * (180.0 / 3.14159265358979323846);
}

/// True when a tensor is float32, bounded in shape, and free of non-finite values. Used by
/// the VAE lane, which reads two graphs whose outputs are mapped straight into Eigen vectors.
inline bool TensorFiniteAndFloat(const Ort::Value &value)
{
  if (!value.IsTensor()) return false;
  const auto info = value.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return false;
  size_t count = 1;
  for (int64_t dim : info.GetShape()) {
    if (dim < 0 || static_cast<uint64_t>(dim) > 1000000ULL) return false;
    count *= static_cast<size_t>(dim);
  }
  const float *data = value.GetTensorData<float>();
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(data[i])) return false;
  }
  return true;
}

inline long long SteadyUs()
{
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/// Bounded retry interval of the hardware-state actions (the standing handover and the
/// preparation cancel).  An attempt is due at most this often, so a stuck action stays visible and
/// is re-tried within a small fraction of the 100 ms action watchdog.
inline constexpr long long kHardwareStateLossRetryUs = 20000;

/// Default planner-worker executable: the sibling binary of THIS controller, resolved from the
/// running image rather than the launch directory.  The D5 lane refuses to start without an
/// executable, and an explicit worker_executable in the D5 lane block (sim.diffusion or
/// hardware.diffusion) overrides this default.
inline std::string DefaultPlannerWorkerExecutable()
{
  char buffer[4096];
  const ssize_t length = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (length <= 0) return "x2_diffusion_planner_worker";
  const std::string self(buffer, static_cast<size_t>(length));
  const auto slash = self.find_last_of('/');
  if (slash == std::string::npos) return "x2_diffusion_planner_worker";
  return self.substr(0, slash + 1) + "x2_diffusion_planner_worker";
}

/// Default private worker channel: a per-process unix-socket path, so two controller runs on
/// one host can never share a channel.  The path stays under /tmp (short enough for sun_path).
inline std::string DefaultPlannerChannelPath()
{
  return "/tmp/x2_d5_worker_" + std::to_string(static_cast<long long>(::getpid())) + ".sock";
}

/// The pre-RL JOINT_DEFAULT preparation must hold the bundle's nominal pose: a bundle whose
/// nominal pose differs would start the policy from a pose it was never trained on.  Shared by
/// the VAE and D5 lanes so there is one spelling of this comparison.
inline bool JointDefaultPoseMatches(const PolicyMetadata &standing_metadata,
                                    const JointCommandPipeline::Params &standing_params,
                                    const VaeDeploymentContract &contract, const char *label,
                                    std::string *error)
{
  const std::vector<std::string> &bundle_joints = contract.joint_names;
  const std::vector<float> &bundle_defaults = contract.default_joint_position;
  if (bundle_joints.size() != standing_metadata.joint_names.size() ||
      bundle_defaults.size() != bundle_joints.size()) {
    if (error) *error = std::string(label) + " joint order/pose width does not match the standing policy metadata";
    return false;
  }
  // The pose the pre-RL JOINT_DEFAULT preparation actually holds: the measured native
  // JOINT_DEFAULT pose when the config selects it, otherwise the standing policy's exported
  // default pose. Either way it is indexed by the standing policy's joint order.
  const bool native_pose =
      standing_params.jd_pose.size() == static_cast<Eigen::Index>(standing_metadata.joint_names.size());
  for (size_t i = 0; i < bundle_joints.size(); ++i) {
    const auto it = std::find(standing_metadata.joint_names.begin(), standing_metadata.joint_names.end(),
                              bundle_joints[i]);
    if (it == standing_metadata.joint_names.end()) {
      if (error) *error = std::string(label) + " joint '" + bundle_joints[i] + "' is not in the standing policy's joint order";
      return false;
    }
    const size_t index = static_cast<size_t>(it - standing_metadata.joint_names.begin());
    const double prepared = native_pose ? standing_params.jd_pose[static_cast<Eigen::Index>(index)]
                                        : standing_metadata.default_joint_pos[index];
    const double bundle = static_cast<double>(bundle_defaults[i]);
    // The standing export rounds its metadata pose to three decimals, so a tighter tolerance
    // would reject the matching pair of real artifacts.
    if (!std::isfinite(prepared) || !std::isfinite(bundle) || std::abs(prepared - bundle) > 1e-3) {
      if (error) {
        *error = std::string(label) + " bundle nominal pose differs from the JOINT_DEFAULT preparation at '" +
                 bundle_joints[i] + "' (prepared " + std::to_string(prepared) + ", bundle " +
                 std::to_string(bundle) + "); the bundle cannot be engaged from this preparation";
      }
      return false;
    }
  }
  if (error) error->clear();
  return true;
}

class RuntimeObservationAdapter final : public PolicyObservationAdapter
{
 public:
  explicit RuntimeObservationAdapter(std::string name) : name_(std::move(name)) {}

  const std::string& name() const override { return name_; }

  bool BuildObservation(const ObservationAdapterInput& input, MonotonicTimeUs captured_us,
                        Generation generation, Observation* observation,
                        std::string* error) const override
  {
    if (observation == nullptr) {
      if (error != nullptr) *error = "runtime observation output is null";
      return false;
    }
    observation->tag.adaptor = name_;
    observation->tag.captured_us = captured_us;
    observation->tag.generation = generation;
    observation->joints = input.joints;
    observation->imus = input.imus;
    observation->values = input.values;
    if (error != nullptr) error->clear();
    return true;
  }

 private:
  std::string name_;
};

class VaeOrtPolicyEngine final : public PolicyEngine
{
 public:
  VaeOrtPolicyEngine(Ort::Session* encoder, Ort::Session* decoder,
                     VaeDeploymentContract contract)
  : encoder_(encoder), decoder_(decoder), contract_(std::move(contract))
  {
  }

  bool Prepare(std::string* error) override
  {
    if (encoder_ == nullptr || decoder_ == nullptr) {
      if (error != nullptr) *error = "VAE ONNX sessions are null";
      return false;
    }
    if (error != nullptr) error->clear();
    return true;
  }

  bool Run(const EngineInput& input, EngineOutput* output, std::string* error) override
  {
    if (output == nullptr || encoder_ == nullptr || decoder_ == nullptr) {
      if (error != nullptr) *error = "VAE engine input or sessions are invalid";
      return false;
    }
    const std::size_t reference_width = static_cast<std::size_t>(contract_.reference_dim);
    const std::size_t conditioning_width = static_cast<std::size_t>(contract_.conditioning_dim);
    const std::size_t latent_width = static_cast<std::size_t>(contract_.latent_dim);
    const std::size_t action_width = static_cast<std::size_t>(contract_.action_dim);
    if (input.reference.size() != reference_width || input.conditioning.size() != conditioning_width) {
      if (error != nullptr) *error = "VAE engine input widths do not match the bundle contract";
      return false;
    }
    try {
      const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      const std::vector<int64_t> reference_shape{1, static_cast<int64_t>(reference_width)};
      Ort::Value reference = Ort::Value::CreateTensor<float>(
          memory, const_cast<float*>(input.reference.data()), input.reference.size(),
          reference_shape.data(), reference_shape.size());
      const char* encoder_inputs[] = {"reference"};
      const char* encoder_outputs[] = {"latent"};
      auto latent_values = encoder_->Run(Ort::RunOptions{nullptr}, encoder_inputs, &reference, 1,
                                         encoder_outputs, 1);
      std::string tensor_error;
      if (latent_values.size() != 1 ||
          !ValidateActualFloatTensor(latent_values[0], {1, static_cast<int64_t>(latent_width)},
                                     "VAE latent", &tensor_error) ||
          !TensorFiniteAndFloat(latent_values[0])) {
        if (error != nullptr) *error = tensor_error.empty() ? "VAE encoder returned an invalid latent" : tensor_error;
        return false;
      }
      const float* latent_data = latent_values[0].GetTensorData<float>();
      std::vector<float> latent(latent_data, latent_data + latent_width);
      const std::vector<int64_t> conditioning_shape{1, static_cast<int64_t>(conditioning_width)};
      const std::vector<int64_t> latent_shape{1, static_cast<int64_t>(latent_width)};
      std::array<Ort::Value, 2> decoder_inputs = {
          Ort::Value::CreateTensor<float>(memory, const_cast<float*>(input.conditioning.data()),
                                          input.conditioning.size(), conditioning_shape.data(),
                                          conditioning_shape.size()),
          Ort::Value::CreateTensor<float>(memory, latent.data(), latent.size(), latent_shape.data(),
                                          latent_shape.size())};
      const char* decoder_names[] = {"conditioning", "latent"};
      const char* action_names[] = {"actions"};
      auto action_values = decoder_->Run(Ort::RunOptions{nullptr}, decoder_names, decoder_inputs.data(),
                                         decoder_inputs.size(), action_names, 1);
      if (action_values.size() != 1 ||
          !ValidateActualFloatTensor(action_values[0], {1, static_cast<int64_t>(action_width)},
                                     "VAE actions", &tensor_error) ||
          !TensorFiniteAndFloat(action_values[0])) {
        if (error != nullptr) *error = tensor_error.empty() ? "VAE decoder returned an invalid action" : tensor_error;
        return false;
      }
      const float* action_data = action_values[0].GetTensorData<float>();
      output->action.assign(action_data, action_data + action_width);
      output->step_token = input.step_token;
      if (error != nullptr) error->clear();
      return true;
    } catch (const Ort::Exception& exception) {
      if (error != nullptr) *error = std::string("VAE ONNX inference failed: ") + exception.what();
      return false;
    } catch (const std::exception& exception) {
      if (error != nullptr) *error = std::string("VAE engine failed: ") + exception.what();
      return false;
    }
  }

 private:
  Ort::Session* encoder_{nullptr};
  Ort::Session* decoder_{nullptr};
  VaeDeploymentContract contract_;
};

inline std::vector<double> EncodeSensorSnapshot(const VaeSensorSnapshot& sensor)
{
  std::vector<double> values;
  values.reserve(17 + static_cast<std::size_t>(sensor.joint_position.size()) * 2U);
  for (int i = 0; i < 3; ++i) values.push_back(sensor.projected_gravity(i));
  for (int i = 0; i < 3; ++i) values.push_back(sensor.gyro(i));
  for (Eigen::Index i = 0; i < sensor.joint_position.size(); ++i) values.push_back(sensor.joint_position(i));
  for (Eigen::Index i = 0; i < sensor.joint_velocity.size(); ++i) values.push_back(sensor.joint_velocity(i));
  values.push_back(sensor.pelvis_quat_w.w());
  values.push_back(sensor.pelvis_quat_w.x());
  values.push_back(sensor.pelvis_quat_w.y());
  values.push_back(sensor.pelvis_quat_w.z());
  values.push_back(sensor.torso_quat_w.w());
  values.push_back(sensor.torso_quat_w.x());
  values.push_back(sensor.torso_quat_w.y());
  values.push_back(sensor.torso_quat_w.z());
  for (int i = 0; i < 3; ++i) values.push_back(sensor.waist_ypr(i));
  return values;
}

inline bool DecodeSensorSnapshot(const std::vector<double>& values, std::size_t joint_count,
                                 VaeSensorSnapshot* sensor, std::string* error)
{
  const std::size_t expected = 17U + joint_count * 2U;
  if (sensor == nullptr || values.size() != expected) {
    if (error != nullptr) *error = "manager sensor payload width does not match the runner contract";
    return false;
  }
  for (double value : values) {
    if (!std::isfinite(value)) {
      if (error != nullptr) *error = "manager sensor payload contains a non-finite value";
      return false;
    }
  }
  std::size_t index = 0;
  sensor->projected_gravity = Eigen::Vector3f::Zero();
  sensor->gyro = Eigen::Vector3f::Zero();
  sensor->joint_position = Eigen::VectorXf::Zero(static_cast<Eigen::Index>(joint_count));
  sensor->joint_velocity = Eigen::VectorXf::Zero(static_cast<Eigen::Index>(joint_count));
  sensor->waist_ypr = Eigen::Vector3f::Zero();
  for (int i = 0; i < 3; ++i) sensor->projected_gravity(i) = static_cast<float>(values[index++]);
  for (int i = 0; i < 3; ++i) sensor->gyro(i) = static_cast<float>(values[index++]);
  for (std::size_t i = 0; i < joint_count; ++i) sensor->joint_position(static_cast<Eigen::Index>(i)) = static_cast<float>(values[index++]);
  for (std::size_t i = 0; i < joint_count; ++i) sensor->joint_velocity(static_cast<Eigen::Index>(i)) = static_cast<float>(values[index++]);
  sensor->pelvis_quat_w = Eigen::Quaternionf(static_cast<float>(values[index]), static_cast<float>(values[index + 1]),
                                               static_cast<float>(values[index + 2]), static_cast<float>(values[index + 3]));
  index += 4;
  sensor->torso_quat_w = Eigen::Quaternionf(static_cast<float>(values[index]), static_cast<float>(values[index + 1]),
                                             static_cast<float>(values[index + 2]), static_cast<float>(values[index + 3]));
  index += 4;
  for (int i = 0; i < 3; ++i) sensor->waist_ypr(i) = static_cast<float>(values[index++]);
  if (error != nullptr) error->clear();
  return true;
}

}  // namespace x2::detail
