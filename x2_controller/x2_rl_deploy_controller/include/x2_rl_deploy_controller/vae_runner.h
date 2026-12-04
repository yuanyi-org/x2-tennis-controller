#pragma once

// ROS-free VAE reference-family runner.  The runner owns its motion reference and
// previous-action history; only the one-time engine preparation keeps a runner-owned thread, and
// the injected engine runs once per Produce() on the calling manager thread.  This file has no
// ONNX Runtime dependency.

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "x2_rl_deploy_controller/source_runners.h"
#include "x2_rl_deploy_controller/vae_tracking_adapter.h"

/// Convert one tagged generic observation into the VAE lane's coherent sensor snapshot.  The
/// runtime integration supplies the builder from its sensor adaptor; tests provide a scripted
/// builder.  The runner never reads a second sensor source on its own.
using VaeSensorBuilder = std::function<bool(const Observation&, VaeSensorSnapshot*, std::string*)>;

struct VaeRunnerOptions
{
  SourceRunnerOptions source;
  VaeDeploymentContract contract;
  Eigen::Quaternionf robot_anchor{Eigen::Quaternionf::Identity()};
  VaeSensorBuilder sensor_builder;
};

/// VAE_TRACKING runner.  `Produce()` builds one request from the current reference frame and
/// runs the injected engine once on the calling manager thread, returning that action.  A
/// reference frame advances only after the manager accepts the candidate.
class VaeRunner final : public SourceRunnerBase
{
 public:
  VaeRunner(VaeRunnerOptions options, std::unique_ptr<MotionReference> motion,
            std::unique_ptr<VaeTrackingAdapter> adapter, std::unique_ptr<PolicyEngine> engine);

  bool Warm(std::string* error) override;
  bool IsFaulted(std::string* why) const override;
  ProduceResult Produce(const Observation& observation, Tick tick) override;
  bool Acknowledge(const CommandTag& tag, bool accepted, std::string* error) override;
  void EndOwnership(StandbyReason reason) override;
  void SetGeneration(Generation generation) override;

  /// Set the measured anchor used by the next fresh Warm() episode.
  void SetRobotAnchor(const Eigen::Quaternionf& robot_anchor);
  void SetReferenceHeld(bool held);

  /// Rebind the selected motion member before a fresh manager generation.  The runner must be
  /// in standby; this changes only the reference payload, not the shared action contract.
  bool RebindMotion(const MotionReference& motion, std::string* error);

  const MotionReference* motion() const { return motion_.get(); }
  std::uint64_t next_step_token() const;

 private:
  VaeRunner(VaeRunnerOptions options, std::unique_ptr<MotionReference> motion,
            std::shared_ptr<VaeTrackingAdapter> adapter, std::unique_ptr<PolicyEngine> engine);

  bool BeginReference(std::string* error);
  void ResetReferenceAndHistory();

  VaeRunnerOptions options_;
  std::shared_ptr<VaeTrackingAdapter> vae_adapter_;
  std::unique_ptr<MotionReference> motion_;
  mutable std::mutex vae_mutex_;
  std::uint64_t next_step_token_{0};
  bool reference_held_{false};
  std::string construction_error_;
};
