#pragma once

// JOINT_POSE_TRACKING runner and its denoiser thread.
//
// The family has one policy graph, the reference-free tracker (a 226-wide observation -> 31
// actions).  The reference it follows comes from one of two sources with the same interface: a
// recorded clip (the control arm) or a generated window (the lane).  The runner owns the source,
// the adapter, the engine and the optional generator; SourceRunnerBase owns the manager lifecycle,
// the preparation thread and the command pipeline.
//
// The generator never runs on the manager thread.  `Produce` submits at most one latest-wins
// request per regeneration period and returns immediately; the thread denoises, installs and
// reports.  A failed regeneration leaves the previous reference serving until the bounded
// exhaustion fallback asks the manager to keep its predecessor.

#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>

#include "x2_rl_deploy_controller/diffusion_flow_grid.h"
#include "x2_rl_deploy_controller/joint_pose_adapter.h"
#include "x2_rl_deploy_controller/joint_pose_reference.h"
#include "x2_rl_deploy_controller/joint_pose_sampler.h"
#include "x2_rl_deploy_controller/source_runners.h"

/// The frozen values of one joint-pose bundle that the runner needs per engagement.  The adoption
/// reads them from the verified descriptor; the runner never invents a default.
struct JointPoseRunnerOptions
{
  int period_ticks{0};                 ///< regeneration period in control ticks (1..22)
  int exhaustion_fallback_ticks{0};    ///< ticks the tail may be clamped before NoCandidate
};

/// One generated-window configuration, copied from the verified bundle contract.
struct JointPoseGeneratorConfig
{
  x2::d5::FlowGrid grid{};
  x2::joint_pose::JointPoseStats stats{};
  std::vector<std::string> joint_names;
  x2::joint_pose::WaistIndices waist{};
  double yaw_jump_warn_deg{0.0};
};

/// The denoiser thread.  One slot, latest request wins; the thread is the only writer of the
/// generated reference table after the preparation install.
class JointPoseGenerator
{
 public:
  JointPoseGenerator(std::unique_ptr<x2::joint_pose::JointPoseDenoiserModel> denoiser,
                     JointPoseGeneratorConfig config,
                     x2::joint_pose::GeneratedReference *reference);
  ~JointPoseGenerator();
  JointPoseGenerator(const JointPoseGenerator &) = delete;
  JointPoseGenerator &operator=(const JointPoseGenerator &) = delete;

  /// Run one denoise and install the result on the CALLING thread.  Used once by PrepareLane, on
  /// the runner's preparation thread, so the first reference exists before ownership.
  bool RunOnce(const x2::joint_pose::JointPoseWindow &clean_history,
               const Eigen::Quaternionf &centre_heading, long long generation_index,
               float *yaw_delta_rad, std::string *error);

  /// Submit one request.  A pending request is replaced, never queued.
  void Request(const x2::joint_pose::JointPoseWindow &clean_history,
               const Eigen::Quaternionf &centre_heading, long long generation_index);

  /// Drop a pending request and wait for an in-flight install to finish, so a cancelled episode
  /// cannot install after the next engagement has begun.
  void Cancel();

  /// Stop and join the thread.  Idempotent.
  void Stop();

  /// Highest absolute index this generator has installed, or 0 before the first install.
  long long last_installed_index() const;

  /// The reason the last run failed, or an empty string after a success.
  std::string last_error() const;

 private:
  struct RequestSlot
  {
    x2::joint_pose::JointPoseWindow clean_history{};
    Eigen::Quaternionf centre_heading{Eigen::Quaternionf::Identity()};
    long long generation_index{0};
  };

  void Loop();
  bool Install(const RequestSlot &request, float *yaw_delta_rad, std::string *error);
  void ReportFailureOnce(const std::string &error);

  std::unique_ptr<x2::joint_pose::JointPoseDenoiserModel> denoiser_;
  JointPoseGeneratorConfig config_;
  x2::joint_pose::GeneratedReference *reference_{nullptr};

  std::thread thread_;
  mutable std::mutex mutex_;
  std::condition_variable condition_;
  std::optional<RequestSlot> pending_;
  bool stop_requested_{false};
  long long last_installed_index_{0};
  std::string last_error_;
  std::string last_reported_error_;

  /// Serializes the synchronous preparation install against a thread install.
  std::mutex run_mutex_;
};

/// JOINT_POSE_TRACKING runner.  The manager-facing lifecycle, the preparation thread and the
/// candidate/receipt protocol live in SourceRunnerBase; this class owns the reference source, the
/// reference index and the regeneration policy.
class JointPoseRunner final : public SourceRunnerBase
{
 public:
  JointPoseRunner(SourceRunnerOptions options, std::unique_ptr<JointPoseReferenceAdapter> adapter,
                  std::unique_ptr<x2::joint_pose::JointPoseReferenceSource> reference,
                  std::unique_ptr<PolicyEngine> engine,
                  std::unique_ptr<JointPoseGenerator> generator, JointPoseRunnerOptions joint_pose);
  ~JointPoseRunner() override;

  ProduceResult Produce(const Observation &observation, Tick tick) override;
  bool Acknowledge(const CommandTag &tag, bool accepted, std::string *error) override;
  void EndOwnership(StandbyReason reason) override;
  bool Retire(std::string *error) override;

 protected:
  /// Wait up to one second for the nine gap-free measured rows, record the entry alignment, then
  /// install the recorded frame 0 or one generated window.
  bool PrepareLane(std::string *error) override;

 private:
  JointPoseReferenceAdapter *joint_pose_adapter_{nullptr};
  std::unique_ptr<x2::joint_pose::JointPoseReferenceSource> reference_;
  std::unique_ptr<JointPoseGenerator> generator_;
  JointPoseRunnerOptions joint_pose_options_;

  bool lane_prepared_{false};
};
