#pragma once

// The four G1 source runners.  These files depend on the ROS-free PolicyRunner seam, the
// command pipeline and source adapters only.  They do not include ONNX Runtime; an engine is
// supplied through policy_engine.h.

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>

#include "x2_rl_deploy_controller/joint_command_pipeline.h"
#include "x2_rl_deploy_controller/policy_engine.h"
#include "x2_rl_deploy_controller/policy_runner.h"
#include "x2_rl_deploy_controller/tracking_adapter.h"
#include "x2_rl_deploy_controller/twist_command_source.h"
#include "x2_rl_deploy_controller/velocity_adapter.h"
#include "x2_rl_deploy_controller/vendor_tracking_adapter.h"

using RunnerFaultProbe = std::function<bool(std::string* why)>;

struct SourceRunnerOptions
{
  std::string runner_id;
  std::string adaptor_name;
  Generation generation{1};
  PolicyMetadata metadata;
  JointCommandPipeline::Params pipeline_params;
  double gain_multiplier{1.0};
  double inference_dt_s{0.02};
  std::size_t observation_size{0};
  Cadence cadence{50.0, false, 1};
  RunnerFaultProbe fault_probe;

  // Optional initial engagement state.  When all three vectors have the metadata width, the
  // runner starts its pipeline with the same measured pose and incoming gains as the legacy path.
  Eigen::VectorXd initial_measured;
  Eigen::VectorXd initial_stiffness;
  Eigen::VectorXd initial_damping;

  // The operator velocity intent, set only for a runner whose NeedsTwistCommand() is true.  Null
  // means the runner was never offered a source, which is every runner that does not ask for one.
  std::shared_ptr<x2::d5::TwistCommandSource> command_source;
};

struct HoldRunnerOptions
{
  std::string runner_id;
  std::string adaptor_name;
  Generation generation{1};
  PolicyMetadata metadata;
  JointCommandPipeline::Params pipeline_params;
  double gain_multiplier{1.0};
  double minimum_duration_s{0.15};
  std::size_t observation_size{0};
  Cadence cadence{50.0, false, 1};
  RunnerFaultProbe fault_probe;
};

/// Common lifecycle, preparation-thread and command-pipeline implementation for policy sources.
/// The injected engine runs on the calling manager thread inside Produce(); only the one-time
/// model preparation keeps a runner-owned background thread.  The class is intentionally not
/// part of the public ownership seam; callers use one of the four concrete source runners below.
class SourceRunnerBase : public PolicyRunner
{
 public:
  ~SourceRunnerBase() override;

  bool Warm(std::string* error) override;
  bool IsReady() const override;
  bool IsFaulted(std::string* why) const override;
  std::size_t observation_size() const override;
  Cadence cadence() const override;
  void SetCurrentTick(Tick tick) override;
  void SetGeneration(Generation generation) override;
  bool Acknowledge(const CommandTag& tag, bool accepted, std::string* error) override;
  void PrepareHandover(const HandoverContext& context, Observation* observation) override;
  void BeginOwnership(const HandoverContext& context) override;
  void EndOwnership(StandbyReason reason) override;
  bool Retire(std::string* error) override;

  /// Build the source-specific observation through the runner-owned adapter.  The runtime uses
  /// this method when it feeds the manager; reference-family state therefore has one owner.
  bool BuildObservation(const AdapterObsContext& context, Eigen::VectorXf* observation,
                        std::string* error);

  /// Status of the runner-owned preparation thread.  Neither query waits for preparation.
  bool preparation_complete() const;
  bool preparation_started() const;

  /// Set the legacy entry blend for an initial owner.  Handover contexts supersede this state.
  void SetInitialEngagement(const Eigen::VectorXd& measured, const Eigen::VectorXd& stiffness,
                            const Eigen::VectorXd& damping);

  const std::vector<double>& previous_action() const { return previous_action_; }
  const std::vector<JointCommand>& last_published_joints() const { return last_published_joints_; }
  std::vector<double> PreviousActionCopy() const;

 protected:
  SourceRunnerBase(SourceRunnerOptions options, std::unique_ptr<PolicyAdapter> adapter,
                   std::unique_ptr<PolicyEngine> engine);

  // Called from Produce().  It runs the injected engine once, on the calling manager thread,
  // and returns that one result.  A false return without a fault means the runner is not yet
  // prepared or the observation was refused; a false return after an engine fault sets the
  // internal fault so IsFaulted() reports it.
  bool RunEngine(const Observation& observation, Tick tick, EngineOutput* output, std::string* error);

  /// Run the injected engine once with a source-specific reference time.
  bool RunEngineAtTime(const Observation& observation, Tick tick, float time_step,
                       EngineOutput* output, std::string* error);

  /// Run the injected engine once for a fully formed request.  The runner is the only caller and
  /// Produce() calls it from the manager thread, so the engine is never entered concurrently.
  bool RunEngineInput(const Observation& observation, Tick tick, EngineInput input,
                      EngineOutput* output, std::string* error);

  /// Update the raw-action receipt associated with the most recently built candidate.
  void SetCandidateRawAction(const std::vector<double>& raw_action);
  /// Replace the default manager-tick step identity on the pending candidate.  Reference-family
  /// runners use their own monotonic request token; action-only runners keep the tick identity.
  void SetCandidateStepId(CommandCandidate* candidate, StepId step_id);
  void SetError(std::string* error, const std::string& text) const;

  bool BuildPolicyCandidate(const Observation& observation, Tick tick, const EngineOutput& output,
                            CommandCandidate* candidate, std::string* error);

  bool BuildCandidateFromMaps(const std::map<std::string, double>& position,
                              const std::map<std::string, double>& stiffness,
                              const std::map<std::string, double>& damping, Tick tick,
                              CommandCandidate* candidate, std::string* error);

  /// Source-specific lane preparation, run on the runner-owned preparation thread after the
  /// engine's own Prepare().  The default does nothing; a reference-family runner waits for its
  /// measured input and installs its entry reference here.  A false return is a preparation
  /// fault, reported through IsFaulted() with the returned reason.
  virtual bool PrepareLane(std::string* error);

  /// True once the preparation thread has been asked to stop (retire or destruction).  A lane
  /// preparation that polls for measured input uses this to leave promptly.
  bool preparation_cancelled() const;

  const SourceRunnerOptions& options() const { return options_; }
  PolicyAdapter* adapter() const { return adapter_.get(); }
  JointCommandPipeline& pipeline() { return pipeline_; }
  const JointCommandPipeline& pipeline() const { return pipeline_; }
  /// Clear per-episode action, candidate and pipeline state without changing the manager
  /// generation.  A runner uses this when it enters standby and must not reuse old history.
  void ResetHistoryForStandby();
  Generation current_generation() const;
  double gain_multiplier() const { return options_.gain_multiplier; }

 private:
  void PrepareLoop();
  void StopPreparationThread();
  bool ValidateObservation(const Observation& observation, std::string* error) const;
  bool PrepareInitialPipeline(const Eigen::VectorXd& measured, const Eigen::VectorXd& stiffness,
                              const Eigen::VectorXd& damping);
  void BeginPipelineFromContext(const HandoverContext& context);
  /// Overwrite the adapter-built previous-action term of `observation` with the current
  /// previous-action history.  A raw sensor payload (an observation_size of zero) is left alone.
  void RefreshObservationPreviousAction(Observation* observation) const;

  SourceRunnerOptions options_;
  std::unique_ptr<PolicyAdapter> adapter_;
  std::unique_ptr<PolicyEngine> engine_;
  JointCommandPipeline pipeline_;
  // Null unless the caller injected a source for a runner that declared NeedsTwistCommand().
  std::shared_ptr<x2::d5::TwistCommandSource> command_source_;

  mutable std::mutex mutex_;
  std::condition_variable condition_;
  std::thread preparation_thread_;
  bool stop_requested_{false};
  bool preparation_requested_{false};
  bool preparation_complete_{false};
  bool prepared_{false};
  bool internal_faulted_{false};
  std::string internal_fault_reason_;
  bool retired_{false};
  bool owning_{false};
  Generation generation_{1};
  Tick current_tick_{0};

  std::vector<double> previous_action_;
  std::vector<JointCommand> last_published_joints_;
  bool pending_candidate_{false};
  CommandTag pending_tag_;
  std::vector<JointCommand> pending_joints_;
  std::vector<double> pending_raw_action_;
};

class StandingRunner final : public SourceRunnerBase
{
 public:
  StandingRunner(SourceRunnerOptions options, std::unique_ptr<VelocityAdapter> adapter,
                 std::unique_ptr<PolicyEngine> engine);

  /// The velocity family is the runner that reads operator velocity intent: it is the one whose
  /// adapter writes the `command` observation term.
  bool NeedsTwistCommand() const override;

  ProduceResult Produce(const Observation& observation, Tick tick) override;
};

class TrackingRunner final : public SourceRunnerBase
{
 public:
  TrackingRunner(SourceRunnerOptions options, std::unique_ptr<TrackingAdapter> adapter,
                 std::unique_ptr<PolicyEngine> engine);

  /// Seed the adapter's reference at engagement.  A re-engagement must provide a fresh seed.
  bool BeginReference(const Eigen::Quaternionf& robot_anchor_quat_w,
                      const Eigen::VectorXf& probe_ref_pos, const Eigen::VectorXf& probe_ref_vel,
                      const Eigen::Quaternionf& probe_anchor_quat_w, double start_frame,
                      double frames_per_tick, std::string* error = nullptr);
  void HoldReference(bool hold);
  double time_step() const { return tracking_adapter_ == nullptr ? 0.0 : tracking_adapter_->time_step(); }

  ProduceResult Produce(const Observation& observation, Tick tick) override;
  void EndOwnership(StandbyReason reason) override;
  void SetGeneration(Generation generation) override;

 private:
  TrackingAdapter* tracking_adapter_{nullptr};
  bool reference_seeded_{false};
  double frames_per_tick_{1.0};
  double source_time_step_{0.0};
};

class VendorRunner final : public SourceRunnerBase
{
 public:
  VendorRunner(SourceRunnerOptions options, std::unique_ptr<VendorTrackingAdapter> adapter,
               std::unique_ptr<PolicyEngine> engine);

  bool BeginReference(const Eigen::VectorXf& probe_ref_pos, const Eigen::VectorXf& probe_ref_vel,
                      double start_frame, double frames_per_tick, std::string* error = nullptr);
  void HoldReference(bool hold);

  ProduceResult Produce(const Observation& observation, Tick tick) override;
  void EndOwnership(StandbyReason reason) override;
  void SetGeneration(Generation generation) override;

 private:
  VendorTrackingAdapter* vendor_adapter_{nullptr};
  bool reference_seeded_{false};
  double frames_per_tick_{1.0};
  double source_time_step_{1.0};
};

/// JOINT_DEFAULT is a 50 Hz manager participant, but its target is advanced by the caller's
/// 500 Hz control loop.  Produce() only publishes the most recently advanced target.
class JointDefaultRunner final : public SourceRunnerBase
{
 public:
  explicit JointDefaultRunner(HoldRunnerOptions options);

  ProduceResult Produce(const Observation& observation, Tick tick) override;
  void EndOwnership(StandbyReason reason) override;
  void SetGeneration(Generation generation) override;

  /// Call from the 500 Hz control loop.  This is the only method that advances the minimum-jerk
  /// state.  A 50 Hz Produce() call never derives a new trajectory sample.
  bool AdvanceControlStep(const Eigen::VectorXd& measured, double dt_s, std::string* error = nullptr);

  bool joint_default_complete() const { return pipeline().joint_default_complete(); }

 private:
  HoldRunnerOptions hold_options_;
  mutable std::mutex hold_mutex_;
  std::map<std::string, double> position_;
  std::map<std::string, double> stiffness_;
  std::map<std::string, double> damping_;
  bool has_command_{false};
};
