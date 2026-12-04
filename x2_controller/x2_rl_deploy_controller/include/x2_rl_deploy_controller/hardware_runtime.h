#pragma once

#include <onnxruntime_cxx_api.h>

#include <Eigen/Dense>
#include <aimdk_msgs/msg/joint_command_array.hpp>
#include <aimdk_msgs/msg/joint_state_array.hpp>
#include <aimdk_msgs/srv/get_system_state.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joy.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <termios.h>
#include <thread>
#include <vector>

#include "x2_rl_deploy_controller/ball_observation_provider.h"
#include "x2_rl_deploy_controller/canonical_command_trace.h"
#include "x2_rl_deploy_controller/command_composition.h"
#include "x2_rl_deploy_controller/diffusion_controller_lane.h"
#include "x2_rl_deploy_controller/evidence_log.h"
#include "x2_rl_deploy_controller/inference_trace.h"
#include "x2_rl_deploy_controller/hardware_config.h"
#include "x2_rl_deploy_controller/hardware_sensor_types.h"
#include "x2_rl_deploy_controller/hardware_state_provider.h"
#include "x2_rl_deploy_controller/hardware_world_state.h"
#include "x2_rl_deploy_controller/joint_command_pipeline.h"
#include "x2_rl_deploy_controller/joint_history.h"
#include "x2_rl_deploy_controller/mocap_frame_check.h"
#include "x2_rl_deploy_controller/native_profile.h"
#include "x2_rl_deploy_controller/policy_adapter.h"
#include "x2_rl_deploy_controller/policy_family_host.h"
#include "x2_rl_deploy_controller/policy_loader.h"
#include "x2_rl_deploy_controller/receive_diagnostics.h"
#include "x2_rl_deploy_controller/receive_debug.h"
#include "x2_rl_deploy_controller/runtime_policy_logic.h"
#include "x2_rl_deploy_controller/safety_supervisor.h"
#include "x2_rl_deploy_controller/tracking_adapter.h"
#include "x2_rl_deploy_controller/twist_command_source.h"
#include "x2_rl_deploy_controller/vendor_tracking_adapter.h"
#include "x2_rl_deploy_controller/velocity_adapter.h"

#include "x2_rl_deploy_controller/policy_manager.h"
#include "x2_rl_deploy_controller/sim_harness_release_listener.h"
#include "x2_rl_deploy_controller/source_runners.h"
#include "x2_rl_deploy_controller/vae_runner.h"
#include "x2_rl_deploy_controller/diffusion_runner.h"
#include "x2_rl_deploy_controller/flow_runner.h"

#include "x2_rl_deploy_controller/robot_model.h"

class JointPoseRunner;

/**
 * @brief Hardware standing-test runtime (plan stages B-F).
 *
 * One process, three rates: a 500 Hz control loop (watchdogs, pipeline, publish), a 50 Hz
 * inference worker (ONNX never runs on the safety loop), and the ROS executor thread for
 * subscriptions. Keyboard input runs on its own thread; PS5 arrives via /joy.
 *
 * Modes (design section 8): OBSERVE_ONLY -> DAMPING -> JOINT_DEFAULT_TRANSITION/HOLD ->
 * RL_BLEND/RL_ACTIVE, plus LATCHED_DAMPING. Transitions are explicit operator inputs;
 * there is no automatic progression. The latch is irreversible in-process.
 *
 * In observe-only the command publishers are never constructed (asserted at startup), the
 * pipeline runs in "compute but do not publish" mode, and the run cannot enter a
 * command-producing state.
 */
class HardwareRuntime : public rclcpp::Node
{
 public:
  enum class Mode
  {
    OBSERVE_ONLY = 0,
    DAMPING = 1,
    JOINT_DEFAULT_TRANSITION = 2,
    JOINT_DEFAULT_HOLD = 3,
    RL_BLEND = 4,
    RL_ACTIVE = 5,
    LATCHED_DAMPING = 6,
  };

  /// True in a mode that commands a target: the joint-default transition and hold, the RL blend
  /// and RL active states.  The safety watchdogs (sensor freshness, 500 Hz loop gap, joy) run
  /// ONLY here, and the runtime passes this value to them every control cycle.
  ///
  /// DAMPING (the process's start state), LATCHED_DAMPING and OBSERVE_ONLY command nothing, so a
  /// stale sample, a scheduling freeze or a lost pad cannot make the robot move: the joints are
  /// limp or the launch has no publishers at all.  Latching there only aborts a run that has not
  /// started, which is exactly what a 100 ms scheduling freeze during startup used to do (see
  /// docs/reports/REPORT-sensor-stale.md, 2026-11-07).
  ///
  /// The gate is evaluated every cycle, never latched itself: the first cycle after a commanding
  /// mode is entered tests the ages as they are at that moment, so a stream that is genuinely dead
  /// then still latches at once.  A loop gap measured while nothing was commanded is discarded by
  /// CheckLoopGap, so entering a command mode cannot fire on an earlier freeze.
  ///
  /// The tilt (fall) watchdog is deliberately narrower and does not use this: it latches only in
  /// RL_BLEND/RL_ACTIVE, because a large sustained tilt is legitimate during joint-default rigging.
  static constexpr bool CommandingMode(Mode mode)
  {
    return mode == Mode::JOINT_DEFAULT_TRANSITION || mode == Mode::JOINT_DEFAULT_HOLD ||
           mode == Mode::RL_BLEND || mode == Mode::RL_ACTIVE;
  }

  /// @param config_path path to config/hardware/x2_standing.yaml
  /// @param observe_only true: never construct publishers, never leave OBSERVE_ONLY
  /// @param control_input "keyboard" (only shipped choice; ps5 requires ros-humble-joy)
  /// @param prepared optional already-validated launch payload from PrepareControllerLaunch.
  ///        When non-null the node adopts its checked byte-backed sessions/specs and shared
  ///        command-readiness result instead of re-resolving and reopening the models. This
  ///        is the single check/run preparation path: --check-config and --hardware run the
  ///        identical validation and the node never reopens a possibly-different asset.
  HardwareRuntime(const std::string &node_name, const std::string &config_path, bool observe_only,
                  const std::string &control_input, const std::string &tracking_policy = "",
                  const std::string &policy_dir = "", PreparedLaunch *prepared = nullptr);
  ~HardwareRuntime() override;

  // Called from normal program flow: stop/join runtime threads, then flush evidence.
  void Shutdown();

  /// Ask the control loop to stop (signal-handler safe: sets one atomic flag).
  void RequestStop() { running_ = false; }

  /// Opt-in debug instrumentation; otherwise this uses the unchanged rclcpp::spin path.
  void Spin();

  /// The measured root-state provider. Null unless the config declares the
  /// `hardware.root_state` block.  A D5 launch that declares it reads its complete measured
  /// world state from it (see `diffusion_uses_hardware_state`); every other launch keeps the
  /// evidence-only behaviour.
  const x2::d5::HardwareStateProvider *root_state_provider() const { return root_state_provider_.get(); }

  /// True when this launch takes its D5 measured world state from the hardware measured-state
  /// source (the `hardware.root_state` declaration) instead of the simulator snapshot.
  bool diffusion_uses_hardware_state() const { return diffusion_hardware_state_; }

  /// Which policy the observation/inference/pipeline currently run. Switched only at RL
  /// engagement (keyboard 'a'+'3' standing, 'a'+'4' the selected bundle - a PPO tracking
  /// model or a vae_tracking bundle, 'a'+'5' SDK vendor tracking, 'a'+'7' the D5 plan
  /// bundle's frozen reference bootstrap); a command run that has no selected bundle stays
  /// STANDING. An observe-only run keeps mode OBSERVE_ONLY and may select VAE_TRACKING only to
  /// exercise an un-published diagnostic VAE session; the D5 lane refuses observe-only.
  enum class ActivePolicy
  {
    STANDING,
    TRACKING,
    VENDOR_TRACKING,
    VAE_TRACKING,
    DIFFUSION_TRACKING,
    FLOW_TRACKING,
    JOINT_POSE_TRACKING,
    /// The tennis family: the same velocity runner and adapter as STANDING, over the 105-wide
    /// export whose last observation term is `ball_pos`.  It is a separate value so the evidence
    /// and the console report the tennis policy while it runs, never the standing one.
    TENNIS
  };
  // The policy-family host seam (plan R7) names the same families in the same numeric
  // order, so `ActivePolicyFamily` is one static_cast and no table can drift.  The family id
  // and its names then live in the family's own file instead of in this header.
  static_assert(static_cast<int>(ActivePolicy::STANDING) == static_cast<int>(PolicyFamilyId::STANDING),
                "ActivePolicy::STANDING must match PolicyFamilyId::STANDING");
  static_assert(static_cast<int>(ActivePolicy::TRACKING) == static_cast<int>(PolicyFamilyId::TRACKING),
                "ActivePolicy::TRACKING must match PolicyFamilyId::TRACKING");
  static_assert(static_cast<int>(ActivePolicy::VENDOR_TRACKING) == static_cast<int>(PolicyFamilyId::VENDOR_TRACKING),
                "ActivePolicy::VENDOR_TRACKING must match PolicyFamilyId::VENDOR_TRACKING");
  static_assert(static_cast<int>(ActivePolicy::VAE_TRACKING) == static_cast<int>(PolicyFamilyId::VAE_TRACKING),
                "ActivePolicy::VAE_TRACKING must match PolicyFamilyId::VAE_TRACKING");
  static_assert(static_cast<int>(ActivePolicy::DIFFUSION_TRACKING) ==
                    static_cast<int>(PolicyFamilyId::DIFFUSION_TRACKING),
                "ActivePolicy::DIFFUSION_TRACKING must match PolicyFamilyId::DIFFUSION_TRACKING");
  static_assert(static_cast<int>(ActivePolicy::FLOW_TRACKING) ==
                    static_cast<int>(PolicyFamilyId::FLOW_TRACKING),
                "ActivePolicy::FLOW_TRACKING must match PolicyFamilyId::FLOW_TRACKING");
  static_assert(static_cast<int>(ActivePolicy::JOINT_POSE_TRACKING) ==
                    static_cast<int>(PolicyFamilyId::JOINT_POSE_TRACKING),
                "ActivePolicy::JOINT_POSE_TRACKING must match PolicyFamilyId::JOINT_POSE_TRACKING");
  static_assert(static_cast<int>(ActivePolicy::TENNIS) ==
                    static_cast<int>(PolicyFamilyId::TENNIS),
                "ActivePolicy::TENNIS must match PolicyFamilyId::TENNIS");
  /// The two D5 families share one plan lane and one set of lane state.  The runner identity is
  /// what differs, so every site that means "the plan lane owns the command" asks this.
  static bool ActiveIsPlanLane(ActivePolicy p)
  {
    return p == ActivePolicy::DIFFUSION_TRACKING || p == ActivePolicy::FLOW_TRACKING;
  }
  /// The host seam's family id for one ActivePolicy value.
  static constexpr PolicyFamilyId ActivePolicyFamily(ActivePolicy p)
  {
    return static_cast<PolicyFamilyId>(static_cast<int>(p));
  }

  /// The ONE mode the mocap frame self-check may measure in: the standing RL lane (the a+3 lane).
  ///
  /// The mode gate matters as much as the family gate.  `active_policy_` is a compatibility mirror
  /// that starts at STANDING before any manager owns a policy, so a family-only gate measured the
  /// robot during JOINT_DEFAULT_HOLD and DAMPING as well.  Run 20261111T032906Z shows it: the
  /// warning fired 19 s into the joint-default hold, 16 s BEFORE the standing policy was requested.
  /// Both terms are required: RL_ACTIVE alone would still measure the tennis lane.
  static constexpr bool FrameCheckLaneActive(Mode mode, ActivePolicy policy)
  {
    return mode == Mode::RL_ACTIVE &&
           ActivePolicyFamily(policy) == PolicyFamilyId::STANDING;
  }
  /// The evidence/console name of a policy.  A family that has a host (plan R7) supplies its
  /// own name from its own file; every family without a host takes its label from the one label
  /// function in policy_family_owner.h, so no label literal is repeated here.
  static const char *ActivePolicyName(ActivePolicy p)
  {
    if (const PolicyFamilyHost *family = FindPolicyFamilyHost(ActivePolicyFamily(p))) {
      return family->EvidenceIdentity().active_policy_name;
    }
    return PolicyFamilyLabel(ActivePolicyFamily(p));
  }

  /// Query the robot's system state once (GetSystemState) and record it in the evidence
  /// manifest + a startup event. Read-only: the controller never migrates the robot
  /// (design section 10.2; the launcher's Develop_MC gate owns migration). Must be called
  /// AFTER construction (uses shared_from_this; the constructor cannot). In command mode
  /// a non-Develop_MC state additionally logs an ERROR + a system_state_warning event.
  /// Returns the state name, or "" when the service is unreachable within the timeout.
  std::string QueryAndRecordSystemState();

 private:
  // --- data --------------------------------------------------------------------------
  // One value type per measurement shape; the definitions live in hardware_sensor_types.h so this
  // header stays inside the structure limit.  The aliases keep every existing name working.
  using JointSample = x2::JointSample;
  using SensorImu = x2::SensorImu;
  using SensorBoard = x2::SensorBoard;

  // --- setup -------------------------------------------------------------------------
  bool LoadPolicy();
  bool LoadTrackingPolicy();
  bool LoadVendorTrackingPolicy();
  /// Load the selected named VAE bundle through the same checked-byte loader path
  /// (PrepareControllerLaunch) and adopt its encoder/decoder sessions, contract and motion table.
  bool LoadVaePolicy();
  // Adopt the already-validated sessions/specs/metadata from a PrepareControllerLaunch
  // payload. Moves each LoadedPolicy's checked byte-backed session into the runtime fields
  // that LoadPolicy/LoadTrackingPolicy/LoadVendorTrackingPolicy would otherwise fill, so the
  // node reuses exactly the bytes that --check-config validated. Returns false and reports
  // the adapter/setup error on an unexpected payload.
  bool AdoptPreparedPolicies(PreparedLaunch *prepared, std::string *error);
  void AdoptStandingPolicy(LoadedPolicy *loaded);
  bool AdoptTrackingPolicy(LoadedPolicy *loaded, std::string *error);
  bool AdoptVendorTrackingPolicy(LoadedPolicy *loaded, std::string *error);
  bool AdoptVaePolicy(LoadedPolicy *loaded, std::string *error);
  /// Adopt the selected D5 simulation bundle: build the ROS-free lane (models, packer, owner
  /// runtime, planner worker and snapshot reader) from the checked closure plus the config's
  /// explicit simulation state-provider settings.
  bool AdoptDiffusionPolicy(LoadedPolicy *loaded, std::string *error);
  /// Adopt a flow_tracking bundle into the same plan lane.  The closure lives in the policy's flow
  /// payload and the lane configuration is the shared plan-engine setup; the flow runner is
  /// chosen at the runner construction site from the selected bundle family.
  bool AdoptFlowPolicy(LoadedPolicy *loaded, std::string *error);
  /// Adopt one verified joint-pose closure: retain the tracker session, metadata, statistics and
  /// reference bytes, then hand the family contract to the registered host.  It adds no
  /// state-source or launch-mode gate; the descriptor declares none.
  bool AdoptJointPosePolicy(LoadedPolicy *loaded, std::string *error);
  /// Build the VAE lane's metadata and pipeline parameters from the checked bundle contract,
  /// and refuse the bundle when the JOINT_DEFAULT pose the pre-RL preparation actually holds
  /// is not the bundle's nominal pose. Never substitutes standing gains for the bundle's.
  bool ValidateVaeJointDefaultCompatibility(std::string *error) const;
  // Shared constructor tail run by both the resolve path and the prepared-payload path:
  // joint tables, native profile, pipeline/safety, evidence manifest, IO, and threads.
  void ConstructRuntime();
  void BuildJointTables();
  void CreateSubscriptions(const rclcpp::QoS &qos);
  void CreatePublishers(const rclcpp::QoS &qos);
  /// Log one root-state line (values, or the provider's refusal reason) at the control
  /// loop's bounded rate. Evidence only; it never feeds a command.
  void RecordRootStateEvidence();
  /// Log one ball-estimate line (the estimate the observation is built from, or the provider's
  /// refusal reason) at the control loop's bounded rate, including how many observations have
  /// carried the zero placeholder for a missing ball. Evidence only; it never feeds a command.
  void RecordBallObservationEvidence();
  /// Run every evidence record: the bounded-rate lines, and the per-tick warning-only mocap frame
  /// self-check. Evidence only: it reads sensors and providers, and never a command, a policy input
  /// or a sentence of the D5 lane.  It is called once per control tick before every `continue`, so
  /// the self-check sees every tick.
  void RecordBoundedEvidence(long long now_us);

  /// The motion-capture frame self-check: one call per control tick.  It consumes the console's 'c'
  /// request, and then - only while a window is open - reads the newest body pose and the leg
  /// hinges, runs `CheckMocapFrame`, and reports the window's pass/fail counts.  It never changes a
  /// mode or a command; `MocapFrameCheckWindow` owns the counts.
  void RecordMocapFrameCheck(long long now_us);

  // --- hardware measured world state (D5 hardware source) -----------------------------

  /// Read one complete measured world state for the D5 lane, from the provider's validated
  /// estimator sample plus the current HAL sensor snapshot.  This is the lane's ONLY hardware
  /// state seam.  It records the failure (or clears it) on the way through, so the owner thread
  /// can end an engagement whose measured state disappeared.
  bool ReadHardwareStateSnapshot(x2::d5::SimWorldSnapshot *snapshot, std::string *error);

  /// Admission check for a+7 and a+8 on a hardware-source launch: the measured state must be
  /// usable now, which includes the provider's readiness gate when `hardware.root_state`
  /// declares `require_ready: true`.  Reads no assembler state and mutates nothing.
  bool HardwareStateAdmissible(std::string *reason) const;

  /// Explicit relative-height reset of the hardware assembler.  Called when a preparation is
  /// admitted and whenever a read refused, so the next measured state starts a fresh origin.
  void ResetHardwareStateOrigin();

  /// True while the last hardware measured-state read failed.  Guarded by
  /// `hardware_state_mutex_` for the reason text; the owner thread reads the flag only.
  bool HardwareStateFailed(std::string *reason) const;

  /// Owner-thread service for a lost hardware measured state: cancel the D5 candidates built from
  /// it, suppress further D5 dispatch, and end the engagement through the existing standing
  /// handover.  The standing one-shot is consumed only by an ACCEPTED handover request, so a
  /// refused request leaves room for a bounded later attempt.
  void ServiceHardwareStateLoss();

  /// Cancel the manager's warming D5 preparation in fact: the manager drops its warming successor
  /// and asks the D5 runner to leave the preparation, so a recovered measured state can never
  /// promote D5 without a fresh explicit operator request.  The standing owner is untouched.
  /// Takes the policy-manager lock; call it only from the owner thread and never while that lock
  /// is held.
  bool CancelDiffusionPreparation(std::string *error);

  /// One throttled hardware-state line, so a stuck retry stays visible without flooding the log.
  void LogHardwareStateLoss(long long now_us, const std::string &text);

  // Pipeline parameters in a given joint order (limits are name-keyed and shared;
  // the measured native-profile JD arrays are ordered by the argument joint order).
  JointCommandPipeline::Params BuildPipelineParams(const std::vector<std::string> &joint_order);

  // --- callbacks (executor thread) ---------------------------------------------------
  // `topic` is the fixed receive-diagnostics topic of this group; the subscription that
  // creates the callback carries it, so no callback looks a group name up.
  void JointStateCallback(const std::string &group, x2_rl_deploy_controller::ReceiveTopic topic,
                          const aimdk_msgs::msg::JointStateArray::SharedPtr msg);
  void TorsoImuCallback(const sensor_msgs::msg::Imu::SharedPtr msg);
  void ChestImuCallback(const sensor_msgs::msg::Imu::SharedPtr msg);
  void JoyCallback(const sensor_msgs::msg::Joy::SharedPtr msg);

  // --- inference worker (50 Hz) ------------------------------------------------------
  void InferenceLoop();
  // --- manager integration (50 Hz owner thread) --------------------------------------
  void TickManager();
  bool FeedManagerObservations(std::string *error);
  bool BuildManagerObservation(const std::string &runner_id, ActivePolicy policy,
                               std::string *error);
  bool PublishManagerCommand(const PublishedCommand &command);
  bool RequestManagerOwnership(const std::string &runner_id, ActivePolicy policy,
                               std::string *error = nullptr);
  void SyncActivePolicyFromManager();
  void ConfigurePolicyManager();

  double latest_result_ms();

  // --- control loop (500 Hz) ---------------------------------------------------------
  void ControlLoop();
  // Takes one board snapshot the caller copied: pelvis and waist come from the same snapshot.
  // Shared by live tracking observations, fresh engagement and policy switches.
  // `anchor` comes from the immutable loaded contract (tracking_adapter_.selected_anchor())
  // and selects the measured source: PELVIS uses the validated/normalized pelvis IMU
  // quaternion directly (no waist FK), TORSO keeps the measured waist FK chain.
  /// Measured body-to-world orientation of the contract's anchor, from the IMU source the
  /// contract resolved (pelvis IMU, pelvis IMU + waist FK, or the measured torso IMU).
  /// Takes a snapshot the caller already copied: it holds no sensor lock. Never falls back to
  /// another source.
  bool ReadTrackingAnchorOrientation(const SensorBoard &board, const AnchorContract &contract,
                                     Eigen::Quaternionf *orientation, std::string *error) const;
  /// Same, from a snapshot this call copies itself. For request paths that hold no board; it takes
  /// each stream lock once and holds none while the anchor is computed.
  bool ReadTrackingAnchorOrientation(const AnchorContract &contract, Eigen::Quaternionf *orientation,
                                     std::string *error) const;

  // --- sensor snapshot access ----------------------------------------------------------
  // Every accessor takes ONE stream lock at a time and returns by value, so no caller holds a
  // lock across computation and no caller can hold two streams at once.

  /// Copy all six streams into one board.  The streams are sampled microseconds apart in the
  /// fixed order 0..5; a writer of any stream is blocked only while that stream is copied.
  void CopySensorBoard(SensorBoard *out) const;
  /// Feed the 50 Hz measured-joint ring from one board copy, stamped with the time the values
  /// describe (ROS now minus the worst joint receipt age).  Inference thread only.
  void FeedJointHistory();
  /// Copy one joint group's samples (index 0..3) into `out`, which is cleared first.
  void CopyJointStream(std::size_t stream, std::map<std::string, JointSample> *out) const;
  /// Copy one named joint's sample.  False when that joint has never been received.
  bool CopyJoint(const std::string &name, JointSample *out) const;
  SensorImu CopyTorsoImu() const;
  SensorImu CopyChestImu() const;
  void PublishGroupCommands(const std::map<std::string, double> &position,
                            const std::map<std::string, double> &stiffness,
                            const std::map<std::string, double> &damping);
  void PublishDamping();
  void EnterLatchedDamping(const std::string &reason, const std::string &detail);

  /// Cheap, immutable receive-path snapshot for the latch record: copies the fixed topic array
  /// under the helper lock and samples BOTH clocks here, at the capture instant - the
  /// monotonic receive clock and the header (source) clock.  It formats nothing, writes
  /// nothing and allocates no log line, so it is safe to call before the damping dispatch.
  /// `now_mono_us` in the result is the sampled instant every derived age is measured against.
  x2_rl_deploy_controller::ReceiveSnapshot CaptureReceiveDiagnostics();

  /// Format and write one receive-path diagnostics line from a captured snapshot.  This is the
  /// only place that formats or writes; capture and emission are deliberately separate.  The
  /// line prints the sampled clock, the source clock, the delay between sampling and this
  /// emission (`emit_lag_us`), and one record per topic: counts, in-flight callbacks, entry age
  /// and time, completion time, receipt age, callback gap, sensor-lock wait, callback duration,
  /// header-stamp delta, header-stamp state and header age.  The control loop calls it at 1 Hz,
  /// so command, observe-only and latched modes all report, and exactly once for the latch
  /// record, after the first damping dispatch.  Every call records the line as one evidence
  /// event, and no call writes the periodic line to the console: one ~1.4 kB line per second
  /// made an interactive console unusable.  Only the latch record also prints, as one warning.
  /// Never called per message and never from a callback.
  void EmitReceiveDiagnostics(const x2_rl_deploy_controller::ReceiveSnapshot &snapshot, bool at_latch);

  // --- input (keyboard thread) -------------------------------------------------------
  void KeyboardLoop();
  void StopThreads();
  void RestoreTerminal();
  void HandleKey(char key);
  void HandleMenuKey(char key);
  void PrintHelp();
  void PrintStatus();

  // Operator requests: one explicit transition per key press.
  void RequestJointDefault();
  /// 'c': ask the control loop to open one mocap frame self-check window.  The key is accepted only
  /// in the a+3 standing lane; nothing is measured when no window is open.
  void RequestMocapFrameCheck();
  void RequestStandingPolicy();
  void RequestTrackingPolicy(bool with_recovery = false);
  void RequestVendorTrackingPolicy();
  /// The flow family's unguided plan request: the host decides the ordered refusals, then the
  /// shared plan-lane request queues the same a+7 preparation a diffusion bundle uses.
  void RequestFlowPolicy();
  /// The joint-pose family's a+7 request.  The host owns the ordered refusals; this method owns
  /// the manager ownership request and the mode/evidence effects, exactly like RequestFlowPolicy.
  void RequestJointPosePolicy();
  /// The tennis family's a+t request.  The host owns the ordered refusals, including the gate on
  /// a first ball estimate; this method owns the manager ownership request and the mode/evidence
  /// effects, exactly like RequestStandingPolicy without its mid-RL switch.
  void RequestTennisPolicy();
  /// Run one registered family's engage request.  The keyboard asks every registered host for
  /// its own byte (see HandleKey), so this only names the runtime method that performs the
  /// effects for the family the host selected - one line per family, and no rule of its own.
  void RequestFamilyEngage(PolicyFamilyId family);
  /// Open the operator member picker for the selected VAE bundle. Both a+4 and a+6 use the
  /// menu; the latter carries its recovery request through the eventual commit.
  void OpenVaeMemberMenu(bool with_recovery);

  // --- D5 simulation lane (keyboard a+7 prepare, a+8 guided preparation) --------------

  /// a+7: queue the reference bootstrap. The keyboard thread only enqueues: the engagement
  /// (worker start, anchor read, pipeline init) runs on the 50 Hz owner thread, so a stop key is
  /// never delayed. The initial owner is the existing JOINT_DEFAULT hold or the standing RL
  /// policy, never a new hold controller; a mid-RL switch keeps the standing lane's near-stillness
  /// gate. Any guidance selection is dropped first, so the unguided entry can never inherit
  /// keyframe conditioning.
  void RequestDiffusionBootstrap();

  /// a+8: open the verified guidance reference menu of the selected D5 bundle. Admission is
  /// standing-only (plan section 2): opening mutates nothing, and the standing policy keeps
  /// command ownership until the manager accepts the first guided action.
  void OpenGuidanceReferenceMenu();
  void PrintGuidanceReferenceMenu();

  /// a+8 menu commit: install the selected reference on the lane and queue the guided
  /// preparation. Returns false (menu stays open) for an unknown id or a lane refusal.
  bool SelectGuidanceReference(const std::string &token);

  /// Queue the guided preparation after the lane copied a selection. The lane's own selection
  /// decides the episode mode (guided bootstrap instead of the unguided one), so a guided
  /// selection can never leak silently into an unguided preparation.
  void RequestGuidedPreparation();

  /// Drop an installed guidance selection (menu cancel, refused preparation, a+7). It touches no
  /// accepted plan and no running lane, and it declines while a preparation is in flight (that
  /// lane is owned by the runner's thread; its own Standby or the next refusal clears it). The
  /// lane's Standby/Release clear it on the lifecycle paths (standing handover, reset,
  /// stop-and-restart).
  void ClearGuidanceSelection(const char *reason);

  /// Drop an installed root-velocity selection (a+7, a refused preparation, a stop).  It closes the
  /// armed console with it and declines while a preparation is in flight, exactly like
  /// `ClearGuidanceSelection`.
  void ClearVelocitySelection(const char *reason);

  /// a+9: install the root-velocity selection on the lane, queue the preparation and arm the modal
  /// console.  The admission rules are the a+7 rules plus the configuration gate
  /// (`diffusion.velocity_guidance.enabled`), and the mode is reference-free, so no clip selection
  /// is required.  The keyboard thread only admits, installs the selection and queues the one
  /// lifecycle request, exactly as the a+8 commit does, so '0'/'1' keep their stop priority.  The
  /// console is modal from this point until a stop, a policy handover or a reset closes it.
  void RequestVelocityGuidance();
  /// Set the direction of an armed console (`w`/`a`/`s`/`d`).  A no-op unless the console is
  /// armed, so a stray byte can never retarget a later engagement.
  void SetVelocityGuidanceDirection(x2::d5::VelocityGuidanceDirection direction);
  /// Close the console and forget its direction.  Every stop, policy handover and reset calls
  /// this, so the modal guard cannot outlive the engagement it belongs to.
  void CloseVelocityGuidanceConsole(const char *reason);
  /// Owner-thread duty: hand a changed armed direction to the installed engagement.  This is the
  /// only path from the console to the owner runtime; the lane keeps the direction itself while
  /// the preparation is still in flight, so a byte that arrives before the engagement exists is
  /// not lost.
  void ForwardVelocityGuidanceDirection();
  /// Write the velocity-guidance manifest fields from the current host state.  The engagement
  /// frame, the world goal and the gradient norms are the owner runtime's measurements, read
  /// through one narrow accessor; a value that does not exist yet is a state word, not a number.
  void PublishVelocityGuidanceManifest();

  /// Guided handover, evaluated once per owner tick: true when the guided episode reported its
  /// `f+16` keyframe out of range, OR the measured pelvis tilt is past the rescue limit, and the
  /// standing handover has not been requested yet.
  bool GuidanceHandoverReady() const;
  /// True when the measured pelvis tilt alone asks for the handover (`PostureRescueDue`).  The
  /// caller uses it to name the trigger in the log and the evidence file.
  bool PostureRescueDueNow() const;
  /// Effective `endpoint_handover_tilt_deg`: the configured rescue limit, 180 = trigger disabled.
  double EndpointHandoverTiltLimitDeg() const;
  /// Request the standing handover exactly once through the existing automatic handover pattern.
  /// No velocity gate: the handover is not delayed for near-stillness, and no new diffusion plan
  /// is built afterwards. The already-accepted guided plan stays the only fallback until the
  /// manager commits the standing successor.  `trigger` names the cause in the log and evidence.
  bool ExecuteGuidanceEndpointHandover(const char *trigger);

  /// 50 Hz owner-thread service for the queued a+7/a+8 lifecycle requests. Runs the engagement,
  /// the discarded warmup (once, after the frozen eight-pair prefix) and, for a guided request,
  /// the alignment + frame-zero keyframe installation of the selected reference. The explicit
  /// a+7/a+8 request is the only place a fresh lane (worker start + bootstrap) is made.
  void ServiceDiffusionStartupRequest();

  /// Simulator reset detected by the D5 lane (an invalidated/reset packet or a changed
  /// model/trial identity).  Suppresses dispatch, clears history/pending work and closes/reaps
  /// the exact worker on the owner path, then enters the existing fail-closed latched-damping
  /// stop.  It selects NO replacement policy and never re-prepares D5: the operator must act
  /// explicitly (restart, then 'a'+'3' or 'a'+'7').  No automatic recovery of any kind.
  void HandleDiffusionReset();

  /// Drop the D5 command identity (stop/latch/policy switch): nothing built before this point
  /// may be commanded afterwards.
  void InvalidateDiffusionCommands();

  /// Preload the selected D5 decoder, encoder and persistent planner worker during startup.
  /// No simulator snapshot or owner lifecycle is required at this stage.
  bool PreloadDiffusionLane(std::string *error);

  /// Build (or rebuild) the D5 lane from the retained closure and start its owner runtime.  The
  /// decoder and planner worker are normally already preloaded during startup.
  bool EnsureDiffusionLane(std::string *error);

  /// Invalidate D5 commands and close/reap the lane's worker.  A later prepare builds a new
  /// lane: the owner runtime is terminal after Release, exactly like a reset on the other lanes.
  void StopDiffusionLane(const std::string &reason);

  /// Fresh measured sensor snapshot for the D5 lane, copied from the snapshot the control loop
  /// assembled (the same board values; never a second sensor read).
  bool DiffusionSensorSnapshot(VaeSensorSnapshot *sensor) const;
  void PrintVaeMemberMenu();
  void EchoMenuInput();
  /// Commit one validated bundle member after re-running the state classifier at commit time.
  void RequestVaePolicy(int member_index, bool with_recovery);
  // Probe inference for the tracking reference at a motion frame: the model's reference
  // outputs depend only on time_step, so the observation can be zeroed.
  bool ProbeTrackingReference(double time_step, Eigen::VectorXf *ref_pos, Eigen::VectorXf *ref_vel,
                              Eigen::MatrixXf *body_quat_w);
  bool ProbeVendorTrackingReference(double time_step, Eigen::VectorXf *ref_pos, Eigen::VectorXf *ref_vel);
  const PolicyMetadata &ActiveMetadata() const;
  double ActiveGainMultiplier() const;
  bool ActiveIsMotionPolicy() const;

  /// Near-stillness gate for a mid-RL policy switch: torso gyro norm and max leg-joint
  /// velocity, from one measured snapshot. Returns true when both are below the
  /// configured switch thresholds, and reports the measured values for the refusal log.
  bool SwitchVelocityGateOk(double *ang_vel_norm, double *max_leg_joint_vel) const;

  /// Shared tail of Request{Standing,Tracking}Policy when a policy is already RL_ACTIVE:
  /// gates on stillness, re-inits the pipeline to the target policy's metadata with the
  /// short switch blend, and blends from the currently measured pose and published gains.
  /// Returns false (refused, warning logged, nothing changed) when the gate fails.
  bool SwitchActivePolicy(bool to_tracking);

  // --- VAE lane (named v2 bundle: encoder + decoder + preloaded motion table) ----------

  /// True while the simulation settle hold pins the reference: an armed start-frame hold or
  /// a running settle window. The lane keeps producing fresh policy steps; only the
  /// MotionReference clock is held.
  bool VaeReferenceHeld() const;

  /// Observe-only diagnostic session: arm the adapter on the measured anchor and switch the
  /// pipeline to the bundle's metadata once the sensors are ready. Constructs no publisher,
  /// enters no RL state and writes no simulation harness file.
  bool EnsureVaeObserveOnlySession(std::string *error);

  /// Drop any outstanding request (operator stop, latch, engagement or policy switch).
  void InvalidateVaeRequests();

  /// Publish the manifest fields that name one bundle member (its contract, motion table and
  /// parity fixture) plus that member's clip length. Called with member 0 at startup and with
  /// the member the operator committed at every engagement, so the run manifest can never keep
  /// naming the startup member after a later commit. Bundle-wide identity (descriptor and
  /// graph hashes, model id, policy name, gains) is not touched here.
  void PublishVaeMemberManifest(const VaeMemberPayload &member);

  // Simulation wrapper state (config `sim:` block; inert in every robot config). The
  // harness release is one-shot per process (the bandhook shim latches it anyway, but the
  // controller also refuses to write twice so a bad path cannot spam). The settle window
  // pins the motion reference while the released robot drops out of the bands.
  bool                              sim_configured_{false};
  std::atomic<bool>                 sim_harness_released_{false};
  // The tennis ball's weld is a separate latch: one-shot per process, and independent of the
  // harness flag above so `sim.ball_release.mode: key` can hold the ball after the band lets go.
  std::atomic<bool>                 sim_ball_released_{false};
  std::atomic<bool>                 sim_settle_active_{false};
  std::chrono::steady_clock::time_point sim_settle_start_{};

  // Sim recovery state (tennis motion -> standing handover). Active only when
  // cfg_.sim.recovery.enabled && tracking is active.
  bool                               recovery_configured_{false};
  bool                               recovery_model_hash_validated_{false};
  // Handover bookkeeping
  std::atomic<bool>                  recovery_triggered_{false};
  double                             recovery_end_frame_{0.0};
  double                             recovery_early_frame_{0.0};
  double                             recovery_blend_s_{0.0};
  long long                          recovery_switch_seq_{0};
  long long                          recovery_switch_us_{0};
  // VAE handover bookkeeping (config `recovery:`, read identically by sim and robot configs).
  // The endpoint is the bundle's known frame count. `recovery_triggered_` is shared with the
  // PPO lane because only one motion lane can be active at a time and arming resets it.
  bool                               vae_recovery_armed_{false};
  long long                          vae_handover_frame_{0};
  double                             vae_recovery_blend_s_{0.0};

  /// Sim wrapper: one-shot harness release (bandhook ctrl file). Called from the control
  /// loop on the first accepted TRACKING inference after engagement — the reference has
  /// been probed and yaw-aligned by then, matching the old controller's "release only
  /// after alignment" rule. Returns true when the release command was written.
  bool SimReleaseHarness();

  /// Sim wrapper: one-shot tennis-ball release (`ball_release` in the same ctrl file). The
  /// bandhook shim latches it separately from the harness, so the ball can stay welded after the
  /// band lets go and drop when the operator asks. `sim.ball_release.mode` decides who calls it:
  /// `on_engage` from the harness-release path, `key` from the console byte, `never` nobody.
  /// Returns true when the command was written.
  bool SimReleaseBall();

  /// Write one complete line to the bandhook ctrl file atomically (tmp file + rename), which is
  /// the protocol the shim accepts. `what` names the evidence event on failure.
  bool WriteHookCommand(const std::string& command, const char* what);

  /// The console byte that drops the tennis ball (`sim.ball_release.mode: key`).  Split out of
  /// HandleKey so the key switch stays inside the structure limit; the refusals are the whole
  /// body because "this launch has no ball key" must be said, not silently ignored.
  void ReleaseBallFromConsole(char key);
  /// 'c': true when the byte asked for a mocap frame check window (split out of HandleKey).
  bool FrameCheckKey(char key);
  /// Sim wrapper: settle-hold bookkeeping around the harness release. Starts the hold
  /// window when the release fires; ends it after settle_s and un-pins the reference.
  void SimUpdateSettle();

  /// Sim recovery: probe the loaded tracking ONNX model to find the first time_step
  /// where the reference output stops changing (the ONNX clamp boundary). Returns the
  /// first clamped time_step (= time_step_total = motion table length) or 0 on failure.
  double ProbeMotionEndFrame();

  /// Sim recovery: check if the motion clock has reached the configured endpoint.
  bool RecoveryHandoverReady() const;

  /// Sim recovery: execute the handover from tracking to standing policy. Called from
  /// the control loop when handover is ready. Returns false on error (latches damping).
  bool ExecuteRecoveryHandover();

  /// Sim recovery: arm the automatic handover for the current tracking
  /// session. Called from RequestTrackingPolicy(with_recovery=true) or by keyboard a+6.
  void ArmRecovery();

  /// True when an a+6 request can be honoured for the loaded VAE bundle: a known clip length
  /// (motion frame count) plus a configured standing policy to hand over to.
  bool VaeRecoveryAvailable() const;

  /// Arm the VAE->standing handover for the current engagement ('a'+6, or automatically when
  /// `recovery.enabled` is set). The handover frame comes from the bundle's KNOWN clip length,
  /// `frame_count - round(early_s * fps)`, so no ONNX probe is involved and the same values
  /// hold in simulation and on the robot.
  void ArmVaeRecovery();

  /// True when the armed VAE handover should fire: the accepted-step clock has reached the
  /// handover frame. The standing policy is not evaluated until after this switch.
  bool VaeRecoveryHandoverReady();

  /// Execute the VAE->standing handover: the last accepted tracking raw action remains the
  /// standing policy's initial previous-action input, then standing starts on the next cycle.
  bool ExecuteVaeRecoveryHandover();

  // --- helpers -----------------------------------------------------------------------
  static long long NowUs();
  static long long UsOfStamp(int32_t sec, uint32_t nsec);
  bool MapMetadataToGroups(std::string *error);  ///< resolve metadata joint order -> group arrays
  void RecordSample(long long worst_sensor_age_us);

  /// The last accepted raw action of the manager's current owner, for the evidence record.
  /// Source-family runners expose their accepted previous action; the D5 lane exposes its last
  /// committed action. The JOINT_DEFAULT hold has no raw action and returns empty, as does an
  /// unknown owner or a lane that is gone. Called from the manager thread after Tick() returned,
  /// so the manager holds no runner lock during inference.
  std::vector<double> OwnerAcceptedRawAction(const std::string &owner) const;

  // --- members -----------------------------------------------------------------------
  HardwareConfigLoad   config_load_;
  HardwareConfig       cfg_;  bool                 observe_only_{false};
  bool                 named_policy_mode_{false};
  std::string          selected_policy_name_;
  std::string          selected_policy_dir_;
  ResolvedPolicySpec   selected_policy_spec_;
  std::string          control_input_{"keyboard"};

  // Explicit manager authority. `active_policy_` below is a compatibility mirror used by
  // evidence and legacy predicates; ownership requests and the publishable command come only
  // from this manager after configuration completes.
  std::unique_ptr<PolicyManager> policy_manager_;
  std::unique_ptr<SimHarnessReleaseListener> sim_release_listener_;
  mutable std::mutex policy_manager_mutex_;
  std::atomic<Tick> policy_manager_tick_{0};
  StandingRunner *standing_runner_{nullptr};
  /// The tennis family's runner: the same runner class and the same ONNX session as the standing
  /// runner, registered under its own manager id so the manager, the evidence and the console
  /// name the tennis policy.  Non-null only when the loaded export declares the `ball_pos` term.
  StandingRunner *tennis_runner_{nullptr};
  TrackingRunner *tracking_runner_{nullptr};
  VendorRunner *vendor_runner_{nullptr};
  JointDefaultRunner *joint_default_runner_{nullptr};
  VaeRunner *vae_runner_{nullptr};
  DiffusionRunner *diffusion_runner_{nullptr};
  FlowRunner *flow_runner_{nullptr};
  JointPoseRunner *joint_pose_runner_{nullptr};

  /// The operator velocity intent (`command.twist`), created once and shared by every velocity
  /// runner this launch adopts, so a policy switch mid-run keeps a held key.  It is never null
  /// after adoption: an absent block resolves to the zero source.
  std::shared_ptr<x2::d5::TwistCommandSource> twist_command_source_;
  /// Non-null only when `command.twist.source` is "keyboard": the console byte path feeds this
  /// instance, and it is the same object the runners read.
  std::shared_ptr<x2::d5::KeyboardTwistSource> keyboard_twist_source_;
  /// Create `twist_command_source_` from the config.  Idempotent: the first adoption wins, which
  /// is what makes the source outlive a policy handover.
  void ConfigureTwistCommandSource();

  // Evidence: bounded per-tick runner-input cache and its lock. BuildManagerObservation writes
  // one entry per lane during the tick; TickManager reads it after the tick to build the coherent
  // evidence bundle for the owner the manager actually committed.
  mutable std::mutex   manager_evidence_mutex_;
  ManagerEvidenceCache manager_evidence_cache_;

  mutable std::mutex manager_observation_mutex_;
  Observation manager_vae_observation_;
  Observation manager_diffusion_observation_;
  bool manager_vae_observation_valid_{false};
  bool manager_diffusion_observation_valid_{false};
  // Reason the last per-tick diffusion observation build failed, if any.  Guarded by
  // manager_observation_mutex_.  Diagnostic only: it never changes what is submitted.
  std::string manager_diffusion_observation_error_;
  // True from the moment a D5 warm request is accepted until the manager commits the D5 lane.
  // Used only to bound the once-per-second D5 diagnostic line.
  std::atomic<bool> diffusion_warm_pending_{false};

  // Model + adapter.
  std::shared_ptr<Ort::Env>     ort_env_;
  std::unique_ptr<Ort::Session> ort_session_;
  std::vector<std::string>      ort_input_names_;
  std::vector<std::string>      ort_output_names_;
  PolicyMetadata                metadata_;
  // Serialized while the checked sessions are still owned by LoadedPolicy. These records
  // become the evidence manifest's declared contracts; they are not regenerated from a
  // path after startup validation.
  std::string                   standing_policy_contract_json_;
  std::string                   selected_policy_contract_json_;
  std::vector<std::string>      optional_policy_contract_jsons_;
  std::string                   standing_policy_model_sha256_;
  // The alternative export for the 'a'+3 standing lane, loaded only when the config declares
  // `standing_policy`.  It replaces `ort_session_`/`metadata_` in that ONE lane: this export has a
  // different observation width (102, six terms) and action width (31, every joint) from the
  // tennis export in `policy`, so it keeps its own session, metadata and input/output names.
  std::unique_ptr<Ort::Session> standing_export_session_;
  PolicyMetadata                standing_export_metadata_;
  std::string                   standing_export_input_name_;
  std::string                   standing_export_output_name_;
  std::string                   standing_export_contract_json_;
  std::string                   standing_export_model_sha256_;
  bool                          standing_export_configured_{false};
  std::string                   selected_policy_model_sha256_;
  std::string                   tracking_policy_contract_json_;
  std::string                   tracking_policy_model_sha256_;
  std::string                   vendor_policy_contract_json_;
  std::string                   vendor_policy_model_sha256_;


  // and pipeline parameters. Loaded and validated at startup when configured; the keyboard
  // 'a'+'4' engages it (placeholder gains: standing commissioning parameters).
  bool                           tracking_configured_{false};
  std::unique_ptr<Ort::Session>  tracking_session_;
  std::vector<std::string>       tracking_input_names_;
  std::vector<std::string>       tracking_output_names_;
  std::string                    tracking_input_name_;        // "obs"
  std::string                    tracking_time_step_name_;    // "time_step"
  PolicyMetadata                 tracking_metadata_;
  TrackingAdapter                tracking_adapter_;
  // Serializes every tracking_adapter_ call: the request threads run BeginTracking /
  // HoldReference at engagement while the control loop runs UpdateReference /
  // BuildObservation every cycle (the reference state would otherwise tear mid-observation).
  mutable std::mutex              tracking_adapter_mutex_;
  JointCommandPipeline::Params   tracking_pipeline_params_;
  std::vector<std::string>       tracking_body_names_;
  long long                      tracking_ref_seq_{-1};       // last reference consumed

  // Optional VAE tracking lane: a named v2 bundle (encoder + decoder + preloaded motion
  // table). Both graphs run only in the 50 Hz inference worker.
  bool vae_configured_{false};
  std::unique_ptr<Ort::Session> vae_encoder_session_;
  std::unique_ptr<Ort::Session> vae_decoder_session_;
  VaeBundlePayload vae_bundle_;
  /// The motion table of the member this engagement plays. A copy of the selected member's
  /// motion is re-bound at every engagement; the bundle's member tables stay pristine.
  MotionReference vae_active_motion_;
  VaeTrackingAdapter vae_adapter_;
  PolicyMetadata vae_metadata_;
  JointCommandPipeline::Params vae_pipeline_params_;
  std::string vae_policy_contract_json_;
  std::string vae_policy_model_sha256_;
  std::string vae_policy_name_;
  // Serializes every vae_adapter_/MotionReference access: the control loop builds a request
  // from one sensor snapshot and accepts results, while the keyboard thread begins and
  // invalidates engagements.
  mutable std::mutex vae_adapter_mutex_;
  VaeStepClock vae_step_clock_;        // guarded by vae_adapter_mutex_
  long long vae_last_request_us_{0};   // guarded by vae_adapter_mutex_
  // Request handed to the inference worker; the worker copies it and clears the flag under
  // obs_mutex_, so both graphs consume the fields of that one object.
  VaeInferenceRequest vae_pending_request_;
  bool vae_request_pending_{false};
  // Reference hold armed at engagement for the simulation settle window (inert otherwise).
  std::atomic<bool> vae_reference_hold_{false};
  // Observe-only diagnostic session (selected VAE with --observe-only).
  bool vae_diagnostic_started_{false};
  // Diagnostic trace throttle: the 500 Hz repeat of an accepted step is reported once.
  bool vae_duplicate_trace_pending_{false};

  // Optional D5 plan lane (config sim.diffusion + a named diffusion_tracking or flow_tracking
  // bundle). The lane owns the frozen bootstrap encoder/decoder, the reference motion, the
  // planner worker and the simulator snapshot reader; the controller keeps command ownership and
  // the existing gains/blends/watchdogs.  This flag is set for both D5 families; the selected
  // bundle family chooses the manager runner identity.
  bool                                  diffusion_configured_{false};
  std::unique_ptr<DiffusionControllerLane> diffusion_lane_;
  /// The verified closure is retained for the whole process: the lane itself is rebuildable
  /// after a reset or switch, and the worker reads the denoiser asset path from it.
  x2::d5::DiffusionBundlePayload        diffusion_payload_;
  DiffusionLaneConfig                   diffusion_lane_config_;
  std::vector<std::unique_ptr<DiffusionControllerLane>> diffusion_retired_lanes_;
  PolicyMetadata                        diffusion_metadata_;
  JointCommandPipeline::Params          diffusion_pipeline_params_;
  std::string                           diffusion_policy_name_;
  std::string                           diffusion_policy_contract_json_;
  std::string                           diffusion_policy_model_sha256_;
  /// True while the bootstrap reference path drives the command (a+7 up to the frozen eight-pair
  /// prefix). The owner thread clears it when the prefix completes: nothing may keep executing an
  /// unrecorded reference command.
  std::atomic<bool>                     diffusion_reference_active_{false};
  /// Queued a+7/a+8 lifecycle request. The keyboard thread only sets this; the 50 Hz owner thread
  /// executes it. The lane's own guidance selection distinguishes the guided a+8 preparation from
  /// the unguided a+7 one, so the queue carries no mode payload.
  std::atomic<x2::d5::DiffusionStartupRequest> diffusion_request_{
      x2::d5::DiffusionStartupRequest::NONE};
  /// a+9 console state: the keyboard half of the root-velocity engagement.  While prepared,
  /// `w`/`a`/`s`/`d` are modal and `velocity_guidance_direction_` is the goal the engagement
  /// carries.  Both are cleared by every stop, policy handover and reset.
  std::atomic<bool> velocity_guidance_prepared_{false};
  /// Direction the owner thread last forwarded to the installed engagement (an `int` copy of the
  /// enum, -1 when none).  Owner-thread only, so the console never reads or writes it.
  int velocity_guidance_forwarded_{-1};
  /// The engagement's evidence as the owner thread last read it.  The owner runtime is not thread
  /// safe, so the manifest writer (which also runs on the console thread) formats this cache and
  /// never calls into the runtime itself; the mutex guards the hand-off between the two threads.
  /// The cache survives a close on purpose: the manifest is written once, at Finalize, so a run's
  /// only chance to record the engagement's own measurements is the copy taken while it ran.
  x2::d5::DiffusionOwnerRuntime::VelocityEvidence velocity_guidance_evidence_;
  mutable std::mutex                    velocity_guidance_evidence_mutex_;
  /// Owner-thread only.  Last cached evidence that was published to the manifest, so a refresh
  /// publishes once per accepted plan (and once when the frame latches) instead of at 50 Hz.
  bool          velocity_guidance_published_{false};
  std::uint64_t velocity_guidance_published_plans_{0};
  bool          velocity_guidance_published_latched_{false};
  std::atomic<x2::d5::VelocityGuidanceDirection> velocity_guidance_direction_{
      x2::d5::VelocityGuidanceDirection::FORWARD};
  /// The verified guidance references of the selected bundle, in descriptor order, loaded once
  /// during adoption. The a+8 menu lists their display ids and a commit hands the selected table
  /// to the lane; empty for a bundle that declares none.
  std::vector<x2::d5::LoadedGuidanceReference> guidance_references_;
  /// True while the a+8 menu (not the VAE member menu) owns the shared menu buffer.
  bool                                  guidance_menu_{false};
  /// The guided endpoint handover is requested exactly once per engagement, like the existing
  /// recovery handover. Cleared when a guided preparation is admitted.
  std::atomic<bool>                     guidance_endpoint_handover_{false};
  /// Set once per engagement when the endpoint handover is deferred by the posture gate, so the
  /// deferral is reported once instead of every control cycle.
  /// Set once when a detected simulator reset has been handled: the lane is already stopped and
  /// the fail-closed latched-damping stop is already entered, so the 50 Hz owner path must not
  /// repeat the close/reap and the evidence report on every cycle.
  std::atomic<bool>                     diffusion_reset_handled_{false};
  /// 50 Hz control tick the D5 owner identity is anchored to (strictly increasing).
  std::atomic<x2::d5::SourceTick>       diffusion_control_tick_{0};
  /// Sequence number of the last inference result whose command receipt was applied.
  long long                             diffusion_receipt_seq_{-1};

  // Optional joint-pose family (a named joint_pose_tracking bundle).  One reference-free tracker
  // graph, one reference source and one runner; it has no lane and declares no measured-state
  // source, so there is no state-source or launch-mode gate here.
  bool                                   joint_pose_configured_{false};
  std::unique_ptr<Ort::Session>          joint_pose_tracker_session_;
  x2::joint_pose::JointPoseBundlePayload joint_pose_payload_;
  PolicyMetadata                         joint_pose_metadata_;
  AnchorContract                         joint_pose_anchor_contract_;
  JointCommandPipeline::Params           joint_pose_pipeline_params_;
  std::string                            joint_pose_policy_name_;
  std::string                            joint_pose_policy_contract_json_;
  std::string                            joint_pose_policy_model_sha256_;

  // Optional SDK vendor tracking policy (config `vendor_tracking_policy`): its ONNX is
  // paired with the SDK motion_control.yaml because it carries no custom ONNX metadata.
  bool                           vendor_tracking_configured_{false};
  std::unique_ptr<Ort::Session>  vendor_tracking_session_;
  std::string                    vendor_tracking_input_name_;
  std::string                    vendor_tracking_time_step_name_;
  PolicyMetadata                 vendor_tracking_metadata_;
  VendorTrackingAdapter          vendor_tracking_adapter_;
  mutable std::mutex             vendor_tracking_adapter_mutex_;
  JointCommandPipeline::Params   vendor_tracking_pipeline_params_;
  long long                      vendor_tracking_ref_seq_{-1};
  int                            vendor_tracking_end_frame_{0};
  int                            vendor_tracking_warmup_frames_{0};
  // Motion clock snapshot handed to the inference worker with the observation.
  double                         time_step_snapshot_{0.0};
  // Evidence obs field width: max(VelocityObservationWidth, TrackingObsSize) so a run mixing both
  // policies keeps a stable CSV schema (tracking obs is 164, standing 102 or 105 with the tennis
  // ball term).
  long long                      max_obs_size_{0};

  // Measured native profile (Stage A). Loaded when the config asks for measured sources;
  // command mode refuses to start if it is missing or does not cover every policy joint.
  NativeProfile                           native_profile_;
  std::map<std::string, double>           damping_gains_;    // per joint Kd; empty = constants
  std::map<std::string, double>           damping_stiffness_;// per joint Kp (0 in the profile)
  void                                    LoadNativeProfileIfNeeded();
  VelocityAdapter               adapter_;
  std::string                   ort_input_name_;
  std::string                   ort_output_name_;
  // Latest accepted raw action, written only by the control loop.
  std::mutex                    action_mutex_;
  Eigen::VectorXf               latest_raw_action_;
  bool                          latest_raw_action_valid_{false};

  // Joint tables: metadata order <-> group arrays.
  std::vector<std::string> metadata_joints_;             // 31, action order
  std::vector<int>         group_offsets_;               // per group, first index in metadata order
  std::vector<std::vector<std::string>> group_names_;    // per group, names in metadata order
  std::vector<std::string> group_order_;                 // {"arm","head","leg","waist"}
  std::map<std::string, JointArea> name_to_area_;
  /// Joint name -> sensor stream index (0..3), filled once by BuildJointTables. Read-only after
  /// startup, so CopyJoint() may look it up from any thread without a lock of its own.
  std::map<std::string, std::size_t> joint_stream_by_name_;

  // State: one lock per sensor stream, so a callback waits only for a reader of ITS OWN stream.
  // Before this, one mutex covered all six streams and a 31-joint reader postponed every writer,
  // including the IMU's watchdog mark (the mark is written after the lock is taken).
  //
  // Index = ReceiveTopic: 0..3 joint groups (arm, head, leg, waist), 4 = pelvis IMU
  // (/aima/hal/imu/torso), 5 = chest IMU.  A writer takes only its own stream.  A reader takes
  // ONE lock at a time, copies, and releases: never hold two of these.
  static constexpr std::size_t kSensorJointStreams = 4;
  static constexpr std::size_t kTorsoImuStream     = 4;
  static constexpr std::size_t kChestImuStream     = 5;
  static constexpr std::size_t kSensorStreamCount  = 6;
  mutable std::array<std::mutex, kSensorStreamCount>     sensor_stream_mutex_;
  std::array<std::map<std::string, JointSample>, kSensorJointStreams> sensor_joints_;
  SensorImu                  sensor_torso_imu_;
  SensorImu                  sensor_chest_imu_;
  std::atomic<long long>     last_joy_us_{0};

  // Receive-path diagnostics of the HAL sensor callbacks.  Written only by the ROS executor
  // thread (the callbacks); read only by the control loop.  Evidence only: it never feeds the
  // watchdog decision and never changes a sensor value.
  x2_rl_deploy_controller::ReceiveDiagnostics receive_diag_;
  std::shared_ptr<x2_rl_deploy_controller::ReceiveDebug> receive_debug_;
  long long last_receive_diag_us_{0};             // control loop: last 1 Hz diagnostic line
  bool      receive_diag_latch_logged_{false};    // control loop: latch record captured once

  // Inference results (worker -> control loop).
  struct InferenceResult
  {
    // Coherent evidence for the accepted command: owner identity, generation, observation, raw
    // action, sequence and manager duration, all selected from ONE post-tick manager tick. The
    // recorder copies this bundle once under inference_mutex_ so no lock can split it.
    ManagerEvidenceBundle evidence;
    Eigen::VectorXf action;                  // raw action
    // Tracking reference tables from the same inference (worker fills when the tracking
    // branch ran): reference joint_pos/joint_vel at the inferred frame + body quaternion
    // table; the control loop feeds them to the tracking adapter once per sequence.
    Eigen::VectorXf ref_joint_pos;
    Eigen::VectorXf ref_joint_vel;
    Eigen::MatrixXf body_quat_w;             // [bodies, 4]
    bool            has_reference{false};
    ActivePolicy    policy{ActivePolicy::STANDING};
    unsigned long long engagement_generation{0};
    float           reference_lookup_input{0.0F};
    bool            has_reference_lookup_input{false};
    long long       seq{0};

    long long       created_us{0};
    double          inference_ms{0.0};
    bool            valid{false};
    // VAE lane: the immutable request this result was produced from. The control path
    // re-verifies these fields before commanding the action.
    bool            has_vae_request{false};
    std::string     vae_policy_id, vae_model_id, vae_contract_id;
    uint64_t        policy_step_token{0};
    int             reference_frame{-1};
    int64_t         vae_source_time_us{0};
    std::vector<float> vae_reference;
    std::vector<float> vae_conditioning;
    std::vector<float> vae_previous_action;
    std::vector<float> latent;
    // D5 lane: this result carries the identity the 500 Hz loop returns to the receipt mailbox.
    // `diffusion_kind` selects what the token means: 0 = produced bootstrap command token,
    // 1 = dispatched owner execution id. The 500 Hz loop never touches D5 history, the reference
    // clock or the owner runtime.
    bool                            has_diffusion_command{false};
    int                             diffusion_kind{0};
    std::uint64_t                   diffusion_token{0};
  };

  /// Command-path acceptance of one VAE inference result: re-verify identity, generation and
  /// policy-step token against the immutable request, advance the reference clock exactly once
  /// for a unique accepted step, and attribute the outcome in the diagnostic trace. Returns
  /// false when the result must not be commanded (the caller holds damping, exactly as for a
  /// missing matching inference). Declared after InferenceResult because it takes it by value.
  bool EvaluateVaeResult(const InferenceResult &result, VaeStepVerdict *verdict, std::string *error);

  std::mutex        inference_mutex_;
  InferenceResult   latest_inference_;
  long long         inference_seq_{0};

  // Which policy the observation/inference/pipeline are running (engagement switches it).
  std::atomic<ActivePolicy> active_policy_{ActivePolicy::STANDING};
  std::atomic<unsigned long long> engagement_generation_{0};
  ActivePolicy              sim_settle_policy_{ActivePolicy::STANDING};

  // Observation cache: the worker reads this snapshot prepared by the control loop.
  // mutable: the const query DiffusionSensorSnapshot() reads the published snapshot under this
  // lock, exactly like the other const observers below.
  mutable std::mutex obs_mutex_;
  Eigen::VectorXf    obs_snapshot_;
  // D5 lane: the same board values as obs_snapshot_, in the shape the reference/conditioning
  // builder consumes. One sensor read, one spelling of the measured vectors.
  VaeSensorSnapshot  obs_diffusion_sensor_{};
  bool               obs_diffusion_sensor_valid_{false};
  ActivePolicy       obs_policy_{ActivePolicy::STANDING};
  unsigned long long obs_engagement_generation_{0};
  bool               obs_valid_{false};
  std::string        obs_error_;

  // Previous accepted raw action (design section 4.4).
  Eigen::VectorXf    prev_action_;
  bool               prev_action_valid_{false};

  // Pipeline + safety. pipeline_mutex_ serializes every pipeline_ call: the control loop
  // owns it per cycle (Step / JointDefaultStep / BeginEngagement from requests), so a
  // mid-RL policy switch can Reset/Init the pipeline without tearing metadata under a
  // concurrent Step (the request threads run on the keyboard/joy executor).
  SafetySupervisor       safety_;
  JointCommandPipeline   pipeline_;
  CanonicalCommandTraceSink canonical_command_trace_;
  mutable std::mutex     pipeline_mutex_;
  JointCommandPipeline::Params params_;  // standing-policy pipeline parameters (metadata order)
  EvidenceLog            evidence_;
  InferenceTrace         inference_trace_;
  uint64_t               next_snapshot_id_{0};
  std::atomic<long long> accepted_action_seq_{-1};
  std::vector<rclcpp::Subscription<aimdk_msgs::msg::JointStateArray>::SharedPtr> joint_subs_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  // Watched by the safety watchdog only when a loaded policy resolves the torso IMU.
  bool requires_torso_imu_{false};
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr chest_imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr joy_sub_;
  // Measured root state (Stage A). Non-null only when the config declares
  // `hardware.root_state`; created with this node, exactly like the subscriptions above.
  std::unique_ptr<x2::d5::HardwareStateProvider> root_state_provider_;
  long long root_state_evidence_us_{0};
  // Tennis ball estimate (Stage 2a). Non-null only when the config declares
  // `hardware.ball_observation`; it feeds whichever ball term the export declares.  The source
  // never ages a value out: it reports the ages, and the term carries them to the actor.
  std::unique_ptr<x2::d5::BallSource> ball_provider_;
  /// The mocap frame self-check's limits, window, joint vectors and one-time-setup flag.
  x2::d5::MocapFrameCheckState mocap_frame_check_;
  /// Set by the console's 'c'; consumed by the next control tick, which opens the window.  An
  /// atomic because the keyboard runs on its own thread and never touches the window itself.
  std::atomic<bool> mocap_frame_check_request_{false};
  /// Measured joints for capture-time ball conversion (fed once per 50 Hz inference tick).
  x2::JointHistory joint_history_;
  long long ball_evidence_us_{0};
  // Observations built for a layout that declares a ball term while no estimate existed.  Written
  // by the inference thread, read by the control thread's 1 Hz evidence line, so it is atomic.
  std::atomic<std::uint64_t> ball_observations_without_estimate_{0};
  std::atomic<bool>          ball_missing_logged_{false};
  x2::BallJointMatchEvidence     ball_joint_match_;  // inference writes, 1 Hz evidence reads

  // Hardware measured world state (D5 hardware source).  The assembler owns the relative-height
  // origin and the propagated vertical velocity; the mutex serializes the D5 owner thread and
  // the preparation thread, because both read the same measured state through the lane.
  mutable std::mutex                        hardware_state_mutex_;
  x2::d5::HardwareWorldStateAssembler       hardware_world_state_;
  bool                                      hardware_state_failed_{false};
  std::string                               hardware_state_failure_reason_;
  /// True when the selected D5 bundle takes its measured state from `hardware.root_state`.
  bool                                      diffusion_hardware_state_{false};
  /// Standing-handover bookkeeping of the current engagement: one-shot consumption (only an
  /// ACCEPTED request) plus the bounded-retry counters.  Owner thread only.
  HardwareStateHandoverGate                 hardware_state_handover_gate_;
  /// Preparation-cancel retry bookkeeping: the cancel is not a handover, so it never consumes the
  /// standing one-shot; this gate only bounds its retry rate and counts the attempts.  Owner thread
  /// only.
  HardwareStateHandoverGate                 hardware_state_cancel_gate_;
  /// Throttle of the hardware-state log line, microseconds on the local monotonic clock.
  long long                                 hardware_state_log_us_{0};

  // Operator menu state (keyboard thread only; HandleKey and HandleMenuKey are serialized).
  // The VAE member picker (a+4/a+6) and the D5 guidance reference picker (a+8) share this one
  // buffer and differ only in the commit target and in the byte table that fills it.
  bool      menu_open_{false};
  bool      menu_with_recovery_{false};
  std::string menu_buffer_;

  // Keyboard arm modifier ('a' then '3' within the arm window engages the policy).
  bool      arm_pending_{false};
  long long arm_pending_ms_{0};
  long long last_observed_seq_{-1};

  // Last published gains per joint (blend starts from these when RL engages).
  // Pipeline target per joint, as the lane produced it: the demand BEFORE the joint lock and the
  // torque ceiling rewrite the copy that is published, so `last_published_position_` is what the
  // actuator got.  Only PublishGroupCommands fills it, so an observe-only run, where no lane
  // publishes, leaves the evidence `tgt*` and `cmd_eff*` columns at 0.
  std::map<std::string, double> last_target_position_;
  // Evidence cadence throttle (one sample per inference interval in command mode).
  long long                     last_evidence_us_{0};
  // Last control-loop stale-set transition, by GROUP NAME only.  The comparison must not use
  // the ages: StaleNonCriticalGroups returns a growing age_ms for an unchanged stale set, so an
  // age comparison writes one evidence event per control cycle.  Names are the set identity;
  // the ages are reported in the event detail at each transition.
  std::vector<std::string> last_stale_noncritical_groups_;
  std::map<std::string, double> last_published_position_;
  std::map<std::string, double> last_published_stiffness_;
  std::map<std::string, double> last_published_damping_;
  bool               have_published_{false};

  // Mode.
  std::atomic<Mode>  mode_{Mode::OBSERVE_ONLY};
  Mode               mode_last_{Mode::OBSERVE_ONLY};
  bool               jd_requested_running_{false};  // trajectory in progress
  long long          jd_complete_us_{0};            // when the trajectory completed

  /// Runtime mode as a printable name (evidence/manifest).
  static const char *ModeName(Mode mode)
  {
    switch (mode) {
      case Mode::OBSERVE_ONLY:            return "OBSERVE_ONLY";
      case Mode::DAMPING:                 return "DAMPING";
      case Mode::JOINT_DEFAULT_TRANSITION: return "JOINT_DEFAULT_TRANSITION";
      case Mode::JOINT_DEFAULT_HOLD:      return "JOINT_DEFAULT_HOLD";
      case Mode::RL_BLEND:                return "RL_BLEND";
      case Mode::RL_ACTIVE:               return "RL_ACTIVE";
      case Mode::LATCHED_DAMPING:         return "LATCHED_DAMPING";
    }
    return "UNKNOWN";
  }

  // Threads.
  std::thread control_thread_;
  std::thread inference_thread_;
  std::thread keyboard_thread_;
  std::atomic<bool> running_{true};
  // Finalization runs once, after all runtime threads have stopped.
  std::atomic<bool> shutdown_done_{false};
  std::mutex        termios_mutex_;
  bool              termios_saved_{false};
  struct termios    orig_termios_{};

  // Publishers exist only in command mode (never in observe-only).
  std::map<std::string, rclcpp::Publisher<aimdk_msgs::msg::JointCommandArray>::SharedPtr> group_pubs_;

  // Bookkeeping for evidence/manifest.
  long long start_mono_us_{0};
  long long control_cycles_{0};
  double    inference_ms_avg_{0.0};
};
