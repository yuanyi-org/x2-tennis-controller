#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/ball_history.h"
#include "x2_rl_deploy_controller/ort_provider_config.h"
#include "x2_rl_deploy_controller/twist_command_source.h"

/**
 * @brief Hardware-only runtime configuration (config/hardware YAML).
 *
 * This schema carries values that describe THIS robot and the standing-commissioning
 * release. It never contains simulator paths: Load() rejects any value that points into
 * the simulator workspace, so a hardware launch cannot silently pick up sim settings.
 *
 * Provenance matters, and the schema can tell measured values from constants:
 *   - `damping.source: native_profile` and `joint_default.gain_source: native_profile` use
 *     the measured native capture (config/hardware/x2_native_profile.yaml, Stage A).
 *   - the `constants` / `policy_metadata_scaled` alternatives are unmeasured fallbacks and
 *     require command.acknowledge_unmeasured_profiles=true before command mode starts.
 * Every block keeps a provenance string either way.
 */
struct HardwareConfig
{
  struct Robot
  {
    std::string firmware;
    std::string aimdk_version;
  } robot;

  /// Launch mode this configuration is for: "hardware" or "simulation", empty when the file does
  /// not declare one.  A launch may omit the mode flag entirely and take it from here, which is
  /// what start_controller.sh does: every parameter of a run then lives in ONE file.  A mode flag
  /// on the command line must agree with this value, so one configuration can never be launched
  /// in a mode it does not describe.  `--observe-only` is a safety mode, not a launch mode, and
  /// stays on the command line; it requires a hardware configuration.
  std::string launch_mode;

  /// Controller debug writers, from this file instead of the environment.  `debug_declared` is
  /// false when the file does not name the key: the environment then decides, as before.  When it
  /// is true the file decides, and the controller sets the same switch (`X2_DEBUG`) the environment
  /// would, so an operator run needs no environment variable and two runs differ by one file.
  bool debug{false};
  bool debug_declared{false};

  struct Policy
  {
    std::string adapter{"velocity"};
    // Resolved relative to the config file's directory when not absolute.
    std::string path;
    std::string expect_input{"obs"};
    std::string expect_output{"actions"};
    // The exported training kp/kd, undiminished.  The 0.7 commissioning derate is retired: the
    // tracking model diverged on the robot at 0.7 while 1.0 stays inside the trained range.
    double gain_multiplier{1.0};

    // Motion clock for the tracking adapter (placeholder values until calibration).
    struct Motion
    {
      double start_frame{0.0};      // motion frame at engagement
      double frames_per_tick{1.0};  // frames advanced per policy tick (50 Hz motion)
    } motion;
  } policy;

  // Optional second policy: the motion-tracking adapter ('a' then '4' at runtime). When
  // present it must load and validate, otherwise the runtime refuses to start. Uses the
  // standing policy's gain/limit parameters as placeholders until calibrated.
  // Optional override for the standing lane ('a' then '3').  A tennis configuration points
  // `policy` at the tennis export, because the tennis family IS the velocity family with a ball
  // term and 'a' then 't' engages that same session; this slot then lets the operator stand up
  // with an ordinary standing export first.  Absent (empty path) means 'a'+3 uses `policy`, so
  // every configuration that does not declare it is unchanged.  It must be a plain standing
  // export: no ball term, and every joint commanded.
  struct StandingOverridePolicy : public Policy
  {
    bool configured{false};
  } standing_policy;

  struct TrackingPolicy : public Policy
  {
  } tracking;

  // SDK vendor motion policy ('a' then '5'), accepted only in a sim configuration.
  // Its ONNX does not embed policy metadata: vendor_config is the exact SDK
  // motion_control.yaml from which the adapter reads the 29-joint contract.
  struct VendorTrackingPolicy : public Policy
  {
    std::string vendor_config;
  } vendor_tracking;

  // Measured native profile (Stage A capture). Resolved against the config file's directory.
  struct Profile
  {
    std::string path{"x2_native_profile.yaml"};
  } profile;

  struct Command
  {
    int publish_hz{500};
    int inference_hz{50};
    // Required true for command mode while the damping/joint-default profiles are
    // unmeasured constants. Observe-only does not check this.
    bool acknowledge_unmeasured_profiles{false};
    // `command.twist`: the operator velocity intent both velocity families read.  `source` names
    // the only writer of that intent: "zero" (the absent-block default, identical to a launch
    // from before the seam existed) or "keyboard" (the console's arrow keys).  The key values and
    // hold windows are the keyboard source's own declaration, so the file fills that struct
    // directly and the config cannot drift from the adapter.
    std::string                 twist_source{"zero"};
    x2::d5::KeyboardTwistConfig twist;
  } command;

  // Latched-damping command values.
  //   source: native_profile -> per-joint measured Kd, stiffness 0, position 0 (the
  //           vendor's own DAMPING_DEFAULT command).
  //   source: constants      -> the uniform fallback below (unmeasured).
  struct Damping
  {
    double      stiffness{0.0};
    double      damping{5.0};
    std::string source{"constants"};
    std::string provenance;
  } damping;

  // JOINT_DEFAULT: minimum-jerk transition from measured positions to the pose selected by
  // pose_source, held afterwards.
  //   gain_source: native_profile           -> measured JOINT_DEFAULT kp/kd per joint.
  //   gain_source: policy_metadata_scaled   -> exported kp/kd x policy.gain_multiplier
  //                                            (unmeasured; the native JD/standing gains
  //                                            fall outside the policy's trained PD band).
  //   pose_source: policy_metadata          -> the policy's exported default pose (so the RL
  //                                            observation starts near nominal).
  //   pose_source: native_joint_default     -> the vendor's measured JOINT_DEFAULT pose.
  struct JointDefault
  {
    double      min_duration_s{3.0};
    std::string gain_source{"policy_metadata_scaled"};
    std::string pose_source{"policy_metadata"};
    /// Hold target, per joint name, in radians.  Required when pose_source is "config": every
    /// policy joint must be present, because a hold pose with silent fallbacks is impossible to
    /// audit.  The operator owns this pose: it is the one place a carry pose can be tuned without
    /// re-exporting the policy.
    std::map<std::string, double> pose;
  } joint_default;

  // Operator joint lock.  A locked joint is one whose measurement must not reach the policy and
  // must not drive a position loop: a dead encoder, a stuck channel, or a joint the task does not
  // need.  The policy reads the locked angle instead of the sensor and zero velocity, and the
  // joint is commanded in damping only - stiffness 0, damping from the active lane - so a lying
  // position cannot push it into a stop.
  //   joint_lock:
  //     head_yaw_joint: 0.276
  // Absent or empty means no joint is locked, which is bit-identical to a build without the key.
  struct JointLock
  {
    /// Locked angle per joint name, radians.  Every name must be a joint of the loaded export.
    std::map<std::string, double> angle;
  } joint_lock;

  // Optional actuator torque ceiling.  The training plant clamps every actuator to its URDF effort
  // limit on every 1 ms physics step; the HAL clamps nothing, so a policy can demand far more
  // torque than the motor has (measured: 141 N.m asked of a 24 N.m right shoulder yaw).  Position
  // with kp and kd is the only channel this controller publishes, so the ceiling is enforced as a
  // projection of the position target (command_composition.h:ApplyTorqueLimit), in every mode.
  //
  // The nominal N.m values are the robot model's (`robot_model.h`); this block carries ratios only,
  // so one number scales the same joint on the robot and in the plant:
  //   torque_limit:
  //     default: 1.0                              # every joint not named under joints
  //     joints: {right_shoulder_yaw_joint: 0.5}   # resolved limit = 0.5 x 24 N.m
  // A missing block is ratio 1.0 everywhere, i.e. the full nominal limit, which is what the plant
  // enforces.  An unknown joint name is a load error, because a misspelt override would leave the
  // joint at the default and look applied; a ratio outside [0, 1.5] is clamped and reported;
  // `limit_nm` is the resolved nominal x ratio for every joint and is the only value the command
  // path reads.  The ratio can therefore only move a joint below 1.5x its rating: a nominal that
  // is too small for the joint is fixed in `robot_model.h`, not here.  Head pitch is the one such
  // suspect rating (0.6 N.m): the vendor's measured STAND_DEFAULT gain for it (kp 10, kd 0.8)
  // saturates at 0.06 rad of error, which mjlab's training table records as the same contradiction.
  struct TorqueLimit
  {
    double                        default_ratio{1.0};
    /// The overrides, as the file stated them.  Reported in the evidence manifest.
    std::map<std::string, double> ratio;
    /// Resolved ceiling per joint name, N.m: nominal effort limit x effective ratio.
    std::map<std::string, double> limit_nm;
  } torque_limit;

  struct Limits
  {
    // "robot_model": the robot_model.h table (same values the simulator path clamps to).
    std::string source{"robot_model"};
  } limits;

  struct Safety
  {
    /// Timeout for a CHECKED balance-critical group (leg, waist, pelvis IMU).  The robot stops when
    /// one of them goes silent for longer than this.
    int sensor_timeout_ms{100};
    /// Reporting tolerance for a group in non_critical_sensor_groups (upper body).  Reporting only:
    /// a stale non-critical group never latches, whatever this value is.
    int non_critical_sensor_timeout_ms{500};
    int action_timeout_ms{100};
    int loop_gap_latch_ms{100};
    int joy_timeout_ms{1000};
    int arm_window_ms{2000};
    // Policy-switch gate (RL_ACTIVE standing <-> tracking, keyboard a+3 <-> a+4): the
    // robot must be near-still. Angular: torso IMU gyro norm (rad/s). Joint: max absolute
    // leg-joint velocity (hip/knee/ankle, rad/s) — the "not stepping" proxy, since no
    // live body linear-velocity source exists in Develop_MC.
    double switch_ang_vel_max{0.1};
    double switch_joint_vel_max{0.3};
    // Engagement blend for a mid-RL policy switch (s). The initial JD->RL engagement
    // keeps the pipeline default (0.5 s); a switch starts near-still so the pose/target
    // deltas are small and a long blend only fights the new policy.
    double switch_blend_s{0.1};

    // Upper-body sensor groups whose staleness is reported but never latches. Leg,
    // waist and the pelvis IMU are always balance-critical and rejected here.
    // arm and chest_imu are the non-critical groups: an upper-body sensor timeout must not drop
    // the robot via a damping latch (design §10).
    std::vector<std::string> non_critical_sensor_groups;

    // Groups the watchdog does not check at all. The head is the canonical case: it is not used
    // for balance, so its silence must neither latch nor report.  Leg, waist and the pelvis IMU
    // can never be listed here.
    std::vector<std::string> unmonitored_sensor_groups;

    // Pelvis fall watchdog (RL modes only). Tilt is the angle between the body z-axis
    // and world z. JOINT_DEFAULT is exempt: rigging/manual placement legitimately
    // tilts the robot far beyond the limit.
    double tilt_limit_deg{60.0};
    int    tilt_sustain_ms{500};

    // Target slew limit for the TENNIS family only (rad/s per joint).  The tennis runner is the
    // one lane that consumes it; every other lane leaves `max_rad_s` at 0 and keeps the
    // unclamped-target behaviour recorded in commit 6ce2200, where a validated policy's landing
    // motion reached 24 rad/s.  The racket arm is exempt because it is the joint group that has
    // to move quickly to juggle.  Bounds the COMMANDED target, not the measured joint speed.
    struct TennisJointRateLimit
    {
      double                   max_rad_s{0.0};
      std::vector<std::string> exempt_joints;
    } tennis_joint_rate_limit;
  } safety;

  // OPTIONAL simulation wrapper block (sim-only; absent in every robot config). When
  // present the runtime enables the sim hooks: the one-shot harness release after the
  // first aligned RL engagement, and the post-release reference settle hold. The
  // controller core behavior is otherwise identical to the robot path — that is the
  // point: a harness rehearsal in the simulator exercises the deployed controller.
  // (sim2sim unification.)
  struct Sim
  {
    bool configured{false};
    bool release_harness{false};
    std::string ctrl_file{"/tmp/x2_hook_ctrl"};
    // The tennis ball's world weld is a SEPARATE latch in the bandhook shim: the band release does
    // not clear it.  `on_engage` writes both commands at the first accepted RL step, which is the
    // coupling every launch had before the ball could be held; `key` writes only the band release
    // and leaves the ball to the console key below; `never` leaves the weld closed for the whole
    // launch.  A model with no `ball_hold` equality ignores the command either way.
    enum class BallRelease { ON_ENGAGE, KEY, NEVER };
    BallRelease ball_release{BallRelease::ON_ENGAGE};
    /// The console byte that drops the ball when `ball_release` is `KEY`.  Stored as the byte
    /// itself because that is what the keyboard loop hands over; the parser validates it.
    char ball_release_key{'r'};
    // Hold the motion reference on its start frame for this long after the harness
    // release, so the bands stop carrying the robot before the clip advances (the
    // released robot drops out of the harness during this window). 0 disables.
    double settle_s{1.0};

    // OPTIONAL tennis motion -> zero-velocity recovery (automatic handover).
    // Simulation-only: rejected outside sim.configured. When enabled, the disturbance-
    // trained velocity policy runs in shadow during tracking, then automatically
    // assumes command ownership when the motion clock reaches the end of the embedded
    // motion table. The endpoint is AUTO-DETECTED at launch by probing the ONNX model
    // for the first time_step where the reference output stops changing (the graph
    // clamps to the final frame). No per-model config is required.
    //
    // keyboard 'a'+'6' arms recovery on the active tracking engagement (recommended).
    // `sim.recovery.enabled: true` arms it automatically on every tracking engagement
    // (for the automated simulation path). `early_frame` and `blend_s` are optional
    // experiment overrides; 0 uses the detected endpoint / direct switch.
    struct Recovery
    {
      bool enabled{false};   // auto-arm on every tracking engagement
      double early_frame{0.0};  // optional earlier switch (0 = use detected endpoint)
      double blend_s{0.0};      // optional physical target/gain blend (0 = direct)
    } recovery;
  } sim;


  /// Which producer a `hardware.ball_observation` block selects.  `kStereo` is the camera contract
  /// below and the behaviour of every config that does not name a source; `kMocap` replaces the
  /// camera subscription with the motion-capture relay and declares its samples already in the
  /// pelvis body frame.  Nothing outside the source branches on this value: both hand their samples
  /// to one accepted-sample store, so the observation terms, the engagement gate and the evidence
  /// line are identical.
  enum class BallSourceKind { kStereo, kMocap };

  // OPTIONAL ball-estimate block (`hardware.ball_observation`).  It declares that an external
  // process produces the tennis ball position - the camera estimator on a
  // geometry_msgs/msg/PointStamped topic (the default), or the motion-capture relay on
  // std_msgs/msg/String - and the runtime then subscribes to it and keeps the newest valid sample.
  // Absent in every existing config: without the block nothing is subscribed and no launch changes.
  // The declaration enables no policy by itself; the tennis family keeps its own engagement gate.
  //
  // There is deliberately NO age or timeout key.  The ball estimate is reused indefinitely: it is
  // not safety critical, and perception runs at about 19 Hz against a 50 Hz policy, so most ticks
  // must serve the previous sample by construction.  See `ball_observation_provider.h`.
  struct BallObservation
  {
    bool        configured{false};
    /// The producer this block selects.  An absent `source` key means stereo, which is exactly the
    /// behaviour every existing config had.
    BallSourceKind source{BallSourceKind::kStereo};
    /// The STEREO topic.  `source: mocap` refuses it rather than ignoring it: the relay topic lives
    /// under `mocap:`, so a leftover camera topic here cannot look wired.
    std::string topic{"/x2/tennis/ball_camera"};
    // True: a consumer that gates on the ball estimate (the tennis policy family, stage 2) must
    // refuse to engage until one valid estimate has arrived.  Parsed and defaulted here; stage 1
    // wires nothing to it, and the provider itself never refuses a read because of it.
    bool        require_ready{true};
    // True: also emit a once-per-second `joint_history` evidence event with the measured-joint
    // ring's fill level, span and counters.  The capture-time conversion itself is always on; this
    // key only adds the detailed line, and it is off by default so an existing launch is unchanged.
    bool        log_joint_history{false};
    // The ball history the policy is served.  `kLatestThree` is the three most recently accepted
    // samples, `kSpaced` is latest / <= -60 ms / <= -120 ms.  This is a property of the BLOCK, not
    // of `mocap:`: both sources fill the same `BallSampleStore`, so one selector covers both lanes
    // and a run cannot compare histories without the manifest saying which one it used.
    x2::d5::BallHistoryMode history{x2::d5::BallHistoryMode::kLatestThree};

    /// The motion-capture sub-block: read only when `source` is `kMocap`, and refused when it is
    /// present under any other source.  The fields mirror `x2::d5::MocapBallConfig` field for field;
    /// they are spelled out here rather than included so this schema header stays free of Eigen, and
    /// `MocapBallConfigFrom` is the one mapping between the two spellings.
    ///
    /// NONE of the measured fields has a code default.  The rotation, the translation and the two
    /// body names belong to one robot at one marker mounting, and a default would be a silently
    /// wrong measurement; the parser refuses a `mocap:` block that omits any of them.
    struct MocapBall
    {
      std::string           topic{"/optitrack/frames"};
      std::string           robot_body;   ///< the rigid body bolted to the pelvis
      std::string           ball_body;    ///< the rigid body on the ball
      double                capture_offset_s{0.0};
      std::array<double, 3> rotation_body_to_pelvis_rpy_deg{};
      std::array<double, 3> translation_body_origin_in_pelvis_m{};
      /// The three-slot selector.  Absent means `latest`, the shipped latest-three behaviour; the
      /// simulation A/B profile sets `spaced`.  This is not a measured field, so it has a default.
      x2::d5::BallHistoryMode history{x2::d5::BallHistoryMode::kLatestThree};

      /// Operator-triggered self-check of the transform above (`mocap_frame_check.h`).  Every key
      /// is optional and the defaults are the shipped limits, so a block that omits `frame_check:`
      /// keeps the check available with those limits.  Nothing is measured until the operator
      /// presses 'c' in the a+3 lane; the check never changes a mode or a command, and the parser
      /// refuses a malformed or out-of-range value here, at load, not at tick rate.
      struct FrameCheck
      {
        bool  enabled{true};
        float rest_joint_speed_rad_s{0.1F};
        float max_normal_deg{1.0F};
        float max_offset_mm{10.0F};
        float max_sole_spread_deg{2.0F};
        float expected_floor_offset_m{0.01008F};
        float measure_duration_s{1.0F};
        int   max_pose_age_ms{100};
      } frame_check;
    } mocap;
  } ball_observation;

  // OPTIONAL joint-pose denoiser block (`joint_pose` in the YAML).  It carries the ONNX Runtime
  // execution provider for the 68-channel joint-pose flow denoiser, and nothing else.  The
  // provider is a controller-config value, not a bundle value, exactly as
  // `ort_provider_config.h` states.
  //
  // The block is top-level because a joint-pose bundle needs no measured-state source, so its
  // provider must also be settable in a simulation launch.  An absent block leaves the provider
  // at the CPU default, which is exactly the behaviour before this block existed.
  struct JointPose
  {
    OrtExecutionProviderConfig execution_provider;
    bool configured{false};
  } joint_pose;


  struct Evidence
  {
    std::string dir{"logs/hardware_runs"};
    double      ring_buffer_s{5.0};
  } evidence;

  struct DiagnosticTrace
  {
    // Exact inference tracing is deliberately opt-in; ordinary evidence remains unchanged.
    bool enabled{false};
    std::string directory{"logs/inference_traces"};
    int queue_capacity{256};
  } diagnostic_trace;

  // Optional named-policy store root. Relative values are anchored to config_dir, never
  // to the launching shell. An empty value uses config_dir/../rl_model.
  struct PolicyStore
  {
    std::string directory;
  } policy_store;

  // Directory of the config file; policy paths are resolved against it.
  std::string config_dir;
  // The file the values were loaded from (for the manifest).
  std::string config_path;
};

/**
 * @brief Parsed hardware config plus every validation problem found.
 */
struct HardwareConfigLoad
{
  HardwareConfig           config;
  std::vector<std::string> errors;
  std::vector<std::string> warnings;
};

/// Parse base configuration values without requiring any policy asset to exist. Named
/// selection uses this before resolving its one effective experimental asset, so an unused
/// legacy path cannot block it.
bool LoadHardwareConfigBase(const std::string &path, HardwareConfigLoad *out);

/// Validate all legacy configured policy paths (standing, local tracking, vendor tracking).
/// Kept separate from parsing because named selection intentionally does not need obsolete
/// configured experiment assets.
bool ValidateLegacyPolicyAssets(const HardwareConfig &cfg, std::vector<std::string> *errors);

/// Parse and validate a hardware YAML file for the legacy path. This preserves the original
/// behavior of requiring every configured legacy policy asset to exist.
bool LoadHardwareConfig(const std::string &path, HardwareConfigLoad *out);

/// True when the loaded config is allowed to enter command mode. A config whose damping and
/// joint-default values both come from the measured native profile needs no acknowledgement;
/// any block still on an unmeasured source requires
/// command.acknowledge_unmeasured_profiles. The error strings explain what is missing.
bool HardwareConfigAllowsCommand(const HardwareConfig &cfg, std::vector<std::string> *errors);

/// True when any block asks for the measured native profile (the caller must then load it
/// and verify joint coverage).
bool HardwareConfigNeedsNativeProfile(const HardwareConfig &cfg);
