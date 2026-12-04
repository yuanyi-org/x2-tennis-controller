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
    // OPTIONAL simulated-plant + measured-state mode (`measured_state: estimator`).  The plant is
    // still the vendor simulator, but the D5 world state is the MEASURED one: the estimator's
    // `/x2_root_state` subscription and the HAL sensors, exactly the path the robot runs.  This is
    // the only combination in which a simulation launch reads `hardware.root_state`.  It requires
    // `hardware.root_state` and `hardware.diffusion`, and it forbids a `sim.diffusion` snapshot
    // because that packet would be a second measured-state source.  Both refusal sites read this
    // flag, so the mode is never inferred and never resolved silently.
    bool measured_state_estimator{false};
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

    // OPTIONAL D5 diffusion state-provider block (`sim.diffusion`).  It exists only in a D5
    // simulation config: the `diffusion_tracking` family is hard-refused without it, and a
    // robot/default config therefore cannot select that family at all.  The snapshot path is
    // the shim's coherent read-only packet; the controller never estimates this state and
    // never reads the legacy ~20 Hz harness file.
    struct Diffusion
    {
      bool configured{false};
      std::string snapshot_path;      // required when the block is present
      std::string worker_executable;  // default: the planner worker next to this binary
      std::string request_channel;    // default: a private per-process unix socket path
      std::string segment_id{"d5_sim"};
      // The frozen 20-body contract order, declared explicitly.  The reader validates the body
      // names in the live packet against this list; an unresolved or reordered packet is
      // rejected instead of being silently accepted.
      std::vector<std::string> expected_bodies;
      // Optional explicit identity guards: when enabled, a mismatch is a hard refusal.
      bool require_model_identity{false};
      std::uint64_t expected_model_identity{0};
      bool require_trial_generation{false};
      std::uint64_t expected_trial_generation{0};
      /// Controller-selected provider for the D5 denoiser only.  The bundle backend remains
      /// cpu_ort; this value never changes the descriptor or the encoder/decoder provider.
      OrtExecutionProviderConfig execution_provider;
      /// Bound for the spawned planner worker to report READY at controller startup, in
      /// milliseconds.  The worker runs one discarded denoiser call before READY to pay the
      /// accelerator kernel compilation; on a device whose architecture has no shipped binary
      /// that compilation takes tens of seconds on the first machine that runs it.  The default
      /// keeps the historical 10 s bound for in-process CPU work.
      int planner_ready_timeout_ms{10000};
      // Closed-loop phase selection for the D5 lane.  True chooses the executed plan row from
      // the measured pose (forward-only local minimum of a weighted physical pose distance) and
      // labels each new request with the tick after the last executed row, so the guidance
      // reference follows the robot instead of the wall clock.  False keeps the legacy
      // open-loop tick mapping.  The three weights score the mean body offset (metres), the root
      // displacement (metres) and the root orientation difference (radians).
      bool phase_selection{false};
      double pose_error_body_weight{10.0};
      double pose_error_root_weight{1.0};
      double pose_error_orientation_weight{1.0};
      /// Shape of the closed-loop phase selection.  `phase_lead_rows` is how many frames the
      /// EXECUTED frame leads the frame the measurement matched: 1 is the historical behaviour, a
      /// larger value asks the robot for a pose further ahead.  `phase_search_back_rows` is how
      /// far before the phase reached the search starts: 1 is historical, a larger value lets the
      /// walk step back so a stall can recover.  Both are clamped to the plan horizon.
      int phase_lead_rows{1};
      int phase_search_back_rows{1};
      /// Control ticks the phase may stay parked before it is forced forward by one frame.  0
      /// disables the lock break, which keeps the historical behaviour.
      int phase_lock_break_ticks{0};
      /// Decode-only look-ahead: the plan row decoded by the owner is the scheduled row plus this
      /// many rows, clamped to the 32-row plan horizon.  0 keeps the historical behaviour.  The
      /// pose selection and the phase bookkeeping are unchanged.
      int decode_extra_lead_rows{0};
      /// Endpoint handover gate of the guided D5 lane.  At the clip endpoint the lane hands the
      /// command path to the standing policy; while the measured pelvis tilt exceeds this value
      /// the switch is deferred and the lane keeps its final reference hold.  180 (the default)
      /// never blocks, so an existing configuration behaves exactly as it did before.
      double endpoint_handover_tilt_deg{180.0};
      /// Emulated denoiser latency per plan request, in milliseconds, for a simulation latency
      /// study.  -1 means the file does not declare it and the worker's own environment
      /// (`X2_D5_DENOISE_DELAY_MS`) applies; 0 is the real path with no emulation.
      int denoise_delay_ms{-1};
      // History start for the D5 lane.  "reference_pairs" (default) keeps the frozen reference
      // roll-out: eight pairs must be committed on the command path before warmup.  "zero_fill"
      // seeds eight absent rows, so the lane never builds a reference command and never needs
      // command ownership before its first planned action.  "noise_k1000" is the same absent-row
      // start with the training fill: the eight rows carry the highest diffusion level instead of
      // the exact raw-zero token.  The value is echoed in the evidence.
      std::string history_init{"reference_pairs"};
      bool zero_fill_history{false};
      bool noise_fill_history{false};
      // Injected history: the eight past rows are encoded from the selected member's reference motion
      // instead of left absent.  Exclusive with the two starts above, because all three own rows
      // 0..7 of the same window.  The value and the resolved start frame are echoed in the evidence.
      bool history_injection{false};
      /// First reference frame of the injected history.  Frames `F..F+7` are the history and the plan
      /// starts at `F+8`.  The console can override it per engagement when the prompt lands; until then
      /// this is the only way to place the start frame.
      int history_start_frame{0};
      /// Trial B: the injected rows carry the guidance clip's own states instead of the measured
      /// engagement state.  Selected by `history_state_source: reference`.
      bool history_state_from_reference{false};
      /// The current row fed to the sampler carries the guidance clip's own state at the request's
      /// reference frame, on every control frame, instead of the measured pose.  Selected by
      /// `current_state_source: reference`.  Guided engagement only.
      bool current_state_from_reference{false};
      /// Absent-row noise fill (`history_init: init_noise_k1000`).  A row the lane has not yet
      /// replaced with a committed pair carries the highest diffusion level instead of the raw-zero
      /// token, and a row a real receipt filled stays the real history, so the history starts as
      /// noise and becomes real one frame at a time.  Distinct from `noise_fill_history`, which masks
      /// every past row on every request whatever it holds.
      bool noise_fill_absent{false};
      /// Plan chaining (`history_init: plan_chain`).  Rows 0..7 of a request after the first come
      /// from the previous accepted plan instead of a start mode.  `zero_fill_history` is also set
      /// because the first request of an engagement has no previous plan and carries the zero-fill
      /// history; `noise_fill_history`, `noise_fill_absent` and `history_injection` stay clear.
      bool plan_chaining{false};
      /// Blend weight of the chained current row (`clamp_ratio`).  Row 8 is `clamp_ratio * plan
      /// row + (1 - clamp_ratio) * measured`.  Valid range [0, 1); 1.0 is refused because a stalled
      /// phase match would then hold the previous plan as a fixed point.  Meaningful only with
      /// `plan_chaining`.
      double clamp_ratio{0.9};
      /// Rebase frame origin (`plan_frame_origin`).  `frozen` uses one rebase frame for a whole
      /// engagement, taken from the first request's current row, so a copied plan row keeps the
      /// same root block.  `per_plan` keeps the origin at row 8 of every request and transforms the
      /// copied rows into it.
      bool plan_frame_frozen{true};
      /// Whether the config file named `plan_frame_origin`.  When the key is absent the frozen
      /// frame is used only while `plan_chaining` is set (the pre-key behaviour); an explicit
      /// `frozen` freezes it whether or not chaining is on, and `per_plan` never freezes.  See
      /// `DiffusionRuntimeConfig::plan_frame_origin_specified`.
      bool plan_frame_origin_specified{false};
      /// Length in records of the `X2_DEBUG` cycle trace (`cycle_trace_records`), long enough to
      /// measure a whole engagement.  Only an already opt-in debug writer is lengthened.
      /// Default: 512 entries.  At 50 Hz that is 10.2 s of owned cycles and 28.5 MB of window
      /// record, which covers one engagement; the writer stops at a 512 MiB ceiling.
      int cycle_trace_records{512};
    } diffusion;
  } sim;

  // OPTIONAL motion-policy -> standing handover ('a'+6) for the VAE lane. Deliberately NOT
  // under `sim:`: the same block is read from simulator and robot configs, so the handover
  // has no sim-only branch and no environment-specific code path. The endpoint is the
  // selected bundle's KNOWN clip length (its motion table), never an ONNX probe, so a
  // handover is reproducible for a given bundle and needs no per-model digest. The legacy
  // PPO lane keeps `sim.recovery` unchanged.
  //
  // The standing policy runs in shadow during the engagement and assumes command ownership
  // at `clip_end - early_s`; `blend_s` blends physical targets and gains from the measured
  // pose. 'a'+'6' arms one engagement; `recovery.enabled: true` arms every VAE engagement
  // automatically.
  struct Recovery
  {
    bool   enabled{false};  // auto-arm on every VAE engagement
    double early_s{0.16};   // hand over this long before the clip end (0 = exactly at the end)
    double blend_s{0.10};   // physical target/gain blend into standing (0 = direct switch)
  } recovery;

  // OPTIONAL hardware root-state block (`hardware.root_state`), Stage A. It declares that a
  // root-state estimator node publishes the measured planar root position and velocity, and
  // the runtime then subscribes to it and validates every sample.  Absent in every existing
  // config: without the block nothing is subscribed and no launch behaviour changes.  The
  // declaration enables no policy by itself — the diffusion family keeps its own gate.
  struct RootState
  {
    bool        configured{false};
    std::string topic{"/x2_root_state/odometry"};
    std::string diagnostics_topic{"/x2_root_state/diagnostics"};
    int         max_age_ms{100};   // the operator's staleness limit (arrival age and sensor age)
    // Readiness expiry for the estimator's 1 Hz diagnostics.  A previous ready:true stops
    // authorising the sample once the last readable diagnostics is older than this.  The
    // provider defaults to the same 3000 ms, so the block behaves correctly while a runtime
    // that has not yet forwarded the field still uses the documented default.
    int         diagnostics_timeout_ms{3000};
    bool        require_ready{true};  // gate on the estimator's diagnostics ready flag
  } root_state;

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
  // must serve the previous sample by construction.  See `ball_observation_provider.h`; do not
  // add an age limit here to match `hardware.root_state`.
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

  // OPTIONAL hardware D5 lane block (`hardware.diffusion`).  It carries the lane and worker
  // settings of a HARDWARE D5 launch: the measurement itself comes from `hardware.root_state` and
  // from the HAL sensors, so this block declares no state path.  A launch that selects the
  // diffusion family with `hardware.root_state` must also declare this block; every default robot
  // config omits both and is therefore unchanged.
  struct Diffusion
  {
    bool configured{false};
    std::string worker_executable;  // default: the planner worker next to this binary
    std::string request_channel;    // default: a private per-process unix socket path
    std::string segment_id{"d5_hardware"};
    /// Controller-selected provider for the D5 denoiser only, exactly as in the simulation
    /// block.  The bundle backend remains cpu_ort; this value never changes the descriptor or the
    /// encoder/decoder provider.
    OrtExecutionProviderConfig execution_provider;
    int planner_ready_timeout_ms{10000};
    // Closed-loop phase selection of the hardware D5 lane; see the simulation block above.
    // Off by default: a hardware launch keeps the legacy open-loop tick mapping until the
    // operator enables it in the config.
    bool phase_selection{false};
    double pose_error_body_weight{10.0};
    double pose_error_root_weight{1.0};
    double pose_error_orientation_weight{1.0};
    /// Shape of the closed-loop phase selection; see the simulation block above.
    int phase_lead_rows{1};
    int phase_search_back_rows{1};
    /// Phase lock break; see the simulation block above.  0 disables it.
    int phase_lock_break_ticks{0};
    /// Decode-only look-ahead; see the simulation block above.  0 disables it.
    int decode_extra_lead_rows{0};
    /// Endpoint handover gate; see the simulation block above.  180 never blocks.
    double endpoint_handover_tilt_deg{180.0};
    /// Emulated denoiser latency per plan request; see the simulation block above.  It is a
    /// measurement tool, so it is available in both modes and off by default.
    int denoise_delay_ms{-1};
    // History start of the hardware lane.  `zero_fill` and `noise_k1000` are the supported
    // values: the lane then never drives the robot from the reference VAE, so the standing policy
    // keeps command ownership through the whole preparation (a+7 and a+8 alike).  `reference_pairs`
    // is refused on hardware.
    std::string history_init{"zero_fill"};
    bool zero_fill_history{true};
    bool noise_fill_history{false};
    // Injected history, as in the simulation block.  On hardware it replaces the absent-row start,
    // so `zero_fill_history` is false for this mode and the reference roll-out stays closed.
    bool history_injection{false};
    /// First reference frame of the injected history, as in the simulation block.
    int history_start_frame{0};
    /// Trial B, as in the simulation block.
    bool history_state_from_reference{false};
    /// The reference-sourced current row, as in the simulation block.
    bool current_state_from_reference{false};
    /// The absent-row noise fill, as in the simulation block.
    bool noise_fill_absent{false};
    /// Plan chaining (`history_init: plan_chain`), as in the simulation block.  It also sets
    /// `zero_fill_history`: the first window of an engagement is the zero-fill start.
    bool plan_chaining{false};
    /// Blend weight of the chained current row (`clamp_ratio`), as in the simulation block.
    double clamp_ratio{0.9};
    /// Rebase frame origin (`plan_frame_origin`), as in the simulation block.
    bool plan_frame_frozen{true};
    /// Whether the config file named `plan_frame_origin`, as in the simulation block.
    bool plan_frame_origin_specified{false};
    /// Length in records of the `X2_DEBUG` cycle trace (`cycle_trace_records`), as in the
    /// simulation block.
    /// Default: 512 entries.  At 50 Hz that is 10.2 s of owned cycles and 28.5 MB of window
    /// record, which covers one engagement; the writer stops at a 512 MiB ceiling.
    int cycle_trace_records{512};
  } diffusion;

  // OPTIONAL joint-pose denoiser block (`joint_pose` in the YAML).  It carries the ONNX Runtime
  // execution provider for the 68-channel joint-pose flow denoiser, and nothing else.  The
  // provider is a controller-config value, not a bundle value, exactly as
  // `ort_provider_config.h` states, so it follows the same rule as the D5 denoiser.
  //
  // Why a separate block instead of `hardware.diffusion.execution_provider`: that one is a
  // hardware-only D5 block, and a joint-pose bundle needs no measured-state source, so its
  // provider must also be settable in a simulation launch.  An absent block leaves the provider
  // at the CPU default, which is exactly the behaviour before this block existed.
  struct JointPose
  {
    OrtExecutionProviderConfig execution_provider;
    bool configured{false};
  } joint_pose;

  // OPTIONAL root-velocity guidance block (`a+9`, `diffusion.velocity_guidance` in the YAML).
  // The mode is reference-free: it steers the D5 plan toward a fixed world-frame planar velocity
  // and needs no clip, so the block carries only the tuning contract.  It is top-level because
  // the same operator surface serves both measured-state sources; an absent block leaves the
  // mode disabled and a+9 refused.  `strength` is NOT numerically equal to an mjlab D4a
  // strength: this path is reconstruction guidance, not input-VJP, so a D4a value does not
  // transfer.  A strength of 0 keeps both samplers bit-identical to the unguided path.
  struct VelocityGuidance
  {
    bool   enabled{false};
    double speed_mps{0.5};            ///< goal magnitude of every direction key
    double strength{0.0};             ///< 0 keeps the unguided sampler bit-identical
    double gradient_clip_norm{1.0};   ///< L2 bound of one guidance gradient
    int    first_row{9};              ///< kCurrentRow + 1; never below it
    int    last_row{40};              ///< last generated row (kWindowRows - 1)
  } velocity_guidance;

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
