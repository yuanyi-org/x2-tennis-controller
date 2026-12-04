// Hardware standing-release logic tests: the hardware config loader, the native profile, the named
// policy catalog, the simulation-recovery config and the guidance-reference menu.  No ROS, no
// robot.
//
// tests/hardware_logic_fixtures.h owns the fixtures, the helpers and the section declarations.

#include "hardware_logic_fixtures.h"

#include "x2_rl_deploy_controller/hardware_config_ball.h"
#include "x2_rl_deploy_controller/command_composition.h"

void TestHardwareConfig()
{
  // ---------------------------------------------------------------- hardware config -----
  {
    // A valid config loads and resolves the policy path relative to the config dir.
    const std::string dir = "/tmp/x2_hw_cfg_test";
    ::mkdir(dir.c_str(), 0755);
    { std::ofstream f(dir + "/model.onnx", std::ios::trunc) ; f << "x"; }
    const std::string path = WriteTempConfig(
        "robot: {firmware: f, aimdk_version: v}\n"
        "policy: {adapter: velocity, path: model.onnx, gain_multiplier: 0.7}\n"
        "command: {publish_hz: 500, inference_hz: 50, acknowledge_unmeasured_profiles: true}\n"
        "damping: {stiffness: 0.0, damping: 5.0, provenance: test}\n"
        "joint_default: {min_duration_s: 3.0}\n"
        "slew_rates: {default_rad_s: 8.0, provenance: test}\n");
    // Rewrite into the dir so the relative policy path resolves.
    const std::string in_dir = dir + "/cfg.yaml";
    {
      std::ifstream src(path);
      std::ofstream dst(in_dir);
      dst << src.rdbuf();
    }
    HardwareConfigLoad load;
    CHECK(LoadHardwareConfig(in_dir, &load));
    CHECK(load.errors.empty());
    CHECK(load.config.policy.path == dir + "/model.onnx");
    CHECK_NEAR(load.config.policy.gain_multiplier, 0.7, 1e-9);
    CHECK(std::any_of(load.warnings.begin(), load.warnings.end(), [](const std::string &w) {
      return w.find("slew_rates is obsolete and ignored") != std::string::npos;
    }));
    std::vector<std::string> gate;
    CHECK(HardwareConfigAllowsCommand(load.config, &gate));
    CHECK(gate.empty());
  }
  {
    // Simulator paths are rejected outright.
    const std::string path = WriteTempConfig(
        "policy: {adapter: velocity, path: /work/x2_docker/sim/model.onnx}\n");
    HardwareConfigLoad load;
    CHECK(!LoadHardwareConfig(path, &load));
    bool found = false;
    for (const auto &e : load.errors) found |= (e.find("simulator workspace") != std::string::npos);
    CHECK(found);
  }
  {
    // Command mode is gated on the operator acknowledgement.
    const std::string path = WriteTempConfig(
        "policy: {adapter: velocity, path: /tmp/does_not_exist.onnx}\n");
    HardwareConfigLoad load;
    CHECK(!LoadHardwareConfig(path, &load));  // policy path must exist
    // Build a config object by hand for the gate check.
    HardwareConfig cfg;
    cfg.policy.path = "x";
    cfg.damping.provenance = "p";
    cfg.command.acknowledge_unmeasured_profiles = false;
    std::vector<std::string> gate;
    CHECK(!HardwareConfigAllowsCommand(cfg, &gate));
    CHECK(gate.size() == 1);
    cfg.command.acknowledge_unmeasured_profiles = true;
    CHECK(HardwareConfigAllowsCommand(cfg, &gate));
  }
  // ---------------------------------------------- standing_policy ('a' then '3') -------
  {
    // Absent: 'a'+3 uses `policy`, so no override is loaded and nothing changes.
    HardwareConfigLoad absent;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"), &absent));
    CHECK(!absent.config.standing_policy.configured);
    CHECK(absent.config.standing_policy.path.empty());

    // Present: the path is kept as written, and `policy` keeps pointing at its own export.
    HardwareConfigLoad present;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                         "standing_policy:\n"
                         "  adapter: velocity\n"
                         "  path: /tmp/nonexistent_standing.onnx\n"
                         "  gain_multiplier: 0.9\n"),
        &present));
    CHECK(present.config.standing_policy.configured);
    CHECK(present.config.standing_policy.path == "/tmp/nonexistent_standing.onnx");
    CHECK(present.config.standing_policy.gain_multiplier == 0.9);
    CHECK(present.config.policy.path == "/tmp/nonexistent.onnx");

    // A block with no path would silently fall back to `policy` - the behaviour the operator is
    // changing - so it is refused, and so is a reference or a non-velocity adapter.
    struct BadStandingBlock
    {
      const char *body;
      const char *key;
    };
    const BadStandingBlock bad_standing[] = {
        {"standing_policy: {adapter: velocity}\n", "standing_policy.path"},
        {"standing_policy: {adapter: velocity, motion: {start_frame: 0}}\n", "standing_policy.motion"},
        {"standing_policy: {adapter: tracking, path: /tmp/nonexistent.onnx}\n", "standing_policy.adapter"},
        {"standing_policy: {adapter: velocity, path: /tmp/nonexistent.onnx, junk: 1}\n", "junk"},
    };
    for (const BadStandingBlock &item : bad_standing) {
      HardwareConfigLoad load;
      const std::string text =
          std::string("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n") + item.body;
      CHECK(!LoadHardwareConfigBase(WriteTempConfig(text), &load));
      bool found = false;
      for (const auto &e : load.errors) found |= e.find(item.key) != std::string::npos;
      CHECK(found);
    }
  }
  {
    // min_duration_s below the design minimum is an error.
    const std::string path = WriteTempConfig(
        "policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
        "joint_default: {min_duration_s: 1.0}\n");
    HardwareConfigLoad load;
    LoadHardwareConfig(path, &load);
    bool found = false;
    for (const auto &e : load.errors) found |= (e.find("min_duration_s") != std::string::npos);
    CHECK(found);
  }
  {
    // joint_lock: absent means no joint is locked, which is the shipping state for every existing
    // config.  A map of joint name to radians parses.  Every malformed shape is refused by name.
    HardwareConfigLoad none;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"), &none));
    CHECK(none.config.joint_lock.angle.empty());

    HardwareConfigLoad locked;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                        "joint_lock:\n  head_yaw_joint: 0.276\n  head_pitch_joint: -0.05\n"),
        &locked));
    CHECK(locked.config.joint_lock.angle.size() == 2);
    CHECK_NEAR(locked.config.joint_lock.angle.at("head_yaw_joint"), 0.276, 1e-12);
    CHECK_NEAR(locked.config.joint_lock.angle.at("head_pitch_joint"), -0.05, 1e-12);

    const struct { const char *label; const char *block; } cases[] = {
        {"sequence", "joint_lock: [head_yaw_joint]\n"},
        {"scalar value", "joint_lock: {head_yaw_joint: [0.276]}\n"},
        {"map value", "joint_lock: {head_yaw_joint: {angle: 0.276}}\n"},
        {"not finite", "joint_lock: {head_yaw_joint: .nan}\n"},
        {"string value", "joint_lock: {head_yaw_joint: default}\n"},
        {"empty name", "joint_lock: {'': 0.276}\n"},
    };
    for (const auto &item : cases) {
      HardwareConfigLoad load;
      const bool loaded = LoadHardwareConfigBase(
          WriteTempConfig(std::string("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n") +
                          item.block),
          &load);
      if (loaded) std::printf("joint_lock case '%s' unexpectedly loaded\n", item.label);
      CHECK(!loaded);
      bool reported = false;
      for (const auto &e : load.errors) reported |= e.find("joint_lock") != std::string::npos;
      if (!reported) std::printf("joint_lock case '%s' produced no joint_lock error\n", item.label);
      CHECK(reported);
    }
  }
  {
    // torque_limit: absent means ratio 1.0 on every joint, i.e. the full nominal URDF limit that the
    // training plant enforces.  It is resolved at load, so the command path reads one map and a
    // config without the block behaves exactly as the plant does.
    HardwareConfigLoad unscaled;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"), &unscaled));
    CHECK(unscaled.config.torque_limit.ratio.empty());
    CHECK_NEAR(unscaled.config.torque_limit.default_ratio, 1.0, 1e-12);
    CHECK(unscaled.config.torque_limit.limit_nm.size() == 31);
    CHECK_NEAR(unscaled.config.torque_limit.limit_nm.at("right_shoulder_yaw_joint"), 24.0, 1e-12);
    CHECK_NEAR(unscaled.config.torque_limit.limit_nm.at("left_knee_joint"), 120.0, 1e-12);
    CHECK_NEAR(unscaled.config.torque_limit.limit_nm.at("head_pitch_joint"), 0.6, 1e-12);

    // A default ratio with per-joint overrides: the file carries ratios only, the N.m values come
    // from robot_model.h, and an override of 0 is a real value, not "use the default".  Only the
    // torque_limit warnings are counted: the loader reports other blocks in the same list.
    const auto torque_warnings = [](const HardwareConfigLoad &load) {
      return std::count_if(load.warnings.begin(), load.warnings.end(), [](const std::string &w) {
        return w.find("torque_limit") != std::string::npos;
      });
    };
    HardwareConfigLoad scaled;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                        "torque_limit:\n"
                        "  default: 0.5\n"
                        "  joints:\n"
                        "    right_shoulder_yaw_joint: 0.25\n"
                        "    head_pitch_joint: 0.0\n"),
        &scaled));
    CHECK_NEAR(scaled.config.torque_limit.default_ratio, 0.5, 1e-12);
    CHECK(scaled.config.torque_limit.ratio.size() == 2);
    CHECK(torque_warnings(scaled) == 0);
    CHECK_NEAR(scaled.config.torque_limit.limit_nm.at("right_shoulder_yaw_joint"), 6.0, 1e-12);
    CHECK_NEAR(scaled.config.torque_limit.limit_nm.at("head_pitch_joint"), 0.0, 1e-12);
    CHECK_NEAR(scaled.config.torque_limit.limit_nm.at("left_knee_joint"), 60.0, 1e-12);

    // Every malformed shape is refused by name.  An unknown joint is the important one: a misspelt
    // override would otherwise leave the joint at the default ratio and read as applied.
    const struct { const char *label; const char *block; } cases[] = {
        {"unknown joint", "torque_limit: {joints: {left_elbow_roll_joint: 0.5}}\n"},
        {"not finite ratio", "torque_limit: {joints: {left_knee_joint: .nan}}\n"},
        {"not finite default", "torque_limit: {default: .inf}\n"},
        {"string ratio", "torque_limit: {joints: {left_knee_joint: default}}\n"},
        {"string default", "torque_limit: {default: default}\n"},
        {"sequence block", "torque_limit: [0.5]\n"},
        {"sequence joints", "torque_limit: {joints: [left_knee_joint]}\n"},
        {"empty name", "torque_limit: {joints: {'': 0.5}}\n"},
    };
    for (const auto &item : cases) {
      HardwareConfigLoad load;
      const bool loaded = LoadHardwareConfigBase(
          WriteTempConfig(std::string("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n") +
                          item.block),
          &load);
      if (loaded) std::printf("torque_limit case '%s' unexpectedly loaded\n", item.label);
      CHECK(!loaded);
      bool reported = false;
      for (const auto &e : load.errors) reported |= e.find("torque_limit") != std::string::npos;
      if (!reported) std::printf("torque_limit case '%s' produced no torque_limit error\n", item.label);
      CHECK(reported);
    }

    // An out-of-range ratio is clamped to [0, 1.5] and reported, not refused and not silently
    // accepted: the operator's number must not turn into an unlimited joint.
    HardwareConfigLoad clamped;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                        "torque_limit:\n  default: 2.0\n  joints: {head_yaw_joint: -1.0}\n"),
        &clamped));
    CHECK_NEAR(clamped.config.torque_limit.default_ratio, 1.5, 1e-12);
    CHECK_NEAR(clamped.config.torque_limit.limit_nm.at("left_knee_joint"), 180.0, 1e-12);
    CHECK_NEAR(clamped.config.torque_limit.limit_nm.at("head_yaw_joint"), 0.0, 1e-12);
    CHECK(torque_warnings(clamped) == 2);
  }
  {
    // ApplyJointLock is the one command-side rule: the locked angle becomes the target, stiffness
    // becomes zero and the caller's damping is kept.  An empty lock changes nothing, which is what
    // makes a config without the key byte-identical to a build without the feature.
    std::map<std::string, double> position = {{"head_yaw_joint", 0.276}, {"left_knee_joint", 0.3}};
    std::map<std::string, double> stiffness = {{"head_yaw_joint", 20.0}, {"left_knee_joint", 150.0}};
    std::map<std::string, double> damping = {{"head_yaw_joint", 2.0}, {"left_knee_joint", 5.0}};

    std::map<std::string, double> untouched_position = position;
    std::map<std::string, double> untouched_stiffness = stiffness;
    std::map<std::string, double> untouched_damping = damping;
    ApplyJointLock({}, &untouched_position, &untouched_stiffness, &untouched_damping);
    CHECK(untouched_position == position);
    CHECK(untouched_stiffness == stiffness);
    CHECK(untouched_damping == damping);

    ApplyJointLock({{"head_yaw_joint", -0.0}}, &position, &stiffness, &damping);
    CHECK_NEAR(stiffness.at("head_yaw_joint"), 0.0, 1e-12);
    CHECK_NEAR(damping.at("head_yaw_joint"), 2.0, 1e-12);
    CHECK_NEAR(position.at("head_yaw_joint"), 0.0, 1e-12);
    CHECK_NEAR(stiffness.at("left_knee_joint"), 150.0, 1e-12);
    CHECK_NEAR(position.at("left_knee_joint"), 0.3, 1e-12);

    // A lock with no damping from the caller emits zero damping rather than inventing a gain, and
    // the joint becomes owned so the composer cannot fall back to the last published position.
    std::map<std::string, double> pos_empty;
    std::map<std::string, double> stiff_empty;
    std::map<std::string, double> damp_empty;
    ApplyJointLock({{"head_pitch_joint", 0.062}}, &pos_empty, &stiff_empty, &damp_empty);
    CHECK(pos_empty.count("head_pitch_joint") == 1);
    CHECK_NEAR(damp_empty.at("head_pitch_joint"), 0.0, 1e-12);
    CHECK_NEAR(stiff_empty.at("head_pitch_joint"), 0.0, 1e-12);
  }
  {
    // Root-velocity guidance (`a+9`): an absent block leaves the mode disabled with the plan
    // defaults; a declared block is parsed; every range is enforced and the error names its key.
    HardwareConfigLoad defaults;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"), &defaults));
    CHECK(!defaults.config.velocity_guidance.enabled);
    CHECK_NEAR(defaults.config.velocity_guidance.speed_mps, 0.5, 1e-9);
    CHECK_NEAR(defaults.config.velocity_guidance.strength, 0.0, 1e-9);
    CHECK_NEAR(defaults.config.velocity_guidance.gradient_clip_norm, 1.0, 1e-9);
    CHECK(defaults.config.velocity_guidance.first_row == 9);
    CHECK(defaults.config.velocity_guidance.last_row == 40);

    HardwareConfigLoad valid;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                         "diffusion:\n"
                         "  velocity_guidance:\n"
                         "    enabled: true\n"
                         "    speed_mps: 0.4\n"
                         "    strength: 2.5\n"
                         "    gradient_clip_norm: 10.0\n"
                         "    first_row: 12\n"
                         "    last_row: 30\n"),
        &valid));
    CHECK(valid.errors.empty());
    CHECK(valid.config.velocity_guidance.enabled);
    CHECK_NEAR(valid.config.velocity_guidance.speed_mps, 0.4, 1e-9);
    CHECK_NEAR(valid.config.velocity_guidance.strength, 2.5, 1e-9);
    CHECK_NEAR(valid.config.velocity_guidance.gradient_clip_norm, 10.0, 1e-9);
    CHECK(valid.config.velocity_guidance.first_row == 12);
    CHECK(valid.config.velocity_guidance.last_row == 30);

    // The strength deliberately has no upper bound: it is the knob the operator sweeps over a
    // wide range.  A large finite value must load here; only a non-finite result of the update
    // itself is refused, and that happens later, in the sampler.
    HardwareConfigLoad large;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                         "diffusion:\n"
                         "  velocity_guidance:\n"
                         "    strength: 50.0\n"),
        &large));
    CHECK(large.errors.empty());
    CHECK_NEAR(large.config.velocity_guidance.strength, 50.0, 1e-9);

    struct BadBlock
    {
      const char *body;
      const char *key;
    };
    const BadBlock bad[] = {
        {"diffusion: {velocity_guidance: {speed_mps: 3.5}}\n", "speed_mps"},
        {"diffusion: {velocity_guidance: {speed_mps: -0.1}}\n", "speed_mps"},
        {"diffusion: {velocity_guidance: {strength: -0.5}}\n", "strength"},
        {"diffusion: {velocity_guidance: {gradient_clip_norm: 0.0}}\n", "gradient_clip_norm"},
        {"diffusion: {velocity_guidance: {gradient_clip_norm: 100.5}}\n", "gradient_clip_norm"},
        {"diffusion: {velocity_guidance: {first_row: 8}}\n", "first_row"},
        {"diffusion: {velocity_guidance: {last_row: 41}}\n", "last_row"},
        {"diffusion: {velocity_guidance: {first_row: 20, last_row: 19}}\n", "last_row"},
        {"diffusion: {velocity_guidance: {strenght: 1.0}}\n", "strenght"},
        {"diffusion: {velocity_guidance: 1.0}\n", "velocity_guidance"},
        {"diffusion: {other: 1}\n", "other"},
    };
    for (const BadBlock &block : bad) {
      HardwareConfigLoad load;
      const std::string text =
          std::string("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n") + block.body;
      CHECK(!LoadHardwareConfigBase(WriteTempConfig(text), &load));
      bool found = false;
      for (const auto &e : load.errors) found |= e.find(block.key) != std::string::npos;
      CHECK(found);
    }
  }
  // ---------------------------------------------------- hardware.ball_observation --------
  {
    // Absent block: nothing is declared, so no subscription is created and no launch changes.
    HardwareConfigLoad absent;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"), &absent));
    CHECK(!absent.config.ball_observation.configured);
    CHECK(absent.config.ball_observation.topic == "/x2/tennis/ball_camera");
    CHECK(absent.config.ball_observation.require_ready);
    // An absent `source` is the camera source: adding the key must not change any existing file.
    CHECK(absent.config.ball_observation.source == HardwareConfig::BallSourceKind::kStereo);

    // The block with only defaults: the topic default and require_ready default are the
    // documented ones, so an operator who writes just the block name gets the approved topic.
    HardwareConfigLoad defaults;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                         "hardware:\n"
                         "  ball_observation: {}\n"),
        &defaults));
    CHECK(defaults.errors.empty());
    CHECK(defaults.config.ball_observation.configured);
    CHECK(defaults.config.ball_observation.topic == "/x2/tennis/ball_camera");
    CHECK(defaults.config.ball_observation.require_ready);
    CHECK(defaults.config.ball_observation.source == HardwareConfig::BallSourceKind::kStereo);

    // Explicit values are taken, and the block coexists with hardware.root_state.
    HardwareConfigLoad explicit_values;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                         "hardware:\n"
                         "  root_state: {topic: /x2_root_state/odometry}\n"
                         "  ball_observation:\n"
                         "    topic: /perception/ball\n"
                         "    require_ready: false\n"),
        &explicit_values));
    CHECK(explicit_values.errors.empty());
    CHECK(explicit_values.config.root_state.configured);
    CHECK(explicit_values.config.ball_observation.configured);
    CHECK(explicit_values.config.ball_observation.topic == "/perception/ball");
    CHECK(!explicit_values.config.ball_observation.require_ready);
    // The ring itself is unconditional; the one new key only turns on the 1 Hz ring dump, and it
    // defaults OFF so an existing config keeps its evidence volume.
    CHECK(!defaults.config.ball_observation.log_joint_history);

    HardwareConfigLoad explicit_log;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                         "hardware:\n"
                         "  ball_observation:\n"
                         "    log_joint_history: true\n"),
        &explicit_log));
    CHECK(explicit_log.errors.empty());
    CHECK(explicit_log.config.ball_observation.log_joint_history);

    // The history selector is a property of the BLOCK, so the stereo lane can request `spaced`
    // without a `mocap:` sub-block (which a stereo config refuses).
    {
      HardwareConfigLoad spaced;
      CHECK(LoadHardwareConfigBase(
          WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                           "hardware:\n"
                           "  ball_observation:\n"
                           "    history: spaced\n"),
          &spaced));
      CHECK(spaced.errors.empty());
      CHECK(spaced.config.ball_observation.history == x2::d5::BallHistoryMode::kSpaced);
      CHECK(spaced.config.ball_observation.source == HardwareConfig::BallSourceKind::kStereo);

      // Default stays `latest`, so every existing file keeps the shipped history.
      CHECK(defaults.config.ball_observation.history ==
            x2::d5::BallHistoryMode::kLatestThree);

      // An unknown value is refused rather than silently left at the default.
      HardwareConfigLoad bad;
      CHECK(!LoadHardwareConfigBase(
          WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                           "hardware:\n"
                           "  ball_observation:\n"
                           "    history: spaced_out\n"),
          &bad));

      // A stated block-level selector and a disagreeing legacy sub-key cannot both be served.
      HardwareConfigLoad conflict;
      CHECK(!LoadHardwareConfigBase(
          WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                           "hardware:\n"
                           "  ball_observation:\n"
                           "    source: mocap\n"
                           "    history: latest\n"
                           "    mocap: {history: spaced}\n"),
          &conflict));
    }

    // An age limit is refused, not ignored: the last estimate is reused indefinitely, and a
    // copied root-state key must not look wired.
    {
      HardwareConfigLoad load;
      CHECK(!LoadHardwareConfigBase(
          WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                           "hardware:\n"
                           "  ball_observation: {max_age_ms: 100}\n"),
          &load));
      bool found = false;
      for (const auto &e : load.errors) found |= e.find("max_age_ms") != std::string::npos;
      CHECK(found);
    }
    // An empty topic, a non-map block value and an unknown or misspelt key are all refused.
    struct BadBallBlock
    {
      const char *body;
      const char *key;
    };
    const BadBallBlock bad_ball[] = {
        {"hardware: {ball_observation: {topic: \"\"}}\n", "topic"},
        {"hardware: {ball_observation: 1.0}\n", "ball_observation"},
        {"hardware: {ball_observation: {require_redy: false}}\n", "require_redy"},
        {"hardware: {ball_observation: {log_joint_historyy: true}}\n", "log_joint_historyy"},
        {"hardware: {ball_observaton: {}}\n", "ball_observaton"},
    };
    for (const BadBallBlock &block : bad_ball) {
      HardwareConfigLoad load;
      const std::string text =
          std::string("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n") + block.body;
      CHECK(!LoadHardwareConfigBase(WriteTempConfig(text), &load));
      bool found = false;
      for (const auto &e : load.errors) found |= e.find(block.key) != std::string::npos;
      CHECK(found);
    }

    // -------------------------------------------------- hardware.ball_observation source ---
    // `source` selects the producer.  An explicit `stereo` is accepted and changes nothing; a full
    // `mocap` block is accepted and parsed field for field, with no code default anywhere in it.
    HardwareConfigLoad explicit_stereo;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                         "hardware:\n"
                         "  ball_observation: {source: stereo, topic: /perception/ball}\n"),
        &explicit_stereo));
    CHECK(explicit_stereo.errors.empty());
    CHECK(explicit_stereo.config.ball_observation.source ==
          HardwareConfig::BallSourceKind::kStereo);
    CHECK(explicit_stereo.config.ball_observation.topic == "/perception/ball");

    const std::string full_mocap =
        "hardware:\n"
        "  ball_observation:\n"
        "    source: mocap\n"
        "    require_ready: false\n"
        "    mocap:\n"
        "      topic: /optitrack/frames\n"
        "      robot_body: robot-234\n"
        "      ball_body: Tennis_10MK\n"
        "      capture_offset_s: 0.020\n"
        // A parser fixture, not the shipped value: the shipped transform changes when the robot is
        // re-calibrated, this string does not.
        "      rotation_body_to_pelvis_rpy_deg: [-9.389553, 3.897788, 97.335440]\n"
        "      translation_body_origin_in_pelvis_m: [0.0091, -0.0289, 0.0013]\n";
    HardwareConfigLoad mocap_load;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n" + full_mocap),
        &mocap_load));
    CHECK(mocap_load.errors.empty());
    CHECK(mocap_load.config.ball_observation.source == HardwareConfig::BallSourceKind::kMocap);
    CHECK(!mocap_load.config.ball_observation.require_ready);
    CHECK(mocap_load.config.ball_observation.mocap.topic == "/optitrack/frames");
    CHECK(mocap_load.config.ball_observation.mocap.robot_body == "robot-234");
    CHECK(mocap_load.config.ball_observation.mocap.ball_body == "Tennis_10MK");
    CHECK_NEAR(mocap_load.config.ball_observation.mocap.capture_offset_s, 0.020, 1e-12);
    CHECK_NEAR(mocap_load.config.ball_observation.mocap.rotation_body_to_pelvis_rpy_deg[2],
               97.335440, 1e-9);
    CHECK_NEAR(mocap_load.config.ball_observation.mocap.translation_body_origin_in_pelvis_m[1],
               -0.0289, 1e-12);
    // The selector defaults to the shipped latest-three behaviour, and the adapter's one view of
    // the block carries that same value.
    CHECK(mocap_load.config.ball_observation.mocap.history ==
          x2::d5::BallHistoryMode::kLatestThree);
    CHECK(MocapBallConfigFrom(mocap_load.config.ball_observation).history ==
          x2::d5::BallHistoryMode::kLatestThree);

    // `history: spaced` is the explicit opt-in.  It changes only the selector; every measured
    // field above is still required and unchanged.
    HardwareConfigLoad mocap_spaced;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n" + full_mocap +
                        "      history: spaced\n"),
        &mocap_spaced));
    CHECK(mocap_spaced.errors.empty());
    CHECK(mocap_spaced.config.ball_observation.mocap.history == x2::d5::BallHistoryMode::kSpaced);
    CHECK(MocapBallConfigFrom(mocap_spaced.config.ball_observation).history ==
          x2::d5::BallHistoryMode::kSpaced);
    // No other field moved because the selector is opt-in.
    CHECK(mocap_spaced.config.ball_observation.mocap.robot_body == "robot-234");
    CHECK_NEAR(mocap_spaced.config.ball_observation.mocap.capture_offset_s, 0.020, 1e-12);

    // The documented default spelling is accepted explicitly and maps to the same selector.
    HardwareConfigLoad mocap_explicit_latest;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n" + full_mocap +
                        "      history: latest\n"),
        &mocap_explicit_latest));
    CHECK(mocap_explicit_latest.errors.empty());
    CHECK(mocap_explicit_latest.config.ball_observation.mocap.history ==
          x2::d5::BallHistoryMode::kLatestThree);

    // The block's `require_ready` and `log_joint_history` mean the same thing whichever source is
    // selected, and a `mocap:` block that omits `topic` takes the documented relay topic.
    HardwareConfigLoad mocap_defaults;
    CHECK(LoadHardwareConfigBase(
        WriteTempConfig(
            "policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
            "hardware: {ball_observation: {source: mocap, mocap: {robot_body: r, ball_body: b,\n"
            "  capture_offset_s: 0.02, rotation_body_to_pelvis_rpy_deg: [0, 0, 0],\n"
            "  translation_body_origin_in_pelvis_m: [0, 0, 0]}}}\n"),
        &mocap_defaults));
    CHECK(mocap_defaults.errors.empty());
    CHECK(mocap_defaults.config.ball_observation.mocap.topic == "/optitrack/frames");

    // `mean_error_m` is refused EVERYWHERE and the message says why: it is a rigid-body fit
    // residual, so it measures the solver's fit, not the ball's position.
    {
      HardwareConfigLoad load;
      CHECK(!LoadHardwareConfigBase(
          WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                           "hardware: {ball_observation: {mean_error_m: 0.001}}\n"),
          &load));
      bool found = false;
      for (const auto &e : load.errors) found |= e.find("mean_error_m") != std::string::npos;
      CHECK(found);
    }
    {
      HardwareConfigLoad load;
      CHECK(!LoadHardwareConfigBase(
          WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
                           "hardware: {ball_observation: {source: mocap, mocap: {max_mean_error_m: 1}}}\n"),
          &load));
      bool found = false;
      for (const auto &e : load.errors) found |= e.find("max_mean_error_m") != std::string::npos;
      CHECK(found);
    }

    // Every pairing mistake is refused rather than ignored: the wrong source value, a `mocap:`
    // block under the camera source, `source: mocap` without the block, and a block-level `topic`
    // under `source: mocap` (the block header tells the reader where the relay topic belongs).
    struct BadSourceConfig
    {
      const char *body;
      const char *key;
    };
    const BadSourceConfig bad_source[] = {
        {"hardware: {ball_observation: {source: optitrack}}\n", "source"},
        {"hardware: {ball_observation: {source: 1.0}}\n", "source"},
        {"hardware: {ball_observation: {mocap: {}}}\n", "mocap"},
        {"hardware: {ball_observation: {source: stereo, mocap: {}}}\n", "mocap"},
        {"hardware: {ball_observation: {source: mocap}}\n", "mocap"},
        {"hardware: {ball_observation: {source: mocap, topic: /x}}\n", "topic"},
        {"hardware: {ball_observation: {source: mocap, mocap: 1.0}}\n", "mocap"},
        // Each measured field is required: none of them has a code default.
        {"hardware: {ball_observation: {source: mocap, mocap: {ball_body: b,\n"
         "  capture_offset_s: 0.02, rotation_body_to_pelvis_rpy_deg: [0, 0, 0],\n"
         "  translation_body_origin_in_pelvis_m: [0, 0, 0]}}}\n",
         "robot_body"},
        {"hardware: {ball_observation: {source: mocap, mocap: {robot_body: r,\n"
         "  capture_offset_s: 0.02, rotation_body_to_pelvis_rpy_deg: [0, 0, 0],\n"
         "  translation_body_origin_in_pelvis_m: [0, 0, 0]}}}\n",
         "ball_body"},
        {"hardware: {ball_observation: {source: mocap, mocap: {robot_body: r, ball_body: b,\n"
         "  rotation_body_to_pelvis_rpy_deg: [0, 0, 0],\n"
         "  translation_body_origin_in_pelvis_m: [0, 0, 0]}}}\n",
         "capture_offset_s"},
        {"hardware: {ball_observation: {source: mocap, mocap: {robot_body: r, ball_body: b,\n"
         "  capture_offset_s: 0.02, translation_body_origin_in_pelvis_m: [0, 0, 0]}}}\n",
         "rotation_body_to_pelvis_rpy_deg"},
        {"hardware: {ball_observation: {source: mocap, mocap: {robot_body: r, ball_body: b,\n"
         "  capture_offset_s: 0.02, rotation_body_to_pelvis_rpy_deg: [0, 0, 0]}}}\n",
         "translation_body_origin_in_pelvis_m"},
        // A malformed value of a key that is present is refused too.
        {"hardware: {ball_observation: {source: mocap, mocap: {robot_body: r, ball_body: b,\n"
         "  capture_offset_s: soon, rotation_body_to_pelvis_rpy_deg: [0, 0, 0],\n"
         "  translation_body_origin_in_pelvis_m: [0, 0, 0]}}}\n",
         "capture_offset_s"},
        {"hardware: {ball_observation: {source: mocap, mocap: {robot_body: r, ball_body: b,\n"
         "  capture_offset_s: 0.02, rotation_body_to_pelvis_rpy_deg: [0, 0],\n"
         "  translation_body_origin_in_pelvis_m: [0, 0, 0]}}}\n",
         "rotation_body_to_pelvis_rpy_deg"},
        {"hardware: {ball_observation: {source: mocap, mocap: {robot_body: [1], ball_body: b,\n"
         "  capture_offset_s: 0.02, rotation_body_to_pelvis_rpy_deg: [0, 0, 0],\n"
         "  translation_body_origin_in_pelvis_m: [0, 0, 0]}}}\n",
         "robot_body"},
        {"hardware: {ball_observation: {source: mocap, mocap: {topic: \"\", robot_body: r,\n"
         "  ball_body: b, capture_offset_s: 0.02, rotation_body_to_pelvis_rpy_deg: [0, 0, 0],\n"
         "  translation_body_origin_in_pelvis_m: [0, 0, 0]}}}\n",
         "topic"},
        {"hardware: {ball_observation: {source: mocap, mocap: {robot_body: \"\", ball_body: b,\n"
         "  capture_offset_s: 0.02, rotation_body_to_pelvis_rpy_deg: [0, 0, 0],\n"
         "  translation_body_origin_in_pelvis_m: [0, 0, 0]}}}\n",
         "mocap_ball.config_empty_body_name"},
        // ONE name for both bodies is refused: both lookups would hit the same rigid body, so
        // `p_ball - p_body` would be zero and every sample would be exactly the translation -
        // a silent stationary ball the actor reads as a measurement.
        {"hardware: {ball_observation: {source: mocap, mocap: {robot_body: b, ball_body: b,\n"
         "  capture_offset_s: 0.02, rotation_body_to_pelvis_rpy_deg: [0, 0, 0],\n"
         "  translation_body_origin_in_pelvis_m: [0, 0, 0]}}}\n",
         "mocap_ball.config_same_body"},
        // A non-finite angle is the load-bearing transform check: the rpy helper would otherwise
        // return the IDENTITY quaternion and the mounting rotation would silently vanish.
        {"hardware: {ball_observation: {source: mocap, mocap: {robot_body: r, ball_body: b,\n"
         "  capture_offset_s: 0.02, rotation_body_to_pelvis_rpy_deg: [.nan, 0, 0],\n"
         "  translation_body_origin_in_pelvis_m: [0, 0, 0]}}}\n",
         "mocap_ball.config_nonfinite"},
        {"hardware: {ball_observation: {source: mocap, mocap: {robot_body: r, ball_body: b,\n"
         "  capture_offset_s: 0.02, rotation_body_to_pelvis_rpy_deg: [0, 0, 0],\n"
         "  translation_body_origin_in_pelvis_m: [0, .inf, 0]}}}\n",
         "mocap_ball.config_nonfinite"},
    };
    for (const BadSourceConfig &block : bad_source) {
      HardwareConfigLoad load;
      const std::string text =
          std::string("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n") + block.body;
      CHECK(!LoadHardwareConfigBase(WriteTempConfig(text), &load));
      bool found = false;
      for (const auto &e : load.errors) found |= e.find(block.key) != std::string::npos;
      if (!found) std::printf("ball source case '%s' produced no match for '%s'\n", block.body,
                              block.key);
      CHECK(found);
    }

    // The history selector is a closed vocabulary: a misspelt value, a sequence and a numeric
    // scalar are refused at load rather than silently falling back to latest-three.
    const std::string bad_history[] = {
        full_mocap + "      history: shuffled\n",
        full_mocap + "      history: [spaced]\n",
        full_mocap + "      history: 1.0\n",
    };
    for (const std::string &body : bad_history) {
      HardwareConfigLoad load;
      CHECK(!LoadHardwareConfigBase(
          WriteTempConfig("policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n" + body),
          &load));
      bool found = false;
      for (const auto &e : load.errors) found |= e.find("history") != std::string::npos;
      CHECK(found);
    }
  }
}

void TestNativeProfile()
{
  // ---------------------------------------------------------------- native profile -------
  {
    // The measured-profile loader: parsing, joint coverage, and the invariants the runtime
    // relies on (the damping command is stiffness/position zero; gains are non-negative).
    const std::string profile_path = "/tmp/x2_native_profile_test.yaml";
    {
      std::ofstream f(profile_path, std::ios::trunc);
      f << "schema: x2_native_profile/1\n"
           "provenance:\n"
           "  capture_dir: 20260915T141139Z_native_joint_stand\n"
           "  captured_utc: '2026-09-15T14:11:39Z'\n"
           "  firmware: release-lx2501_3_t3d5-soc1-v1.1.4\n"
           "  aimdk_version: aimdk v0.0.0-g14fe2e8\n"
           "  bag_file: bag/bag_0.db3\n"
           "  bag_sha256: c72cb1a0784fbe8f7b0c5b8c72afb6c94551256e932aee593f15942fbbd3bc77\n"
           "  notes: ['note one']\n"
           "joints: [leg_x, leg_y]\n"
           "damping:\n"
           "  leg_x: {position: 0.0, stiffness: 0.0, damping: 9.0, samples: 100}\n"
           "  leg_y: {position: 0.0, stiffness: 0.0, damping: 8.0, samples: 100}\n"
           "joint_default:\n"
           "  leg_x: {position: -0.05, stiffness: 40.0, damping: 4.0, samples: 50}\n"
           "  leg_y: {position: 0.10, stiffness: 80.0, damping: 8.0, samples: 50}\n"
           "standing:\n"
           "  leg_x: {position: -0.19, stiffness: 100.0, damping: 4.0, samples: 50}\n";
    }
    NativeProfileLoad load;
    CHECK(LoadNativeProfile(profile_path, &load));
    CHECK(load.profile.schema == "x2_native_profile/1");
    CHECK(load.profile.damping.size() == 2);
    CHECK(load.profile.joint_default.size() == 2);
    CHECK_NEAR(load.profile.damping["leg_x"].damping, 9.0, 1e-9);
    CHECK_NEAR(load.profile.joint_default["leg_y"].stiffness, 80.0, 1e-9);
    CHECK(load.profile.provenance.bag_sha256.size() == 64);
    CHECK(load.profile.provenance.notes.size() == 1);
    CHECK(load.profile.provenance.firmware == "release-lx2501_3_t3d5-soc1-v1.1.4");
    CHECK(load.warnings.empty());

    // Coverage: leg_y is absent from the standing table, and a third joint is missing everywhere.
    std::vector<std::string> need = NativeProfileMissingJoints(load.profile.joint_default, {"leg_x", "leg_y"});
    CHECK(need.empty());
    need = NativeProfileMissingJoints(load.profile.joint_default, {"leg_x", "leg_z"});
    CHECK(need.size() == 1 && need[0] == "leg_z");
    need = NativeProfileMissingJoints(load.profile.standing, {"leg_x", "leg_y"});
    CHECK(need.size() == 1 && need[0] == "leg_y");
  }
  {
    // A damping entry that is not stiffness/position zero would silently change the latched
    // command into a position hold; the loader must reject it.
    const std::string path = "/tmp/x2_native_profile_bad_damping.yaml";
    {
      std::ofstream f(path, std::ios::trunc);
      f << "schema: x2_native_profile/1\n"
           "provenance: {bag_sha256: abc}\n"
           "damping:\n  leg_x: {position: 0.0, stiffness: 5.0, damping: 9.0}\n"
           "joint_default:\n  leg_x: {position: 0.0, stiffness: 40.0, damping: 4.0}\n";
    }
    NativeProfileLoad load;
    CHECK(!LoadNativeProfile(path, &load));
    bool found = false;
    for (const auto &e : load.errors) found |= (e.find("stiffness") != std::string::npos);
    CHECK(found);
  }
  {
    // Provenance pointing into the simulator workspace is rejected, like the hardware config.
    const std::string path = "/tmp/x2_native_profile_sim_path.yaml";
    {
      std::ofstream f(path, std::ios::trunc);
      f << "schema: x2_native_profile/1\n"
           "provenance: {capture_dir: /work/x2_docker/logs/native_capture/x}\n"
           "damping:\n  leg_x: {position: 0.0, stiffness: 0.0, damping: 9.0}\n"
           "joint_default:\n  leg_x: {position: 0.0, stiffness: 40.0, damping: 4.0}\n";
    }
    NativeProfileLoad load;
    CHECK(!LoadNativeProfile(path, &load));
    bool found = false;
    for (const auto &e : load.errors) found |= (e.find("simulator workspace") != std::string::npos);
    CHECK(found);
  }
  {
    // Measured sources need no acknowledgement; switching a block back to constants does.
    HardwareConfig cfg;
    cfg.policy.path = "x";
    cfg.damping.provenance = "p";
    cfg.damping.source = "native_profile";
    cfg.joint_default.gain_source = "native_profile";
    std::vector<std::string> gate;
    CHECK(HardwareConfigAllowsCommand(cfg, &gate));
    CHECK(HardwareConfigNeedsNativeProfile(cfg));
    cfg.damping.source = "constants";
    CHECK(!HardwareConfigAllowsCommand(cfg, &gate));
    cfg.command.acknowledge_unmeasured_profiles = true;
    CHECK(HardwareConfigAllowsCommand(cfg, &gate));
    // An unknown source is a config error, not a silent fallback.
    const std::string path = WriteTempConfig(
        "policy: {adapter: velocity, path: /tmp/nonexistent.onnx}\n"
        "damping: {source: guess, provenance: p}\n");
    HardwareConfigLoad load;
    CHECK(!LoadHardwareConfig(path, &load));
    bool found = false;
    for (const auto &e : load.errors) found |= (e.find("damping.source") != std::string::npos);
    CHECK(found);
  }
  {
    // Legal sensor classification parses: the pelvis IMU stays checked, the head is unchecked and
    // the upper body is non-critical.  Other loader errors about the placeholder policy path are
    // irrelevant here, so the assertions are on the parsed values and on the absence of any
    // sensor-classification error.
    const std::string path = WriteTempConfig(
        "policy: {adapter: velocity, path: x.onnx}\n"
        "safety: {sensor_timeout_ms: 100, non_critical_sensor_timeout_ms: 500,\n"
        "         non_critical_sensor_groups: [arm, chest_imu],\n"
        "         unmonitored_sensor_groups: [head]}\n");
    HardwareConfigLoad load;
    (void)LoadHardwareConfig(path, &load);
    CHECK(load.config.safety.sensor_timeout_ms == 100);
    CHECK(load.config.safety.non_critical_sensor_timeout_ms == 500);
    CHECK(load.config.safety.non_critical_sensor_groups.size() == 2);
    CHECK(load.config.safety.unmonitored_sensor_groups.size() == 1);
    CHECK(load.config.safety.unmonitored_sensor_groups.at(0) == "head");
    for (const auto &e : load.errors) CHECK(e.find("sensor") == std::string::npos);
  }
  {
    // Sensor-group classification is guarded: a balance-critical source may never be unchecked or
    // downgraded, and an unknown group name is refused.
    auto safety_errors = [](const std::string &safety_body) {
      const std::string path = WriteTempConfig("policy: {adapter: velocity, path: x.onnx}\n" + safety_body);
      HardwareConfigLoad load;
      (void)LoadHardwareConfig(path, &load);
      std::string joined;
      for (const auto &e : load.errors) joined += e + "\n";
      return joined;
    };
    CHECK(safety_errors("safety: {unmonitored_sensor_groups: [leg]}\n").find("balance-critical") !=
          std::string::npos);
    CHECK(safety_errors("safety: {unmonitored_sensor_groups: [torso_imu]}\n").find("balance-critical") !=
          std::string::npos);
    CHECK(safety_errors("safety: {non_critical_sensor_groups: [leg]}\n").find("balance-critical") !=
          std::string::npos);
    CHECK(safety_errors("safety: {unmonitored_sensor_groups: [elbow]}\n").find("unknown group") !=
          std::string::npos);
    CHECK(safety_errors("safety: {non_critical_sensor_timeout_ms: 0}\n").find("must be > 0") !=
          std::string::npos);
  }
  {
    // The tennis target slew limit is optional and off by default, so no existing configuration
    // changes behaviour.  When present it must be usable: a missing rate, a non-positive rate or a
    // malformed name list is refused rather than silently limiting nothing (or limiting the
    // racket arm, if an exemption were dropped).
    auto safety_errors = [](const std::string &safety_body) {
      const std::string path = WriteTempConfig("policy: {adapter: velocity, path: x.onnx}\n" + safety_body);
      HardwareConfigLoad load;
      (void)LoadHardwareConfig(path, &load);
      std::string joined;
      for (const auto &e : load.errors) joined += e + "\n";
      return joined;
    };
    {
      // Absent: no limit, no error.
      const std::string path = WriteTempConfig("policy: {adapter: velocity, path: x.onnx}\nsafety: {}\n");
      HardwareConfigLoad load;
      (void)LoadHardwareConfig(path, &load);
      CHECK(load.config.safety.tennis_joint_rate_limit.max_rad_s == 0.0);
      CHECK(load.config.safety.tennis_joint_rate_limit.exempt_joints.empty());
    }
    {
      // Present: parsed, with the exemption list kept in order and deduplicated.
      const std::string path = WriteTempConfig(
          "policy: {adapter: velocity, path: x.onnx}\n"
          "safety: {tennis_joint_rate_limit: {max_rad_s: 2.0, exempt_joints: [right_elbow_joint,\n"
          "  right_wrist_yaw_joint, right_elbow_joint]}}\n");
      HardwareConfigLoad load;
      (void)LoadHardwareConfig(path, &load);
      CHECK(load.config.safety.tennis_joint_rate_limit.max_rad_s == 2.0);
      CHECK(load.config.safety.tennis_joint_rate_limit.exempt_joints.size() == 2);
      CHECK(load.config.safety.tennis_joint_rate_limit.exempt_joints.at(0) == "right_elbow_joint");
    }
    CHECK(safety_errors("safety: {tennis_joint_rate_limit: {exempt_joints: [right_elbow_joint]}}\n")
              .find("needs max_rad_s") != std::string::npos);
    CHECK(safety_errors("safety: {tennis_joint_rate_limit: {max_rad_s: 0.0}}\n").find("must be > 0") !=
          std::string::npos);
    CHECK(safety_errors("safety: {tennis_joint_rate_limit: {max_rad_s: 2.0, exempt_joints: 3}}\n")
              .find("must be a list") != std::string::npos);
    CHECK(safety_errors("safety: {tennis_joint_rate_limit: 2.0}\n").find("must be a map") !=
          std::string::npos);
  }
  {
    // JOINT_DEFAULT with measured gains and the native pose: the emitted gains and target
    // must be the measured values, not metadata x multiplier.
    JointCommandPipeline pipeline;
    JointCommandPipeline::Params params;
    PolicyMetadata md = TestMetadata(1);
    md.joint_names[0] = "leg_x";
    md.default_joint_pos[0] = 2.0;      // the policy pose (deliberately not the native one)
    md.joint_stiffness[0] = 100.0;
    md.joint_damping[0] = 2.0;
    params.limits["leg_x"] = {-10.0, 10.0};
    params.jd_stiffness = Eigen::VectorXd::Constant(1, 40.0);   // measured JOINT_DEFAULT kp
    params.jd_damping = Eigen::VectorXd::Constant(1, 4.0);      // measured JOINT_DEFAULT kd
    params.jd_pose = Eigen::VectorXd::Constant(1, -0.05);       // native JOINT_DEFAULT pose
    SafetySupervisor safety;
    pipeline.Init(md, params, &safety);

    Eigen::VectorXd measured = Eigen::VectorXd::Constant(1, -2.0);
    std::map<std::string, double> position, stiffness, damping;
    std::string error;
    CHECK(pipeline.JointDefaultStep(measured, 0.002, 3.0, 0.7, {"leg"}, &position, &stiffness, &damping, &error));
    CHECK_NEAR(stiffness.at("leg_x"), 40.0, 1e-9);   // native kp, not 100 * 0.7
    CHECK_NEAR(damping.at("leg_x"), 4.0, 1e-9);      // native kd, not 2 * 0.7
    for (int i = 0; i < 1600 && !pipeline.joint_default_complete(); ++i) {
      CHECK(pipeline.JointDefaultStep(measured, 0.002, 3.0, 0.7, {"leg"}, &position, &stiffness, &damping, &error));
    }
    CHECK(pipeline.joint_default_complete());
    CHECK_NEAR(position.at("leg_x"), -0.05, 1e-6);   // native pose, not the metadata default
    CHECK_NEAR(stiffness.at("leg_x"), 40.0, 1e-9);
  }
}

void TestNamedPolicyCatalog()
{
  // ---------------------------------------------------------------- named policy catalog ----
  {
    // Base parsing deliberately does not inspect obsolete legacy experiment assets. The
    // named resolver selects exactly one model rooted at the canonical sibling store.
    const std::string root = "/tmp/x2_policy_catalog_test";
    const std::string config_dir = root + "/config";
    const std::string hardware_dir = config_dir + "/hardware";
    const std::string store = config_dir + "/rl_model";
    ::mkdir(root.c_str(), 0755); ::mkdir(config_dir.c_str(), 0755);
    ::mkdir(hardware_dir.c_str(), 0755); ::mkdir(store.c_str(), 0755);
    ::unlink((store + "/gravity.yaml").c_str()); ::unlink((store + "/vendor.onnx").c_str());
    ::unlink((store + "/vendor.yaml").c_str()); ::unlink((store + "/vendor.motion.yaml").c_str());
    ::unlink((store + "/escape.onnx").c_str());
    { std::ofstream f(store + "/gravity.onnx", std::ios::binary | std::ios::trunc); f << "test-model-gravity"; }
    { std::ofstream f(store + "/other.onnx.bak", std::ios::trunc); f << "not a model"; }
    const std::string config_path = hardware_dir + "/named.yaml";
    {
      std::ofstream f(config_path, std::ios::trunc);
      f << "policy: {adapter: velocity, path: ../rl_model/standing.onnx, gain_multiplier: 1.0}\n"
           "tracking_policy: {adapter: tracking, path: ../rl_model/obsolete-missing.onnx, gain_multiplier: 0.7}\n"
           "policy_store: {directory: ../rl_model}\n"
           "damping: {provenance: test}\n";
    }
    HardwareConfigLoad base;
    CHECK(LoadHardwareConfigBase(config_path, &base));
    CHECK(base.errors.empty());
    CHECK(!LoadHardwareConfig(config_path, &base));  // legacy still requires every configured asset
    HardwareConfigLoad named_base;
    CHECK(LoadHardwareConfigBase(config_path, &named_base));
    ResolvedPolicySpec named;
    std::string error;
    CHECK(ResolveNamedPolicy(named_base.config, "gravity", "", &named, &error));
    CHECK(named.mode == ResolvedPolicyMode::NAMED);
    CHECK(named.family == PolicyFamily::TRACKING);
    CHECK(named.model_path.find("gravity.onnx") != std::string::npos);
    CHECK(named.store_directory == store);
    CHECK(named.model_sha256.size() == 64);
    CHECK_NEAR(named.effective_gain_multiplier, 1.0, 1e-12);
    CHECK(named.gain_source == "named-policy default");
    CHECK(!ResolveNamedPolicy(named_base.config, "../gravity", "", &named, &error));
    CHECK(error.find("name") != std::string::npos);
    CHECK(!ResolveNamedPolicy(named_base.config, "gravity.onnx", "", &named, &error));
    CHECK(!ResolveNamedPolicy(named_base.config, "missing", "", &named, &error));
    CHECK(error.find("available: gravity") != std::string::npos);

    // Exact sidecar fields control only supported named tracking timing/gain defaults.
    {
      std::ofstream f(store + "/gravity.yaml", std::ios::trunc);
      f << "schema_version: 1\nadapter: tracking\nmodel_sha256: fca22782f038fd89140515412e3252a860255cf11ad20e274d70e9f767732347\ngain_multiplier: 0.8\nmotion: {start_frame: 4, frames_per_tick: 1}\n";
    }
    CHECK(ResolveNamedPolicy(named_base.config, "gravity", "", &named, &error));
    CHECK_NEAR(named.effective_gain_multiplier, 0.8, 1e-12);
    CHECK(named.gain_source == "sidecar"); CHECK_NEAR(named.start_frame, 4.0, 1e-12);
    CHECK(!named.sidecar_sha256.empty());
    { std::ofstream f(store + "/gravity.yaml", std::ios::trunc); f << "schema_version: 1\nadapter: tracking\nmodel_sha256: 0000000000000000000000000000000000000000000000000000000000000000\n"; }
    CHECK(!ResolveNamedPolicy(named_base.config, "gravity", "", &named, &error));
    CHECK(error.find("does not match") != std::string::npos);
    { std::ofstream f(store + "/gravity.yaml", std::ios::trunc); f << "schema_version: 1\nadapter: tracking\nunknown: nope\n"; }
    CHECK(!ResolveNamedPolicy(named_base.config, "gravity", "", &named, &error));
    CHECK(error.find("unknown field") != std::string::npos);
    { std::ofstream f(store + "/gravity.yaml", std::ios::trunc); f << "schema_version: 1\nadapter: tracking\ngain_multiplier: .nan\n"; }
    CHECK(!ResolveNamedPolicy(named_base.config, "gravity", "", &named, &error));
    CHECK(error.find("gain_multiplier") != std::string::npos);

    // A candidate symlink cannot escape the selected store, even though it is a regular
    // target file. Listing remains nonfatal and reports its individual invalid status.
    { std::ofstream f("/tmp/x2_policy_catalog_escape.onnx", std::ios::trunc); f << "outside"; }
    ::unlink((store + "/escape.onnx").c_str());
    CHECK(::symlink("/tmp/x2_policy_catalog_escape.onnx", (store + "/escape.onnx").c_str()) == 0);
    CHECK(!ResolveNamedPolicy(named_base.config, "escape", "", &named, &error));
    CHECK(error.find("escapes") != std::string::npos);
    std::vector<PolicyCatalogEntry> listed;
    CHECK(ListPolicyCatalog(store, &listed, &error));
    CHECK(listed.size() == 2);  // .onnx.bak is not discoverable
    CHECK(listed[0].name == "escape" && !listed[0].valid);
    CHECK(listed[1].name == "gravity");

    // Vendor is sidecar/SDK-authoritative and stays rejected outside a sim configuration.
    { std::ofstream f(store + "/vendor.onnx", std::ios::trunc); f << "vendor"; }
    { std::ofstream f(store + "/vendor.motion.yaml", std::ios::trunc); f << "sdk: authority\n"; }
    { std::ofstream f(store + "/vendor.yaml", std::ios::trunc); f << "schema_version: 1\nadapter: vendor_tracking\nsimulation_only: false\nvendor_config: vendor.motion.yaml\n"; }
    CHECK(!ResolveNamedPolicy(named_base.config, "vendor", "", &named, &error));
    CHECK(error.find("cannot be false") != std::string::npos);
    { std::ofstream f(store + "/vendor.yaml", std::ios::trunc); f << "schema_version: 1\nadapter: vendor_tracking\nsimulation_only: true\nvendor_config: vendor.motion.yaml\n"; }
    CHECK(!ResolveNamedPolicy(named_base.config, "vendor", "", &named, &error));
    CHECK(error.find("simulation-only") != std::string::npos);
    named_base.config.sim.configured = true;
    CHECK(ResolveNamedPolicy(named_base.config, "vendor", "", &named, &error));
    CHECK(named.family == PolicyFamily::VENDOR_TRACKING && named.simulation_only);
    CHECK(!named.vendor_config_sha256.empty());

    // The historical 0.7 declaration remains informational: local tracking resolves to
    // the standing multiplier and emits an explicit migration warning.
    std::vector<ResolvedPolicySpec> legacy; std::vector<std::string> warnings;
    CHECK(ResolveLegacyPolicySpecs(named_base.config, &legacy, &warnings, &error));
    CHECK(legacy.size() == 2);
    CHECK_NEAR(legacy[1].effective_gain_multiplier, 1.0, 1e-12);
    CHECK(!warnings.empty() && warnings[0].find("informational") != std::string::npos);
  }

  {
    // Pipeline gain selector: named experiment owns its sidecar/default value while
    // standing and legacy local tracking preserve standing semantics.
    CHECK_NEAR(ResolveRuntimeGainMultiplier(true, 1, 1.0, 0.8, 0.6), 0.8, 1e-12);
    CHECK_NEAR(ResolveRuntimeGainMultiplier(true, 1, 0.7, 1.0, 0.6), 1.0, 1e-12);
    CHECK_NEAR(ResolveRuntimeGainMultiplier(false, 1, 1.0, 0.8, 0.6), 1.0, 1e-12);
    CHECK_NEAR(ResolveRuntimeGainMultiplier(false, 2, 1.0, 0.8, 0.6), 0.6, 1e-12);
    CHECK_NEAR(ResolveRuntimeGainMultiplier(true, 0, 0.7, 0.8, 0.6), 0.7, 1e-12);
  }

  {
    ControllerCliOptions options;
    std::string error;
    CHECK(ParseControllerCliOptions({"--hardware", "cfg.yaml", "--tracking-policy", "gravity", "--ros-args", "-r", "foo:=bar"}, &options, &error));
    CHECK(options.mode == ControllerCliOptions::Mode::HARDWARE && options.has_ros_args && options.tracking_policy == "gravity");
    CHECK(!ParseControllerCliOptions({"--check-config", "cfg.yaml", "--ros-args", "-r", "foo:=bar"}, &options, &error));
    CHECK(error.find("offline") != std::string::npos);
    CHECK(!ParseControllerCliOptions({"--hardware"}, &options, &error));
    CHECK(!ParseControllerCliOptions({"--hardware", "a", "--observe-only", "b"}, &options, &error));
    CHECK(ParseControllerCliOptions({"--list-policies", "--config", "cfg.yaml"}, &options, &error));
    CHECK(options.config == "cfg.yaml");
    CHECK(ParseControllerCliOptions({"--config", "cfg.yaml", "--list-policies"}, &options, &error));
    CHECK(options.config == "cfg.yaml");
    CHECK(!ParseControllerCliOptions({"--list-policies"}, &options, &error));
    CHECK(error.find("--policy-dir or --config") != std::string::npos);
    CHECK(!ParseControllerCliOptions({"--list-policies", "--config", "a", "--config", "b"}, &options, &error));
    CHECK(!ParseControllerCliOptions({"--list-policies", "--policy-dir", "x", "--tracking-policy", "gravity"}, &options, &error));

    // Config selection is order-independent for each command mode: matching selections
    // are accepted and different selections are rejected whichever flag comes first.
    CHECK(ParseControllerCliOptions({"--config", "hardware.yaml", "--hardware", "hardware.yaml"}, &options, &error));
    CHECK(options.config == "hardware.yaml");
    CHECK(ParseControllerCliOptions({"--hardware", "hardware.yaml", "--config", "hardware.yaml"}, &options, &error));
    CHECK(options.config == "hardware.yaml");
    CHECK(!ParseControllerCliOptions({"--config", "first.yaml", "--hardware", "second.yaml"}, &options, &error));
    CHECK(!ParseControllerCliOptions({"--hardware", "first.yaml", "--config", "second.yaml"}, &options, &error));

    CHECK(ParseControllerCliOptions({"--config", "check.yaml", "--check-config", "check.yaml"}, &options, &error));
    CHECK(options.config == "check.yaml");
    CHECK(ParseControllerCliOptions({"--check-config", "check.yaml", "--config", "check.yaml"}, &options, &error));
    CHECK(options.config == "check.yaml");
    CHECK(!ParseControllerCliOptions({"--config", "first.yaml", "--check-config", "second.yaml"}, &options, &error));
    CHECK(!ParseControllerCliOptions({"--check-config", "first.yaml", "--config", "second.yaml"}, &options, &error));

    CHECK(ParseControllerCliOptions({"--config", "observe.yaml", "--observe-only", "observe.yaml"}, &options, &error));
    CHECK(options.config == "observe.yaml");
    CHECK(ParseControllerCliOptions({"--observe-only", "observe.yaml", "--config", "observe.yaml"}, &options, &error));
    CHECK(options.config == "observe.yaml");
    CHECK(!ParseControllerCliOptions({"--config", "first.yaml", "--observe-only", "second.yaml"}, &options, &error));
    CHECK(!ParseControllerCliOptions({"--observe-only", "first.yaml", "--config", "second.yaml"}, &options, &error));

    // Explicit simulation mode: a runtime mode that takes a config like --hardware, accepts
    // ROS args, and is the ONLY commanding counterpart that admits a simulation-configured
    // launch. It conflicts with every other mode and is unavailable to the offline commands.
    CHECK(ParseControllerCliOptions({"--simulation", "sim.yaml", "--tracking-policy", "d5", "--ros-args", "-r", "foo:=bar"}, &options, &error));
    CHECK(options.mode == ControllerCliOptions::Mode::SIMULATION && options.has_ros_args &&
          options.config == "sim.yaml" && options.tracking_policy == "d5");
    CHECK(!ParseControllerCliOptions({"--simulation"}, &options, &error));
    CHECK(error.find("--simulation requires a value") != std::string::npos);
    CHECK(!ParseControllerCliOptions({"--hardware", "hw.yaml", "--simulation", "sim.yaml"}, &options, &error));
    CHECK(!ParseControllerCliOptions({"--simulation", "sim.yaml", "--hardware", "hw.yaml"}, &options, &error));
    CHECK(!ParseControllerCliOptions({"--list-policies", "--simulation", "sim.yaml"}, &options, &error));
    CHECK(!ParseControllerCliOptions({"--simulation", "sim.yaml", "--check-config", "sim.yaml"}, &options, &error));
    CHECK(ParseControllerCliOptions({"--config", "sim.yaml", "--simulation", "sim.yaml"}, &options, &error));
    CHECK(options.mode == ControllerCliOptions::Mode::SIMULATION && options.config == "sim.yaml");
    CHECK(ParseControllerCliOptions({"--simulation", "sim.yaml", "--config", "sim.yaml"}, &options, &error));
    CHECK(options.mode == ControllerCliOptions::Mode::SIMULATION && options.config == "sim.yaml");
    CHECK(!ParseControllerCliOptions({"--config", "first.yaml", "--simulation", "second.yaml"}, &options, &error));
    CHECK(!ParseControllerCliOptions({"--simulation", "first.yaml", "--config", "second.yaml"}, &options, &error));

    // --launch-mode is the publisher-free preflight's requested runtime mode: accepted only with
    // --check-config, only hardware|simulation, and it defaults to NONE so legacy check output is
    // unchanged. It is the SAME eligibility predicate the runtime applies before node creation.
    CHECK(ParseControllerCliOptions({"--check-config", "cfg.yaml", "--launch-mode", "hardware"}, &options, &error));
    CHECK(options.mode == ControllerCliOptions::Mode::CHECK && options.launch_mode == ControllerCliOptions::Mode::HARDWARE);
    CHECK(ParseControllerCliOptions({"--check-config", "cfg.yaml", "--launch-mode", "simulation", "--json"}, &options, &error));
    CHECK(options.launch_mode == ControllerCliOptions::Mode::SIMULATION && options.json);
    CHECK(ParseControllerCliOptions({"--check-config", "cfg.yaml"}, &options, &error));
    CHECK(options.launch_mode == ControllerCliOptions::Mode::NONE);
    CHECK(ParseControllerCliOptions({"--check-config", "cfg.yaml", "--launch-mode", "hardware", "--launch-mode", "hardware"}, &options, &error));
    CHECK(options.launch_mode == ControllerCliOptions::Mode::HARDWARE);
    CHECK(!ParseControllerCliOptions({"--check-config", "cfg.yaml", "--launch-mode", "hardware", "--launch-mode", "simulation"}, &options, &error));
    CHECK(error.find("conflicting repeated --launch-mode") != std::string::npos);
    CHECK(!ParseControllerCliOptions({"--check-config", "cfg.yaml", "--launch-mode"}, &options, &error));
    CHECK(error.find("--launch-mode requires a value") != std::string::npos);
    CHECK(!ParseControllerCliOptions({"--check-config", "cfg.yaml", "--launch-mode", "observe"}, &options, &error));
    CHECK(error.find("--launch-mode must be hardware or simulation") != std::string::npos);
    CHECK(!ParseControllerCliOptions({"--launch-mode", "hardware"}, &options, &error));
    CHECK(error.find("no mode selected") != std::string::npos);
    CHECK(!ParseControllerCliOptions({"--hardware", "hw.yaml", "--launch-mode", "hardware"}, &options, &error));
    CHECK(error.find("--launch-mode is only valid with --check-config") != std::string::npos);
    CHECK(!ParseControllerCliOptions({"--simulation", "sim.yaml", "--launch-mode", "simulation"}, &options, &error));
    CHECK(error.find("--launch-mode is only valid with --check-config") != std::string::npos);
    CHECK(!ParseControllerCliOptions({"--observe-only", "obs.yaml", "--launch-mode", "hardware"}, &options, &error));
    CHECK(error.find("--launch-mode is only valid with --check-config") != std::string::npos);
    CHECK(!ParseControllerCliOptions({"--list-policies", "--config", "cfg.yaml", "--launch-mode", "hardware"}, &options, &error));
    CHECK(error.find("--launch-mode is only valid with --check-config") != std::string::npos);
  }

  {
    const std::string raw = std::string("quote\\\" slash\\\\ control") + char(1) + "\n";
    const std::string escaped = JsonQuote(raw);
    CHECK(!escaped.empty() && escaped.front() == '"' && escaped.back() == '"');
    CHECK(escaped.find("\\\\\"") != std::string::npos);
    CHECK(escaped.find("\\\\\\\\") != std::string::npos);
    CHECK(escaped.find("\\u0001") != std::string::npos);
    CHECK(escaped.find("\\n") != std::string::npos);
  }
}

void TestSimRecoveryConfig()
{
  // ---- Sim recovery config tests ------------------------------------------------
  {
    // Recovery with sim block (no release_harness) parses successfully
    {
      const std::string path1 = WriteTempConfig(
          "policy:\n"
          "  adapter: velocity\n"
          "  path: \"../rl_model/x2_velocity_standing.onnx\"\n"
          "  expect_input: obs\n"
          "  expect_output: actions\n"
          "  gain_multiplier: 0.7\n"
          "tracking_policy:\n"
          "  adapter: tracking\n"
          "  path: \"../rl_model/standing.onnx\"\n"
          "  expect_input: obs\n"
          "  expect_output: actions\n"
          "sim:\n"
          "  recovery:\n"
          "    enabled: true\n");
      HardwareConfigLoad load;
      CHECK(LoadHardwareConfigBase(path1, &load));
      CHECK(load.config.sim.recovery.enabled);
    }
    // Recovery with valid sim config, tracking configured
    {
      const std::string path2 = WriteTempConfig(
          "policy:\n"
          "  adapter: velocity\n"
          "  path: \"standing.onnx\"\n"
          "  expect_input: obs\n"
          "  expect_output: actions\n"
          "  gain_multiplier: 0.7\n"
          "tracking_policy:\n"
          "  adapter: tracking\n"
          "  path: \"tracking.onnx\"\n"
          "  expect_input: obs\n"
          "  expect_output: actions\n"
          "sim:\n"
          "  release_harness: true\n"
          "  ctrl_file: \"/tmp/x2_hook_ctrl\"\n"
          "  recovery:\n"
          "    enabled: true\n");
      HardwareConfigLoad load;
      CHECK(LoadHardwareConfigBase(path2, &load));
      CHECK(load.config.sim.configured);
      CHECK(load.config.sim.recovery.enabled);
    }
    // Recovery without tracking_policy fails validation
    {
      const std::string path3 = WriteTempConfig(
          "policy:\n"
          "  adapter: velocity\n"
          "  path: \"standing.onnx\"\n"
          "  expect_input: obs\n"
          "  expect_output: actions\n"
          "  gain_multiplier: 0.7\n"
          "sim:\n"
          "  release_harness: true\n"
          "  ctrl_file: \"/tmp/x2_hook_ctrl\"\n"
          "  recovery:\n"
          "    enabled: true\n");
      HardwareConfigLoad load;
      CHECK(!LoadHardwareConfigBase(path3, &load));
      bool found_error = false;
      for (const auto &e : load.errors) {
        if (e.find("tracking_policy") != std::string::npos) found_error = true;
      }
      CHECK(found_error);
    }
    // Recovery with valid sim config, early_frame override, and tracking_policy
    {
      const std::string path4 = WriteTempConfig(
          "policy:\n"
          "  adapter: velocity\n"
          "  path: \"standing.onnx\"\n"
          "  expect_input: obs\n"
          "  expect_output: actions\n"
          "  gain_multiplier: 0.7\n"
          "tracking_policy:\n"
          "  adapter: tracking\n"
          "  path: \"tracking.onnx\"\n"
          "  expect_input: obs\n"
          "  expect_output: actions\n"
          "sim:\n"
          "  release_harness: true\n"
          "  ctrl_file: \"/tmp/x2_hook_ctrl\"\n"
          "  recovery:\n"
          "    enabled: true\n"
          "    early_frame: 300\n"
          "    blend_s: 0.1\n");
      HardwareConfigLoad load;
      CHECK(LoadHardwareConfigBase(path4, &load));
      CHECK(load.config.sim.recovery.enabled);
      CHECK(load.config.sim.recovery.early_frame == 300.0);
      CHECK(load.config.sim.recovery.blend_s == 0.1);
    }
  }
}

void TestGuidanceReferenceMenu()
{
  // -------------------------------------------- D5 guidance reference menu (a+8) ----------
  {
    // Admission: open only from the standing owner, with at least one verified reference
    // installed, no handover in progress and no latched safety fault.
    CHECK(ClassifyGuidanceMenuOpen(false, true, false, false, true) == GuidanceMenuVerdict::OPEN);
    CHECK(ClassifyGuidanceMenuOpen(true, true, false, false, true) ==
          GuidanceMenuVerdict::REFUSE_OBSERVE_ONLY);
    CHECK(ClassifyGuidanceMenuOpen(false, false, false, false, true) ==
          GuidanceMenuVerdict::REFUSE_NOT_CONFIGURED);
    CHECK(ClassifyGuidanceMenuOpen(false, true, true, false, true) ==
          GuidanceMenuVerdict::REFUSE_LATCHED);
    CHECK(ClassifyGuidanceMenuOpen(false, true, false, true, true) ==
          GuidanceMenuVerdict::REFUSE_DURING_BLEND);
    CHECK(ClassifyGuidanceMenuOpen(false, true, false, false, false) ==
          GuidanceMenuVerdict::REFUSE_NOT_STANDING);
    // Refusal order, same as the VAE member picker: observe-only wins over everything, and a
    // latched fault is reported before the ownership problem.
    CHECK(ClassifyGuidanceMenuOpen(true, false, true, true, false) ==
          GuidanceMenuVerdict::REFUSE_OBSERVE_ONLY);
    CHECK(ClassifyGuidanceMenuOpen(false, true, true, true, false) ==
          GuidanceMenuVerdict::REFUSE_LATCHED);
    // The operator message names the missing references instead of the policy state.
    CHECK(std::string(GuidanceMenuVerdictText(GuidanceMenuVerdict::REFUSE_NOT_CONFIGURED))
              .find("no verified guidance references") != std::string::npos);
    CHECK(std::string(GuidanceMenuVerdictText(GuidanceMenuVerdict::OPEN)) == "open");
  }
}

void TestSimBallReleaseConfig()
{
  // ------------------------------------- tennis ball release (independent of the harness band) ---
  const std::string base =
      "policy:\n"
      "  adapter: velocity\n"
      "  path: \"standing.onnx\"\n"
      "  expect_input: obs\n"
      "  expect_output: actions\n"
      "  gain_multiplier: 1.0\n";
  {
    // A sim block without the key keeps the pre-split coupling: the ball drops with the band.
    const std::string path = WriteTempConfig(
        base + "sim:\n"
               "  release_harness: true\n");
    HardwareConfigLoad load;
    CHECK(LoadHardwareConfigBase(path, &load));
    CHECK(load.config.sim.configured);
    CHECK(load.config.sim.ball_release == HardwareConfig::Sim::BallRelease::ON_ENGAGE);
  }
  {
    // `key` holds the ball after a+t and leaves the drop to the console byte.
    const std::string path = WriteTempConfig(
        base + "sim:\n"
               "  release_harness: true\n"
               "  ball_release:\n"
               "    mode: key\n"
               "    key: r\n");
    HardwareConfigLoad load;
    CHECK(LoadHardwareConfigBase(path, &load));
    CHECK(load.config.sim.ball_release == HardwareConfig::Sim::BallRelease::KEY);
    CHECK(load.config.sim.ball_release_key == 'r');
  }
  {
    // The key is optional and defaults to 'r'; `never` holds the weld for the whole launch.
    const std::string path = WriteTempConfig(
        base + "sim:\n"
               "  ball_release:\n"
               "    mode: key\n");
    HardwareConfigLoad load;
    CHECK(LoadHardwareConfigBase(path, &load));
    CHECK(load.config.sim.ball_release_key == 'r');

    const std::string never = WriteTempConfig(
        base + "sim:\n"
               "  ball_release:\n"
               "    mode: never\n");
    HardwareConfigLoad never_load;
    CHECK(LoadHardwareConfigBase(never, &never_load));
    CHECK(never_load.config.sim.ball_release == HardwareConfig::Sim::BallRelease::NEVER);
  }
  {
    // Refusals: an unknown mode, a multi-character key, a non-printable key, and a byte that the
    // console already owns.  Each must fail at load, not silently shadow the button.
    const struct { const char* label; const char* block; } cases[] = {
        {"unknown mode", "    mode: press\n"},
        {"two characters", "    mode: key\n    key: rr\n"},
        {"non printable", "    mode: key\n    key: \"\\t\"\n"},
        {"console byte", "    mode: key\n    key: a\n"},
        {"digit byte", "    mode: key\n    key: 3\n"},
    };
    for (const auto& c : cases) {
      const std::string path = WriteTempConfig(base + "sim:\n  ball_release:\n" + c.block);
      HardwareConfigLoad load;
      const bool loaded = LoadHardwareConfigBase(path, &load);
      if (loaded) std::printf("ball_release case '%s' unexpectedly loaded\n", c.label);
      CHECK(!loaded);
      bool reported = false;
      for (const auto& e : load.errors) {
        if (e.find("sim.ball_release") != std::string::npos) reported = true;
      }
      if (!reported) std::printf("ball_release case '%s' produced no sim.ball_release error\n", c.label);
      CHECK(reported);
    }
  }
}

void TestTwistCommandConfig()
{
  // ------------------------------------------------- operator velocity (command.twist) -----
  // The source is opt-in: an absent block must leave the source name and every value at the
  // defaults, because that is what keeps an old config identical to a pre-seam launch.
  const std::string base =
      "policy:\n"
      "  adapter: velocity\n"
      "  path: \"standing.onnx\"\n"
      "  expect_input: obs\n"
      "  expect_output: actions\n"
      "  gain_multiplier: 1.0\n";
  {
    const std::string path = WriteTempConfig(base + "command:\n  inference_hz: 50\n");
    HardwareConfigLoad load;
    CHECK(LoadHardwareConfigBase(path, &load));
    CHECK(load.config.command.twist_source == "zero");
    CHECK_NEAR(load.config.command.twist.forward_x, 0.5, 1e-12);
    CHECK_NEAR(load.config.command.twist.backward_x, -0.5, 1e-12);
    CHECK(load.errors.empty());
  }
  {
    // The sim block's own shape: keyboard source, forward/back only, defaults for the holds.
    const std::string path = WriteTempConfig(
        base + "command:\n"
               "  twist:\n"
               "    source: keyboard\n"
               "    forward_x: 0.4\n"
               "    backward_x: -0.3\n");
    HardwareConfigLoad load;
    CHECK(LoadHardwareConfigBase(path, &load));
    CHECK(load.errors.empty());
    CHECK(load.config.command.twist_source == "keyboard");
    CHECK_NEAR(load.config.command.twist.forward_x, 0.4, 1e-12);
    CHECK_NEAR(load.config.command.twist.backward_x, -0.3, 1e-12);
    CHECK_NEAR(load.config.command.twist.left_y, 0.0, 1e-12);
    CHECK_NEAR(load.config.command.twist.first_press_hold_ms, 350.0, 1e-12);
    CHECK_NEAR(load.config.command.twist.repeat_hold_ms, 200.0, 1e-12);
    CHECK(!load.config.command.twist.toggle);
    CHECK(!load.config.command.twist.forward_alias);
  }
  {
    // The zero source also accepts a block with values: they are inert, and the zero source has
    // nothing to validate, so `source: zero` must never refuse a table it will not read.
    const std::string path = WriteTempConfig(
        base + "command:\n"
               "  twist:\n"
               "    source: zero\n"
               "    forward_x: 0.0\n"
               "    backward_x: 0.0\n");
    HardwareConfigLoad load;
    CHECK(LoadHardwareConfigBase(path, &load));
    CHECK(load.errors.empty());
    CHECK(load.config.command.twist_source == "zero");
  }
  {
    // A bad value must fail the launch, not saturate later: the source's own Validate() is the one
    // place the ceiling is stated, so the loader has to surface its message.
    const struct { const char* label; const char* block; const char* needle; } cases[] = {
        {"unknown source", "    source: gamepad\n", "command.twist.source"},
        {"above the ceiling", "    source: keyboard\n    forward_x: 0.8\n", "command.twist forward_x"},
        {"all zero", "    source: keyboard\n    forward_x: 0.0\n    backward_x: 0.0\n",
         "command.twist velocities are all zero"},
        {"short hold", "    source: keyboard\n    repeat_hold_ms: 10\n", "repeat_hold_ms"},
        {"hold order", "    source: keyboard\n    first_press_hold_ms: 100\n    repeat_hold_ms: 200\n",
         "first_press_hold_ms"},
        {"not a number", "    source: keyboard\n    forward_x: fast\n", "command.twist.forward_x"},
    };
    for (const auto& c : cases) {
      const std::string path = WriteTempConfig(base + "command:\n  twist:\n" + c.block);
      HardwareConfigLoad load;
      const bool loaded = LoadHardwareConfigBase(path, &load);
      if (loaded) std::printf("twist case '%s' unexpectedly loaded\n", c.label);
      CHECK(!loaded);
      bool reported = false;
      for (const auto& e : load.errors) {
        if (e.find(c.needle) != std::string::npos) reported = true;
      }
      if (!reported) std::printf("twist case '%s' produced no '%s' error\n", c.label, c.needle);
      CHECK(reported);
    }
  }
  {
    // A non-map block is refused by name rather than ignored.
    const std::string path = WriteTempConfig(base + "command:\n  twist: keyboard\n");
    HardwareConfigLoad load;
    CHECK(!LoadHardwareConfigBase(path, &load));
    bool reported = false;
    for (const auto& e : load.errors) {
      if (e.find("command.twist must be a map") != std::string::npos) reported = true;
    }
    CHECK(reported);
  }
}
