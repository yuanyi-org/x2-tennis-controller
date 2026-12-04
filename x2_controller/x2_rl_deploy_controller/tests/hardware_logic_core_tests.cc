// Hardware standing-release logic tests: torso kinematics, policy-metadata parsing, the velocity
// and tracking adapters and the joint command pipeline.  No ROS, no robot.
//
// tests/hardware_logic_fixtures.h owns the fixtures, the helpers and the section declarations.
// This file also owns the suite's one main().

#include "hardware_logic_fixtures.h"

void TestX2TorsoKinematics()
{
  // ------------------------------------------------------------ X2 torso kinematics ----
  {
    const Eigen::Quaternionf pelvis(0.945680943F, 0.100645320F,
                                    -0.073073772F, 0.300363610F);
    Eigen::Quaternionf torso;
    std::string error;
    CHECK(ComputeX2TorsoOrientation(pelvis, Eigen::Vector3f::Zero(), &torso, &error));
    CHECK(error.empty());
    CHECK(torso.toRotationMatrix().isApprox(pelvis.toRotationMatrix(), 1e-6F));

    // Independent MJCF FK fixture: pelvis ZYX=(0.6,-0.2,0.15), mixed waist axes.
    // This catches reversed composition, a world-frame waist yaw, and axis swaps.
    const Eigen::Vector3f waist(-1.3F, 0.35F, -0.25F);
    const Eigen::Quaternionf expected(0.935187541F, 0.064366728F,
                                      0.202336175F, -0.283445337F);
    CHECK(ComputeX2TorsoOrientation(pelvis, waist, &torso, &error));
    CHECK(torso.toRotationMatrix().isApprox(expected.toRotationMatrix(), 1e-6F));
    CHECK_NEAR(torso.norm(), 1.0F, 1e-6);

    // Quaternions may have either sign and small norm error; normalize, not zero.
    Eigen::Quaternionf scaled = pelvis;
    scaled.coeffs() *= -1.01F;
    CHECK(ComputeX2TorsoOrientation(scaled, waist, &torso, &error));
    CHECK(torso.toRotationMatrix().isApprox(expected.toRotationMatrix(), 1e-6F));

    const Eigen::Quaternionf before = torso;
    CHECK(!ComputeX2TorsoOrientation(Eigen::Quaternionf(0, 0, 0, 0), waist, &torso, &error));
    CHECK(error.find("pelvis") != std::string::npos);
    CHECK(torso.coeffs() == before.coeffs());
    Eigen::Vector3f invalid_waist = waist;
    invalid_waist.y() = std::numeric_limits<float>::quiet_NaN();
    CHECK(!ComputeX2TorsoOrientation(pelvis, invalid_waist, &torso, &error));
    CHECK(error.find("waist") != std::string::npos);
    Eigen::Quaternionf invalid_pelvis = pelvis;
    invalid_pelvis.w() = std::numeric_limits<float>::infinity();
    CHECK(!ComputeX2TorsoOrientation(invalid_pelvis, waist, &torso, &error));
  }
  {
    // Use reconstructed torso orientation for BOTH entry heading and live obs.
    // IMU gyro/gravity remain pelvis-frame, and the velocity adapter ignores FK.
    const int n = 31;
    PolicyMetadata md = TestMetadata(n);
    md.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b",
                            "base_ang_vel", "joint_pos", "joint_vel", "actions"};
    md.observation_terms_scale.assign(7, 1.0);
    md.command_names = {"motion"};
    TrackingAdapter adapter;
    adapter.Init(md, "obs", "actions", "torso_link", {"torso_link"});
    VelocityAdapter velocity;
    velocity.Init(TestMetadata(n), "obs", "actions");
    AdapterObsContext ctx;
    ctx.joint_pos = Eigen::VectorXf::Zero(n);
    ctx.joint_vel = Eigen::VectorXf::Constant(n, 0.2F);
    ctx.prev_action = Eigen::VectorXf::Constant(n, -0.3F);
    ctx.ang_vel = Eigen::Vector3f(0.17F, -0.11F, 0.23F);
    ctx.projected_gravity = Eigen::Vector3f(-0.2F, 0.1F, -0.974679F);
    const Eigen::Quaternionf pelvis(0.945680943F, 0.100645320F,
                                    -0.073073772F, 0.300363610F);
    const Eigen::Quaternionf expected_start(0.935187541F, 0.064366728F,
                                            0.202336175F, -0.283445337F);
    const Eigen::Quaternionf expected_live(0.841587292F, 0.205063274F,
                                           -0.108169135F, 0.487831243F);
    std::string error;
    CHECK(ComputeX2TorsoOrientation(pelvis, Eigen::Vector3f(-1.3F, 0.35F, -0.25F),
                                    &ctx.robot_anchor_quat_w, &error));
    const Eigen::Quaternionf reference =
        Eigen::AngleAxisf(-0.8F, Eigen::Vector3f::UnitZ()) * expected_start;
    adapter.BeginTracking(ctx.robot_anchor_quat_w, ctx.joint_pos, ctx.joint_vel,
                           reference, 0.0, 1.0);
    Eigen::VectorXf start_obs, live_obs, velocity_before, velocity_after;
    CHECK(adapter.BuildObservation(ctx, &start_obs, &error));
    const float identity6[] = {1, 0, 0, 1, 0, 0};
    for (int i = 0; i < 6; ++i) CHECK_NEAR(start_obs(62 + i), identity6[i], 1e-6);
    CHECK(velocity.BuildObservation(ctx, &velocity_before, &error));

    CHECK(ComputeX2TorsoOrientation(pelvis, Eigen::Vector3f(0.4F, -0.15F, 0.2F),
                                    &ctx.robot_anchor_quat_w, &error));
    CHECK(adapter.BuildObservation(ctx, &live_obs, &error));
    const Eigen::Matrix3f expected_rel =
        expected_live.toRotationMatrix().transpose() * expected_start.toRotationMatrix();
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 2; ++col) {
        CHECK_NEAR(live_obs(62 + 2 * row + col), expected_rel(row, col), 1e-6);
      }
    }
    CHECK(live_obs.head(62) == start_obs.head(62));
    CHECK(live_obs.tail(96) == start_obs.tail(96));
    CHECK(velocity.BuildObservation(ctx, &velocity_after, &error));
    CHECK(velocity_before == velocity_after);
    CHECK(live_obs.segment(68, 3) == ctx.ang_vel);

    // Re-entry (including a standing->tracking switch) uses the new torso heading.
    adapter.BeginTracking(ctx.robot_anchor_quat_w, ctx.joint_pos, ctx.joint_vel,
                           expected_live, 0.0, 1.0);
    CHECK(adapter.BuildObservation(ctx, &live_obs, &error));
    for (int i = 0; i < 6; ++i) CHECK_NEAR(live_obs(62 + i), identity6[i], 1e-6);
    ctx.robot_anchor_quat_w.coeffs().setZero();
    CHECK(!adapter.BuildObservation(ctx, &live_obs, &error));
    CHECK(error.find("robot anchor quaternion") != std::string::npos);
  }
}

void TestMetadataParsing()
{
  // ---------------------------------------------------------------- metadata parsing ----
  {
    PolicyMetadata md;
    std::string    error;
    CHECK(ParsePolicyMetadata(TestMetadataStrings(), &md, &error));
    CHECK(error.empty());
    CHECK(md.joint_names.size() == 31);
    CHECK(md.term_sizes.at("command") == 3);
    CHECK(md.term_sizes.at("joint_pos") == 31);
  }
  {
    // Missing key is an actionable error naming the key.
    auto raw    = TestMetadataStrings();
    raw.erase("joint_stiffness");
    PolicyMetadata md;
    std::string    error;
    CHECK(!ParsePolicyMetadata(raw, &md, &error));
    CHECK(error.find("joint_stiffness") != std::string::npos);
  }
  {
    // Wrong length names the key and the counts.
    auto raw    = TestMetadataStrings();
    raw["action_scale"] = "0.25,0.25";
    PolicyMetadata md;
    std::string    error;
    CHECK(!ParsePolicyMetadata(raw, &md, &error));
    CHECK(error.find("action_scale") != std::string::npos && error.find("2") != std::string::npos);
  }
  {
    // Duplicate joint names are rejected.
    auto raw    = TestMetadataStrings();
    raw["joint_names"] = "a,b,a";
    raw["default_joint_pos"] = "0,0,0";
    raw["joint_stiffness"] = "1,1,1";
    raw["joint_damping"] = "1,1,1";
    raw["action_scale"] = "1,1,1";
    PolicyMetadata md;
    std::string    error;
    CHECK(!ParsePolicyMetadata(raw, &md, &error));
    CHECK(error.find("duplicate") != std::string::npos);
  }
  {
    // The 112-wide tennis metadata: 31 per-JOINT vectors, 29 per-ACTION names and scales, and the
    // ball history last.  The two length rules differ, so a parser that applies one length to every
    // key either refuses this export or accepts an action vector of the wrong width.
    std::string action_names;
    std::string action_scales;
    for (int i = 0; i < 29; ++i) {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "joint_%02d", i);
      action_names += (i ? "," : "") + std::string(buf);
      action_scales += (i ? "," : "") + std::string("0.25");
    }
    std::string scales_per_joint = action_scales;
    for (int i = 29; i < 31; ++i) scales_per_joint += ",0.25";
    auto raw = TestMetadataStrings();
    raw["action_joint_names"]      = action_names;
    raw["action_scale"]            = action_scales;
    raw["observation_names"]       = "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command,ball_hist_pelvis";
    raw["observation_terms_scale"] = "1,1,1,1,1,1,1";
    PolicyMetadata md;
    std::string    error;
    CHECK(ParsePolicyMetadata(raw, &md, &error));
    CHECK(error.empty());
    CHECK(PolicyActionWidth(md) == 29);
    CHECK(md.term_sizes.at("actions") == 29);
    CHECK(VelocityObservationWidth(md) == 112);

    // `action_scale` is per ACTION, so a 31-value vector belongs to an export that names no action
    // order and is refused against 29 named actions rather than silently indexing the first 29.
    raw["action_scale"] = scales_per_joint;
    CHECK(!ParsePolicyMetadata(raw, &md, &error));
    CHECK(error.find("action_scale") != std::string::npos);

    // An action name that is not a declared joint is refused: the action -> joint map is built from
    // these names, so an unknown one would index a joint the export did not declare.
    raw["action_joint_names"] = action_names + ",head_yaw_joint";
    raw["action_scale"]       = action_scales + ",0.25";
    CHECK(!ParsePolicyMetadata(raw, &md, &error));
    CHECK(error.find("head_yaw_joint") != std::string::npos);
  }

  {
    // Missing processing declarations are accepted only under the explicitly named legacy
    // profile. Named-policy loading will use REQUIRE_EXPORTED_OBSERVATION_CONTRACT.
    auto raw = TestMetadataStrings();
    PolicyMetadata md;
    std::string error;
    CHECK(!ParsePolicyMetadata(raw, &md, &error, MetadataCompatibilityProfile::REQUIRE_EXPORTED_OBSERVATION_CONTRACT));
    CHECK(error.find("history") != std::string::npos);
    raw["observation_terms_history_length"] = "0,0,0,0,0,0";
    raw["observation_terms_flatten_history_dim"] = "1,1,1,1,1,1";
    raw["observation_terms_clip"] = "-inf;inf,-inf;inf,-inf;inf,-inf;inf,-inf;inf,-inf;inf";
    CHECK(ParsePolicyMetadata(raw, &md, &error, MetadataCompatibilityProfile::REQUIRE_EXPORTED_OBSERVATION_CONTRACT));
    CHECK(md.has_supported_observation_contract);
    raw["observation_terms_history_length"] = "0,0,1,0,0,0";
    CHECK(!ParsePolicyMetadata(raw, &md, &error, MetadataCompatibilityProfile::REQUIRE_EXPORTED_OBSERVATION_CONTRACT));
    CHECK(error.find("zero history") != std::string::npos);
    raw["observation_terms_history_length"] = "0,0,0,0,0,0";
    raw["observation_terms_clip"] = "-1;1,-inf;inf,-inf;inf,-inf;inf,-inf;inf,-inf;inf";
    CHECK(!ParsePolicyMetadata(raw, &md, &error, MetadataCompatibilityProfile::REQUIRE_EXPORTED_OBSERVATION_CONTRACT));
    CHECK(error.find("unbounded") != std::string::npos);
    raw["observation_terms_clip"] = "-inf;inf,-inf;inf,-inf;inf,-inf;inf,-inf;inf,-inf;inf";
    raw["observation_terms_flatten_history_dim"] = "1,1,0,1,1,1";
    CHECK(!ParsePolicyMetadata(raw, &md, &error, MetadataCompatibilityProfile::REQUIRE_EXPORTED_OBSERVATION_CONTRACT));
    CHECK(error.find("flatten") != std::string::npos);
  }
  {
    // Metadata parsing never applies the old unknown-term-as-joint-sized fallback.
    auto raw = TestMetadataStrings();
    raw["observation_names"] = "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,unknown_term";
    PolicyMetadata md;
    std::string error;
    CHECK(ParsePolicyMetadata(raw, &md, &error));
    CHECK(md.term_sizes.at("unknown_term") == -1);
    raw["observation_terms_scale"] = "[1,1],1,1,1,1,1";
    CHECK(!ParsePolicyMetadata(raw, &md, &error));
    CHECK(error.find("per-element") != std::string::npos);
  }
}

void TestVelocityAdapter()
{
  // ---------------------------------------------------------------- velocity adapter ----
  {
    VelocityAdapter adapter;
    PolicyMetadata  md = TestMetadata();
    adapter.Init(md, "obs", "actions");
    std::string error;
    CHECK(adapter.Validate(&error));
    CHECK(error.empty());
  }
  {
    // A different observation layout must be rejected, not guessed around.
    VelocityAdapter adapter;
    PolicyMetadata  md          = TestMetadata();
    md.observation_names        = {"base_ang_vel", "projected_gravity", "joint_pos", "base_lin_vel", "actions", "command"};
    adapter.Init(md, "obs", "actions");
    std::string error;
    CHECK(!adapter.Validate(&error));
    CHECK(error.find("velocity adapter") != std::string::npos);
  }
  {
    // Non-1.0 observation scales are rejected: the normalizer stays inside the model.
    VelocityAdapter adapter;
    PolicyMetadata  md              = TestMetadata();
    md.observation_terms_scale[2]   = 0.5;
    adapter.Init(md, "obs", "actions");
    std::string error;
    CHECK(!adapter.Validate(&error));
    CHECK(error.find("joint_pos") != std::string::npos);
  }
  {
    VelocityAdapter adapter;
    adapter.Init(TestMetadata(), "obs", "actions");

    AdapterObsContext ctx;
    const int         n = 31;
    ctx.joint_pos           = Eigen::VectorXf::Constant(n, 0.2F);
    ctx.joint_vel           = Eigen::VectorXf::Zero(n);
    ctx.prev_action         = Eigen::VectorXf::Zero(n);
    ctx.ang_vel             = Eigen::Vector3f(0.1F, 0.0F, 0.0F);
    // Upright: gravity in body frame is (0, 0, -1).
    ctx.projected_gravity   = Eigen::Vector3f(0.0F, 0.0F, -1.0F);

    Eigen::VectorXf obs;
    std::string     error;
    CHECK(adapter.BuildObservation(ctx, &obs, &error));
    CHECK(error.empty());
    CHECK(obs.size() == 102);
    // Term order: base_ang_vel(0..2) projected_gravity(3..5) joint_pos(6..36) ...
    CHECK_NEAR(obs(0), 0.1, 1e-6);
    CHECK_NEAR(obs(3), 0.0, 1e-6);
    CHECK_NEAR(obs(4), 0.0, 1e-6);
    CHECK_NEAR(obs(5), -1.0, 1e-6);
    // joint_pos term = measured - default; joint_01 default is 0.1 (1 % 3).
    CHECK_NEAR(obs(6 + 1), 0.2 - 0.1, 1e-6);
    // actions term is zero, command term is zero.
    CHECK_NEAR(obs(6 + 2 * n + 0), 0.0, 1e-6);
    CHECK_NEAR(obs(6 + 3 * n), 0.0, 1e-6);
  }
  {
    // A non-finite sensor value fails closed (caller latches).
    VelocityAdapter adapter;
    adapter.Init(TestMetadata(), "obs", "actions");
    AdapterObsContext ctx;
    const int         n = 31;
    ctx.joint_pos           = Eigen::VectorXf::Constant(n, 0.2F);
    ctx.joint_vel           = Eigen::VectorXf::Zero(n);
    ctx.joint_vel(5)        = std::nanf("");
    ctx.prev_action         = Eigen::VectorXf::Zero(n);
    ctx.projected_gravity   = Eigen::Vector3f(0.0F, 0.0F, -1.0F);
    Eigen::VectorXf obs;
    std::string     error;
    CHECK(!adapter.BuildObservation(ctx, &obs, &error));
    CHECK(error.find("joint_vel") != std::string::npos);
  }
  {
    // A non-unit projected gravity fails: it is the first symptom of a bad quaternion.
    VelocityAdapter adapter;
    adapter.Init(TestMetadata(), "obs", "actions");
    AdapterObsContext ctx;
    const int         n = 31;
    ctx.joint_pos         = Eigen::VectorXf::Constant(n, 0.2F);
    ctx.joint_vel         = Eigen::VectorXf::Zero(n);
    ctx.prev_action       = Eigen::VectorXf::Zero(n);
    ctx.projected_gravity = Eigen::Vector3f(0.5F, 0.5F, 0.5F);
    Eigen::VectorXf obs;
    std::string     error;
    CHECK(!adapter.BuildObservation(ctx, &obs, &error));
    CHECK(error.find("projected_gravity") != std::string::npos);
  }
  {
    // Target conversion: q = default + a * scale, gains scaled.
    VelocityAdapter adapter;
    adapter.Init(TestMetadata(), "obs", "actions");
    Eigen::VectorXf action = Eigen::VectorXf::Constant(31, 2.0F);
    AdapterTarget   target;
    std::string     error;
    CHECK(adapter.BuildTarget(action, 0.7, &target, &error));
    CHECK_NEAR(target.position(0), 0.0 + 2.0 * 0.25, 1e-9);
    CHECK_NEAR(target.stiffness(0), 100.0 * 0.7, 1e-9);
    CHECK_NEAR(target.damping(0), 2.0 * 0.7, 1e-9);
  }
}

// ------------------------------------------------- velocity width and the ball term -------
//
// The deployed tennis export declares the same six velocity terms followed by `ball_pos` LAST
// (three values): 102 + 3 = 105.  The standing export declares only the six and is 102 wide.  Both
// widths, and the accepted term order, are derived from the export's own observation_names, so
// there is no "ball term enabled" flag that could disagree with the model.  These checks pin both
// layouts, the last position of `ball_pos`, the zero placeholder when no estimate exists and the
// refusal of every other order.  The last block does the same for the 112-wide layout, whose last
// term is the ball history and whose actions cover 29 of the 31 joints.
namespace
{
/// A context the velocity adapter accepts, with a distinctive ball position when `ball_valid`.
AdapterObsContext VelocityContext(const Eigen::Vector3f &ball_pos_plate, bool ball_valid)
{
  AdapterObsContext ctx;
  const int         n = 31;
  ctx.joint_pos         = Eigen::VectorXf::Constant(n, 0.2F);
  ctx.joint_vel         = Eigen::VectorXf::Zero(n);
  ctx.prev_action       = Eigen::VectorXf::Zero(n);
  ctx.ang_vel           = Eigen::Vector3f(0.1F, 0.0F, 0.0F);
  ctx.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);
  ctx.ball_pos_plate    = ball_pos_plate;
  ctx.has_ball_pos      = ball_valid;
  return ctx;
}

PolicyMetadata TennisMetadata()
{
  PolicyMetadata md = TestMetadata();
  md.observation_names.push_back("ball_pos");
  md.observation_terms_scale.push_back(1.0);
  return md;
}

/// The 112-wide tennis history export (2026-11-05 export): the same 31 joints, but only the 29
/// joints it drives are named as actions, so `actions` is 29 wide instead of the joint count.  The
/// two trailing fixture joints stand in for `head_yaw_joint` and `head_pitch_joint`, which the real
/// export leaves out of `action_joint_names` while keeping them in `joint_names`.  The action ->
/// joint map is the one ParsePolicyMetadata builds for that order, so the conversion below reads
/// indices the way a loaded export's metadata does.
PolicyMetadata TennisHistoryMetadata()
{
  PolicyMetadata md = TestMetadata();
  for (int i = 0; i + 2 < 31; ++i) {
    md.action_joint_names.push_back(md.joint_names[static_cast<size_t>(i)]);
    md.action_joint_indices.push_back(i);
  }
  md.action_scale.assign(29, 0.25);
  md.observation_names.push_back("ball_hist_pelvis");
  md.observation_terms_scale.push_back(1.0);
  return md;
}

/// A context the velocity adapter accepts for the 112-wide layout: 31-joint state, a 29-value raw
/// action history, and three ball-history samples.  `has_history` is the accessor's validity flag,
/// and each sample carries a distinctive position and age so the wire order is observable.
AdapterObsContext HistoryContext(bool has_history)
{
  AdapterObsContext ctx;
  const int         n = 31;
  ctx.joint_pos         = Eigen::VectorXf::Constant(n, 0.2F);
  ctx.joint_vel         = Eigen::VectorXf::Zero(n);
  ctx.prev_action       = Eigen::VectorXf::Zero(29);
  ctx.ang_vel           = Eigen::Vector3f(0.1F, 0.0F, 0.0F);
  ctx.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);
  ctx.has_ball_history  = has_history;
  for (int sample = 0; sample < kBallHistorySampleCount; ++sample) {
    ctx.ball_history_samples[static_cast<size_t>(sample)].ball_center_pelvis =
        Eigen::Vector3f(static_cast<float>(3 * sample + 1), static_cast<float>(3 * sample + 2),
                        static_cast<float>(3 * sample + 3));
    ctx.ball_history_samples[static_cast<size_t>(sample)].age_s =
        0.01F * static_cast<float>(sample + 1);
  }
  return ctx;
}
}  // namespace

void TestVelocityBallObservation()
{
  {  // Six-term standing layout: unchanged width, still valid, no ball data consumed.
    const PolicyMetadata md = TestMetadata();
    CHECK(VelocityObservationWidth(md) == 102);
    CHECK(!VelocityObservationDeclaresBall(md));  // the runtime fills no ball term for this export
    VelocityAdapter adapter;
    adapter.Init(md, "obs", "actions");
    std::string error;
    CHECK(adapter.Validate(&error));
    CHECK(error.empty());
    Eigen::VectorXf obs;
    CHECK(adapter.BuildObservation(VelocityContext(Eigen::Vector3f(9.0F, 9.0F, 9.0F), true), &obs, &error));
    CHECK(obs.size() == 102);
  }
  {  // Seven-term tennis layout: ball_pos last, 105 wide, values in the last three slots.
    const PolicyMetadata md = TennisMetadata();
    CHECK(VelocityObservationWidth(md) == 105);
    CHECK(VelocityObservationDeclaresBall(md));  // the runtime fills and counts this term
    VelocityAdapter adapter;
    adapter.Init(md, "obs", "actions");
    std::string error;
    CHECK(adapter.Validate(&error));
    CHECK(error.empty());

    Eigen::VectorXf standing_obs;
    VelocityAdapter standing_adapter;
    standing_adapter.Init(TestMetadata(), "obs", "actions");
    const AdapterObsContext ctx = VelocityContext(Eigen::Vector3f(0.25F, -0.5F, 0.0327F), true);
    CHECK(standing_adapter.BuildObservation(ctx, &standing_obs, &error));

    Eigen::VectorXf obs;
    CHECK(adapter.BuildObservation(ctx, &obs, &error));
    CHECK(error.empty());
    CHECK(obs.size() == 105);
    // The standing terms are the same 102 values, in the same order: only the tail is new.
    CHECK(obs.head(102) == standing_obs);
    CHECK_NEAR(obs(102), 0.25, 1e-6);
    CHECK_NEAR(obs(103), -0.5, 1e-6);
    CHECK_NEAR(obs(104), 0.0327, 1e-6);
  }
  {  // No estimate yet: validity false writes zeros and leaves the other terms untouched.
    VelocityAdapter adapter;
    adapter.Init(TennisMetadata(), "obs", "actions");
    std::string error;
    Eigen::VectorXf obs;
    CHECK(adapter.BuildObservation(VelocityContext(Eigen::Vector3f(9.0F, 9.0F, 9.0F), false), &obs, &error));
    CHECK(obs.size() == 105);
    CHECK(obs.tail(3) == Eigen::Vector3f::Zero());
  }
  {  // ball_pos anywhere but last is refused by name: it is appended, never inserted.
    PolicyMetadata md = TestMetadata();
    md.observation_names = {"base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
                            "ball_pos",    "actions",           "command"};
    md.observation_terms_scale.assign(7, 1.0);
    CHECK(VelocityObservationWidth(md) == -1);
    VelocityAdapter adapter;
    adapter.Init(md, "obs", "actions");
    std::string error;
    CHECK(!adapter.Validate(&error));
    CHECK(error.find("velocity adapter") != std::string::npos);
    CHECK(error.find("ball_pos") != std::string::npos);
  }
  {  // A seventh term that is not ball_pos is refused, and so is a missing one.
    PolicyMetadata md = TestMetadata();
    md.observation_names.push_back("base_lin_vel");
    md.observation_terms_scale.push_back(1.0);
    CHECK(VelocityObservationWidth(md) == -1);

    md = TestMetadata();
    md.observation_names.pop_back();
    md.observation_terms_scale.pop_back();
    CHECK(VelocityObservationWidth(md) == -1);
  }
  {  // A non-finite ball value fails closed instead of entering the observation.
    VelocityAdapter adapter;
    adapter.Init(TennisMetadata(), "obs", "actions");
    std::string error;
    Eigen::VectorXf obs;
    const Eigen::Vector3f nan_ball(std::nanf(""), 0.0F, 0.0F);
    CHECK(!adapter.BuildObservation(VelocityContext(nan_ball, true), &obs, &error));
    CHECK(error.find("ball_pos") != std::string::npos);
  }
  {  // The 112-wide history layout: the same six terms, then `ball_hist_pelvis` LAST, over metadata
    // that names 29 action joints.  So `actions` is 29 wide over the same 31 joints and the
    // observation is 112 wide: base_ang_vel(3) projected_gravity(3) joint_pos(31) joint_vel(31)
    // actions(29) command(3) ball_hist_pelvis(12), in wire order, appended and never inserted.
    const PolicyMetadata md = TennisHistoryMetadata();
    CHECK(PolicyActionWidth(md) == 29);
    CHECK(VelocityObservationWidth(md) == 112);
    CHECK(VelocityObservationDeclaresBallHistory(md));  // the runtime fills this term
    CHECK(!VelocityObservationDeclaresBall(md));         // but not the single `ball_pos` term
    VelocityAdapter adapter;
    adapter.Init(md, "obs", "actions");
    std::string error;
    CHECK(adapter.Validate(&error));
    CHECK(error.empty());

    AdapterObsContext ctx = HistoryContext(true);
    for (int i = 0; i < 29; ++i) ctx.prev_action(i) = 0.5F + 0.01F * static_cast<float>(i);
    ctx.command = Eigen::Vector3f(0.2F, -0.3F, 0.4F);
    Eigen::VectorXf obs;
    CHECK(adapter.BuildObservation(ctx, &obs, &error));
    CHECK(error.empty());
    CHECK(obs.size() == 112);
    // base_ang_vel [0..2], projected_gravity [3..5], joint_pos [6..36], joint_vel [37..67].
    CHECK(obs.segment(0, 3) == ctx.ang_vel);
    CHECK(obs.segment(3, 3) == ctx.projected_gravity);
    CHECK(obs.segment(37, 31) == ctx.joint_vel);
    // actions [68..96] is the PREVIOUS RAW ACTION, 29 values, not the 31-joint count.
    CHECK(obs.segment(68, 29) == ctx.prev_action);
    // command [97..99], then the twelve history values [100..111] in wire order.
    CHECK(obs.segment(97, 3) == ctx.command);
    const float expected_history[12] = {1.0F, 2.0F, 3.0F, 0.01F, 4.0F,  5.0F,
                                        6.0F, 0.02F, 7.0F, 8.0F,  9.0F, 0.03F};
    for (int i = 0; i < 12; ++i) CHECK_NEAR(obs(100 + i), expected_history[i], 1e-6);

    // The age is an INPUT, so it is clipped to what training fed the actor: 1.0 s
    // (`BALL_HISTORY_AGE_CLIP_S`).  Without the clip a stalled publisher hands the policy a number
    // far outside its trained band, which is out-of-distribution state and not a warning flag.
    AdapterObsContext stalled = HistoryContext(true);
    stalled.ball_history_samples[0].age_s = 0.5F;
    stalled.ball_history_samples[1].age_s = 4.0F;
    stalled.ball_history_samples[2].age_s = 30.0F;
    CHECK(adapter.BuildObservation(stalled, &obs, &error));
    CHECK_NEAR(obs(103), 0.5, 1e-6);   // inside the trained band: unchanged
    CHECK_NEAR(obs(107), 1.0, 1e-6);   // clipped
    CHECK_NEAR(obs(111), 1.0, 1e-6);   // clipped, and never above the clip
  }
  {  // A 29-action export maps onto the 31 joints BY NAME.  The action order is reversed here so the
    // mapping is observable: action i drives joint 28 - i, `action_scale` is read at the ACTION
    // index and the default pose at the JOINT index.  The two joints the export does not command
    // are held at the operator hold target with their own exported gains; without a hold target the
    // export is refused, because those joints still need a position on every tick.
    PolicyMetadata md = TennisHistoryMetadata();
    std::reverse(md.action_joint_names.begin(), md.action_joint_names.end());
    std::reverse(md.action_joint_indices.begin(), md.action_joint_indices.end());
    AdapterTarget target;
    std::string   error;
    VelocityAdapter unheld;
    unheld.Init(md, "obs", "actions");
    CHECK(!unheld.BuildTarget(Eigen::VectorXf::Zero(29), 1.0, &target, &error));
    CHECK(error.find("29") != std::string::npos);
    CHECK(error.find("31") != std::string::npos);
    CHECK(error.find("hold target") != std::string::npos);

    Eigen::VectorXd hold = Eigen::VectorXd::Zero(31);
    hold(29)             = 0.28;  // stands in for head_yaw_joint
    hold(30)             = 0.06;  // stands in for head_pitch_joint
    VelocityAdapter held;
    held.Init(md, "obs", "actions", hold);
    CHECK(held.BuildTarget(Eigen::VectorXf::Constant(29, 2.0F), 0.5, &target, &error));
    CHECK(error.empty());
    CHECK(target.position.size() == 31);
    for (int i = 0; i < 29; ++i) {
      const int joint = 28 - i;
      CHECK_NEAR(target.position(joint), md.default_joint_pos[static_cast<size_t>(joint)] + 2.0 * 0.25, 1e-9);
      CHECK_NEAR(target.stiffness(joint), 50.0, 1e-9);
      CHECK_NEAR(target.damping(joint), 1.0, 1e-9);
    }
    // The held joints keep their own exported gains and take no action.
    CHECK_NEAR(target.position(29), 0.28, 1e-9);
    CHECK_NEAR(target.position(30), 0.06, 1e-9);
    CHECK_NEAR(target.stiffness(29), 50.0, 1e-9);
    CHECK_NEAR(target.damping(30), 1.0, 1e-9);
  }
}

void TestPipeline()
{
  // ---------------------------------------------------------------- pipeline ------------
  {
    JointCommandPipeline pipeline;
    JointCommandPipeline::Params params;
    const int    n = 31;
    PolicyMetadata md = TestMetadata(n);
    for (int i = 0; i < n; ++i) {
      const std::string name = "joint_" + std::to_string(i);
      md.joint_names[static_cast<size_t>(i)] = name;
      params.limits[name] = {-1.0, 1.0};
    }
    // Keep defaults matching the metadata arrays.
    for (int i = 0; i < n; ++i) {
      md.default_joint_pos[static_cast<size_t>(i)] = 0.0;
      md.action_scale[static_cast<size_t>(i)]      = 0.25;
      md.joint_stiffness[static_cast<size_t>(i)]   = 100.0;
      md.joint_damping[static_cast<size_t>(i)]     = 2.0;
    }
    SafetySupervisor safety;
    pipeline.Init(md, params, &safety);

    // No joint-limit clamp on the policy target (BeyondMimic sec. 4.4: the action is an
    // intermediate variable shaping torque, intentionally not clipped by kinematic
    // limits): q_raw = 2.5 passes through on the FIRST cycle, without a slew ramp.
    Eigen::VectorXf action = Eigen::VectorXf::Constant(n, 10.0F);  // q_raw = 2.5, no clamp
    Eigen::VectorXd measured = Eigen::VectorXd::Zero(n);
    std::map<std::string, double> position, stiffness, damping;
    std::string error;
    CHECK(pipeline.Step(action, measured, 0.002, 0.7, {"arm", "head", "leg", "waist"}, &position, &stiffness, &damping, &error));
    CHECK_NEAR(position.at(md.joint_names[0]), 2.5, 1e-9);
    CHECK_NEAR(stiffness.at(md.joint_names[0]), 70.0, 1e-9);
    CHECK_NEAR(damping.at(md.joint_names[0]), 1.4, 1e-9);
    // Non-finite actions fail closed (adapter + pipeline guard).
    action = Eigen::VectorXf::Constant(n, std::numeric_limits<float>::quiet_NaN());
    CHECK(!pipeline.Step(action, measured, 0.002, 0.7, {"arm", "head", "leg", "waist"}, &position, &stiffness, &damping, &error));
  }
  {
    // A 29-action export: the pipeline is where the config's hold target (`joint_default.pose`,
    // carried as Params::jd_pose) reaches the conversion, so the two joints the policy does not
    // command are emitted at their hold position, with their own exported gains, instead of being
    // dropped from the command set.
    JointCommandPipeline pipeline;
    JointCommandPipeline::Params params;
    params.blend_s = 0.0;
    params.jd_pose = Eigen::VectorXd::Zero(31);
    params.jd_pose(29) = 0.28;  // stands in for head_yaw_joint
    params.jd_pose(30) = 0.06;  // stands in for head_pitch_joint
    const PolicyMetadata md = TennisHistoryMetadata();
    SafetySupervisor safety;
    pipeline.Init(md, params, &safety);
    std::map<std::string, double> position, stiffness, damping;
    std::string error;
    CHECK(pipeline.Step(Eigen::VectorXf::Constant(29, 2.0F), Eigen::VectorXd::Zero(31), 0.002, 1.0, {}, &position,
                        &stiffness, &damping, &error));
    CHECK(position.size() == 31);
    CHECK_NEAR(position.at(md.joint_names[29]), 0.28, 1e-9);
    CHECK_NEAR(position.at(md.joint_names[30]), 0.06, 1e-9);
    CHECK_NEAR(stiffness.at(md.joint_names[29]), 100.0, 1e-9);
  }
  {
    // No target slew limiting: signed jumps pass on both leg and head joints,
    // independent of control period, previous targets, or engagement/reset history.
    JointCommandPipeline pipeline;
    JointCommandPipeline::Params params;
    params.blend_s = 0.0;
    PolicyMetadata md = TestMetadata(2);
    md.joint_names = {"left_ankle_pitch_joint", "head_yaw_joint"};
    md.default_joint_pos = {0.0, 0.0};
    md.action_scale = {1.0, 1.0};
    md.joint_stiffness = {40.0, 3.4};
    md.joint_damping = {3.0, 0.114};
    SafetySupervisor safety;
    pipeline.Init(md, params, &safety);
    Eigen::VectorXd measured = Eigen::VectorXd::Zero(2);
    std::map<std::string, double> position, stiffness, damping;
    std::string error;
    for (double dt : {0.002, 0.02, 0.0005}) {
      pipeline.Reset();
      pipeline.BeginEngagement(measured, measured, measured);
      for (double sign : {1.0, -1.0, 1.0}) {
        Eigen::VectorXf action(2);
        // Ankle step magnitude from the middle-jump trace; head exceeds its old cap too.
        action << static_cast<float>(sign * 0.486478835), static_cast<float>(-sign);
        CHECK(pipeline.Step(action, measured, dt, 1.0, {"leg", "head"}, &position, &stiffness, &damping, &error));
        CHECK_NEAR(position.at(md.joint_names[0]), static_cast<double>(action(0)), 1e-9);
        CHECK_NEAR(position.at(md.joint_names[1]), static_cast<double>(action(1)), 1e-9);
        CHECK_NEAR(stiffness.at(md.joint_names[0]), 40.0, 1e-9);
        CHECK_NEAR(damping.at(md.joint_names[1]), 0.114, 1e-9);
      }
    }
  }
  {
    // Tennis target slew limit.  Enabled for one lane only; every other joint keeps the unclamped
    // behaviour above.  The measured joint speed is NOT bounded: only the emitted target is.
    JointCommandPipeline pipeline;
    JointCommandPipeline::Params params;
    params.blend_s = 0.0;
    params.rate_limit_rad_s = 2.0;
    params.rate_limit_exempt_joints = {"right_shoulder_pitch_joint"};
    PolicyMetadata md = TestMetadata(2);
    md.joint_names = {"left_ankle_pitch_joint", "right_shoulder_pitch_joint"};
    md.default_joint_pos = {0.0, 0.0};
    md.action_scale = {1.0, 1.0};
    md.joint_stiffness = {40.0, 50.0};
    md.joint_damping = {3.0, 3.0};
    SafetySupervisor safety;
    pipeline.Init(md, params, &safety);

    Eigen::VectorXd measured = Eigen::VectorXd::Zero(2);
    Eigen::VectorXf action(2);
    action << 1.0F, 1.0F;
    std::map<std::string, double> position, stiffness, damping;
    std::string error;

    // No engagement and no history: the first target is adopted, not clamped against an unknown
    // origin (enabling the limit must never manufacture a step).
    CHECK(pipeline.Step(action, measured, 0.002, 1.0, {}, &position, &stiffness, &damping, &error));
    CHECK_NEAR(position.at(md.joint_names[0]), 1.0, 1e-9);
    CHECK_NEAR(position.at(md.joint_names[1]), 1.0, 1e-9);

    // From a measured seed of 0.0: the limited joint moves at most rate * dt per cycle and the
    // exempt shoulder takes the target immediately.  Gains are never limited.
    pipeline.Reset();
    pipeline.BeginEngagement(measured, measured, measured);
    CHECK(pipeline.Step(action, measured, 0.002, 1.0, {}, &position, &stiffness, &damping, &error));
    CHECK_NEAR(position.at(md.joint_names[0]), 0.004, 1e-9);   // 2.0 rad/s * 0.002 s
    CHECK_NEAR(position.at(md.joint_names[1]), 1.0, 1e-9);     // exempt
    CHECK_NEAR(stiffness.at(md.joint_names[0]), 40.0, 1e-9);
    CHECK_NEAR(stiffness.at(md.joint_names[1]), 50.0, 1e-9);

    // Composition: 100 cycles of 2 ms reach 0.4 rad, i.e. exactly the configured rate.
    for (int i = 1; i < 100; ++i) {
      CHECK(pipeline.Step(action, measured, 0.002, 1.0, {}, &position, &stiffness, &damping, &error));
    }
    CHECK_NEAR(position.at(md.joint_names[0]), 0.400, 1e-9);

    // A sign reversal is limited from the last EMITTED target, not from the measured pose.
    action << -1.0F, -1.0F;
    CHECK(pipeline.Step(action, measured, 0.002, 1.0, {}, &position, &stiffness, &damping, &error));
    CHECK_NEAR(position.at(md.joint_names[0]), 0.396, 1e-9);
    CHECK_NEAR(position.at(md.joint_names[1]), -1.0, 1e-9);

    // A longer period allows a proportionally larger step: the limit is a rate, not a per-cycle cap.
    for (int i = 0; i < 10; ++i) {
      CHECK(pipeline.Step(action, measured, 0.02, 1.0, {}, &position, &stiffness, &damping, &error));
    }
    CHECK_NEAR(position.at(md.joint_names[0]), 0.396 - 10 * 0.04, 1e-9);
  }
  {
    // The limit is off by default: a lane that does not enable it keeps unclamped targets, and a
    // radius of 0 does not mean "limit to zero".
    JointCommandPipeline pipeline;
    JointCommandPipeline::Params params;
    params.blend_s = 0.0;
    CHECK(params.rate_limit_rad_s == 0.0);
    PolicyMetadata md = TestMetadata(1);
    md.joint_names[0] = "left_ankle_pitch_joint";
    md.default_joint_pos[0] = 0.0;
    md.action_scale[0] = 1.0;
    SafetySupervisor safety;
    pipeline.Init(md, params, &safety);
    Eigen::VectorXd measured = Eigen::VectorXd::Zero(1);
    pipeline.BeginEngagement(measured, measured, measured);
    Eigen::VectorXf action(1);
    action << 3.0F;
    std::map<std::string, double> position, stiffness, damping;
    std::string error;
    CHECK(pipeline.Step(action, measured, 0.002, 1.0, {}, &position, &stiffness, &damping, &error));
    CHECK_NEAR(position.at("left_ankle_pitch_joint"), 3.0, 1e-9);
  }
  {
    // Engagement blend: starts at measured, ends at target, smoothstep endpoints.
    JointCommandPipeline pipeline;
    JointCommandPipeline::Params params;
    params.blend_s = 0.5;
    const int n = 1;
    PolicyMetadata md = TestMetadata(n);
    md.joint_names[0] = "leg_x";
    md.default_joint_pos[0] = 10.0;
    md.action_scale[0]      = 0.0;  // target == 10; blend must not acquire another rate cap
    md.joint_stiffness[0]   = 100.0;
    md.joint_damping[0]     = 2.0;
    params.limits["leg_x"] = {-10.0, 10.0};
    SafetySupervisor safety;
    pipeline.Init(md, params, &safety);

    Eigen::VectorXd measured = Eigen::VectorXd::Constant(1, 0.0);
    Eigen::VectorXd from_kp  = Eigen::VectorXd::Constant(1, 0.0);  // damping gains start at 0
    Eigen::VectorXd from_kd  = Eigen::VectorXd::Constant(1, 0.0);
    pipeline.BeginEngagement(measured, from_kp, from_kd);

    Eigen::VectorXf action = Eigen::VectorXf::Zero(1);
    std::map<std::string, double> position, stiffness, damping;
    std::string error;
    // First cycle: position == measured (blend t=0), stiffness 0.
    CHECK(pipeline.Step(action, measured, 0.002, 1.0, {"leg"}, &position, &stiffness, &damping, &error));
    CHECK_NEAR(position.at("leg_x"), 0.0, 1e-9);
    CHECK(stiffness.at("leg_x") < 1.0);
    // At 0.25 s the existing smoothstep emits the halfway target, even though its
    // rate exceeds the removed limiter. At 0.5 s the full target/gains pass through.
    for (int i = 0; i < 125; ++i) {
      CHECK(pipeline.Step(action, measured, 0.002, 1.0, {"leg"}, &position, &stiffness, &damping, &error));
    }
    CHECK_NEAR(position.at("leg_x"), 5.0, 1e-6);
    CHECK_NEAR(stiffness.at("leg_x"), 50.0, 1e-6);
    for (int i = 0; i < 125; ++i) {
      CHECK(pipeline.Step(action, measured, 0.002, 1.0, {"leg"}, &position, &stiffness, &damping, &error));
    }
    CHECK_NEAR(position.at("leg_x"), 10.0, 1e-6);
    CHECK_NEAR(stiffness.at("leg_x"), 100.0, 1e-6);
  }
  {
    // JOINT_DEFAULT: configured 3 s minimum-jerk trajectory, no extra rate limiter.
    JointCommandPipeline pipeline;
    JointCommandPipeline::Params params;
    const int n = 1;
    PolicyMetadata md = TestMetadata(n);
    md.joint_names[0] = "leg_x";
    md.default_joint_pos[0] = 2.0;
    md.joint_stiffness[0]   = 100.0;
    md.joint_damping[0]     = 2.0;
    params.limits["leg_x"] = {-10.0, 10.0};
    SafetySupervisor safety;
    pipeline.Init(md, params, &safety);

    Eigen::VectorXd measured = Eigen::VectorXd::Constant(1, -2.0);  // 4 rad travel
    std::map<std::string, double> position, stiffness, damping;
    std::string error;
    CHECK(pipeline.JointDefaultStep(measured, 0.002, 3.0, 0.7, {"leg"}, &position, &stiffness, &damping, &error));
    CHECK(pipeline.joint_default_duration_s() >= 3.0);
    CHECK(!pipeline.joint_default_complete());
    // Start endpoint: at the first cycle the minimum-jerk trajectory has advanced by only
    // ~1.5e-8 of its travel (zero initial rate), i.e. it starts at the measured pose.
    CHECK(std::abs(position.at("leg_x") - (-2.0)) < 1e-6);

    // Run to completion: 3.0 s / 2 ms = 1500 cycles.
    bool complete = false;
    for (int i = 0; i < 1600 && !pipeline.joint_default_complete(); ++i) {
      CHECK(pipeline.JointDefaultStep(measured, 0.002, 3.0, 0.7, {"leg"}, &position, &stiffness, &damping, &error));
    }
    complete = pipeline.joint_default_complete();
    CHECK(complete);
    CHECK_NEAR(position.at("leg_x"), 2.0, 1e-6);
    CHECK_NEAR(stiffness.at("leg_x"), 70.0, 1e-6);

    // Regression: JOINT_DEFAULT_HOLD re-enters this function every cycle, and it must keep the
    // completion flag set. Before the fix the start block cleared jd_complete_ on the next call,
    // so RequestStandingPolicy's gate (joint_default_complete()) never became true and the
    // standing policy could not be armed at all.
    CHECK(pipeline.joint_default_complete());
    std::map<std::string, double> hp, hs, hd;
    for (int i = 0; i < 50; ++i) {
      CHECK(pipeline.JointDefaultStep(measured, 0.002, 3.0, 0.7, {"leg"}, &hp, &hs, &hd, &error));
      CHECK(pipeline.joint_default_complete());
    }
    CHECK_NEAR(hp.at("leg_x"), 2.0, 1e-6);   // still holding the completed pose
    CHECK_NEAR(hs.at("leg_x"), 70.0, 1e-6);  // with the same gains

    // Large travel keeps the configured duration and unfiltered minimum-jerk shape.
    JointCommandPipeline large;
    large.Init(md, params, &safety);
    Eigen::VectorXd far = Eigen::VectorXd::Constant(1, -30.0);  // synthetic 32 rad travel
    std::map<std::string, double> p2, s2, d2;
    CHECK(large.JointDefaultStep(far, 1.5, 3.0, 0.7, {"leg"}, &p2, &s2, &d2, &error));
    CHECK_NEAR(large.joint_default_duration_s(), 3.0, 1e-9);
    CHECK_NEAR(p2.at("leg_x"), -14.0, 1e-9);
    CHECK(large.JointDefaultStep(far, 1.5, 3.0, 0.7, {"leg"}, &p2, &s2, &d2, &error));
    CHECK(large.joint_default_complete());
    CHECK_NEAR(p2.at("leg_x"), 2.0, 1e-9);
  }
}

void TestTrackingAdapter()
{
  // ---------------------------------------------------------------- tracking adapter ----
  {
    // ObsSize is retained only as the documented legacy 164 helper. Loaded exports use the
    // compiled ObservationPlan width below.
    CHECK(TrackingAdapter::ObsSize(31) == 164);
    CHECK(TrackingAdapter::ObsSize(1) == 14);
  }
  {
    // Metadata-directed contracts: distinct nonzero values make incorrect offsets and
    // double scaling visible. These are the three supported mjlab tracking plans.
    const int n = 31;
    AdapterObsContext ctx;
    ctx.projected_gravity = Eigen::Vector3f(0.2F, -0.3F, -0.9327379F);
    ctx.ang_vel = Eigen::Vector3f(4.0F, -2.0F, 1.0F);
    ctx.joint_pos.resize(n); ctx.joint_vel.resize(n); ctx.prev_action.resize(n);
    Eigen::VectorXf ref_pos(n), ref_vel(n);
    for (int i = 0; i < n; ++i) {
      ref_pos(i) = -0.4F + 0.03F * i;
      ref_vel(i) = 0.25F - 0.01F * i;
      ctx.joint_pos(i) = 0.7F - 0.02F * i;
      ctx.joint_vel(i) = -0.5F + 0.04F * i;
      ctx.prev_action(i) = 0.11F - 0.006F * i;
    }
    std::string error;

    // 161: gravity-only uses the measured pelvis gravity; it does not require or consume
    // torso_link orientation even when the torso is tilted relative to the pelvis.
    PolicyMetadata gravity = TestMetadata(n);
    gravity.observation_names = {"command", "motion_lookahead", "projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "actions"};
    gravity.observation_terms_scale = {1, 1, 1, 1, 1, 1, 1};
    gravity.command_names = {"motion"};
    gravity.observation_terms_history_length.assign(7, 0);
    gravity.observation_terms_flatten_history_dim.assign(7, true);
    TrackingAdapter gravity_adapter;
    gravity_adapter.Init(gravity, "obs", "actions", "", {});
    CHECK(gravity_adapter.Validate(&error));
    CHECK(gravity_adapter.observation_size() == 161);
    CHECK(gravity_adapter.observation_plan().OffsetOf(ObservationTermKind::PROJECTED_GRAVITY) == 62);
    CHECK(gravity_adapter.observation_plan().OffsetOf(ObservationTermKind::BASE_ANG_VEL) == 65);
    gravity_adapter.BeginTracking(Eigen::Quaternionf::Identity(), ref_pos, ref_vel, Eigen::Quaternionf::Identity(), 3.0, 1.0);
    ctx.robot_anchor_quat_w = Eigen::Quaternionf(0, 0, 0, 0);  // deliberately unusable: gravity-only must ignore it
    Eigen::VectorXf gravity_obs;
    CHECK(gravity_adapter.BuildObservation(ctx, &gravity_obs, &error));
    CHECK_NEAR(gravity_obs(62), 0.2F, 1e-6); CHECK_NEAR(gravity_obs(63), -0.3F, 1e-6); CHECK_NEAR(gravity_obs(64), -0.9327379F, 1e-6);
    CHECK_NEAR(gravity_obs(65), 4.0F, 1e-6); CHECK_NEAR(gravity_obs(67), 1.0F, 1e-6);
    CHECK_NEAR(gravity_obs(68), ctx.joint_pos(0) - gravity.default_joint_pos[0], 1e-6);
    CHECK_NEAR(gravity_obs(130), ctx.prev_action(0), 1e-6);

    // 167: adding the anchor keeps pelvis gravity/gyro at their own offsets and uses the
    // established row-major 6D relative-rotation convention for the torso anchor.
    PolicyMetadata anchored = gravity;
    anchored.observation_names = {"command", "motion_lookahead", "projected_gravity", "motion_anchor_ori_b", "base_ang_vel", "joint_pos", "joint_vel", "actions"};
    anchored.observation_terms_scale.assign(8, 1.0);
    anchored.observation_terms_history_length.assign(8, 0);
    anchored.observation_terms_flatten_history_dim.assign(8, true);
    TrackingAdapter anchor_adapter;
    anchor_adapter.Init(anchored, "obs", "actions", "torso_link", {"pelvis", "torso_link"});
    CHECK(anchor_adapter.Validate(&error));
    CHECK(anchor_adapter.observation_size() == 167);
    CHECK(anchor_adapter.observation_plan().OffsetOf(ObservationTermKind::PROJECTED_GRAVITY) == 62);
    CHECK(anchor_adapter.observation_plan().OffsetOf(ObservationTermKind::MOTION_ANCHOR_ORI_B) == 65);
    CHECK(anchor_adapter.observation_plan().OffsetOf(ObservationTermKind::BASE_ANG_VEL) == 71);
    ctx.robot_anchor_quat_w = Eigen::Quaternionf::Identity();
    anchor_adapter.BeginTracking(Eigen::Quaternionf::Identity(), ref_pos, ref_vel, Eigen::Quaternionf::Identity(), 3.0, 1.0);
    Eigen::VectorXf anchor_obs;
    CHECK(anchor_adapter.BuildObservation(ctx, &anchor_obs, &error));
    const float identity6[] = {1, 0, 0, 1, 0, 0};
    for (int i = 0; i < 6; ++i) CHECK_NEAR(anchor_obs(65 + i), identity6[i], 1e-6);
    CHECK_NEAR(anchor_obs(62), ctx.projected_gravity.x(), 1e-6);
    CHECK_NEAR(anchor_obs(71), ctx.ang_vel.x(), 1e-6);

    // Scaled 164: scalar metadata is applied exactly once to its own raw signal. Reference
    // joint velocities and previous raw actions remain unscaled.
    PolicyMetadata scaled = TestMetadata(n);
    scaled.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel", "joint_pos", "joint_vel", "actions"};
    scaled.observation_terms_scale = {1, 1, 1, .25, 1, .05, 1};
    scaled.command_names = {"motion"};
    scaled.observation_terms_history_length.assign(7, 0);
    scaled.observation_terms_flatten_history_dim.assign(7, true);
    TrackingAdapter scaled_adapter;
    scaled_adapter.Init(scaled, "obs", "actions", "torso_link", {"torso_link"});
    CHECK(scaled_adapter.Validate(&error));
    CHECK(scaled_adapter.observation_size() == 164);
    ctx.robot_anchor_quat_w = Eigen::Quaternionf::Identity();
    scaled_adapter.BeginTracking(Eigen::Quaternionf::Identity(), ref_pos, ref_vel, Eigen::Quaternionf::Identity(), 3.0, 1.0);
    Eigen::VectorXf scaled_obs;
    CHECK(scaled_adapter.BuildObservation(ctx, &scaled_obs, &error));
    CHECK_NEAR(scaled_obs(0), ref_pos(0), 1e-6);
    CHECK_NEAR(scaled_obs(n), ref_vel(0), 1e-6);
    CHECK_NEAR(scaled_obs(68), ctx.ang_vel(0) * .25F, 1e-6);
    CHECK_NEAR(scaled_obs(102), ctx.joint_vel(0) * .05F, 1e-6);
    CHECK_NEAR(scaled_obs(133), ctx.prev_action(0), 1e-6);
  }
  {
    // A correct tracking metadata validates (layout + scales + command + anchor selection).
    PolicyMetadata md = TestMetadata();
    md.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                            "joint_pos", "joint_vel", "actions"};
    md.observation_terms_scale = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    md.command_names           = {"motion"};
    TrackingAdapter adapter;
    adapter.Init(md, "obs", "actions", "torso_link", {"pelvis", "torso_link", "head"});
    std::string error;
    CHECK(adapter.Validate(&error));
    CHECK(error.empty());
    CHECK(adapter.anchor_body_index() == 1);

    // Exported ordering is authoritative: a valid permutation is compiled, never rewritten.
    PolicyMetadata reordered = md;
    reordered.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                                   "joint_vel", "joint_pos", "actions"};
    TrackingAdapter reordered_adapter;
    reordered_adapter.Init(reordered, "obs", "actions", "torso_link", {"pelvis", "torso_link", "head"});
    CHECK(reordered_adapter.Validate(&error));
    CHECK(reordered_adapter.observation_size() == 164);

    // Scalar scales are supported and applied by the plan rather than rejected.
    PolicyMetadata scaled = md;
    scaled.observation_terms_scale = {1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0};
    TrackingAdapter scaled_adapter;
    scaled_adapter.Init(scaled, "obs", "actions", "torso_link", {"pelvis", "torso_link", "head"});
    CHECK(scaled_adapter.Validate(&error));

    // Unknown terms remain a hard contract error.
    PolicyMetadata unknown = md;
    unknown.observation_names[3] = "base_lin_vel";
    TrackingAdapter unknown_adapter;
    unknown_adapter.Init(unknown, "obs", "actions", "torso_link", {"pelvis", "torso_link", "head"});
    CHECK(!unknown_adapter.Validate(&error));
    CHECK(error.find("unsupported") != std::string::npos);

    // Duplicate terms are rejected rather than silently overwriting an offset.
    PolicyMetadata duplicate = md;
    duplicate.observation_names[3] = "joint_pos";
    TrackingAdapter duplicate_adapter;
    duplicate_adapter.Init(duplicate, "obs", "actions", "torso_link", {"pelvis", "torso_link", "head"});
    CHECK(!duplicate_adapter.Validate(&error));
    CHECK(error.find("duplicate") != std::string::npos);

    // command_names must be [motion].
    PolicyMetadata twist = md;
    twist.command_names = {"twist"};
    TrackingAdapter twist_adapter;
    twist_adapter.Init(twist, "obs", "actions", "torso_link", {"pelvis", "torso_link", "head"});
    CHECK(!twist_adapter.Validate(&error));
    CHECK(error.find("['motion']") != std::string::npos);

    // An anchor body absent from body_names is rejected.
    TrackingAdapter missing_anchor;
    missing_anchor.Init(md, "obs", "actions", "torso_link", {"pelvis", "head"});
    CHECK(!missing_anchor.Validate(&error));
    CHECK(error.find("absent") != std::string::npos);
  }
  {
    // BuildObservation: exact 164 layout, term contents and ordering.
    const int n = 31;
    PolicyMetadata md = TestMetadata(n);
    md.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                            "joint_pos", "joint_vel", "actions"};
    md.observation_terms_scale = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    md.command_names           = {"motion"};
    TrackingAdapter adapter;
    adapter.Init(md, "obs", "actions", "torso_link", {"pelvis", "torso_link", "head"});

    Eigen::VectorXf ref_pos(n), ref_vel(n);
    for (int i = 0; i < n; ++i) {
      ref_pos(i) = 0.1F * i - 0.5F;
      ref_vel(i) = 0.01F * i;
    }
    // Identity base and identity anchor -> R_rel = I -> anchor ori = [1,0,0,1,0,0].
    adapter.BeginTracking(Eigen::Quaternionf::Identity(), ref_pos, ref_vel, Eigen::Quaternionf::Identity(), 0.0, 1.0);

    AdapterObsContext ctx;
    ctx.ang_vel = Eigen::Vector3f(0.1F, 0.2F, 0.3F);
    ctx.robot_anchor_quat_w = Eigen::Quaternionf::Identity();
    ctx.joint_pos = Eigen::VectorXf(n);
    ctx.joint_vel = Eigen::VectorXf(n);
    for (int i = 0; i < n; ++i) {
      ctx.joint_pos(i) = 0.05F * i;
      ctx.joint_vel(i) = 0.02F * i + 1.0F;
    }
    ctx.prev_action = Eigen::VectorXf::Constant(n, 0.25F);

    Eigen::VectorXf obs;
    std::string     error;
    CHECK(adapter.BuildObservation(ctx, &obs, &error));
    CHECK(error.empty());
    CHECK(obs.size() == 164);
    // command = cat(ref_pos, ref_vel) [0..61]
    for (int i = 0; i < n; ++i) CHECK_NEAR(obs(i), ref_pos(i), 1e-6);
    for (int i = 0; i < n; ++i) CHECK_NEAR(obs(n + i), ref_vel(i), 1e-6);
    // motion_anchor_ori_b [62..67] = identity columns
    CHECK_NEAR(obs(62), 1.0, 1e-6); CHECK_NEAR(obs(63), 0.0, 1e-6);
    CHECK_NEAR(obs(64), 0.0, 1e-6); CHECK_NEAR(obs(65), 1.0, 1e-6);
    CHECK_NEAR(obs(66), 0.0, 1e-6); CHECK_NEAR(obs(67), 0.0, 1e-6);
    // base_ang_vel [68..70]
    CHECK_NEAR(obs(68), 0.1F, 1e-6); CHECK_NEAR(obs(69), 0.2F, 1e-6); CHECK_NEAR(obs(70), 0.3F, 1e-6);
    // joint_pos [71..101] = measured - default; defaults are 0.1 * (i % 3) from TestMetadata
    for (int i = 0; i < n; ++i) {
      const double def = 0.1 * (i % 3);
      CHECK_NEAR(obs(71 + i), ctx.joint_pos(i) - def, 1e-6);
    }
    // joint_vel [102..132]
    for (int i = 0; i < n; ++i) CHECK_NEAR(obs(102 + i), ctx.joint_vel(i), 1e-6);
    // actions [133..163]
    for (int i = 0; i < n; ++i) CHECK_NEAR(obs(133 + i), 0.25F, 1e-6);

    // The reference advances by frames_per_tick and the obs command term follows it.
    Eigen::VectorXf next_pos = ref_pos + Eigen::VectorXf::Constant(n, 0.01F);
    Eigen::MatrixXf body_quat(3, 4);
    body_quat.setZero();
    body_quat.row(0) = Eigen::RowVector4f(1.0F, 0.0F, 0.0F, 0.0F);
    body_quat.row(1) = Eigen::RowVector4f(1.0F, 0.0F, 0.0F, 0.0F);  // anchor (torso)
    body_quat.row(2) = Eigen::RowVector4f(1.0F, 0.0F, 0.0F, 0.0F);
    adapter.UpdateReference(next_pos, ref_vel, body_quat, 0.25);
    CHECK_NEAR(adapter.time_step(), 1.0, 1e-9);
    const auto diagnostic = adapter.diagnostic_reference();
    CHECK_NEAR(diagnostic.cached_lookup_time_step, 0.25, 1e-7);
    CHECK(!diagnostic.effective_table_frame_known);
    CHECK(adapter.BuildObservation(ctx, &obs, &error));
    for (int i = 0; i < n; ++i) CHECK_NEAR(obs(i), next_pos(i), 1e-6);
  }
  {
    // Yaw-only alignment: base yaw 30 deg, motion anchor yaw -60 deg -> the alignment
    // rotates the motion onto the robot, so the anchor term becomes the identity again.
    const double y30 = 30.0 * M_PI / 180.0;
    const double ym60 = -60.0 * M_PI / 180.0;
    Eigen::Quaternionf base(static_cast<float>(std::cos(y30 / 2)), 0.0F, 0.0F,
                            static_cast<float>(std::sin(y30 / 2)));
    Eigen::Quaternionf anchor(static_cast<float>(std::cos(ym60 / 2)), 0.0F, 0.0F,
                              static_cast<float>(std::sin(ym60 / 2)));
    const int n = 31;
    PolicyMetadata md = TestMetadata(n);
    md.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                            "joint_pos", "joint_vel", "actions"};
    md.observation_terms_scale = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    md.command_names           = {"motion"};
    TrackingAdapter adapter;
    adapter.Init(md, "obs", "actions", "torso_link", {"pelvis", "torso_link"});
    adapter.BeginTracking(base, Eigen::VectorXf::Zero(n), Eigen::VectorXf::Zero(n), anchor, 0.0, 1.0);
    AdapterObsContext ctx;
    ctx.robot_anchor_quat_w = base;
    ctx.joint_pos = Eigen::VectorXf::Zero(n);
    ctx.joint_vel = Eigen::VectorXf::Zero(n);
    ctx.prev_action = Eigen::VectorXf::Zero(n);
    Eigen::VectorXf obs;
    std::string     error;
    CHECK(adapter.BuildObservation(ctx, &obs, &error));
    // R(body <- aligned anchor) = I: first two columns [1,0; 0,1; 0,0].
    CHECK_NEAR(obs(62), 1.0, 1e-5); CHECK_NEAR(obs(63), 0.0, 1e-5);
    CHECK_NEAR(obs(64), 0.0, 1e-5); CHECK_NEAR(obs(65), 1.0, 1e-5);
    CHECK_NEAR(obs(66), 0.0, 1e-5); CHECK_NEAR(obs(67), 0.0, 1e-5);
    // And the reference state advances one frame per update.
    Eigen::MatrixXf bq(2, 4);
    bq.setZero();
    bq.row(0) = Eigen::RowVector4f(1.0F, 0.0F, 0.0F, 0.0F);
    bq.row(1) = Eigen::RowVector4f(1.0F, 0.0F, 0.0F, 0.0F);
    adapter.UpdateReference(Eigen::VectorXf::Zero(n), Eigen::VectorXf::Zero(n), bq);
    CHECK_NEAR(adapter.time_step(), 1.0, 1e-9);
  }
  {
    // Settle hold (sim wrapper): HoldReference(true) freezes the motion clock while
    // UpdateReference still refreshes the reference tables; HoldReference(false) resumes.
    // This is the harness-release window: the clip must not advance while the robot drops
    // out of the bands, but the reference the policy sees stays the start frame's.
    const int n = 31;
    PolicyMetadata md = TestMetadata(n);
    md.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                            "joint_pos", "joint_vel", "actions"};
    md.observation_terms_scale = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    md.command_names           = {"motion"};
    TrackingAdapter adapter;
    adapter.Init(md, "obs", "actions", "torso_link", {"torso_link"});
    adapter.BeginTracking(Eigen::Quaternionf::Identity(), Eigen::VectorXf::Zero(n), Eigen::VectorXf::Zero(n),
                          Eigen::Quaternionf::Identity(), 5.0, 1.0);
    CHECK_NEAR(adapter.time_step(), 5.0, 1e-9);

    Eigen::MatrixXf bq(1, 4);
    bq.row(0) = Eigen::RowVector4f(1.0F, 0.0F, 0.0F, 0.0F);

    // Hold armed: three updates keep the clock at the start frame...
    adapter.HoldReference(true);
    CHECK(adapter.reference_held());
    Eigen::VectorXf held_pos = Eigen::VectorXf::Constant(n, 0.42F);
    for (int i = 0; i < 3; ++i) {
      adapter.UpdateReference(held_pos, Eigen::VectorXf::Zero(n), bq);
      CHECK_NEAR(adapter.time_step(), 5.0, 1e-9);
    }
    // ...but the reference tables DO refresh (the policy sees the held frame's data).
    AdapterObsContext ctx;
    ctx.joint_pos = Eigen::VectorXf::Zero(n);
    ctx.joint_vel = Eigen::VectorXf::Zero(n);
    ctx.prev_action = Eigen::VectorXf::Zero(n);
    Eigen::VectorXf obs;
    std::string     error;
    CHECK(adapter.BuildObservation(ctx, &obs, &error));
    for (int i = 0; i < n; ++i) CHECK_NEAR(obs(i), 0.42F, 1e-6);

    // Released: the clock resumes advancing.
    adapter.HoldReference(false);
    CHECK(!adapter.reference_held());
    adapter.UpdateReference(held_pos, Eigen::VectorXf::Zero(n), bq);
    CHECK_NEAR(adapter.time_step(), 6.0, 1e-9);
  }
  {
    // BuildObservation fails before the reference is seeded (RL must start via the probe).
    PolicyMetadata md = TestMetadata(31);
    md.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                            "joint_pos", "joint_vel", "actions"};
    md.observation_terms_scale = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    md.command_names           = {"motion"};
    TrackingAdapter adapter;
    adapter.Init(md, "obs", "actions", "torso_link", {"torso_link"});
    AdapterObsContext ctx;
    ctx.joint_pos = Eigen::VectorXf::Zero(31);
    ctx.joint_vel = Eigen::VectorXf::Zero(31);
    ctx.prev_action = Eigen::VectorXf::Zero(31);
    Eigen::VectorXf obs;
    std::string     error;
    CHECK(!adapter.BuildObservation(ctx, &obs, &error));
    CHECK(error.find("not been seeded") != std::string::npos);
  }
  {
    // tracking_policy block: parses, resolves its path, and validates its own rules.
    const std::string dir = "/tmp/x2_hw_tracking_cfg";
    ::mkdir(dir.c_str(), 0755);
    { std::ofstream f(dir + "/model.onnx", std::ios::trunc) ; f << "x"; }
    { std::ofstream f(dir + "/tracking.onnx", std::ios::trunc) ; f << "x"; }
    const std::string path = dir + "/cfg.yaml";
    {
      std::ofstream f(path, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "tracking_policy: {adapter: tracking, path: tracking.onnx, gain_multiplier: 0.7, "
           "motion: {start_frame: 4, frames_per_tick: 1}}\n"
           "damping: {provenance: p}\n";
    }
    HardwareConfigLoad load;
    CHECK(LoadHardwareConfig(path, &load));
    CHECK(load.errors.empty());
    CHECK(load.config.tracking.path == dir + "/tracking.onnx");
    CHECK(load.config.tracking.adapter == "tracking");
    CHECK_NEAR(load.config.tracking.gain_multiplier, 0.7, 1e-9);
    CHECK_NEAR(load.config.tracking.motion.start_frame, 4.0, 1e-9);
    CHECK_NEAR(load.config.tracking.motion.frames_per_tick, 1.0, 1e-9);

    // A tracking block with a non-tracking adapter is rejected.
    const std::string bad = WriteTempConfig(
        "tracking_policy: {adapter: velocity, path: /tmp/x2_hw_tracking_cfg/tracking.onnx}\n");
    HardwareConfigLoad bload;
    CHECK(!LoadHardwareConfig(bad, &bload));
    bool found = false;
    for (const auto &e : bload.errors) found |= (e.find("tracking_policy.adapter") != std::string::npos);
    CHECK(found);

    // A tracking block whose model is missing is an error (fail closed: no silent fallback).
    const std::string missing = WriteTempConfig(
        "tracking_policy: {adapter: tracking, path: /tmp/does_not_exist_tracking.onnx}\n");
    HardwareConfigLoad mload;
    CHECK(!LoadHardwareConfig(missing, &mload));
    found = false;
    for (const auto &e : mload.errors) found |= (e.find("does not exist") != std::string::npos);
    CHECK(found);

    // Negative start_frame is rejected.
    const std::string neg = WriteTempConfig(
        "tracking_policy: {adapter: tracking, path: /tmp/x2_hw_tracking_cfg/tracking.onnx, "
        "motion: {start_frame: -1}}\n");
    HardwareConfigLoad nload;
    CHECK(!LoadHardwareConfig(neg, &nload));
    found = false;
    for (const auto &e : nload.errors) found |= (e.find("start_frame") != std::string::npos);
    CHECK(found);
  }
  {
    // Policy-switch blend: a pipeline re-Init with blend_s = 0.1 completes its blend in
    // ~0.1 s (50 cycles at 2 ms), starting at the measured pose and ending at the live
    // target — the mid-RL switch contract (near-still robot, short blend so the incoming
    // policy's commands are not fought).
    JointCommandPipeline pipeline;
    JointCommandPipeline::Params params;
    params.blend_s = 0.1;  // switch blend (initial engagement keeps 0.5)
    const int n = 1;
    PolicyMetadata md = TestMetadata(n);
    md.joint_names[0]      = "leg_x";
    md.default_joint_pos[0] = 1.0;
    md.action_scale[0]     = 0.0;  // target position == default pose
    md.joint_stiffness[0]  = 100.0;
    md.joint_damping[0]    = 2.0;
    params.limits["leg_x"] = {-10.0, 10.0};
    SafetySupervisor safety;
    pipeline.Init(md, params, &safety);

    Eigen::VectorXd measured = Eigen::VectorXd::Constant(1, 0.5);  // near-still switch pose
    Eigen::VectorXd from_kp  = Eigen::VectorXd::Constant(1, 40.0); // gains the joints were last commanded with
    Eigen::VectorXd from_kd  = Eigen::VectorXd::Constant(1, 4.0);
    pipeline.BeginEngagement(measured, from_kp, from_kd);

    Eigen::VectorXf action = Eigen::VectorXf::Zero(1);
    std::map<std::string, double> position, stiffness, damping;
    std::string error;
    // First cycle: exactly the measured pose, from_gains.
    CHECK(pipeline.Step(action, measured, 0.002, 1.0, {"leg"}, &position, &stiffness, &damping, &error));
    CHECK_NEAR(position.at("leg_x"), 0.5, 1e-9);
    CHECK_NEAR(stiffness.at("leg_x"), 40.0, 1e-9);
    // 0.1 s = 50 cycles: blend complete, target = default pose, gains = metadata.
    for (int i = 0; i < 50; ++i) {
      CHECK(pipeline.Step(action, measured, 0.002, 1.0, {"leg"}, &position, &stiffness, &damping, &error));
    }
    CHECK_NEAR(position.at("leg_x"), 1.0, 1e-6);
    CHECK_NEAR(stiffness.at("leg_x"), 100.0, 1e-6);
    // After the blend, further cycles track the target directly (no re-blend).
    for (int i = 0; i < 10; ++i) {
      CHECK(pipeline.Step(action, measured, 0.002, 1.0, {"leg"}, &position, &stiffness, &damping, &error));
    }
    CHECK_NEAR(position.at("leg_x"), 1.0, 1e-9);
  }
  {
    // safety switch keys: parse, defaults, and validation.
    const std::string cfg_dir = "/tmp/x2_hw_switch_cfg";
    ::mkdir(cfg_dir.c_str(), 0755);
    { std::ofstream f(cfg_dir + "/model.onnx", std::ios::trunc); f << "x"; }
    { std::ofstream f(cfg_dir + "/tracking.onnx", std::ios::trunc); f << "x"; }
    const std::string path = cfg_dir + "/cfg.yaml";
    {
      std::ofstream f(path, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "tracking_policy: {adapter: tracking, path: tracking.onnx}\n"
           "safety:\n"
           "  switch_ang_vel_max: 0.15\n"
           "  switch_joint_vel_max: 0.4\n"
           "  switch_blend_s: 0.2\n";
    }
    HardwareConfigLoad load;
    CHECK(LoadHardwareConfig(path, &load));
    CHECK(load.errors.empty());
    CHECK_NEAR(load.config.safety.switch_ang_vel_max, 0.15, 1e-9);
    CHECK_NEAR(load.config.safety.switch_joint_vel_max, 0.4, 1e-9);
    CHECK_NEAR(load.config.safety.switch_blend_s, 0.2, 1e-9);

    // Defaults when the keys are absent (minimal config).
    const std::string minimal = cfg_dir + "/minimal.yaml";
    {
      std::ofstream f(minimal, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n";
    }
    HardwareConfigLoad mload;
    CHECK(LoadHardwareConfig(minimal, &mload));
    CHECK(mload.errors.empty());
    CHECK_NEAR(mload.config.safety.switch_ang_vel_max, 0.1, 1e-9);
    CHECK_NEAR(mload.config.safety.switch_joint_vel_max, 0.3, 1e-9);
    CHECK_NEAR(mload.config.safety.switch_blend_s, 0.1, 1e-9);

    // Invalid values are rejected (fail closed).
    const std::string bad = cfg_dir + "/bad.yaml";
    {
      std::ofstream f(bad, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "safety: {switch_ang_vel_max: -0.1}\n";
    }
    HardwareConfigLoad bload;
    CHECK(!LoadHardwareConfig(bad, &bload));
    bool found = false;
    for (const auto &e : bload.errors) found |= (e.find("switch_ang_vel_max") != std::string::npos);
    CHECK(found);
  }
  {
    // sim: block (the simulation wrapper). Defaults are inert (release_harness false),
    // parsing fills the fields, and settle_s < 0 is rejected.
    const std::string cfg_dir = "/tmp/x2_hw_sim_cfg";
    ::mkdir(cfg_dir.c_str(), 0755);
    { std::ofstream f(cfg_dir + "/model.onnx", std::ios::trunc); f << "x"; }
    { std::ofstream f(cfg_dir + "/tracking.onnx", std::ios::trunc); f << "x"; }
    const std::string path = cfg_dir + "/cfg.yaml";
    {
      std::ofstream f(path, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "tracking_policy: {adapter: tracking, path: tracking.onnx}\n"
           "sim:\n"
           "  release_harness: true\n"
           "  ctrl_file: /tmp/hook_ctrl_test\n"
           "  settle_s: 2.5\n";
    }
    HardwareConfigLoad load;
    CHECK(LoadHardwareConfig(path, &load));
    CHECK(load.errors.empty());
    CHECK(load.config.sim.release_harness);
    CHECK(load.config.sim.ctrl_file == "/tmp/hook_ctrl_test");
    CHECK_NEAR(load.config.sim.settle_s, 2.5, 1e-9);

    // Defaults with no sim block: inert.
    const std::string minimal = cfg_dir + "/minimal.yaml";
    {
      std::ofstream f(minimal, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n";
    }
    HardwareConfigLoad mload;
    CHECK(LoadHardwareConfig(minimal, &mload));
    CHECK(mload.errors.empty());
    CHECK(!mload.config.sim.release_harness);
    CHECK_NEAR(mload.config.sim.settle_s, 1.0, 1e-9);
    CHECK(mload.config.sim.ctrl_file == "/tmp/x2_hook_ctrl");

    // Negative settle_s fails closed.
    const std::string neg = cfg_dir + "/neg.yaml";
    {
      std::ofstream f(neg, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "sim: {release_harness: true, settle_s: -0.1}\n";
    }
    HardwareConfigLoad nload;
    CHECK(!LoadHardwareConfig(neg, &nload));
    bool sim_found = false;
    for (const auto &e : nload.errors) sim_found |= (e.find("sim.settle_s") != std::string::npos);
    CHECK(sim_found);
  }

  {
    // hardware.root_state block (Stage A): defaults, parsing, and fail-closed validation.
    const std::string cfg_dir = "/tmp/x2_hw_root_state_cfg";
    ::mkdir(cfg_dir.c_str(), 0755);
    { std::ofstream f(cfg_dir + "/model.onnx", std::ios::trunc); f << "x"; }
    const std::string path = cfg_dir + "/cfg.yaml";
    {
      std::ofstream f(path, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "hardware:\n"
           "  root_state:\n"
           "    topic: /x2_root_state/odometry\n"
           "    diagnostics_topic: /x2_root_state/diagnostics\n"
           "    max_age_ms: 100\n"
           "    require_ready: true\n"
           "    diagnostics_timeout_ms: 2500\n";
    }
    HardwareConfigLoad load;
    CHECK(LoadHardwareConfig(path, &load));
    CHECK(load.errors.empty());
    CHECK(load.config.root_state.configured);
    CHECK(load.config.root_state.topic == "/x2_root_state/odometry");
    CHECK(load.config.root_state.diagnostics_topic == "/x2_root_state/diagnostics");
    CHECK(load.config.root_state.max_age_ms == 100);
    CHECK(load.config.root_state.require_ready);
    CHECK(load.config.root_state.diagnostics_timeout_ms == 2500);

    // Defaults with no block: not configured (nothing is subscribed), documented limits.
    const std::string minimal = cfg_dir + "/minimal.yaml";
    {
      std::ofstream f(minimal, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n";
    }
    HardwareConfigLoad mload;
    CHECK(LoadHardwareConfig(minimal, &mload));
    CHECK(mload.errors.empty());
    CHECK(!mload.config.root_state.configured);
    CHECK(mload.config.root_state.max_age_ms == 100);
    CHECK(mload.config.root_state.diagnostics_timeout_ms == 3000);
    CHECK(mload.config.root_state.require_ready);

    // A non-positive diagnostics timeout fails closed.
    const std::string bad = cfg_dir + "/bad.yaml";
    {
      std::ofstream f(bad, std::ios::trunc);
      f << "robot: {firmware: f}\n"
           "policy: {adapter: velocity, path: model.onnx}\n"
           "hardware: {root_state: {diagnostics_timeout_ms: 0}}\n";
    }
    HardwareConfigLoad bload;
    CHECK(!LoadHardwareConfig(bad, &bload));
    bool found = false;
    for (const auto &e : bload.errors) found |= (e.find("diagnostics_timeout_ms") != std::string::npos);
    CHECK(found);
  }

  {
    // Evidence CSV schema: the header must describe every field of every row even when the
    // run starts before the first inference. The header used to come from the first ring
    // sample, so a command run lost the whole act block and every row came out wider than
    // its header -- tools/analyze_hardware_run.py then read the actions from unnamed
    // trailing fields and reported a NaN "raw action" as if the policy had gone non-finite.
    const std::string dir = "/tmp/x2_evidence_schema_test";
    ::system(("rm -rf " + dir).c_str());
    EvidenceLog log;
    CHECK(log.Configure(dir, 0.5, 0.002));

    EvidenceSample pre;  // DAMPING cycle: before any inference, so no action yet
    pre.state = 1;
    pre.joint_pos.assign(31, 0.5);
    pre.observation.assign(164, 0.25F);
    log.PushSample(pre);

    EvidenceSample post;  // first accepted inference: 31 raw actions
    post.state = 5;
    post.joint_pos.assign(31, 0.5);
    post.target_position.assign(31, -0.5);
    post.published_position.assign(31, -0.5);
    post.observation.assign(164, 0.25F);
    post.raw_action.assign(31, 0.125F);
    log.PushSample(post);
    log.Finalize("test");

    const std::string csv = FirstSamplesFile(dir);
    CHECK(!csv.empty());
    std::ifstream f(csv);
    std::string   header;
    std::getline(f, header);
    CHECK(header.find(",act30") != std::string::npos);
    const size_t header_fields = CountFields(header);
    int          rows_read     = 0;
    std::string  row;
    while (std::getline(f, row)) {
      if (row.empty()) continue;
      ++rows_read;
      CHECK(CountFields(row) == header_fields);
    }
    CHECK(rows_read == 2);
  }

  {
    // Recorder owner identity: the manager owner names the policy. The refactored build kept
    // reading the retired control-loop snapshot, so every record read "standing" while a VAE or
    // D5 bundle was running. These assertions pin the mapping for every manager owner. The
    // STANDING family's two owners keep two identities: JOINT_DEFAULT runs no inference and is
    // never reported as standing-policy inference.
    CHECK(ManagerEvidenceIdentity("standing", false, "") == "standing");
    CHECK(ManagerEvidenceIdentity("joint_default", false, "") == "joint_default");
    CHECK(ManagerEvidenceIdentity("tracking", false, "") == "tracking");
    CHECK(ManagerEvidenceIdentity("vendor", false, "") == "vendor_tracking");
    CHECK(ManagerEvidenceIdentity("vae", false, "") == "vae_tracking");
    CHECK(ManagerEvidenceIdentity("diffusion", false, "") == "diffusion_tracking");
    CHECK(ManagerEvidenceIdentity("vae", true, "vgk_bundle") == "vgk_bundle");
    CHECK(ManagerEvidenceIdentity("diffusion", true, "d5_bundle") == "d5_bundle");
    CHECK(ManagerEvidenceIdentity("standing", true, "vgk_bundle") == "standing");
    CHECK(ManagerEvidenceIdentity("joint_default", true, "vgk_bundle") == "joint_default");
    CHECK(ManagerEvidenceIdentity("", true, "vgk_bundle").empty());
  }

  {
    // One function owns the policy label strings. The five ActivePolicy trace labels are the
    // labels of the five families and are unchanged; the sample's default identity is the
    // standing label, so a record written before any owner exists cannot spell another name.
    CHECK(std::string(PolicyFamilyLabel(PolicyFamilyId::STANDING)) == "standing");
    CHECK(std::string(PolicyFamilyLabel(PolicyFamilyId::TRACKING)) == "tracking");
    CHECK(std::string(PolicyFamilyLabel(PolicyFamilyId::VENDOR_TRACKING)) == "vendor_tracking");
    CHECK(std::string(PolicyFamilyLabel(PolicyFamilyId::VAE_TRACKING)) == "vae_tracking");
    CHECK(std::string(PolicyFamilyLabel(PolicyFamilyId::DIFFUSION_TRACKING)) == "diffusion_tracking");
    const EvidenceSample sample;
    CHECK(sample.active_policy_identity == PolicyFamilyLabel(PolicyFamilyId::STANDING));
  }

  {
    // Deterministic handover coherence: the evidence bundle is resolved POST-tick from this
    // tick's cache, so the successor's identity, generation and payload stay coherent and the
    // predecessor's input is never reused. A missing this-tick input stays absent instead of
    // copying a prior tick, and an ownerless tick names no policy.
    ManagerEvidenceCache cache;
    cache.Set("standing", std::vector<double>(102, 0.5));
    const ManagerEvidenceBundle pre = ResolveManagerEvidenceBundle(
        cache, "standing", false, "", 5, std::vector<double>(31, 0.1), 40, 1.25);
    CHECK(pre.identity == "standing");
    CHECK(pre.engagement_generation == 5);
    CHECK(pre.has_observation);
    CHECK(pre.observation.size() == 102);
    CHECK(!pre.observation.empty() && pre.observation[0] == 0.5F);
    CHECK(pre.raw_action.size() == 31);
    CHECK(pre.sequence == 40);
    CHECK_NEAR(pre.inference_ms, 1.25, 1e-9);

    // Handover tick: the cache now holds the successor's own input and the manager committed the
    // successor with a new generation. The record must take the successor's payload, not the
    // predecessor's.
    cache.Clear();
    cache.Set("vae", std::vector<double>(79, 0.25));
    const ManagerEvidenceBundle post = ResolveManagerEvidenceBundle(
        cache, "vae", true, "vgk_bundle", 6, std::vector<double>(31, 0.2), 41, 1.9);
    CHECK(post.identity == "vgk_bundle");
    CHECK(post.engagement_generation == 6);
    CHECK(post.has_observation);
    CHECK(post.observation.size() == 79);
    CHECK(!post.observation.empty() && post.observation[0] == 0.25F);  // successor input, not the predecessor's 0.5
    CHECK(!post.raw_action.empty() && post.raw_action[0] == 0.2F);

    // Missing this-tick input: absent, never the predecessor's or a prior tick's vector.
    cache.Clear();
    const ManagerEvidenceBundle missing = ResolveManagerEvidenceBundle(
        cache, "vae", true, "vgk_bundle", 6, std::vector<double>(31, 0.2), 42, 1.9);
    CHECK(missing.identity == "vgk_bundle");
    CHECK(!missing.has_observation);
    CHECK(missing.observation.empty());

    // No owner: no publishable command, so no identity and no observation.
    const ManagerEvidenceBundle none =
        ResolveManagerEvidenceBundle(cache, "", false, "", 6, std::vector<double>(), -1, 0.0);
    CHECK(none.owner.empty());
    CHECK(none.identity.empty());
    CHECK(!none.has_observation);

    // The JOINT_DEFAULT hold performs no inference, so its record reports the hold's own
    // identity and NO observation: the cached sensor snapshot is the hold's input, never the
    // standing lane's vector and never an observation of its own.
    cache.Clear();
    cache.Set("standing", std::vector<double>(102, 0.75));
    cache.Set("joint_default", std::vector<double>(79, 0.9));
    const ManagerEvidenceBundle jd =
        ResolveManagerEvidenceBundle(cache, "joint_default", false, "", 3, std::vector<double>(), 10, 0.5);
    CHECK(jd.identity == "joint_default");
    CHECK(!jd.has_observation);
    CHECK(jd.observation.empty());
    CHECK(jd.raw_action.empty());  // the JOINT_DEFAULT hold has no raw action
  }

  {
    // The manager-sourced recorder fields must reach the CSV verbatim. The broken build wrote an
    // all-zero obs block, a 2-wide act block and inference_ms 0 for a running lane; this pins a
    // non-zero duration, the owner identity, the generation, the true observation width and the
    // accepted action width.
    const std::string dir = "/tmp/x2_evidence_manager_fields_test";
    const int clear_rc = ::system(("rm -rf " + dir).c_str());
    (void)clear_rc;
    EvidenceLog log;
    CHECK(log.Configure(dir, 0.5, 0.002));

    EvidenceSample sample;
    sample.state = 5;
    sample.inference_ms = 1.75;
    sample.inference_seq = 42;
    sample.active_policy_identity = ManagerEvidenceIdentity("diffusion", true, "d5_bundle");
    sample.engagement_generation = 7;
    sample.observation.assign(79, 0.5F);
    sample.true_observation_width = 79;
    sample.raw_action.assign(31, 0.25F);
    log.PushSample(sample);
    // Metric/representation labels the controller writes into the manifest: the obs block is
    // runner input, not policy conditioning, and inference_ms is manager-tick wall time.
    CHECK(std::string(kEvidenceObservationRepresentation) == "runner_input");
    CHECK(std::string(kEvidenceInferenceMsScope) == "policy_manager_tick_wall_time");
    log.SetManifestField("evidence_observation_representation", kEvidenceObservationRepresentation);
    log.SetManifestField("evidence_inference_ms_scope", kEvidenceInferenceMsScope);
    log.Finalize("test");

    const std::string csv = FirstSamplesFile(dir);
    CHECK(!csv.empty());
    std::ifstream f(csv);
    std::string   header;
    std::getline(f, header);
    const int col_identity  = CsvColumn(header, "active_policy_identity");
    const int col_generation = CsvColumn(header, "engagement_generation");
    const int col_width     = CsvColumn(header, "true_observation_width");
    const int col_inference = CsvColumn(header, "inference_ms");
    CHECK(col_identity > 0);
    CHECK(col_generation > 0);
    CHECK(col_width > 0);
    CHECK(col_inference > 0);
    CHECK(header.find(",act30") != std::string::npos);
    CHECK(header.find(",act31") == std::string::npos);
    std::string row;
    std::getline(f, row);
    CHECK(!row.empty());
    CHECK(CsvField(row, col_identity) == "d5_bundle");
    CHECK(CsvField(row, col_generation) == "7");
    CHECK(CsvField(row, col_width) == "79");
    CHECK_NEAR(std::atof(CsvField(row, col_inference).c_str()), 1.75, 1e-9);
    CHECK(CsvField(row, CsvColumn(header, "act0")) == "0.25");

    const std::string manifest = FirstManifestFile(dir);
    CHECK(!manifest.empty());
    std::ifstream mf(manifest);
    const std::string manifest_text((std::istreambuf_iterator<char>(mf)),
                                   std::istreambuf_iterator<char>());
    CHECK(manifest_text.find("\"evidence_observation_representation\": \"runner_input\"") != std::string::npos);
    CHECK(manifest_text.find("\"evidence_inference_ms_scope\": \"policy_manager_tick_wall_time\"") !=
          std::string::npos);
  }

  {
    // `samples_*.csv` is a ring, so a row index is not a control tick, and a D5 trace records no
    // clock: without `control_tick` no reader can join a sample row to a trace record, which is
    // what left the offline current-frame torque test guessing an offset. The value is the policy
    // manager tick, the same counter the lanes stamp into their trace. `cmd_eff*` is the
    // commanded torque: the simulator reports a zero measured joint effort, so the sim side of
    // that comparison would otherwise have no torque in its evidence at all.
    const std::string dir = "/tmp/x2_evidence_tick_effort_test";
    const int clear_rc = ::system(("rm -rf " + dir).c_str());
    (void)clear_rc;
    EvidenceLog log;
    CHECK(log.Configure(dir, 0.5, 0.002));
    EvidenceSample sample;
    sample.control_tick = 5305;
    sample.joint_pos.assign(31, 0.1);
    sample.joint_vel.assign(31, 0.0);
    sample.commanded_effort.assign(31, 12.5);
    log.PushSample(sample);
    log.Finalize("test");

    const std::string csv = FirstSamplesFile(dir);
    CHECK(!csv.empty());
    std::ifstream f(csv);
    std::string   header;
    std::getline(f, header);
    const int col_tick = CsvColumn(header, "control_tick");
    const int col_eff0 = CsvColumn(header, "cmd_eff0");
    CHECK(col_tick > 0);
    CHECK(col_eff0 > 0);
    CHECK(header.find(",cmd_eff30") != std::string::npos);
    std::string row;
    std::getline(f, row);
    CHECK(CsvField(row, col_tick) == "5305");
    CHECK_NEAR(std::atof(CsvField(row, col_eff0).c_str()), 12.5, 1e-9);
  }

  {
    // Inference-lane consistency at a mid-RL policy switch (2026-09-22 incident
    // 20260922T070117Z: tracking->standing switch fed the 164-wide tracking snapshot to
    // the standing session, ONNX Runtime threw "Got invalid dimensions for input: obs
    // ... Got: 164 Expected: 102", and the robot latched into damping).
    //
    // Simulated timeline: the keyboard thread flips the active policy instantly, the
    // 500 Hz control loop rewrites the observation snapshot one cycle later (2 ms), the
    // inference worker ticks every 20 ms. For every switch phase offset in [0, 20) ms
    // and both switch directions, the lane decision must never hand a mismatched
    // observation to a session: the invariant is (lane == STANDING) => obs is
    // standing-shaped, (lane == TRACKING) => obs is tracking-shaped. A mismatch must
    // SKIP the tick (transient: the next control cycle rewrites the snapshot).
    const int          n            = 31;
    const long long    standing_obs = VelocityObservationWidth(TestMetadata(n));   // 102
    const long long    tracking_obs = TrackingAdapter::ObsSize(n);  // 164
    CHECK(standing_obs == 102);
    CHECK(tracking_obs == 164);

    // Old (buggy) rule for comparison: branch by active policy only, no size guard on
    // the standing side. Returns true when the old rule would CRASH (standing session,
    // tracking-shaped obs).
    auto old_rule_crashes = [&](bool tracking_active, long long obs_size) {
      return !tracking_active && obs_size == tracking_obs;
    };

    int old_crashes = 0;
    for (int offset_ms = 0; offset_ms < 20; ++offset_ms) {
      for (int direction = 0; direction < 2; ++direction) {
        const bool to_tracking = (direction == 0);
        // Walk 60 ms around the switch at 1 ms resolution.
        for (int t_ms = -30; t_ms < 30; ++t_ms) {
          const bool policy_flipped = (t_ms >= 0);                 // keyboard thread: instant
          const bool snapshot_flipped = (t_ms >= offset_ms);       // control loop: offset_ms later
          const bool tracking_active = to_tracking ? policy_flipped : !policy_flipped;
          const long long obs_size =
              (to_tracking ? snapshot_flipped : !snapshot_flipped) ? tracking_obs : standing_obs;

          if (old_rule_crashes(tracking_active, obs_size)) ++old_crashes;

          const InferenceLane lane =
              DecideInferenceLane(tracking_active, /*tracking_configured=*/true, obs_size, standing_obs, tracking_obs);
          switch (lane) {
            case InferenceLane::STANDING:
              CHECK(obs_size == standing_obs);  // never feed the standing session 164 values
              break;
            case InferenceLane::TRACKING:
              CHECK(obs_size == tracking_obs);  // never feed the tracking session 102 values
              break;
            case InferenceLane::SKIP:
              break;                            // transient mismatch bridged by the next tick
          }
        }
      }
    }
    // The old rule must be exposed by this timeline (the race window is real), and the
    // new rule must survive all of it (any CHECK failure above already fails the test).
    CHECK(old_crashes > 0);
    std::printf("lane race timeline: old rule crashes at %d tick(s), new rule clean\n", old_crashes);

    // Skip is transient by construction: with a 2 ms control period the snapshot agrees
    // with the policy within one control cycle, far inside the 100 ms action timeout.
    for (int offset_ms = 0; offset_ms < 20; ++offset_ms) {
      bool skipped = false;
      for (int t_ms = 0; t_ms < 2 && t_ms <= offset_ms; ++t_ms) {
        const long long obs_size = tracking_obs;  // snapshot not yet rewritten
        const InferenceLane lane =
            DecideInferenceLane(/*tracking_active=*/false, true, obs_size, standing_obs, tracking_obs);
        if (lane == InferenceLane::SKIP) skipped = true;
      }
      // After the snapshot is rewritten (t >= offset), the lane must be STANDING again.
      const InferenceLane lane_after =
          DecideInferenceLane(false, true, standing_obs, standing_obs, tracking_obs);
      CHECK(lane_after == InferenceLane::STANDING);
      (void)skipped;  // skip may or may not occur depending on the offset; the invariant is the check
    }
  }
}

void TestVendorTrackingAdapter()
{
  // ---------------------------------------------------------------- vendor tracking adapter ----
  {
    // SDK kuailechongbai contract: 29 joints and 151 values = ref q/qd (58), gravity (3),
    // gyro*0.25 (3), q-default/qd*0.05/action (87).
    constexpr int n = 29;
    PolicyMetadata md = TestMetadata(n);
    md.observation_names = {"reference_joint_pos", "reference_joint_vel", "projected_gravity", "base_ang_vel",
                            "joint_pos", "joint_vel", "actions"};
    md.observation_terms_scale = {1.0, 1.0, 1.0, 0.25, 1.0, 0.05, 1.0};
    md.action_scale.assign(n, 0.25);
    VendorTrackingAdapter adapter;
    adapter.Init(md);
    std::string error;
    CHECK(adapter.Validate(&error));
    CHECK(VendorTrackingAdapter::ObsSize(n) == 151);

    Eigen::VectorXf ref_pos(n), ref_vel(n);
    for (int i = 0; i < n; ++i) { ref_pos(i) = 0.1F * i; ref_vel(i) = -0.01F * i; }
    adapter.BeginTracking(ref_pos, ref_vel, 1.0, 1.0);
    AdapterObsContext ctx;
    ctx.projected_gravity = Eigen::Vector3f(0.1F, 0.2F, -0.9F);
    ctx.ang_vel = Eigen::Vector3f(4.0F, -2.0F, 1.0F);
    ctx.joint_pos = Eigen::VectorXf::Zero(n);
    ctx.joint_vel = Eigen::VectorXf::Constant(n, 2.0F);
    ctx.prev_action = Eigen::VectorXf::Constant(n, 0.5F);
    Eigen::VectorXf obs;
    CHECK(adapter.BuildObservation(ctx, &obs, &error));
    CHECK(obs.size() == 151);
    for (int i = 0; i < n; ++i) {
      CHECK_NEAR(obs(i), ref_pos(i), 1e-6);
      CHECK_NEAR(obs(n + i), ref_vel(i), 1e-6);
    }
    CHECK_NEAR(obs(58), 0.1, 1e-6); CHECK_NEAR(obs(60), -0.9, 1e-6);
    CHECK_NEAR(obs(61), 1.0, 1e-6); CHECK_NEAR(obs(62), -0.5, 1e-6); CHECK_NEAR(obs(63), 0.25, 1e-6);
    CHECK_NEAR(obs(64), -md.default_joint_pos[0], 1e-6);
    CHECK_NEAR(obs(93), 0.1, 1e-6);  // qd 2.0 * 0.05
    CHECK_NEAR(obs(122), 0.5, 1e-6);
    adapter.UpdateReference(ref_pos, ref_vel);
    CHECK_NEAR(adapter.time_step(), 2.0, 1e-9);
  }
}

void TestVendorMetadataLoader()
{
  // ---------------------------------------------------------------- vendor metadata loader ----
  {
    // Exercise the production loader only with disposable SDK-shaped YAML. In particular,
    // malformed obs_scales must become a field error rather than an uncaught YAML exception.
    const std::string path = "/tmp/x2_vendor_tracking_metadata_" + std::to_string(static_cast<long long>(::getpid())) + ".yaml";
    auto vector_lines = [](const std::string &value) {
      std::string lines;
      for (int i = 0; i < 29; ++i) lines += "    - " + value + "\n";
      return lines;
    };
    auto valid_config = [&](const std::string &scales, bool include_scales) {
      std::string text = "rl_config:\n  seq:\n";
      for (int i = 0; i < 29; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "joint_%02d", i);
        text += std::string("    - ") + name + "\n";
      }
      text += "  action_seq:\n";
      for (int i = 0; i < 29; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "joint_%02d", i);
        text += std::string("    - ") + name + "\n";
      }
      text += "  default_dof_pos:\n" + vector_lines("0.0") +
              "  kps:\n" + vector_lines("100.0") +
              "  kds:\n" + vector_lines("2.0") +
              "  action_scale: 0.25\n"
              "  num_q: 29\n"
              "  num_actions: 29\n"
              "  num_obs: 151\n";
      if (include_scales) text += scales;
      text += "  phase:\n    start_count: 1\n    end_count: 2820\n"
              "  infer:\n    frame_stack: 5\n";
      return text;
    };
    auto check_fixture = [&](const std::string &yaml, bool expected, const std::string &field) {
      { std::ofstream f(path, std::ios::trunc); f << yaml; }
      PolicyMetadata metadata;
      int start_frame = -1, end_frame = -1, warmup_frames = -1;
      std::string error;
      const bool loaded = LoadVendorTrackingMetadata(path, &metadata, &start_frame, &end_frame, &warmup_frames, &error);
      CHECK(loaded == expected);
      if (expected) {
        CHECK(metadata.joint_names.size() == 29);
        CHECK(start_frame == 1 && end_frame == 2820 && warmup_frames == 5);
        CHECK(error.empty());
      } else {
        CHECK(!error.empty());
        CHECK(error.find(field) != std::string::npos);
      }
    };

    check_fixture(valid_config("  obs_scales:\n    ang_vel: 0.25\n    dof_pos: 1.0\n    dof_vel: 0.05\n    actions: 1.0\n", true), true, "");
    check_fixture(valid_config("  obs_scales:\n    ang_vel: 0.25\n    dof_pos: 1.0\n    actions: 1.0\n", true), false, "obs_scales.dof_vel");
    check_fixture(valid_config("  obs_scales: 1\n", true), false, "obs_scales");
    check_fixture(valid_config("  obs_scales:\n    ang_vel: not-a-number\n    dof_pos: 1.0\n    dof_vel: 0.05\n    actions: 1.0\n", true), false, "obs_scales.ang_vel");
    check_fixture(valid_config("", false), false, "obs_scales");
    check_fixture("- rl_config\n", false, "root");
    check_fixture("rl_config: []\n", false, "rl_config");
    ::unlink(path.c_str());
  }
}

void TestShadowObservation()
{
  // ---- Shadow observation tests (velocity adapter with shadow prev_action) -----
  {
    const int n = 31;
    PolicyMetadata md = TestMetadata(n);
    VelocityAdapter adapter;
    adapter.Init(md, "obs", "actions");
    CHECK(adapter.Validate(nullptr));

    AdapterObsContext ctx;
    ctx.joint_pos = Eigen::VectorXf::Constant(n, 0.5F);
    ctx.joint_vel = Eigen::VectorXf::Zero(n);
    ctx.ang_vel = Eigen::Vector3f::Zero();
    ctx.projected_gravity = Eigen::Vector3f(0.0F, 0.0F, -1.0F);

    // Shadow prev_action is separate from the active prev_action
    Eigen::VectorXf shadow_prev = Eigen::VectorXf::Constant(n, 0.3F);
    Eigen::VectorXf active_prev = Eigen::VectorXf::Constant(n, -0.2F);

    // Build observation with shadow prev_action
    ctx.prev_action = shadow_prev;
    Eigen::VectorXf shadow_obs;
    std::string error;
    CHECK(adapter.BuildObservation(ctx, &shadow_obs, &error));

    // Build observation with active prev_action
    ctx.prev_action = active_prev;
    Eigen::VectorXf active_obs;
    CHECK(adapter.BuildObservation(ctx, &active_obs, &error));

    CHECK(shadow_obs.size() == active_obs.size());
    // The 'actions' segment starts at offset 68:
    // base_ang_vel(3) proj_gravity(3) joint_pos(31) joint_vel(31) actions(31) command(3)
    bool actions_differ = false;
    for (int i = 68; i < 68 + n; ++i) {
      if (shadow_obs(i) != active_obs(i)) { actions_differ = true; break; }
    }
    CHECK(actions_differ);
    // Verify the shadow prev_action is used
    CHECK_NEAR(shadow_obs(68), 0.3F, 1e-6);
    CHECK_NEAR(active_obs(68), -0.2F, 1e-6);
  }
}

void TestAnchorContractResolver()
{
  // ---------------------------------------------------------- anchor contract resolver ----
  {
    // Build metadata maps representing various ONNX custom metadata states.
    auto make_meta = [](const std::string &anchor, const std::string &bodies) {
      std::map<std::string, std::string> m;
      if (!anchor.empty()) m["anchor_body_name"] = anchor;
      if (!bodies.empty()) m["body_names"] = bodies;
      return m;
    };
    AnchorContract contract;
    std::string error;

    // Valid pelvis (body at non-zero index to catch fixed-index assumptions).
    CHECK(ResolveAnchorContract(make_meta("pelvis", "head,torso_link,pelvis,waist"), true, &contract, &error));
    CHECK(contract.anchor == TrackingAnchor::PELVIS);
    CHECK(contract.body_name == "pelvis");
    CHECK(contract.body_index == 2);
    CHECK(contract.orientation_source == "pelvis_imu");

    // Valid torso_link.
    CHECK(ResolveAnchorContract(make_meta("torso_link", "torso_link,pelvis"), true, &contract, &error));
    CHECK(contract.anchor == TrackingAnchor::TORSO);
    CHECK(contract.body_name == "torso_link");
    CHECK(contract.body_index == 0);
    CHECK(contract.orientation_source == "pelvis_imu_plus_waist_fk");

    // Gravity-only (needs_anchor=false) returns NONE regardless of metadata presence.
    CHECK(ResolveAnchorContract(make_meta("pelvis", "head"), false, &contract, &error));
    CHECK(contract.anchor == TrackingAnchor::NONE);
    CHECK(contract.body_index == -1);

    // Absent anchor_body_name when needed.
    {
      std::map<std::string, std::string> no_anchor = {{"body_names", "head,torso_link"}};
      CHECK(!ResolveAnchorContract(no_anchor, true, &contract, &error));
      CHECK(error.find("anchor_body_name") != std::string::npos);
    }

    // Empty anchor_body_name.
    {
      std::map<std::string, std::string> empty_anchor = {{"anchor_body_name", ""}, {"body_names", "head,torso_link"}};
      CHECK(!ResolveAnchorContract(empty_anchor, true, &contract, &error));
      CHECK(error.find("empty") != std::string::npos);
    }

    // Unsupported anchor name.
    CHECK(!ResolveAnchorContract(make_meta("base_link", "base_link,head"), true, &contract, &error));
    CHECK(error.find("base_link") != std::string::npos);

    // Missing body_names.
    {
      std::map<std::string, std::string> no_bodies = {{"anchor_body_name", "pelvis"}};
      CHECK(!ResolveAnchorContract(no_bodies, true, &contract, &error));
      CHECK(error.find("body_names") != std::string::npos);
    }

    // Empty body_names value.
    {
      std::map<std::string, std::string> empty_bodies = {{"anchor_body_name", "pelvis"}, {"body_names", ""}};
      CHECK(!ResolveAnchorContract(empty_bodies, true, &contract, &error));
      CHECK(error.find("empty") != std::string::npos);
    }

    // Anchor absent from body_names.
    CHECK(!ResolveAnchorContract(make_meta("pelvis", "head,torso_link,waist"), true, &contract, &error));
    CHECK(error.find("absent") != std::string::npos);

    // Duplicate anchor body in body_names.
    CHECK(!ResolveAnchorContract(make_meta("pelvis", "pelvis,head,torso_link,pelvis"), true, &contract, &error));
    CHECK(error.find("more than once") != std::string::npos);
  }
}

void TestImuSourceResolver()
{
  // ---------------------------------------------------------- IMU source resolver ----
  {
    // The export declares, per observation term, which sensor backs it. base_ang_vel is the
    // only IMU-backed term in the tracked actor, and it is at index 3 of these 7 terms.
    static const char *const kObs =
        "command,motion_lookahead,motion_anchor_ori_b,base_ang_vel,joint_pos,joint_vel,actions";
    auto make_imu_meta = [](const char *anchor, const char *bodies, const char *names,
                            const char *sites, const char *sensor_bodies) {
      std::map<std::string, std::string> m;
      m["anchor_body_name"] = anchor;
      m["body_names"] = bodies;
      m["observation_names"] = kObs;
      if (sites != nullptr) {
        m["observation_terms_sensor_name"] = names;
        m["observation_terms_sensor_site"] = sites;
        m["observation_terms_sensor_body"] = sensor_bodies;
      }
      return m;
    };
    const char *const kBodies = "pelvis,torso_link";
    const char *const kPelvisNames = ",,,robot/imu_ang_vel,,,";
    const char *const kPelvisSites = ",,,imu_0,,,";
    const char *const kPelvisMounts = ",,,pelvis,,,";
    const char *const kTorsoNames = ",,,robot/imu_1_ang_vel,,,";
    const char *const kTorsoSites = ",,,imu_1,,,";
    const char *const kTorsoMounts = ",,,torso_link,,,";

    AnchorContract contract;
    std::string error;

    // Legacy export: no sensor provenance at all -> pelvis IMU, and the shipped anchor
    // behavior is unchanged.
    CHECK(ResolveAnchorContract(make_imu_meta("torso_link", kBodies, nullptr, nullptr, nullptr), true, &contract, &error));
    CHECK(contract.imu_source == ImuSource::PELVIS);
    CHECK(contract.orientation_source == "pelvis_imu_plus_waist_fk");
    CHECK(ResolveAnchorContract(make_imu_meta("pelvis", kBodies, nullptr, nullptr, nullptr), true, &contract, &error));
    CHECK(contract.imu_source == ImuSource::PELVIS);
    CHECK(contract.orientation_source == "pelvis_imu");

    // Declared pelvis mount on a torso anchor -> the existing waist-FK reconstruction.
    CHECK(ResolveAnchorContract(make_imu_meta("torso_link", kBodies, kPelvisNames, kPelvisSites, kPelvisMounts),
                                true, &contract, &error));
    CHECK(contract.imu_source == ImuSource::PELVIS);
    CHECK(contract.orientation_source == "pelvis_imu_plus_waist_fk");

    // Declared torso mount on a torso anchor -> the measured torso IMU, no waist FK.
    CHECK(ResolveAnchorContract(make_imu_meta("torso_link", kBodies, kTorsoNames, kTorsoSites, kTorsoMounts),
                                true, &contract, &error));
    CHECK(contract.imu_source == ImuSource::TORSO);
    CHECK(contract.orientation_source == "torso_imu");
    CHECK(contract.body_name == "torso_link");

    // The entity prefix is optional in either direction (the exporter strips it, but a
    // hand-edited fixture or a future exporter need not).
    CHECK(ResolveAnchorContract(make_imu_meta("torso_link", kBodies, kTorsoNames, ",,,printer/imu_1,,,",
                                              ",,,printer/torso_link,,,"),
                                true, &contract, &error));
    CHECK(contract.imu_source == ImuSource::TORSO);
    CHECK(ResolveAnchorContract(make_imu_meta("torso_link", kBodies, kTorsoNames, ",,,imu_1,,,", ",,,torso_link,,,"),
                                true, &contract, &error));
    CHECK(contract.imu_source == ImuSource::TORSO);

    // A pelvis anchor can only be the pelvis IMU. The torso IMU + pelvis anchor combination
    // is never trained, so it fails closed instead of silently reading the wrong sensor.
    CHECK(!ResolveAnchorContract(make_imu_meta("pelvis", kBodies, kTorsoNames, kTorsoSites, kTorsoMounts),
                                true, &contract, &error));
    CHECK(error.find("pelvis anchor requires the pelvis IMU") != std::string::npos);

    // Truncated provenance array (6 entries for 7 terms).
    CHECK(!ResolveAnchorContract(make_imu_meta("torso_link", kBodies, kTorsoNames, ",,,imu_1,,", kTorsoMounts),
                                true, &contract, &error));
    CHECK(error.find("one entry per observation term") != std::string::npos);

    // A site/body pair that contradicts itself is not silently resolved.
    CHECK(!ResolveAnchorContract(make_imu_meta("torso_link", kBodies, kTorsoNames, kTorsoSites, kPelvisMounts),
                                true, &contract, &error));
    CHECK(error.find("not a supported IMU") != std::string::npos);

    // Unknown site on a known body.
    CHECK(!ResolveAnchorContract(make_imu_meta("torso_link", kBodies, kTorsoNames, ",,,imu_9,,,", kTorsoMounts),
                                true, &contract, &error));
    CHECK(error.find("not a supported IMU") != std::string::npos);

    // Provenance declared, but the export has no base_ang_vel term to attach it to.
    {
      std::map<std::string, std::string> no_gyro =
          make_imu_meta("torso_link", kBodies, kTorsoNames, kTorsoSites, kTorsoMounts);
      no_gyro["observation_names"] =
          "command,motion_lookahead,motion_anchor_ori_b,base_lin_vel,joint_pos,joint_vel,actions";
      CHECK(!ResolveAnchorContract(no_gyro, true, &contract, &error));
      CHECK(error.find("no 'base_ang_vel' term") != std::string::npos);
    }

    // Partial provenance (one of the three keys missing) is an error, not a legacy fallback.
    {
      std::map<std::string, std::string> partial = make_imu_meta("torso_link", kBodies, kTorsoNames, kTorsoSites, kTorsoMounts);
      partial.erase("observation_terms_sensor_body");
      CHECK(!ResolveAnchorContract(partial, true, &contract, &error));
      CHECK(error.find("must be present together") != std::string::npos);
    }
    // An explicitly empty provenance key is an error, not "absent".
    {
      std::map<std::string, std::string> blank = make_imu_meta("torso_link", kBodies, kTorsoNames, kTorsoSites, kTorsoMounts);
      blank["observation_terms_sensor_site"] = "";
      CHECK(!ResolveAnchorContract(blank, true, &contract, &error));
      CHECK(error.find("present but empty") != std::string::npos);
    }
    // An anchor-free contract still reports which IMU backs base_ang_vel.
    CHECK(ResolveAnchorContract(make_imu_meta("torso_link", kBodies, kTorsoNames, kTorsoSites, kTorsoMounts),
                                false, &contract, &error));
    CHECK(contract.anchor == TrackingAnchor::NONE);
    CHECK(contract.imu_source == ImuSource::TORSO);
  }
}

void TestContractDrivenMeasuredAnchor()
{
  // ------------------------------------------------- contract-driven measured anchor ----
  {
    const Eigen::Quaternionf pelvis(0.945680943F, 0.100645320F, -0.073073772F, 0.300363610F);
    const Eigen::Vector3f waist(-1.3F, 0.35F, -0.25F);
    const Eigen::Quaternionf expected_torso(0.935187541F, 0.064366728F, 0.202336175F, -0.283445337F);
    const Eigen::Quaternionf torso(0.9F, 0.1F, -0.2F, 0.375F);  // normalized below
    const Eigen::Quaternionf torso_unit = torso.normalized();
    Eigen::Quaternionf result;
    std::string error;

    // Torso anchor + pelvis IMU keeps the exact FK path.
    AnchorContract fk;
    fk.anchor = TrackingAnchor::TORSO;
    fk.imu_source = ImuSource::PELVIS;
    CHECK(ComputeMeasuredAnchorOrientation(fk, pelvis, torso_unit, waist, &result, &error));
    CHECK(result.toRotationMatrix().isApprox(expected_torso.toRotationMatrix(), 1e-6F));

    // Torso anchor + torso IMU measures the torso directly and NEVER reads the waist
    // joints: NaN waist data is fine on this path.
    AnchorContract measured;
    measured.anchor = TrackingAnchor::TORSO;
    measured.imu_source = ImuSource::TORSO;
    Eigen::Vector3f nan_waist = waist;
    nan_waist.y() = std::numeric_limits<float>::quiet_NaN();
    CHECK(ComputeMeasuredAnchorOrientation(measured, pelvis, torso_unit, nan_waist, &result, &error));
    CHECK(result.toRotationMatrix().isApprox(torso_unit.toRotationMatrix(), 1e-6F));
    // ... and it does not depend on the pelvis IMU either.
    CHECK(ComputeMeasuredAnchorOrientation(measured, Eigen::Quaternionf(0, 0, 0, 0), torso_unit,
                                           Eigen::Vector3f::Zero(), &result, &error));
    CHECK(result.toRotationMatrix().isApprox(torso_unit.toRotationMatrix(), 1e-6F));

    // Degenerate / non-finite / badly scaled torso IMU quaternions fail closed and do NOT
    // silently fall back to the FK reconstruction.
    const Eigen::Quaternionf before = result;
    CHECK(!ComputeMeasuredAnchorOrientation(measured, pelvis, Eigen::Quaternionf(0, 0, 0, 0), waist, &result, &error));
    CHECK(error.find("torso IMU quaternion") != std::string::npos);
    CHECK(result.coeffs() == before.coeffs());
    CHECK(!ComputeMeasuredAnchorOrientation(measured, pelvis, Eigen::Quaternionf(2.0F, 0.0F, 0.0F, 0.0F), waist,
                                            &result, &error));
    CHECK(error.find("torso IMU quaternion") != std::string::npos);
    CHECK(!ComputeMeasuredAnchorOrientation(measured, pelvis,
                                            Eigen::Quaternionf(std::nanf(""), 0.0F, 0.0F, 0.0F), waist, &result, &error));
    CHECK(error.find("torso IMU quaternion") != std::string::npos);

    // The FK path with a zero waist reduces to the pelvis orientation (waist_ypr=0 is the
    // identity rotation), which is what the runtime passes when the waist is at zero.
    CHECK(ComputeMeasuredAnchorOrientation(fk, pelvis, torso_unit, Eigen::Vector3f::Zero(), &result, &error));
    CHECK(result.toRotationMatrix().isApprox(pelvis.normalized().toRotationMatrix(), 1e-6F));

    // NONE stays a hard failure.
    AnchorContract none;
    none.anchor = TrackingAnchor::NONE;
    CHECK(!ComputeMeasuredAnchorOrientation(none, pelvis, torso_unit, waist, &result, &error));
    CHECK(error.find("NONE") != std::string::npos);
  }
}

void TestAdapterRejectsTorsoImuGravity()
{
  // ------------------------------------------- adapter rejects torso IMU + gravity ----
  {
    // Same seven tracked terms, with the torso IMU declared on base_ang_vel.
    auto tracking_md = [](bool with_gravity) {
      PolicyMetadata md = TestMetadata(31);
      md.command_names = {"motion"};
      if (with_gravity) {
        md.observation_names = {"command", "motion_lookahead", "projected_gravity", "motion_anchor_ori_b",
                                "base_ang_vel", "joint_pos", "joint_vel", "actions"};
      } else {
        md.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                                "joint_pos", "joint_vel", "actions"};
      }
      const size_t count = md.observation_names.size();
      md.observation_terms_scale.assign(count, 1.0);
      md.observation_terms_history_length.assign(count, 0);
      md.observation_terms_flatten_history_dim.assign(count, true);
      md.observation_terms_sensor_name.assign(count, "");
      md.observation_terms_sensor_site.assign(count, "");
      md.observation_terms_sensor_body.assign(count, "");
      const size_t gyro_index = with_gravity ? 4 : 3;
      md.observation_terms_sensor_name[gyro_index] = "robot/imu_1_ang_vel";
      md.observation_terms_sensor_site[gyro_index] = "imu_1";
      md.observation_terms_sensor_body[gyro_index] = "torso_link";
      return md;
    };
    const std::vector<std::string> bodies = {"pelvis", "torso_link"};
    std::string error;

    // Supported: torso anchor + torso IMU, no gravity term.
    {
      TrackingAdapter adapter;
      PolicyMetadata md = tracking_md(false);
      adapter.Init(md, "obs", "actions", "torso_link", bodies);
      CHECK(adapter.Validate(&error));
      CHECK(adapter.imu_source() == ImuSource::TORSO);
      CHECK(adapter.orientation_source() == "torso_imu");
      CHECK(adapter.selected_anchor() == TrackingAnchor::TORSO);
    }

    // Rejected: the same torso IMU with a projected_gravity term the runtime cannot feed in
    // the torso frame (the trained gravity observation is the pelvis/root measurement).
    {
      TrackingAdapter adapter;
      PolicyMetadata md = tracking_md(true);
      adapter.Init(md, "obs", "actions", "torso_link", bodies);
      CHECK(!adapter.Validate(&error));
      CHECK(error.find("projected_gravity") != std::string::npos);
      CHECK(error.find("torso") != std::string::npos);
    }

    // Unchanged: the same gravity-term policy with the pelvis IMU is fine.
    {
      PolicyMetadata md = tracking_md(true);
      const size_t gyro_index = 4;
      md.observation_terms_sensor_name[gyro_index] = "robot/imu_ang_vel";
      md.observation_terms_sensor_site[gyro_index] = "imu_0";
      md.observation_terms_sensor_body[gyro_index] = "pelvis";
      TrackingAdapter adapter;
      adapter.Init(md, "obs", "actions", "torso_link", bodies);
      CHECK(adapter.Validate(&error));
      CHECK(adapter.imu_source() == ImuSource::PELVIS);
      CHECK(adapter.orientation_source() == "pelvis_imu_plus_waist_fk");
    }
  }
}

void TestExtractReferenceQuaternion()
{
  // ---------------------------------------------------------- ExtractReferenceQuaternion ----
  {
    Eigen::MatrixXf bodies(3, 4);
    bodies.setZero();
    bodies.row(0) = Eigen::RowVector4f(1.0F, 0.0F, 0.0F, 0.0F);  // identity
    bodies.row(1) = Eigen::RowVector4f(0.0F, 0.0F, 0.0F, 1.0F);  // 180 deg about Z: w=0, z=1
    bodies.row(2) = Eigen::RowVector4f(0.70710678F, 0.70710678F, 0.0F, 0.0F);  // 90 deg about X

    Eigen::Quaternionf q;
    std::string error;

    CHECK(ExtractReferenceQuaternion(bodies, 0, &q, &error));
    CHECK_NEAR(q.w(), 1.0F, 1e-6);
    CHECK_NEAR(q.x(), 0.0F, 1e-6);

    // Index 1: w=0,z=1 -> -180 deg about Z (the sign may flip, but axis should be Z).
    CHECK(ExtractReferenceQuaternion(bodies, 1, &q, &error));
    CHECK_NEAR(q.norm(), 1.0F, 1e-6);
    CHECK(std::abs(q.w()) < 1e-6F);  // roughly 0
    CHECK(std::abs(q.z()) > 0.999F); // roughly +/-1

    // Index 2: 90 deg about X.
    CHECK(ExtractReferenceQuaternion(bodies, 2, &q, &error));
    CHECK_NEAR(q.w(), 0.70710678F, 1e-6);
    CHECK_NEAR(q.x(), 0.70710678F, 1e-6);

    // Out of bounds.
    CHECK(!ExtractReferenceQuaternion(bodies, 3, &q, &error));
    CHECK(error.find("out of bounds") != std::string::npos);

    // Wrong columns.
    Eigen::MatrixXf bad_cols(3, 3);
    bad_cols.setZero();
    CHECK(!ExtractReferenceQuaternion(bad_cols, 0, &q, &error));
    CHECK(error.find("exactly 4 columns") != std::string::npos);

    // Degenerate (all zeros).
    Eigen::MatrixXf zeros(1, 4);
    zeros.setZero();
    CHECK(!ExtractReferenceQuaternion(zeros, 0, &q, &error));
    CHECK(error.find("degenerate") != std::string::npos);

    // Non-finite.
    Eigen::MatrixXf nan_row(1, 4);
    nan_row.setConstant(std::nanf(""));
    CHECK(!ExtractReferenceQuaternion(nan_row, 0, &q, &error));
    CHECK(error.find("non-finite") != std::string::npos);

    // Negative sign: quaternion * -1.01 should still extract and normalize.
    Eigen::MatrixXf neg(1, 4);
    neg << -0.70710678F, -0.70710678F, 0.0F, 0.0F;
    CHECK(ExtractReferenceQuaternion(neg, 0, &q, &error));
    // The extracted quaternion may be at either sign. Check its axis is correct.
    CHECK_NEAR(std::abs(q.w()), 0.70710678F, 1e-6);
    CHECK_NEAR(std::abs(q.x()), 0.70710678F, 1e-6);
    CHECK_NEAR(q.norm(), 1.0F, 1e-6);
  }
}

void TestComputeMeasuredAnchorOrientation()
{
  // ---------------------------------------------------------- ComputeMeasuredAnchorOrientation ----
  {
    const Eigen::Quaternionf pelvis(0.945680943F, 0.100645320F, -0.073073772F, 0.300363610F);
    const Eigen::Vector3f waist(-1.3F, 0.35F, -0.25F);
    const Eigen::Quaternionf expected_torso(0.935187541F, 0.064366728F, 0.202336175F, -0.283445337F);
    Eigen::Quaternionf result;
    std::string error;

    // PELVIS: returns normalized pelvis quaternion directly (waist checked for finiteness).
    CHECK(ComputeMeasuredAnchorOrientation(TrackingAnchor::PELVIS, pelvis, waist, &result, &error));
    CHECK(result.toRotationMatrix().isApprox(pelvis.normalized().toRotationMatrix(), 1e-6F));

    // PELVIS with zero waist (still finite -> ok).
    CHECK(ComputeMeasuredAnchorOrientation(TrackingAnchor::PELVIS, pelvis, Eigen::Vector3f::Zero(), &result, &error));
    CHECK(result.toRotationMatrix().isApprox(pelvis.normalized().toRotationMatrix(), 1e-6F));

    // TORSO: delegates to ComputeX2TorsoOrientation.
    CHECK(ComputeMeasuredAnchorOrientation(TrackingAnchor::TORSO, pelvis, waist, &result, &error));
    CHECK(result.toRotationMatrix().isApprox(expected_torso.toRotationMatrix(), 1e-6F));

    // NONE: returns false.
    CHECK(!ComputeMeasuredAnchorOrientation(TrackingAnchor::NONE, pelvis, waist, &result, &error));
    CHECK(error.find("NONE") != std::string::npos);

    // Degenerate pelvis for PELVIS.
    const Eigen::Quaternionf before = result;
    CHECK(!ComputeMeasuredAnchorOrientation(TrackingAnchor::PELVIS, Eigen::Quaternionf(0, 0, 0, 0), waist, &result, &error));
    CHECK(result.coeffs() == before.coeffs());

    // PELVIS does NOT inspect waist_ypr: NaN waist data is ignored (the runtime's own
    // full joint-state safety requirements are independent).
    Eigen::Vector3f nan_waist = waist;
    nan_waist.y() = std::numeric_limits<float>::quiet_NaN();
    CHECK(ComputeMeasuredAnchorOrientation(TrackingAnchor::PELVIS, pelvis, nan_waist, &result, &error));
    CHECK(result.toRotationMatrix().isApprox(pelvis.normalized().toRotationMatrix(), 1e-6F));

    // TORSO rejects NaN waist (the FK depends on it).
    CHECK(!ComputeMeasuredAnchorOrientation(TrackingAnchor::TORSO, pelvis, nan_waist, &result, &error));
    CHECK(error.find("waist") != std::string::npos);
  }
}

void TestUpdateReferenceValidation()
{
  // ---------------------------------------------------------- UpdateReference validation ----
  {
    // UpdateReference must reject invalid body_quat_w (zero/quaternion, wrong shape)
    // while preserving cached state and exposing failure.
    const int n = 31;
    PolicyMetadata md = TestMetadata(n);
    md.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                            "joint_pos", "joint_vel", "actions"};
    md.observation_terms_scale = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    md.command_names           = {"motion"};
    TrackingAdapter adapter;
    adapter.Init(md, "obs", "actions", "torso_link", {"torso_link", "pelvis"});

    Eigen::VectorXf ref_pos = Eigen::VectorXf::Constant(n, 0.5F);
    Eigen::VectorXf ref_vel = Eigen::VectorXf::Zero(n);
    adapter.BeginTracking(Eigen::Quaternionf::Identity(), ref_pos, ref_vel,
                          Eigen::Quaternionf::Identity(), 0.0, 1.0);
    CHECK_NEAR(adapter.time_step(), 0.0, 1e-9);

    // Valid body_quat_w: [bodies=2, cols=4], body_index 0 (torso_link).
    Eigen::MatrixXf good_quat(2, 4);
    good_quat.setZero();
    good_quat.row(0) = Eigen::RowVector4f(1.0F, 0.0F, 0.0F, 0.0F);
    good_quat.row(1) = Eigen::RowVector4f(0.0F, 1.0F, 0.0F, 0.0F);
    CHECK(adapter.UpdateReference(ref_pos, ref_vel, good_quat, 0.5));
    CHECK(!adapter.reference_update_failed());
    CHECK_NEAR(adapter.time_step(), 1.0, 1e-9);

    // Degenerate reference: body_quat_w row 0 is all zeros.
    Eigen::MatrixXf bad_quat(2, 4);
    bad_quat.setZero();
    const double clock_before = adapter.time_step();
    CHECK(!adapter.UpdateReference(ref_pos, ref_vel, bad_quat, 1.5));
    CHECK(adapter.reference_update_failed());
    CHECK(adapter.reference_update_error().find("degenerate") != std::string::npos);
    // Clock did not advance.
    CHECK_NEAR(adapter.time_step(), clock_before, 1e-9);

    // Wrong column count.
    Eigen::MatrixXf wrong_cols(2, 3);
    wrong_cols.setZero();
    CHECK(!adapter.UpdateReference(ref_pos, ref_vel, wrong_cols, 1.5));
    CHECK(adapter.reference_update_failed());
    CHECK(adapter.reference_update_error().find("4 columns") != std::string::npos);
    CHECK_NEAR(adapter.time_step(), clock_before, 1e-9);

    // Non-finite reference quaternion.
    Eigen::MatrixXf nan_quat(2, 4);
    nan_quat.setConstant(std::nanf(""));
    CHECK(!adapter.UpdateReference(ref_pos, ref_vel, nan_quat, 1.5));
    CHECK(adapter.reference_update_failed());
    CHECK(adapter.reference_update_error().find("non-finite") != std::string::npos);
    CHECK_NEAR(adapter.time_step(), clock_before, 1e-9);

    // Gravity-only adapter: no anchor_idx_, so no quaternion extraction, always passes.
    {
      PolicyMetadata gravity = TestMetadata(n);
      gravity.observation_names = {"command", "motion_lookahead", "projected_gravity", "base_ang_vel",
                                   "joint_pos", "joint_vel", "actions"};
      gravity.observation_terms_scale = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
      gravity.command_names = {"motion"};
      TrackingAdapter grav_adapter;
      grav_adapter.Init(gravity, "obs", "actions", "", {});
      CHECK(grav_adapter.Validate(nullptr));
      grav_adapter.BeginTracking(Eigen::Quaternionf::Identity(), ref_pos, ref_vel,
                                  Eigen::Quaternionf::Identity(), 0.0, 1.0);
      // Even with a zero-filled body_quat_w, gravity-only has no anchor_idx_, so
      // UpdateReference should succeed (no quaternion extraction).
      Eigen::MatrixXf dummy(1, 4);
      dummy.setZero();
      CHECK(grav_adapter.UpdateReference(ref_pos, ref_vel, dummy, 0.5));
      CHECK(!grav_adapter.reference_update_failed());
    }
  }
}

void TestBeginTrackingValidation()
{
  // ---------------------------------------------------------- BeginTracking validation ----
  {
    // BeginTracking must reject degenerate/non-finite anchors or size-mismatched probe
    // reference vectors BEFORE mutating cached state, and expose the failure.
    const int n = 31;
    PolicyMetadata md = TestMetadata(n);
    md.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                            "joint_pos", "joint_vel", "actions"};
    md.observation_terms_scale = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    md.command_names           = {"motion"};
    TrackingAdapter adapter;
    adapter.Init(md, "obs", "actions", "torso_link", {"torso_link", "pelvis"});

    Eigen::VectorXf ref_pos = Eigen::VectorXf::Constant(n, 0.5F);
    Eigen::VectorXf ref_vel = Eigen::VectorXf::Zero(n);

    // Valid first call succeeds and exposes no failure.
    CHECK(adapter.BeginTracking(Eigen::Quaternionf::Identity(), ref_pos, ref_vel,
                                Eigen::Quaternionf::Identity(), 0.0, 1.0));
    CHECK(!adapter.begin_tracking_failed());
    CHECK_NEAR(adapter.time_step(), 0.0, 1e-9);

    // Degenerate robot anchor.
    CHECK(!adapter.BeginTracking(Eigen::Quaternionf(0, 0, 0, 0), ref_pos, ref_vel,
                                 Eigen::Quaternionf::Identity(), 0.0, 1.0));
    CHECK(adapter.begin_tracking_failed());
    CHECK(adapter.begin_tracking_error().find("robot anchor") != std::string::npos);

    // Degenerate probe anchor.
    CHECK(!adapter.BeginTracking(Eigen::Quaternionf::Identity(), ref_pos, ref_vel,
                                 Eigen::Quaternionf(0, 0, 0, 0), 0.0, 1.0));
    CHECK(adapter.begin_tracking_error().find("probe anchor") != std::string::npos);

    // Non-finite robot anchor.
    Eigen::Quaternionf nan_anchor = Eigen::Quaternionf::Identity();
    nan_anchor.w() = std::numeric_limits<float>::quiet_NaN();
    CHECK(!adapter.BeginTracking(nan_anchor, ref_pos, ref_vel,
                                 Eigen::Quaternionf::Identity(), 0.0, 1.0));
    CHECK(adapter.begin_tracking_error().find("non-finite") != std::string::npos);

    // Size-mismatched probe reference.
    Eigen::VectorXf short_pos(n - 1);
    short_pos.setZero();
    CHECK(!adapter.BeginTracking(Eigen::Quaternionf::Identity(), short_pos, ref_vel,
                                 Eigen::Quaternionf::Identity(), 0.0, 1.0));
    CHECK(adapter.begin_tracking_error().find("size mismatch") != std::string::npos);

    // Non-finite probe reference.
    Eigen::VectorXf nan_pos(n);
    nan_pos.setConstant(std::nanf(""));
    CHECK(!adapter.BeginTracking(Eigen::Quaternionf::Identity(), nan_pos, ref_vel,
                                 Eigen::Quaternionf::Identity(), 0.0, 1.0));
    CHECK(adapter.begin_tracking_error().find("non-finite") != std::string::npos);

    // State preserved across failures: a subsequent valid call still works.
    CHECK(adapter.BeginTracking(Eigen::Quaternionf::Identity(), ref_pos, ref_vel,
                                Eigen::Quaternionf::Identity(), 3.0, 1.0));
    CHECK(!adapter.begin_tracking_failed());
    CHECK_NEAR(adapter.time_step(), 3.0, 1e-9);
  }
}

void TestSharedValidatorInValidate()
{
  // ---------------------------------------------------------- F1: shared validator in Validate ----
  {
    // Validate must call the same shared resolver as the loader. Direct Init with
    // duplicate or unknown anchor body names must fail Validate.
    PolicyMetadata md = TestMetadata(31);
    md.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                            "joint_pos", "joint_vel", "actions"};
    md.observation_terms_scale = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    md.command_names = {"motion"};
    std::string error;

    {
      // Duplicate anchor body in body_names.
      TrackingAdapter adpt;
      adpt.Init(md, "obs", "actions", "pelvis", {"pelvis", "torso_link", "pelvis"});
      CHECK(!adpt.Validate(&error));
      CHECK(error.find("more than once") != std::string::npos);
    }
    {
      // Unknown anchor body name.
      TrackingAdapter adpt;
      adpt.Init(md, "obs", "actions", "waist", {"waist", "torso_link"});
      CHECK(!adpt.Validate(&error));
      CHECK(error.find("unsupported") != std::string::npos);
    }
    {
      // Anchor absent from body_names.
      TrackingAdapter adpt;
      adpt.Init(md, "obs", "actions", "pelvis", {"torso_link", "head"});
      CHECK(!adpt.Validate(&error));
      CHECK(error.find("absent") != std::string::npos);
    }
    {
      // Valid pelvis anchor passes.
      TrackingAdapter adpt;
      adpt.Init(md, "obs", "actions", "pelvis", {"head", "pelvis", "torso_link"});
      CHECK(adpt.Validate(&error));
    }
    {
      // Gravity-only with anchor metadata still resolves to NONE (needs_anchor=false).
      PolicyMetadata gravity_md = md;
      gravity_md.observation_names = {"command", "motion_lookahead", "projected_gravity", "base_ang_vel",
                                      "joint_pos", "joint_vel", "actions"};
      TrackingAdapter grav_adpt;
      grav_adpt.Init(gravity_md, "obs", "actions", "pelvis", {"pelvis", "head"});
      CHECK(grav_adpt.Validate(&error));
      CHECK(grav_adpt.anchor_contract().anchor == TrackingAnchor::NONE);
      CHECK(grav_adpt.anchor_contract().body_index == -1);
      CHECK(grav_adpt.selected_anchor() == TrackingAnchor::NONE);
      CHECK(grav_adpt.anchor_body_index() == -1);
      const Eigen::VectorXf zeros = Eigen::VectorXf::Zero(31);
      const Eigen::Quaternionf unused_quat(0, 0, 0, 0);
      CHECK(grav_adpt.BeginTracking(unused_quat, zeros, zeros, unused_quat, 0.0, 1.0));
      CHECK(grav_adpt.UpdateReference(zeros, zeros, Eigen::MatrixXf(), 1.0));
      AdapterObsContext ctx;
      ctx.joint_pos = zeros;
      ctx.joint_vel = zeros;
      ctx.prev_action = zeros;
      ctx.projected_gravity = Eigen::Vector3f(0, 0, -1);
      ctx.robot_anchor_quat_w = unused_quat;
      Eigen::VectorXf obs;
      CHECK(grav_adpt.BuildObservation(ctx, &obs, &error));
    }
    // Direct Init/Begin must not bypass the exact contract used by Validate.
    for (const auto &bodies : std::vector<std::vector<std::string>>{
             {"pelvis", "pelvis"}, {"pelvis", "head", "head"}, {"pelvis", ""}}) {
      TrackingAdapter invalid;
      invalid.Init(md, "obs", "actions", "pelvis", bodies);
      const Eigen::VectorXf zeros = Eigen::VectorXf::Zero(31);
      CHECK(!invalid.BeginTracking(Eigen::Quaternionf::Identity(), zeros, zeros,
                                   Eigen::Quaternionf::Identity(), 0.0, 1.0));
    }
    for (const std::string &body_list : {"pelvis,,head", "pelvis,", "pelvis,head,head"}) {
      AnchorContract contract;
      CHECK(!ResolveAnchorContract({{"anchor_body_name", "pelvis"}, {"body_names", body_list}},
                                    true, &contract, &error));
    }
    {
      // Empty body_names with anchor requirement fails.
      TrackingAdapter adpt;
      adpt.Init(md, "obs", "actions", "pelvis", {});
      CHECK(!adpt.Validate(&error));
      CHECK(error.find("empty") != std::string::npos);
    }
  }
}

void TestYawAlignmentQuaternionNormalization()
{
  // ---------------------------------------------------------- F3: yaw-alignment quaternion normalization ----
  {
    // BeginTracking must normalize both entry quaternions before YawOnly so that
    // scaled or sign-flipped unit quaternions produce the same heading alignment.
    const int n = 31;
    PolicyMetadata md = TestMetadata(n);
    md.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                            "joint_pos", "joint_vel", "actions"};
    md.observation_terms_scale = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    md.command_names = {"motion"};
    AdapterObsContext ctx;
    ctx.joint_pos = Eigen::VectorXf::Zero(n);
    ctx.joint_vel = Eigen::VectorXf::Zero(n);
    ctx.prev_action = Eigen::VectorXf::Zero(n);

    const float deg30 = 30.0F * static_cast<float>(M_PI) / 180.0F;
    const float deg60 = 60.0F * static_cast<float>(M_PI) / 180.0F;
    const Eigen::Quaternionf base_z30(std::cos(deg30 / 2.0F), 0.0F, 0.0F, std::sin(deg30 / 2.0F));
    const Eigen::Quaternionf anchor_ym60(std::cos(-deg60 / 2.0F), 0.0F, 0.0F, std::sin(-deg60 / 2.0F));

    // Unit quaternions: identity expected in 6D because yaw-only handles the z=30 -> 60 align.
    Eigen::VectorXf obs_unit;
    std::string error;
    {
      TrackingAdapter adapter;
      adapter.Init(md, "obs", "actions", "torso_link", {"torso_link"});
      adapter.BeginTracking(base_z30, ctx.joint_pos, ctx.joint_vel, anchor_ym60, 0.0, 1.0);
      ctx.robot_anchor_quat_w = base_z30;
      CHECK(adapter.BuildObservation(ctx, &obs_unit, &error));
    }
    // Scaled by -1.01 (same rotation, opposite sign, scaled magnitude).
    Eigen::VectorXf obs_scaled;
    {
      TrackingAdapter adapter;
      adapter.Init(md, "obs", "actions", "torso_link", {"torso_link"});
      const Eigen::Quaternionf scaled_rot = Eigen::Quaternionf(base_z30.w() * -1.01F, base_z30.x() * -1.01F,
                                                                base_z30.y() * -1.01F, base_z30.z() * -1.01F);
      const Eigen::Quaternionf scaled_anc = Eigen::Quaternionf(anchor_ym60.w() * -1.01F, anchor_ym60.x() * -1.01F,
                                                                anchor_ym60.y() * -1.01F, anchor_ym60.z() * -1.01F);
      adapter.BeginTracking(scaled_rot, ctx.joint_pos, ctx.joint_vel,
                            scaled_anc, 0.0, 1.0);
      ctx.robot_anchor_quat_w = scaled_rot;
      CHECK(adapter.BuildObservation(ctx, &obs_scaled, &error));
    }
    // Observation must be identical (same 6D anchor, same reference state).
    CHECK(obs_unit.size() == obs_scaled.size());
    for (int i = 0; i < obs_unit.size(); ++i) {
      CHECK_NEAR(obs_unit(i), obs_scaled(i), 1e-6F);
    }
  }
}

void TestPelvisBuildObservation()
{
  // ---------------------------------------------------------- F4: pelvis BuildObservation ----
  {
    // Pelvis anchor observation with distinct reference body rows: the adapter must
    // select the pelvis body's quaternion from the reference table by name, not by
    // fixed index 0 or 7.
    const int n = 31;
    PolicyMetadata md = TestMetadata(n);
    md.observation_names = {"command", "motion_lookahead", "motion_anchor_ori_b", "base_ang_vel",
                            "joint_pos", "joint_vel", "actions"};
    md.observation_terms_scale = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    md.command_names = {"motion"};

    // Body order: torso_link(0), pelvis(1), head(2) - so pelvis is at index 1.
    TrackingAdapter adapter;
    adapter.Init(md, "obs", "actions", "pelvis", {"torso_link", "pelvis", "head"});
    CHECK(adapter.Validate(nullptr));
    CHECK(adapter.anchor_body_index() == 1);
    CHECK(adapter.selected_anchor() == TrackingAnchor::PELVIS);
    CHECK(adapter.anchor_contract().body_index == 1);
    CHECK(adapter.anchor_contract().orientation_source == "pelvis_imu");

    Eigen::VectorXf ref_pos = Eigen::VectorXf::Constant(n, 0.2F);
    Eigen::VectorXf ref_vel = Eigen::VectorXf::Constant(n, 0.05F);

    // Body quaternion table: distinct rows so index selection is verifiable.
    const float sqrt2_2 = std::sqrt(2.0F) / 2.0F;
    Eigen::MatrixXf body_quat(3, 4);
    body_quat.setZero();
    body_quat.row(0) = Eigen::RowVector4f(1.0F, 0.0F, 0.0F, 0.0F);  // torso: identity
    body_quat.row(1) = Eigen::RowVector4f(sqrt2_2, sqrt2_2, 0.0F, 0.0F);  // pelvis: 90 deg about X
    body_quat.row(2) = Eigen::RowVector4f(0.0F, 0.0F, 0.0F, 1.0F);  // head: 180 deg about Z

    AdapterObsContext ctx;
    ctx.ang_vel = Eigen::Vector3f(0.1F, 0.2F, 0.3F);
    ctx.joint_pos = Eigen::VectorXf::Zero(n);
    ctx.joint_vel = Eigen::VectorXf::Zero(n);
    ctx.prev_action = Eigen::VectorXf::Zero(n);

    // Identity measured anchor: robot anchor = identity.
    ctx.robot_anchor_quat_w = Eigen::Quaternionf::Identity();
    std::string error;

    // BeginTracking with identity measured and pelvis probe (row 1: 90 deg about X).
    Eigen::Quaternionf probe_ref(0.0F, 0.0F, 0.0F, 0.0F);
    CHECK(ExtractReferenceQuaternion(body_quat, 1, &probe_ref, &error));
    CHECK(adapter.BeginTracking(Eigen::Quaternionf::Identity(), ref_pos, ref_vel,
                                probe_ref, 0.0, 1.0));

    // First observation: measured=identity, aligned reference=probe_ref (90 deg about X).
    // The 6D anchor term = R(body<-aligned_anchor) first two columns.
    // aligned = align_rot * ref_anchor = identity * 90deg_about_X
    // measured_robot = identity
    // R = identity^T * 90deg_about_X = 90deg_about_X
    // first two columns of 90deg_about_X:
    //   [1, 0]  [0, 0]  [0, 1] = m00=1, m01=0, m10=0, m11=0, m20=0, m21=1
    Eigen::VectorXf obs;
    CHECK(adapter.BuildObservation(ctx, &obs, &error));
    CHECK_NEAR(obs(62), 1.0F, 1e-6); CHECK_NEAR(obs(63), 0.0F, 1e-6);
    CHECK_NEAR(obs(64), 0.0F, 1e-6); CHECK_NEAR(obs(65), 0.0F, 1e-6);
    CHECK_NEAR(obs(66), 0.0F, 1e-6); CHECK_NEAR(obs(67), 1.0F, 1e-6);

    // UpdateReference with a live frame: new pelvis reference at row 1
    // changes to identify (90 deg about X -> identity).
    Eigen::MatrixXf live_quat(3, 4);
    live_quat.setZero();
    live_quat.row(0) = Eigen::RowVector4f(1.0F, 0.0F, 0.0F, 0.0F);
    live_quat.row(1) = Eigen::RowVector4f(1.0F, 0.0F, 0.0F, 0.0F);  // pelvis now identity
    live_quat.row(2) = Eigen::RowVector4f(0.0F, 0.0F, 0.0F, 1.0F);
    CHECK(adapter.UpdateReference(ref_pos, ref_vel, live_quat, 1.0));

    // After update, reference is identity -> aligned reference = align_rot * I = identity
    // 6D anchor term becomes identity columns [1,0,0,1,0,0] when measured is also identity.
    CHECK(adapter.BuildObservation(ctx, &obs, &error));
    CHECK_NEAR(obs(62), 1.0F, 1e-6); CHECK_NEAR(obs(63), 0.0F, 1e-6);
    CHECK_NEAR(obs(64), 0.0F, 1e-6); CHECK_NEAR(obs(65), 1.0F, 1e-6);
    CHECK_NEAR(obs(66), 0.0F, 1e-6); CHECK_NEAR(obs(67), 0.0F, 1e-6);
  }
}

void TestVelocityGuidanceConsole()
{
  // ------------------------------------------- root-velocity guidance console (a+9) ----
  {
    // a+7's refusal order plus the configuration gate.  A refused request never arms the console,
    // so this pure classifier is the one place the order is decided.
    CHECK(ClassifyVelocityGuidanceRequest(false, true, false, false, false, false) ==
          VelocityGuidanceRequestVerdict::REFUSE_NOT_CONFIGURED);
    CHECK(ClassifyVelocityGuidanceRequest(true, false, false, false, false, false) ==
          VelocityGuidanceRequestVerdict::REFUSE_NOT_ENABLED);
    CHECK(ClassifyVelocityGuidanceRequest(true, true, true, false, false, false) ==
          VelocityGuidanceRequestVerdict::REFUSE_OBSERVE_ONLY);
    CHECK(ClassifyVelocityGuidanceRequest(true, true, false, true, false, false) ==
          VelocityGuidanceRequestVerdict::REFUSE_LATCHED);
    CHECK(ClassifyVelocityGuidanceRequest(true, true, false, false, true, false) ==
          VelocityGuidanceRequestVerdict::REFUSE_ALREADY_ENGAGED);
    CHECK(ClassifyVelocityGuidanceRequest(true, true, false, false, false, true) ==
          VelocityGuidanceRequestVerdict::REFUSE_REQUEST_QUEUED);
    CHECK(ClassifyVelocityGuidanceRequest(true, true, false, false, false, false) ==
          VelocityGuidanceRequestVerdict::QUEUE);
    // A bundle whose configuration does not admit the mode is refused by the config gate, even
    // when every runtime condition would admit it.
    CHECK(ClassifyVelocityGuidanceRequest(true, false, true, true, true, true) ==
          VelocityGuidanceRequestVerdict::REFUSE_NOT_ENABLED);
    CHECK(std::string(VelocityGuidanceRequestVerdictText(
                          VelocityGuidanceRequestVerdict::REFUSE_NOT_CONFIGURED))
              .find("no diffusion bundle") != std::string::npos);
    CHECK(std::string(VelocityGuidanceRequestVerdictText(
                          VelocityGuidanceRequestVerdict::REFUSE_NOT_ENABLED))
              .find("velocity_guidance") != std::string::npos);
    CHECK(std::string(VelocityGuidanceRequestVerdictText(
                          VelocityGuidanceRequestVerdict::REFUSE_OBSERVE_ONLY))
              .find("observe-only") != std::string::npos);
    CHECK(std::string(VelocityGuidanceRequestVerdictText(VelocityGuidanceRequestVerdict::REFUSE_LATCHED))
              .find("latched") != std::string::npos);
    CHECK(std::string(VelocityGuidanceRequestVerdictText(
                          VelocityGuidanceRequestVerdict::REFUSE_ALREADY_ENGAGED))
              .find("already engaged") != std::string::npos);
    CHECK(std::string(VelocityGuidanceRequestVerdictText(
                          VelocityGuidanceRequestVerdict::REFUSE_REQUEST_QUEUED))
              .find("already queued") != std::string::npos);
  }
  {
    // The modal guard.  While armed, w/a/s/d are consumed and mapped, so 's' cannot print status.
    // 'a' is both the left key and the arm prefix, so it opens the arm window too: a+3..a+8 stay
    // reachable while the mode is armed.  0/1/2 (and h) stay NORMAL, so the stop and the
    // JOINT_DEFAULT reset always reach the switch below the guard.
    using x2::d5::VelocityGuidanceDirection;
    VelocityGuidanceDirection direction = VelocityGuidanceDirection::RIGHT;
    CHECK(RouteVelocityGuidanceConsoleKey(false, 'w', &direction) ==
          VelocityGuidanceConsoleRoute::NORMAL);
    CHECK(direction == VelocityGuidanceDirection::RIGHT);
    CHECK(RouteVelocityGuidanceConsoleKey(true, 'w', &direction) ==
          VelocityGuidanceConsoleRoute::SET_DIRECTION);
    CHECK(direction == VelocityGuidanceDirection::FORWARD);
    CHECK(RouteVelocityGuidanceConsoleKey(true, 's', &direction) ==
          VelocityGuidanceConsoleRoute::SET_DIRECTION);
    CHECK(direction == VelocityGuidanceDirection::BACKWARD);
    CHECK(RouteVelocityGuidanceConsoleKey(true, 'a', &direction) ==
          VelocityGuidanceConsoleRoute::ARM_SET_DIRECTION);
    CHECK(direction == VelocityGuidanceDirection::LEFT);
    CHECK(RouteVelocityGuidanceConsoleKey(true, 'd', &direction) ==
          VelocityGuidanceConsoleRoute::SET_DIRECTION);
    CHECK(direction == VelocityGuidanceDirection::RIGHT);
    // The arm-prefix and status spellings are direction keys in this mode, either case; only 'a'
    // also opens the arm window.
    CHECK(RouteVelocityGuidanceConsoleKey(true, 'A', &direction) ==
          VelocityGuidanceConsoleRoute::ARM_SET_DIRECTION);
    CHECK(direction == VelocityGuidanceDirection::LEFT);
    CHECK(RouteVelocityGuidanceConsoleKey(true, 'S', &direction) ==
          VelocityGuidanceConsoleRoute::SET_DIRECTION);
    CHECK(direction == VelocityGuidanceDirection::BACKWARD);
    CHECK(RouteVelocityGuidanceConsoleKey(true, 'W', &direction) ==
          VelocityGuidanceConsoleRoute::SET_DIRECTION);
    CHECK(direction == VelocityGuidanceDirection::FORWARD);
    CHECK(RouteVelocityGuidanceConsoleKey(true, 'D', &direction) ==
          VelocityGuidanceConsoleRoute::SET_DIRECTION);
    CHECK(direction == VelocityGuidanceDirection::RIGHT);
    const char pass_through[] = {'0', '1', '2', 'h', 'H', '?', '\n'};
    for (const char key : pass_through) {
      direction = VelocityGuidanceDirection::LEFT;
      CHECK(RouteVelocityGuidanceConsoleKey(true, key, &direction) ==
            VelocityGuidanceConsoleRoute::NORMAL);
      CHECK(direction == VelocityGuidanceDirection::LEFT);
    }
    CHECK(std::string(VelocityGuidanceDirectionName(VelocityGuidanceDirection::FORWARD)) ==
          "forward");
    CHECK(std::string(VelocityGuidanceDirectionName(VelocityGuidanceDirection::BACKWARD)) ==
          "backward");
    CHECK(std::string(VelocityGuidanceDirectionName(VelocityGuidanceDirection::LEFT)) ==
          "left");
    CHECK(std::string(VelocityGuidanceDirectionName(VelocityGuidanceDirection::RIGHT)) ==
          "right");
  }
}

using x2_test::g_failures;

int main()
{
  // Every section runs in the order the suite always ran them.
  TestX2TorsoKinematics();
  TestMetadataParsing();
  TestVelocityAdapter();
  TestVelocityBallObservation();
  TestPipeline();
  TestSafetyLatch();
  TestHardwareConfig();
  TestNativeProfile();
  TestTrackingAdapter();
  TestVendorTrackingAdapter();
  TestVendorMetadataLoader();
  TestNamedPolicyCatalog();
  TestSimRecoveryConfig();
  TestSimBallReleaseConfig();
  TestTwistCommandConfig();
  TestShadowObservation();
  TestAnchorContractResolver();
  TestImuSourceResolver();
  TestContractDrivenMeasuredAnchor();
  TestAdapterRejectsTorsoImuGravity();
  TestExtractReferenceQuaternion();
  TestComputeMeasuredAnchorOrientation();
  TestUpdateReferenceValidation();
  TestBeginTrackingValidation();
  TestSharedValidatorInValidate();
  TestYawAlignmentQuaternionNormalization();
  TestPelvisBuildObservation();
  TestGuidanceReferenceMenu();
  TestHardwareStateHandoverGate();
  TestVelocityGuidanceConsole();

  if (g_failures == 0) {
    std::printf("hardware logic tests: all passed\n");
    return 0;
  }
  std::printf("hardware logic tests: %d failure(s)\n", g_failures);
  return 1;
}
