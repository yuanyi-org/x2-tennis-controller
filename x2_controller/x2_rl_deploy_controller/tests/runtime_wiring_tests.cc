// Runtime wiring checks for the bounded receive-path diagnostics (plan stage "Runtime
// integration").
//
// The real runtime needs rclcpp, aimdk_msgs and onnxruntime, so it cannot be compiled or run in
// a ROS-free lane.  This target checks the wiring in the host runtime sources, the runtime
// header and CMakeLists.txt instead.  The host runtime is one class defined across one file per
// concern, so every check reads all of those files as one buffer, with hardware_runtime.cc
// first: the checks below search within a single function body, and a body never spans files.
//
//   1. every sensor group the callbacks mark is registered BEFORE the subscriptions and the
//      runtime threads are created,
//   2. the joint group order matches the diagnostics topic order the subscription loop uses,
//   3. each subscription callback takes its diagnostic ticket BEFORE the sensor lock, records
//      the lock wait immediately after it, marks safety, and commits only after that mark,
//   4. callback entry alone never marks safety freshness,
//   5. the 1 Hz line runs before every control-loop `continue`, the sensor latch is captured
//      immediately after `CheckSensors` and before the tilt read of the pelvis IMU stream, and the
//      latch record is formatted and written only after the damping dispatch,
//   6. the capture path stays cheap: it samples both clocks, formats nothing and writes nothing,
//   7. the non-critical stale-set guard compares group names, not the growing ages, and the
//      transition back to an empty set is reported,
//   8. the new sources, the test targets and pthread are wired in CMakeLists.txt,
//   9. the vendor engage path consults the family host through the registry and acts only on the
//      host's ENGAGE verdict,
//  10. the vendor runner and adaptor registration names the vendor family's own runner id, so the
//      registered runner and the manager ownership request cannot carry different ids,
//  11. the D5 row-selection timing starts after the plan-window bundle fill and stops immediately
//      after the one SelectRow call, so `timing_select_us` never reports the bundle copy,
//  12. the a+9 root-velocity path is closed end to end in the sources: the console key installs
//      the lane selection and queues the preparation, the backend dispatches it before the
//      keyframe entry and refuses two selections, the lane installs the engagement before the
//      episode starts, the tuned values travel from the configuration into the runtime config, and
//      the armed direction reaches the owner runtime only from the owner-side control path,
//  13. the tennis engage path consults its family host, builds the ball-readiness fact from the
//      provider's readiness flag only (no age, no stamp, no `Latest()` read), and reaches the
//      manager under its own runner id and `ActivePolicy::TENNIS`, so the evidence never names
//      the standing policy while the tennis policy runs.
//
// This is a wiring check, not a runtime test: passing it does not prove runtime behaviour, and
// the text coupling is intentional (a rename or a reorder must fail loudly here).  Checks 9, 10
// and 13 are source-text gates for the same reason: the engage path needs rclcpp, aimdk_msgs and
// the ONNX Runtime, so they prove the calls are written, not that a controller runs them.
//
// Build: x2_runtime_wiring_tests (see CMakeLists.txt).  Run with the controller source
// directory as argv[1].

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/receive_diagnostics.h"
#include "test_support.h"

using x2_test::g_failures;

namespace
{

constexpr size_t kNpos = std::string::npos;

std::string ReadFile(const std::string &path)
{
  std::ifstream input(path, std::ios::in | std::ios::binary);
  if (!input.good()) {
    std::fprintf(stderr, "FAIL: cannot read %s\n", path.c_str());
    ++g_failures;
    return std::string();
  }
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

/// Body of one function definition: from `signature` to the first closing brace that starts a
/// line.  Every runtime method in hardware_runtime.cc ends that way, and inner blocks are
/// indented, so this is the definition without guessing at the next signature.
std::string FunctionBody(const std::string &text, const std::string &signature)
{
  const size_t start = text.find(signature);
  if (start == kNpos) return std::string();
  const size_t end = text.find("\n}\n", start);
  if (end == kNpos) return std::string();
  return text.substr(start, end - start + 3);
}

/// Whole command call that starts with `key`, by parenthesis matching.
std::string ParenCall(const std::string &text, const std::string &key)
{
  const size_t start = text.find(key);
  if (start == kNpos) return std::string();
  int depth = 0;
  for (size_t i = text.find('(', start); i < text.size(); ++i) {
    if (text[i] == '(') {
      ++depth;
    } else if (text[i] == ')') {
      --depth;
      if (depth == 0) return text.substr(start, i - start + 1);
    }
  }
  return std::string();
}

/// Whole `add_executable(<target> ...)` call.
std::string TargetBlock(const std::string &cmake, const std::string &target)
{
  // The package declares each test target once, through the x2_add_test() helper.  Production
  // targets keep a plain add_executable().  Accept both spellings so the check asserts the
  // target's sources, not the helper's name.
  std::string block = ParenCall(cmake, "add_executable(" + target);
  if (block.empty()) block = ParenCall(cmake, "x2_add_test(" + target);
  return block;
}

/// The host runtime translation units, in a fixed order.  hardware_runtime.cc comes first because
/// it holds ConstructRuntime() and ControlLoop(), whose bodies the order checks read; a body never
/// spans two files, so the order of the rest cannot change a result.  A new concern file must be
/// added here, and a missing file is a failure rather than a silent skip.
/// The host runtime translation units, read from the CMake source group.  The group is the single
/// owner of the list: a new concern file reaches this test automatically, and a concern file that
/// is removed from the group stops being read.  A missing or empty group is a failure, not a pass.
std::vector<std::string> HostRuntimeSources(const std::string &cmake)
{
  const std::string block = ParenCall(cmake, "set(X2_HOST_RUNTIME_SOURCES");
  std::vector<std::string> files;
  size_t pos = block.find("src/");
  while (pos != kNpos) {
    size_t end = block.find_first_of(" \t\r\n)", pos);
    if (end == kNpos) end = block.size();
    const std::string token = block.substr(pos, end - pos);
    if (token.size() > 3 && token.compare(token.size() - 3, 3, ".cc") == 0) files.push_back(token);
    pos = block.find("src/", end);
  }
  return files;
}

std::string ReadHostRuntime(const std::string &dir, const std::string &cmake)
{
  std::string joined;
  const std::vector<std::string> files = HostRuntimeSources(cmake);
  if (files.empty()) {
    std::fprintf(stderr, "FAIL: CMakeLists.txt declares no host runtime sources\n");
    ++g_failures;
    return joined;
  }
  for (const std::string &relative : files) {
    const std::string text = ReadFile(dir + "/" + relative);
    if (text.empty()) {
      std::fprintf(stderr, "FAIL: host runtime source is missing or empty: %s\n", relative.c_str());
      ++g_failures;
      continue;
    }
    joined += text;
    if (joined.back() != '\n') joined += '\n';
    joined += '\n';
  }
  return joined;
}

/// The source with line comments and blank lines removed, so an adjacency check does not
/// depend on where a comment or an empty line sits between two statements.
std::string StripLineComments(const std::string &text)
{
  std::string out;
  size_t      pos = 0;
  while (pos < text.size()) {
    const size_t      end  = text.find('\n', pos);
    const std::string line = text.substr(pos, end == kNpos ? kNpos : end - pos);
    const size_t      comment = line.find("//");
    std::string       code = comment == kNpos ? line : line.substr(0, comment);
    while (!code.empty() && (code.back() == ' ' || code.back() == '\r')) code.pop_back();
    if (!code.empty()) {
      out += code;
      out += '\n';
    }
    pos = end == kNpos ? text.size() : end + 1;
  }
  return out;
}

/// The two needles must both exist and `first` must come before `second`.
void CheckOrder(const std::string &text, const std::string &first, const std::string &second,
                const char *what)
{
  const size_t a = text.find(first);
  const size_t b = text.find(second);
  if (a == kNpos || b == kNpos || a >= b) {
    std::fprintf(stderr, "FAIL: %s ('%s' must precede '%s')\n", what, first.c_str(), second.c_str());
    ++g_failures;
  }
}

void CheckContains(const std::string &text, const std::string &needle, const char *what)
{
  if (text.find(needle) == kNpos) {
    std::fprintf(stderr, "FAIL: %s (missing '%s')\n", what, needle.c_str());
    ++g_failures;
  }
}

/// The needle must NOT exist: used for a call that a thread-safety rule forbids.
void CheckAbsent(const std::string &text, const std::string &needle, const char *what)
{
  if (text.find(needle) != kNpos) {
    std::fprintf(stderr, "FAIL: %s (unexpected '%s')\n", what, needle.c_str());
    ++g_failures;
  }
}

/// Count non-overlapping occurrences of `needle`.
int CountOccurrences(const std::string &text, const std::string &needle)
{
  int count = 0;
  for (size_t pos = text.find(needle); pos != kNpos; pos = text.find(needle, pos + needle.size())) {
    ++count;
  }
  return count;
}

// ---------------------------------------------------------------------------------------
// a+9 root-velocity guidance: the production chain, source-text only.
//
// The controller cannot be built or run in a ROS-free lane, and the D5 lane cannot start without
// the external closure, so the calls are proven here the same way checks 9 and 10 prove the
// vendor engage path: the text says the call is written, not that a robot executes it.  The owner
// half of the chain (installed before the episode, first request carries the configured tuning) is
// proven behaviourally by x2_diffusion_runtime_tests.
// ---------------------------------------------------------------------------------------
void CheckVelocityGuidanceWiring(const std::string &dir)
{
  const std::string host = ReadFile(dir + "/src/hardware_diffusion_host.cc");
  const std::string console = ReadFile(dir + "/src/hardware_console.cc");
  const std::string lane = ReadFile(dir + "/src/diffusion_controller_lane.cc");
  const std::string reference = ReadFile(dir + "/src/diffusion_controller_lane_reference.cc");
  const std::string backend = ReadFile(dir + "/src/diffusion_lane_backend.cc");
  const std::string adoption = ReadFile(dir + "/src/hardware_adoption.cc");
  if (host.empty() || console.empty() || lane.empty() || reference.empty() || backend.empty() ||
      adoption.empty()) {
    std::fprintf(stderr, "FAIL: a D5 lane or host source is missing or empty\n");
    ++g_failures;
    return;
  }

  // The console key arms nothing on its own: it installs the lane selection and queues the one
  // lifecycle request the owner thread services, exactly like the a+8 commit.
  const std::string request = StripLineComments(
      FunctionBody(host, "void HardwareRuntime::RequestVelocityGuidance()"));
  CHECK(!request.empty());
  CheckOrder(request, "ConfigureVelocityGuidance(", "PREPARE_BOOTSTRAP",
             "a+9 must install the lane selection before it queues the preparation");
  CheckContains(request, "CloseVelocityGuidanceConsole(",
                "a refused a+9 installation clears the console arm");
  CheckContains(request, "zero_fill_history",
                "a+9 refuses a launch whose history is not the zero-filled start");

  // Every other path that ends the engagement drops the selection.
  const std::string unguided = StripLineComments(
      FunctionBody(host, "void HardwareRuntime::RequestDiffusionBootstrap()"));
  CheckContains(unguided, "ClearVelocitySelection(", "a+7 drops a leftover velocity selection");
  const std::string invalidate = StripLineComments(
      FunctionBody(host, "void HardwareRuntime::InvalidateDiffusionCommands()"));
  CheckContains(invalidate, "CloseVelocityGuidanceConsole(",
                "a stop or switch closes the a+9 console");

  // The owner-side control path is the only writer of the owner runtime's direction.
  const std::string service = StripLineComments(
      FunctionBody(host, "void HardwareRuntime::ServiceDiffusionStartupRequest()"));
  CheckContains(service, "ForwardVelocityGuidanceDirection();",
                "the owner-side control path forwards the armed direction");
  const std::string forward = StripLineComments(
      FunctionBody(host, "void HardwareRuntime::ForwardVelocityGuidanceDirection()"));
  CheckContains(forward, "SetVelocityGuidanceDirection(",
                "the owner-side path hands the direction to the lane");
  CheckContains(forward, "diffusion_lane_->SetVelocityGuidanceDirection(",
                "the owner-side path calls the lane entry");
  CheckContains(forward, "velocity_guidance_direction_.load(",
                "the forwarded value is the console's own atomic");
  // The manifest writer also runs on the console thread, so it formats the owner thread's cached
  // evidence instead of calling into the owner runtime.
  const std::string manifest = StripLineComments(
      FunctionBody(host, "void HardwareRuntime::PublishVelocityGuidanceManifest()"));
  CHECK(!manifest.empty());
  CheckContains(manifest, "velocity_guidance_evidence_;",
                "the manifest formats the owner thread's cached evidence");
  CheckAbsent(manifest, "velocity_guidance_evidence()",
              "the manifest never reads the owner runtime");
  CheckContains(FunctionBody(console, "void HardwareRuntime::HandleKey(char key)"),
                "VelocityGuidanceConsoleRoute::ARM_SET_DIRECTION",
                "'a' opens the arm window as well as setting the left goal");

  // The lane installs the engagement BEFORE the episode starts, so the first planner request of
  // the episode is a velocity request.
  const std::string bootstrap = StripLineComments(FunctionBody(
      reference, "bool DiffusionControllerLane::BeginVelocityBootstrap("));
  CHECK(!bootstrap.empty());
  CheckOrder(bootstrap, "owner.BeginVelocityGuidance(", "BeginBootstrapEpisode(",
             "the velocity engagement must be installed before the episode starts");

  // One episode mode, chosen velocity first; two selections are refused, never preferred.
  const std::string dispatch = StripLineComments(FunctionBody(backend, "bool BeginEpisodeBootstrap("));
  CHECK(!dispatch.empty());
  CheckContains(dispatch, "both a keyframe and a root-velocity selection",
                "the backend refuses two selections");
  CheckOrder(dispatch, "lane.BeginVelocityBootstrap(", "lane.BeginGuidedBootstrap(",
             "the velocity entry is dispatched before the keyframe entry");
  CheckOrder(dispatch, "lane.BeginGuidedBootstrap(", "lane.BeginBootstrap(",
             "the unguided entry is the last fallback");

  // The configured tuning reaches the runtime config the samplers read.
  const std::string start = StripLineComments(FunctionBody(lane, "bool DiffusionControllerLane::Start("));
  CHECK(!start.empty());
  for (const char *field : {"velocity_guidance_speed_mps", "velocity_guidance_strength",
                            "velocity_guidance_first_row", "velocity_guidance_last_row",
                            "velocity_guidance_gradient_clip_norm"}) {
    CheckContains(start, std::string("runtime_config.") + field + " = config_." + field,
                  "the lane copies the configured velocity tuning into the runtime config");
  }

  // Both measured-state branches of the adoption fill the same five lane fields.
  const std::string fill = StripLineComments(FunctionBody(adoption, "void ApplyVelocityGuidanceLaneConfig("));
  CHECK(!fill.empty());
  for (const char *field : {"speed_mps", "strength", "gradient_clip_norm", "first_row", "last_row"}) {
    CheckContains(fill, std::string("cfg.velocity_guidance.") + field,
                  "the adoption copies every configured velocity field");
  }
  CHECK(CountOccurrences(adoption, "ApplyVelocityGuidanceLaneConfig(cfg_, &lane_config);") == 2);
}

}  // namespace

int main(int argc, char **argv)
{
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <x2_rl_deploy_controller source dir>\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  const std::string header = ReadFile(dir + "/include/x2_rl_deploy_controller/hardware_runtime.h");
  const std::string cmake = ReadFile(dir + "/CMakeLists.txt");
  const std::string runtime = ReadHostRuntime(dir, cmake);
  if (g_failures != 0) return 1;

  // -------------------------------------------------- pre-thread sensor registration --------
  const std::string construct = FunctionBody(runtime, "void HardwareRuntime::ConstructRuntime()");
  CHECK(!construct.empty());
  CheckOrder(construct, "safety_.SetThresholds(thresholds);", "safety_.RegisterSensors(",
             "registration must follow SetThresholds");
  CheckOrder(construct, "safety_.RegisterSensors(sensor_groups);", "CreateSubscriptions(latest_sensor_qos);",
             "registration must precede the sensor subscriptions");
  CheckOrder(construct, "safety_.RegisterSensors(sensor_groups);",
             "std::thread(&HardwareRuntime::ControlLoop", "registration must precede the control thread");
  CheckOrder(construct, "safety_.RegisterSensors(sensor_groups);",
             "std::thread(&HardwareRuntime::InferenceLoop", "registration must precede the inference thread");
  CheckOrder(construct, "safety_.RegisterSensors(sensor_groups);",
             "std::thread(&HardwareRuntime::KeyboardLoop", "registration must precede the keyboard thread");
  CheckContains(construct, "std::vector<std::string> sensor_groups = group_order_;",
                "the fixed joint group list is registered");
  CheckContains(construct, "sensor_groups.emplace_back(\"torso_imu\");", "the pelvis IMU group is registered");
  CheckContains(construct, "sensor_groups.emplace_back(\"chest_imu\");", "the chest IMU group is registered");
  CheckOrder(construct, "sensor_groups.emplace_back(\"torso_imu\");",
             "safety_.RegisterSensors(sensor_groups);", "the IMU groups must be in the registered list");

  // Registration is the only pre-registration call: the callbacks must not be the only source
  // of an armed group.
  CHECK(CountOccurrences(runtime, "safety_.RegisterSensors(") == 1);

  // Every literal group the callbacks mark must be one of the two registered IMU groups.  A
  // joint group is marked through the `group` argument, which comes from group_order_.
  CheckContains(runtime, "group_order_ = {\"arm\", \"head\", \"leg\", \"waist\"};",
                "the joint group list is the fixed four-group list");
  for (size_t pos = runtime.find("safety_.MarkSensor(\""); pos != kNpos;
       pos = runtime.find("safety_.MarkSensor(\"", pos + 1)) {
    const size_t start = runtime.find('"', pos);
    const size_t end = runtime.find('"', start + 1);
    const std::string name = runtime.substr(start + 1, end - start - 1);
    if (name != "torso_imu" && name != "chest_imu") {
      std::fprintf(stderr, "FAIL: MarkSensor group '%s' is not a registered literal group\n", name.c_str());
      ++g_failures;
    }
  }

  // -------------------------------------------------- topic order ---------------------------
  // The subscription loop derives each joint group's diagnostic topic from its index in
  // group_order_, so the helper's joint-topic order must be exactly that order.
  {
    const std::string subscriptions = FunctionBody(runtime, "void HardwareRuntime::CreateSubscriptions(");
    CHECK(!subscriptions.empty());
    CheckOrder(subscriptions, "static_cast<ReceiveTopic>(g)",
               "JointStateCallback(group, diag_topic, msg);", "the subscription must pass its diagnostic topic");
    const char *kJointGroupOrder[] = {"arm", "head", "leg", "waist"};
    for (size_t i = 0; i < 4; ++i) {
      const std::string expected = kJointGroupOrder[i];
      CHECK(std::string(x2_rl_deploy_controller::ReceiveTopicName(
                static_cast<x2_rl_deploy_controller::ReceiveTopic>(i))) == expected);
    }
    CHECK(x2_rl_deploy_controller::kReceiveTopicCount >= 4);
  }

  // -------------------------------------------------- callback wiring -----------------------
  // No translation unit may name a single sensor mutex any more: one lock per stream.
  {
    const std::string body = FunctionBody(runtime, "void HardwareRuntime::JointStateCallback(");
    CHECK(!body.empty());
    CheckOrder(body, "OnCallbackEntry(", "sensor_stream_mutex_[stream]",
               "joint entry before its own stream lock");
    CheckOrder(body, "sensor_stream_mutex_[stream]", "OnLockAcquired(", "joint lock wait after the stream lock");
    CheckOrder(body, "OnCallbackEntry(", "safety_.MarkSensor(", "entry alone must not mark safety");
    CheckOrder(body, "safety_.MarkSensor(", "OnUpdateCommitted(",
               "the joint commit must follow the watchdog mark");
    CheckContains(body, "receive_diag_.OnCallbackEntry(topic", "the joint callback uses its passed topic");
  }
  {
    const std::string body = FunctionBody(runtime, "void HardwareRuntime::TorsoImuCallback(");
    CHECK(!body.empty());
    CheckContains(body, "ReceiveTopic::kTorsoImu", "the pelvis IMU topic is kTorsoImu");
    CheckOrder(body, "OnCallbackEntry(", "sensor_stream_mutex_[kTorsoImuStream]",
               "pelvis IMU entry before its own stream lock");
    CheckOrder(body, "sensor_stream_mutex_[kTorsoImuStream]", "OnLockAcquired(",
               "pelvis IMU lock wait after the stream lock");
    CheckOrder(body, "safety_.MarkSensor(\"torso_imu\"", "OnUpdateCommitted(",
               "the pelvis IMU commit must follow the watchdog mark");
  }
  {
    const std::string body = FunctionBody(runtime, "void HardwareRuntime::ChestImuCallback(");
    CHECK(!body.empty());
    CheckContains(body, "ReceiveTopic::kChestImu", "the chest IMU topic is kChestImu");
    CheckOrder(body, "OnCallbackEntry(", "sensor_stream_mutex_[kChestImuStream]",
               "chest IMU entry before its own stream lock");
    CheckOrder(body, "sensor_stream_mutex_[kChestImuStream]", "OnLockAcquired(", "chest IMU lock wait after the stream lock");
    // Requirement-scoped: the watchdog mark stays conditional, the evidence does not.
    CheckContains(body, "if (requires_torso_imu_) safety_.MarkSensor(\"chest_imu\"",
                  "the chest IMU watchdog mark stays requirement-scoped");
    CheckOrder(body, "requires_torso_imu_", "OnUpdateCommitted(",
               "the chest IMU commit is recorded whether or not the topic is required");
  }
  {
    const std::string body = FunctionBody(runtime, "void HardwareRuntime::JoyCallback(");
    CHECK(!body.empty());
    CheckContains(body, "ReceiveTopic::kJoy", "the joy topic is kJoy");
    CheckOrder(body, "OnCallbackEntry(", "safety_.MarkJoy(", "joy entry alone must not mark safety");
    CheckOrder(body, "safety_.MarkJoy(", "OnUpdateCommitted(", "the joy commit must follow the watchdog mark");
  }

  // -------------------------------------------------- control loop --------------------------
  {
    const std::string control = FunctionBody(runtime, "void HardwareRuntime::ControlLoop()");
    CHECK(!control.empty());

    // The bounded 1 Hz line: rate-limited, and before every `continue` in the loop.
    CheckOrder(control, "now_us - last_receive_diag_us_ >= kReceiveDiagPeriodUs",
               "EmitReceiveDiagnostics(CaptureReceiveDiagnostics(), /*at_latch=*/false);",
               "the 1 Hz line must be rate-limited");
    CheckOrder(control, "EmitReceiveDiagnostics(CaptureReceiveDiagnostics(), /*at_latch=*/false);",
               "continue;", "the 1 Hz line must precede the first continue");
    CheckOrder(control, "EmitReceiveDiagnostics(CaptureReceiveDiagnostics(), /*at_latch=*/false);",
               "safety_.CheckLoopGap(", "the 1 Hz line must precede the loop-gap latch");

    // Capture and emission are separate calls: three capture points (the 1 Hz line, the
    // top-of-loop fallback and the sensor latch) and three emission points.
    CHECK(CountOccurrences(control, "CaptureReceiveDiagnostics()") == 3);
    CHECK(CountOccurrences(control, "EmitReceiveDiagnostics(") == 3);
    CHECK(CountOccurrences(control, "/*at_latch=*/true") == 2);
    CHECK(CountOccurrences(control, "/*at_latch=*/false") == 1);

    // Top-of-loop fallback capture for a latch raised outside this loop, one shot.
    CheckContains(control, "if (safety_.latched() && !receive_diag_latch_logged_)",
                  "one latch record, guarded by a one-shot flag");
    CheckOrder(control, "if (safety_.latched() && !receive_diag_latch_logged_)", "safety_.CheckLoopGap(",
               "the fallback capture must sit at the top of the loop");

    // The sensor latch is captured in the same iteration, after CheckSensors and BEFORE the tilt
    // read copies the pelvis IMU stream.  That ordering keeps the record at the latch instant.
    CheckContains(control, "const bool latched_before_sensors = safety_.latched();",
                  "the sensor latch is detected as a transition");
    CheckContains(control,
                  "if (!latched_before_sensors && safety_.latched() && !receive_diag_latch_logged_)",
                  "the sensor-latch capture requires a new latch");
    {
      const size_t sensors = control.find("safety_.CheckSensors(");
      const size_t capture = sensors == kNpos ? kNpos : control.find("CaptureReceiveDiagnostics()", sensors);
      const size_t tilt    = control.find("CopyTorsoImu()");
      if (sensors == kNpos || capture == kNpos || tilt == kNpos || !(sensors < capture && capture < tilt)) {
        std::fprintf(stderr,
                     "FAIL: the sensor-latch capture must sit between CheckSensors and the tilt read\n");
        ++g_failures;
      }
      // Immediately after, not merely somewhere before the tilt read.
      CheckContains(StripLineComments(control),
                    "safety_.CheckSensors(now_ms, commanding);\n    if (!latched_before_sensors && "
                    "safety_.latched() && !receive_diag_latch_logged_) {",
                    "the sensor-latch capture must follow CheckSensors directly");
    }

    // Every latching watchdog runs only in a mode that commands something.  The predicate lives
    // in the header so its four modes are named once; the control loop passes it, it never
    // recomputes a mode list of its own.
    CheckContains(StripLineComments(control), "const bool commanding = CommandingMode(mode_.load());",
                  "the watchdog mode gate exists");
    CheckContains(StripLineComments(control),
                  "safety_.CheckLoopGap(now_ms, CommandingMode(mode_.load()))",
                  "the loop-gap watchdog consumes the gate");
    CheckContains(StripLineComments(control), "safety_.CheckSensors(now_ms, commanding)",
                  "the sensor watchdog consumes the gate");
    CheckContains(StripLineComments(control),
                  "safety_.CheckJoy(now_ms, control_input_ == \"ps5\" && commanding)",
                  "the joy watchdog consumes the gate");
    CheckContains(StripLineComments(header), "static constexpr bool CommandingMode(Mode mode)",
                  "the gate is defined once, in the header");
    CheckContains(StripLineComments(header), "mode == Mode::JOINT_DEFAULT_TRANSITION",
                  "the gate includes the joint-default transition");
    CheckContains(StripLineComments(header), "mode == Mode::RL_ACTIVE",
                  "the gate includes RL_ACTIVE");

    // No diagnostic formatting or file write may precede the first damping dispatch of the
    // latch: the deferred write is the statement directly after PublishDamping().
    {
      const std::string stripped = StripLineComments(control);
      CHECK(CountOccurrences(stripped, "PublishDamping();\n      if (latch_snapshot_pending) EmitReceiveDiagnostics(latch_snapshot,") == 2);
      // The latch-block write is the last one and it follows the stop commands.  (The first
      // occurrence is the loop-gap branch, which runs before the stop block.)
      const size_t stop       = stripped.find("InvalidateDiffusionCommands();");
      const size_t last_write = stripped.rfind("EmitReceiveDiagnostics(latch_snapshot");
      if (stop == kNpos || last_write == kNpos || !(stop < last_write)) {
        std::fprintf(stderr,
                     "FAIL: the latch record must follow the stop commands and the damping dispatch\n");
        ++g_failures;
      }
    }
  }
  {
    const std::string body = FunctionBody(runtime, "HardwareRuntime::CaptureReceiveDiagnostics()");
    CHECK(!body.empty());
    CheckContains(body, "NowUs()", "the capture samples the receive clock");
    CheckContains(body, "this->now().nanoseconds()", "the capture samples the header clock");
    CheckContains(body, "receive_diag_.Capture(", "the capture copies the fixed topic array");
    // The capture path is cheap by contract: it formats nothing and writes nothing.
    CHECK(body.find("Event(") == kNpos);
    CHECK(body.find("RCLCPP") == kNpos);
    CHECK(body.find("std::to_string") == kNpos);
    CHECK(body.find("EmitReceiveDiagnostics") == kNpos);
  }
  {
    const std::string body = FunctionBody(runtime, "void HardwareRuntime::EmitReceiveDiagnostics(");
    CHECK(!body.empty());
    CheckContains(body, "evidence_.Event(\"receive_diagnostics\"", "the latch record is written to evidence");
    CheckContains(body, "NowUs() - snapshot.now_mono_us", "the emission lag is measured on the receive clock");
    // The serialized field list: the sampled clocks, the emission lag, and every per-topic value
    // the triage depends on.
    for (const char *token : {"now_us=", "src_us=", "emit_lag_us=", "cb=", "done=", "in_flight=",
                              "entry_us=", "entry_at=", "done_at=", "recv_us=", "gap_us=", "lock_us=",
                              "dur_us=", "sdelta_us=", "stamp=", "age_us="}) {
      CheckContains(body, token, "the diagnostics line serializes every field");
    }
    // The emitter formats a snapshot; it must not take a fresh sample of its own.
    CHECK(body.find("receive_diag_.Capture(") == kNpos);
  }

  // -------------------------------------------------- non-critical stale-set event ----------
  {
    const std::string control = FunctionBody(runtime, "void HardwareRuntime::ControlLoop()");
    CHECK(!control.empty());
    CheckContains(header, "std::vector<std::string> last_stale_noncritical_groups_;",
                  "the stale-set guard stores names, not ages");
    CheckContains(control, "stale_names != last_stale_noncritical_groups_",
                  "the stale-set guard compares names only");
    // The retired age comparison must be gone: it wrote one event per control cycle.
    CHECK(control.find("stale_noncritical != last_stale_noncritical_groups_") == kNpos);
    CheckContains(control, "evidence_.Event(\"sensor_stale_report\", stale_detail",
                  "the transition event keeps the measured ages");
    CheckContains(control, "evidence_.Event(\"sensor_stale_clear\"",
                  "the recovery to an empty stale set is reported");
  }

  // -------------------------------------------------- runtime header ------------------------
  CheckContains(header, "#include \"x2_rl_deploy_controller/receive_diagnostics.h\"",
                "the runtime header includes the diagnostics helper");
  CheckContains(header, "x2_rl_deploy_controller::ReceiveDiagnostics receive_diag_;",
                "the runtime owns one diagnostics helper");
  CheckContains(header, "x2_rl_deploy_controller::ReceiveSnapshot CaptureReceiveDiagnostics();",
                "the runtime declares the cheap capture");
  CheckContains(header,
                "void EmitReceiveDiagnostics(const x2_rl_deploy_controller::ReceiveSnapshot &snapshot, bool at_latch);",
                "the runtime declares the separate emitter");

  // -------------------------------------------------- policy-family engage path -------------
  // Plan R7: the vendor engage path must ask the family host, and must act only on the host's
  // verdict.  The two calls are FindPolicyFamilyHost(PolicyFamilyId::VENDOR_TRACKING) (the
  // registry lookup) and family->RequestEngage(facts) (the host decision), in that order; the
  // evidence event is the host's identity, not a literal.  Removing either call or bypassing the
  // verdict gate fails here.
  {
    const std::string body = FunctionBody(runtime, "void HardwareRuntime::RequestVendorTrackingPolicy()");
    CHECK(!body.empty());
    CheckContains(body, "FindPolicyFamilyHost(PolicyFamilyId::VENDOR_TRACKING)",
                  "the vendor engage path looks the family host up in the registry");
    CheckContains(body, "family->RequestEngage(facts)",
                  "the vendor engage path asks the family host to decide the engagement");
    CheckOrder(body, "FindPolicyFamilyHost(PolicyFamilyId::VENDOR_TRACKING)", "family->RequestEngage(facts)",
               "the registry lookup must precede the host decision");
    CheckContains(body, "if (verdict.action != PolicyFamilyEngageAction::ENGAGE)",
                  "the vendor engage path acts only on an ENGAGE verdict");
    CheckOrder(body, "family->RequestEngage(facts)", "if (verdict.action != PolicyFamilyEngageAction::ENGAGE)",
               "the verdict gate must read the host's own answer");
    CheckContains(body, "evidence_.Event(\"request\", identity.request_event);",
                  "the vendor engage path writes the host's evidence event, not a literal");
  }

  // -------------------------------------------------- tracking engage path ---------------
  // Plan R7: the tracking engage path must ask the family host, keep its effects in the order it
  // always ran, and take the manager runner id and the evidence event from the host's identity.
  // The mid-RL switch and its recovery arm stay here because they are effects; the refusals that
  // precede them are the family's.  Removing the registry lookup or the verdict gate fails here.
  {
    const std::string body = FunctionBody(runtime, "void HardwareRuntime::RequestTrackingPolicy(bool with_recovery)");
    CHECK(!body.empty());
    CheckContains(body, "FindPolicyFamilyHost(PolicyFamilyId::TRACKING)",
                  "the tracking engage path looks the family host up in the registry");
    CheckContains(body, "family->RequestEngage(facts)",
                  "the tracking engage path asks the family host to decide the engagement");
    CheckOrder(body, "FindPolicyFamilyHost(PolicyFamilyId::TRACKING)", "family->RequestEngage(facts)",
               "the registry lookup must precede the host decision");
    CheckContains(body, "if (verdict.action != PolicyFamilyEngageAction::ENGAGE)",
                  "the tracking engage path acts only on an ENGAGE verdict");
    CheckOrder(body, "family->RequestEngage(facts)", "if (verdict.action != PolicyFamilyEngageAction::ENGAGE)",
               "the verdict gate must read the host's own answer");
    CheckContains(body, "RequestManagerOwnership(identity.manager_runner_id",
                  "the tracking ownership request names the host's runner id, not a literal");
    CheckContains(body, "evidence_.Event(\"request\", identity.request_event);",
                  "the tracking engage path writes the host's evidence event, not a literal");
    // The refused-ladder literals are gone: one refusal cannot survive here and be printed twice
    // or in the wrong order.
    CHECK(body.find("tracking policy not configured") == kNpos);
    CHECK(body.find("observe-only cannot enter command-producing states") == kNpos);
    CHECK(body.find("policy switch ignored during RL_BLEND") == kNpos);
    CHECK(body.find("tracking policy requested before JOINT_DEFAULT completed") == kNpos);
    CHECK(body.find("leave vendor tracking by restarting from JOINT_DEFAULT") == kNpos);
    CHECK(body.find("a+4 is the PPO tracking policy") == kNpos);
  }

  // -------------------------------------------------- tennis engage path ---------------
  // The tennis family runs the velocity runner under its own manager id, so its engage path must
  // ask the tennis host, build the host's ball-readiness fact from the provider's own readiness
  // flag (never from an age or a stamp), and act only on an ENGAGE verdict.  The effects name the
  // host's identity and ActivePolicy::TENNIS, so an evidence record written while the tennis policy
  // runs can never say "standing".
  {
    const std::string body = FunctionBody(runtime, "void HardwareRuntime::RequestTennisPolicy()");
    CHECK(!body.empty());
    CheckContains(body, "FindPolicyFamilyHost(PolicyFamilyId::TENNIS)",
                  "the tennis engage path looks the family host up in the registry");
    CheckContains(body, "family->RequestEngage(facts)",
                  "the tennis engage path asks the family host to decide the engagement");
    CheckOrder(body, "FindPolicyFamilyHost(PolicyFamilyId::TENNIS)", "family->RequestEngage(facts)",
               "the registry lookup must precede the host decision");
    CheckContains(body, "if (verdict.action != PolicyFamilyEngageAction::ENGAGE)",
                  "the tennis engage path acts only on an ENGAGE verdict");
    CheckOrder(body, "family->RequestEngage(facts)", "if (verdict.action != PolicyFamilyEngageAction::ENGAGE)",
               "the verdict gate must read the host's own answer");
    CheckContains(body, "facts.ball_observation_ready = ball_provider_ != nullptr && ball_provider_->HasValue();",
                  "the ball gate reads the provider's readiness flag");
    // The operator decision is locked: readiness is "one estimate accepted", so the fact must not
    // acquire an age, stamp or timeout test against a local clock.
    CHECK(body.find("capture_stamp") == kNpos);
    CHECK(body.find("arrival_us") == kNpos);
    CHECK(body.find("Latest(") == kNpos);
    CheckContains(body, "facts.configured = VelocityObservationDeclaresBallTerm(metadata_);",
                  "the tennis family is configured exactly when the loaded export ends with a ball term");
    CheckContains(body, "RequestManagerOwnership(identity.manager_runner_id, ActivePolicy::TENNIS",
                  "the tennis ownership request names the host's runner id and its own policy value");
    CheckContains(body, "evidence_.Event(\"request\", identity.request_event);",
                  "the tennis engage path writes the host's evidence event, not a literal");
    CHECK(body.find("\"standing_policy\"") == kNpos);
    // The dispatch must have a tennis arm: without it a+t lands in the default "no engage entry
    // point" arm and the family's key does nothing.
    const std::string dispatch = FunctionBody(runtime, "void HardwareRuntime::RequestFamilyEngage(PolicyFamilyId family)");
    CHECK(!dispatch.empty());
    CheckContains(dispatch, "case PolicyFamilyId::TENNIS:",
                  "the family dispatch routes the tennis key to its engage path");
    CheckOrder(dispatch, "case PolicyFamilyId::TENNIS:", "RequestTennisPolicy();",
               "the tennis case must call the tennis engage path");
  }

  // -------------------------------------------------- standing engage path ---------------
  // Plan R7: the standing family claims the velocity hold only.  Its engage path must ask the
  // host, keep the mid-RL switch here as an effect, and take the runner id and the evidence event
  // from the host's identity.  The JOINT_DEFAULT hold keeps its own path: RequestJointDefault must
  // not mention the family host at all, and it must keep naming kJointDefault itself.
  {
    const std::string body = FunctionBody(runtime, "void HardwareRuntime::RequestStandingPolicy()");
    CHECK(!body.empty());
    CheckContains(body, "FindPolicyFamilyHost(PolicyFamilyId::STANDING)",
                  "the standing engage path looks the family host up in the registry");
    CheckContains(body, "family->RequestEngage(facts)",
                  "the standing engage path asks the family host to decide the engagement");
    CheckOrder(body, "FindPolicyFamilyHost(PolicyFamilyId::STANDING)", "family->RequestEngage(facts)",
               "the registry lookup must precede the host decision");
    CheckContains(body, "if (verdict.action != PolicyFamilyEngageAction::ENGAGE)",
                  "the standing engage path acts only on an ENGAGE verdict");
    CheckContains(body, "RequestManagerOwnership(identity.manager_runner_id",
                  "the standing ownership request names the host's runner id, not a literal");
    CheckContains(body, "evidence_.Event(\"request\", identity.request_event);",
                  "the standing engage path writes the host's evidence event, not a literal");
    CHECK(body.find("observe-only cannot enter command-producing states") == kNpos);
    CHECK(body.find("standing policy already active - ignoring") == kNpos);
    CHECK(body.find("leave vendor tracking by restarting from JOINT_DEFAULT") == kNpos);
    CHECK(body.find("policy switch ignored during RL_BLEND") == kNpos);
    CHECK(body.find("standing policy requested before JOINT_DEFAULT completed") == kNpos);
    // The hold keeps its own path: the family host must not appear there, and the hold must keep
    // requesting its own manager runner.
    const std::string hold = FunctionBody(runtime, "void HardwareRuntime::RequestJointDefault()");
    CHECK(!hold.empty());
    CHECK(hold.find("PolicyFamilyHost") == kNpos);
    CHECK(hold.find("PolicyFamilyId::STANDING") == kNpos);
    CheckContains(hold, "RequestManagerOwnership(policy_family_owner::kJointDefault, ActivePolicy::STANDING",
                  "the halting trajectory keeps its own manager runner");
  }

  // The family keys are claimed by the families, not by inline console arms.  The host loop must
  // run before the remaining mode/menu keys so a registered family's byte reaches its own file,
  // and the old 'a'+3 and 'a'+4 arms must be gone: a surviving arm would dispatch the byte twice.
  {
    const std::string body = FunctionBody(runtime, "void HardwareRuntime::HandleKey(char key)");
    CHECK(!body.empty());
    CHECK(body.find("if (key == '3')") == kNpos);
    CHECK(body.find("if (key == '4')") == kNpos);
    CheckOrder(body, "for (const PolicyFamilyHost *family : RegisteredPolicyFamilyHosts())", "if (key == '6')",
               "the family keys are offered before the remaining arm keys");
  }

  // -------------------------------------------------- row-selection timing window ------------
  // The D5 owner reports `timing_select_us` as the row-search cost.  Plan R5c moved the
  // plan-window bundle fill into the same statement window, so the field also reported the
  // 21-field member copy.  The clock is now read between the fill and the one SelectRow call.
  // This is a source-text gate: the fill and the row math are microseconds of the same tick, so
  // no bounded test can separate them by measurement.  The D5 runtime suites prove the selection
  // itself still works; this gate proves what the clock covers.
  {
    const std::string d5 = ReadFile(dir + "/src/diffusion_runtime.cc");
    CHECK(!d5.empty());
    if (!d5.empty()) {
      CHECK(CountOccurrences(d5, "FillPlanWindowState(&window);") == 1);
      CHECK(CountOccurrences(d5, "row = SelectRow(window, current_state, control_tick, &trace);") == 1);
      CheckOrder(d5, "FillPlanWindowState(&window);",
                 "const auto select_begin = std::chrono::steady_clock::now();",
                 "the plan-window bundle fill must run before the selection clock starts");
      CheckOrder(d5, "const auto select_begin = std::chrono::steady_clock::now();",
                 "row = SelectRow(window, current_state, control_tick, &trace);",
                 "the selection clock must be read before the row search it times");
      CheckOrder(d5, "row = SelectRow(window, current_state, control_tick, &trace);",
                 "timing_select_us = D5ElapsedUs(select_begin);",
                 "the selection clock must stop immediately after the row search");
      // The combined call that used to hold both is gone: with it the clock wrapped the fill.
      CHECK(d5.find("SelectRowForTick") == kNpos);
      // The fill itself must read no clock: it is flat (no nested braces), so its body ends at the
      // first two-space closing brace after the signature.
      const size_t fill_start = d5.find("void FillPlanWindowState(PlanWindowState* state)");
      CHECK(fill_start != kNpos);
      if (fill_start != kNpos) {
        const size_t fill_end = d5.find("\n  }\n", fill_start);
        CHECK(fill_end != kNpos);
        if (fill_end != kNpos) {
          const std::string fill = d5.substr(fill_start, fill_end - fill_start);
          CHECK(fill.find("steady_clock::now") == kNpos);
          CHECK(fill.find("D5ElapsedUs") == kNpos);
          CheckContains(fill, "state->has_accepted = has_accepted;",
                        "the fill copies the accepted-plan fact the row math reads");
        }
      }
    }
  }

  // -------------------------------------------------- vendor runner id source ---------------
  // Plan R7 trap: the vendor family's policy-manager runner id is written once, in the family's
  // own file.  ConfigurePolicyManager must read it through the family host; a second "vendor"
  // literal here would let the registered runner and the manager ownership request name
  // different runners, and nothing at runtime compares the two.
  {
    const std::string body = FunctionBody(runtime, "void HardwareRuntime::ConfigurePolicyManager()");
    CHECK(!body.empty());
    CheckContains(body, "VendorTrackingRunnerId()", "the vendor registration reads the vendor family's runner id");
    CHECK(body.find("register_adapter(\"vendor\")") == kNpos);
    CHECK(body.find("register_runner(\"vendor\"") == kNpos);
    CHECK(body.find("runner_id = \"vendor\"") == kNpos);
    CHECK(body.find("adaptor_name = \"vendor\"") == kNpos);
  }

  // -------------------------------------------------- policy label source -------------------
  // One function owns the five policy label strings.  ActivePolicyName keeps the family-host
  // branch and takes every other label from PolicyFamilyLabel, so no label literal can drift
  // back into that site.  The five values themselves are pinned in hardware_logic_core_tests.
  // The retired control-loop observation trace is deleted: the builder had no caller and its
  // label was derived from ActivePolicy, which cannot name the STANDING family's two manager
  // owners.  These checks keep the dead builder and its label from returning.
  {
    CheckContains(header, "return PolicyFamilyLabel(ActivePolicyFamily(p));",
                  "the non-host policy label comes from the one label function");
    CHECK(header.find("return \"standing\"") == kNpos);
    CHECK(header.find("return \"tracking\"") == kNpos);
    CHECK(header.find("return \"vae_tracking\"") == kNpos);
    CHECK(header.find("return \"diffusion_tracking\"") == kNpos);
    CHECK(runtime.find("AssembleObservation") == kNpos);
    CHECK(runtime.find("trace.policy") == kNpos);
  }

  // -------------------------------------------------- build wiring --------------------------
  {
    const std::string target = TargetBlock(cmake, "${PROJECT_NAME}");
    CHECK(!target.empty());
    CheckContains(target, "src/receive_diagnostics.cc", "the controller target builds the diagnostics helper");
  }
  // Every test target is declared once through x2_add_test(), which creates the executable,
  // links its LIBS and registers the ctest name.  TargetBlock() accepts that helper as well as a
  // plain add_executable(), so these checks assert a target's own sources, not the CMake layout.
  // Each block also asserts that the target has NO plain add_executable(): such a target would be
  // built but never registered as a test.
  CheckContains(cmake, "add_test(NAME ${test_name}", "the test helper registers each target");
  {
    const std::string target = TargetBlock(cmake, "x2_receive_diagnostics_tests");
    CHECK(!target.empty());
    CHECK(cmake.find("add_executable(x2_receive_diagnostics_tests") == kNpos);
    CheckContains(target, "tests/receive_diagnostics_tests.cc", "the diagnostics test source is wired");
    CheckContains(target, "src/receive_diagnostics.cc", "the diagnostics test links the helper");
    CheckContains(target, "pthread", "the diagnostics test target links pthread");
  }
  {
    const std::string target = TargetBlock(cmake, "x2_runtime_wiring_tests");
    CHECK(!target.empty());
    CHECK(cmake.find("add_executable(x2_runtime_wiring_tests") == kNpos);
    CheckContains(target, "tests/runtime_wiring_tests.cc", "the wiring test source is wired");
    CheckContains(target, "src/receive_diagnostics.cc", "the wiring test links the diagnostics helper");
  }
  {
    const std::string target = TargetBlock(cmake, "x2_evidence_event_tests");
    CHECK(!target.empty());
    CHECK(cmake.find("add_executable(x2_evidence_event_tests") == kNpos);
    CheckContains(target, "tests/evidence_event_tests.cc", "the evidence test source is wired");
    CheckContains(target, "src/evidence_log.cc", "the evidence test links the evidence log");
  }

  CheckVelocityGuidanceWiring(dir);

  if (g_failures == 0) {
    std::printf("runtime_wiring_tests: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "runtime_wiring_tests: %d failure(s)\n", g_failures);
  return 1;
}
