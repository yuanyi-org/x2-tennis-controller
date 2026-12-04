// HardwareRuntime: the interactive console.
//
// One key handler, the help text, the status line and the keyboard thread loop.
//
// This is a partial-class split: every hardware_*.cc file in this package defines members of
// the one class declared in hardware_runtime.h.

#include "x2_rl_deploy_controller/hardware_runtime.h"
#include "x2_rl_deploy_controller/anchor_contract.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"
#include "x2_rl_deploy_controller/ort_value_guard.h"
#include "x2_rl_deploy_controller/runtime_policy_logic.h"
#include "x2_rl_deploy_controller/ort_policy_engine.h"
#include "x2_rl_deploy_controller/x2_kinematics.h"
#include "x2_rl_deploy_controller/frame_timing.h"
#include "x2_rl_deploy_controller/detail/hardware_runtime_internal.h"
#include "x2_rl_deploy_controller/detail/numeric_checks.h"

#include <onnxruntime_cxx_api.h>

#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <sstream>
#include <thread>

// The receive diagnostics live in their own namespace; this translation unit names them
// directly.  These using-declarations are file-local.
using x2_rl_deploy_controller::CallbackTicket;
using x2_rl_deploy_controller::ReceiveDebug;
using x2_rl_deploy_controller::ReceiveCallbackProbe;
using x2_rl_deploy_controller::ReceiveSnapshot;
using x2_rl_deploy_controller::ReceiveTopic;
using x2_rl_deploy_controller::ReceiveTopicName;
using x2_rl_deploy_controller::SourceStampState;
using x2_rl_deploy_controller::TopicDiagnostics;
using x2_rl_deploy_controller::kReceiveTopicCount;

void HardwareRuntime::PrintHelp()
{
  // The tennis family is the loaded velocity export, so the one thing that can make a+t inert is
  // an export without a ball term: the family then reports "not configured" and refuses.
  std::string tennis_note;
  if (!VelocityObservationDeclaresBallTerm(metadata_)) {
    tennis_note = "; not configured - this export declares no ball term (ball_pos or ball_hist_pelvis), a+t ignored";
  }
  // The ball's world weld is a separate latch in the simulator shim, so the release is a console
  // command of its own.  It is listed only where it exists: `key` mode in a simulation launch.
  std::string ball_release_note;
  if (cfg_.sim.configured && cfg_.sim.ball_release == HardwareConfig::Sim::BallRelease::KEY) {
    ball_release_note =
        std::string("   ") + cfg_.sim.ball_release_key +
        "   release the tennis ball (its world weld is held by the simulator; separate\n"
        "              from the harness band, one shot per simulation)\n";
  }
  // The arrow keys exist only where a source was configured.  Without one the same bytes are
  // bytes the console ignores, so an unconditional line would promise a command nothing reads.
  std::string twist_note;
  if (keyboard_twist_source_ != nullptr) {
    const x2::d5::KeyboardTwistConfig &twist = keyboard_twist_source_->config();
    char text[320];
    std::snprintf(text, sizeof(text),
                  "   up/down    operator velocity command: %.2f / %.2f m/s, held %.0f ms on a\n"
                  "              first press and %.0f ms on auto-repeat; it decays to zero by itself\n",
                  twist.forward_x, twist.backward_x, twist.first_press_hold_ms,
                  twist.repeat_hold_ms);
    twist_note = text;
  }
  RCLCPP_INFO(this->get_logger(),
              "\n==============================================================\n"
              " X2 standing test (%s)\n"
              "   h   help            s   status (mode, walk progress, watchdogs)\n"
              "   c   measure the mocap frame for %.1f s (a+3 only): counts the ticks that pass\n"
              "       and fail the floor check, then prints one report line\n"
              "   2   JOINT_DEFAULT   0 or 1  latched damping (stop)\n"
              "   a then 3   standing policy (only after JOINT_DEFAULT reports complete)\n"
              "   a then 4   tracking policy (same gate; placeholder gains%s)\n"
              "   a then 5   SDK vendor tracking policy (29 joints / 151 observations%s)\n"
              "   a then 6   tracking WITH auto-recovery (shadow standing + handover at motion end%s)\n"
              "   a then t   tennis policy: the velocity export that ends with a ball term (ball_pos,\n"
              "              105 wide, or the ball_hist_pelvis history, 112 wide); it reuses\n"
              "              the ball estimate and refuses until one has arrived%s\n"
              "   a+3 <-> a+4   switch the ACTIVE policy mid-RL (near-still gate: gyro and\n"
              "                 leg-joint velocity; %.2f s blend)\n"
              "%s%s"
              "==============================================================",
              observe_only_ ? "observe-only" : "command",
              static_cast<double>(cfg_.ball_observation.mocap.frame_check.measure_duration_s),
              tracking_configured_ ? "" : "; not configured - a+4 ignored",
              vendor_tracking_configured_ ? "" : "; not configured - a+5 ignored",
              (tracking_configured_ && recovery_end_frame_ > 0.0) ? "" : "; no motion endpoint probed",
              tennis_note.c_str(),
              cfg_.safety.switch_blend_s,
              ball_release_note.c_str(),
              twist_note.c_str());
}

/// The mocap frame check's console byte ('c').  Split out of HandleKey so the key switch stays
/// inside the structure limit, which is why the ball release is split out too.
bool HardwareRuntime::FrameCheckKey(char key)
{
  if (key != 'c' && key != 'C') { return false; }
  RequestMocapFrameCheck();
  return true;
}

/// Operator status line. The mode machine refuses out-of-order keys and the console is easy to
/// lose in scrollback, so this answers "what is it doing right now" without reading evidence.
/// The tennis ball's weld, not the harness band: `sim.ball_release.mode: key` releases the ball
/// on this byte and nothing else does.  Deliberately ungated - the operator may drop the ball
/// before or after the band lets go - and one shot per simulation, because the shim latches the
/// command until an operator GUI Reset starts a new trial.
void HardwareRuntime::ReleaseBallFromConsole(char key)
{
  if (!cfg_.sim.configured || cfg_.sim.ball_release != HardwareConfig::Sim::BallRelease::KEY) {
    RCLCPP_WARN(this->get_logger(),
                "'%c' ignored: this launch has no sim.ball_release.mode: key", key);
    return;
  }
  if (!SimReleaseBall() && sim_ball_released_.load()) {
    RCLCPP_INFO(this->get_logger(), "[sim] the ball was already released in this simulation");
  }
}

void HardwareRuntime::PrintStatus()
{
  const char *mode_name = ModeName(mode_.load());
  const long long now_ms = NowUs() / 1000LL;
  const long long age_us = safety_.WorstCriticalSensorAgeUs(now_ms);
  long long       action_age_ms = -1;
  {
    std::lock_guard<std::mutex> lock(inference_mutex_);
    if (latest_inference_.valid) action_age_ms = (NowUs() - latest_inference_.created_us) / 1000LL;
  }
  const double elapsed = pipeline_.joint_default_elapsed_s();
  const double total   = pipeline_.joint_default_duration_s();
  const bool   in_rl   = (mode_ == Mode::RL_BLEND || mode_ == Mode::RL_ACTIVE);
  const bool motion_policy = ActiveIsMotionPolicy() && in_rl;
  std::string policy_note;
  if (in_rl) policy_note = std::string(" (") + ActivePolicyName(active_policy_.load()) + " policy)";
  if (motion_policy) {
    double ts = 0.0;
    if (active_policy_.load() == ActivePolicy::TRACKING) {
      std::lock_guard<std::mutex> alock(tracking_adapter_mutex_);
      ts = tracking_adapter_.time_step();
    } else {
      std::lock_guard<std::mutex> alock(vendor_tracking_adapter_mutex_);
      ts = vendor_tracking_adapter_.time_step();
    }
    policy_note += " time_step=" + std::to_string(ts);
  }
  // Non-critical stale groups (arm is report-only, never latches).
  std::string stale_note;
  {
    const auto stale_groups = safety_.StaleNonCriticalGroups(now_ms);
    if (!stale_groups.empty()) {
      for (const auto &[group, age] : stale_groups) {
        stale_note += (stale_note.empty() ? " stale_nc=" : ",") + group + ":" + std::to_string(age) + "ms";
        (void)age;
      }
    }
  }
  RCLCPP_INFO(this->get_logger(),
              "status: mode=%s%s walk=%.2f/%.2f s complete=%s latched=%s worst_sensor_age=%lld ms"
              " action_age=%lld ms tilt=%.1f deg observe_only=%s%s",
              mode_name, policy_note.c_str(),
              elapsed, total, (joint_default_runner_ != nullptr && joint_default_runner_->joint_default_complete()) ? "yes" : "no",
              safety_.latched() ? safety_.reason().c_str() : "no", age_us < 0 ? -1 : age_us / 1000,
              action_age_ms, safety_.tilt(), observe_only_ ? "yes" : "no", stale_note.c_str());
}

void HardwareRuntime::HandleKey(char key)
{
  // Arm-modifier for the standing policy: 'a' followed by '3' within the window
  // (design section 9.2). Square alone / bare 3 does nothing.
  const long long now_ms = NowUs() / 1000LL;
  if (key == 'a' || key == 'A') {
    arm_pending_ = true;
    arm_pending_ms_ = now_ms;
    return;
  }
  if (arm_pending_ && now_ms - arm_pending_ms_ <= static_cast<long long>(cfg_.safety.arm_window_ms)) {
    // Arm-modified family keys.  Every registered family answers for its own byte (plan R7), so
    // a new family claims its key in its own file and needs no edit here; this loop only
    // dispatches the effects for the family that claimed the byte.  It runs before the mode keys
    // below because a registered family's byte is its own.
    // The family of the loaded policy, reported to every host so a shared arm byte reaches only
    // the host that owns the selected bundle.  A velocity selection whose export ends with a ball
    // term - either tennis layout, `ball_pos` (105 wide) or `ball_hist_pelvis` (112 wide) - is the
    // TENNIS family: same adapter, and the only family that may answer a+t.  Derived from the
    // export's own observation names, never from a configuration flag, so a 102-wide launch keeps
    // a+t silent.
    PolicyFamilyId selected_bundle_family =
        named_policy_mode_ ? PolicyFamilyIdFromCatalog(selected_policy_spec_.family) : PolicyFamilyId::STANDING;
    if (selected_bundle_family == PolicyFamilyId::STANDING && VelocityObservationDeclaresBallTerm(metadata_)) {
      selected_bundle_family = PolicyFamilyId::TENNIS;
    }
    const PolicyFamilyId *selected_bundle_family_ptr = &selected_bundle_family;
    for (const PolicyFamilyHost *family : RegisteredPolicyFamilyHosts()) {
      PolicyFamilyKeyFacts key_facts;
      key_facts.key = key;
      key_facts.arm_satisfied = true;
      key_facts.named_policy_mode = named_policy_mode_;
      key_facts.selected_policy_name = selected_policy_name_.c_str();
      key_facts.selected_bundle_family = selected_bundle_family_ptr;
      const PolicyFamilyKeyVerdict verdict = family->OnKey(key_facts);
      if (verdict.action == PolicyFamilyKeyAction::IGNORE) continue;
      arm_pending_ = false;
      if (verdict.action == PolicyFamilyKeyAction::WARN_NAMED_EXPERIMENT_ONLY) {
        RCLCPP_WARN(this->get_logger(), "%s", verdict.detail.c_str());
        return;
      }
      if (verdict.action == PolicyFamilyKeyAction::REFUSE_UNSUPPORTED) {
        RCLCPP_WARN(this->get_logger(), "%s", verdict.detail.c_str());
        return;
      }
      RequestFamilyEngage(family->EvidenceIdentity().family);
      return;
    }
    if (key == '6') {
      arm_pending_ = false;
      RequestTrackingPolicy(/*with_recovery=*/true);
      return;
    }
    if (key != 'a' && key != 'A') arm_pending_ = false;
  } else if (arm_pending_) {
    arm_pending_ = false;
  }

  if (FrameCheckKey(key)) { return; }
  switch (key) {
    case '0':
    case '1':
      EnterLatchedDamping("operator_stop", std::string("keyboard '") + key + "'");
      break;
    case '2':
      RequestJointDefault();
      break;
    case 'h':
    case 'H':
      PrintHelp();
      break;
    case 's':
    case 'S':
      PrintStatus();
      break;
    case 'r':
    case 'R':
      ReleaseBallFromConsole(key);
      break;
    default:
      break;  // ignored
  }
}

void HardwareRuntime::KeyboardLoop()
{
  if (receive_debug_) receive_debug_->Mark(ReceiveDebug::Keyboard, ReceiveDebug::Cycle);
  // Another terminal reader (the returned shell) can consume input after select.
  // Nonblocking reads also prevent early terminal restoration from trapping read
  // in canonical mode during shutdown. Restore the original descriptor flags below.
  const int stdin_flags = fcntl(STDIN_FILENO, F_GETFL);
  if (stdin_flags < 0 || fcntl(STDIN_FILENO, F_SETFL, stdin_flags | O_NONBLOCK) < 0) {
    const int error = errno;
    std::fprintf(stderr, "keyboard nonblocking setup failed: %s (errno %d)\n", std::strerror(error), error);
    if (!observe_only_) EnterLatchedDamping("terminal_lost", "keyboard nonblocking setup failed");
    return;
  }
  {
    std::lock_guard<std::mutex> lock(termios_mutex_);
    if (running_ && isatty(STDIN_FILENO) && tcgetattr(STDIN_FILENO, &orig_termios_) == 0) {
      struct termios raw = orig_termios_;
      raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);
      raw.c_cc[VMIN]  = 1;
      raw.c_cc[VTIME] = 0;
      if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) termios_saved_ = true;
    }
  }
  PrintHelp();
  while (running_ && rclcpp::ok()) {
    if (receive_debug_) receive_debug_->Mark(ReceiveDebug::Keyboard, ReceiveDebug::Cycle);
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(STDIN_FILENO, &fds);
    struct timeval tv;
    tv.tv_sec  = 0;
    tv.tv_usec = 200000;
    const int rc = select(STDIN_FILENO + 1, &fds, nullptr, nullptr, &tv);
    if (rc < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (rc > 0 && FD_ISSET(STDIN_FILENO, &fds)) {
      char ch = 0;
      const ssize_t n = read(STDIN_FILENO, &ch, 1);
      if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
      if (n <= 0) {
        // Terminal EOF/hangup latches (design section 9.2).
        if (!observe_only_) EnterLatchedDamping("terminal_lost", "stdin EOF");
        break;
      }
      // Arrow keys are an operator velocity intent, not console keys.  One arrow is three bytes
      // (`ESC [ A` or `ESC O A`), so a byte that starts or continues a sequence is consumed here
      // and never reaches the command switch.  The source drops its own partial prefix after
      // 40 ms, so nothing is swallowed for longer.
      if (keyboard_twist_source_ != nullptr) {
        const std::int64_t now_ns = x2::detail::MonotonicNowUs() * 1000;
        const bool pending = keyboard_twist_source_->WantsByte(now_ns);
        keyboard_twist_source_->OnByte(ch, now_ns);
        if (pending || ch == '\x1b') continue;
      }
      HandleKey(ch);
    }
  }
  RestoreTerminal();
  if (fcntl(STDIN_FILENO, F_SETFL, stdin_flags) < 0) {
    const int error = errno;
    std::fprintf(stderr, "keyboard descriptor restore failed: %s (errno %d)\n", std::strerror(error), error);
  }
}
