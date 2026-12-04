// The twist-command seam: the zero source, the keyboard adapter's byte protocol and hold deadlines,
// and the config validation both the adapter and (later) the launcher use.  ROS-free and
// ORT-free on purpose, so the whole protocol is testable with a fake clock and no console.

#include "x2_rl_deploy_controller/twist_command_source.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace x2::d5
{
namespace
{
/// The console reads one byte per `select` wake, so the three bytes of an arrow arrive inside one
/// or two wakes.  40 ms is longer than that gap and shorter than the pause before the next
/// keystroke, which is what makes a lone ESC harmless: it is dropped, never held to prefix the
/// byte that follows it.
constexpr std::int64_t kSequenceTimeoutNs = 40LL * 1000LL * 1000LL;

constexpr std::int64_t kNanosPerMs = 1000LL * 1000LL;

/// The smallest repeat window that can still separate two auto-repeat presses from one press.
constexpr double kMinRepeatHoldMs = 50.0;

/// The largest hold window a config may ask for.  It only has to catch a typo or a stray exponent
/// (1e18) before the value reaches a nanosecond conversion; one minute is far beyond any terminal's
/// repeat delay.
constexpr double kMaxHoldMs = 60000.0;

std::int64_t HoldNanos(double hold_ms)
{
  return static_cast<std::int64_t>(hold_ms * static_cast<double>(kNanosPerMs));
}
}  // namespace

TwistCommandSample ZeroTwistSource::Latest(std::int64_t now_ns) const
{
  (void)now_ns;
  return TwistCommandSample{};
}

void ZeroTwistSource::Reset(const char* reason)
{
  (void)reason;  // a zero source holds nothing, so there is nothing to clear
}

std::string KeyboardTwistConfig::Validate() const
{
  struct NumberField
  {
    const char* name;
    double value;
  };
  const NumberField fields[] = {{"forward_x", forward_x},
                                {"backward_x", backward_x},
                                {"left_y", left_y},
                                {"right_y", right_y}};
  char text[192];
  for (const NumberField& field : fields) {
    // A non-finite value is refused before the magnitude test: `nan > limit` is false, so a
    // magnitude-only check would accept it.
    if (!std::isfinite(field.value)) {
      std::snprintf(text, sizeof(text), "command.twist %s is not finite (%g)", field.name,
                    field.value);
      return text;
    }
    if (std::fabs(field.value) > kMaxSpeed) {
      std::snprintf(text, sizeof(text), "command.twist %s %g exceeds the speed limit %g m/s",
                    field.name, field.value, kMaxSpeed);
      return text;
    }
  }
  if (forward_x == 0.0 && backward_x == 0.0 && left_y == 0.0 && right_y == 0.0) {
    return "command.twist velocities are all zero, so the keyboard source would command nothing";
  }
  // The hold windows are converted to nanoseconds, so a non-finite or absurd value is refused here
  // and not by the cast that would follow it (which is undefined behaviour for a NaN or 1e18).
  const NumberField holds[] = {{"repeat_hold_ms", repeat_hold_ms},
                               {"first_press_hold_ms", first_press_hold_ms}};
  for (const NumberField& hold : holds) {
    if (!std::isfinite(hold.value)) {
      std::snprintf(text, sizeof(text), "command.twist %s is not finite (%g)", hold.name,
                    hold.value);
      return text;
    }
    if (hold.value < kMinRepeatHoldMs || hold.value > kMaxHoldMs) {
      std::snprintf(text, sizeof(text), "command.twist %s %g is outside the %g..%g ms range",
                    hold.name, hold.value, kMinRepeatHoldMs, kMaxHoldMs);
      return text;
    }
  }
  if (first_press_hold_ms < repeat_hold_ms) {
    std::snprintf(text, sizeof(text),
                  "command.twist first_press_hold_ms %g is below repeat_hold_ms %g ms",
                  first_press_hold_ms, repeat_hold_ms);
    return text;
  }
  return std::string();
}

KeyboardTwistSource::KeyboardTwistSource(KeyboardTwistConfig cfg) : config_(std::move(cfg))
{
  const std::string invalid = config_.Validate();
  if (!invalid.empty()) throw std::invalid_argument(invalid);
}

KeyboardTwistSource::Intent KeyboardTwistSource::ArrowIntent(unsigned char final_byte)
{
  switch (final_byte) {
    case 'A':
      return Intent::kForward;
    case 'B':
      return Intent::kBackward;
    case 'C':
      return Intent::kRight;
    case 'D':
      return Intent::kLeft;
    default:
      return Intent::kNone;
  }
}

Eigen::Vector3f KeyboardTwistSource::TwistFor(Intent intent) const
{
  switch (intent) {
    case Intent::kForward:
      return Eigen::Vector3f(static_cast<float>(config_.forward_x), 0.0F, 0.0F);
    case Intent::kBackward:
      return Eigen::Vector3f(static_cast<float>(config_.backward_x), 0.0F, 0.0F);
    case Intent::kLeft:
      return Eigen::Vector3f(0.0F, static_cast<float>(config_.left_y), 0.0F);
    case Intent::kRight:
      return Eigen::Vector3f(0.0F, static_cast<float>(config_.right_y), 0.0F);
    case Intent::kNone:
      break;
  }
  return Eigen::Vector3f::Zero();
}

void KeyboardTwistSource::Emit(Intent intent, std::int64_t now_ns)
{
  if (intent == Intent::kNone) return;
  const std::int64_t sequence = sequence_.load(std::memory_order_relaxed) + 1;
  sequence_.store(sequence, std::memory_order_relaxed);
  receipt_ns_.store(now_ns, std::memory_order_relaxed);
  if (config_.toggle) {
    const Intent current = static_cast<Intent>(held_.load(std::memory_order_acquire));
    held_.store(static_cast<int>(current == intent ? Intent::kNone : intent),
                std::memory_order_release);
    press_count_.store(0, std::memory_order_relaxed);
    deadline_ns_.store(0, std::memory_order_relaxed);
    return;
  }
  // No key-up exists, so a press is a deadline: the first press of a gesture buys the longer window
  // (the terminal's own repeat delay), every auto-repeat press buys the shorter one.  A press that
  // arrives after the previous deadline has passed starts a NEW gesture, so the longer window
  // applies again; without that test the counter would stay above zero for the life of the source
  // and every later tap would get the short repeat window.
  const int presses = press_count_.load(std::memory_order_relaxed);
  const bool fresh = presses == 0 || now_ns >= deadline_ns_.load(std::memory_order_relaxed);
  const double hold_ms = fresh ? config_.first_press_hold_ms : config_.repeat_hold_ms;
  deadline_ns_.store(now_ns + HoldNanos(hold_ms), std::memory_order_relaxed);
  press_count_.store(fresh ? 1 : presses + 1, std::memory_order_relaxed);
  // The held intent is published LAST with release ordering, so a reader that acquires a new intent
  // also observes its deadline, its receipt and the press count that produced it.  This is the only
  // field with a non-relaxed order, on either side, because it is the one that publishes the rest.
  held_.store(static_cast<int>(intent), std::memory_order_release);
}

void KeyboardTwistSource::OnByte(char byte, std::int64_t now_ns)
{
  const Parser parser = static_cast<Parser>(parser_.load(std::memory_order_relaxed));
  if (parser != Parser::kIdle &&
      now_ns >= parser_deadline_ns_.load(std::memory_order_relaxed)) {
    // An abandoned prefix is dropped before this byte is read, so it cannot prefix the byte.
    parser_.store(static_cast<int>(Parser::kIdle), std::memory_order_relaxed);
  }
  const unsigned char code = static_cast<unsigned char>(byte);
  switch (static_cast<Parser>(parser_.load(std::memory_order_relaxed))) {
    case Parser::kIdle:
      if (code == 0x1bU) {
        parser_.store(static_cast<int>(Parser::kEscape), std::memory_order_relaxed);
        parser_deadline_ns_.store(now_ns + kSequenceTimeoutNs, std::memory_order_relaxed);
      } else if (config_.forward_alias && code == 'w') {
        Emit(Intent::kForward, now_ns);
      }
      return;
    case Parser::kEscape:
      // `ESC [` is the CSI form and `ESC O` the SS3 form a terminal may send instead; an arrow is
      // the same final byte in both.
      if (code == '[' || code == 'O') {
        parser_.store(static_cast<int>(Parser::kSequence), std::memory_order_relaxed);
        parser_deadline_ns_.store(now_ns + kSequenceTimeoutNs, std::memory_order_relaxed);
      } else {
        parser_.store(static_cast<int>(Parser::kIdle), std::memory_order_relaxed);
      }
      return;
    case Parser::kSequence:
      // The final byte ends the sequence whether it names an arrow or not.
      parser_.store(static_cast<int>(Parser::kIdle), std::memory_order_relaxed);
      Emit(ArrowIntent(code), now_ns);
      return;
  }
}

bool KeyboardTwistSource::WantsByte(std::int64_t now_ns) const
{
  if (static_cast<Parser>(parser_.load(std::memory_order_relaxed)) == Parser::kIdle) return false;
  // An expired prefix is already dropped by OnByte; reporting it here as well means the caller
  // never forwards a console keystroke into a sequence that has given up.
  return now_ns < parser_deadline_ns_.load(std::memory_order_relaxed);
}

TwistCommandSample KeyboardTwistSource::Latest(std::int64_t now_ns) const
{
  TwistCommandSample sample;
  // A failed clock read is 0 (see MonotonicNowUs), and 0 is always before every deadline.  Without
  // this test an unusable timestamp would keep the last intent alive forever.
  if (now_ns <= 0) return sample;
  const Intent intent = static_cast<Intent>(held_.load(std::memory_order_acquire));
  if (intent == Intent::kNone) return sample;
  // A hold expires on its own; a toggled intent stays until the same key clears it.
  if (!config_.toggle && now_ns >= deadline_ns_.load(std::memory_order_relaxed)) return sample;
  sample.twist = TwistFor(intent);
  sample.receipt_ns = receipt_ns_.load(std::memory_order_relaxed);
  sample.sequence = sequence_.load(std::memory_order_relaxed);
  sample.origin = "keyboard";
  return sample;
}

void KeyboardTwistSource::Reset(const char* reason)
{
  (void)reason;  // the caller's cause is its own diagnostics; the seam keeps no history
  held_.store(static_cast<int>(Intent::kNone), std::memory_order_release);
  press_count_.store(0, std::memory_order_relaxed);
  deadline_ns_.store(0, std::memory_order_relaxed);
  parser_.store(static_cast<int>(Parser::kIdle), std::memory_order_relaxed);
  parser_deadline_ns_.store(0, std::memory_order_relaxed);
}

}  // namespace x2::d5
