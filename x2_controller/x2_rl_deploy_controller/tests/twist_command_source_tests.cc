// ROS-free tests for the twist-command seam (twist_command_source.h).
//
// The package's existing style is used: the shared assertion macros of tests/test_support.h and a
// hand-written main that counts failures.
//
// Every case runs on a FAKE clock.  `OnByte` takes the reader's timestamp and `Latest` takes the
// read timestamp, so the whole protocol is a pure function of the bytes and two integers: no
// timeout, no thread and no sleep is involved anywhere below.
//
// What the cases pin, in the order they run:
//
//   1. the zero source never produces anything but (0,0,0) with origin "zero";
//   2. a first press holds for `first_press_hold_ms` and no longer, to the nanosecond;
//   3. an auto-repeat press buys `repeat_hold_ms` measured from that press, not the first;
//   4. a release with no auto-repeat is noticed only at expiry - the documented cost of a TTY that
//      has no key-up event;
//   5. toggle mode sets on one press and clears on the next press of the same key, with no expiry;
//   6. both arrow forms (`ESC [ A` and `ESC O A`) name the same intent, and all four arrows carry
//      the CONFIGURED value - including a configured 0.0, which is a real zero and not a refusal;
//   7. a lone ESC is dropped at its timeout and does not eat the keystroke after it; a letter that
//      arrives inside the timeout is dropped with the sequence, which is the documented behaviour;
//   8. an unknown final byte emits nothing;
//   9. `w` is inert unless `forward_alias` is set;
//  10. `Validate()` accepts exactly the closed speed range and refuses each malformed block with a
//      message that names the field;
//  11. the source refuses to exist at all when its config is invalid.

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

#include "test_support.h"
#include "x2_rl_deploy_controller/twist_command_source.h"

using x2::d5::KeyboardTwistConfig;
using x2::d5::KeyboardTwistSource;
using x2::d5::TwistCommandSample;
using x2::d5::ZeroTwistSource;
using x2_test::g_assertions;
using x2_test::g_failures;

namespace
{
constexpr std::int64_t kMs = 1000LL * 1000LL;

/// The fake clock never starts at 0: `Latest(0)` is the failed-clock case (see CheckStaleClock), so
/// every timestamp below is positive.
constexpr std::int64_t kStart = 1 * kMs;

/// Exact component comparison: every configured value below is exactly representable as a float,
/// so "exactly 0.0" is a real assertion and not a near-equality in disguise.
bool TwistIs(const TwistCommandSample& sample, float x, float y, float z)
{
  return sample.twist.x() == x && sample.twist.y() == y && sample.twist.z() == z;
}

bool IsZero(const TwistCommandSample& sample)
{
  return TwistIs(sample, 0.0F, 0.0F, 0.0F) && std::string(sample.origin) == "zero";
}

/// Feed one byte sequence at one timestamp, as the console reader does with one wake per byte.
void Send(KeyboardTwistSource* source, std::initializer_list<char> bytes, std::int64_t now_ns)
{
  for (char byte : bytes) source->OnByte(byte, now_ns);
}

void CheckZeroSource()
{
  ZeroTwistSource source;
  CHECK(std::string(source.Name()) == "zero");
  const std::int64_t moments[] = {0, -1, static_cast<std::int64_t>(500) * kMs,
                                 std::numeric_limits<std::int64_t>::max()};
  for (std::int64_t now : moments) {
    const TwistCommandSample sample = source.Latest(now);
    CHECK(IsZero(sample));
    CHECK(sample.receipt_ns == 0);
    CHECK(sample.sequence == 0);
  }
  source.Reset("disengage");
  CHECK(IsZero(source.Latest(0)));
}

void CheckFirstPressWindow()
{
  const KeyboardTwistConfig cfg;  // first_press_hold_ms 350, repeat_hold_ms 200
  KeyboardTwistSource source(cfg);
  const std::int64_t press = 10 * kMs;
  Send(&source, {0x1b, '[', 'A'}, press);

  const TwistCommandSample held = source.Latest(press);
  CHECK(TwistIs(held, 0.5F, 0.0F, 0.0F));
  CHECK(std::string(held.origin) == "keyboard");
  CHECK(held.receipt_ns == press);
  CHECK(held.sequence == 1);
  // The window is exactly 350 ms: it is held one nanosecond before the deadline and gone at it.
  CHECK(TwistIs(source.Latest(press + 350 * kMs - 1), 0.5F, 0.0F, 0.0F));
  CHECK(IsZero(source.Latest(press + 350 * kMs)));
  CHECK(IsZero(source.Latest(press + 350 * kMs + 1)));
}

void CheckReleaseInsideFirstWindow()
{
  // A tap, with no auto-repeat at all: the intent survives the FIRST window and is dropped only at
  // its expiry, because a TTY reports no key-up.
  KeyboardTwistConfig cfg;
  KeyboardTwistSource source(cfg);
  const std::int64_t press = 2 * kMs;
  Send(&source, {0x1b, '[', 'B'}, press);
  CHECK(TwistIs(source.Latest(press), -0.5F, 0.0F, 0.0F));
  CHECK(TwistIs(source.Latest(press + 240 * kMs), -0.5F, 0.0F, 0.0F));
  CHECK(TwistIs(source.Latest(press + 350 * kMs - 1), -0.5F, 0.0F, 0.0F));
  CHECK(IsZero(source.Latest(press + 350 * kMs)));
  CHECK(IsZero(source.Latest(press + 350 * kMs + 1)));
}

void CheckRepeatExtends()
{
  // Auto-repeat arrives every ~40 ms.  Each press buys its own window measured from THAT press, so
  // a repeat stream keeps the hold alive far past the first press's 350 ms window.
  const KeyboardTwistConfig defaults;
  KeyboardTwistSource source(defaults);
  for (int repeat = 0; repeat <= 9; ++repeat) {
    Send(&source, {0x1b, '[', 'A'}, kStart + static_cast<std::int64_t>(repeat) * 40 * kMs);
  }
  // The last repeat is at 360 ms, so the hold ends at 560 ms - 210 ms past the first window.
  CHECK(source.Latest(kStart + 360 * kMs).sequence == 10);
  CHECK(TwistIs(source.Latest(kStart + 350 * kMs), 0.5F, 0.0F, 0.0F));
  CHECK(TwistIs(source.Latest(kStart + 559 * kMs), 0.5F, 0.0F, 0.0F));
  CHECK(IsZero(source.Latest(kStart + 560 * kMs)));

  // The deadline is measured from the REPEAT, not from the first press: one repeat 40 ms in ends
  // the hold at 240 ms, EARLIER than the first window's own 350 ms.
  KeyboardTwistSource single(defaults);
  Send(&single, {0x1b, '[', 'A'}, kStart);
  Send(&single, {0x1b, '[', 'A'}, kStart + 40 * kMs);
  CHECK(single.Latest(kStart + 40 * kMs).sequence == 2);
  CHECK(TwistIs(single.Latest(kStart + 239 * kMs), 0.5F, 0.0F, 0.0F));
  CHECK(IsZero(single.Latest(kStart + 240 * kMs)));
}

void CheckExpiredHoldIsAFreshPress()
{
  // A gesture that has ended must not leave the press counter above zero, or every later tap would
  // get the SHORT repeat window instead of the longer first-press window.
  const KeyboardTwistConfig defaults;  // first_press_hold_ms 350, repeat_hold_ms 200
  const std::int64_t second = 400 * kMs;

  KeyboardTwistSource window(defaults);
  Send(&window, {0x1b, '[', 'A'}, kStart);
  CHECK(IsZero(window.Latest(kStart + 350 * kMs)));  // the first gesture has ended
  Send(&window, {0x1b, '[', 'A'}, second);
  CHECK(TwistIs(window.Latest(second + 349 * kMs), 0.5F, 0.0F, 0.0F));
  CHECK(TwistIs(window.Latest(second + 350 * kMs - 1), 0.5F, 0.0F, 0.0F));
  CHECK(IsZero(window.Latest(second + 350 * kMs)));

  // And inside that second gesture an auto-repeat still buys the short window measured from the
  // repeat: 200 ms, not the 350 ms the second press itself bought.
  KeyboardTwistSource repeated(defaults);
  Send(&repeated, {0x1b, '[', 'A'}, kStart);
  CHECK(IsZero(repeated.Latest(kStart + 350 * kMs)));
  Send(&repeated, {0x1b, '[', 'A'}, second);
  Send(&repeated, {0x1b, '[', 'A'}, second + 240 * kMs);
  CHECK(TwistIs(repeated.Latest(second + 439 * kMs), 0.5F, 0.0F, 0.0F));
  CHECK(IsZero(repeated.Latest(second + 440 * kMs)));
}

void CheckStaleClock()
{
  // MonotonicNowUs() returns 0 when its clock read fails, and 0 is before every deadline: an
  // unusable timestamp must read as zero and must not clear the intent it could not age.
  const KeyboardTwistConfig cfg;
  KeyboardTwistSource source(cfg);
  const std::int64_t press = kStart;
  Send(&source, {0x1b, '[', 'A'}, press);
  CHECK(IsZero(source.Latest(0)));
  CHECK(IsZero(source.Latest(-1)));
  CHECK(TwistIs(source.Latest(press), 0.5F, 0.0F, 0.0F));
  CHECK(TwistIs(source.Latest(press + 100 * kMs), 0.5F, 0.0F, 0.0F));
}

void CheckToggle()
{
  KeyboardTwistConfig cfg;
  cfg.toggle = true;
  KeyboardTwistSource source(cfg);
  const std::int64_t press = 5 * kMs;
  Send(&source, {0x1b, '[', 'A'}, press);
  // No expiry in toggle mode: the intent is still there an hour later.
  CHECK(TwistIs(source.Latest(press + 3600 * kMs), 0.5F, 0.0F, 0.0F));
  // The next press of the SAME key clears it.
  Send(&source, {0x1b, '[', 'A'}, press + kMs);
  CHECK(IsZero(source.Latest(press + 3600 * kMs)));
  // A different key sets its own intent.
  Send(&source, {0x1b, '[', 'B'}, press + 2 * kMs);
  CHECK(TwistIs(source.Latest(press + 2 * kMs), -0.5F, 0.0F, 0.0F));
  CHECK(TwistIs(source.Latest(press + 3600 * kMs), -0.5F, 0.0F, 0.0F));
  Send(&source, {0x1b, '[', 'B'}, press + 3 * kMs);
  CHECK(IsZero(source.Latest(press + 3 * kMs)));
}

void CheckArrowForms()
{
  CHECK(x2::d5::kMaxSpeed == 0.51);
  KeyboardTwistConfig cfg;
  cfg.left_y = 0.25;
  cfg.right_y = -0.25;
  KeyboardTwistSource source(cfg);
  const std::int64_t now = kStart;

  // `ESC [ A` and `ESC O A` are the same intent, from the two forms a terminal may send.
  Send(&source, {0x1b, '[', 'A'}, now);
  CHECK(TwistIs(source.Latest(now), 0.5F, 0.0F, 0.0F));
  source.Reset("switch");
  Send(&source, {0x1b, 'O', 'A'}, now);
  CHECK(TwistIs(source.Latest(now), 0.5F, 0.0F, 0.0F));

  source.Reset("switch");
  Send(&source, {0x1b, 'O', 'B'}, now);
  CHECK(TwistIs(source.Latest(now), -0.5F, 0.0F, 0.0F));

  source.Reset("switch");
  Send(&source, {0x1b, '[', 'D'}, now);
  CHECK(TwistIs(source.Latest(now), 0.0F, 0.25F, 0.0F));
  source.Reset("switch");
  Send(&source, {0x1b, 'O', 'C'}, now);
  CHECK(TwistIs(source.Latest(now), 0.0F, -0.25F, 0.0F));

  // A configured zero is a real zero: the left arrow expresses lin_y = 0.000 and nothing else.
  KeyboardTwistConfig inert;
  KeyboardTwistSource inert_source(inert);
  Send(&inert_source, {0x1b, '[', 'D'}, now);
  const TwistCommandSample left = inert_source.Latest(now);
  CHECK(left.twist.y() == 0.0F);
  CHECK(TwistIs(left, 0.0F, 0.0F, 0.0F));
  // It is still a keyboard sample, not an absence: the intent was received and carries the
  // configured value.
  CHECK(std::string(left.origin) == "keyboard");
}

void CheckLoneEscape()
{
  KeyboardTwistConfig cfg;
  cfg.forward_alias = true;
  KeyboardTwistSource source(cfg);
  const std::int64_t now = kStart;

  // A lone ESC is a pending prefix and nothing more.
  source.OnByte(0x1b, now);
  CHECK(source.WantsByte(now));
  // The prefix is pending for its 40 ms and not one nanosecond longer, so the routing line cannot
  // swallow the next keystroke into an escape sequence that has given up.
  CHECK(source.WantsByte(now + 39 * kMs));
  CHECK(!source.WantsByte(now + 41 * kMs));
  CHECK(IsZero(source.Latest(now)));

  // Past the 40 ms timeout the prefix is dropped BEFORE the next byte is read, so the `w` that
  // follows is a keystroke of its own and produces forward - the ESC did not eat it.
  source.OnByte('w', now + 41 * kMs);
  CHECK(!source.WantsByte(now + 41 * kMs));
  CHECK(TwistIs(source.Latest(now + 41 * kMs), 0.5F, 0.0F, 0.0F));

  // Inside the timeout the two bytes are one abandoned sequence and are dropped together.  This is
  // the documented cost: a letter typed within 40 ms of a stray ESC is lost with it.
  KeyboardTwistSource inside(cfg);
  inside.OnByte(0x1b, now);
  inside.OnByte('w', now + 10 * kMs);
  CHECK(!inside.WantsByte(now + 10 * kMs));
  CHECK(IsZero(inside.Latest(now + 10 * kMs)));

  // A completed sequence clears the pending state.
  KeyboardTwistSource sequence(cfg);
  sequence.OnByte(0x1b, now);
  CHECK(sequence.WantsByte(now));
  sequence.OnByte('[', now);
  CHECK(sequence.WantsByte(now));
  sequence.OnByte('A', now);
  CHECK(!sequence.WantsByte(now));
  CHECK(TwistIs(sequence.Latest(now), 0.5F, 0.0F, 0.0F));

  // An abandoned CSI prefix is dropped the same way and emits nothing.
  KeyboardTwistSource abandoned(cfg);
  abandoned.OnByte(0x1b, now);
  abandoned.OnByte('[', now);
  abandoned.OnByte('B', now + 41 * kMs);
  CHECK(IsZero(abandoned.Latest(now + 41 * kMs)));
  CHECK(!abandoned.WantsByte(now + 41 * kMs));
}

void CheckUnknownSequence()
{
  KeyboardTwistConfig cfg;
  KeyboardTwistSource source(cfg);
  const std::int64_t now = kStart;
  Send(&source, {0x1b, '[', 'Z'}, now);
  CHECK(IsZero(source.Latest(now)));
  CHECK(!source.WantsByte(now));
  Send(&source, {0x1b, 'O', 'Q'}, now);
  CHECK(IsZero(source.Latest(now)));
  // The next real arrow still works, so the unknown byte left no state behind.
  Send(&source, {0x1b, '[', 'A'}, now);
  CHECK(TwistIs(source.Latest(now), 0.5F, 0.0F, 0.0F));
}

void CheckForwardAlias()
{
  const std::int64_t now = kStart;
  KeyboardTwistConfig off;  // forward_alias false
  KeyboardTwistSource without(off);
  without.OnByte('w', now);
  CHECK(IsZero(without.Latest(now)));
  CHECK(!without.WantsByte(now));

  KeyboardTwistConfig on;
  on.forward_alias = true;
  KeyboardTwistSource with(on);
  with.OnByte('w', now);
  CHECK(TwistIs(with.Latest(now), 0.5F, 0.0F, 0.0F));
  CHECK(with.Latest(now).receipt_ns == now);
}

void CheckValidate()
{
  const KeyboardTwistConfig defaults;
  CHECK(defaults.Validate().empty());

  // The closed range: the limit itself is accepted on every field, one step past it is refused.
  for (double limit : {0.51, -0.51}) {
    KeyboardTwistConfig cfg;
    cfg.forward_x = limit;
    CHECK(cfg.Validate().empty());
    cfg = KeyboardTwistConfig{};
    cfg.backward_x = limit;
    CHECK(cfg.Validate().empty());
    cfg = KeyboardTwistConfig{};
    cfg.left_y = limit;
    CHECK(cfg.Validate().empty());
    cfg = KeyboardTwistConfig{};
    cfg.right_y = limit;
    CHECK(cfg.Validate().empty());
  }

  const auto names_field = [](const std::string& message, const char* field, const char* value) {
    return message.find(field) != std::string::npos && message.find(value) != std::string::npos;
  };

  KeyboardTwistConfig over;
  over.forward_x = 0.52;
  CHECK(names_field(over.Validate(), "forward_x", "0.52"));
  CHECK(over.Validate().find("0.51") != std::string::npos);

  KeyboardTwistConfig over_backward;
  over_backward.backward_x = -0.52;
  CHECK(names_field(over_backward.Validate(), "backward_x", "-0.52"));

  KeyboardTwistConfig over_left;
  over_left.left_y = 0.52;
  CHECK(names_field(over_left.Validate(), "left_y", "0.52"));

  KeyboardTwistConfig over_right;
  over_right.right_y = -0.52;
  CHECK(names_field(over_right.Validate(), "right_y", "-0.52"));

  KeyboardTwistConfig not_finite;
  not_finite.forward_x = std::numeric_limits<double>::quiet_NaN();
  CHECK(not_finite.Validate().find("forward_x") != std::string::npos);
  CHECK(not_finite.Validate().find("finite") != std::string::npos);

  KeyboardTwistConfig infinite;
  infinite.backward_x = std::numeric_limits<double>::infinity();
  CHECK(infinite.Validate().find("backward_x") != std::string::npos);

  KeyboardTwistConfig all_zero;
  all_zero.forward_x = 0.0;
  all_zero.backward_x = 0.0;
  CHECK(!all_zero.Validate().empty());
  CHECK(all_zero.Validate().find("zero") != std::string::npos);

  KeyboardTwistConfig short_repeat;
  short_repeat.repeat_hold_ms = 49.0;
  short_repeat.first_press_hold_ms = 49.0;
  CHECK(short_repeat.Validate().find("repeat_hold_ms") != std::string::npos);

  KeyboardTwistConfig short_first;
  short_first.first_press_hold_ms = 199.0;
  CHECK(short_first.Validate().find("first_press_hold_ms") != std::string::npos);

  // The two hold windows reach a nanosecond conversion, so each is refused when it is not finite,
  // when it is absurdly large, and when it is below the minimum.  Both fields, same message shape
  // as the velocity fields: the field, the value and the limit.
  const double bad_holds[] = {std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::infinity(),
                              -std::numeric_limits<double>::infinity(),
                              1e18,
                              49.0};
  for (double bad : bad_holds) {
    KeyboardTwistConfig nan_first;
    nan_first.first_press_hold_ms = bad;
    CHECK(nan_first.Validate().find("first_press_hold_ms") != std::string::npos);
    KeyboardTwistConfig nan_repeat;
    nan_repeat.repeat_hold_ms = bad;
    CHECK(nan_repeat.Validate().find("repeat_hold_ms") != std::string::npos);
  }
  KeyboardTwistConfig huge_repeat;
  huge_repeat.repeat_hold_ms = 1e18;
  CHECK(huge_repeat.Validate().find("60000") != std::string::npos);
  KeyboardTwistConfig huge_first;
  huge_first.first_press_hold_ms = 1e18;
  CHECK(names_field(huge_first.Validate(), "first_press_hold_ms", "1e+18"));
  KeyboardTwistConfig nan_limit;
  nan_limit.repeat_hold_ms = std::numeric_limits<double>::quiet_NaN();
  CHECK(nan_limit.Validate().find("finite") != std::string::npos);

  // The boundary pair is accepted: 50 ms repeat, and a first window equal to it.
  KeyboardTwistConfig boundary;
  boundary.repeat_hold_ms = 50.0;
  boundary.first_press_hold_ms = 50.0;
  CHECK(boundary.Validate().empty());
}

void CheckConstructorRefusal()
{
  KeyboardTwistConfig invalid;
  invalid.right_y = 1.5;
  bool refused = false;
  try {
    KeyboardTwistSource source(invalid);
    (void)source;
  } catch (const std::invalid_argument& error) {
    refused = true;
    CHECK(std::string(error.what()).find("right_y") != std::string::npos);
  }
  CHECK(refused);

  bool accepted = true;
  try {
    KeyboardTwistSource source(KeyboardTwistConfig{});
    CHECK(std::string(source.Name()) == "keyboard");
  } catch (...) {
    accepted = false;
  }
  CHECK(accepted);
}

void CheckReset()
{
  KeyboardTwistConfig cfg;
  cfg.forward_alias = true;
  KeyboardTwistSource source(cfg);
  const std::int64_t press = 3 * kMs;
  Send(&source, {0x1b, '[', 'A'}, press);
  CHECK(TwistIs(source.Latest(press), 0.5F, 0.0F, 0.0F));
  source.Reset("latch");
  // Zero at once, with no waiting for a deadline.
  CHECK(IsZero(source.Latest(press)));
  // A later press works, and it is a FIRST press again: it buys the full first window.
  Send(&source, {0x1b, '[', 'A'}, press + kMs);
  CHECK(TwistIs(source.Latest(press + kMs + 350 * kMs - 1), 0.5F, 0.0F, 0.0F));
  CHECK(IsZero(source.Latest(press + kMs + 350 * kMs)));
  // Reset also drops a pending escape prefix, so it cannot prefix the next keystroke.
  source.Reset("policy switch");
  source.OnByte(0x1b, press + 2 * kMs);
  CHECK(source.WantsByte(press + 2 * kMs));
  source.Reset("policy switch");
  CHECK(!source.WantsByte(press + 2 * kMs));
}

}  // namespace

int main()
{
  CheckZeroSource();
  CheckFirstPressWindow();
  CheckReleaseInsideFirstWindow();
  CheckRepeatExtends();
  CheckExpiredHoldIsAFreshPress();
  CheckStaleClock();
  CheckToggle();
  CheckArrowForms();
  CheckLoneEscape();
  CheckUnknownSequence();
  CheckForwardAlias();
  CheckValidate();
  CheckConstructorRefusal();
  CheckReset();

  std::printf("x2 twist command source tests: assertions=%d failures=%d\n", g_assertions,
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
