#pragma once

// The one seam for operator velocity intent: a twist-command message and the sources that produce
// it, with no ROS type and no ONNX type in the contract.
//
// Why the seam exists: "what velocity does the operator want" used to have several writers (a
// hardcoded zero in the velocity observation, a direction enum plus a speed inside the D5 lane).
// The rules this header serves:
//
//   * a source is the only writer of operator velocity intent.  A consumer reads `Latest()` and
//     keeps no velocity state of its own;
//   * a runner asks for a source (`PolicyRunner::NeedsTwistCommand()`); one that does not ask is
//     never handed one and never sees a message;
//   * one sample when no key is held is `(0,0,0)` with origin "zero" - a value, not an absence.  A
//     consumer therefore has no refusal path and no second age gate.
//
// The keyboard source below is an ADAPTER, not a parser of console policy: it owns the ANSI arrow
// byte protocol and the hold deadlines, and it knows nothing about the console, the config file or
// the runner that reads it.  Nothing here allocates, locks, logs or reads a clock in `Latest()`:
// the inference thread only loads atomics, so this seam can be read at any control rate.

#include <atomic>
#include <cstdint>
#include <string>

#include <Eigen/Dense>

namespace x2::d5
{

/// One velocity-command message, in the BASE frame: (lin_x, lin_y, ang_z) in m/s and rad/s.  The
/// base frame is the frame every velocity policy in this package was trained in, so a consumer
/// applies its own engagement frame on top and never re-expresses the sample.
struct TwistCommandSample
{
  Eigen::Vector3f twist{Eigen::Vector3f::Zero()};
  /// CLOCK_MONOTONIC receipt of the key event that produced the value, in nanoseconds.
  std::int64_t receipt_ns{0};
  /// Counts the accepted key events, so a consumer can tell a repeat from a new press.
  std::int64_t sequence{0};
  /// "zero" | "keyboard" | "topic".  A string literal with static storage, never a heap string.
  const char* origin{"zero"};
};

/// A consumer takes this interface and never a concrete source, so adding a source (a gamepad, a
/// topic) is a factory case, not a runner change.
class TwistCommandSource
{
 public:
  virtual ~TwistCommandSource() = default;

  virtual const char* Name() const = 0;

  /// The current intent, evaluated at `now_ns` (CLOCK_MONOTONIC).  It never refuses and never
  /// clears: an expired hold is a zero sample, which is the only thing a consumer has to handle.
  /// A non-positive timestamp means the caller's clock read failed, and that is also a zero sample:
  /// an unusable time must never keep a held intent alive.
  virtual TwistCommandSample Latest(std::int64_t now_ns) const = 0;

  /// Zero the intent at once, so a later key press works from the first-press window again.
  /// `reason` names the caller's cause for its own diagnostics; the seam does not interpret it.
  virtual void Reset(const char* reason) = 0;
};

/// The default source: always (0, 0, 0) with origin "zero".  A launch that configures this source
/// is byte-identical to a launch from before the seam existed.
class ZeroTwistSource final : public TwistCommandSource
{
 public:
  const char* Name() const override { return "zero"; }
  TwistCommandSample Latest(std::int64_t now_ns) const override;
  void Reset(const char* reason) override;
};

/// The largest |command| any X2 tennis export was trained with, plus 0.01 m/s of headroom so that
/// 0.500 cannot fail on a float round trip.  HACK: the controller cannot read the trained range
/// from an export (the exporter writes no command range), so this is a conservative ceiling and not
/// the real bound.  It is not per axis either: `left_y: 0.5` passes it and is still out of
/// distribution for these arms, which trained `lin_vel_y = [0.0, 0.0]`.
inline constexpr double kMaxSpeed = 0.51;

/// The keyboard adapter's capability declaration: a key produces exactly the value configured for
/// its axis, so a field set to 0.0 makes its key inert by configuration rather than by a special
/// case in the code.
struct KeyboardTwistConfig
{
  double forward_x{0.5};    ///< up arrow
  double backward_x{-0.5};  ///< down arrow
  double left_y{0.0};       ///< left arrow; 0.0 keeps a lateral command off the policy
  double right_y{0.0};      ///< right arrow
  /// No key-up event exists on a TTY.  A press buys this long hold; an auto-repeat press while a
  /// key is already down buys `repeat_hold_ms`.
  double first_press_hold_ms{350.0};
  double repeat_hold_ms{200.0};
  /// Bind `w` as an alias for the up arrow.  Off by default; `a` and `s` are console commands, `w`
  /// is free.
  bool forward_alias{false};
  /// One press sets the intent and the next press of the same key clears it, instead of the hold
  /// deadline.  The fallback for a terminal with key auto-repeat disabled.  A `latch` mode (a goal
  /// that survives release) is deliberately NOT implemented: hold semantics is the behaviour every
  /// consumer of this seam shares, and a latch would be a second, divergent one.
  bool toggle{false};

  /// "" when the block is usable; otherwise one sentence naming the field, the value and the limit.
  /// Called once at load, so a bad value fails the launch instead of silently saturating.
  std::string Validate() const;
};

/// The keyboard source: ANSI arrow bytes in, held intent out.
///
/// The console reads one byte per `select` wake, so an arrow arrives as three bytes.  The parser is
/// three states wide and needs no timer: a prefix that is not completed within 40 ms is dropped, so
/// a lone ESC (the first byte of no intent here, because the console cancels menus on Enter) never
/// swallows the keystroke after it.
///
///   IDLE          --0x1b-->           ESCAPE   --'[' or 'O'-->  SEQUENCE  --A/B/C/D--> emit, IDLE
///   ESCAPE/SEQUENCE --40 ms elapsed-->  drop, IDLE
///   SEQUENCE      --anything else-->   drop, IDLE     (an unknown final byte is not an arrow)
///
/// `OnByte` is called from the console thread only.  `Latest()` is called from the inference thread
/// and reads atomics only, so the two threads share no lock.
class KeyboardTwistSource final : public TwistCommandSource
{
 public:
  /// Refuses an invalid configuration by throwing `std::invalid_argument` with `Validate()`'s
  /// message: a source that cannot honour its own table must not exist.
  explicit KeyboardTwistSource(KeyboardTwistConfig cfg);

  const char* Name() const override { return "keyboard"; }
  TwistCommandSample Latest(std::int64_t now_ns) const override;
  void Reset(const char* reason) override;

  /// Feed one console byte.  `now_ns` is the reader's CLOCK_MONOTONIC stamp of the wake that read
  /// it, so both the sequence timeout and the hold deadline come from the caller's clock.
  void OnByte(char byte, std::int64_t now_ns);

  /// True only while a partial escape sequence is still pending AT `now_ns`.  A prefix older than
  /// the sequence timeout reports false, so the caller can stop forwarding bytes instead of
  /// swallowing the next keystroke into an escape sequence that has already expired.
  bool WantsByte(std::int64_t now_ns) const;

  const KeyboardTwistConfig& config() const { return config_; }

 private:
  /// The intent a press expresses.  The value it carries comes from the config, not from here.
  enum class Intent : int
  {
    kNone = 0,
    kForward,
    kBackward,
    kLeft,
    kRight,
  };

  enum class Parser : int
  {
    kIdle = 0,
    kEscape,
    kSequence,
  };

  static Intent ArrowIntent(unsigned char final_byte);
  Eigen::Vector3f TwistFor(Intent intent) const;
  void Emit(Intent intent, std::int64_t now_ns);

  const KeyboardTwistConfig config_;
  std::atomic<int> held_{static_cast<int>(Intent::kNone)};
  std::atomic<int> press_count_{0};
  std::atomic<std::int64_t> deadline_ns_{0};
  std::atomic<std::int64_t> receipt_ns_{0};
  std::atomic<std::int64_t> sequence_{0};
  std::atomic<int> parser_{static_cast<int>(Parser::kIdle)};
  std::atomic<std::int64_t> parser_deadline_ns_{0};
};

}  // namespace x2::d5
