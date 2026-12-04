# Plan — one twist-command source, consumed by every runner that asks for it

Status: **plan only.** Nothing is implemented, built, installed or flown.

Date: 2026-11-22 (+08). Supersedes two earlier drafts of this file: the first bolted a
`TeleopTwist` member onto the runtime's observation builder; the second made the keyboard an
adapter but still left the D5 lane writing its own velocity goal. This draft implements the
operator's rule.

## The rule

1. **The adapter is the only writer of operator velocity intent.** It reads key bytes and converts
   them into velocity-command messages. Nothing else sets a velocity goal.
2. **A runner decides whether it needs one.** A runner that needs a keyboard velocity must read it
   from the adapter. A runner that does not need one must not receive messages from the adapter at
   all — not a pointer, not a null check, not a zero.
3. **A runner that reads from the adapter must not keep its own velocity state.** The D5 lane
   currently does exactly that (`SetVelocityGuidanceDirection` stores a direction enum, and
   `WriteVelocityGuidance` multiplies it by `config.velocity_guidance_speed_mps`). That write path
   is deleted; the lane reads the intent instead.

## Why the D5 lane has to change

`diffusion_runtime.cc:1403-1437` builds the guidance goal from two private fields:

```
double unit[2]; VelocityGuidanceDirectionUnitVector(velocity_guidance_direction, unit);   // :1421
const double speed = config.velocity_guidance_speed_mps;                                  // :1429
const double goal_world[2] = { speed * R_yaw0 * unit };                                   // :1431-1433
```

and `DiffusionOwnerRuntime::SetVelocityGuidanceDirection` (`:2421-2441`) is the only writer. That
is a second, independent owner of "what velocity does the operator want", with its own keys,
its own units and its own evidence. Under the rule it must become a reader.

What stays in the lane (it is not velocity state, and it is already correct):

- the engagement frame latch `velocity_yaw0`, captured at the first guided request
  (`diffusion_runtime.cc:1425-1428`). The operator's intent is expressed in that frame, so a held
  goal does not rotate with the robot — the existing behaviour, preserved;
- the packer-frame conversion `g_ch = R_z(rebase.yaw)^T (g_w - rebase.linear_velocity)` (`:1441`);
- `strength`, `gradient_clip_norm`, `first_row`, `last_row`, the statistics lookup, the evidence.

What goes: the direction enum, `SetVelocityGuidanceDirection`, `VelocityGuidanceDirectionUnitVector`
(its key→direction table moves into the adapter), and `velocity_guidance_speed_mps` as a goal
magnitude. `speed_mps` survives only as the adapter's default forward speed.

## Architecture

```
                    ┌──────────────── keyboard (stdin, console thread) ───────────────┐
                    │  'w' byte(s)                                                   │
                    ▼                                                                │
          KeyboardTwistSource  ← the adapter: key events → command messages          │
                    │  TwistCommandSample { twist(base frame), receipt, seq, origin} │
                    │                                                                │
     ┌──────────────┴───────────────────────────────┐                                │
     │ NeedsTwistCommand() == true                  │ == false → not handed the      │
     ▼                                              │ source at all                  │
Velocity runners            D5 plan runners          │                                │
(StandingRunner; the        (diffusion / flow lane)  │                                │
 tennis family)                    │                │                                │
 obs[97:100] = twist        goal_world = R_yaw0·v    │                                │
     │                             │                │                                │
     └──────────► actor / denoiser ─┴────────────────┴──────────────► nothing        │
                    └───────────────────────────────────────────────────────────────┘
```

## The seam

`include/x2_rl_deploy_controller/twist_command_source.h` (new) — no ROS type, no ONNX type, no
concrete source:

```cpp
namespace x2::d5 {

struct TwistCommandSample
{
  Eigen::Vector3f twist{Eigen::Vector3f::Zero()};  // (lin_x, lin_y, ang_z), BASE frame, m/s, rad/s
  std::int64_t receipt_ns{0};    // CLOCK_MONOTONIC receipt of the key event
  std::int64_t sequence{0};
  const char* origin{"zero"};    // "zero" | "keyboard" | "topic"
};

/// One seam for operator velocity intent. A consumer takes this interface and never a concrete
/// source, so adding a source (a topic, a gamepad) is a factory case, not a runner change.
class TwistCommandSource
{
 public:
  virtual ~TwistCommandSource() = default;
  virtual const char* Name() const = 0;
  virtual TwistCommandSample Latest(std::int64_t now_ns) const = 0;  // never refuses, never clears
  virtual void Reset(const char* reason) = 0;
};
}
```

Sources: `ZeroTwistSource` (default; `source: zero` is byte-identical to today) and
`KeyboardTwistSource` (opt-in). `TopicTwistSource` (`geometry_msgs/msg/TwistStamped`, age-gated) is
the third, out of scope here but the seam exists for it.

## How "decides if it needs" is expressed

One virtual on the runner interface, default false, in `policy_runner.h`:

```cpp
  /// True when this runner consumes operator velocity intent. A runner that returns false is
  /// never handed a twist source and must behave exactly as before one existed.
  virtual bool NeedsTwistCommand() const { return false; }
```

| Runner | `NeedsTwistCommand()` | Reads as | Private velocity state today |
|---|---|---|---|
| `StandingRunner` (velocity; the tennis family is built from it) | **true** | `AdapterObsContext.command` → `obs[97:100]` | none — it was hardcoded zero |
| D5 plan runner (`DiffusionRunner` / flow) | **true** | guidance goal, engagement frame, world | **direction enum + `speed_mps`** — deleted |
| `TrackingRunner` | false | — | — |
| `VendorRunner` (151-wide) | false | — | — |
| `JointDefaultRunner` | false | — | — |

Injector, in one place (`ConfigurePolicyManager`, or beside it):

```cpp
SourceRunnerOptions options = ...;
if (runner->NeedsTwistCommand()) options.command_source = twist_source_;  // shared_ptr
```

That single `if` is the whole opt-in mechanism. There is no registry, no broadcast, no callback a
runner could forget to remove, and no way for a non-needing runner to see a message: it has no
handle to the source and no code that reads one.

The manifest records the outcome per runner — `command.consumer.<runner_id> = true|false` plus
`command.source = zero|keyboard|topic` — so a log proves which runner consumed the command and
which was simply not offered it.

## Consumption A — velocity runners

`SourceRunnerBase::BuildObservation` already receives an `AdapterObsContext` and calls the adapter.
The change is two lines, and only where a source was injected:

```cpp
AdapterObsContext local = context;
if (command_source_) local.command = command_source_->Latest(NowNs()).twist;
```

Then `VelocityAdapter::BuildObservation` (`velocity_adapter.cc:110-111`) writes it into the
observation. No adapter change, no ONNX change, no layout change, and `BuildManagerObservation` —
already over its recorded size — does not grow.

## Consumption B — the D5 lane

`WriteVelocityGuidance` reads the sample instead of the enum:

```
1. sample = source->Latest(now)                 // base-frame intent, zero when no key is held
2. if (!has_velocity_yaw0 and sample is non-zero): velocity_yaw0 = rebase.yaw   (unchanged rule)
3. goal_world = R_z(velocity_yaw0) * (sample.lin_x, sample.lin_y)               (frame preserved)
4. goal_ch    = R_z(rebase.yaw)^T (goal_world - rebase.linear_velocity)         (unchanged)
5. magnitude comes from the sample; the lane keeps no goal of its own
```

Consequences to state plainly, because they change a shipped behaviour:

- **Hold to move.** Today a direction key latches and the goal stays until another key is pressed.
  Reading a held sample makes the goal zero on release. That is the same semantics as the velocity
  runners, which is the point of a unified feature. A `latch` mode can be kept as an adapter option
  if the operator wants the old behaviour; default `hold`.
- **All four directions survive, because the key map is the arrow keys** (see below). The lane's
  forward/back/left/right goals are fed by ↑ ↓ ← →, so deleting the enum costs no capability.
- **The key collision disappears.** The arrows collide with nothing in the console: `a` stays the
  arm prefix, `s` stays status, and the reference menus cancel on Enter, not ESC
  (`runtime_policy_logic.cc:200-201`). `RouteVelocityGuidanceConsoleKey` and the `a+9` guard are
  deleted with the enum.

## The keyboard adapter

### Keys: the arrow keys

WASD is not available — `a` is the arm prefix for `a+3..a+9` and `a+t`, and `s` prints status — so
the map is the arrows, which is the same four-direction layout every game uses and collides with
nothing. **The value each key produces comes from the config**, not from the code:

| Key | Sequence | Sample field | Configured value (default) |
|---|---|---|---|
| ↑ | `ESC [ A`, `ESC O A` | `lin_x` | `velocities.forward_x: 0.5` |
| ↓ | `ESC [ B`, `ESC O B` | `lin_x` | `velocities.backward_x: -0.5` |
| ← | `ESC [ D`, `ESC O D` | `lin_y` | `velocities.left_y: 0.0` |
| → | `ESC [ C`, `ESC O C` | `lin_y` | `velocities.right_y: 0.0` |

`w` may be bound as an alias for ↑ (`keys.forward_alias: true`, default false); it is free now that
the guidance keys are deleted.

**The config is the capability declaration.** The adapter converts a held key into exactly the
value the table holds, so a key configured to `0.0` produces a `0.0` sample — the policy receives
`lin_y = 0.000`, the value it was trained on. There is no refusal path, no special case and no clamp
in a consumer: `←` and `→` are inert by configuration, and one console line plus one evidence event
say so the first time they are pressed in an engagement, so the operator is not left guessing why
the key does nothing.

Why `left_y` and `right_y` default to `0.0`: the S14 config fetched from `ra-m6w-kd7-s7` declares
`lin_vel_y: [0.0, 0.0]`. These arms have only ever seen zero lateral command, so lateral is out of
distribution for them. Setting `left_y: 0.5` later is a config edit, not a code change — and because
the table is unified, that edit feeds every consumer at once (see "Consequences").

### Byte-level protocol

An arrow is **three bytes** (`0x1b`, `[` or `O`, `A`..`D`), and the console reads one byte per
`select` wake (`hardware_console.cc:485-497`). The adapter therefore owns a three-state parser:

```
IDLE   --0x1b--> ESC --'[' or 'O'--> CSI --A/B/C/D--> emit intent, back to IDLE
                     \--anything else--> drop the two bytes, back to IDLE
ESC    --timeout 40 ms--> drop (a lone ESC is not an intent)
CSI    --timeout 40 ms--> drop
```

The timeout matters: a bare `0x1b` must not swallow the next keystroke. The console does not use ESC
anywhere (menus cancel on Enter), so nothing regresses by consuming it here. The parser is ticked on
every `select` wake as well as on every byte, so an abandoned ESC is cleared even if no further key
arrives; the 200 ms wake is longer than the 40 ms timeout but that costs only latency on a state
that is already being discarded.

**`HandleKey` routing.** One line, and it must not be an inline body: `HandleKey` is 119 lines
against a 120-line limit and is deliberately not allowlisted. `if (TwistByteFromConsole(ch)) return;`
where the helper owns the `enabled`/family/latch checks and forwards the byte, keeps the parser
where it belongs — in the adapter, not in the console.

### Hold semantics

No key-up event exists on a TTY. Holding a key gives one press then auto-repeat every ~30–40 ms
after an initial 250–660 ms delay; release gives silence. Arrow keys repeat exactly like letters, so
the same deadline state machine applies — output is a pure function of state and time, evaluated at
read, with no thread and no timer:

```
OnKey(intent, now):  press_count == 0 → deadline = now + first_press_hold_ms
                     else             → deadline = now + repeat_hold_ms
Latest(now):         twist = now < deadline ? held_intent : (0,0,0)
```

One atomic deadline, one atomic count, one atomic intent index. The inference thread only reads them.

**Cost, as a number.** A release inside the first-press window is noticed only at expiry: worst
case `first_press_hold_ms` 350 ms × 0.5 m/s = **0.175 m** of extra travel. If the operator's
terminal keeps the common 660 ms repeat delay, the same window instead produces a ~0.31 s drop at
the start of a hold. Tuning the terminal to ≤300 ms makes it right in both directions.
`mode: toggle` is the fallback when autorepeat is disabled.

Defaults: `source zero`, `forward_x 0.5`, `backward_x -0.5`, `left_y 0.0`, `right_y 0.0`,
`first_press_hold_ms 350`, `repeat_hold_ms 200`, `mode hold`, `forward_alias false`.

Validation, at load, once: every value finite and `|v| <= kMaxSpeed` (`0.51`, see "The speed bound:
a declared hack") — a violation fails the launch naming the field, the value and the limit; a
`source: keyboard` block whose four values are all zero is refused as a misconfiguration;
`observe_only` refuses `source: keyboard` outright.

## The speed bound: a declared hack

The controller has **no** data-derived source for the trained range, and this change does not build
one. The operator's decision is a constant and a load-time assertion:

```cpp
// The largest |command| any X2 tennis export was trained with, plus 0.01 m/s of headroom so that
// 0.500 cannot fail on a float round trip. HACK: the controller cannot read the trained range from
// an export (see "Deferred" below), so this is a conservative ceiling, not the real bound.
constexpr double kMaxSpeed = 0.51;
```

At config load, in the `command.twist` parser, once:

```
for each of forward_x, backward_x, left_y, right_y:
    refuse unless std::isfinite(v) && std::abs(v) <= kMaxSpeed
```

Refusing means the launch fails with a message naming the field, the value and the limit — an
assertion, not a warning. `source: keyboard` with all four values zero is refused as a
misconfiguration, and `observe_only` refuses `source: keyboard` outright.

**What the hack does not know**, stated so nobody reads more into it than it says:

- it is not per axis. `left_y: 0.5` passes the check and is still out of distribution, because these
  arms trained `lin_vel_y = [0.0, 0.0]`. Only the default `0.0` keeps that honest.
- it is not per export. A future policy trained to 1.0 m/s would be refused until the constant is
  edited — deliberate, since a silent widening is the failure mode this guards.
- it does not constrain a topic source. A future `TopicTwistSource` must clamp or refuse against the
  same constant before it hands out a sample; the check lives where the value is produced, not only
  in the config parser.

The value 0.51 is 0.5 — the largest `lin_vel_x` in the S14 configs (`ra-m6w-kd7-s7`,
`ra-m6w-p4-s7`, both fetched and read) — plus a 0.01 m/s margin.

## Deferred: the proper bound

Recorded here so the hack does not become permanent by accident. The controller cannot read the
trained range because the export does not carry it: `get_base_metadata`
(`mjlab/src/mjlab/rl/exporter_utils.py:146-172`) writes `command_names: ["twist"]` and nothing about
ranges, and the controller's eight required keys (`policy_adapter.cc:8-17`) have none either.

The proper fix, when it is worth doing:

1. `get_base_metadata` writes `command_ranges = "-0.5,0.5,0.0,0.0,0.0,0.0"` (`lin_x` min,max,
   `lin_y` min,max, `ang_z` min,max) and `command_ranges_source = run_params|task_registry`, from
   `<run_dir>/params/env.yaml` when present, else
   `load_env_cfg(task).commands["twist"].ranges` — both verified to carry the numbers
   `(-0.5, 0.5), (0.0, 0.0), (0.0, 0.0)`.
2. `export_x2_tennis_juggle_onnx.py` requires the key, so no new export ships without it.
3. The controller parses it as an **optional** key and checks each value against its own axis. Unknown
   metadata keys are already ignored rather than rejected, so old files still load.

Then `kMaxSpeed` becomes the fallback for exports that do not declare bounds, and `lin_vel_y = (0,0)`
becomes a machine fact instead of a comment. Not part of this change.

## Contracts

| Question | Answer here | Contrast |
|---|---|---|
| A sample when no key is held | `(0,0,0)`, `origin "zero"` | it is a value, not an absence |
| May a consumer refuse to engage without a command? | **No.** A configured keyboard source that was never pressed must not block `a+t` | the ball seam refuses engagement without an estimate |
| Stale command | the adapter's own deadline returns zero; consumers apply no second gate | the ball seam has no age limit, deliberately |
| Who may write the intent | the adapter only | the D5 lane loses its writer |
| What a non-consumer sees | nothing | — |

## Consequences of one unified table

1. **A configured zero is a real zero, everywhere.** ← / → with `left_y: 0.0` give the velocity
   runners `lin_y = 0.000` and give D5 a zero lateral goal. Both are what the deployed policies
   expect, and neither needs an exception.
2. **Enabling lateral is one edit that reaches every consumer.** Setting `left_y: 0.5` feeds the
   velocity runners *and* D5, because there is one writer and one table. That coupling is the point
   of the unified feature, and it is also why the default is `0.0` until a laterally-trained policy
   exists. A per-consumer override would be a second writer and is rejected.
3. **One ceiling guards all four values.** `kMaxSpeed = 0.51` is a declared hack: it catches a
   typo (5.0) and it cannot tell that `left_y: 0.5` is out of distribution for these arms. See
   "The speed bound" and "Deferred".


## Reset matrix (the source reads zero after each)

Latched damping (`0`, `1`, `terminal_lost`, any safety latch) · `JOINT_DEFAULT` (`2`) · disengage ·
policy switch (`a+3 ↔ a+4`, `a+t`) · rescue handover · `sensor_stale` latch · `observe_only` (the
keyboard source is refused at load). **Ball lost mid-juggle is not a reset**: walking while
juggling is the trained condition.

## Wiring

| Step | File | Change | Constraint |
|---|---|---|---|
| 1 | `twist_command_source.h/.cc` (new) | seam, `ZeroTwistSource`, `KeyboardTwistSource` with the three-state ANSI parser, `MakeTwistCommandSource` | new files, under the limits, no allowlist entry |
| 2 | `policy_runner.h` | `NeedsTwistCommand()` default false | one virtual |
| 3 | `source_runners.h/.cc` | `SourceRunnerOptions.command_source`; store; apply in `BuildObservation`; `NeedsTwistCommand()` true on `StandingRunner` | +2 lines in one function |
| 4 | `hardware_config.h` + a new `hardware_config_twist.cc` | `command.twist` block; parse and validate in its own unit, as `hardware_config_ball.cc` did | `hardware_config.cc` is 1234 lines, already over 1200 |
| 5 | `hardware_adoption.cc` | build the source once through the factory; inject it only where `NeedsTwistCommand()`; manifest fields | `ConfigurePolicyManager` is allowlisted at 434 |
| 6 | `diffusion_runtime.cc` | `WriteVelocityGuidance` reads the sample; delete the enum write path and `speed_mps` goal use | `DiffusionOwnerRuntime::Step` is allowlisted at 322 |
| 7 | `hardware_diffusion_host.cc`, `hardware_console.cc` | delete the direction keys and `SetVelocityGuidanceDirection`; `HandleKey` gains one routing line `if (TwistByteFromConsole(ch)) return;` (helper, because `HandleKey` is 119 of a 120-line limit and is not allowlisted) | must extract |
| 8 | `hardware_evidence.cc` | `command.source`, `command.consumer.*`, one event per change | small |

## Constraints this working tree imposes (checked, not assumed)

1. **Another editor is active in the controller**: 21 files modified, +820 lines, including
   `hardware_config.cc`, `hardware_observation.cc`, `hardware_runtime.cc`, `main.cc` and tests.
   Steps 4–8 land in files that session is touching. Coordinate ownership, or land steps 1–3 first
   (two new files plus one header) and wait.
2. **The structure check already fails**, on records that predate this plan: `hardware_config.cc`
   1234 (over 1200, not allowlisted), `hardware_runtime.cc` 1564 vs recorded 1542,
   `LoadHardwareConfigBase` 960 vs 924, `BuildManagerObservation` 251 vs 241,
   `ConstructRuntime` 469 vs 453. The gate here is **no new violation**, reported as a delta.
3. New files stay inside 1200 lines and 120 lines per function, with no new allowlist entry.

## Tests

1. `tests/twist_command_source_tests.cc` (new): fake clock; first press → `forward_x`; repeat at
   +40 ms keeps it past the first window; silence → 0 at the deadline and not before; release inside
   the first window → 0 only at expiry; `Reset` → 0 at once and a later press works; toggle mode.
2. **Config-driven value assertion**: with `left_y: 0.0`, holding ← yields `lin_y == 0.0` exactly and
   observation bytes identical to no key held; with `left_y: 0.25` the same key yields `0.25`; each of
   the four fields at `0.51` is accepted, at `0.52` is refused with a message naming the field,
   `nan`/`inf` are refused; an all-zero keyboard block is refused.
3. **Opt-in assertion**: a runner with `NeedsTwistCommand() == false` produces observation bytes
   identical to the pre-change binary while the source is present and holding 0.5. This is the test
   that enforces "must not take messages".
4. **Single-writer assertion**: with the source at zero, the D5 goal is zero, and no console state
   can produce a non-zero goal. The enum is deleted, so this is a compile-time absence plus the
   behavioural test.
5. Config tests: block parses; each invalid value is refused naming its field; `observe_only` +
   `keyboard` is refused.
6. PTY end-to-end: run under a pseudo-terminal, write the ↑ sequence (`0x1b [ A`) every 40 ms,
   assert the velocity runner's `obs97` is `forward_x`; stop writing; assert 0.000 within one tick of
   the deadline; write ← with `left_y: 0.0` and assert `obs98` stays 0.000.
7. Structure check delta empty; full CTest suite green with the count reported.

## Rollout

| Stage | Action | Pass criterion |
|---|---|---|
| 1 | steps 1–3 + tests 1–3 | green; non-consumer bytes identical; structure delta empty |
| 2 | steps 4–8 behind `source: zero` | `--check-config` PASS, help/status lines present, `source: zero` output byte-identical to today, D5 guidance still bit-identical with `strength 0` |
| 3 | **sim2sim**, `./start_harness.sh --tennis`, `a+t`, hold `w` | `obs97` 0.500 held, 0.000 within 20 ms of release, no latch, no fall |
| 4 | `.162`, standing, tap and hold `w` | walks forward, stops on release; **no 5.9 Hz leg ring**; waist off the rail |
| 5 | `.162`, juggle with `w` held | contacts recorded; ring RMS and waist saturation compared with the zero-command runs in `TENNIS-HARDWARE-TESTS.md` |

Stage 5 also produces the non-zero-command lane the branch probe has been missing. Install is not
switch; none of this authorises a hardware run.

## Risks

| Risk | Effect | Mitigation |
|---|---|---|
| D5 loses lateral goals | — | **resolved**: the arrows feed all four directions |
| `left_y`/`right_y` set above zero | lateral command reaches a policy trained with lateral at zero | **not caught** by `kMaxSpeed` (it is not per axis); only the default `0.0` and the console line per engagement |
| A configured zero axis looks like a broken key | operator presses → and sees nothing | one console line and one evidence event per engagement name the configured value |
| Concurrent editor in the same files | conflicting edits | coordinate first; land `NeedsTwistCommand` + the seam before touching D5 |
| A stray ESC eats the next keystroke | one lost command | 40 ms ESC timeout; a lone ESC is dropped, never consumed as an intent |
| A terminal sends a sequence form the parser does not know | that arrow does nothing | `ESC [` and `ESC O` both accepted; unknown bytes dropped with one log line; the hex is recorded in the evidence so the form can be added |
| D5 latch → hold semantics change | goals end on release | `mode: latch` adapter option; default `hold` |
| 0.5 m/s is the trained maximum | boundary behaviour | also run 0.25 |
| Walking changes ball/racket geometry | juggling fails for an unrelated reason | score contacts and apex beside the ring |

## Open questions for the operator

1. D5 `hold` (default here) or keep `latch` for the D5 lane only?
2. `first_press_hold_ms 350` / `repeat_hold_ms 200`, or tighter with your terminal tuned?
3. Land steps 1–3 now (new files plus one header) and leave the shared files to the other session
   until it commits?

## Out of scope

- Yaw-rate command. Lateral command is in scope only through the adapter's key map.
- Any change to the ONNX contract, the observation layout, or the reward.
- Retraining. An autonomous ball-seeking velocity.
