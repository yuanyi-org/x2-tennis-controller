# Handover: `sensor_stale` latch caused by an executor stall, not a silent IMU

Date: 2026-10-28 (+08). Scope: one robot run, one latch. No fix is claimed and no code changed.
Read `SENSOR-WATCHDOG-DIAGNOSTICS.md` and `RECEIVE-STALL-DEBUG.md` first: they describe the
diagnostic line and the `X2_RECEIVE_DEBUG=1` probe that this handover relies on.

## 1. The event

| item | value |
|---|---|
| console line | `[safety] LATCH: sensor_stale (torso_imu silent for 101 ms (limit 100 ms))` |
| time | 2026-10-28 17:47:46 (+08) |
| robot | `agi@172.21.204.236` (aarch64, Ubuntu 22.04.5) |
| bundle | `~/xyfff/x2-policy-20261028-150307-68a0f67-dirty-caf17c38` |
| config | `config/hardware/x2_tennis_hardware.yaml`, `launch_mode: hardware` |
| mode | command mode from startup, `DAMPING` at the latch |
| evidence | `bin/logs/hardware_runs/events_20261028T094744Z.jsonl` (29 events, 1 latch, `t=1793180866.633`) |

The run reached command mode, stayed in DAMPING, and latched 2.4 s later. The ball publisher was
not running in this run (`ball_observation_unavailable` once per second), which is unrelated.

## 2. What the latch snapshot shows

The at-latch `receive_diagnostics` record, per topic:

| topic | last entry age | max entry gap | max lock wait | max callback | in flight |
|---|---|---|---|---|---|
| arm | 100.4 ms | 8.6 ms | 63 µs | 112 µs | 0 |
| head | 102.4 ms | 9.8 ms | 54 µs | 55 µs | 0 |
| leg | 100.5 ms | 8.7 ms | 44 µs | 136 µs | 0 |
| waist | 100.4 ms | 8.7 ms | 32 µs | 72 µs | 0 |
| torso_imu | 101.5 ms | 9.8 ms | 116 µs | 217 µs | 0 |
| chest_imu | 99.7 ms | 9.9 ms | 125 µs | 126 µs | 0 |

Read this carefully, because it looks contradictory and is not:

- `max entry gap` only updates when the **next** callback enters. A stall that is still in progress
  therefore shows a small maximum and a large last-entry age. Both columns are correct at once.
- The next 1 Hz record, at +0.55 s, shows `gap_us` maximum **336.4 ms**. The stall started about
  100 ms before the latch and lasted about **336 ms**.
- The callback counters agree: 173 entries in 448 ms is 500 Hz minus a 100 ms hole.
- All seven subscriptions stopped at the same instant. `in_flight` is 0 everywhere, so no callback
  was stuck inside.

Conclusion within this evidence: the single-threaded executor (`rclcpp::spin`) serviced no callback
for about 336 ms. The control loop kept its 500 Hz cadence (no `loop_gap` latch fired, and the 1 Hz
evidence lines continued), so the process was not frozen.

## 3. Ruled out

| candidate | how it is excluded |
|---|---|
| publisher silent | separate measurement, see §4 |
| heavy work in the callback | `max callback duration` ≤ 217 µs on every topic |
| long message queue | `in_flight` 0, and a queue does not stop the *entry* timestamp |
| sensor-mutex contention | `max lock wait` ≤ 125 µs |
| regression from the tennis commits | commit audit, see §5 |

## 4. Publisher health (measured, not during the latch window)

Measured on the same robot after the run, subscribing BEST_EFFORT as the controller does:

| measurement | value |
|---|---|
| `/aima/hal/imu/torso/state` | 12 467 messages in 24.93 s = **500.1 Hz** |
| inter-arrival gap | mean 2.00 ms, max **11.3 ms** |
| gaps > 20 ms | **0** |
| header-stamp cadence | max gap **2.2 ms** |

Scope: this shows the topic and the transport are healthy under the same conditions. It does not
prove the stream was continuous during the latch window itself. The latch snapshot's `stamp=ok` and
`source_stamp_delta` of 2 ms support continuity but are not a continuous recording.

## 5. Commit audit

The callback, safety and diagnostics modules did not change during the tennis work:

- the only tennis-era commit that touches controller source is `ff83791`, which added
  `joint_default.pose_source: config` and the 31-joint pose map (pose parsing only);
- `hardware_io.cc` and `safety_supervisor.cc` were last modified on 2026-10-17 (`ad78471`, a refactor);
- no uncommitted change sits in that directory;
- `sensor_timeout_ms: 100` appears in every hardware and simulator config, old and new. It is not a
  tennis value.

Why this had not been seen recently: `CheckSensors` skips every group unless `command_mode` is true
(`hardware_runtime.cc:1339`, `safety_supervisor.cc:102`). An `--observe-only` run can never raise
`sensor_stale`. This run was `--hardware` and stayed in command-mode DAMPING.

## 6. Open question

Two candidates remain, and this evidence does not separate them:

1. **Middleware stall.** The executor thread was blocked in the Fast DDS wait and did not wake
   although samples were arriving. PC2 has Fast DDS only.
2. **Scheduling starvation.** That one thread was off-CPU for 336 ms while other threads of the same
   process kept running.

Separating them needs per-thread tracing during a repro: `X2_RECEIVE_DEBUG=1` for the per-phase
probe, plus `perf sched` or ftrace on the Jetson. Not done.

## 7. Candidate repairs (none applied, none validated)

| option | effect | cost |
|---|---|---|
| put the sensor callbacks in their own callback group on a multi-threaded executor | IMU ingestion cannot be starved by anything else on that thread | touches the safety path, needs re-validation |
| debounce the latch over a window, as the tilt watchdog already does with `tilt_sustain_ms: 500` | one 336 ms hiccup stops nothing; a real dead sensor still latches | keeps the 100 ms threshold, changes latch semantics |
| raise `sensor_timeout_ms` to about 400 ms | simplest | weakens the net for a genuine failure; do not do this first |

## 8. What not to repeat

- Do not raise the timeout before the stall is attributed. The data says the threshold is reachable
  and the thread stalled; it does not say the threshold is wrong.
- Do not read `max entry gap` without `last entry age`. Alone, it hides an in-progress stall.
- Do not treat a latch snapshot as the cause. The snapshot is taken after the decision.

## 9. Next action

Reproduce in command mode with `X2_RECEIVE_DEBUG=1`, capture `perf sched` for the same window, and
decide between §6.1 and §6.2. This needs robot time and the harness, so it needs the operator.
Any change to the safety path or the executor needs owner approval before it is written.
