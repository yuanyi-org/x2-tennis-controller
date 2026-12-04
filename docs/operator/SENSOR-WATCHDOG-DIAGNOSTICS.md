# Sensor watchdog receive-path diagnostics — operator notes

Date: 2026-10-12 (+08). Scope: local software change on `x2_docker` baseline `140d787`.
Status: software only. No robot validation is claimed. The scope of every value below is
the controller process log.

## 1. What the controller does now

The controller prints one receive-path diagnostic line per second. It also captures one
snapshot of the same values at the safety latch and writes it once.

The line answers one question. Did the HAL callback run and then stall, or did the
callback never run? The watchdog alone cannot answer this question.

Three things did not change:

- the 100 ms critical sensor timeout and every sensor group class,
- the safety decision, the stop priority and the latch,
- the sensor values and the message-header provenance.

The diagnostics are evidence. They are not a safety decision.

## 1a. The watchdogs run only while a command is being issued

Added 2026-11-07. The sensor, loop-gap and joy watchdogs evaluate only in a mode that
commands a target: `JOINT_DEFAULT_TRANSITION`, `JOINT_DEFAULT_HOLD`, `RL_BLEND` and
`RL_ACTIVE`. In `DAMPING` (the start state), `LATCHED_DAMPING` and `OBSERVE_ONLY` nothing is
commanded, so a stale sample or a scheduling freeze cannot make the robot move. A latch
there only aborts a run that has not started.

The gate is re-evaluated every cycle, so the first cycle after a command mode is entered
checks the ages as they are at that moment. A stream that is genuinely dead then still
latches at once. A loop gap measured while nothing was commanded is discarded, so entering
a command mode does not fire on a freeze that happened earlier.

Reason: measured on 2026-11-07 on the PC2 at 172.21.204.234, observe-only, 8 CPUs at load
15.8. The process received no CPU for 340 ms at about 3.2 s after start. All six HAL streams
stopped together and the 100 ms sensor watchdog latched `sensor_stale` in four separate
runs on 2026-11-06 at 172.21.204.162, each 1.0 to 2.3 s after start. See
`docs/reports/REPORT-sensor-stale.md`.

The tilt watchdog is narrower and unchanged: it latches only in the RL modes, because a
large sustained tilt is legitimate during joint-default rigging.

## 2. Sensor groups are registered before the threads start

The runtime registers six sensor groups before it creates the subscriptions and the
worker threads: `arm`, `head`, `leg`, `waist`, `torso_imu`, `chest_imu`.

A registered group starts unarmed. It has no sample and no timestamp. The watchdog skips
an unarmed group. So registration can never arm a group or time it out.

`chest_imu` stays unarmed until the chest IMU actually arrives and a loaded policy needs
it. A robot that never publishes the chest topic is not latched by it.

Registration fixes the check order: arm, head, leg, waist, pelvis IMU, then chest IMU.
The first checked critical stale group supplies the latch detail. It need not be the only stale group.

## 3. The 1 Hz diagnostic line

The line is **not** printed on the console. It is written to the run evidence file as one
`receive_diagnostics` event per second, in `events_<run>.jsonl`. The detail field holds the
line exactly as shown here:

```
now_us=1700000000000 src_us=1791775669546000 emit_lag_us=1 | arm[cb=12500 done=12500 in_flight=0 entry_us=1500 entry_at=1699999998500 done_at=1699999998600 recv_us=1400 gap_us=2000/4300 lock_us=0/180 dur_us=100/210 sdelta_us=2000 stamp=ok age_us=1400] | head[...] | leg[...] | waist[...] | torso_imu[...] | chest_imu[...] | joy[...]
```

A console prefix used to precede this text. One ~1.4 kB line per second made an interactive
console unusable, so the periodic record now goes to the evidence file only. Only the latch
record still prints, once, as a warning.

One line holds one record per topic. The records come from one snapshot, so they all
describe the same instant. That instant is `now_us`.

Line-level fields:

| Field | Meaning | Domain |
| --- | --- | --- |
| `now_us` | the sampled monotonic instant. `entry_us` and `recv_us` use it; `entry_at` and `done_at` use the same clock. | receive clock |
| `src_us` | the header clock read at the same capture. Header ages use it. | header clock |
| `emit_lag_us` | time between the sampled instant and this emission. Small for the 1 Hz line. Larger for a latch record, which is written after the damping dispatch. | receive clock |

Per-topic fields:

| Field | Meaning | Domain |
| --- | --- | --- |
| `cb` | callbacks entered, cumulative since process start | count |
| `done` | samples committed, cumulative since process start | count |
| `in_flight` | `cb - done`; above 0 means a callback is inside now | count |
| `entry_us` | age of the last callback entry, against `now_us` | receive clock |
| `entry_at` | absolute time of the last callback entry, same clock as `now_us` | receive clock |
| `done_at` | absolute time of the last committed sample, same clock as `now_us` | receive clock |
| `recv_us` | age of the last committed sample, against `now_us` | receive clock |
| `gap_us=last/max` | time between the last two callback entries, and the largest seen | receive clock |
| `lock_us=last/max` | wait for the sensor mutex, last and largest | receive clock |
| `dur_us=last/max` | callback entry to commit, last and largest | receive clock |
| `sdelta_us` | last usable header stamp minus the previous one: the publisher's own cadence | header clock |
| `stamp` | state of the last committed header stamp | see below |
| `age_us` | age of the last committed header stamp, against `src_us` | header clock |

`stamp` has five values: `no-sample` (nothing committed yet), `missing` (the sample has no
usable stamp), `ok` (a stamp exists and `age_us` is valid), `future` (the stamp is ahead of
the controller clock), `unknown` (a stamp exists but no source clock was available).

### Read the sentinel and the saturation correctly

- `-1` means "not available" for monotonic ages and header age. For example `recv_us=-1` means no committed sample or no supplied clock.
- `sdelta_us` is signed. A negative value can indicate a header-clock backstep; zero can indicate a duplicate stamp.
  Its initial unavailable value is also `-1`. A one-microsecond backstep therefore has the same value.
  This field alone cannot separate those cases.
- `entry_us` and `recv_us` are saturated at 0. A printed `0` means the recorded event is at
  or after the sampled instant `now_us`: a commit or an entry landed between the clock read
  and the copy of the topic state. A saturated `0` is an available value, not the sentinel.
- To separate a true `0` from a saturated `0`, compare `now_us` with `done_at` (or
  `entry_at`). A saturated age shows `done_at > now_us`.
- A `future`, `missing` or `unknown` stamp never reports a plausible age: it reports `-1`.

### Read the maxima correctly

The `max` columns are process-lifetime and they are not paired with a time. A later fast
callback does not reset them, and one early spike stays the maximum for the rest of the
process. Use `last` for the state now, and `max` only as "the worst seen so far in this
process". `entry_at`, `done_at` and `now_us` show which instant is being described.

### The watchdog timestamp is not the receipt age

The watchdog records its sensor age at callback ENTRY, before the sensor mutex. The
diagnostic `recv_us` is measured from the COMMIT, after the write. So `recv_us` is less
than or equal to the watchdog age that the same sample would produce; the difference is
the callback duration, which includes the lock wait. Do not read `recv_us` as the watchdog age.

## 4. The latch record

A sensor latch triggers capture immediately after the sensor check, before the tilt watchdog reads the sensor mutex.
The snapshot has its own printed capture time. A callback can still commit between the check and the capture.
The snapshot is not an atomic copy of the safety decision.

The latch record is written once, after the damping dispatch.
The latch-record path performs no formatting or output before that dispatch.
The separate periodic 1 Hz line remains at the start of the control iteration. It still formats
its line there and appends it to the evidence buffer; it no longer writes to the console. That
work is not measured, and it can delay later watchdog checks in that iteration.
`emit_lag_us` states capture-to-emission delay, not latch-to-capture delay.

Joy, tilt, action, and loop-gap latches use the next-iteration capture.
Latches from the inference or keyboard thread use the same fallback.
These records can describe recovered sensor input after the original latch.

The latch record still prints, once, as a warning:

```
receive diagnostics at latch: now_us=... src_us=... emit_lag_us=... | arm[...] | ... | joy[...]
```

The controller also writes the same complete line to the evidence event stream as one
`receive_diagnostics` event. The event is written once per process, and the line has no
length limit: every topic, `torso_imu`, `chest_imu` and `joy` included, survives in
`events_<run>.jsonl`.

## 5. Read the line: quick triage

| Observation | Reading |
| --- | --- |
| `in_flight` above 0 and `entry_us` grows | A callback entered and did not commit. `entry_us` is how long it has been inside. `lock_us` and `dur_us` stay frozen at their last committed values while it is stuck. |
| `in_flight` above 0 and `recv_us` grows | The last committed sample ages. Together with the row above this separates "a callback is inside now" from "the last sample is old". |
| `lock_us` grows | Another holder of the sensor mutex is slow. |
| `dur_us` grows, `lock_us` is small | The callback body is slow. The sensor mutex is not the cause. |
| `gap_us` grows, `recv_us` stays small | Callback entries are spaced out. This does NOT by itself say whether the publisher is slow or the delivery/executor path is delayed: the topic may be published late, or the message may wait in the executor. Compare `sdelta_us` (the publisher's own cadence) and the other topics to tell the two apart. |
| `age_us` grows (`stamp=ok`) | The last header stamp is old against `src_us`. This can come from a late publisher, a publisher backlog, or a clock difference between the publisher and this controller. It is not a publisher-only statement. Read `stamp=future` as a clock difference. |
| `sdelta_us` far above `gap_us` | Header stamps are spaced farther apart than callback entries. Compare more samples; this alone does not establish sample age or cause. |
| `stamp=future` | The publisher clock is ahead of the controller clock. Header ages are not usable. |

The line is bounded at 1 Hz. It never logs per message. The latch record is bounded at one
per process. No value on this path changes a sensor value or a watchdog decision.

Evidence events are buffered in memory and written when the run finalizes. A hard kill that
skips finalization loses the buffered 1 Hz records as well as the latch record. This is the
same behavior as every other evidence event, and it is not a change in this path.

## 6. Non-critical staleness events

Upper-body groups are declared non-critical. The controller reports their staleness as
evidence and never latches on it. Two events use group names only, one per transition:

- `sensor_stale_report` — a non-critical group became stale. The detail holds the measured
  ages at that transition.
- `sensor_stale_clear` — no non-critical group is stale any more.

The ages grow every control cycle, so comparing them would write one event per control
cycle. Only the set of stale group names is compared. A steady stale condition therefore
writes one event, not 500 per second.

## 7. Limits

- Software evidence only. No physical reliability claim is made.
- The diagnostics record evidence. They do not establish the cause of any earlier stall.
- The line is not a substitute for the evidence CSV. The CSV schema and the manifest are
  not changed.
- `now_us`, `entry_at`, `done_at` and `emit_lag_us` are receive-clock values. `src_us`,
  `sdelta_us` and `age_us` are header-clock values. Do not subtract across the two.
