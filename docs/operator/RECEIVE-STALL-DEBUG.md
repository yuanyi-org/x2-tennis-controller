# Receive-stall debug log

## Enable

Set `X2_RECEIVE_DEBUG=1` in the shell that starts the controller:

```bash
X2_RECEIVE_DEBUG=1 bin/launch.sh --observe-only
```

Use the existing launcher and its safety preflight. This variable does not authorize robot mode changes or motion.
The new code must be built and installed before this command can produce the new log.

The controller prints one startup line with the file path:

```text
receive debug: logs/hardware_runs/receive-debug-<pid>-<steady_us>.log
```

The directory comes from `evidence.dir` in the selected config. Relative paths use the controller working directory.
The file has mode `0600`. Existing files are never overwritten.

Unset the variable, or set it to a value other than `1`, to disable this instrumentation.
Normal launches retain `rclcpp::spin()`. Debug launches use the same Humble single-threaded selection/execution loop with phase marks.
No timer, subscription, command publisher, transport change, or extra executor is introduced.

## Recorded data

The independent logger samples receive state every 10 ms. It writes:

- A periodic snapshot at approximately 1 Hz.
- A snapshot when a received topic crosses 50 ms or 100 ms without callback entry/completion.
- A snapshot when that condition clears.
- A snapshot when diagnostic-mutex availability changes.
- A final snapshot at normal shutdown.

Transition writes are limited to one per 50 ms. Each file is limited to 16 MiB or 3600 snapshots.
The thread stops logging when either limit is reached. It does not change controller operation.
The 50 ms/100 ms markers are diagnostic markers, not safety decisions.
Missing topics remain explicit; a topic with no received sample does not produce age-based alerts.

Records go directly to a separate file. They do not wait for the evidence ring to finalize.
Callbacks never format a log line or write a file. They only update fixed atomic probes.
The logger tries the diagnostic mutex once. A failed attempt writes `diagnostic_mutex_busy=1` instead of waiting.

The header includes the process ID, system/monotonic clock pair, actual robot middleware identifier, and selected ROS/DDS environment values.
The system timestamp uses Unix microseconds. Convert it to UTC+8 when reporting it; do not mix it with steady-clock values.

Each snapshot includes:

- Executor phase, thread ID, selected work type, selected HAL topic, phase start, completion time, and probe count.
- Control, inference, and keyboard thread IDs and cycle markers.
- Callback phase before the diagnostic mutex, before the sensor mutex, during update, and before diagnostic commit.
- Callback entry/completion counts, in-flight count, receipt age, source stamp, and last/maximum gap, lock wait, and duration.
- Up to 128 `/proc/self/task` records: thread name, `stat`, `schedstat`, `wchan`, and `syscall`.
- Snapshot start/end times and collection interval. These show logger scheduling delay and collection cost.

Work codes: `0=none`, `1=subscription`, `2=timer`, `3=service`, `4=client`, `5=waitable`.
HAL topic codes: `0=arm`, `1=head`, `2=leg`, `3=waist`, `4=torso_imu`, `5=chest_imu`, `6=joy`, `-1=other/none`.
Probe slots: `0=executor`, `1=control`, `2=inference`, `3=keyboard`, `4..10=HAL callbacks` in that order.

A probe with `coherent=0` changed during collection. Do not interpret its fields as one exact state.
Thread `/proc` files are separate observations, not one atomic system snapshot.
An unavailable `/proc` field is recorded as `unavailable`, not zero.

## Interpretation

| Observation during the stall | Suspect / required follow-up |
|---|---|
| Executor `select`, no callback active | Selection, wait-set, middleware wait, or scheduling. `select` includes normal waiting; it does not prove a fault. |
| Executor `execute`, subscription selected, no corresponding callback entry | Message taking, deserialization, or a callback wrapper before the instrumented sensor callback. Capture a stack. |
| Callback `diagnostic_entry`, independent snapshot cannot acquire diagnostic mutex | Diagnostic mutex contention. Capture its owner stack. |
| Callback `sensor_lock` | Sensor mutex wait. Inspect lock owner and thread stacks. |
| Callback `update` or `diagnostic_commit` | Sensor update, watchdog marking, or diagnostic commit. Capture a stack. |
| Executor probe unchanged, `schedstat` runqueue-wait rises | Scheduling delay is a candidate. Compare interval and cumulative counters; a single value cannot establish it. |
| DDS thread `wchan`/`syscall` unchanged | Kernel wait evidence only. It does not identify the userspace lock owner or establish a deadlock. |
| Receive counters rise after an alert | Reception resumed. Use event times and counters to measure the gap. |

The callback destructor records `exception` if callback execution unwinds with an exception.
It does not fabricate a receive completion or refresh the watchdog.

## Limits and safety

- Debug instrumentation changes timing. Its CPU, file-system, and atomic overhead are **not measured on hardware**.
- Transition activity can exhaust 3600 snapshots in less than one hour. Read the footer or byte-limit warning.
- `O_NONBLOCK` does not bound regular-file writes on a stalled file system. The logger never writes from the control/callback thread.
- Direct writes preserve prior kernel-accepted records after process termination. They do not provide power-loss durability; there is no `fsync` per record.
- This log does not capture userspace thread stacks or prove the root cause alone.
- Record a receive stall before debugger attachment. Attachment itself pauses the process and can cause a false watchdog gap.
- Preserve the 100 ms critical timeout, current sensor classes, QoS, and executor topology for the first diagnostic run.
- This change adds no unit tests and does not deploy or start any robot process.

## Implementation validation — 2026-10-12 (+08)

- Private x86 controller build: monitor `83`, exit `0`, `BUILD_TESTING=OFF`.
- Built source bytes match the four changed implementation files.
- First smoke, monitor `84`: **failed before startup** because the private image lacks `librmw_fastrtps_cpp.so`.
- Diagnosed retry, monitor `85`: installed Cyclone DDS, network-isolated, observe-only, exit `0`.
- Debug disabled: no debug file. Debug enabled: one mode-0600 file, 46,575 bytes, five snapshots, normal shutdown footer.
- Both runs assert zero command publishers and exit `0` after SIGINT.
- The enabled file includes actual middleware ID, executor query/select/exit, thread CPU/scheduler fields, and kernel wait data.
- The smoke has no live sensor publishers. Callback activity and stall-transition capture remain **not tested**.
- Fast DDS runtime, aarch64 compilation, robot overhead, and robot reproduction remain **not tested**.
- No unit tests are added or executed. No shared install, deployment, robot mode, or robot process is changed.

Artifacts: `/tmp/x2-receive-debug-build-7XOKcQsh/`.
Controller SHA-256: `143c70d11b55ad944f3e0676a6247fae27e1a7da053f18f119cb4b04cd82fd01`.
