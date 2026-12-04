# Report — `sensor_stale` latch on the X2 controller

- Date: 2026-10-18 02:4x (+08).
- Repository: `/home/agiuser/projects/x2_docker`, branch `fxy/test/diffusion-gap`, tree clean.
- Scope: simulation only, container `x2-humble`, robot `x2_suspended`.
- Status: **symptom reproduced and quantified. Root cause NOT identified. No fix applied.**
  A regression test now exists that observes the defect in 5 of 6 sessions.
- **Dated correction, 2026-10-18 (+08):** section 10 establishes the cause as
  publisher-socket backpressure on the host Wi-Fi egress.  The status above records the
  state at 02:4x on 2026-10-18 and is kept unchanged.  Read it together with section 10.
  Section 10 is simulation only.

## 1. Symptom

The controller stops the robot and reports a sensor fault:

```
[safety] LATCH: sensor_stale (leg silent for 102 ms (limit 100 ms))
```

The reported group changes between runs: `leg`, `waist`, `torso_imu` were all observed.
The sensors are not faulty. The publisher, the kernel and the host are healthy at the
moment of the latch. Section 6 lists the measurements that exclude those causes.

Consequence: a safety latch, so the controller leaves command mode and damps the joints.
A ~100 ms hiccup in delivery therefore stops the robot.

> Cause note (2026-10-18): section 10 shows that the hiccup starts in the publisher's socket
> send path, not in the sensor, the kernel or the controller.  Simulation only.

## 2. How the watchdog works, and why the reported group is not information

- `SafetySupervisor::CheckSensors` runs in the control loop, every control cycle (2 ms).
- It computes `age = now_ms - last_ms` per group, both from `steady_clock`.
- `last_ms` is written by the subscription callback on every message.
- A critical group latches when its age exceeds `safety.sensor_timeout_ms` (100 ms).
- Scan order is `arm`(non-critical), `head`(unmonitored), `leg`, `waist`, `torso_imu`,
  `chest_imu`. The loop breaks at the first critical group over the limit.
- Checks continue only in command mode, and stop for the rest of the run once any latch
  is raised.

Consequence: for a whole-process stall, every critical group crosses the limit within one
or two checks, so the named group is whichever crossed first. The `+1`/`+2` ms in the
message is check quantisation, not a property of the sensor.

## 3. Regression test

Full instructions: [`tools/sensor_stale/README.md`](../../tools/sensor_stale/README.md).

```bash
cd /home/agiuser/projects/x2_docker
N=6 OBS=60 ./tools/sensor_stale/stale-test.sh
```

Each session restarts the simulator, runs `2` → `a+3` → `a+6`, observes for `OBS`
seconds, and stores evidence in `stale-test/<timestamp>/s<N>/`.

Verdict:

| Observation | Meaning |
|---|---|
| `sensor_stale` in at least one session | the defect is observable; the test is valid |
| `0/N` latches **and** `gap_us` still ~100 ms | a change suppressed the latch but did not remove the stall |
| `0/N` latches **and** `gap_us` small | the stall is gone |
| `error` sessions | harness fault, not a result |

Read `gap_us` from `evidence.jsonl`, never from the console. The console has
`receive_diagnostics` only when a latch occurs, so a console-derived maximum is 0 for a
clean session and says nothing about the stall. This mistake produced one wrong conclusion.

## 4. Reproduction rate

| Run | Sessions | Latched | Controller `gap_us` max |
|---|---|---|---|
| baseline (no change) | 6 | **5** | 95–102 ms |
| after watchdog hysteresis | 6 | 0 | 98.9 / 106.0 / 111.0 / 99.9 / **124.9** / 110.3 ms |
| after core isolation | 6 | 4 | 95.2–113.0 ms |

A load-induced reproduction also exists: pinning the controller's threads to one saturated
core produced 101 ms, and 22 unpinned spinners produced 98–101 ms. Those runs show that
CPU starvation can cause the latch. They do **not** show that CPU starvation causes the
spontaneous latch, see section 6.

> Cause note (2026-10-18): section 10 reclassifies the 5/6 rate as a property of the host
> Wi-Fi egress, not of the controller.  On `lo` the same harness produced 1 send episode
> over 5 ms.  The load-induced reproductions below stay valid for CPU starvation.
> Simulation only.

## 5. What was tried

| # | Change | Result | State |
|---|---|---|---|
| 1 | Latch only after silence exceeds 2.5× the warning limit (250 ms instead of 100 ms), in `safety_supervisor.cc` | 0/6 latches, stall still present at 98.9–124.9 ms. Passes the letter of the test, hides the fault. | Reverted at operator's instruction |
| 2 | Raise priority of the receive threads (`nice`, `SCHED_FIFO`) | Not possible in this container: `CapEff: 0`; `nice -n -20` and `chrt -f` both denied | Not tested. Needs root on the robot |
| 3 | Enlarge the DDS receive socket buffer | Rejected on reasoning: a larger buffer does not make a non-reading reader read. `CYCLONEDDS_URI` also rejects `SocketReceiveBufferSize` at the documented path in CycloneDDS 0.10.5 (`no data expected`) | Not applied; the blocking buffer is the publisher's send buffer, see section 10.3 |
| 4 | Give sensor callbacks their own dispatch thread | Rejected on inspection: the node creates no timers and the receive path performs no file I/O, so the 7 sensor callbacks are the only work on that thread | Not applicable |
| 5 | Core isolation: simulator on cores 0–15, controller on 16–23 (`taskset -acp`) | **4/6 latches, `gap_us` 95.2–113.0 ms.** No effect. | Reverted |
| — | Replace CycloneDDS with Fast DDS | `ros-humble-rmw-fastrtps-cpp` has no install candidate in this container and `librmw_fastrtps_cpp.so` is absent | Unavailable |

Build status for change 1: host build `RC=0`, 16 warnings from the same 3 sites, `ctest`
34 tests with only the same 5 pre-existing failures, structure check PASS. Changes 1 and 5
are removed; the tree is clean.

## 6. What the measurements exclude

All values below come from instrumented runs, not from inference.

| Candidate cause | Measurement | Source |
|---|---|---|
| Publisher stopped | `sdelta_us` stayed 997–2 005 µs through the stall | `evidence.jsonl` |
| Kernel packet loss | per-socket `drops` = 0 in every run | `/proc/net/udp` probe |
| Whole-machine pause | independent CPU probes: 0 `HELD` events, `steal_ticks` = 0 | `pause_A.log` |
| cgroup CPU throttling | `cpu.max = max`, `nr_throttled = 0` | `/sys/fs/cgroup` |
| Memory reclaim | `allocstall_*` = 0, `memory.events` all 0, PSI memory 38 µs | `/proc/vmstat`, cgroup |
| Controller lock contention | `lock_us` ≤ 951 µs, `in_flight = 0` | `evidence.jsonl` |
| One slow callback | `dur_us` ≤ 2.3 ms | `evidence.jsonl` |
| CPU starvation (spontaneous event) | `recvMC` runqueue wait 19.6–20.7 ms against a 100 ms stall; core isolation changed nothing | `schedprobe.log` |

## 7. What remains open

Established facts about the stall:

- it affects **all six sensor topics simultaneously** (`entry_us` 100.3–101.9 ms);
- the controller is the only consumer affected: an independent subscriber on the same
  topics stayed healthy in one run (worst interval 6.6–7.3 ms) while the controller
  stalled 94 ms;
- the controller's executor thread was **awake** during the stall: `wchan=futex_do_wait`
  with 1 400–4 000 voluntary context switches per second, yet no subscription callback
  was dispatched;
- in one run the kernel receive queue on a single DDS data socket rose from 960 to
  4 224 bytes of socket memory immediately before the latch;
- across the 6-session runs, `rx_queue` maxima of 6 528–26 112 appear in sessions with
  and without a latch, so a backlog alone does not establish the mechanism.

Working hypothesis: the defect is inside the **CycloneDDS → rclcpp delivery handover**.
The socket reader stops consuming while the executor is awake but receives no work.

> Superseded on 2026-10-18 by section 10.  The stall starts in the publisher's socket send
> path.  The reader is idle because the datagram never exists.  Simulation only.

Next step, and the reason it is a diagnostic rather than another fix: sample `state` and
`wchan` for `recvMC`, `dq.builtins`, `dq.user` and the executor **simultaneously at 20 ms**,
together with `rx_queue`, as timelines during a stall.

> The table below assumes a reader-side defect.  Section 10 answers the question in advance
> for this trigger: the publisher thread blocks in `sendmsg` with `wchan=sock_alloc_send_pskb`
> and a full socket send buffer.  Keep the table for triggers that section 10 does not cover.

| Result | Implication |
|---|---|
| threads blocked in `futex_wait` | a lock inside the middleware; the holder is then identifiable |
| `recvMC` in socket-wait while `rx_queue` is non-empty | a socket-level defect; the fix is a CycloneDDS version or option change |
| executor runnable but not dispatching | a defect in the executor or the waitset |

## 8. Limitations

- Simulation only. The Orin was **not measured**; fewer cores and more nodes make the
  exposure likely worse, but that is not measured.
- Sample sizes are small: 6 sessions per configuration. A 4/6 result does not differ
  reliably from 5/6.
- The defect occurs at roughly one event per few seconds of a session, but its trigger is
  **unknown**. Load-induced reproductions are not evidence about the spontaneous trigger.
  Section 10 replaces "unknown" with a measured trigger for the simulation: a blocked
  publisher `sendmsg` on the host Wi-Fi egress.  The robot is still **not measured**.
- Change 1 is a mitigation only. It remains available as a one-file patch, and it would
  leave the stall in place.
- `sensor_timeout_ms` is `100` in `config/hardware/x2_sim_harness.yaml`. No hardware
  configuration was examined for this report.

## 9. Artifacts

| Path | Content |
|---|---|
| `tools/sensor_stale/stale-test.sh` | driver: N sessions, simulator restart, summary |
| `tools/sensor_stale/x2_stale_session.sh` | one session: probes, controller, engagement, evidence copy |
| `tools/sensor_stale/x2_*.py` | probes: witness, UDP queue/drops, thread scheduler state, simulator CPU, machine pause |
| `tools/sensor_stale/README.md` | how to run, evidence layout, pitfalls |
| `stale-test/<timestamp>/` | per-session logs and `summary.csv` (git-ignored) |
| `../research/NOW.md` | cross-repository status entry for this workstream |

## 10. Cause established 2026-10-18 (+08): publisher-socket backpressure

**Scope: simulation only.**  Every measurement in this section comes from the container
`x2-humble`, robot `x2_suspended`, with the publisher diagnostic harness
(`tools/sensor_stale/publisher_experiment.sh`).  The Orin, the robot network and the vendor
sim2sim lane were **not measured**.

This section supersedes three earlier statements.  It supersedes the "root cause NOT
identified" status in the header.  It supersedes the working hypothesis in section 7, which
placed the defect inside the CycloneDDS to rclcpp handover.  It also corrects the reasoning
of change 3 in section 5, because a receive-buffer change cannot remove this block.

### 10.1 The controlled pair

Two arms ran back to back at 2026-10-18 20:00 (+08).  The harness, the controller binary,
the simulator configuration and the key protocol were identical.  Only the DDS interface
differed.

| Property | Wi-Fi arm | Loopback arm |
|---|---|---|
| DDS interface | host default, `192.168.1.10` | `lo` (`X2_DDS_IFACE=lo`) |
| Evidence directory | `stale-test/publisher-run-publisher-shadow-20261018-200001-s1` | `stale-test/publisher-run-publisher-shadow-20261018-200002-s1` |
| `summary.json` `dds.restriction` | `disabled` | `enabled`, `dds.iface=lo` |
| `sensor_stale` | latched at 20:00:19.654, `waist silent for 101 ms` | not latched; the session later latched `tilt_exceeded` and ended with `rc=1` |
| send calls that stayed over 5 ms in the kernel | 103 | 4 |
| episodes of those slow sends | 25 | 1 |
| maximum send duration | 108,502 us | 7,292 us |
| maximum socket send queue (`tx_queue`) | 215,104 B against `SO_SNDBUF` 212,992 B | no queue reported |
| per-topic receive-gap maximum, all six topics | 108.4–110.6 ms | 5.6–7.1 ms |
| witness worst gap | 112.9 ms | 10.2 ms |
| send calls per second | 5,351/s | 9,331/s, 1.74x more |

The `dds` block in each `summary.json` identifies its arm.  An earlier note listed the
loopback directory under the Wi-Fi arm.  The recorded `dds.restriction` values correct that
swap.  One episode is a run of slow sends with at most 50 ms between consecutive calls.

### 10.2 The mechanism

1. The simulator publishes each sensor message as one UDP datagram.
2. The kernel copies the datagram into the publisher socket's send buffer.
3. The Wi-Fi egress drains that buffer more slowly than the publisher fills it.
4. The buffer fills.  `tx_queue` reached 215,104 B against `SO_SNDBUF` 212,992 B.
5. The publisher thread blocks in `sendmsg` until space frees.  The tracer shows the thread
   with `op=sendmsg`, `wchan=sock_alloc_send_pskb` and `local_addr=192.168.1.10`.
6. While the call blocks, the datagram does not exist.  No reader can receive it.
7. All six topics report the same ~101 ms silence.  At the latch they report `entry_us`
   100,073–101,083 us and `dur_us` at most 33 us.  The callbacks were fast and had no work.
   The publisher's blocked send path holds up its other publications, so the topics stop
   together.  This is a mechanism statement; the trace does not map each topic to a thread.
8. The controller watchdog counts a real silence and latches.  The watchdog behaves
   correctly.
9. On `lo` the egress drains at once, so no send blocks.  The same harness carried 1.74x
   more send calls, and its slowest send took 7,292 us.

The Wi-Fi arm carried fewer send calls per second and spent more time in each call.  That is
the signature of a blocked publisher, not a busy one.

### 10.3 What this reclassifies

| Earlier statement | Now |
|---|---|
| Header: root cause not identified | Cause established: publisher-socket backpressure on the host Wi-Fi egress.  Simulation only. |
| Section 7: the defect is inside the CycloneDDS to rclcpp handover | Superseded.  The controller read path is idle because no datagram arrives: `in_flight=0`, `lock_us` at most 27 us and `dur_us` at most 33 us at the latch record. |
| Section 5 change 3: a larger DDS receive socket buffer | The full buffer is the publisher's **send** buffer.  A receive-buffer change cannot remove the block.  The rejection stands for this corrected reason. |
| Section 4: 5 of 6 sessions latched | A property of the host network path, not of the controller.  On `lo` the same harness produced 1 slow-send episode over 5 ms. |
| Sections 2 and 6: reader-side measurements | Still valid.  They exclude the controller, the kernel and the host CPU.  They never measured the publisher's send path. |
| Section 4: load-induced reproductions (saturated core, spinners) | Still valid.  CPU starvation can also cause a latch.  They are not evidence about this trigger. |

### 10.4 What this does not cover

- **Not measured:** the robot.  The Orin, its network interfaces and its load were not
  measured.  The exposure there is unknown.
- **Not measured:** the rate that the Wi-Fi egress can carry in other conditions.  The
  5,351/s figure is the achieved rate of this pair.
- **Not measured:** any interface other than `lo` and the host Wi-Fi interface of this host.
- The pair is a sample of one.  The arms ran back to back with the same binary.  A repeat
  would strengthen the result.  **Not measured:** repeat count.
- **Not measured:** whether a controller change can tolerate a late datagram.  The watchdog
  fired correctly, so this report proposes no controller change.
- **Not measured:** any hardware configuration file.  `sensor_timeout_ms` is `100` in
  `config/hardware/x2_sim_harness.yaml`.
- This section changes no vendor simulator, vendor configuration, controller source or QoS
  setting.

### 10.5 Harness consequence: default loopback (simulation only)

The simulation diagnostic must not report this host-network artifact as a controller
defect.  The diagnostic now pins CycloneDDS to `lo` by default.  The resolution lives in
`tools/sensor_stale/dds_iface.sh`, and both simulation drivers use it.

| Setting | Behaviour |
|---|---|
| nothing set | pin `lo`: write `<run>/dds_cyclonedds.xml`, export `CYCLONEDDS_URI`, forward it to the simulator, the controller and every probe |
| `X2_DDS_IFACE=<iface>` | pin that interface instead of `lo` |
| `X2_DDS_IFACE=host` | explicit opt-out: no pin, the host network |
| `X2_DDS_URI_ACCEPT=1` | accept an inherited `CYCLONEDDS_URI` in the `host` opt-out |

A conflicting inherited `CYCLONEDDS_URI` is refused, never ignored.  `stale-test.sh` refuses
a session when the running simulator does not carry the same `CYCLONEDDS_URI`, and the
message names the `X2_DDS_IFACE=host` opt-out.  The value is recorded in `<run>/dds.json`,
in the `dds_iface` column of `summary.csv`, and per session in `sim_dds.txt` (simulator
environment) and `dds.txt` (session environment).

`sim.sh` forwards an inherited `CYCLONEDDS_URI` to the simulator launch and to its own ROS
probes.  It never sets a default.  With the variable unset, its composed `docker exec`
command lines equal those of the previous revision, and `stale-test.sh --selftest` proves
that against `HEAD:sim.sh`.

Earlier publisher arms ran on the host network: `...-164542-s1` at 16:46, `...-172245-s1` at
17:23 and `...-175933-s1` at 18:00 (all +08).  Read their `gap_us` and `sensor_stale` results
as host-network results.  `...-175000-s1` at 17:51 is the earlier **loopback** arm and is not
part of that list.

## 11. Hardware stalls are process-level CPU starvation, 2026-11-07 (+08)

**Scope: robots 172.21.204.162 and 172.21.204.234. No joint command was sent for any
measurement in this section.**  Section 10 stays valid for the simulator's Wi-Fi arm; this
section is about the hardware controller and does not change it.

### 11.1 What the hardware latch actually measures

`SafetySupervisor::CheckSensors` computes `age = now_ms - source.last_ms`, where `last_ms`
is written by `MarkSensor(group, now_us/1000)` inside the receive callback
(`src/hardware_io.cc:127`).  Both values are the steady clock.  The message header stamp
never enters the decision; it only appears in the evidence as `age_us`.

Four runs on `.162` latched `sensor_stale` on 2026-11-06, each 1.0 to 2.3 s after start.
At every latch, **all six streams were 98.8 to 103.6 ms old at the same instant**, and the
header lag agreed with the arrival age to within 1 ms:

| run (+08) | named group | arm | head | leg | waist | torso_imu | chest_imu |
|---|---|---|---|---|---|---|---|
| 21:50:25 | leg | 102.8 | 102.0 | 100.9 | 102.8 | 101.3 | 102.2 |
| 21:50:48 | torso_imu | 102.2 | 103.3 | 100.4 | 100.4 | 100.8 | 101.3 |
| 21:50:56 | waist | 101.0 | 100.9 | 98.8 | 100.9 | 100.6 | 100.9 |
| 21:51:06 | leg | 101.9 | 101.0 | 101.9 | 101.9 | 102.4 | 102.6 |

Values are `recv_us` in ms.  `in_flight` is 0 for every group, so no callback was waiting on
a lock.  The named group is simply the first one the check walks past that is over the limit;
the spread between groups is 1 to 3 ms.  The name in the latch line is therefore not
information, and it is not evidence of a sick vendor publisher: a stalled publisher would
move one age and leave the other five at 1 to 2 ms.

### 11.2 The process gets no CPU

Measured on `.234` on 2026-11-07, 13:50 (+08), with the release
`x2-policy-tennis-20261106-a6a2394` launched as `./bin/launch.sh --observe-only`.
Observe-only constructs no command publishers; the binary asserts this at startup
(`[observe-only] zero command publishers constructed (assertion passed)`).

- The receive path recorded one **340.3 ms** callback gap on all six streams, inside the
  first 4 s, then 20 s of a clean 2 ms cadence.  `max_callback_gap_us` is cumulative, so the
  freeze is visible in the +4.0 s snapshot even though no latch occurs in observe-only.
- A 100 Hz sampler read every thread of the process from `/proc/<pid>/task/*/stat`, with
  state and `wchan`.  During the freeze window (3.13 to 3.49 s) **no thread of the process
  gained CPU**: 3 ticks across 14 threads.  `dds.asyn.0.0` was in state `R` for part of it,
  runnable and not scheduled.  The executor thread and `dds.udp.7413` both sat in
  `S`/`futex_wait_queue_me`.
- The machine had 8 CPUs and a load average of 15.8 (12.5 at the start of the run, 19.0 at
  the end).  Two `python` processes under user `agi` held 93.8 % and 56.2 % of a CPU, with
  35 and 21 minutes of CPU time since boot, on top of the vendor stack
  (`soc1_ha`, `component`, `percept`, `slam`, `pnc`).
- The controller sets no scheduling policy or priority: there is no `sched_setscheduler`,
  `pthread_setschedparam`, `setpriority` or `nice` call in the source.

Conclusion: the stall is a scheduling freeze of the whole process on a loaded robot, not a
stalled publisher, not a lock in the controller, and not a DDS delivery defect.  The 100 ms
arrival-age watchdog then converts the freeze into `sensor_stale`.

### 11.3 The simulator does not reproduce it

Every `sensor_stale` latch in the container coincides with the simulator crashing about
100 ms earlier, and the callback counters freeze permanently afterwards instead of
recovering:

| sim run | latch | crash file |
|---|---|---|
| `events_20261106T114050Z` | +96.42 s | `sim_20261106_194227.crash` |
| `events_20261107T030620Z` | +131.71 s | `sim_20261107_110832.crash` |

After those latches `cb` never moves again while the ages climb (0.78 s, 1.78 s, 2.78 s).
Any future work that treats a container `sensor_stale` as a reproduction of the hardware
stall is reading a dead publisher.  This corrects the earlier working note that called the
container a reproduction.

### 11.4 Change: the watchdogs run only while a command is issued

`HardwareRuntime::CommandingMode` (`include/x2_rl_deploy_controller/hardware_runtime.h`)
is true only in `JOINT_DEFAULT_TRANSITION`, `JOINT_DEFAULT_HOLD`, `RL_BLEND` and
`RL_ACTIVE`.  The sensor, loop-gap and joy watchdogs consume it every cycle, so they do not
evaluate in `DAMPING` (the start state), `LATCHED_DAMPING` or `OBSERVE_ONLY`: nothing is
commanded there, a stale sample cannot move the robot, and latching only aborts a run that
has not started.  `CheckLoopGap` discards a gap measured while the gate is closed, so
entering a command mode cannot fire on an earlier freeze.  The gate is re-evaluated every
cycle, so a stream that is genuinely dead when a command mode is entered still latches at
once.  The tilt watchdog keeps its own narrower rule (RL modes only).

Status of the change: software only.  Unit and wiring tests pass
(`x2_hardware_logic_tests`, `x2_policy_family_host_tests`, `x2_safety_time_tests` 873
assertions, `x2_runtime_wiring_tests`, structure check).  **Not tested:** a hardware run in
a command mode with the gate in place.  **Not measured:** whether the CPU starvation
recurs during a command mode; if it does, the watchdog still latches, which is the intended
behaviour.

### 11.5 Remaining exposure

- The freeze is an environment property.  The two `python` processes on `.234` were not
  identified and were not stopped.
- The same freeze inside `RL_ACTIVE` still latches `sensor_stale`, and that is correct: a
  controller that receives no CPU for 340 ms cannot control the robot.
- **Not measured:** the load on `.162` during its four latches.
- **Not measured:** any run with the gate on a robot in a command mode.
