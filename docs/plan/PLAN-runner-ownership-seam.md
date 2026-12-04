# G0 runner, observation-adapter, manager, and ownership seam

Status: implemented as an offline seam. This document defines G0 only.

## 1. Scope and four layers

The controller control plane is split into four layers.

1. **Transport layer.** It reads measured sensors and sends grouped robot-model joint commands.
   It owns ROS or another transport in a later gate. G0 supplies no transport implementation.
2. **Observation-adapter layer.** A `PolicyObservationAdapter` converts one runner's sensor input
   into an immutable, tagged `Observation`. It names the adapter, capture time, generation, and
   optional sample provenance. It does not select command ownership.
3. **Runner layer.** A `PolicyRunner` owns policy preparation, inference, plan state, and
   policy-specific history. It returns a `CommandCandidate`, never a transport message. The
   runner interface has no ROS or inference-runtime type.
4. **Manager layer.** `PolicyManager` owns adapter and runner registries, one-owner arbitration,
   the accept-then-swap handover protocol, the complete output path, and one immutable ownership
   snapshot. It is driven by a manually callable manager tick.

The 500 Hz publisher reads the manager snapshot. The manager declares a no-argument safety callback
for accepted commands. The manager does not own the safety watchdog.

## 2. Frozen invariants

These rules are not optional G0 policy choices.

- There is at most one full-body command owner.
- Ownership, the command, the command generation, and the manager latch are fields of one immutable
  object. Every initial commit, normal accepted command, handover, fault, and retirement transition
  publishes that object with one atomic shared-pointer store. No owner or command field is changed
  separately.
- `ReadPublishable` reads that same object. It cannot return a command from one owner while
  `owner()` reports another owner.
- A runner that produced no candidate never receives an ownership transfer and never causes a new
  command publication.
- Every candidate that becomes publishable passes the complete output path first. The path checks
  runner and generation tags, rejects non-finite position, stiffness, damping, velocity, and effort
  values, rejects unknown joint names, and builds the full robot-model joint set in group dispatch
  order.
- A runner may omit a known joint. The manager fills it from that runner's last published value.
  If no previous value exists, the omission is refused. G0 never invents a value.
- A candidate failure never changes the owner. A failed accept-then-swap does not create an
  ownership-interval record.
- `Warm()` admission is explicit. At most one runner is warming.
- The acceptance signal fires only for a genuinely new command, never for a republish. A manager
  tick with no new candidate leaves the last command readable but does not call the callback.
- A fault releases ownership and the command atomically and latches the manager. No warming
  successor is auto-promoted. The operator must explicitly re-engage and warm a runner.
- A warming successor fault is quarantined, stopped with `EndOwnership(kFault)`, and cannot take
  ownership until cleanup is confirmed. A healthy predecessor is not silently replaced.
- A runner that faults during `Acknowledge()` or `BeginOwnership()` is re-checked before the atomic
  snapshot store. The manager is the last authority on whether the runner may own.
- A callback exception aborts the rest of that manager tick. The manager preserves the latch and
  clears every orphaned `kOwning` slot before publishing an ownerless latched snapshot.
- An observation with an unknown adapter or wrong generation is refused. Observation age is a
  runner concern; the time-free manager does not test it.
- A runner with unconfirmed exact cleanup is faulted and cannot be re-engaged or warmed.
- There is no automatic recovery, no watchdog threshold change, no new gain, no new clamp, and no
  live-controller integration in G0.

## 3. Seam types

`policy_runner.h` defines the ROS-free value types.

- `ObservationTag` contains `adaptor`, monotonic `captured_us`, `generation`, optional `segment`,
  `sample_id`, and `frame` (`-1` when absent).
- `Observation` contains the tag, named joint and inertial payloads, and an optional fixed-width
  `values` vector.
- `CommandTag` contains `runner`, diagnostic `created_us`, `generation`, and `plan_id`/`step_id`
  provenance. `created_us` is carried data. The manager never compares it with a clock.
- `CommandCandidate` contains the tag, named position/stiffness/damping/velocity/effort commands,
  and the raw action retained for the next handover context.
- `PublishedCommand` contains the same tag and the full flat command list plus grouped dispatch
  lists. Its comment records the known-joint fallback obligation for Gate G1.
- `HandoverContext` contains measured positions, the predecessor's last published full command,
  the predecessor's last accepted raw action, and a timestamp provenance slot. The time-free G0
  manager leaves that timestamp zero.
- `Cadence` contains only `hz`, `reference_family`, and `minimum_ready_window_ticks`. There is no
  millisecond command-validity field or command-validity cap.

`policy_observation_adapter.h` defines `PolicyObservationAdapter` and `ObservationAdapterInput`.
Its output must preserve the requested adapter name, generation, and capture timestamp. The manager
stores one latest observation per runner, keyed by runner identity and checked against that runner's
current generation. An idle runner operation cannot erase an active owner's observation.

`policy_manager.h/.cc` define `RobotModel`, `RunnerRegistration`, `PolicyManagerConfig`, ownership
states, ownership-interval records, fault records, and the manager API.

`Reengage(runner_id, error)` has no caller-supplied generation. The manager allocates a strictly
monotonic generation from its own epoch counter. It clears the runner's observation, requires a new
explicit `Warm()` request, and refuses a faulted runner until its cleanup is confirmed. A candidate
or observation from an earlier epoch is refused.

Diagnostics are separate. `successor_output_rejections()` counts successor candidates rejected by
the output path. `owner_output_rejections()` counts owner candidate or owner acknowledgement
refusals. `handover_commit_failures()` counts successor commit failures. The counters do not mix
these events.

## 4. Ownership state machine

The externally meaningful runner states are:

```text
Standby --Warm()--> Warming --IsReady()--> Ready --candidate passes output path--> Owning
   ^                   |                    |                                      |
   +---EndOwnership----+---fault/refuse-----+---------------fault------------------+
```

`READY` is transient. The manager sets a warmed slot to `Ready` only when `IsReady()` returns true
on the current tick. If a later readiness check returns false, the slot returns to `Warming`. This
means the warming slot remains occupied while the runner prepares more coverage.

G0 also exposes `Faulted` as a quarantine state. A manager fault sets the immutable snapshot to no
owner, no command, and latched. `Reengage()` is the explicit operator re-authorisation step when
there is no owner. `Retire()` moves a runner out of future ownership only after exact cleanup is
confirmed.

The manager uses the following protocol on each `Tick()`.

1. It supplies the manager tick to runner-owned readiness state and checks the current owner. It
   does not supply or read a wall clock. An owner fault atomically clears the owner and command and
   latches the manager. A warming successor is not promoted.
2. If the owner has its own matching observation, the manager calls `Produce`. It validates the
   result through the full output path. A valid owner candidate is held for this tick until any
   ready successor candidate has been considered.
3. If the one warming runner reports `IsReady`, the manager checks `IsFaulted()` before readiness
   use, before `Produce()`, after `Produce()`, after `Acknowledge()`, and again immediately before
   the commit store. A candidate that fails is rejected and counted; the predecessor remains owner.
4. A passing successor candidate is acknowledged first. The successor then receives
   `BeginOwnership(context)`. The manager re-checks successor health and publishes one immutable
   snapshot containing successor, its candidate, and its generation. It emits one interval record
   only after the acceptance signal succeeds. Only then does it call `EndOwnership(kStandby)` on the
   predecessor. A predecessor cleanup exception faults and records the predecessor while the
   successor remains owner and its command remains publishable. No second acceptance signal is
   emitted.
5. If no successor transfer occurs, a valid owner candidate is acknowledged, stored in one atomic
   snapshot, and reported to safety once. No candidate means no new snapshot and no acceptance
   signal; the old snapshot remains readable.
6. An initial ready runner can become owner when no owner exists. This is an explicit `Warm()`
   request, not automatic recovery, and it emits no transfer record because no predecessor exists.

A successor output rejection increments `successor_output_rejections()`. A handover commit failure
increments `handover_commit_failures()`. After the configured maximum, the manager calls
`EndOwnership(kRequested)` and refuses that warm attempt. It can be warmed again only through a
later explicit request. A second `Warm()` while another runner is warming is refused without
calling the second runner.

## 5. Threading model

The manager thread is the only writer of the registries, ownership state, records, observations,
and runner command history. Its `Tick()` never waits for inference, a planner, a transport, or a
lock held by the 500 Hz publisher.

`Warm`, `IsReady`, `IsFaulted`, `Produce`, `Acknowledge`, `BeginOwnership`, `EndOwnership`, and
`Retire` are manager-thread seam calls. The runner contract requires these calls to be non-blocking.
`Warm` starts runner-owned preparation. Runner-owned worker threads may prepare models or plans, but
their results enter the manager only through non-blocking runner methods.

The 500 Hz publisher only performs an atomic snapshot read. It does not call a runner, adapter,
manager tick, or safety callback. The publisher is not implemented in G0.

## 6. Timing and acceptance contract

The manager is deliberately time-free.

- The intended manager cadence is 50 Hz. `PolicyManagerConfig.manager_hz` records that design
  value for configuration admission and documentation.
- `Tick` is the manager's logical cadence input. It is not a wall-clock timestamp.
- `CommandTag.created_us` is provenance and diagnostics only. The manager never tests it.
- `ReadPublishable(PublishedCommand*)` has no clock argument and never rejects a command because of
  age. If the immutable snapshot has a command, the publisher can read it.
- There is exactly one timing authority: the live action watchdog. `MarkAction` is called only for
  a genuinely new accepted manager command. A republish does not refresh it.
- At 50 Hz, the watchdog's 100 ms action threshold means that the owner missed five manager
  command opportunities. The exact watchdog unit binding remains outside G0.
- A D5-style plan uses `valid_until_tick = source_tick + 32` inside the D5 runner. The manager does
  not inspect that field. The runner must buffer or otherwise meet its own cadence obligation.

## 7. Readiness and cadence admission

The header contains this contract:

> `IsReady()` returns true only when the runner can publish a fresh command at its declared
> cadence with no new external event, for at least `minimum_ready_window_ticks` manager ticks. It
> is not a warmup flag: a runner whose model build finished but whose first plan does not yet exist
> MUST return false.

The intended D5 implementation is **an accepted plan with at least W of horizon remaining**:

```text
valid_until_tick - current_tick >= W
```

The fake runner in `policy_manager_tests.cc` implements this exact plan-horizon check. The manager
calls `SetCurrentTick` before readiness checks. Readiness does not bypass the output path.

Runner registration is admitted only when `Cadence::hz` is finite and positive and
`Cadence::minimum_ready_window_ticks` is greater than zero. There is no cadence validity window or
millisecond cap. Invalid cadence registration is refused before the runner enters the registry.

## 8. Handover context and command ownership

The predecessor context is captured from manager-owned accepted state, not from a new inference
result and not from an untagged default.

- `measured_positions` must contain every robot-model joint exactly once. G0 accepts an explicit
  measured snapshot or a complete named-joint snapshot from the predecessor's runner observation.
- `predecessor_last_published` is the predecessor's complete, grouped-dispatch-order command
  flattened in model order.
- `predecessor_last_accepted_raw_action` is the exact raw action from the last accepted candidate.
  An accepted direct-target runner may carry an empty raw-action vector as an explicit fact; the
  manager still requires an accepted command before transfer.
- `swap_timestamp_us` is retained for a later transport integration. G0 writes zero because it has
  no clock.

The successor sees this context in `BeginOwnership`. The manager does not run the successor before
`BeginOwnership`, and it does not call predecessor `EndOwnership` for a failed candidate.

## 9. Exact-cleanup and fault contract

`Retire()` returns true only after the runner confirms all resources it owns are stopped or closed:
worker threads, model sessions, planner processes, channels, file descriptors, and other handles.
The manager does not infer cleanup from a request having been sent. A false return or exception
sets the runner to `Faulted`, records `cleanup_confirmed=false`, and prevents a swap. A warming
runner fault is actively stopped with `EndOwnership(kFault)` and its warming slot is cleared. A
runner with failed cleanup cannot be re-engaged or warmed; it requires a future re-registration
policy outside G0.

`EndOwnership(StandbyReason)` is not exact retirement. Standby keeps sessions available and stops
inference. Retirement is a separate terminal cleanup operation. G0 does not define how a future
process restart re-registers a faulted or retired runner.

## 10. What G0 deliberately does not do

- It does not modify `hardware_runtime.{h,cc}` or wire the manager into the live controller.
- It does not replace the existing adapter, D5 lane, diffusion runtime, command pipeline, safety
  supervisor, configuration schema, or ROS publishers.
- It does not include ROS, ONNX Runtime, a simulator, hardware, a robot transport, or a network.
- It does not implement a concrete policy, model session, planner, sensor transport, or 500 Hz
  publish loop.
- It does not add recovery automation, a watchdog timeout change, gains, clamps, action holding,
  or policy-specific lifecycle behavior.
- It does not claim simulation, controller, hardware, or deployment validation. The supplied test
  binary drives only fake runners and a fake observation adapter.

## 11. Open questions

1. Gate G1 must provide the concrete robot-model registry and prove its group order is identical
   across every live policy family.
2. Gate G1 must define concrete observation adapters and the measured-position source during a
   transfer when the predecessor observation is incomplete.
3. Each policy family must declare its minimum readiness horizon W. D5 must keep readiness tied to
   accepted-plan horizon coverage inside the runner.
4. Gate G1 must bind the no-argument acceptance callback to the live `MarkAction` path without making
   the manager a second timing authority.
5. Gate G1 must bind `ReadPublishable` to the 500 Hz loop. A missing snapshot must be a refusal, not
   fabricated damping or an action-age bridge.
6. Faulted-runner restart and re-registration remain outside G0. No automatic recovery is defined.
7. The live evidence sink and controlled vocabulary for transfer and fault reasons remain
   unspecified.

## 12. Resolution of the open questions (2026-10-11 +08)

| # | Status | Evidence |
| --- | --- | --- |
| 1 | **Answered in code** | `RobotModel` (`policy_runner.h:132`) is registered per runner (`policy_manager.h:45`) and the dispatch order is the single `kCommandDispatchGroupOrder` (`command_composition.h:36`). Group-order parity across families is pinned by `runner_tests`, `loader_contract_tests`, `vae_core_tests`, `vae_runtime_tests` and by the byte-identical canonical command stream `6766acf6…` |
| 2 | **Answered in code** | `PolicyObservationAdapter` plus `RegisterAdaptor` (`policy_manager.cc:185`); the entry hook applies the predecessor seed and gains before the first successor inference and keeps the accepted successor action |
| 3 | **Answered in code** | `minimum_ready_window_ticks` is W (`policy_runner.h:137`); D5 ties readiness to accepted-plan horizon coverage through `HasPlanHorizon(current_tick, minimum_ticks)` (`diffusion_runtime.h:352`) |
| 4 | **Answered in code** | The registration carries `MarkAction` and it is wired at `hardware_runtime.cc:1309`, invoked at `policy_manager.cc:660`; it takes typed monotonic milliseconds, so the manager is not a second timing authority. The G5 fix corrected this seam's unit |
| 5 | **Answered in code** | The control loop publishes only from `ReadPublishable` (`hardware_runtime.cc:3088`, `3106`). During a transfer the predecessor keeps publishing, so no damping is fabricated; damping is published only when no owner exists at all, which is the frozen behaviour |
| 6 | **Closed by decision** | No automatic recovery is defined or required. A stalled owner damps the robot through the live action watchdog and needs a controller restart |
| 7 | **Closed by decision** | The sink exists: the events JSONL, the schema-2 CSV and the `x2_inference_trace_v2` diagnostic trace. `MarkFault(slot, why)` carries a transfer or fault reason. No frozen vocabulary list is required; the reasons stay the strings the code emits. This closure is about documentation, not behaviour |

Nothing in this plan is open. Sections 10 and 11 are historical scope statements and questions;
section 12 records how each question was answered or closed.
