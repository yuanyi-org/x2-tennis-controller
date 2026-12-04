# G1 implementation plan (draft)

Status: **agreed. Both owner questions are answered (section 6); nothing is implemented.** No part of
this document is left to the writer to decide.

Authority: `docs/plan/PLAN-runner-ownership-refactor.md` (the G1 row, sections 2, 3 and 6) and
`orchestration/2026-10-09/G1-RECON.md` (reconnaissance run `ee6c0251`). Where the two disagree, the master plan
wins and this document must be corrected.

## 1. Goal

Three deliverables, per the master plan:

1. Wrap the standing policy, the PPO/tracking policy, the vendor tracking lane and the
   `JOINT_DEFAULT` hold as runners behind the G0 seam.
2. Add the millisecond safety binding.
3. Keep published commands identical.

## 2. Settled design

### 2.1 Two steps, so the comparison is possible

Step **G1a**: extract the ROS-free command composition, add the canonical trace sink and the
millisecond type with its falsifiable test. Do not wrap any source. The runtime keeps calling the
extracted unit, so behaviour is unchanged.

Step **G1b**: wrap the four sources behind the seam.

The split exists because the "before" baseline must be captured from code that already has the trace
sink but not the runner wrapping. The parent captures the baseline between the two steps.

### 2.2 The composition extraction

`PublishGroupCommands` (`src/hardware_runtime.cc:2500-2525`) is the only publication boundary. Extract
the **composition** into a ROS-free unit that both the runtime and a scripted test call. The ROS
message build, the stamp and `publish(msg)` stay in the runtime.

Facts the extraction must preserve exactly:

- dispatch group order is `arm`, `head`, `leg`, `waist` (`src/hardware_runtime.cc:1239-1243`);
- each group preserves metadata order (`src/hardware_runtime.cc:1255-1262`);
- a joint the owner does not declare takes the last published value (`src/hardware_runtime.cc:2512-2521`);
- a joint with no prior value is skipped, not invented (`src/hardware_runtime.cc:2512`);
- `velocity` and `effort` are emitted as `0.0` (`src/hardware_runtime.cc:2515-2518`);
- `stiffness` and `damping` come from the policy metadata times the gain multiplier, with engagement
  blending from the last published gains (`src/policy_adapter.cc:292-293`;
  `src/joint_command_pipeline.cc:95-103`).

**Note on decision 8.** The master plan says the command carries `velocity` and `effort` through. The
live publisher emits zero for both. Decision 8 is satisfied by carrying the runner's declared vectors,
which are zero for these four sources. Making them non-zero would be a behaviour change and a separate
decision. G1 keeps zero.

### 2.3 The four runners and their degenerate lifecycle

These sources are not policies. They have no warmup, no readiness handshake and nothing to retire. G1
must define the seam methods without inventing behaviour:

| Method | Definition for these four sources |
|---|---|
| `Warm` | no-op returning true; the ORT sessions are built at load time, so no work exists to defer |
| `IsReady` | true while the source can produce at its declared cadence, which is always true once its session is loaded |
| `IsFaulted` | reports the global safety latch, which is today's semantics: one latch for the runtime, not per runner |
| `observation_size` | the configured width for that source |
| `Produce` | the existing result-to-target-to-`pipeline_.Step` path, returning the composed `JointCommand` |
| `Acknowledge` | bookkeeping only: update the last published position, stiffness and damping |
| `BeginOwnership` | the existing per-source pipeline re-initialisation (`src/hardware_runtime.cc:3311-3315` for tracking, `:3494-3498` for the vendor lane) |
| `EndOwnership` | invalidate the source's reference state; keep the session |
| `Retire` | release nothing, because the sessions are shared runtime members |

**Hard constraint from reconnaissance.** `Acknowledge` must **not** advance the tracking reference.
The reference advances when an inference sequence is consumed, before publication
(`src/hardware_runtime.cc:2419-2431`). Moving that side effect into `Acknowledge` would change the next
observation. Leave it where it is.

### 2.4 The hold is 50 Hz, driven by the 500 Hz loop

The master plan already states this (`section 2.4`: "`JOINT_DEFAULT hold: 50 Hz, driven by the 500 Hz
loop, no inference`"). Reconnaissance flagged the risk that a 50 Hz command would quantise the
minimum-jerk trajectory. The resolution is the plan's own wording: the hold is a 50 Hz **participant**
whose target pose and gains the runner supplies, while the 500 Hz loop keeps driving `JointDefaultStep`
so the transition trajectory advances at 500 Hz exactly as it does today.

The trajectory must not be re-derived from a 50 Hz tick index.

### 2.5 The millisecond binding

Per reconnaissance section D:

- introduce a **distinct millisecond type** for `MarkAction` and `CheckAction`, converted once from a
  distinct microsecond type at the binding. A raw `long long`, or a `/1000` applied to an
  already-millisecond value, must not compile;
- the binding fires from `PolicyManager::NotifyAccepted` (`src/policy_manager.cc:645-655`), never from
  the 500 Hz republish path;
- the four seconds-passing sites (`src/hardware_runtime.cc:2794`, `:2797`, `:2816`, `:2831`) stay
  untouched: they are gate G5;
- moving the mark to `NotifyAccepted` changes the marking rate from 500 Hz to the fresh-command rate,
  at most 50 Hz. The master plan's timing contract allows this: a 20 ms cadence against a 100 ms
  timeout allows five missed ticks. The owner must therefore produce a fresh command on every tick it
  owns, so that a benign multi-second hold keeps the watchdog fed. If a source cannot do that, its
  runner must still produce per tick.

### 2.6 Invariants this step must not break

From master plan section 3: the full robot-model joint set every cycle in group order; `velocity` and
`effort` remain zero; unchanged `safety_supervisor` thresholds and its irreversible latch; no invented
command; ownership, command and generation as one atomic unit; exact cleanup before ownership; runner
RNG isolation; per-joint gain blending from the predecessor's last published gains; no bundle format
change.

## 3. Deliverables

1. A ROS-free composition unit plus its tests.
2. A deterministic canonical trace sink recording tick, generation, runner, group, joint names,
   position, velocity, effort, stiffness and damping. It must not record clocks.
3. A scripted harness that drives the standing and PPO paths from fixed inputs.
4. Four runner adapters behind the seam.
5. The millisecond type, the binding, and a conversion test that fails when the binding is reverted to
   the seconds form.
6. Every existing CTest target still passes.
7. One live recorder smoke test, per decision 23: a bounded headless engagement recorded with
   `x2_record_run`. Parent-run, because it needs the ROS container and the vendor simulator.

## 4. Verification, parent-owned

- The existing CTest targets pass.
- **The restated criterion, decision 22:** the canonical ROS-free command stream is byte-identical to the
  G1a baseline for scripted standing and PPO scenarios. The publisher's `this->now()` stamp, wall-clock
  fields and DDS delivery are excluded, because they cannot be identical across runs and they are not
  what the refactor changes.
- The millisecond test fails when its fix is reverted, and the handoff names the revert that was tried
  (decision 19).
- One live smoke test, decision 23: a bounded headless engagement starts, engages, publishes the full
  joint set and does not latch. This is integration evidence only. It is not an identity test, and it is
  not evidence of stability.
- No new ROS or ONNX Runtime dependency in the composition unit or the seam.

**Limit of the identity claim.** In G1a the scripted harness drives the command pipeline directly, so the
comparison proves that the runner wrapping and the manager preserve the command path. It does not cover
`ControlLoop`'s own dispatch, namely `active_policy_` selection and generation acceptance, because that
code lives inside the ROS runtime and is not reachable from an offline harness.

## 5. Not in G1

The four seconds-passing call sites (gate G5); any watchdog threshold change; the D5, VAE and
reference-tracker runners (gates G2 and G3); bundle formats; aarch64 packaging; hardware.

## 6. Owner decisions

**Q1. The pass criterion is restated.** Decided 2026-10-09 (+08), decision 22 of the master plan. The
criterion becomes: the canonical ROS-free command stream is byte-identical before and after, for
scripted standing and PPO scenarios. The live recorder is never used for identity, because two live
runs cannot be byte-identical.

**Q2. The live recorder smoke test is in G1.** Decided 2026-10-09 (+08), decision 23 of the master plan.
One bounded headless engagement, run by the parent, recorded with `x2_record_run`. It shows that the
refactored controller still starts, engages and publishes the full joint set without latching. It is
integration evidence, not an identity test and not evidence of stability.
