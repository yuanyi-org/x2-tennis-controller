# G6 — synchronous manager cycles

Date: 2026-10-10 (+08).
Status: implementation authorized; acceptance pending.

## Goal and authority

Use one 50 Hz manager loop. The manager owns separate runner objects.
PPO, standing, vendor and VAE inference runs in the calling manager tick.
Only diffusion denoising and slow diffusion preparation run in the background.
The 500 Hz publisher continues to read the atomic command snapshot.

This plan supersedes the earlier separate-loop / push-slot proposal.
It also supersedes the rule that all `Produce()` calls must be non-blocking.
It does not authorize long model loading or denoising on the manager thread.

The user approved these decisions:
- Remove the proposed 10 ms denoising wait.
- If the successor cannot produce an accepted first action, run the predecessor.
- Permit a blocking diffusion mode for simulation-only tests.
- Use `ds-oc/deepseek-flash:high` for implementation subagents.
- Keep research code simple. Add only minimum unit tests.

## Cycle

1. Collect the adaptor output for the owner and requested successor.
2. If a prepared successor can take over, compute and validate its first action.
3. On success, commit one successor command and acknowledge it in this tick.
4. Otherwise, compute, validate and acknowledge the predecessor action in this tick.
5. Publish one atomic owner / generation / command snapshot.

An ordinary tick runs only the current owner. A failed transfer can run two inferences.
Do not compute an owner action that will be discarded on a successful transfer.
Use the existing handover context before the successor's first command conversion.
Preserve previous-action seeding, measured pose, gain blending and reference hold.
Do not advance the predecessor reference for a tick where the successor takes over.
A failed successor must not latch or stop a healthy predecessor.
An owner fault still follows the existing fault path. No invented fallback action.

Keep existing method names where practical. `Produce(observation, tick)` can remain.
For fast runners it now calls the engine directly and returns the current action.
`Acknowledge(true)` updates accepted previous action and reference state in the same tick.
A rejection records no reference/history step. No speculative state or rollback system.

## Diffusion

Reuse the existing D5 lane and spawned planner worker. Do not add another denoiser scheduler.
Preparation may retain a small background thread because it can take hundreds of milliseconds.
Once prepared, the manager calls input construction, `backend.Step`, action conversion,
activation and acknowledgement directly. Remove their service-thread request/response round trip.
Transfer backend ownership from preparation to manager only after preparation completes.
Standby and reset must not race preparation. Preserve the existing stop and cleanup mechanism.

The active step polls completed denoising results without waiting.
It adopts a valid newer plan through the existing scheduler.
It submits a new request when the existing scheduler admits it.
It decodes the plan row for the current tick with current measured conditioning.
It must not repeat one fixed latent or refresh an expired plan's source timestamp.
Preserve the existing plan-horizon, source-age, generation, RNG and receipt rules.

Keep blocking test behavior in test utilities or test-only options if possible.
Use a bounded wait; do not enable it in a commanding controller or hardware mode.
A test's virtual clock must not be mistaken for measured real-time throughput.
If a runtime switch is necessary, ask the parent before adding a public CLI/config option.

## Scope and simplicity

Preserve model assets, numerical contracts, the full joint set, command composition,
atomic snapshots, generation checks, watchdog thresholds and simulation-only D5 refusal.
Keep the 500 Hz publisher independent of slow inference and preparation locks.
Keep existing session preload. Do not redesign model factories or state estimation.

Delete obsolete fast-runner service requests, completion slots and thread state.
Do not introduce a new framework, scheduler, generic transactional state or telemetry system.
Use simple counters only where necessary to verify the changed path.
Do not claim 20 ms compliance without measurement of real models.
Do not create catch-up bursts after manager overruns.

Deferred items, all **closed** by decision on 2026-10-11 as not required: key-to-lane behavior, G4
bootstrap chain, TensorRT qualification, hardware use, faulted-runner recovery. None is implemented,
so there is no automatic runner recovery and the lane keeps `zero_fill`. The refactor owes nothing
further.
Settled since this plan: G5's four watchdog unit sites are fixed (commit `b22a875`, 2026-10-11); the
recorder now records the command, the gains and 79 observation channels, and the operator closed the
recording-cadence item; standing settle diagnosis is closed as not a refactor acceptance item.
Do not preserve old asynchronous tests by keeping a second fast-runner execution mode.
Update or remove tests whose only contract is the superseded non-blocking fast inference rule.
Keep other existing regression tests unless they contradict an approved decision.

## Minimum validation

Use existing binaries and test helpers. Add no test framework.
- Fast runner: one call returns the current scripted action; acknowledgement affects next input.
- VAE: successive accepted ticks advance reference; rejection does not advance it.
- Handover: failed successor leaves predecessor running; success commits once with correct seed/blend.
- Diffusion: busy denoiser still permits same-tick current-row decoding; next row uses new conditioning.
- Test-only blocking helper: bounded completion or explicit failure; no controller-mode exposure.

Run affected existing runner, manager, command-path and diffusion suites once.
Compare the canonical command stream with the saved G1a baseline.
Explain differences rather than silently changing the baseline.
No exhaustive mutation/revert campaign, timing sweep or flaky 99% wall-clock assertion.
A scoped ROS build uses a private build/install prefix. Parent manages long builds.
No simulator, DDS publishers, robot, remote GPU or deployed binary operations in this phase.

## Implementation ownership

Classification: multi-seam. Source runners and D5 backend stepping have separate tests.
All writers run serially in one isolated execution worktree copied from the dirty G2b state.
This avoids conflicting edits and does not require committing unfinished G2b.

| Step | Owner | Edit boundary | Handoff |
|---|---|---|---|
| 1 | fast-runner worker | source_runners, vae_runner, related engine implementation if needed; runner_tests | focused checks and changed-file list |
| 2 | diffusion worker | diffusion_runner, diffusion_lane_backend, required D5 test utility/runtime hook; diffusion_runner_tests | focused checks and changed-file list |
| 3 | integration worker | policy_manager, policy_runner comments, hardware_runtime schedule; manager tests and build wiring | focused regression results and final limitations |

Step 2 does not rewrite Step 1. Step 3 integrates completed components only.
Any contract mismatch goes to the parent; no architecture expansion by a worker.
Workers do not commit, stage, push, merge or launch more subagents.
Parent inspects the final diff and manages build validation before acceptance.

## Evidence boundary

The 25 Hz observation is historical G2b evidence, not a measurement of this design.
A synchronous call removes that specific request/acknowledgement round-trip mechanism.
Actual 50 Hz performance is now measured: 49.98-49.99 Hz of accepted commands with a p99 tick wall
time of 3.5 ms ([measurement](../../orchestration/2026-10-11/G6-LIVE-MEASUREMENT-20261011.md)). Stability was observed in three
operator trials - one fall, two runs without a fall - and is **not** a stability qualification.
Standing settle parity is closed as not a refactor acceptance item.
The earlier claim that 25 Hz necessarily violates the 100 ms watchdog was incorrect:
a 40 ms action interval is below 100 ms, although it changes the policy control cadence.
The watchdog unit defect was **fixed** on 2026-10-11 (commit `b22a875`): an action gap above 100 ms
in an RL mode now latches damping.
