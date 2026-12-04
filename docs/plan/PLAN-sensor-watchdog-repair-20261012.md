# X2 controller sensor-watchdog repair

Date: 2026-10-12 (+08).
Baseline: `140d787`, primary checkout `/home/agiuser/projects/x2_docker`, branch `main`.
The operator authorizes local repair and DeepSeek delegation.

## Scope and authority

Fix confirmed shared-state defects and add bounded receive-path diagnostics.
Keep the 100 ms critical timeout and existing sensor classes unchanged.
Preserve stop priority, the irreversible first-reason latch, policy behavior, and default configs.
Change no estimator filter, model, gain, planner contract, or executor topology.
No commit, push, release, install, robot access, or robot test in delegated stages.
The earlier read-only robot inspection does not authorize a diagnostic robot run.

## Evidence

- [Operator audit](../../../data/20261012T032708Z_investigate-uwb/analysis_sensor_stale/SENSOR_STALE_REPORT.md).
- [Read-only follow-up](../../../data/20261012T032708Z_investigate-uwb/analysis_sensor_stale/followup-readonly/FOLLOWUP.md).
- Supervisor source equals deployed `5553616` before this repair.
- Callback writers hold `sensor_mutex_`; supervisor readers do not hold it.
- Sensor registration can grow the vector during concurrent reads.
- Action freshness crosses manager/control threads without synchronization.
- Latch publication precedes reason/detail writes.
- All three stale runs hold all 100 measured fields unchanged before their latch.
- Existing logs cannot establish the stall cause.

## Implementation topology and ownership

This is multi-seam work. Safety state and receive diagnostics have independently testable contracts.
All writers run serially in the primary checkout. No writer overlaps another writer.

| Stage | Decision and owned files | Next gate | Durable handoff |
| --- | --- | --- | --- |
| Safety core | `safety_supervisor.{h,cc}`, focused core tests only | Concurrent freshness/latch tests; 100/101 ms boundary; existing safety tests | Managed `sensor-watchdog/core.md` |
| Receive diagnostics | New ROS-free bounded diagnostic helper and its tests only | Entry/exit/count/header/lock-wait snapshots; stalls and clock boundaries | Managed `sensor-watchdog/diagnostics.md` |
| Runtime integration | Runtime header/source, CMake, runtime-facing tests, focused operator docs | Pre-register before threads; callback integration; observe-only/latch evidence; build | Managed `sensor-watchdog/integration.md` |
| Independent review | Read-only actual diff against `140d787` | Source-proven P0/P1/P2 findings; concurrency and output-path audit | Managed `sensor-watchdog/review.md` |
| Parent acceptance | Inspect diff; repeat focused tests and build through owned monitors | Exact changed-source evidence; unresolved limits stated | Final repository record |

Safety-core APIs remain compatible until runtime integration adopts explicit registration.
The registration API must preserve never-seen-source semantics; do not arm sensors with fabricated samples.
The core handoff must explain ownership and synchronization of every supervisor field.
The diagnostic helper must have bounded storage and no unbounded queue or per-message file output.
Runtime integration consumes the two component handoffs. It does not redesign the component algorithms.

## Acceptance

- All supervisor reads/writes used across threads have a defined synchronization contract.
- Publish latch metadata coherently before readers observe the latch.
- No production sensor-vector growth after runtime threads start.
- Preserve first-sample arming and first-reason-wins behavior.
- Keep safety data tied to committed sensor state. Diagnostic callback entry alone must not refresh safety freshness.
- Per-topic evidence separates callback entry, completed update, receipt age, source-header age, callback gap, and sensor-lock wait.
- Diagnostics expose an in-flight callback and continue in observe-only and latched modes.
- No high-rate log flood or blocking file write inside callbacks.
- Add deterministic concurrent tests and focused runtime wiring checks.
- Use ThreadSanitizer when feasible. Record environment refusal separately from code failures.
- Tests/builds use bounded commands, real exit status, and exact owned cleanup.
- Shared build/install trees stay untouched unless parent explicitly owns their use.
- Software repair does not establish the historical stall cause or physical reliability.

## Execution limits

Use `ds-oc/deepseek-flash:high` for every child. Do not substitute another model.
Every child shell call must return within about 120 s.
Use 30 s for inspections, 60 s for small tests, and 120 s for focused suites.
For longer jobs, prepare a script and ask the parent to run a monitor.
After a timeout, inspect the failure before another attempt. Never kill broad process patterns.

## Accepted review repairs

The first private x86 build and nine CTest suites pass. Parent component sanitizer checks pass.
The first reviewer confirms the safety synchronization repair but identifies evidence defects.
The parent requires the following repairs before acceptance:

- Reserve receipt-age `-1` for unavailable samples. Report 0 when a concurrent commit follows the supplied snapshot clock.
  Keep real completion and snapshot timestamps. Document the saturated age; do not invent a timestamp.
- Remove event JSON truncation in the existing `EvidenceLog::Event` formatter. Test escaped long diagnostic details and all seven topics.
- Expose callback-entry age/time and source-stamp delta. Document lifetime maxima and their attribution limit.
- Capture the sensor-latch diagnostic in the same iteration, immediately after the sensor check, before other sensor locks.
  Keep capture separate from formatting/file logging. Do not delay command damping with diagnostic output.
- Compare noncritical stale group names, not changing ages. Report stale-set transitions with their measured ages.
- Release the latch metadata mutex before stderr output. Preserve complete publication and first reason wins.
- Correct operator triage: callback gaps alone do not prove source silence or exclude delivery/executor delay.

Repair owners resume serially: receive helper, safety core, runtime/evidence integration, then reviewer.
Runtime repair authority now includes `evidence_log.cc` and focused evidence tests for the truncation defect only.
No generic event framework, new logger, executor redesign, or robot activity is authorized.

## Status

Software repair accepted on 2026-10-12 15:22 (+08).
[Acceptance record](../../orchestration/2026-10-12/SENSOR-WATCHDOG-ACCEPTANCE-20261012.md): revised private x86 build and 10/10 suites pass.
Parent component sanitizer checks pass with zero warnings. Source snapshot matches 172/172 files.
Changes remain uncommitted. Historical stall cause and live runtime cost remain unknown.
Robot build, installation, and an observe-only trial need new authorization.
