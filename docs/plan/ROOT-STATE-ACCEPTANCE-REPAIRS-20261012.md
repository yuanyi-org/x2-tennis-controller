# Root-state integration: acceptance repairs

Date: 2026-10-12 (+08).
Baseline: `46907d2`. First implementation workflow: `4463c0d8-7e9f-45a0-b22c-0f7848fb9a5c`.

## Parent disposition

The first workflow finishes, but the parent does not accept the implementation yet.
The reviewer reports a P1 despite its `OK with notes` verdict.
The parent treats that P1 as a blocker.
The original implementation authorization covers the repairs and release-helper implementation below.
It does not authorize release generation, deployment, or robot operation.
All children keep `ds-oc/deepseek-flash:high`.

## Ownership

Classification: two source seams, with serial writers in the primary checkout.

| Lane | Scope | Files | Required evidence |
| --- | --- | --- | --- |
| Repair | Hardware state validity and loss lifecycle | provider, world-state assembler, runtime, narrow manager/runner cancellation if required, affected tests and handoff | 100 ms current sensor age; stable capture provenance; cancellation cannot auto-promote; later state loss still requests standing |
| Package support | Complete D5 closure selection and copy | `cross-aarch64/container/package_policy_assets.py`, package/manifest helper consumers, focused package tests and handoff | descriptor/assets/references preserve names and hashes; containment; copied closure loads; existing VAE/PPO behavior preserved |
| Recheck | Read-only review of both source seams | current source and saved outputs only | named findings resolved; no new current defect; exact remaining limitations |

Each writer produces a durable managed handoff before the next writer begins.
No source-changing parent action overlaps these writers.

## Accepted repairs

1. Recompute sensor age in `HardwareStateProvider::Latest()`.
   The last accepted stamp can otherwise exceed 100 ms while receipt age stays below 100 ms.
   Return the current sensor age and derive a stable monotonic capture instant from real receipt time and accept-time sensor age.
2. Fix the standing-handover flag.
   Cancellation during preparation must not consume the standing-handover request.
   A refused standing request must not silently disable all later attempts.
3. Cancel preparation in fact, not only in a runtime flag.
   A warming D5 runner must not acquire commands automatically after state recovery.
   Use the smallest explicit manager/runner cancellation seam if needed.
   Keep healthy standing ownership and exact cleanup.
   A cancelled preparation requires a fresh operator request.
4. Add observed acceleration norm and relative height to diagnostic evidence.
   Do not infer acceleration convention from the lack of a source definition.
   Earlier capture measurements show gravity in the recorded IMU signal.
   Physical height accuracy remains unknown.
5. Complete the D5 asset-copy branch and its manifest/package consumers.
   The operator cannot test an aarch64 release that lacks the selected policy closure.
   Keep C++ as the contract authority; no second general schema system.

## Additional contract check

Hardware root height starts at a relative zero origin.
Existing guidance preserves reference absolute height and applies horizontal alignment only.

**Parent decision, 2026-10-12 (+08): authorize option A for the hardware source only.**
Map the reference frame-0 height onto the measured relative engagement height.
Apply one constant vertical translation to all reference root and body positions.
Keep reference height differences, body-root offsets, and velocities unchanged.
Keep measured state, horizontal alignment, and simulation reference-absolute alignment unchanged.
This conversion selects a coordinate origin; it does not estimate absolute height or ground height.
Relative-height drift remains unmeasured. Do not claim a small error or an established bound.
Test nonzero engagement height, both keyframe offsets, body/root consistency, and normalized root-z channels.
No frozen bundle, packer, or numerical contract change is authorized.

## Deferred or evidence-dependent

- Nonzero future-skew tolerance needs measured clock evidence; no arbitrary tolerance change.
- The 50 ms propagation-step limit is explicit in code; do not infer a safe replacement without a focused test.
- No filter tuning and no raw-UWB speed gate.
- No physical tracking-quality claim.

## Validation ownership

The parent runs the standalone node replay and watchdog under monitors.
Those jobs do not mutate controller source.
The parent performs aarch64 validation after source repairs finish.
No child reruns a timed-out command without diagnostics.
Every child bash call stays within 120 s and preserves the tested exit code.
The independent reviewer must return `BLOCK` for any unresolved P0/P1 contract defect.
