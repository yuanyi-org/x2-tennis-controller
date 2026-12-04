# Root-state integration: final preparation repair

Date: 2026-10-12 (+08).
Baseline: `46907d2`.
Review: `c72af580-ec3d-4501-9654-81ba9b6f7018`, child `2e150d11-508d-43ad-ab06-8db02eeab7a5`.

## Accepted defect

A fresh explicit request during an old in-flight preparation can disappear.
`Warm()` changes the cancellation epoch, but its early return does not retain the request.
The old completion becomes invalid; no request remains to start the new preparation.
The standby path also reads `warm_requested_` without its mutex.
A request during backend standby can disappear when the episode resets.

## Scope and ownership

This is one preparation-lifecycle seam.
One serial writer owns `diffusion_runner.{h,cc}`, its focused tests, and the existing handoff.
The writer must preserve explicit cancellation, predecessor standing ownership, and generation rules.
The writer must test requests during both blocked preparation and blocked standby.
A stale completion must not revive a cancelled request or fault a newer request merely through stale tags.
An idempotent warm call must not create unwanted preparation after ownership ends.
The independent reviewer checks this fix and the narrow affected lifecycle.
All children keep `ds-oc/deepseek-flash:high`.

No commit, package generation, deployment, robot operation, filter tuning, or gain change.
The parent independently tests the completed package-support helper and patched replay harness.
The parent runs aarch64 validation only after the source writer finishes.
