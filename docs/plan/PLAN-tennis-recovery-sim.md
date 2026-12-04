# X2 tennis motion → zero-velocity recovery: simulation plan

## Goal and scope

Run the existing disturbance-trained velocity policy in shadow while a tennis tracker controls X2, then automatically transfer command ownership to zero-velocity recovery. First establish correctness and measure recovery in simulation; do not claim hardware readiness or retrain policies.

Target: `/home/agiuser/projects/x2_docker`, branch `main`, initial HEAD `2896b22dfa103401537591e004b3d6d4064150b8` plus the pre-existing dirty working tree. Preserve all existing work. Baseline snapshot and hash manifest: `/home/agiuser/projects/.pi/tennis-recovery/20260924T120256/`. No commits, stashes, resets, releases, robot connections, or hardware commands.

## Implementation contract

- Opt-in under simulation configuration; disabled behavior and shipped hardware settings stay unchanged. Reject unsupported policy families/configuration rather than guess.
- One command publisher. While tracking owns outputs, evaluate zero-command velocity observations/inference in shadow without affecting active tracking state or accepting unsent shadow actions as actual previous commands.
- Verify the velocity policy's actual feed-forward/history and previous-action contract. Map joint names, defaults and scales explicitly. Preserve the existing active-policy raw-action convention; document the precise applied-command representation used for the shadow policy and handover.
- Drive exact-once handover from accepted/cached motion-reference progression, not elapsed wall time or an inference lookup that runs ahead of the reference used by the action. Settle holds do not consume the motion. Validate the selected model's endpoint against its embedded motion table; a declared per-model endpoint is acceptable if accompanied by exact model/hash and table evidence. Do not infer length from a filename.
- Default direct handover; configurable earlier frame and short transition for experiments. If blending is supported, blend physical targets and gains with correct joint mapping rather than raw action vectors. Do not insert a damping pulse or re-run joint-default during a successful handover.
- The automatic simulation recovery path need not satisfy the manual near-still gate, but must preserve sensor/action freshness, finite-output checks, command limits and damping priority. Leave manual gate unchanged.
- Protect generation/sequence ownership against in-flight tracking results, stale shadow results, stop, re-entry and resets. A failed shadow inference must not silently take over; record failure explicitly and follow a documented safe simulation failure path.
- Record policy/model identities, configured and actual switch frame, shadow freshness and inference cost, transition mode, command/gain discontinuity and recovery events. Do not break current evidence/tracing contracts.

## Work topology and lane board

Implementation is one tightly coupled runtime handover seam: snapshot assembly, inference ownership, action acceptance, transition and focused tests share state/generation contracts in `hardware_runtime.*`. Splitting these between concurrent writers would create overlapping ownership. No parallel source mutation.

| Stage | Owner | Boundary | Gate / handoff |
|---|---|---|---|
| Implement handover | Luna worker | Controller runtime/config and narrowly necessary helpers/tests; simulation opt-in example and usage docs | Focused tests, isolated build, exact changed-file list and handoff report |
| Simulate recovery | Luna delegate | Source read-only; isolated build/run/log/temp configuration files only | Paired off/on dynamics trials and bounded evidence report |
| Review correctness | Fresh Luna reviewer | Source read-only; compare to initial snapshot, not all unrelated dirty changes | Findings with source evidence; parent disposition |
| Accept / fix | Parent | Inspect delivered diff, resolve valid findings, rerun affected checks | Final commands, artifacts, actual outcomes and limitations |

All subagents use `lingzhi/gpt-5.6-luna`. Execute within one asynchronous subagent workflow. Do not switch model or execution protocol after an infrastructure failure without reporting it.

## Validation

1. Focused tests: feature disabled; config rejection; named-policy endpoint binding; shadow never publishes/overwrites tracker previous action; mapping/default/scale conversion; settle-hold and endpoint boundary; exactly-once switch; non-unit/fractional frame advance if supported; stale/generation mismatch; stop and re-entry; physical blend endpoints; no normal-handover damping gap.
2. Build in an isolated build/install directory rather than overwriting the existing container workspace or release artifacts. Inspect both actual ONNX contracts and clock/table bounds.
3. Dynamic trials start with `baseline-tennis-001` and `baseline-tennis-002`, preserving these names. Compare recovery disabled versus enabled at the validated endpoint, with 10 seconds of recovery observation. If these execute cleanly, extend to available `projected-gravity-tennis-*` policies within a bounded matrix. Only sweep earlier handover/short blend when useful; report parameters rather than silently tune.
4. Use the existing X2 simulator and same controller code, with loopback-only/isolated DDS settings wherever supported. No robot traffic. Do not stop or replace an existing process owned by the user or another session. Own and clean up only trial processes. Harness must exert zero force during evaluated motion and recovery; no resets/support forces masquerading as success.
5. Report actual policy transition, robot height/orientation/velocity where observable, any falls or damping latch, finite command/gain jumps, inference timing, and post-switch duration. A falling trial is experimental evidence, not a reason to hide results or alter thresholds. Distinguish failures before handover from recovery failures. If unavailable dependencies or transport isolation prevent dynamics trials, state that explicitly and supply the exact reproducible run procedure.

## Completion

Implementation/tests and simulation evidence must be reported separately. Pass/fail a bounded trial, not universal robustness. No hardware deployment or trained-policy changes in this task.
