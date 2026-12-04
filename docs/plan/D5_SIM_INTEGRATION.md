# D5 simulation integration contract and schema notes

Historical integration record. Its separate `a+8` activation mapping is superseded by the
[standing-to-guided keyframe plan](PLAN-diffusion-keyframe-guidance.md) on 2026-10-11 (+08).
Current `a+8` opens the reference picker; the manager accepts the first guided action before ownership transfers.
Current live simulation uses zero-filled history and launch-time worker preload.
The sections below retain the earlier integration evidence.

Scope: the integration seams this lane owns.  Frozen component interfaces stay as declared in
`docs/plan/D5_SIM_INTERFACES.md`; the components themselves are unchanged.  This note is the
handoff record for the shared wiring, the new configuration schema and the operator surface.

## Policy store and selection

| Item | Value |
| --- | --- |
| Family | `PolicyFamily::DIFFUSION_TRACKING`, name string `diffusion_tracking` |
| Store layout | `<store>/<name>/descriptor.json` + the exactly declared asset closure |
| Bundle directory | `<store>/<name>` (the descriptor must live inside it) |
| Selection | `--tracking-policy <name>` (same flag as the PPO/VAE/vendor families) |
| Collision rule | a `.onnx` or `.yaml` candidate with the same name is a duplicate identity and is refused |
| Legacy VAE directories | never read as D5 bundles (the descriptor must declare the D5 family) |

`simulation_only` is enforced twice and before a command runtime exists: at named resolution
(`ResolveNamedPolicy`) and in the shared command-readiness gate
(`ValidateLoadedPoliciesCommandReady`).  A robot/default configuration has no `sim.diffusion`
block, so it cannot select the family at all; there is no `--hardware` escape hatch.

## New configuration schema (`sim.diffusion`)

| Key | Required | Meaning |
| --- | --- | --- |
| `snapshot` | yes | the shim's coherent read-only packet (`X2_DIFFUSION_SNAPSHOT` must name the same path) |
| `segment_id` | no (default `d5_sim`) | stable engagement identity recorded in every bootstrap receipt |
| `expected_bodies` | yes | the frozen 20 body names in contract order; the reader rejects an unresolved or reordered packet |
| `expected_model_identity` | no | when present, the packet's model identity must match |
| `expected_trial_generation` | no | when present, the packet's trial generation must match |
| `worker_executable` | no | planner-worker path; default is the sibling binary of the running controller image |
| `request_channel` | no | private unix-socket path; default `<short /tmp path>_<pid>.sock` |

`config/hardware/x2_sim_diffusion.yaml` is the new opt-in simulation config.  No robot config and
no existing simulation config was modified.

## Operator surface

| Key | Behavior |
| --- | --- |
| `a+7` | queue the reference bootstrap. The owner thread enters BOOTSTRAPPING with the frozen `tennis_001` reference driving the existing command path; each command-path commit records one history pair. When the eighth pair is recorded the reference STOPS commanding and the discarded warmup (3 owner decodes + one bounded planner request) runs on the owner thread, which ends in READY |
| `a+8` | explicit READY -> ACTIVE only. No warmup, no inference: the keyboard handler only queues it |
| `0`/`1`/`a+3`/`a+4`/`a+6` | unchanged. A switch away from the D5 lane closes its worker and requires a fresh `a+7` |
| `a+4` while the D5 lane is active | refused with an explicit message (this run has no PPO tracking policy); `a+3` leaves the lane |

Initial owner is the existing JOINT_DEFAULT hold or the standing RL policy.  The bundle's own
joint order, nominal pose, action scales and PD gains drive the pipeline; the standing gains are
never substituted.  The pre-engagement JOINT_DEFAULT pose must match the bundle's nominal pose
within the shared tolerance, exactly as for the VAE lane.

## Ownership split (frozen)

| Thread | D5 duty |
| --- | --- |
| keyboard | cheap checks plus one atomic queue write for `a+7`/`a+8`; never blocks, so `0`/`1` keep stop priority |
| 500 Hz control loop | freshness/generation checks, commit the action once, and post ONE receipt token into the lane's mailbox. It never touches history, the reference clock or the owner runtime |
| 50 Hz owner thread | drains the mailbox, applies the receipt to the owner runtime, records the history pair and only then advances the reference clock and the previous action; runs the discarded warmup; runs the explicit activation |

- The lane returns a token (the produced bootstrap command token or the dispatched execution id).
  A receipt that matches no produced command is counted (`unmatched_receipts`) and mutates nothing;
  a rejected command is counted (`refused_receipts`) and records no pair and no reference advance.
- The reference clock advances only inside the drain, after a matching accepted commit, so a
  produced-but-uncommitted command leaves the reference where it is.
- The receipt mailbox is bounded (64 entries, then counted overflow) so the 500 Hz loop can never
  block on it.
- The active receipt carries the policy generation from the dispatched plan's provenance, because
  the owner bumps its generation on warmup and on activation.  The receipt's sample id, control
  tick and execution id come from the dispatched result.
- Past the frozen eight-pair prefix no reference command is produced, recorded or implied: the
  bootstrap history is exactly the eight committed pairs.
- Latch/stop invalidates the D5 command identity immediately; the worker is closed and reaped on a
  switch or at shutdown, and `diffusion_cleanup_confirmed` records the outcome.
- A receipt that does not match is fail-closed: the owner keeps the pending execution, so no new
  action can be dispatched and the existing action watchdog decides.

## Measured startup timing (qualifies the whole startup gap)

Measured on this host with CPU ONNX Runtime 1.23.2 and the real closure
(`evidence/integration/validation.log`):

| Step | Measured |
| --- | --- |
| worker start + denoiser session after `exec` | 0.17 s |
| discarded warmup after the eight-pair prefix (3 decodes + 1 bounded planner request) | 0.26-0.30 s |
| first dispatched owner action after explicit activation | 0.28-0.37 s |

The action watchdog is `safety.action_timeout_ms = 100`.  With the frozen lifecycle the whole gap
from the eighth committed pair to the first ACTIVE action - the discarded warmup, the operator's
`a+8`, and the first planner round trip - has NO commanded owner, and every part of it exceeds the
watchdog, so **live activation is blocked on this CPU backend**: the controller latches damping
inside the startup gap.  Frozen semantics are unchanged (no watchdog extension, no re-freshened
command timestamp, no hold of an older action, no unrecorded VAE command continuance, no synthetic
or standing history).  The gap is recorded as one `diffusion_ready_no_commanded_owner` evidence
event plus the normal `action_stale` latch.  A bridge or an owner for that window, if wanted, is a
separate approved change: what commands the joints between the eighth pair and the first ACTIVE
action is the smallest open question.

## Local verification (no ROS)

`evidence/integration/run_checks.sh <bundle_dir> <oracle_fixture.json>` builds and runs the
numerics, runtime, sim-provider, bundle, numeric-harness and integration suites with the exact
CMake source lists; `evidence/integration/run_legacy_checks.sh` runs the affected ROS-free legacy
suites.  The ROS/ament package build is a separate, parent-managed private container step.
