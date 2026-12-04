# Flow bundles carry guidance references

Status: bundle support DONE and proven. The guided *engagement* on flow reaches the warmup and then
latches; that part is open. Recorded 2026-10-17.

## Decision

A flow bundle may declare `guidance_references`. The guided engagement is a request overlay: it
fixes complete future state rows in the window, and both samplers restore those rows after every
update. It is therefore not a sampler variant, and the earlier rule ("a flow bundle has no guidance
references") was a policy choice, not a capability limit.

## What changed

| Place | Before | Now |
|---|---|---|
| `tools/diffusion_d5/build_bundle.py` | refused `--guidance-reference` for `euler_x0`, in two places | accepts it; emits the key for both shapes |
| `src/policy_family_flow_tracking.cc` | `a`+8 refused with a fixed message | not claimed, so the byte falls through to the one guidance menu |
| `src/flow_lane_backend.cc` | a guided selection failed the flow contract check | accepted; the shared lane owns the clock |
| `src/policy_catalog.cc` | `guidance_selected` refused for a flow sampler | allowed; the three reference-driven **history** options stay refused |
| `src/hardware_console.cc`, `src/hardware_diffusion_host.cc` | help and menu text said "diffusion only" | "diffusion or flow" |

Tests updated to the new policy: `flow_runner_tests`, `diffusion_integration_tests`,
`tools/diffusion_d5/tests/test_bundle_tools.py`.

## Evidence

- Tooling: `test_bundle_tools.py` **970 checks**, `test_guidance_reference.py` **44 checks**.
- C++: `flow_runner_tests` PASS, `policy_family_host_tests` PASS, `diffusion_bundle_tests`
  **282 checks** including the rebuilt flow bundle as a real-source closure.
- Bundles rebuilt from the installed flow bundles with all 36 references. Every descriptor field is
  identical to the previous bundle except the added `guidance_references`; the denoiser bytes are
  unchanged. Installed as `flow36-baseline` and `flow36-dropout20`; the previous directories are
  preserved at `~/projects/flow-refs-build-20261017/backup/`.
- `--list-policies`: both flow bundles `valid`. `--check-config`: PASS.
- Engagement, `flow36-baseline`, reference `r3` (= vgk000, 453 frames), GPU provider:
  selection accepted, `[D5-prepare] bootstrap entered guided=1 pairs=8`, ownership moved to flow,
  then `[safety] LATCH: action_stale (101 ms)`.

## The picker alphabet (found by this run)

`ClassifyVaeMenuByte` treats `0` and `1` as stop keys and only accepts rid digits `3..9`, so the
first reference is `r3`, not `r1`. Two-digit ids continue in base 7 (`r33`, `r34`, ...). All 36
references are addressable; the printed menu uses the canonical token.

## Build and launch (corrected 2026-10-21)

The sim controller is built **inside the container** and installed into the container's own
workspace. That is the documented lane (`README.md:60-77`, `build_controller.sh:36-38`):

```bash
./build_controller.sh sim    # docker exec into x2-humble; colcon build --paths ~/union_aimdk_msgs <checkout>
```

Artifact: `/home/dev/ws/install/x2_rl_deploy_controller/lib/x2_rl_deploy_controller/x2_rl_deploy_controller`.
`start_controller.sh` reads only `$HOME/ws/install/setup.bash`, so an in-tree build
(`x2_controller/install`) or a `/tmp` install prefix is invisible to it. A stale binary there was
the cause of an earlier "flow sampler has no guided variant" refusal; rebuilding fixed it
(16,216,448 B, 2026-10-21 22:04, refusal string 0, `--check-config` PASS with no variables).
`~/ws` persists across reboots and container restarts; it must be rebuilt only when the container
is recreated.

## Open: the guided engagement stops after a few planned steps

Two runs, both reaching guided control and then latching on the 100 ms action watchdog.

**Run A (2026-10-17).** `stage=warmup polls=0 samples=1 lifecycle=bootstrapping ready=0
warmup_pending=1 pairs=8`, then `action_stale`, with no plan recorded.

**Run B (2026-10-21, GPU, `x2-humble`, rebuilt binary).** Ten owned steps executed normally and then
the watchdog latched:

```
[d5step] tick=2644 n=10 total_ms=3.8 build_ms=0.5 consume_ms=1.2 submit_ms=1.1 poll_ms=0.1 \
         select_ms=0.0 decode_ms=0.7 status=action detail=raw latent decoded at the execution tick
[safety] LATCH: action_stale (no fresh valid action for 101 ms (limit 100 ms))
```

Facts that follow from the code, not from inference:

- The `[d5step]` line is not a fault. `diffusion_runtime.cc:2358` prints it only for a step of
  30 ms or more, or for one of the first ten owned steps. `n=10` selects the second rule.
  `status=action` and the `raw latent decoded at the execution tick` detail
  (`diffusion_runtime.cc:2592`) are the normal, non-fallback branch. 3.8 ms is the GPU path.
- `MarkAction` has one caller, `PolicyManager::NotifyAccepted` (`policy_manager.cc:518`, wired at
  `hardware_adoption.cc:613`). `action_stale` therefore means the manager accepted no command.
  With `action_timeout_ms: 100` (`x2_sim_diffusion_gpu.yaml:81`) at 50 Hz, that is six missed ticks.
- Ten accepted steps are 200 ms of guided control. The lane produced actions, then stopped.

**This disproves the earlier warmup hypothesis**, provided run B used the guided keys: the guided
bootstrap completed, the eight pairs filled, `warmup_pending` cleared, and at least one guided plan
was executed. The stall is after the guided start, not in preparation. Do not change
`reference_pairs_start` for this.

`Consume()` returns `WAITING_FOR_PLAN` only when no plan was ever accepted
(`diffusion_runtime.cc:995`), and an accepted plan is replayed as fallback ticks. So a 100 ms gap
after actions started comes from one of three paths. Each prints its own line:

| Path | Line |
|---|---|
| Runner fault | `[D5-runner] fault: <reason>` |
| Fatal status or reset | `[D5] lane stopped: <reason>` (`hardware_diffusion_host.cc:113`) |
| Manager rejected the command | `successor_output_rejections` / `owner_output_rejections` (`policy_manager.cc:864`) plus the candidate error |

**Unknown, and the first thing the next session must settle:** whether run B was guided (`a`+`8`
with `r3`) or unguided (`a`+`7`). The `[D5] guidance reference 'r3' selected` line decides it. If
unguided, the stall is not a guidance bug at all and the guided path remains unproven beyond run A.

**Next action.** One engagement with full capture, then name the stop path from its line:

```bash
cd /work/x2_docker && ./start_controller.sh --config x2_sim_diffusion_gpu.yaml \
  --tracking-policy flow36-baseline 2>&1 | tee log/guided-$(date +%H%M).log
```

Keys `2`, `a`+`3`, `a`+`8`, `r3` + Enter. The log lands on the host mount at
`x2_docker/log/`. Record: the `[D5]`/`[D5-prepare]`/`[D5-runner]`/`[D5-diag]` lines around the
latch, and the tick at which the last accepted action occurred.
