# Plan: D5 flow-matching (x0 Euler) sampling lane

Status: **implemented, reviewed and accepted in software, 2026-10-16 (+08).** Committed on the
branch `fxy/flow/d5-euler-lane` as `26cac35` (engine), `f462c8c` (tooling), `a172337` (suites),
`6a64cbc` (plan, brief and acceptance) and `d19a82a` (engagement record); **not pushed**. Records:
`orchestration/2026-10-16/FLOW-D5-LANE-IMPLEMENTATION-20261016.md` (acceptance) and
`orchestration/2026-10-16/FLOW-D5-SIM-ENGAGEMENT-20261016.md` (the three vendor-simulator engagements, which
support no policy comparison). This document keeps the design, the evidence table for what already
fitted, and the task breakdown as it was agreed.

Repo: `x2_docker`, worktree `worktrees/x2_docker/flow-d5-20261016`, branch `fxy/flow/d5-euler-lane`,
base commit `2cb74d4` (the plan-chaining work
of 2026-10-15/16 is committed; the tree was clean when this note was written). Product package:
`x2_controller/x2_rl_deploy_controller` (the "D5" simulation-only lane).

Related mjlab work: `mjlab/docs/plans/x2_flow_matching_closed_loop.md` (the flow family in the
mjlab closed-loop simulator), `mjlab/scripts/experiments/flow_onnx_latency/` (the exported
denoiser and the latency evidence).

## Goal

Run the trained x0 flow-matching checkpoints in the D5 lane, in simulation, with the same
history, clean mask, statistics, bootstrap VAE, decoder, scheduler and evidence as the diffusion
bundles. The only new behaviour is the update rule: a bounded Euler x0 loop replaces the frozen
20-jump DDIM loop.

## What already fits (verified evidence)

| Contract | Evidence | Verdict |
|---|---|---|
| Denoiser graph | ORT 1.24.3 dump of `logs/diagnostics/flow-onnx-latency-20261015-a/denoiser.onnx` (sha256 `c4736acfb6bfc314b84d6efa4ee2eef7ea8e03313d5458a153a6165c82454fcb`): inputs `noisy_tokens` f32 `[batch,41,167]`, `step_ids` int64 `[batch,41,2]`; output `x0_hat` f32 `[batch,41,167]` | Identical to the frozen diffusion denoiser contract | No change |
| Graph admission | `CheckBatchTensor` (`src/diffusion_numerics.cc:263`) accepts a dynamic or one-valued batch axis and requires static tail dims | The flow graph is admitted as-is | No change |
| Step ids | mjlab `_step_ids` (`flow_matching/sampler.py:295`) writes `0` on fixed state/latent slices and the **source level** elsewhere; D5 writes `clean ? 0 : source` (`src/diffusion_numerics.cc:854-855`) | Same rule, same `[row][state,latent]` layout | No change |
| Clean mask | mjlab `clean_mask` (`diffusion/noising.py:209`, called with `current_index=8`, `state_dimension=135`, `token_dimension=167` from `diffusion/handover.py:275`) sets rows 0..7 clean for both blocks and row 8 clean for the state block only; the flow sampler applies it after initialisation and after every update. D5 `FrozenCleanMask` has state rows 0..8 and latent rows 0..7 clean, applied in the same two places | Same mask, same restore points | No change |
| Statistics | Flow run `dataset_identity.projection_hashes.statistics` = `2fdd8236f4f5687503dfb5b0926f353489241dd24eaaab171c389046fbba1f3a`, which equals the installed `vgk36-baseline` descriptor `task.projection_identity` | The flow arms trained on the same normalisation | Reuse the same `stats.json` bytes |
| VAE assets | Flow checkpoint sidecar names the same contract, manifest, member and projection as the diffusion bundles | Encoder/decoder/motion/VAE assets are reusable | Reuse the same bytes |
| Sampling state | The window (41x167), current row 8, measured history, zero-fill history and the packer are sampler-independent | | No change |
| Asynchrony | The planner runs in a **spawned worker**; the owner "never waits for inference" (`diffusion_runtime.h:428`). One plan covers `kPlanRows` = 33 rows = 660 ms. The one wait is a 10 s warmup bound (`diffusion_runtime.cc:1873`), and the first-execution engine build is paid by `RunDenoiserWarmCall` before any policy is engaged | The 6-step p90 at 50 Hz is a mjlab *synchronous-loop* problem; the D5 lane absorbs it | No new async mechanism |
| Cost | Orin NX, TensorRT, GPU clock locked at 1173 MHz: 6 Euler steps = **15.82 ms median / 25.5 ms p90** (`run-trt5-locked/robot-latency-tensorrt.json`); the same graph at 20 passes is 56.83 ms, and the D5 C++ lane measured the diffusion graph at 50.56 ms for a 20-update plan on this robot | 6 steps fit the 660 ms plan horizon many times over | 6 steps is safe here |

## What must change

### T1 - Numerics: the flow grid and the Euler sampler

`include/x2_rl_deploy_controller/diffusion_flow_grid.h`,
`include/x2_rl_deploy_controller/diffusion_numerics.h`, `src/diffusion_numerics.cc`.

**Supervisor-approved scope extension, 2026-10-16.**  The sampler selector (`SamplerMethod`,
`SamplerMethodName`), `kMaxFlowUpdates`, `FlowGrid` and `BuildFlowGrid` live in the new header
`include/x2_rl_deploy_controller/diffusion_flow_grid.h`, not in `diffusion_numerics.h`.  Reason:
the closure loader and `diffusion_types.h` must stay ONNX-Runtime-free, so they cannot include
`diffusion_numerics.h` (which declares the ONNX-Runtime model wrappers); and the bundle/runtime
test targets do not link `diffusion_numerics.cc`, so the grid must be header-inline.  The header is
inert: standard headers only, no project header and no ONNX Runtime type.

- New `enum class SamplerMethod { DDIM, EULER_X0 }` and a `SamplerMethodName()` helper.
- New frozen bound `kMaxFlowUpdates` (suggest 64) so a request payload stays fixed size.
- New `struct FlowGrid { int max_level; int steps; std::array<int, kMaxFlowUpdates + 1> levels; bool valid; }`
  and `bool BuildFlowGrid(int max_level, int steps, FlowGrid* out, std::string* error)`.
  Build rule, exactly the mjlab rule (`flow_matching/sampler.py:90`):
  `levels[i] = round_half_to_even(max_level * (steps - i) / steps)` for `i` in `0..steps`.
  Use `std::nearbyint` (default `FE_TONEAREST`, that is half-to-even). **Do not use
  `std::lround`:** `steps = 16` produces `1000/16 = 62.5`, where half-away-from-zero gives 63 and
  mjlab gives 62. Refuse `steps < 1`, `steps > kMaxFlowUpdates`, `max_level < steps`, and any
  grid whose last level is not 0.
- New `bool RunEulerFlowSampler(const DenoiserCall&, const FlowGrid&, const SamplerConditions&,
  const TokenWindow& initial_noise, TokenWindow* tokens_out, FlowDiagnostics*, std::string* error)`:
  apply the clean mask to the initial noise, then for each step `i` with `source = levels[i]` and
  `destination = levels[i+1]` send the step ids, call the denoiser, and update, then apply the
  clean mask again. Refuse `source <= 0`, `destination >= source`, non-finite input or output, and
  a network call at level 0.
- `struct FlowDiagnostics { int denoiser_calls; int updates; std::array<int, kMaxFlowUpdates> source_ids_seen; int final_level; }`.
  Keep `DdimDiagnostics` unchanged. Do not widen it: existing tests and the frozen 20-update
  report depend on its shape.

Update rule, exactly the mjlab rule (`euler_x0_update`, `flow_matching/sampler.py:171`), in
**float32 in this order**:

    scale     = (float) flow_grid.max_level
    ratio     = (destination / scale) / (source / scale)
    stepped   = ratio * sample + (1.0f - ratio) * x0_hat

Two details matter for parity:

1. The ratio is built from **two divisions by the same scale**, not from `destination / source`.
   In float32 the two forms differ for some level pairs.
2. Do **not** special-case `destination == 0`. mjlab evaluates the general formula there, and the
   ratio is exactly zero, so `x0_hat` is recovered exactly. The DDIM special case
   (`src/diffusion_numerics.cc:871`) stays where it is.

### T2 - Request and runtime plumbing

`include/x2_rl_deploy_controller/diffusion_types.h`, `diffusion_runtime.{h,cc}`,
`src/diffusion_planner_worker.cc`, `src/diffusion_controller_lane.cc`.

- `PlannerRequest` gains `SamplerMethod sampler_method` and `FlowGrid flow_grid`. `alpha_bars`
  stays, so the DDIM path is untouched.
- Payload: append the sampler block after the existing fields (method as `u32`, `steps` as `u32`,
  then `steps + 1` levels as `i32`), and read it back in the same order. The decode already ends
  with an `AtEnd()` check, so owner and worker must be the same build; they always are.
- `RunPlannerRequest` (`diffusion_planner_worker.cc:530`) dispatches on `request.sampler_method`:
  `DDIM` builds the frozen schedule and calls `RunDdimSampler`; `EULER_X0` validates the flow grid
  and calls `RunEulerFlowSampler`. An unknown method, or a method whose payload is malformed,
  fails the request closed. The plan dump and the rest of the worker stay unchanged.
- `DiffusionRuntimeConfig` gains the sampler selection; `DiffusionOwnerRuntime::Init`
  (`diffusion_runtime.cc:3532`) validates the sampler it was given instead of only
  `AlphaBarsAreStructurallyValid`: a DDIM config needs a valid schedule, a flow config needs a
  valid grid, and a config that carries both or neither is refused.
- `BuildRequest` copies the method and grid into every request.
- `diffusion_controller_lane.cc:363` copies the sampler from the bundle contract into the config.

### T3 - Descriptor and closure

`src/diffusion_bundle.cc`, `include/x2_rl_deploy_controller/diffusion_bundle.h`.

- New accepted family value `"flow_tracking"`; `schema_version` 2 is the flow schema. Existing
  `schema_version: 1` `diffusion_tracking` bundles keep their exact current meaning and their
  exact current validation. No installed bundle is re-exported.
- The descriptor must carry **exactly one** of:
  - `schedule: { alpha_bar[1001], eta: 0.0 }` (schema 1, DDIM, unchanged), or
  - `sampler: { method: "euler_x0", max_level: 1000, steps: N, levels: [N+1 integers] }` (schema 2).
  Both present, or neither, is refused.
- `sampler` rules, all fail-closed: `method` is exactly `euler_x0`; `max_level` equals the
  declared process maximum (1000 for the current checkpoints); `1 <= steps <= kMaxFlowUpdates`;
  `levels` has exactly `steps + 1` entries; the levels are distinct, strictly descending, start at
  `max_level` and end at 0; and the declared levels equal the values `BuildFlowGrid` derives from
  `(max_level, steps)`. The last rule makes the grid reproducible, not merely plausible.
- The `family` and the sampler must not contradict each other: `flow_tracking` requires
  `sampler`, `diffusion_tracking` requires `schedule`. A contradiction is refused.
- `dimensions`: schema 2 replaces `ddim_updates` with `step_updates`, and `step_updates` must equal
  `sampler.steps`. Reason: a flow descriptor that declared `ddim_updates: 20` would state a
  falsehood. Schema 1 keeps `ddim_updates == 20` exactly as today.
- `task.task_mode` stays `unguided_continuation` and a flow bundle declares **no**
  `guidance_references`. The model identity is the flow checkpoint's own
  `model_identity_hash` from `flow_matching/checkpoint.py`, so a flow bundle can never be confused
  with a diffusion bundle that shares its VAE.
  **Correction after the real build:** both flow arms carry the same `model_identity`
  (`8ca3a677…`), because that hash covers the model description, not the weights. The field is
  provenance only; the arms are separated by the denoiser digest and by the ONNX metadata
  `checkpoint_step` (155097 baseline, 171423 dropout20) and by their policy names.

### T4 - Policy loader and reporting

`src/policy_loader.cc`, `src/policy_catalog.cc`.

- Add `PolicyFamily::FLOW_TRACKING`. Both families load into the **same** payload member: one
  lane, one closure, one set of graph contracts. Only the family label, the sampler report and the
  tests differ.
- `--check-config` / `--list-policies` must print `family` truthfully and add
  `"sampler": {"method": "euler_x0", "max_level": 1000, "steps": 6, "levels": [...], "updates": 6}`.
  Keep the existing `window.ddim_updates` key for a DDIM bundle, so no existing report reader and
  no earlier acceptance record changes meaning. For a flow bundle, report `step_updates` instead,
  and never print a DDIM update count as the flow's cost.

### T5 - Guidance refusal for flow

mjlab refuses guidance for the flow family, and the flow sampler in this plan has no guided
variant. Therefore:

- A flow engagement must send `UNGUIDED_CONTINUATION` only.
- Refuse, with a clear error and before the first request, a flow bundle combined with any of:
  - a selected guided reference (`DiffusionControllerLane::SelectGuidance`-style path,
    `src/diffusion_controller_lane.cc:793-801`), or
  - `history_init: reference_pairs`, which needs the frozen reference VAE to drive the command
    path before warmup (`hardware_config.h:264-270`), or
  - `history_injection` (`hardware_config.h:275`) or `current_state_from_reference`
    (`hardware_config.h:286`), both of which place the reference clip's own rows in the window.
- `history_init: zero_fill`, `history_init: init_noise_k1000` and `history_init: plan_chain` are
  sampler-independent and stay available. They pack rows; they do not sample.
- A flow bundle declares no reference table, so the reference lookup already fails closed. The new
  work is to make that failure explicit, early and tested, instead of relying on a later lookup.
- History injection and plan chaining (the frame and row logic) are sampler-independent.

### T6 - Tooling

`tools/diffusion_d5/build_bundle.py`, `fixture_schema.py`, `emit_oracle_fixture.py`,
`make_bundle_fixture.py`, `tests/diffusion_numeric_harness.cc`.

- `build_bundle.py`: emit either descriptor shape, chosen by an explicit flag; validate the
  sampler block with the same rules as the loader, including the derived-grid equality.
- The numeric oracle fixture: add a flow variant (`x2-d5-numeric-fixture-v2`, or a `sampler`
  block inside v1) that declares the grid and the expected final tokens. The reference
  implementation is the same 15-line Euler loop in Python.
- The C++ harness gains a `--sampler euler_x0` path that recomputes the flow window and compares
  it with the fixture's declared values, exactly as the DDIM path does today.

### T7 - The two flow bundles

- `flow36-baseline` from `logs/flow/flow-vgk36-400k-seed0-20261013T085536Z` and
  `flow36-dropout20` from `logs/flow/flow-vgk36-dropout20-400k-seed0-20261013T094220Z`, both best
  checkpoints (EMA).
- Denoiser bytes: the already exported graph, sha256 `c4736acf...`.
- Reuse, byte for byte from the installed `vgk36-*` bundles: `stats.json`, `encoder.onnx`,
  `decoder.onnx`, `motion.json`, `vae_contract.json`, `vae_descriptor.json`.
- New `descriptor.json` per bundle: `family: flow_tracking`, `schema_version: 2`, the `sampler`
  block with `steps: 6`, no `guidance_references`, and the flow checkpoint's model identity.
- Install with the existing `install_d5_bundle.sh`; no tool change is needed.

### T8 - Tests

- Numerics: grid construction for 1, 2, 3, 5, 6, 8, 10, 20 and 16 steps (the half-to-even case),
  and every refusal path.
- Sampler: call accounting (`denoiser_calls == steps`), source ids seen, clean rows bit-identical
  after every step, the network is never called at source level 0, non-finite and failing
  denoiser paths fail closed, and a fully clean mask calls the denoiser at most once.
- Bundle: a flow descriptor is accepted; a wrong method, a wrong step count, a non-uniform grid, a
  non-zero last level and a family/sampler contradiction are each refused; a schema 1 bundle still
  loads unchanged.
- Runtime: a flow config builds requests, the worker samples, and the scheduler executes the plan;
  a flow config carrying a diffusion schedule is refused.
- Parity: the C++ sampler against the Python oracle fixture, and the oracle against mjlab's
  `sample_trajectory` for the same window.

### T9 - Documents

`docs/plan/D5_SIM_INTERFACES.md` (descriptor schema table, sampler seam),
`tools/diffusion_d5/README.md`, and `docs/plan/PLAN-diffusion-d5-controller.md` where it states
that the sampler is the frozen 20-update DDIM loop.

## Validation gates

Run in this order. Each gate is separate evidence; none of them upgrades the next one.

| # | Gate | Proves | Does not prove |
|---|---|---|---|
| G1 | Focused unit and bundle suites, including the refusals | The new code rejects malformed input and keeps the DDIM path unchanged | Anything about a real checkpoint |
| G2 | C++ vs Python oracle fixture on a fixed window | The Euler arithmetic matches the reference | Closed-loop behaviour |
| G3 | Oracle vs mjlab `sample_trajectory`, one real checkpoint | The mjlab family and this lane agree on the same window | Hardware timing |
| G4 | `--check-config` on a real flow bundle, with digests | The closure loads, the graph contract is admitted, the provider is the requested one | Policy quality |
| G5 | One simulation lane run per bundle with the inference trace | The lane plans and executes; per-plan wall time; call accounting `steps x ticks` | Stability under perturbation, hardware behaviour |
| G6 | A wall-time and call-count comparison against the diffusion bundles on the same host | Cost, descriptively | Anything causal about quality |

An Orin inference-time measurement already exists for this graph (6 steps, TensorRT, clock
locked and as-found) and is reused as evidence, not re-measured here.

## Limits and out of scope

- No robot run. A hardware release additionally needs the aarch64 mirror update, a packaged
  bundle and separate authorisation.
- No stability, quality or readiness claim from any gate above. The mjlab parallel sweep and the
  step-count ablation are the closed-loop quality evidence that exists, and they are diagnostic:
  one seed, one start frame per motion, 256 rows per motion.
- GPU precision (TF32 on the CUDA lane) is not measured for either family. The flow
  measurements used TensorRT and CUDA execution providers, never CPU.
- The file, type and flag names keep the `diffusion` prefix. The lane keeps one payload. Renaming
  the lane is a separate change with no functional content.
- The `diffusion_sim_provider` and the shim are untouched: the sampler is not on the ROS boundary.

## Decisions taken for this implementation (2026-10-16 +08)

The three open questions are closed. The operator asked for the implementation after reading the
recommendations, so the recommendations are adopted as frozen decisions:

| # | Decision |
|---|---|
| D1 | Accept `family: "flow_tracking"` in `schema_version: 2`; refuse any family/schema/sampler contradiction. A flow bundle is never labelled a diffusion bundle in `--list-policies`. |
| D2 | The Euler step count is frozen **per bundle** (`sampler.steps`). No runtime and no config override, so a bundle is one fixed behaviour and one reported cost. |
| D3 | **Deferred:** verifying the ONNX custom metadata at load time. The declared asset digest stays the binding, and `sampler.method` stays the stated intent. Recorded here so the option is not lost; it is not part of this implementation. |

## Scoped tasks and delegation

The implementation is split into five serial writer stages and one read-only review stage. Each
stage has one writer, its own file allowlist, its own tests and its own acceptance gate. The
stages run in one worktree, one writer at a time, because every stage touches files the next stage
reads.

Executable brief (the authoritative scope, environment, baseline and acceptance text):
`orchestration/2026-10-16/FLOW-D5-LANE-BRIEF-20261016.md`.

| Stage | Task | Files | Depends on | Gate |
|---|---|---|---|---|
| S1 | T1 numerics: `SamplerMethod`, `kMaxFlowUpdates`, `FlowGrid`, `BuildFlowGrid`, `RunEulerFlowSampler`, `FlowDiagnostics` | `diffusion_flow_grid.h`, `diffusion_numerics.{h,cc}`, `tests/diffusion_numerics_tests.cc` | - | `x2_diffusion_numerics_tests` `failures=0 skipped=2`; all other suites at baseline |
| S2 | T3 descriptor: `flow_tracking`, schema 2, `sampler` block, `step_updates`, contradiction refusals | `diffusion_bundle.{h,cc}`, `tests/diffusion_bundle_tests.cc` | S1 | closure suite `all passed (N >= 217)` |
| S3 | T2 plumbing: request fields and payload, runtime-config validation, worker dispatch, lane copy | `diffusion_types.h`, `diffusion_runtime.{h,cc}`, `diffusion_planner_worker.cc`, `diffusion_controller_lane.cc`, `tests/diffusion_runtime_tests.cc` | S1, S2 | `x2_diffusion_runtime_tests` all passed; `x2_diffusion_runner_tests` rc=0; DDIM error text unchanged |
| S4 | T4 + T5: `PolicyFamily::FLOW_TRACKING`, truthful sampler reporting, four flow guidance refusals | `policy_catalog.{h,cc}`, `policy_loader.cc`, `diffusion_controller_lane.cc`, tests | S2, S3 | `x2_policy_manager_tests` and `x2_hardware_logic_tests` all passed; each refusal has a failing-when-removed test |
| S5 | T6 tooling: builder flags, flow fixture cases, flow oracle fixture, harness `--sampler euler_x0` | `tools/diffusion_d5/*`, `tests/diffusion_numeric_harness.cc` | S1, S2 | tool tests at or above baseline check counts; a real harness run prints the comparison |
| S6 | Independent read-only review of the whole diff against this plan and the brief | none (read-only) | S1-S5 | findings with file, line, severity and evidence; verified versus not verified separated |

Parent-owned after the review: consolidated acceptance against the recorded baseline; T7 the two
real bundles plus `--check-config`; the host-side cross-check of the oracle against mjlab's
`sample_trajectory`; T9 the documents; and the commit decision, which stays with the operator.


## Order of work

T1 and T8 (numerics plus tests) first, then T3, then T2, then T4 and T5, then T6, then T7 and the
gates G4 to G6, then T9.

The plan-chaining work in the same files is now committed at `2cb74d4`, so T1 and T3 can start
from a clean tree. The branch is shared: re-read those files before editing them, and keep one
writer per file.

## Validation performed for this note

Read-only inspection of the sources listed above, one ONNX Runtime graph dump of the exported flow
denoiser, and comparison of the recorded identities. No file was changed. No build, simulator,
controller or robot process was started.
