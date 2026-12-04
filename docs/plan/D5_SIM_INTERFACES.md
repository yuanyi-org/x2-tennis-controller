# D5 simulation interfaces (P0 frozen)

Scope: declarations only. This note freezes the shared API for the four component writers of
the simulation-only X2 D5 port. It implements no algorithm, command wiring or physics.

Base: x2_docker `eee71d8093b4`. Behavior authority:
`mjlab/src/mjlab/tasks/tracking/diffusion/`. Active contract:
`mjlab/docs/plans/beyondmimic_diffusion_d1_no_mixtures_contract.yaml`.

## Frozen header set

| Header | Contents | Implemented by |
| --- | --- | --- |
| `x2_controller/x2_rl_deploy_controller/include/x2_rl_deploy_controller/diffusion_types.h` | dimensions, IDs, world/token types, task identity, request/result/receipt, callback seams | value types; no .cc |
| `.../diffusion_numerics.h` | statistics, hybrid packer, clean mask, schedule, DDIM, CPU ORT model PImpls | `numerics` (`src/diffusion_numerics.cc`) |
| `.../diffusion_runtime.h` | lifecycle, portable RNG, executor boundary, framing, owner runtime | `runtime` (`diffusion_runtime.cc`, `diffusion_planner_worker.cc`) |
| `.../diffusion_sim_provider.h` | coherent simulator snapshot reader | `sim-provider` (`src/diffusion_sim_provider.cc`) |
| `.../diffusion_bundle.h` | simulation-only bundle closure and descriptor schema | `bundle` (`src/diffusion_bundle.cc`) |
| `shim/include/x2_diffusion_snapshot.h` | POD seqlock snapshot packet | `sim-provider` (`shim/bandhook.c`) |

`TaskIdentityMatches`, `TaskIdentityIsUnguided`, `DiffusionLifecycleName` and
`DiffusionStatusName` are implemented once in `src/diffusion_runtime.cc`. Every other
declaration belongs to the lane named above. No lane re-declares a shared type.

## Frozen invariants (constants in `diffusion_types.h`)

`state135`, `latent32`, `token167` (135+32), `conditioning99`, `action31`;
window `41` = `8` past + current + `32` future, current row index `8`;
50 Hz (`0.02 s`); `20` DDIM updates at `eta 0`; schedule `1001` alpha values; 8 accepted
reference-VAE bootstrap pairs; body count `20`. Statistics only: no projection matrix, no
pseudoinverse. Defaults: warning `4` ticks, source age `0.5 s`, future skew `0 s`, plan valid
from source tick through source tick + 32 inclusive. Worker message cap `8 MiB`.
Root quaternion is `wxyz`; root Rot6D is the first matrix column then the second column (the
VAE anchor-error Rot6D order is different; do not share a packing helper).

## Distinct identifiers

`RequestId`, `PlanId`, `ExecutionId`, `RunId`, `PolicyGeneration`, `TrialGeneration`,
`SampleId`, `SourceTick`, `SourceFrame`, `MonotonicTimeUs`. `source_frame` is a stable captured-state coordinate-frame identity,
not a sample counter or bootstrap motion index. Requests own input/context/noise; receipts retain the
exact execution id, generation, sample and the raw pre-action state / raw latent pair.

## Numerics seam

`HybridStatePacker::Pack` rebases around the current row's root yaw, subtracts the same row's
root before that row's yaw rotation, normalizes state and latent separately, and fills rows
0..8 state / 0..7 latent. `FrozenCleanMask` is the single mask. `RunDdimSampler` consumes an
explicit caller-owned `initial_noise` (no Torch state-byte reuse), restores fixed entries after
every update, and makes exactly 20 x0 jumps with no call at level zero.
`DenoiserModel`, `DecoderModel`, `BootstrapEncoderModel` are byte-backed PImpls with strict
named float32/int64 signatures. Production constructs the denoiser only inside the planner
worker after exec; `DenoiserFactory` exists for deterministic tests and real ORT. The flow graph
and the diffusion graph have the same signature (`noisy_tokens` f32 `[batch,41,167]`,
`step_ids` int64 `[batch,41,2]` -> `x0_hat` f32 `[batch,41,167]`), so one `DenoiserModel` serves
both families.

`RunEulerFlowSampler` is the x0 flow-matching alternative and shares every rule above except the
update itself: it walks a `FlowGrid` of `steps + 1` strictly descending integer levels built by
`BuildFlowGrid` (`levels[i] = round_half_to_even(max_level * (steps - i) / steps)`, half-to-even),
restores the fixed entries after the initial mask and after every update, never calls the network
at source level 0, and applies the mjlab update in float32 in this exact order:
`ratio = (destination / max_level) / (source / max_level)` then
`stepped = ratio * sample + (1 - ratio) * x0_hat`, with no `destination == 0` special case. The
method, the level ceiling and the ladder are declared per bundle, never overridden at run time.
`SamplerMethod`, `kMaxFlowUpdates`, `FlowGrid` and `BuildFlowGrid` live in the ONNX-Runtime-free
`diffusion_flow_grid.h`, so the closure loader and the shared value types stay free of any runtime
dependency.

## Runtime seam

`DiffusionLifecycle`: `LOADING -> BOOTSTRAPPING -> WARMING -> READY -> ACTIVE`; `FAULT` latches;
`RELEASED` and `SHUTDOWN` are terminal. One in-flight request, one latest pending request; a
reset invalidates old results without claiming cancellation; a reset or switch closes the old
runtime and requires fresh bootstrap. `DiffusionStatus` is fail-closed: only `ACTION` returns
an action. `Acknowledge` appends history exactly once for a matching success and faults on
rejection. `RequestNoiseGenerator` is portable and snapshotted/restored around warmup.
`PlannerWorkerBootParams` are explicit; the child creates the denoiser session after exec.
`SpawnedPlannerExecutor::closed()/worker_alive()` report exact exit+reap. One framing protocol:
`WorkerMessageKind` + `Encode/DecodeWorkerFrame` + request/result payload codecs.

Opt-in simulation startup mapping (new keys only; `0`, `1`, arm+`3`, arm+`4`, arm+`6` unchanged):
arm+`7` = `PREPARE_BOOTSTRAP`, arm+`8` = `ACTIVATE`. Warmup and `READY` publish no diffusion
command. A new hold controller, fabricated history or changed mjlab warmup semantics is a
supervisor decision, not a workaround. Guided/task modes are unsupported and must be rejected.

## Simulator provider seam

`DiffusionSimSnapshotReader` reads only the coherent shim packet. The packet is a fixed-layout
C struct with magic/version/size, a seqlock `sequence`, monotonic `capture_time_us`,
`trial_generation`, `model_identity`/`model_name`, `sim_time_seconds`/`sim_step`, `sample_id`,
root position/`wxyz`/world linear velocity/world angular velocity, and 20 body entries of
link-origin world position and world linear velocity with bounded exact names. Invalidation on
reset/reload/delete is explicit (`trial_generation` bump or `INVALIDATED` flag); a mismatched
model or missing body name fails readiness. No physics writes. The ~20 Hz harness state file is
not a D5 state source, and this provider is simulation-only.

## Bundle seam

`LoadDiffusionBundleClosure` reads, hashes and validates the closure declared by
`ParseDiffusionBundleContract`. The descriptor schema (see the header comment) declares:

- **schema 1** - family `diffusion_tracking`, the 1001-alpha `schedule` with `eta: 0`, and
  `dimensions.ddim_updates: 20`. Unchanged from the release before the flow lane; every installed
  bundle keeps this shape.
- **schema 2** - family `flow_tracking`, a strict `sampler` block
  (`{method: "euler_x0", max_level, steps, levels}`) instead of `schedule`, and
  `dimensions.step_updates` instead of `ddim_updates`. The declared ladder must **equal** the one
  `BuildFlowGrid(max_level, steps)` derives, so the grid is reproducible from the pair and not
  merely plausible. `sampler.steps` is frozen per bundle; no config or runtime override exists.
- A family/schema/sampler contradiction is refused: schema 1 with `sampler`, schema 2 with
  `schedule`, schema 2 with `ddim_updates`, schema 2 with `family: diffusion_tracking`, and
  schema 1 with `family: flow_tracking`.

Both schemas declare `simulation_only: true`, the full task identity, dimensions,
assets with `{path, sha256}`, the 31-joint action contract, `bootstrap_member: <selected member>`
(the unique member of the source VAE descriptor that carries the loaded contract/motion hashes;
not frozen to one name),
state/latent statistics, the CPU ORT backend and the horizon/age defaults. A flow bundle declares
no `guidance_references`: `zero_fill`, `init_noise_k1000` and `plan_chain` history modes stay
available, while a selected guided reference, `history_init: reference_pairs`, `history_injection`
and `current_state_from_reference` are refused before any engagement starts.
Existing VAE v2/v3 semantics are reused through `VaeBundlePayload`; guided modes, wrong widths,
non-finite/non-positive statistics, hash mismatch and path escape are rejected. A missing
artifact is a load error, never a synthetic production substitute.

## Validation performed for this note

- C++17 syntax check (`-Wall -Wextra -Wpedantic`) of each of the five package headers.
- C11 and C++17 syntax check of `shim/include/x2_diffusion_snapshot.h`.

## Out of scope

No CMake, no `src/*.cc`, no controller/HAL wiring, no ROS/DDS/simulator launch, no estimator,
no hardware path, no guided mode, no algorithm. Integration owns the catalogue/CLI/config wiring.

## Parent corrections after the first handoff

`diffusion_types.h` uses identity wxyz `{1,0,0,0}` and declares `ObservationIdentity`.
`HybridStatePacker` has an explicit public default constructor.
Runtime config supplies the frozen alpha schedule to each request.
Warmup/Step receive actual capture/sample/segment/trial/frame metadata, not synthetic fresh IDs.
The current action sample ID is distinct from the originating plan sample ID.
Owner reset closes/reaps the exact worker; scheduler-only invalidation is not controller reset.
Source frame 0 identifies the initial simulator-world coordinates and stays constant within the engagement.
See the source-bound parent schema note in the orchestration directory. Recapture follows syntax validation.
