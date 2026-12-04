# Dedicated flow runner — implementation plan

Status: approved 2026-10-17 (+08). Branch `fxy/flow/dedicated-runner-20261017`, base `a20834c`.
Research project: the scope below is deliberately small. No abstraction that is not needed to
separate the two families.

## Goal

The x0 flow family must own a runner of its own behind the `PolicyRunner` seam. Today a flow bundle
is adopted by `AdoptDiffusionPolicy` and served by `DiffusionRunner`, so it reports itself as
diffusion in the evidence record, the console label and every family-host verdict. The sampler
switch inside the lane is what makes that possible.

## What already exists and must not be rebuilt

- The flow sampler: `RunEulerFlowSampler`, `FlowGrid`, `BuildFlowGrid`, `diffusion_flow_grid.h`.
- Bundle descriptor schema 2: `family: flow_tracking`, `sampler { method, steps, levels }`,
  `step_updates`. Already parsed, already refused on contradiction.
- The planner payload sampler block, the planner worker dispatch, the closure checks, the suites and
  both built bundles.
- `PolicyFamily::FLOW_TRACKING` in the bundle/closure layer (`diffusion_types.h`).

## Operator decisions

| # | Decision |
|---|---|
| 1 | One shared lifecycle: extract `PlanRunner`, do not duplicate it per family. |
| 2 | Console interface is unchanged: **`a`+`7` = unguided plan (diffusion or flow, chosen by the bundle), `a`+`8` = guided**. No new key. |
| 3 | Separate `flow` slots in `LoadedPolicy` and `PreparedLaunch`. |
| 4 | Reuse the existing `diffusion:` config block as the shared plan-engine block. |

## Non-goals

- No rename of `DiffusionControllerLane` or the planner worker.
- No second worker binary, no second config block, no descriptor schema change.
- No guidance support for flow. Guided flow stays refused; only the refusal site moves.
- No new console key.
- No exhaustive test mirroring. Only the critical paths below.

## Tasks

### F1 — family identity (small)

Add `PolicyFamilyId::FLOW_TRACKING = 5`, owner name `flow`, label `flow_tracking`, and one converter
between the bundle-level `PolicyFamily` and `PolicyFamilyId`. Every `switch (PolicyFamilyId)` gains
its case; the `-Wswitch` warning is the checklist.

Files: `policy_family_owner.h`, `policy_catalog.cc`, plus every switch the compiler names.
Acceptance: the package builds with `-Werror` and no `-Wswitch` warning; a flow descriptor resolves
to `PolicyFamily::FLOW_TRACKING` and to `PolicyFamilyId::FLOW_TRACKING`.
Critical test: none new. The converter is exercised by F4's assertions.

### F2 — extract the lifecycle (the only risky task)

Move the manager-facing lifecycle out of `diffusion_runner.{h,cc}` into `plan_runner.{h,cc}`:
`PlanRunnerBackend` (the current `DiffusionRunnerBackend` interface), `PlanRunnerOptions`, and
`PlanRunner` (warm thread, preparation epoch/tombstone, readiness window, candidate and receipt
protocol, pipeline, standby, retire). `DiffusionRunner` keeps its name and its behaviour, keeps
`using DiffusionRunnerBackend = PlanRunnerBackend;`, and keeps `MakeDiffusionRunnerBackend`.

Files: new `plan_runner.{h,cc}`; shrink `diffusion_runner.{h,cc}`; `CMakeLists.txt`.
Acceptance: **no behaviour change.** `x2_diffusion_runner_tests` passes unmodified, and the diff to
that test file is empty.

### F3 — the flow family

- `flow_lane_backend.cc`: `FlowPlanBackend : PlanRunnerBackend` over the shared lane, with the Euler
  grid from the bundle, the frozen step count, no schedule and no guidance.
- `flow_runner.{h,cc}`: `FlowRunner : PlanRunner`, owner `flow`, adaptor `flow`.
- `policy_family_flow_tracking.cc` and its registry entry. Its `OnKey` answers the unguided arm key
  only when the **selected bundle's family is flow**, so `a`+`7` stays one interface while each
  family serves its own bundle.
- Refuse a guided request for flow at the family host, with a clear message.

Files: the three new sources, `policy_family_registry.cc`, `CMakeLists.txt`.
Critical tests only: a fake-backend `flow_runner_tests.cc` covering warm → produce → receipt →
standby → retire, and the guided refusal.

### F4 — wiring

- `LoadedPolicy::flow` payload and `PreparedLaunch::flow` slot; `LoadedPolicyJson` reports
  `flow_tracking` for a flow bundle and `diffusion_tracking` for a diffusion bundle.
- `AdoptFlowPolicy` and the runner construction site choose the runner by `spec.family`.
- The `a`+`7` request path accepts either family; the help text names both without a new key.

Files: `policy_loader.{h,cc}`, `hardware_adoption.cc`, `hardware_requests.cc`, `hardware_console.cc`,
`hardware_runtime.h`, `policy_family_flow_tracking.cc` (if a verdict lives there).
Critical tests only: a flow bundle resolves to `FLOW_TRACKING`, reports `flow_tracking`, and adopts
the flow runner; a diffusion bundle is unchanged. Negative control: a flow bundle must never be
adopted by the diffusion runner.

## Acceptance (parent, after the tasks)

1. Cold colcon build, `-Werror` clean.
2. `x2_diffusion_runner_tests`, `x2_policy_manager_tests`, `x2_policy_family_host_tests`,
   `x2_runner_tests`, the new `x2_flow_runner_tests`, and the closure/bundle suites.
3. `--check-config` and `--list-policies` on `flow36-baseline` and `vgk36-baseline`: each must name
   its own family.
4. One CPU engagement with `flow36-baseline` through `a`+`7`, to prove the new path end to end. The
   known CPU limits from `orchestration/FLOW-D5-SIM-ENGAGEMENT-20261016.md` still apply.

## Risks

| Risk | Control |
|---|---|
| The lifecycle extraction changes diffusion behaviour | F2 must leave `diffusion_runner_tests.cc` untouched and passing |
| Two hosts claim `a`+`7` | Each host answers only for its own bundle family; one arm key, one owner |
| The flow path regresses while the diffusion path passes | One engagement and one `--check-config` per family at acceptance |
