# Plan — compact and maintainable X2 controller source

- Date: 2026-10-17 17:2x (+08). Updated after the flow lane merged.
- Repository: `/home/agiuser/projects/x2_docker`, commit `1cc7dce`, branch `fxy/test/diffusion-gap`.
- Scope: structure only. No numeric contract change, no new feature, no behaviour change.
- Status: **complete for R1-R9.** Ten commits on `fxy/test/diffusion-gap`, all fast-forwards,
  from `ff08f44` to `cecb3d3`. Nothing pushed. R5b and R7 are not started and need a decision.
  Gates: host build and `ctest` 25/30 (5 pre-existing failures), aarch64 cross build exit 0
  (`CROSS_BUILD_EXIT=0`, aarch64 ELF for both binaries), and one headless sim engagement smoke
  with `harness released`, 368 release samples, 0 with force above zero, 0 safety latches.

## 1. Purpose

The runner-seam and diffusion work added about 34,000 net lines to `src/`, `include/` and
`tests/` in eight days. That is 55 % of the current package. The package builds and its
suites pass. The structure now costs maintenance:

- Two files hold 29 % of the production source (10,775 of 37,759 lines).
- One class holds 211 data members and 106 member functions in one file.
- A new policy family needs edits at about 31 branch sites in a 5,888-line file.
- One shared source is listed up to 14 times in `CMakeLists.txt`.

This plan reduces file size, removes duplicate helpers, and makes the growth points
explicit. Each phase is small, independently verifiable, and reversible.

## 2. Measurement of the current tree (2026-10-17, at `1cc7dce`)

| Item | Value |
| --- | --- |
| Production source (`src/` + `include/`) | **37,759 lines**, 46 `.cc`, 51 `.h` |
| Tests (`tests/`) | **24,679 lines**, 30 `.cc` |
| Largest 7 files | 17,239 lines = **46 %** of production source |
| `CMakeLists.txt` | 395 lines, **33** `add_executable`, hand-written source lists |
| Documentation | 148 `.md` files; `orchestration/` alone holds 61 files / 10,015 lines |
| Growth since `d55a122^` (2026-10-09 20:08 +08) | 36,172 insertions, 1,918 deletions in `src/`, `include/`, `tests/` |

Largest production files:

| File | Lines | Contents |
| --- | --- | --- |
| `src/hardware_runtime.cc` | 5,888 | ROS IO, observation assembly, 5 policy families, D5 startup, VAE recovery, console, evidence |
| `src/diffusion_runtime.cc` | 4,887 | payload codec, spawned planner executor, owner scheduler, decode |
| `src/policy_manager.cc` | 1,473 | ownership; `Tick` is one 280-line function |
| `src/diffusion_controller_lane.cc` | 1,388 | preload, reference seeding, bootstrap, step, receipts |
| `src/diffusion_bundle.cc` | 1,358 | descriptor validation, closure check, member selection |
| `src/diffusion_numerics.cc` | 1,225 | packer, statistics, DDIM and flow samplers, ORT wrappers |
| `src/hardware_config.cc` | 1,020 | 18 nested config blocks in one loader |
| `include/.../hardware_runtime.h` | 937 | 211 data members, 106 member functions |

Largest test files: `diffusion_runtime_tests.cc` 4,282; `hardware_logic_tests.cc` 3,697;
`diffusion_numerics_tests.cc` 1,619; `diffusion_integration_tests.cc` 1,339.

Single-file concentration, measured on `2cb74d4` (the merge did not change these
counts):

| Evidence | Value |
| --- | --- |
| `HardwareRuntime` data members | 211 |
| `HardwareRuntime` member functions | 106 |
| Family-conditioned test sites in `hardware_runtime.cc` | 31 |
| `ActivePolicy::` references in `hardware_runtime.cc` | 117 |
| `diffusion_lane_` references in `hardware_runtime.cc` | 82 |
| Anonymous-namespace helpers in `hardware_runtime.cc` | lines 41–365 (325) |
| `DiffusionOwnerRuntime::Impl` methods | 80 |
| Largest functions | `BuildRequest` 241, `SelectRow` 136, `HandleResult` 112, `Consume` 107, `Tick` 280, `ConstructRuntime` 416, `AssembleObservation` 470 |

Duplication:

| Item | Value |
| --- | --- |
| Test files that define their own `CHECK` / `CHECK_NEAR` / `g_failures` | **19 of 30** |
| YAML field helpers repeated in `diffusion_bundle.cc` and `diffusion_guidance.cc` | 77 identical lines |
| `AllFinite` defined in 6 files, `Finite` in 4, `MonotonicNowUs` in 2 | 12 copies |
| `CMakeLists.txt` occurrences of `anchor_contract.cc` / `ort_session_options.cc` / `diffusion_guidance.cc` | 14 / 11 / 7 |

## 3. Root causes

- **C1 — One class owns every policy family.** `HardwareRuntime` composes five families
  (standing, tracking, vendor, VAE, D5) with hand-written guards, adoption, engagement
  and console branches. A new family multiplies edits in one file.
- **C2 — One translation unit owns four concerns.** `diffusion_runtime.cc` holds the
  wire codec, the child-process executor, the bounded scheduler and the decoder driver.
  The header repeats the same mixture.
- **C3 — Build lists are copied per target.** 33 independent source lists. The
  missing-source break of 2026-10-11 is a symptom.
- **C4 — Test scaffolding is copied per suite.** 19 macro blocks and repeated fake
  executors and packers.
- **C5 — Small validators are copied per file.** YAML and finiteness helpers, 12 copies.

## 4. Non-goals and frozen items

Do not change in this refactor:

- The frozen numeric contract: 135 state / 32 latent / 167 token / 99 conditioning /
  31 action, 41-row window, 33 plan rows, 8 bootstrap pairs, 20 DDIM updates at eta 0,
  0.5 s source-age limit. The flow lane adds its own frozen grid and does not change these.
- The planner request/result payload layout and the receipt protocol.
- The joint-command pipeline, gains, publish path and any safety threshold.
- Evidence manifest and event field names.
- Refusal reasons, their mapping and their text.
- The Python tooling under `tools/` (except `CMakeLists.txt` wiring).

A move commit changes no logic. A logic change is a separate commit.

## 5. Phases

Each phase is a separate branch from `fxy/test/diffusion-gap` and a separate review.
Phase order below is the recommended order, not the numeric order.

### R3 — Consolidate the CMake source lists (first)

- Replace the 33 hand-written lists with named groups: `X2_HOST_LOGIC_SOURCES`,
  `X2_D5_SOURCES`, `X2_VAE_SOURCES`, `X2_ROS_SOURCES`, plus one helper
  `x2_add_test(NAME <n> SOURCES <...>)`.
- Expected: `CMakeLists.txt` 395 → about 260 lines; one place per source group.
- Risk: **low.** Build-file only. A wrong group fails the link, which the build reports.
- Gate: `colcon build` `COLCON_RC=0`; every suite builds and passes with the same
  pass lines as the baseline.

### R4 — Split `hardware_runtime.cc` into concern files (largest single win)

Same class, several translation units. Public interface unchanged.

| New file | Contents | Target lines |
| --- | --- | --- |
| `detail/hardware_runtime_internal.{h,cc}` | the 325-line anonymous-namespace helpers, shared as `inline` functions | 350 |
| `src/hardware_runtime.cc` | constructor, `ConstructRuntime` steps, threads, `ControlLoop`, `TickManager`, publish, latch | ≤1,500 |
| `src/hardware_io.cc` | subscriptions, publishers, IMU and joint callbacks, anchor read, receive diagnostics | ≤650 |
| `src/hardware_observation.cc` | `AssembleObservation`, `BuildManagerObservation`, `FeedManagerObservations`, `MapMetadataToGroups` | ≤950 |
| `src/hardware_adoption.cc` | `Load*` / `Adopt*` for all five families, `ConfigurePolicyManager`, `BuildPipelineParams` | ≤1,300 |
| `src/hardware_diffusion_host.cc` | D5 preload, lane lifecycle, startup request, guidance menus, handover | ≤750 |
| `src/hardware_vae_host.cc` | VAE member menu, manifest, recovery, observe-only session, result evaluation | ≤550 |
| `src/hardware_console.cc` | `HandleKey`, `KeyboardLoop`, `PrintHelp`, `PrintStatus`, key menus | ≤500 |
| `src/hardware_evidence.cc` | `RecordSample`, `RecordRootStateEvidence`, manifest fields | ≤400 |

- Risk: **medium.** No unit test links `hardware_runtime.cc`; the compiler and a
  simulation rehearsal are the gate. The main technical trap is the file-local
  anonymous namespace: every helper must move exactly once.
- Gate: `colcon build` and all host suites; the aarch64 cross build
  (`./build_controller.sh robot`) because that lane compiles with different ONNX
  Runtime headers; one headless sim2sim engagement rehearsal with a console check.
- Also in this phase: group `hardware_runtime.h` by owner section header, without
  changing types. Member extraction into sub-objects is **not** part of R4 (see R7).

### R1 — Shared test support

- `tests/test_support.h`: `CHECK`, `CHECK_NEAR`, `CHECK_EQ`, the failure counter and
  `TestMain`. Delete the 19 copies.
- Split the giant suites by subject:
  - `diffusion_runtime_tests.cc` 4,282 → scheduler / history / chaining / window-trace
    files plus one shared `diffusion_runtime_harness.h` (the ~1,000-line scaffolding
    block becomes one include).
  - `hardware_logic_tests.cc` 3,697 → config-catalog-cli / pipeline-safety / adapters /
    evidence-trace.
- Expected: about −350 net lines, and every suite under 1,200 lines.
- Risk: **low.** Test-only. The pass line of each suite must stay identical, including
  check counts (`277` bundle, `3845` guidance, `965`/`150`/`44` Python tools).

### R2 — Shared small validators

- `include/.../detail/yaml_fields.h`: `Fail`, `StrictMap`, `StringField`,
  `FloatSequence`, `StringSequence`, `IsSha256Hex` from `diffusion_bundle.cc` and
  `diffusion_guidance.cc` (77 identical lines), plus the partial third copy in
  `vae_tracking_adapter.cc`.
- `include/.../detail/numeric_checks.h`: `AllFinite`, `Finite`, `MonotonicNowUs`.
- Expected: about −250 net lines; one owner per error message.
- Risk: **low**, but the error strings are behaviour. Text must stay byte-identical.
- Gate: suites that assert refusal messages.

### R5 — Split `diffusion_runtime.cc` and its header (unblocked by the merge)

Current line ranges in `src/diffusion_runtime.cc`:

| New file | Source lines moved | Contents |
| --- | --- | --- |
| `diffusion_protocol.{h,cc}` | 235–434 and 660–1150 | little-endian writer and reader, framing, request/result payloads, lifecycle names, and the `RequestNoiseGenerator` class body (742–800) |
| `diffusion_noise.{h,cc}` | 435–509 | `RequestNoiseGenerator`, frozen fallback state |
| `diffusion_window_trace.{h,cc}` | 510–659 | per-cycle window trace |
| `diffusion_planner_executor.{h,cc}` | 1151–1995 | `PlannerExecutor`, `SpawnedPlannerExecutor`, boot parameters |
| `diffusion_plan_window.{h,cc}` | new | pure row math: `SelectRow`, `PoseError`, `MeasuredRowInPlanFrame`, `ChainedPlanRow`, `RetargetRootBlock`, `RootRotationAngle` |
| `diffusion_runtime.cc` | 1996–end | owner lifecycle, history, scheduler, receipts, decode (~2,900) |

- The pure row math has no state. It becomes directly unit-testable, and it is the
  part that changes most often.
- Risk: **medium.** The D5 suites are strong: `diffusion_runtime_tests`,
  `diffusion_numerics_tests`, `diffusion_bundle_tests` and `diffusion_integration_tests`.
- **R5b, needed to reach the 1,200-line rule:** extract owner history (`AcceptedPair`
  ring, seeding, row append) and the request builder (`BuildRequest`, 241 lines) into
  two small classes with their own headers. Without R5b, `diffusion_runtime.cc` stays
  about 2,900 lines and keeps one allowlist entry.
- Follow-up in the same family, optional: split `diffusion_numerics.cc` into
  packer / statistics / samplers / ORT wrappers — the flow lane already put its grid in
  `diffusion_flow_grid.h`, so the sampler side is close to this shape — and split
  `diffusion_bundle.cc` into descriptor and closure files.

### R6 — Decompose `PolicyManager::Tick`

- `Tick` (280 lines) becomes `Tick` plus `ResolveOwnerSlot`, `TrySuccessorHandover`,
  `ProduceOwnerCandidate`, `NotifyWatchdog`. The step order of the 2026-10-11
  structure review stays a stated contract in the header.
- Risk: **medium-low.** `policy_manager_tests` (1,260 lines) covers the protocol.
  Add one test that asserts the step order, because order is the safety property.
- Also split `diffusion_controller_lane.cc` (1,388) into lane core, reference seeding
  and receipt mailbox. Gate: the D5 suites.

### R7 — Optional: one file per policy family

- After R4, the five families still share a call skeleton repeated at about 31 sites.
  Introduce one `PolicyFamilyHost` interface with `Adopt`, `RequestEngage`, `OnKey`,
  `EvidenceIdentity`, and one implementation file per family.
- Effect: a new family becomes one new file plus one registration line, not edits at
  31 sites. The flow family shows the cost: it needed edits in 13 source and header
  files.
- **Precondition:** host logic must be testable without ROS. Otherwise this change has
  no automated gate, which is not acceptable in the safety path.
- Risk: **highest of this plan.** Do it only with an explicit decision.

### R9 — Retarget the source-text wiring test (parent-owned, after R4)

`tests/runtime_wiring_tests.cc` reads `src/hardware_runtime.cc`, the runtime header and
`CMakeLists.txt` as text and asserts wiring properties on that text. Its own header states
that the coupling is intentional. Two changes break it without changing behaviour:

| Tree | Failures | Cause |
| --- | --- | --- |
| `ff08f44` (pre-R3) | **1** | stale needle: the test looks for `CreateSubscriptions(sensor_qos)`; the source says `CreateSubscriptions(latest_sensor_qos)`. Pre-existing test defect |
| `c36fcfd` (R3) | 17 | 16 CMake-text checks. `x2_add_test()` replaced the literal `add_executable(<target>` and `add_test(NAME <name>` text |
| R4 lane `ad78471` | 64 | +47. The eight member definitions the test reads moved to `hardware_io.cc` and `hardware_adoption.cc` |

Repair, in one parent-owned commit after R4 and R1 land:

1. Read every host runtime TU in a fixed order with `hardware_runtime.cc` first, so position
   checks that live inside one body stay meaningful, and fail loudly if a listed file is
   absent.
2. Correct the stale needle to `latest_sensor_qos` and state that it was a pre-existing defect.
3. Replace the CMake layout checks with `ParenCall(cmake, "x2_add_test(<target>")` and assert
   the required sources and `pthread` inside the returned call. This is robust to reordering
   and to further source splits.
4. Add the suite to every later gate. It was absent from the accepted baseline list, which is
   why R3 passed. That omission is a gate defect, not a test defect.

Risk: low. Test-only. Gate: the suite reports exactly 1 failure before the stale-needle fix
is folded in, and 0 after, with all other suites unchanged.

### R8 — Anti-regrowth check (small, recommended)

- `tools/check_structure.py`: fail if a production file exceeds 1,200 lines or a
  function exceeds 120 lines, with a baseline allowlist that may only shrink.
  Register it as a test.
- Also: move the 61 `orchestration/*.md` records into dated folders with one index, and
  keep designs in `docs/plan/`. Documentation only.

### R10 — Review round (2026-10-17, after R1-R9)

Six read-only reviewers covered one seam each. They had no shell tool, so their findings are
source traces. The parent executed every claim it accepted or rejected. Result: one P1, four
accepted P2s, two P2s refuted by execution, and one documentation inconsistency.

| Finding | Reviewer | Verified by | Disposition |
| --- | --- | --- | --- |
| R3 broke three consumers that parse `CMakeLists.txt` as text: `build_controller.sh --test`, `tests/run_vae_loader_gate.sh`, `tests/run_vae_runtime_gate.sh` | A (P1) | `bash -x` showed `sources=` empty and exit 1; the scripts' regex found no `add_executable` for three targets | **Fixed** by `tools/cmake_target_sources.py`, which parses both declaration forms and expands the groups; new ctest `cmake_targets_parse` |
| Allowlist "may only shrink" was false: a recorded size larger than measured passed | F (P2) | 1,300-line file with `lines: 1400` returned `ALLOW` and `PASS` | **Fixed**: exact equality; the same case now fails |
| Tool limit 150 vs plan 120 | F (P2) | read both | **Fixed**: 120; allowlist re-measured to 4 files + 28 functions |
| Raw and prefixed literals were not masked | F (P2) | `R"( } )"` produced `unmatched '}'` (fails closed, not silent) | **Fixed**: raw strings masked across lines |
| `extern "C" { ... }` hid definitions | F (P2) | a 200-line function inside it was not reported | **Fixed**: treated as namespace scope |
| No self-test for the gate | F (P2) | true | **Fixed**: `tools/tests/test_check_structure.py`, 10 cases, ctest |
| Definition headers with a default argument are skipped | F (P2) | the tool reported `G 203 > 150` | **Refuted** |
| `hardware_runtime.cc` header claimed two 500 Hz loops and local subscriber setup | B (P2) | inference is 50 Hz in every shipped config; the IO edge lives in `hardware_io.cc` | **Fixed** |
| Trace tool docstring named the old writer file | C (P2) | writer moved to `diffusion_window_trace.cc` | **Fixed** |
| A new host concern file could be omitted from the wiring test silently | E (P2) | true; the list was duplicated | **Fixed**: the test now reads `X2_HOST_RUNTIME_SOURCES` |
| Three per-target registration assertions were replaced by one that names no target | E (P2) | true | **Fixed**: each block asserts the target has no plain `add_executable()` |
| Test call log could outlive its declaration order | D (P3) | `calls` was declared after `Fixture` | **Fixed** |
| Header order contract was self-contradictory and omitted the publish step | D (P3) | read | **Fixed** |
| `kGroups` dead, missing `<cstdint>`, group name and comments inaccurate | B, A | `grep` found one definition and no user | **Fixed** |
| 241/241 statement checker normalises return values | D (P3) | read the scratch script | Recorded: the claim is weaker than stated; the line-by-line reading stands |

## 6. Order, effort, and branch coordination

Recommended order: **R3 → R4 → R1 → R2 → R5 → R6 → R8 → R7?**

Actual order used: R2 and R3 in parallel, then R4, then R1, then R9, then R5, R6, R8.
R2 was safe to run beside R3 because it is header-only and does not touch
`CMakeLists.txt`.

| Phase | Commit | Result |
| --- | --- | --- |
| R2 validators | `ba2f29b` | 12 duplicate definitions removed; `detail/yaml_fields.h` 111 lines, `detail/numeric_checks.h` 86 lines |
| R3 CMake | `c36fcfd` | 33 targets and 284 objects identical; `CMakeLists.txt` 395 → 424 lines, 8 groups + 1 helper |
| R4 host split | `ad78471` | `hardware_runtime.cc` 5,888 → 1,428; ten concern files, largest `hardware_adoption.cc` 1,025; bodies 106/106 identical |
| R1 tests | `025e4f8` | one `tests/test_support.h`; `diffusion_runtime_tests.cc` → 6 files; `hardware_logic_tests.cc` → 26 sections in 3 files; assertions 3365/238/355 identical |
| R9 wiring test | `fbecfb8` | retargeted at the ten host TUs; 1 failure → 0; four negative controls |
| R5 D5 split | `314c993` | `diffusion_runtime.cc` 4,887 → 3,030; four modules; 92/92 bodies identical |
| R6a manager | `b9bffd5` | `policy_manager.cc` 1,459 → 1,051; `Tick` 280 → 62; 241/241 statements in order |
| R6b lane | `225b95e` | `diffusion_controller_lane.cc` 1,380 → 1,031; 56/56 bodies identical; private `Impl` header |
| R8 size gate | `eee47a3`, `cecb3d3` | `tools/check_structure.py`, 22-entry allowlist, ctest 30; four negative controls |
| R10 review round | `1fdcf72` | six read-only reviewers; one P1 (three in-repo `CMakeLists.txt` text consumers broken by `x2_add_test`) fixed with `tools/cmake_target_sources.py`; allowlist made an exact snapshot; function limit 150 → 120; 10-case gate self-test. Details in section 5a |
| R5b plan window | `494ac60` | `SelectRow`, `PoseError`, `MeasuredRowInPlanFrame`, `RetargetRootBlock`, `RootRotationAngle`, `SelectionTrace` → `diffusion_plan_window.{h,cc}`; `diffusion_runtime.cc` 3,030 → 2,738; statements unchanged apart from declared access substitutions |
| R7 family seam | `f369b71` → `a4fb00c` | `PolicyFamilyHost` + registry; **3 of 5 families migrated** (vendor, tracking, standing); vae and diffusion deliberately not migrated - see "R7 outcome" below |
| Host gate wired | `d886e73` | `build_controller.sh --test` runs every host target, not only `x2_hardware_logic_tests` |
| Gate hardening | `7b1bc26`, `fe9202c` | three uncovered branches pinned; vendor engage wiring gated as a **text** gate; name-keyed `PolicyFamilyIdFromCatalog`; vendor runner id read from the family host |
| Owner names | `8b45201`, `11ca86a`, `4d4423d`, `d1b6116`, `330fc0f` | one definition per owner name and a name-keyed `PolicyFamilyIdFromOwner`; the two STANDING owners split (naming, then evidence identity); dead `AssembleObservation` deleted with its 470-line entry |
| R5c plan chaining | `e56816e` | `BuildRequest` 243 → 171 with `ApplyPlanChaining` extracted (76 lines); `ChainedPlanRow` moved, so plan line 180 is fully implemented |
| Bundle suite wired | `93d37bf` | `x2_diffusion_bundle_tests` registered with a generated fixture; `ctest` reports `all passed (277 checks)` |
| Selection timing | `0a37fb8` | `timing_select_us` times only the row selection again, with a negative control |

### Final measured state (updated in place 2026-10-17; `cecb3d3` column kept as history)

| Item | Start `ff08f44` | At `cecb3d3` | Now `0a37fb8` |
| --- | --- | --- | --- |
| Largest production file | 5,888 | 3,030 (`diffusion_runtime.cc`) | **2,736** (`diffusion_runtime.cc`) |
| Production files at 1,200 lines or more | 6 | 4 | **4** |
| Production source lines | 37,759 | 38,671 | **39,150** (R7 adds per-family files) |
| Test lines | 24,679 | 24,838 | **26,303** |
| Test files with a private `CHECK` block | 19 | 1 | **1** |
| CMake source lists | 33 hand-copied | 8 groups + 1 helper | **8 groups + 1 helper** |
| Compiler warnings | 16 lines / 3 sites | 16 lines / 3 sites | **16 lines / 3 sites** |
| Full `ctest` | 23/29 | 25/30 | **34 tests, 29 pass, 5 fail** |
| Remaining allowlist debt | not tracked | 4 files, 18 functions | **4 files, 27 functions** |

Allowed debt, measured and shrink-only: `diffusion_runtime.cc` 2,736, `hardware_runtime.cc`
1,428, `diffusion_bundle.cc` 1,288, `diffusion_numerics.cc` 1,222, plus 27 functions incl.
`LoadHardwareConfigBase` 921, `ConstructRuntime` 416, `DiffusionOwnerRuntime::Step` 308,
`ConfigurePolicyManager` 280, `ControlLoop` 244, `BuildRequest` 171. `AssembleObservation`
(470) left this list by deletion, not by splitting.

The function count rose from 18 to 27 because R10's 120-line limit replaced the earlier 150, and
because the count includes the functions R7 and R5b moved into new files. File debt fell.

### Parent gates (2026-10-17)

| Gate | Result |
| --- | --- |
| Host build `BUILD_TESTING=ON` | `COLCON_RC=0`, 16 warnings from the same 3 sites |
| Full `ctest` | **34 tests, 29 pass, 5 fail**; the 5 failures are `diffusion_preload_measurement` and the four style linters, all present at base. `lint_cmake` output byte-identical to base (22 errors, same two lines) |
| aarch64 cross build and package | `CROSS_BUILD_EXIT=0`; archive `dist-aarch64/x2-policy-20261017-184502-cecb3d3-caf17c38.tar.gz`; controller and planner worker are aarch64 ELF; manifest records `cecb3d3` |
| Offline policy and config checks | `--list-policies` 8 policies all `valid`; `--check-config` PASS on `x2_sim_harness.yaml` and `x2_sim_diffusion.yaml`, `command readiness: allowed` |
| Headless sim engagement smoke | banner, `JOINT_DEFAULT requested`, `standing policy engaged`, **`[sim] harness released`**, 368 `mode=release` samples, **0 with force above zero**, **0 safety latches**, pelvis z 0.658 m |

The smoke proves the host path still works after the split: registration before subscriptions,
callbacks, observation assembly, manager tick, control loop, command publish and harness release.
It is **not** a policy-quality measurement, and it ran on the CPU provider with software GL. The
cross build is current (`0a37fb8`); the smoke is not: it was taken at `1fdcf72` and was **not**
re-run, so it does not cover the R7, R5c, owner-name or evidence-identity work. Those commits rest
on the host build, `ctest` and the structure gate.

### R7 outcome: three of five families, two refused on design grounds

`PolicyFamilyHost` has three tenants: `vendor_tracking`, `tracking` (`4e1f8b8`) and `standing`
(`a4fb00c`). `policy_family_registry.cc` documents the recipe, and a family absent from its table
keeps its own hand-written path, so an unmigrated family cannot change behaviour by being absent.

Two families are **not** migrated, and that is a finding about the plan's premise ("the five
families share a call skeleton"), not an unfinished task:

- **VAE** already has `ClassifyVaeEngagement`, a ROS-free ten-fact classifier with about twenty
  assertions in `vae_runtime_tests.cc`. Re-hosting it would duplicate a better seam.
- **DIFFUSION** engages in two phases across two threads (`RequestDiffusionBootstrap` on the
  console thread, `ServiceDiffusionStartupRequest` on the owner thread), and its evidence text
  differs from its warning text. Flattening that into one `RequestEngage` would be a redesign.

The seam therefore covers the families whose engagement really is one ordered guard ladder. That
is the honest result: **3 of 5**, with the other two named and justified rather than forced.

Two limits worth recording. `FindPolicyFamilyHost` matches on each host's self-reported
`EvidenceIdentity().family`, so two hosts claiming one family would silently shadow each other;
a test asserting identity uniqueness across the table would close that. And the `standing` host
deliberately does not claim the `joint_default` owner: the hold keeps its own registration,
identity and path, pinned by a wiring check.

### Measured after R2 + R3 + R4 (2026-10-17, superseded by the final table above)

| Item | Value |
| --- | --- |
| Production source | 38,267 lines in 55 `.cc` and 51 `.h` |
| Production files at 1,200 lines or more | **6** — `diffusion_runtime.cc` 4,887, `policy_manager.cc` 1,459, `hardware_runtime.cc` 1,428, `diffusion_controller_lane.cc` 1,380, `diffusion_bundle.cc` 1,288, `diffusion_numerics.cc` 1,222 |
| Compiler warnings | 16 lines from 3 sites, unchanged from base |
| Gate suites | ten at their baseline line |
| `x2_runtime_wiring_tests` | 1 failure at `ff08f44`, 17 after R3, 64 after R4 — target of R9 |

The flow lane merged into `fxy/test/diffusion-gap` as a fast-forward on 2026-10-17, from
`2cb74d4` to `1cc7dce` (9 commits, 35 files, +4,319/−258). No conflict remains, so the
refactor starts from a single line of history. Do not push; nothing is pushed today.

| Phase | Effort | Note |
| --- | --- | --- |
| R3 CMake | 0.5 day | affects every target; do it before adding files |
| R4 `hardware_runtime` | 1.5 days | needs the cross build and one sim smoke |
| R1 test support | 0.5 day | test-only |
| R2 validators | 0.5 day | refusal text must not change |
| R5 + R5b `diffusion_runtime` | 2 days | strongest test coverage of the plan |
| R6 manager and lane | 0.5 day | add one order test |
| R8 check script, docs | 0.5 day | prevents regrowth |
| R7 family files | 2–3 days | needs a ROS-free seam first |

R7's estimate assumed all five families share one call skeleton. They do not: the seam fits
`vendor`, `tracking` and `standing`, while `vae` and `diffusion` are refused on design grounds (see
"R7 outcome"). The effort went into discovering that, which is why the result is three families and
a documented boundary rather than five families.

Total for R3, R4, R1, R2, R5, R6, R8: about 5.5 focused days.

## 7. Verification gate

Baseline at `1cc7dce` (final state in
`orchestration/2026-10-16/FLOW-D5-LANE-IMPLEMENTATION-20261016.md`). A change here is a regression.
Re-measure before phase R3 on the refactor branch.

| Gate | Baseline at `1cc7dce` |
| --- | --- |
| `colcon build` cold, fresh bases, `BUILD_TESTING=ON` | `COLCON_RC=0`, 1 min 27 s |
| `x2_diffusion_numerics_tests` | `failures=0 skipped=2` |
| `x2_diffusion_bundle_tests` (fixture) | `all passed (277 checks)` |
| `x2_diffusion_runtime_tests` | `all passed` |
| `x2_diffusion_runner_tests` | rc=0 |
| `x2_diffusion_guidance_tests` | `all passed (3845 checks)` |
| `x2_hardware_logic_tests` | `all passed` |
| `x2_policy_manager_tests` | `all passed` |
| `x2_diffusion_integration_tests`, flow bundle | `all passed (0 failures)` |
| `x2_diffusion_integration_tests`, DDIM bundle | 1 failure, `the owner dispatches an action after activation` — CPU-only-host timing, also red at base. Never report as a regression |
| `x2_loader_contract_tests` | **rc=2, pre-existing failure.** Never report as a regression |
| `x2_runtime_wiring_tests` | **1 failure at `ff08f44`** (stale needle). 17 after R3, 64 after R4. Retarget in R9. Add to every gate from now on |
| Python tool suites | `965` / `150` / `44` checks |

Additional gates:

- **R4 and R6:** aarch64 cross build and package (`./build_controller.sh robot`), because
  the robot lane compiles against ONNX Runtime API 22 headers. The host build does not
  cover that lane.
- **R4, R5, R6:** one headless simulation engagement smoke with matching console
  output, because no unit test links `hardware_runtime.cc`.
- Every phase: `git diff --stat -M` review, and a statement that the pass lines did not
  change.

## 8. Expected end state

| Item | Now | After R3–R6, R8 |
| --- | --- | --- |
| Production files over 2,000 lines | 2 | 0 |
| Production files 1,200 lines or more | 6 | 0 (one allowlist entry until R5b lands) |
| `HardwareRuntime` members in one file | 106 in 5,888 lines | 106 in 8 files, largest ≤1,500 |
| `diffusion_runtime.cc` | 4,887 | 5 modules by pure move; the owner TU stays about 2,900 until R5b |
| `Tick` | 280 lines | ≤90 lines plus 4 named steps |
| Test files with a private `CHECK` block | 19 | 1 shared header |
| YAML/finiteness helper copies | 12 | 2 owners |
| `CMakeLists.txt` source lists | 33 | 4 groups plus one helper |

Net line count changes little: R1, R2 and R3 remove about 600 lines, and the file splits
add about 800 to 1,000 lines of headers, includes and small adapters. Line count is not
the objective. Per-file size and one concern per file are the objective.

## 9. Decisions required

1. **Authorize the refactor at all?** Nothing runs before an explicit yes.
2. **Accept one short feature-work pause** for R4, because it needs the cross build and
   a sim2sim smoke, not only unit tests.
3. **Add R8's size check to the test gate?** It prevents the same regrowth.
4. **Is R7 (one file per policy family) wanted?** It is the only phase that changes
   structure in the safety path, and it needs a testable seam first.
5. **Promote the D5 line to `main`?** Nothing is pushed. `main` is an ancestor of the
   current branch, so this would also be a fast-forward (31 commits). That is a separate
   decision from this refactor.

## 10. Limits of this plan

- The measurements are from source reading and `wc -l` at `1cc7dce`. No build and no
  test ran for this plan. The baseline table comes from the flow-lane acceptance record,
  not from a new measurement today.
- Line targets are estimates. A file may need a small shared header, which the estimate
  does not include.
- The refactor does not fix any open defect. Findings F2, F3, F4 and F6 of
  `orchestration/2026-10-11/DIFFUSION-RUNNER-STRUCTURE-REVIEW-20261011.md` stay open.
- No phase changes hardware behaviour, and no phase is a validation of the D5 lane.
