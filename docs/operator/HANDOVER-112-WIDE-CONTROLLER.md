# Handover: the 112-wide, 29-action tennis controller

Date: 2026-11-06 (+08). This doc moves the controller-side work to a new session.
The training session keeps ownership of the mjlab tennis ladder and will not edit
`x2_docker` further.

**Read this first if you only take three lines:**

1. The code is committed and its gates pass, but **nothing is deployed on a robot**
   and the 112-wide path has never run on hardware.
2. The contract is `obs [1, 112]` → `actions [1, 29]`, and its widths come from the
   ONNX metadata only. A real training export already satisfies it; see §2.
3. Do not start `--hardware` from an assistant. Engagement needs an operator.

## 1. State

| item | value |
|---|---|
| repo | `x2_docker`, branch `fxy/test/flow-runner` |
| commit | **`d6469c8`** — `x2: serve the 112-wide, 29-action tennis policy` |
| diff | 24 files, +1132 / −248, working tree clean |
| gates | `build_controller.sh sim --test` (both host suites), container build, `check_structure.py` PASS, `cmake_target_sources.py --self-check` PASS |
| deployed | **no**. `.132` and `.147` still run the previous release recorded at `2ae5e55` (105-wide observation, 31 actions) |
| hardware runs of this code | none |

Not pushed: the branch has no upstream. Recorded in `REAL_ROBOT_DEPLOYMENT.md` and
`HARDWARE_CONTROLLER_DESIGN.md` where it touched them.

## 2. The ONNX contract, verified against a real export

Taken from `~/data/tennis_s7a_20261106/s7/2026-11-06_13-23-40_s7a-delayed-s7.onnx`,
not from a design note:

```
input   obs      [1, 112]
output  actions  [1, 29]

observation_names = base_ang_vel, projected_gravity, joint_pos, joint_vel,
                    actions, command, ball_hist_pelvis
joint_names         = 31 names, head_yaw_joint and head_pitch_joint included
action_joint_names   = 29 names, the same list without the two head joints
action_scale         = 29 values
default_joint_pos / joint_stiffness / joint_damping = 31 values each
command_names = twist
```

Widths: `112 = 3 + 3 + 31 + 31 + 29 + 3 + 12`. The last 12 are three
pelvis-frame ball samples, newest first, each `[x, y, z, age]`.

**Widths are read from metadata.** No code path hard-codes 112 or 29. An export
that declares no `action_joint_names` keeps actions == joints, which preserves the
102- and 105-wide exports unchanged (`PolicyActionWidth()`,
`policy_adapter.h:96`).

`ball_hist_pelvis` is the term that identifies a tennis export: the family
classification is "the observation names end with a ball term", applied in
`hardware_console.cc`, `hardware_adoption.cc`, `hardware_evidence.cc` and
`hardware_requests.cc`.

## 3. What the commit implements

- `PolicyMetadata::action_joint_names` (optional) and a per-key length rule in
  `ParsePolicyMetadata`, so a malformed export is refused at load rather than
  mis-indexed at the first tick.
- `VelocityBallTerm` enum, `kBallHistoryWidth = 12`, and the
  `BallHistorySample{ball_center_pelvis, age_s}` seam between the provider and the
  adapter. `VelocityAdapter::BuildObservation` writes the 3, 3, 31, 31, 29, 3, 12
  blocks in that order.
- `BuildAdapterTarget` (`policy_adapter.cc:449`) maps action `i` to its joint **by
  name**: `action_scale` is indexed by ACTION, the joint vectors by JOINT. Joints the
  policy does not command (the head on the 29-action export) take their hold pose from
  the operator config, not from the ONNX:
  `joint_default.pose_source: config` in `config/hardware/x2_tennis.yaml:107`.
  The equal-width path stays bit-identical, and malformed or duplicate names are
  refused.
- Six review findings fixed in the same commit: a load-time refusal in
  `ValidateLoadedPoliciesCommandReady` (`policy_loader.cc:628`) when a 29-action
  export has no usable `pose_source`; an epoch restart drops retained ball history;
  future-stamp ages are handled; `BuildManagerObservation` reduced 331 → 231 lines;
  a discarded conversion removed from `source_runners.cc:534`; the action→joint map
  precomputed.
- **Latent bug closed:** `previous_action_` was sized by `joint_names.size()`. A
  31-wide write into a 29-wide `actions` term would have corrupted the `command` and
  ball blocks on every tick, so the bug would have looked like a perception fault.
- `structure_allowlist.json`: `ConfigurePolicyManager` was already over its record at
  HEAD, so it was re-recorded at 407, five of which are this change.

## 4. The age rule, and one stale comment to fix

`ball_observation_provider.cc:231-256` and `ball_observation_provider.h:120-130`:

- **A positive age is always the real capture-to-read latency.** It is never
  clamped to zero.
- A stamp *ahead* of the read clock by at most `kFutureSkewAllowanceNs`
  (**100 ms**, `ball_observation_provider.h:125`) reports age 0 as clock skew. A
  larger lead cannot be aged at all and reports `kUnageableSampleAgeS` (**3600 s**),
  a large finite value, never 0 and never infinity.
- History is newest first and the reported ages are non-decreasing with slot index.
- **The actor never reads that unbounded age.** `policy_adapter.cc`
  (`AdapterObsContext::BallHistoryObs`) clips it to **1.0 s**, which is what the
  training task fed the actor (`BALL_HISTORY_AGE_CLIP_S` in mjlab's
  `tennis_constants.py`). The provider stays the honest measurement layer; the
  clip is at the boundary the two sides share, because an age the export never
  saw is out-of-distribution input, not a large number. `.234` measured a median
  age of 1.20 s and a maximum of 4.33 s in the 17 s run of 2026-11-07.
- **The history restarts at every engagement** (`BallObservationProvider::ResetHistory`,
  called from the tennis engage path). Training clears its ring at each episode
  reset, so a sample captured before the engage cannot be read as this episode's
  measurement. `HasValue()` is false until the next message, so the term reads
  zeros for the tick or two before the first capture of the episode, and a
  re-engage also needs a fresh estimate.

**Defect to fix (doc only):** the comment at `ball_observation_provider.h:47` still
says "(1 s)" and describes the earlier clamp, where every sample younger than the
allowance reported 0 — which silently zeroed the entire operating range. The
constant is correct at 100 ms; the comment is not.

This matters beyond style: the training ladder trains on the reported age (S3 and
later read it per sample), so a controller that reports 0 for a 200 ms old sample
teaches the wrong policy.

## 5. Gates, and the one that does not cover what you would expect

```bash
./build_controller.sh sim --test     # host suites
python3 tools/check_structure.py     # PASS at d6469c8
python3 tools/cmake_target_sources.py --self-check
```

`HOST_TEST_TARGETS` (`build_controller.sh:104`) is now
`x2_hardware_logic_tests x2_policy_family_host_tests x2_joint_history_tests`. The target
`x2_ball_observation_provider_tests` **exists** (`CMakeLists.txt:286`) but is still not in
that list, so `BallObservationProvider::History()` and the new load-time refusal are
not exercised by any gate. That remains the largest coverage gap.

## 5b. Measured-joint ring and capture-time ball conversion (2026-11-08)

`x2::JointHistory` (`include/.../joint_history.h`, `src/joint_history.cc`) keeps the last 64
measured joint vectors, fed once per 50 Hz inference tick and stamped with the time the values
describe. `FillBallPosTerm` and `FillBallHistoryTerm` convert each ball sample with the joints at
its capture stamp, so every slot is expressed in its own capture-time pelvis frame, which is what
training stored. A miss (`kTooOld`, `kGap`, `kEmpty`) keeps this tick's joints and is counted;
`kFuture` accepts a lead of at most 60 ms, beyond that it is a `kGap`.

Evidence: the 1 Hz `ball_observation` line carries `joint_match` plus the ring counters, and
`tennis_engage_joint_ring` reports the fill level at engagement. The optional
`hardware.ball_observation.log_joint_history` (default false) adds a `joint_history` line.

Offline measurement behind the change, run `20261108T033752Z`: capture-to-first-use p50 101 ms;
converting the same camera point with the read tick's joints instead of the capture-time joints
costs p50 20 mm, p95 69 mm, max 154 mm; time-matched, the ball's world position range falls from
161/242/191 mm to 110/55/94 mm. Not yet observed at run time: the feed seam, the 1 Hz line and
the engagement event need one supervised sim session.

## 6. Follow-ups, in the order I would take them

1. **Add `x2_ball_observation_provider_tests` to `HOST_TEST_TARGETS`** and make the
   age ordering and the load-time refusal covered. Nothing else in §6 matters if the
   age path can regress silently.
2. **Fix the stale comment** in §4.
3. **Decide the `measured` path.** `source_runners.cc` builds `measured` in ACTION
   order every tick and `Step` ignores it. Either wire it or delete it; right now it
   is dead work between two live paths and it is the kind of thing that later looks
   like a missing input.
4. **`VelocityAdapter::BuildTarget` hold wiring has no production call site**
   (`velocity_adapter.cc:140`). Either the runtime should call it or the hold branch
   should be removed; today the hold pose reaches the pipeline by a different route,
   so the branch is unreachable in production.
5. **The one age/order test case decision is still open** — whether to assert the
   non-decreasing-age property per slot or only at the boundaries.

## 7. What the training side will hand you

All policies are 112/29 and export `action_joint_names`; exports are in each run
directory next to the checkpoint.

| rung | local checkpoint | condition | measured closed loop |
|---|---|---|---|
| S6 | `~/data/tennis_s6_20261106/s{7,17,27}/model_16993.pt` | release uniform 0–0.40 m | 6597–6621 flights, 0 drops, 32/32 censored, apex 0.399–0.401 m |
| S7a | `~/data/tennis_s7a_20261106/s{7,17,27}/model_18000.pt` | + held 0.40 m, 0–2 s wait | training only; grid pending |
| S7b | pending (~16:05 +08) | + hold 0.10–0.40 m | training only |

Baseline for comparison: **S4b** is flat from 0 to 140 ms with and without stalls,
zero drops, and still works at a pure 200 ms.

Two numbers the controller must respect:

- **R9, an estimator requirement: latency + longest gap ≤ 0.34 s.** 140 ms + a 0.2 s
  stall works (6624 flights, 0 drops); 200 ms + 0.2 s fails (3518 flights, 52 drops).
  Either term may exceed the training band; their sum may not.
- **Deployment band 0–180 ms, not 0–140.** The measured chain is 110–141 ms, so a
  140 ms ceiling has no margin. This is a recommendation, not a trained rung.

## 8. Hardware state, so you do not rediscover it

- **`.147`**: head yaw error code 1027, frozen at `+3.141590118` rad. The 29-action
  export does not command the head, so the hold pose must come from config — which is
  exactly the `pose_source: config` path this commit adds.
- **`.132`**: head yaw effectively dead (0.057 rad measured for 1.400 rad commanded).
  Stereo rectification leaves ~22 px residual vertical disparity against 1.48 px on
  `.147`, producing 34 % ghost estimates. `.132` also belongs to the soccer project.
- **Camera→pelvis extrinsic is nominal CAD** (24.69 mm / 1.24°), so every
  pelvis-frame ball position inherits that error.
- No robot work is authorised from this handover. Engagement is operator-supervised.

## 9. Ownership boundaries

| area | owner | notes |
|---|---|---|
| `x2_docker` controller | **this handover's receiver** | start at §6 |
| mjlab tennis ladder | training session | S7b running; no controller edits from it |
| `ESS/x2` estimator + contract | Ess session | `docs/operator/TENNIS-BALL-ESTIMATOR-CONTRACT.md`, Rule 0: publish nothing when the ball is not seen |
| `perception/tennis_node.py` `--coast` | Ess session | default flipped to `False`; uncommitted at handover time |

## 10. First check to run

Before any deployment discussion, prove the contract end to end against the S6
export with the config that would actually be used:

```bash
python3 -c "import onnx,sys; m=onnx.load(sys.argv[1]); print({p.key: p.value[:80] for p in m.metadata_props})" \
  ~/data/tennis_s6_20261106/s7/*.onnx 2>/dev/null || true
# then, with the 112-wide arm:
x2_ctrl --check-config -c config/hardware/x2_tennis_hardware.yaml   # PASS expected
```

`--check-config` PASS is a software statement only. It does not show that the
policy balances a ball, and it does not show that the deployed estimator's ages are
truthful. Both remain unmeasured on hardware.
