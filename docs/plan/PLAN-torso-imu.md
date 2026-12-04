# PLAN — torso-IMU tracking mode (anchor + base velocity from the X2 chest IMU)

> **Note (2026-10-17):** the observation builder this plan refers to,
> `HardwareRuntime::AssembleObservation`, was deleted in commit `330fc0f`. It had no caller
> after synchronous manager inference took over. The live observation path is the policy-manager
> observation feed (`BuildManagerObservation` / `FeedManagerObservations`). Read the references
> below as the design record of 2026-09-24, not as a description of current code.
Status: **implemented offline, not deployed.** Decisions resolved 2026-09-24 (§3). Deploy-side
code, tests and docs are in the working tree and the full offline suite passes (§10). Remaining:
a torso-IMU checkpoint to actually run, the deferred simulator check (§5), the numeric-parity
extension for a real torso-IMU export, and the aarch64 package/deploy.

Goal: add a *torso-IMU* variant of the tracking mode in which **both** the tracking anchor
orientation **and** the base-velocity observation are sourced from the physical torso IMU,
selected automatically from ONNX metadata — no new launch flag, no per-policy YAML override,
no filename heuristic. One controller binary and one selection rule must stay correct in the
simulator and on the robot. Existing pelvis-anchor and pelvis-IMU+waist-FK policies keep
their current behavior bit-for-bit.

---

## 1. Verified physical contract

### 1.1 Topic naming is a trap

The AimDK HAL doc (`x2_references/aimdk-aarch64-artifacts/docs/.../hal/sensor.html`) lists:

| HAL topic | Vendor doc | Actual body | Rate |
|---|---|---|---|
| `/aima/hal/imu/torso/state` | 胯部 IMU ("hip") | **pelvis** | 500 Hz |
| `/aima/hal/imu/chest/state` | 胸部 IMU ("chest") | **upper torso** | 500 Hz |
| `/aima/hal/sensor/lidar_chest_front/imu` | Lidar IMU | lidar | 200 Hz |
| `/aima/hal/sensor/rgbd_head_front/imu` | RGBD IMU | head camera | 200 Hz |

Both `imu/*` messages carry `frame_id: base_link`, which distinguishes nothing.
**Never infer the body from the topic name or from `frame_id`.**

### 1.2 Real-hardware identification (the decisive evidence)

`mjlab/logs/diagnostics/x2_real_imu_20260917/REPORT.md` (bag `~/data/20260917T073339Z_manual`,
firmware `release-lx2501_3_t3d5-soc1-v1.1.4`, 93 s, waist yaw swept +102.44°/−92.25°):

- The **torso topic** yaw follows the pelvis: a +99.25° waist rotation moves the torso-topic
  yaw by **−100.31°**.
- The **chest topic** yaw does **not** follow the pelvis: the same rotation moves it by
  **+0.015°** — i.e. it stays with the held upper body.
- `R_pelvis_topic · Rz(wyaw) · Ry(wpitch) · Rx(wroll)` reproduces the measured **chest**
  quaternion with **median 2.40°, p95 3.70°, max 4.46°** and **no fitted offsets**. Reversing
  the body assignment gives median 43.65°.
- The waist transform itself was checked against the MJCF FK on 94 joint samples: max
  difference **6.75e-15°** (so the FK formula is exact; the 2.4° is the *IMU-vs-FK estimator
  disagreement*, not a formula error).
- Chest gyro is body-frame consistent: yaw-axis correlation **0.999907** between the gyro and
  a centered 100 ms orientation derivative.
- Correlation of `chest_yaw − torso_yaw` with measured `waist_yaw`: **0.99971**, slope
  1.00065, offset −2.24°, residual RMS 1.20°.

**Conclusion:** the chest topic is a genuine, directly measured upper-torso orientation and
gyro, nominally aligned with `torso_link` (MJCF site `imu_1` has **no** site `quat`, i.e. its
frame is the `torso_link` frame). It is a usable torso anchor source that is **independent of
the waist joint measurements**. The −2.24° offset must **not** be hard-coded: the report
explicitly warns the residual drifts and is not an extrinsic calibration.

### 1.3 MJCF IMU sites

`mjlab/src/mjlab/asset_zoo/robots/agibot_x2/xmls/x2_ultra.xml` (and all four URDFs under
`x2_references/X2_URDF-v1.3.0`):

```
site imu_0  pos  0.0239465 -0.000228682 0.04171   (child of pelvis)      mesh imu_in_pelvis_link
site imu_1  pos -0.0248787  0.00198528  0.105938  (child of torso_link)  mesh imu_in_torso_link
site imu_2  pos  0.0259999 -8.25389e-05 0.0176    (child of head_pitch_link)
```

Only `imu_0` backs active sensors today (`gyro/velocimeter/accelerometer/framezaxis`).
`imu_1` exists and is unused. All IMU links are attached with `rpy = 0 0 0`.

### 1.4 What the controller does today

- Subscribes **only** `/aima/hal/imu/torso/state`
  (`HardwareRuntime::CreateSubscriptions`, `hardware_runtime.cc:892`), and calls it the
  **pelvis** IMU (`TorsoImuCallback` → `sensor_copy_.quat/ang_vel/has_imu`).
- `ReadTrackingAnchorOrientationLocked` (`hardware_runtime.cc:1306`) wraps that quaternion as
  `pelvis_quat_w` and calls `ComputeMeasuredAnchorOrientation(anchor, pelvis_quat_w, waist_ypr, …)`.
- `AssembleObservation` (`hardware_runtime.cc:1345`) sets
  `ctx.ang_vel` and `ctx.projected_gravity` from that same IMU.
- Anchor sources today (`anchor_contract.cc`, `SetContract`):
  `pelvis` → `"pelvis_imu"`; `torso_link` → `"pelvis_imu_plus_waist_fk"`.
- `SwitchVelocityGateOk` uses `sensor_copy_.ang_vel` (the pelvis gyro) as a *physics* gate.

### 1.5 What training does

`mjlab/src/mjlab/tasks/tracking/tracking_env_cfg.py`:

```python
"base_lin_vel": ObservationTermCfg(func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}),
"base_ang_vel": ObservationTermCfg(func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}),
```

so `base_ang_vel` is **already an IMU-sensor term** (site `imu_0`), *not* a root-body state,
and `obs_delay` DR delays exactly `joint_pos`, `joint_vel`, `base_ang_vel`. `motion_anchor_ori_b`
uses the *true* anchor body orientation (`CommandTerm.robot_anchor_quat_w`), and the deployed
NSE exports **drop** `motion_anchor_pos_b` and `base_lin_vel` (no state estimation).

Mainline actor terms for the deployed 164-wide export:
`command, motion_lookahead, motion_anchor_ori_b, base_ang_vel, joint_pos, joint_vel, actions`.
Note there is **no** `projected_gravity` term in the mainline NSE config — it appears only in
the `projected_gravity` / `projected_gravity_anchor` ablations, and there it is the **root
(pelvis)** measurement.

### 1.6 Concurrent work already in progress in mjlab (uncommitted)

`mjlab` has three modified files as of this plan (observed mid-session — do not duplicate or
overwrite without coordinating):

- `src/mjlab/tasks/tracking/config/agibot_x2/env_cfgs.py`
  - `X2TrackingImuSource = Literal["pelvis", "torso"]`
  - `_torso_imu_sensors()` — task-local `gyro`/`velocimeter` `BuiltinSensorCfg` on site
    `imu_1`, named `robot/imu_1_ang_vel` / `robot/imu_1_lin_vel`
  - `_select_imu_source(cfg, imu_source)` — re-points the `sensor_name` param of every present
    `base_ang_vel`/`base_lin_vel` term in the **actor and critic** groups
  - `imu_source` threaded through `agibot_x2_flat_tracking_env_cfg` and
    `agibot_x2_flat_tracking_correlated_dr_env_cfg`
- `src/mjlab/tasks/tracking/config/agibot_x2/__init__.py` — new registered task
  `Mjlab-Tracking-Flat-AgiBot-X2-No-State-Estimation-Correlated-DR-Reduced-Perturbations-Torso-IMU`
- `src/mjlab/rl/exporter_utils.py` — new `resolve_site_sensor_frame()` plus three new per-term
  metadata arrays, aligned with `observation_names`:
  `observation_terms_sensor_name`, `observation_terms_sensor_site`,
  `observation_terms_sensor_body` (entity prefix stripped).

That work **covers the `base_ang_vel` half only**. It does not change the anchor: in training
the anchor is always the true `torso_link` orientation, so the deploy side must still decide
how to *measure* it. The anchor half is the part this plan owns.

---

## 2. What "everything on torso" means concretely

| Observation term | pelvis mode (today) | torso mode (this plan) |
|---|---|---|
| `motion_anchor_ori_b` reference frame | `pelvis` body | `torso_link` body |
| measured anchor orientation | pelvis IMU quaternion | **torso IMU (chest topic) quaternion** |
| `base_ang_vel` | pelvis gyro, `/imu/torso/state` | **torso gyro, `/imu/chest/state`** |
| `projected_gravity` (ablation only) | pelvis frame | *unchanged unless a torso ablation is trained* (§3b) |

The controller must reach this state **from metadata alone**.

---

## 3. Scope decisions — RESOLVED (2026-09-24)

| # | Decision | Answer |
|---|---|---|
| (a) | Anchor-source authority | **Derive from the export's sensor metadata.** The `torso_link` anchor + torso-IMU combination is unique because a torso-IMU + pelvis-anchor policy will not be trained, so no dedicated metadata key is needed. |
| (b) | `projected_gravity` | **Not used by the torso setup; stays pelvis-sourced** (the standing, vendor and projected-gravity-ablation policies still need the pelvis value). A policy that resolves to the torso IMU **and** declares a `projected_gravity` actor term is an unsupported contract and is rejected at load time rather than silently fed pelvis-frame gravity. |
| (c) | `base_lin_vel` | No action (dropped by NSE exports). |
| (d) | Accuracy expectation | Confirmed: torso-IMU anchoring is a robustness/consistency choice, not a demonstrated accuracy win over the analytic FK. |
| (e) | Simulator lane | ~~Assume the simulator's chest topic is the torso orientation, like the real robot.~~ **Superseded 2026-09-25** — that assumption is false: the vendor sim model defines no `imu_1` sensors at all, so its chest topic cannot carry the torso. Superseded by the decision to **synthesize** the torso IMU in the sim lane from the pelvis IMU + waist encoders (purpose: shape/plumbing validation only; performance is a real-robot question). See `SIM_TORSO_IMU.md`. |

### 3.1 Derivation rule (final)

Derive the policy family from already-exported metadata:

| anchor body | `base_ang_vel` sensor body | resolved measured-anchor source |
|---|---|---|
| `pelvis` | `pelvis` | `pelvis_imu` (unchanged) |
| `torso_link` | `pelvis` | `pelvis_imu_plus_waist_fk` (unchanged) |
| `torso_link` | `torso_link` | **`torso_imu`** (new) |

This needs **no new metadata key** and no launch flag. The pelvis-anchor and FK torso-anchor
rows are the currently shipped behavior and must not change.

### 3.2 `projected_gravity` consumers (verified)

Not used by the torso-IMU policy, but **not** dead code — `motion_anchor_ori_b` satisfies
`observation_plan.cc`'s "projected_gravity or motion_anchor_ori_b" requirement for it:

| Consumer | Obs | Needs gravity | IMU |
|---|---:|---|---|
| standing velocity (`velocity_adapter.cc`) | 102 | yes (3/102 + `norm≈1` check) | pelvis |
| vendor tracking (`vendor_tracking_adapter.cc`) | 170 | yes | pelvis |
| `projected-gravity` / `-anchor` ablations (`tracking_adapter.cc`) | 161 / 167 | yes | pelvis |
| torso-IMU tracking (new) | 164 | no | torso gyro only |

`policy_loader.cc` already reports `"projected_gravity_frame":"pelvis"` for the velocity and
vendor policies.

### 3.3 Accuracy trade-off (accepted)

For the *anchor*, FK reproduces the training target analytically (validated to <1e-14°) and only
depends on waist joint measurement; the chest IMU is an estimated measurement that disagrees
with FK by 2.4° median. Torso-IMU anchoring is a **robustness/consistency** choice (no
waist-encoder dependence, and the sensor the policy was trained to read), **not a demonstrated
accuracy win**. Recorded in the docs and the trace; reversible per policy.

---

## 4. Design

### 4.1 Authority

1. Primary: the export's per-term sensor metadata
   (`observation_names` + `observation_terms_sensor_name/_site/_body`), indexed to the
   `base_ang_vel` term. Reject if the arrays are missing or a different length than
   `observation_names` **when at least one is present**; treat *all three absent* as legacy.
2. Legacy fallback (all three absent, e.g. every currently shipped ONNX): pelvis gyro +
   existing anchor rules — byte-identical behavior to today.
3. Site/body → HAL topic mapping, with the body name as the authority and the site name checked
   for consistency:

| sensor site | parent body | HAL topic | internal name |
|---|---|---|---|
| `imu_0` | `pelvis` | `/aima/hal/imu/torso/state` | `pelvis_imu` |
| `imu_1` | `torso_link` | `/aima/hal/imu/chest/state` | `torso_imu` |

   Unknown site, unknown body, or a site/body pair that disagrees with this table → **fail
   closed at load time** with a clear error. Accept an optional `robot/` entity prefix on
   either field (the exporter strips it; verify what actually lands in the ONNX — see §6 T1).

### 4.2 Contract (`anchor_contract.h` / `anchor_contract.cc`)

- Keep `TrackingAnchor {NONE, PELVIS, TORSO}`.
- Add `enum class ImuSource { PELVIS, TORSO }` with `ImuSourceName()` →
  `"pelvis_imu"` / `"torso_imu"`, and `HalTopicForImuSource()`.
- Extend `AnchorContract` with `ImuSource imu_source{ImuSource::PELVIS}` and
  `std::string base_ang_vel_source;` (`"pelvis_imu"` / `"torso_imu"`).
- New resolver entry point that takes the observation term names plus the three sensor arrays
  and resolves the `base_ang_vel` source; keep the existing two `ResolveAnchorContract`
  overloads working and fold the IMU resolution into the same resolution step so there is one
  source of truth.
- `ComputeMeasuredAnchorOrientation` gets an explicit torso-IMU input:
  `(anchor, pelvis_quat_w, torso_quat_w, waist_ypr, imu_source, …)` with branches
  - `TORSO` + `TORSO` IMU → validate/normalize `torso_quat_w` (reject non-finite, norm
    deviation > 5e-2, or norm < 1e-6) — no waist FK, waist joints never read;
  - `TORSO` + `PELVIS` IMU → existing `ComputeX2TorsoOrientation(pelvis_quat_w, waist_ypr, …)`
    and the existing "waist joint missing" error;
  - `PELVIS` → unchanged;
  - `NONE` → unchanged failure.
- `orientation_source` gains the value `"torso_imu"`; every existing value keeps its meaning.

### 4.3 Runtime (`hardware_runtime.{h,cc}`)

- New `torso_imu_sub_` → `/aima/hal/imu/chest/state`, callback `TorsoChestImuCallback`.
- Extend `SensorCopy` (header ~line 121) with a second, independent IMU slot so the pelvis
  values stay untouched: `chest_quat[4]`, `chest_ang_vel[3]`, `has_chest_imu`,
  `chest_imu_source_stamp_valid`, `chest_imu_stamp_us`, `chest_imu_receive_mono_us`.
- `AssembleObservation`:
  - `ctx.pelvis_quat_w` **always** from the pelvis IMU (raw pelvis preserved, as the report
    recommends);
  - add `ctx.torso_quat_w` from the chest IMU slot;
  - select `ctx.ang_vel` from the resolved `ImuSource` (torso γ when the policy declares it);
  - `ctx.projected_gravity` stays pelvis unless §3(b) is answered otherwise;
  - the anchor is still obtained through `ReadTrackingAnchorOrientationLocked`, which now
    dispatches on `(anchor, imu_source)` — all three existing call sites stay unchanged.
- `ReadTrackingAnchorOrientationLocked`: require `has_chest_imu` (error:
  `"torso IMU has not been received yet"`) when the torso-IMU branch is selected; never
  silently fall back to the pelvis IMU or to FK.
- Safety / freshness:
  - `MarkSensor("chest_imu", …)` in the new callback; keep the existing `"torso_imu"` label for
    the pelvis topic (it is referenced in evidence) but add a comment that it means the pelvis
    IMU.
  - **Requirement-scoped**: only require the chest IMU when a loaded policy resolved
    `ImuSource::TORSO`. A robot or firmware that never publishes the chest topic must not latch
    when the mode is unused. Since the policy set is known at startup, resolve the requirement
    before the safety watchdog is armed.
  - Latency/staleness: the report measured occasional ~288 ms arrival outliers on the chest
    topic in a passive capture — treat the chest topic's freshness like the existing IMU
    freshness, and re-measure rather than importing that number.
- `SwitchVelocityGateOk`: keep using the **pelvis** gyro (a physics gate about the robot's body,
  not an observation), and document the choice so it is not "fixed" by accident later.
  *Confirm.*
- Inference trace (`inference_trace.{h,cc}`): add `selected_imu_source`,
  `has_measured_torso_imu`, `measured_torso_quat_*`, `gyro_source`; keep the existing
  `pelvis_*` fields truthful (populated only when the pelvis is actually the source) as was done
  for the anchor aliases.

### 4.4 Loader / JSON / trace contract

- `LoadedPolicy` (`policy_loader.h`): add `base_ang_vel_source` next to
  `anchor_orientation_source`.
- `policy_loader.cc` JSON: `frame_conventions.anchor_orientation` keeps its shape and gains the
  `"torso_imu"` source value; add
  `frame_conventions.base_ang_vel = {name, site, body, topic}`.
- `tests/loader_json_contract.sh` and `tests/loader_contract_tests.cc`: extend, do not rewrite.
- Docs: `README.md` §7, `SETUP.md` §5c, `REAL_ROBOT_DEPLOYMENT.md` §5.2/§6 — the topic-name
  trap, the selection rule, the accuracy trade-off, and the sim caveat (§5).

---

## 5. Simulator lane — RESOLVED 2026-09-25 (the earlier assumption was false)

**Decision: synthesize the torso IMU in the sim lane** from the pelvis IMU + waist encoders, and
use it to validate only that the controller resolves the source and feeds the observation terms in
the right shape, order and frame. Performance is a real-robot question. Full evidence, the exact
transform, and what the signal can and cannot prove: **`SIM_TORSO_IMU.md`**.

Why the earlier assumption is dead: the vendor simulator's
`configuration/robot/lx2501_3_t2d5/model_info/x2.xml` declares IMU sensors **only** on site
`imu_0` (pelvis). `imu_1` exists purely as a site on `torso_link`; the `imu1-*` sensor block is
inside an XML comment, and the five names the app actually looks up
(`body-orientation-imu_1`, `body-angular-velocity-imu_1`, … — declared in `model_info/default.yaml`)
are defined nowhere in the model. So the sim's `/aima/hal/imu/chest/state` cannot be a torso
measurement, which also explains the earlier reading that both topics report the pelvis mount
(`SETUP.md` §5). Neither simulator build hardcodes sensor names — both resolve them from that YAML
via `mj_name2id` — so this is a vendor *model* omission, not an app limitation.

Consequences for this plan:

- Torso-IMU modes are **not** validated for accuracy in the sim lane, and a green sim2sim run must
  not be read as one. In the sim the synthesized torso signal is exact FK, so it is *more* accurate
  than the real chest IMU (2.4° median disagreement on hardware).
- A numerical comparison cannot distinguish "read the chest topic" from "silently fell back to
  FK", because in the sim they agree by construction. Verify by evidence instead: the resolved
  source in `--check-config` and the trace, plus a **negative test** — stop the publisher and
  confirm the controller latches rather than silently continuing (`SIM_TORSO_IMU.md` §7).
- The vendor-model fix (add the `body-*-imu_1` sensors to a variant) is **deferred, not rejected**.
  Note uncommenting the vendor's own block does *not* work: those sensors are named `imu1-gyro` /
  `imu1-acc` / `imu1-quat`, not the names the publisher looks up.

---

## 6. Verification plan

Tests, in the order they should be written (red first):

- **T1 metadata plumbing.** Export a torso-IMU checkpoint (or hand-edit a fixture) and assert the
  exact strings in `observation_terms_sensor_site` / `_body` for the `base_ang_vel` term
  (settle whether the site is `imu_1` or `robot/imu_1`); accept an optional `robot/` prefix on
  either field so the resolver is insensitive to that detail.
- **T1a simulator check (deferred, §5).** On the next simulator session, command a nonzero waist
  pose and compare the chest-topic orientation against `pelvis ⊗ waistFK`.
- **T2 resolver unit tests** (`tests/hardware_logic_tests.cc`, alongside the existing
  `contract.orientation_source` checks ~line 1935):
  - legacy ONNX (no sensor arrays) → `pelvis_imu` + `pelvis_imu_plus_waist_fk` (regression);
  - torso ONNX → `torso_imu` for both the gyro and the measured anchor;
  - negative: array length ≠ `observation_names`; unknown site; unknown body; site/body that
    contradict each other; duplicate/absent `base_ang_vel`; `anchor_body_name=torso_link` with a
    torso sensor but no chest IMU at run time.
- **T3 measured-anchor branch tests**: torso+chest path ignores waist joints entirely (feed
  missing/garbage waist joints and expect success); rejects non-finite, zero-norm and
  non-unit chest quaternions; pelvis path unchanged.
- **T4 numeric parity** (`tests/parity_harness.cc`, `generate_parity_actor_fixtures.py`,
  `check_tracking_numeric_parity.py`): extend the existing 12-case suite with synthetic cases
  where the gyro and the anchor come from distinct pelvis/chest inputs, plus real-ONNX frames
  0/10/50 for a torso-IMU export. The existing "wrong torso" negative must still fail.
- **T5 trace serialization** (`tests/inference_trace_tests.cc`): pelvis, FK-torso, torso-IMU and
  anchor-free records; assert the new fields and that old aliases stay truthful.
- **T6 JSON contract** (`tests/loader_json_contract.sh`, `loader_contract_tests.cc`).
- **T7 runtime negatives**: chest topic never received; chest topic stale; chest topic present
  but the mode unused (must **not** latch); torso-IMU policy started before the chest topic
  arrives (must fail closed at engagement, not fall back).
- **T8 parser/style**: `ruff --select F` on touched Python, the existing C++ test targets, and
  the same whole-checker run used for the pelvis-anchor change.
- **T9 hardware (operator-owned, not this plan's to execute)**: waist-sweep capture confirming
  the chest topic follows the torso on *this* robot and firmware; chest-topic rate/jitter/latency
  in the target mode; then a guarded run comparing FK-anchored vs chest-anchored behavior.

Build/package/deploy follows the existing lane unchanged (cross-aarch64 build → package →
`deploy_controller.sh`), and any new policy is installed with the same
`--include-policy` / SHA256SUMS refresh used for the 12 policies already on
`agi@172.21.204.132`.

---

## 7. Risks and pitfalls

1. **Topic-name trap.** `torso` = pelvis, `chest` = torso. Both claim `frame_id: base_link`.
   Every mapping must be by resolved body/site, never by topic name or `frame_id`.
2. **Do not hard-code the −2.24° / 2.4° offset.** The report says it drifts and is not an
   extrinsic calibration.
3. **Real vs sim semantics differ**, and may differ across firmware versions. Verify per lane.
4. **Requirement-scoped subscriptions.** An unused chest topic must never latch a safety fault;
   a required one must never be silently substituted.
5. **Never feed the torso gyro to a policy that was not trained for it.** It includes the waist
   joint rates; the observation distribution changes.
6. **Torso-IMU anchoring is not more accurate than FK** against the training target (2.4° median
   disagreement vs an analytically exact FK). Record it; keep it reversible per policy.
7. **`projected_gravity` is a root/pelvis term** where it exists. Moving it without retraining
   changes what the policy sees.
8. **`base_ang_vel` is delayed in training** (`obs_delay` DR) — the deploy path must not add or
   remove latency relative to the FK/pelvis variants without saying so.
9. **Do not disturb the concurrent mjlab edits**; coordinate before touching
   `env_cfgs.py` / `exporter_utils.py` / `__init__.py`.
10. **Preserve existing behavior**: pelvis-anchor and FK torso-anchor policies must be
    byte-identical in observation output (guard with the T2/T4 regressions).

---

## 8. Work order

| Phase | Content | State |
|---|---|---|
| ~~0~~ | ~~Answer §3~~ | **resolved 2026-09-24** |
| ~~1~~ | ~~§5 simulator gate~~ | **deferred**: implemented on the assumption sim chest = torso |
| 2 | Contract + resolver + T2/T3 | done |
| 3 | Runtime subscription, observation, safety scoping, trace + T5/T7 | done (T7 covered by the loader negatives + the fail-closed reads) |
| 4 | Loader/JSON/docs + T6, T8 | done |
| 5 | Parity fixtures + T4 (real torso-IMU export) | **deferred** (needs a torso-IMU checkpoint) |
| 6 | Build, package, deploy, install policies; T9 hand-off | package/deploy + T9 outstanding |

## 10. Implementation record (deploy side)

Done, and green under `build_controller.sh sim --test` plus the full offline suite
(`/tmp/x2-torso-imu/val/x86.sh`): three ctest binaries, the ORT-backed loader contract fixtures,
independent numeric parity, the JSON contract, the JSON round-trip and the tooling mocks.

| File | Change |
|---|---|
| `anchor_contract.h/.cc` | `ImuSource` (`PELVIS`/`TORSO`); `AnchorContract::imu_source`; `ResolveImuSource` (vector + raw-metadata overloads); `ApplyImuSource` (enforces the supported (anchor, IMU) pairs); `RejectTorsoImuGravity`; contract-driven `ComputeMeasuredAnchorOrientation` (legacy 4-arg overload kept as a wrapper) |
| `policy_adapter.h/.cc` | `PolicyMetadata::observation_terms_sensor_{name,site,body}`, parsed with an all-three-or-none rule and a per-term count check; a CSV splitter that preserves empty entries (a trailing delimiter is a real empty entry) |
| `tracking_adapter.h/.cc` | `Validate` resolves the IMU source from the export, applies it to the contract, rejects torso-IMU + `projected_gravity`; `imu_source()` / `orientation_source()` accessors |
| `hardware_runtime.h/.cc` | second subscription `/aima/hal/imu/chest/state`; `SensorBoard` chest slot; `ChestImuCallback`; contract-driven `ReadTrackingAnchorOrientationLocked` (fail-closed per source, no fallback); `ctx.ang_vel` from the resolved source; `requires_torso_imu_` gates the watchdog so an unused chest topic cannot latch |
| `policy_loader.h/.cc` | `base_ang_vel_source`; the same rejection in `ValidateTracking` so `--check-config` agrees with the adapter; `frame_conventions.base_ang_vel` in the JSON |
| `inference_trace.h/.cc` | `selected_imu_source`, `has_measured_pelvis_imu`, `has_measured_torso_imu`, `measured_torso_quat_*`; `gyro_*` documented as the resolved source |
| tests | `hardware_logic_tests.cc`: resolver + measured-anchor + adapter-rejection blocks. `inference_trace_tests.cc`: torso-IMU present/absent records. `generate_policy_loader_fixtures.py` + `loader_contract_tests.cc` + `loader_json_contract.sh`: `torso_imu164` / `pelvis_imu164` positives and truncated / mismatched / partial / unknown-site / torso-IMU-with-pelvis-anchor / torso-IMU-with-gravity negatives |
| docs | README §7, SETUP §5c + conventions, REAL_ROBOT_DEPLOYMENT §4.1/§5.2 |

### 10.1 Deferred (not done)

1. **Numeric-parity cases for a real torso-IMU export** (T4). The harness still covers the legacy
   contracts only; it needs a torso-IMU ONNX, which does not exist until the concurrent mjlab task
   is trained and exported.
2. **The simulator lane.** The earlier "assume the sim chest topic is the torso" assumption is
   dead (§5): the vendor model defines no `imu_1` sensors. The lane will **synthesize** the torso
   signal from the pelvis IMU + waist encoders (`SIM_TORSO_IMU.md`) — not implemented yet. The
   vendor-model fix (add the `body-*-imu_1` sensors to a variant) is deferred, and whether the app
   honours added sensors remains untested.
3. **aarch64 package + deploy.**
4. **Hardware verification** of the waist-sweep / rate / latency behaviour (§6 T9).

## 11. Non-goals

- No CLI flag, filename heuristic, per-policy YAML anchor/IMU override, or C++ per-policy branch.
- No behavior change for any currently shipped policy.
- No retraining inside this plan (the mjlab `imu_source` work is separate and already in
  progress) unless §3(b) is answered "move projected gravity to the torso", which requires a new
  ablation + a trained checkpoint.
- No changes to the standing/velocity path or to the standing→tracking switch gate's semantics.
