# The torso IMU in the simulator lane

Status: **decided 2026-09-25 — synthesize the torso IMU from the pelvis IMU + waist encoders.
Implementation not started ("leave it for now").** The vendor-model fix is deferred, not rejected.

> **Update 2026-10-14 +08 — the deferred vendor-model fix (option A) is now implemented and
> verified for the simulator.** `make_chest_imu_variant.sh` adds the five declared `body-*-imu_1`
> sensors to a copy of the robot configuration, on the existing `imu_1` site of `torso_link`, and
> the app then publishes a real torso IMU: `|a|` 9.8106 m/s², 0 of 9456 messages with
> `a == w`, and the chest-minus-mount gyro equal to the waist pitch joint rate with correlation
> and ratio **1.000**. Verified in variant `x2_suspended_chest_imu`; the variant must be derived
> from the robot the lane runs (§2.6). See
> [orchestration/2026-10-14/CHEST-IMU-SIM-VARIANT-20261014.md](orchestration/2026-10-14/CHEST-IMU-SIM-VARIANT-20261014.md),
> which supersedes §2.5 (the fallback hypothesis is now confirmed as a failed name lookup, since
> defining the declared names fixes it), §4 option A (no longer deferred or untested), §4 option B
> (no longer needed for the chest IMU) and §8.1/§8.2. Everything else here stands as measurement
> history.

This document records what is *verified* about the simulator's IMU topics, why the vendor
simulator cannot supply a torso IMU today, and which synthetic signal we will use instead and
what that signal can and cannot prove. It supersedes the earlier assumption recorded in
`docs/plan/PLAN-torso-imu.md` §3(e)/§5 ("implement assuming the simulator's chest topic carries the torso
orientation"), which is now known to be **false**.

---

## 1. The problem

Two features read the robot's IMU, and both are moving from the pelvis mount to the torso mount:

| Feature | Anchor | IMU needed | Where it stands |
|---|---|---|---|
| Tracking, torso-IMU mode | `torso_link` | torso orientation **and** torso gyro | implemented (`docs/plan/PLAN-torso-imu.md`, commit `c79e2c8`) |
| Velocity ablation, 4 variants | n/a (no anchor concept) | torso gyro **and** torso `projected_gravity` | mjlab side done; controller side not started |

Both need `/aima/hal/imu/chest/state` to carry the **upper torso** measurement, in simulation and
on hardware. On hardware that topic does carry the torso (measured, §9). In the simulator it
does not, and cannot, with the model the vendor ships.

---

## 2. Verified: the vendor simulator has no torso IMU

### 2.1 The model defines IMU sensors on the pelvis only

`configuration/robot/lx2501_3_t2d5/model_info/x2.xml` (`<sensor>` block):

```xml
<!-- <gyro name="imu0-gyro" site="imu_0" cutoff="7.85"/>
<accelerometer name="imu0-acc" site="imu_0" cutoff="157"/>
<framequat name="imu0-quat" objtype="site" objname="imu_0"/>

<gyro name="imu1-gyro" site="imu_1" cutoff="7.85"/>
<accelerometer name="imu1-acc" site="imu_1" cutoff="157"/>
<framequat name="imu1-quat" objtype="site" objname="imu_1"/> -->      <!-- ← commented out -->

<framequat name="body-orientation" objtype="site" objname="imu_0" noise="0"/>
<gyro name="body-angular-velocity" site="imu_0" noise="0.001"/>
<framepos name="body-linear-pos" objtype="site" objname="imu_0"/>
<velocimeter name="body-linear-vel" site="imu_0"/>
<accelerometer name="body-linear-acceleration" site="imu_0" noise="0.001"/>
```

Every IMU sensor is on site `imu_0`. **`imu_1` exists only as a site** on `torso_link`
(`pos="-0.0248787 0.00198528 0.105938"`, no site `quat`, so frame-aligned with its parent, the same
convention as `imu_0`), plus a visual mesh (`imu_in_torso_link.STL`).

### 2.2 The vendor's own config already declares the sensor set the model lacks

`model_info/default.yaml`:

```yaml
sensor_frame_type: ["imu", "imu_1", "odom"]
sensor_name: [
  ["body-orientation", "body-angular-velocity", "body-linear-pos",
   "body-linear-vel", "body-linear-acceleration"],                                    # imu
  ["body-orientation-imu_1", "body-angular-velocity-imu_1", "body-linear-pos-imu_1",
   "body-linear-vel-imu_1", "body-linear-acceleration-imu_1"],                        # imu_1
  ["pelvis"],                                                                         # odom
]
```

None of the five `-imu_1` names exist in the model. The publisher
(`simulator/default.yaml`) is nonetheless configured for both topics at 500 Hz:

```yaml
- name: imu_state_ros         topic: /aima/hal/imu/torso/state   frequency: 500
- name: imu_chest_state_ros   topic: /aima/hal/imu/chest/state   frequency: 500
```

So the app was *designed* to publish a torso IMU; the model simply never defines its sensors.

### 2.3 Both simulator builds resolve sensors by name

Neither `bin/aima-sim-app` nor `lib/libaima-sim-module-mujoco.so` hardcodes any sensor name. Both
reference `sensor_frame_type`, `sensor_name` and `imu_1`, and both import `mj_name2id` — i.e. they
look the names from the YAML up in the compiled model.

### 2.4 The trap: uncommenting the vendor's block is **not** the fix

The commented-out block names its sensors `imu1-gyro` / `imu1-acc` / `imu1-quat`. The publisher
looks for `body-angular-velocity-imu_1` / `body-orientation-imu_1` / … — the `-imu_1` suffix on the
*same base names as the pelvis group*. Uncommenting the block adds five sensors under names nobody
asks for. Any future fix must use the names in §2.2.

### 2.5 It explains the existing measurement

`SETUP.md` §5 and a 2026-09-13 vendor-sim reading both concluded that the chest topic reports the
**pelvis** mount orientation. That is consistent with a name lookup that fails and falls back to
the `imu` group — which is the most likely explanation, though **not proven** (§8).

### 2.6 Our own `x2_suspended` variant has the same gap

It is a copy of `x2.xml`: the same commented block (line 340), the same bare `imu_1` site
(line 187), and its `default.yaml` declares the same five missing `-imu_1` names. Any patch must be
applied to whichever variant the lane runs.

---

## 3. The second vendor download is not a fix

`~/Downloads/sim_mujoco-x86-v1.0.0-20260522/` was checked on 2026-09-25. It is **the same release,
repackaged**:

- the robot configuration is **byte-identical** — `model_info/x2.xml` (md5 `4c0f0d83…`),
  `model_info/scene.xml`, `model_info/default.yaml` and `simulator/default.yaml` all match our
  copy exactly; the same comment block is still there;
- **not** an architecture change: our existing `aimdk-aarch64-artifacts` bundle's
  `x2_rl_deploy_mujoco` is already **x86-64**, despite its name;
- same MuJoCo (3.3.7 / 3.3.8) in both;
- the large binary size differences are a **linking** difference — ours statically links yaml-cpp,
  this one links `libyaml-cpp.so.0.7` dynamically (3,043 of the extra strings in ours are yaml-cpp
  error messages). It also ships dereferenced copies where ours has symlinks;
- it is **less** self-contained: `libyaml-cpp.so.0.7` is neither in the bundle nor on this host
  (Ubuntu 24.04 has 0.8). It would only resolve inside the `x2-humble:latest` container
  (Ubuntu 22.04 + `libyaml-cpp-dev`);
- its `start_sim.sh` sets `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`; ours and `sim.sh:102` use
  `rmw_cyclonedds_cpp`.

Useful only as corroboration: it confirms that the sensor-name lookup is YAML-driven and that the
`imu_1` sensor set is a vendor config expectation, not a model feature.

---

## 4. Options considered

| # | Option | Verdict |
|---|---|---|
| A | **Patch the model** — add the five `body-*-imu_1` sensors to a copy/variant, leaving `lx2501_3_t2d5` vendor-clean | **Deferred.** The honest fix, and it would tell us what the vendor app really does with added sensors. Untested. |
| B | **Synthesize the torso IMU** from the pelvis IMU + waist encoders, published on the chest topic | **Chosen.** Independent of unknown app internals, outside the vendor bundle, and intentionally *not* a performance model (§6). |
| C | Inject the sensors at runtime via `LD_PRELOAD` (the `shim/libbandhook.so` mechanism) | **Rejected — impossible.** Sensor count and layout are baked into `mjModel` at compile time; you cannot add a sensor at runtime. `libbandhook.so` is the wrong tool here. |
| D | Have the *controller* keep using FK in the sim lane and only use the chest topic on hardware | **Rejected.** It hides the wiring: the sim lane would never exercise the subscription, the source resolution, or the fail-closed path — which is exactly what we want the sim lane to exercise. |

Also rejected: uncommenting the vendor block (§2.4), and using the newer x86 download (§3).

---

## 5. Decision: synthesize the torso IMU (option B)

A small node in the **simulator lane only** subscribes to the pelvis IMU and the waist joint
states, and publishes `/aima/hal/imu/chest/state` carrying the torso measurement.

**Purpose, explicitly: to validate that the controller resolves the IMU source from the export
metadata and feeds the observation terms in the right shape, order and frame in simulation.
It is not a performance or accuracy model.** Performance is a real-robot question (§6, §9).

### 5.1 Contract

| Field | Value | Why |
|---|---|---|
| topic | `/aima/hal/imu/chest/state` | same as the real robot |
| rate | 500 Hz (match the sim's other IMU publisher) | timing-faithful |
| `frame_id` | `base_link` | mirrors the real topic, which reports `base_link` for both mounts |
| `orientation` | torso body→world quaternion | same convention as the pelvis topic |
| `angular_velocity` | torso-frame angular velocity | same convention as the pelvis topic |
| inputs | `/aima/hal/imu/torso/state` (500 Hz), `/aima/hal/joint/waist/state` (1000 Hz) | the sim publishes both; all three waist joints carry `jointpos` **and** `jointvel` sensors, so no numerical differentiation is needed |

### 5.2 The transform must be exact

Orientation (identical to `ComputeX2TorsoOrientation`, `src/x2_kinematics.cc`, and to the hardware
report's `R_pelvis·Rz(wyaw)·Ry(wpitch)·Rx(wroll)`):

```
q_torso = q_pelvis ⊗ qz(waist_yaw) ⊗ qy(waist_pitch) ⊗ qx(waist_roll)
```

Angular velocity — **this is the part that is easy to get wrong**, because rotating the pelvis gyro
alone does *not* produce the torso gyro:

```
ω_torso^T = R_T←P · ω_pelvis^P  +  J_yaw·ẏ + J_pitch·ṗ + J_roll·ṙ

R_T←P   = Rz(y) Ry(p) Rx(r)                      (y = waist_yaw, p = waist_pitch, r = waist_roll)
J_roll  = ( 1,       0,        0      )
J_pitch = ( 0,       cos r,   -sin r  )
J_yaw   = (-sin p,   cos p·sin r, cos p·cos r )
```

`ω_pelvis^P` is the pelvis-body-frame rate from the pelvis IMU topic, so it must be rotated into
the torso frame before the joint terms are added; `ẏ, ṗ, ṙ` are the measured waist joint
velocities, in the same sign convention as the joint definitions.

The three Jacobians were checked numerically against a finite-difference derivative of
`Rz(y)Ry(p)Rx(r)` over 200 random waist states (max error `7.1e-07`, i.e. finite-difference noise),
so a future implementer can copy them as-is rather than re-deriving them.

mjlab independently confirmed the physics this formula encodes: on a real trajectory the torso gyro
differs from the pelvis gyro by ~93% of the signal magnitude (cosine similarity 0.44), and it can
only be reproduced by adding the waist-joint terms — with the waist rates zeroed, the pelvis gyro
rotated into the torso frame matches exactly (to 1e-9).

### 5.3 Placement

A standalone node under `analysis/tools/` (alongside `hal_static_stream.py`, `hal_recorder.py`), launched by
the sim lane, **never on hardware**. It must be clearly marked as simulator-only, and the same
guard style used elsewhere (refuse to run unless the sim is detected) applies.

---

## 6. What this validates — and what it cannot

**Validates**

- that the controller subscribes to `/aima/hal/imu/chest/state` and resolves the IMU source from
  the export metadata rather than from a flag or the filename;
- that the torso gyro reaches `base_ang_vel` and the torso orientation reaches the anchor /
  `projected_gravity`, in the right shape, order and frame;
- that the requirement-scoped watchdog and the fail-closed paths behave (§7).

**Cannot validate — and this matters**

- **It is more accurate than reality.** In the sim the `imu_1` site is frame-aligned with
  `torso_link` and noise-free, so the synthesized signal is *exactly* the FK result. On hardware
  the chest IMU disagrees with FK by **2.4° median** (p95 3.70°, max 4.46°) with no fitted offset.
  A policy that behaves well in this lane therefore has *not* been shown to tolerate the real
  chest IMU. This is the accepted trade: shape/plumbing in sim, performance on hardware.
- It is a **synthesized** signal, so it does not test an independent sensor path, the real chest
  topic's rate/jitter/latency, or its gyro frame and signs beyond what we encode.
- It does not fix the **vendor model**; option A stays open (§4).
- It says nothing about the **firmware**: whether the real chest topic includes the waist rates was
  measured on `release-lx2501_3_t3d5-soc1-v1.1.4` and must be re-checked per firmware.

**A trap to avoid while reading results:** because the synthesized signal equals FK in the sim,
a *numerical* comparison cannot distinguish "the controller read the chest topic" from "the
controller silently fell back to FK". Presence and correctness must be established by evidence,
not by numbers (§7).

---

## 7. Proving the controller really consumes it

The synthesized signal makes the fail-closed design testable, and that is the strongest evidence:

1. **Positive** — with the node running, the load path resolves the source to the torso IMU;
   `--check-config` reports the resolved `base_ang_vel` / gravity source; the inference trace shows
   the resolved source and a live chest-IMU stamp; the policy runs.
2. **Negative (the decisive one)** — **stop the node** while the policy is active. The controller
   must latch a fault, not silently keep commanding from the pelvis or the FK path. A controller
   that keeps running here is reading something else, and no amount of green numbers would show it.
3. **Perturbation** — inject a small known offset into the synthesized orientation for one run and
   confirm the observation changes correspondingly (proves the data path is live and not shadowed
   by a cached value).

A stale-topic variant of (2) (freeze the publisher instead of stopping it) checks the watchdog's
age threshold rather than the presence check.

---

## 8. Deferred / open

1. **Option A (patch the model)** — deferred, not rejected. It is the only route that would make
   the vendor simulator genuinely correct, and it would reveal how the app treats added sensors.
2. **Unknown app behaviour** — we still do not know *why* the chest topic reports the pelvis
   orientation (failed lookup + fallback is the leading hypothesis, unproven). If A is ever tried,
   this is what the test answers.
3. **Ask the vendor** — the model omission is theirs; a build that defines the `-imu_1` sensors
   would supersede option A entirely.
4. **Real-robot chest-IMU checks** — a waist sweep on hardware (does the chest topic follow the
   torso, does its gyro include the waist rates in the right axes) and the 2.4° residual.
   Operator-owned; see `REAL_ROBOT_DEPLOYMENT.md` §5.2 and `docs/plan/PLAN-torso-imu.md` §6.
5. **Controller-side work for the velocity ablation** is separate and not covered here (see the
   four variants in mjlab and the open named-velocity-policy gap).

---

## 9. References

- `configuration/robot/lx2501_3_t2d5/model_info/{x2.xml,default.yaml}`,
  `simulator/default.yaml` — the vendor sim (§2). MD5 of `x2.xml`: `4c0f0d8316e6012eaa0fba9aed054c7c`.
- `mjlab/src/mjlab/asset_zoo/robots/agibot_x2/xmls/x2_ultra.xml` — the *training* model, which does
  define `imu_1` on `torso_link`; the deploy simulator is the one that does not.
- `x2_docker/src/x2_kinematics.cc` → `ComputeX2TorsoOrientation` — the FK convention in §5.2.
- `SETUP.md` §5, §5c — sim model notes and the earlier chest-topic observation.
- `REAL_ROBOT_DEPLOYMENT.md` §4.1, §5.2 — the hardware identification of both mounts.
- `mjlab/logs/diagnostics/x2_real_imu_20260917/REPORT.md` — the hardware IMU report: the chest
  topic follows the torso (+0.015° under a +99.25° waist sweep vs −100.31° for the pelvis topic),
  chest-vs-FK 2.40° median, gyro body-frame consistent (yaw-axis corr 0.999907).
- `docs/plan/PLAN-torso-imu.md` §§3(e), 5 — superseded by this document.
- `shim/README.md` — the `LD_PRELOAD` mechanism rejected as route C.
