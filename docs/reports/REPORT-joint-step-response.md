# X2 right-arm joint step response, and its second-order identification

Status: **measured on the robot. Corrected twice on 2026-11-09: once after an offline audit of this
report's own fit, and once when the training session pointed out that the simulator column used the
bare robot's inertia while the measurement was racket-held. The earlier "3–6× faster than the
simulator", "J 20–100× smaller" and "the wrist is narrower in band and slower to rise" statements are
withdrawn.**

Report date: 2026-11-09. Run: `20261109T033956Z` = 03:39:56 UTC = **11:39:56 (+08)**.
Companion document: `AUDIT-joint-step-model-20261109.md` — the independent audit, its own method and
its own scores. The two are kept separate on purpose and their numbers are not merged: this report is
the current analysis, the audit is the evidence that produced the correction.

## 0. Correction record

Three defects were found in the analysis behind the first version of this report. All three are
fixed in `tools/joint_step_fit.py`; the first was found by a peer audit, the second and third by
re-deriving the numbers after that audit.

1. **The RK4 integrator was wrong.** The velocity stages `k3q` and `k4q` advanced from `q` instead
   of from `q'`, so the integrator was inconsistent. A critically damped unit step came out
   0.341 at t = 0.1 s against the closed-form 0.594, and a joint already at its equilibrium drifted
   away from it. Every fitted `omega_n`, every `zeta` and every simulator number in the first
   version came from that integrator. Fixed, and now pinned by `tools/tests/test_joint_step_fit.py`
   against the closed form, against the overshoot formula `exp(-pi zeta / sqrt(1 - zeta^2))`,
   against equilibrium invariance, and against a stiff guess.
2. **The least-squares fit sat in a degenerate valley.** Fitting `(omega_n, zeta)` by minimising a
   whole-window residual let `omega_n` run to its bound while `zeta` rose to compensate: 45 Hz with
   `zeta` 9.7 fitted about as well as 2.4 Hz with `zeta` 0.7. The fit has been replaced by a
   shape-only estimator that aligns every step on its own 50 % crossing and reports the residual
   ridge, so a degenerate direction shows up as a wide ridge instead of hiding in one number.
3. **`t63` was not comparable with the simulator's.** It was measured from the 50 % crossing, not
   from the command edge, and was then compared with a command-relative `t63` from the simulator.
   The identification now uses only offset-free differences (10–90 % rise, overshoot), and the
   tables below say `t50->t63` where that is what is meant.

4. **The simulator column used the bare robot's inertia, but the measurement was racket-held.** The
   joints were stepped at the carry pose with the tennis racket attached. The scene's mass-matrix
   diagonal at the right shoulder pitch is 0.2357 kg m2 with the racket against 0.1851 bare, so every
   simulator row in §4 understated the inertia the robot actually carried. Recomputed below. This
   *worsens* the shoulder rows (zeta 0.44 instead of 0.50, 21.5-21.7 % predicted overshoot instead of
   16.7-18.6 %) and *reverses* the wrist rows: at 0.0440 and 0.0396 kg m2 the simulator's wrist is
   zeta 1.07-1.12 at 3.4-3.6 Hz, giving a 1.95-2.00 Hz bandwidth and a 173-177 ms rise, which **agrees**
   with the measured 1.89-1.94 Hz and 171-190 ms. The "wrist is narrower in band and slower to rise"
   claim is withdrawn. Found by the training session, which had the built scene; provenance
   `mjlab` commit `428124ed1`, `src/mjlab/asset_zoo/robots/agibot_x2/right_arm_measured.py`.

Two timing facts also had to be corrected: the state and command logs share one clock exactly (both
are `node.get_clock()`), so the offset is a single constant and the per-step onset scatter is real,
not clock noise. See `DATA-joint-step-20261109.md` §2.

## 1. What was run

`tools/joint_step_test.py` on `agi@172.21.204.234`, vendor system state `Develop_MC` / `IN_READY`,
controller stopped.

| item | value |
| --- | --- |
| joints | all seven right-arm joints, 8 amplitudes each |
| amplitudes | 0.5, 1, 3, 10 deg, both signs, 3 s hold each way |
| gains | vendor RL: shoulder and elbow `kp 50 / kd 3`, wrist `kp 20 / kd 2` |
| carry pose | from `x2_tennis_hardware.yaml` (`joint_default.pose`) |
| samples | 271 721 state rows, 517.1 s; arm group ~135 Hz; position quantisation 4e-4…1e-3 rad |
| effort | published and non-zero (max 12.2 Nm on `right_shoulder_pitch_joint`); not used |
| run end | `signal` (operator stopped it), all seven blocks complete |

Analysis: `python3 tools/joint_step_fit.py ~/data/robot234_step --sim`. Figures:
`steps/steps_<joint>.png` (one panel per step) and `x2_right_arm_step_fit.png` in the same directory.

## 2. Measured response, per joint

Median over the transitions of 3 deg and larger. `t50->t63` and `rise` are differences inside one
transition, so they carry no clock offset.

| joint | kp | kd | t50->t63 ms | rise (10–90 %) ms | peak speed at 10 deg | overshoot | static sag | static torque |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| right_shoulder_pitch | 50 | 3.0 | 20 | 140 | 1.44 rad/s | 0.9 % | 6.19 deg | −5.55 Nm |
| right_shoulder_roll | 50 | 3.0 | 20 | 140 | 1.44 rad/s | 0.8 % | 3.51 deg | −3.06 Nm |
| right_shoulder_yaw | 50 | 3.0 | 20 | 150 | — | 0.0 % | 1.12 deg | −0.93 Nm |
| right_elbow | 50 | 3.0 | 20 | 135 | — | 0.0 % | 2.92 deg | −2.58 Nm |
| right_wrist_yaw | 20 | 2.0 | 20 | 190 | — | 0.0 % | 1.89 deg | −0.79 Nm |
| right_wrist_pitch | 20 | 2.0 | 20 | 171 | 1.91 rad/s | 1.8 % | −0.23 deg | +0.07 Nm |
| right_wrist_roll | 20 | 2.0 | 35 | 235 | 1.78 rad/s | −0.3 % | 0.87 deg | −0.33 Nm |

`t50->t63` is 20 ms for six joints: with a 10 ms sample interval and 4e-4…1e-3 rad resolution it is
at the resolution limit, so treat it as "reaches 63 % almost at once" and use the rise time.

Travel ratio, `measured travel / commanded step`:

| joint | 10 deg | 3 deg | 1 deg | 0.5 deg |
| --- | --- | --- | --- | --- |
| shoulder_pitch | 0.92–1.01 | 0.87–1.08 | 0.20–1.01 | 0.02–0.05 |
| shoulder_roll | 0.91–0.96 | 0.89–0.93 | 0.68–0.91 | 0.00–0.02 |
| shoulder_yaw | 1.02–1.04 | 0.96–1.00 | 0.52–0.97 | 0.02–0.29 |
| elbow | 0.92–1.00 | — | 0.33–0.89 | 0.04–0.08 |
| wrist_yaw | — | 0.81–0.95 | 0.42–0.84 | 0.00–0.24 |
| wrist_pitch | — | 0.62–0.81 | 0.32–0.84 | 0.07–0.31 |
| wrist_roll | — | 0.88–0.97 | 0.23–0.84 | 0.03–0.14 |

Steps of 3 deg and more are tracked to a few percent. Steps of 1 deg and less are partly absorbed:
that is stiction, of order `kp × 0.5 deg` ≈ 0.3–0.4 Nm for the shoulder group.

## 3. Identified second-order servo

Model: `q'' = omega_n^2 (u - q) - 2 zeta omega_n q' - c`, `c` fixed by the measured plateau. Each
step is aligned on its own measured 50 % crossing, all steps of a block are fitted at once, and the
residual is normalised per step so the small amplitudes cannot dominate.

| joint | omega_n | zeta | J/alpha kg m2 | kd_eff N m s/rad | shape RMS | ridge, zeta | ridge, omega_n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| right_shoulder_pitch | 2.34 Hz | 0.70 | 0.230 | 4.77 | 2.1 % | 0.70–0.70 | 2.34–2.34 |
| right_shoulder_roll | 2.52 Hz | 0.70 | 0.200 | 4.44 | 2.7 % | 0.70–0.81 | 2.52–2.84 |
| right_shoulder_yaw | 3.21 Hz | 0.93 | 0.123 | 4.60 | 2.1 % | 0.81–1.07 | 2.72–3.82 |
| right_elbow | 3.47 Hz | 0.93 | 0.105 | 4.26 | 2.4 % | 0.81–0.93 | 2.99–3.47 |
| right_wrist_yaw | 2.65 Hz | 0.93 | 0.072 | 2.23 | 2.9 % | 0.81–1.07 | 2.23–3.14 |
| right_wrist_pitch | 2.72 Hz | 0.93 | 0.069 | 2.18 | 4.3 % | 0.81–1.07 | 2.34–3.14 |
| right_wrist_roll | 21.2 Hz | 7.53 | 0.001 | 2.26 | 2.6 % | 1.23–11.4 | 2.99–32.1 |

`J/alpha` is the effective joint inertia; `alpha` is a possible gain scale inside the firmware, and
the two are only observable as `alpha/J`. The same servo was independently fitted by a peer with a
separate implementation and its own alignment: `omega_n` 2.44 / 2.75 / 3.39 / 4.22 / 2.68 / 2.88 /
14.25 Hz and `zeta` 0.72 / 0.76 / 0.96 / 1.07 / 0.94 / 0.96 / 5.0 for the same seven joints. The two
agree within about 10–20 % on `omega_n` and on the damping, which is the main reason to trust these
numbers now.

`right_wrist_roll` is not identified: its ridge spans 3–32 Hz. Its steps are the slowest and the
smallest amplitude band relative to its own noise.

### 3a. The response is amplitude dependent

The overshoot is not one number per joint. Measured, per step:

| joint | 3 deg steps | 10 deg steps | pooled (>=3 deg) |
| --- | --- | --- | --- |
| shoulder_pitch | 0.9 % | 4.3 / 7.0 / 5.5 / 7.4 % | 3.4 % |
| shoulder_roll | 0.8 % | 1.1 / 4.1 / 4.0 / 6.3 % | 1.2 % |
| shoulder_yaw | 0.0 % | 0.1 / 0.3 / 0.1 / 0.4 % | 0.1 % |
| elbow | −0.4 % | 0.0 / 0.0 / 0.0 / 0.0 % | 0.0 % |
| wrist_yaw | 0.0 % | −0.1 / 0.0 / 0.0 / 0.0 % | 0.0 % |
| wrist_pitch | 1.8 % | −0.5 / −0.7 / −0.9 / 0.0 % | 0.0 % |
| wrist_roll | −1.0 % | 0.0 / −1.0 / −0.5 / −0.6 % | −0.7 % |

A linear second-order response has the same overshoot fraction at every amplitude, so this table
cannot be produced by any `(omega_n, zeta)` pair: on `shoulder_pitch` and `shoulder_roll` the damped
behaviour at 3 deg and the ringing at 10 deg are not the same system. Friction is the natural
candidate and the direction is right — a dead band suppresses overshoot more at small amplitudes —
but no friction model is fitted here.

An earlier version of this report compared a **pooled** 0.9 % — which is the 3 deg median — with a
model's 4.5 % and inferred a third pole. That comparison mixed amplitudes and the inference is
withdrawn. Like amplitude against like, `shoulder_pitch` predicts 4.5 % at 10 deg and the four 10 deg
steps measure 4.3, 5.5, 7.0 and 7.4 %: the prediction sits inside the measured range, so the
discrepancy has **no consistent sign** from step to step. That scatter is itself the finding — one
linear model cannot produce it — and it is not evidence for more or for less damping.

## 4. Comparison with the training simulator

Same servo form and the commanded gains (50/3 shoulder and elbow, 20/2 wrist), with `J` taken from
the mjlab X2 mass matrix at the carry pose. Two corrections matter here and both are applied:

- `mj_fullM` **already contains armature**. Adding `dof_armature` a second time inflated every
  joint: 0.208 -> 0.238 kg m2 at the shoulder, 0.035 -> 0.065 at the wrist.
- The armature that counts is the per-group value in `X2_ACTUATOR_GROUPS` (reflected rotor inertia,
  4.951e-3 kg m2 on the PFP-59 arm joints, 8.09e-4 on the PFP-41 wrist), because mjlab passes
  `cfg.armature` into the actuator when it builds a scene. The asset XML carries a 0.03 kg m2
  placeholder on every joint. The table below uses the group value; the XML variant is in
  `fit.json` (`inertia_xml_kg_m2`).

The rows below use the **racket-held** mass-matrix diagonal of the tennis scene at the carry pose,
because that is what was stepped (correction 4 in §0). `J` is `mj_fullM`'s diagonal for that joint and
includes the group armature; the diagonal is read from a built scene, not assembled from the XML.

| joint | sim J kg m2 | sim omega_n | sim zeta | sim **bandwidth** | sim rise ms | sim overshoot |
| --- | --- | --- | --- | --- | --- | --- |
| right_shoulder_pitch | 0.2357 | 2.32 Hz | 0.44 | 3.10 Hz | 104.6 | 21.7 % |
| right_shoulder_roll | 0.2333 | 2.33 Hz | 0.44 | 3.12 Hz | 104.3 | 21.5 % |
| right_shoulder_yaw | 0.0870 | 3.82 Hz | 0.72 | 3.75 Hz | 91.2 | 3.9 % |
| right_elbow | 0.0630 | 4.48 Hz | 0.85 | 3.64 Hz | 93.9 | 0.7 % |
| right_wrist_yaw | 0.0440 | 3.39 Hz | 1.07 | 2.00 Hz | 173.0 | 0.0 % |
| right_wrist_pitch | 0.0396 | 3.58 Hz | 1.12 | 1.95 Hz | 177.2 | 0.0 % |
| right_wrist_roll | 0.0052 | 9.87 Hz | 3.10 | 1.63 Hz | 213.9 | 0.0 % |

The diagonals are the training session's, from the compiled tennis scene at the carry pose, racket
welded on. The racket is nearly all shoulder: the elbow's diagonal is 0.0630 against 0.0628 bare,
because the racket lies close to that axis, and `wrist_roll` is 0.0052 against 0.0440 at `wrist_yaw`
because the racket lies along the roll axis. Those two rows are therefore **not comparable with each
other**, and `wrist_roll` also has nothing identified on the measured side.

One row of the old table was wrong in a second way: **`wrist_yaw` is not a PFP-41 joint in mjlab.**
It has its own actuator group on the PFP-59 armature, so its diagonal is bulkier than the wrist_pitch
one (0.0440 against 0.0396), not the other way round.

**`omega_n` is not bandwidth.** For `G = wn^2 / (s^2 + 2 zeta wn s + wn^2)` the −3 dB bandwidth is
`wn sqrt(q + sqrt(q^2 + 1))` with `q = 1 - 2 zeta^2`. When `zeta > 1` the natural frequency rises
while the dominant pole moves down, so a large `wn` can coexist with a slow response. The wrist rows
are exactly that case: `wn` 9.2–9.6 Hz with `zeta` ≈ 3 gives a **1.64 Hz** bandwidth and a 97 ms
dominant pole, i.e. a *slower* rise (213 ms) than the measured 171–190 ms.

Comparing like with like:

| joint | measured BW | sim BW | measured rise | sim rise | measured zeta | sim zeta |
| --- | --- | --- | --- | --- | --- | --- |
| shoulder_pitch | 2.36 Hz | 3.10 Hz | 140 ms | 104.6 ms | 0.70 | 0.44 |
| shoulder_roll | 2.53 Hz | 3.12 Hz | 140 ms | 104.3 ms | 0.70 | 0.44 |
| shoulder_yaw | 2.30 Hz | 3.75 Hz | 150 ms | 91.2 ms | 0.93 | 0.72 |
| elbow | 2.48 Hz | 3.64 Hz | 135 ms | 93.9 ms | 0.93 | 0.85 |
| wrist_yaw | 1.89 Hz | 2.00 Hz | 190 ms | 173 ms | 0.93 | 1.07 |
| wrist_pitch | 1.94 Hz | 1.95 Hz | 171 ms | 177 ms | 0.93 | 1.12 |
| wrist_roll | 1.41 Hz | 1.63 Hz | 235 ms | 213.9 ms | not identified | 3.10 |

So the shoulder group: the simulator's **frequency now agrees** and only the damping is wrong. Its
bandwidth is 1.3× the measured one because zeta 0.44 against 0.70 widens the band, and it predicts
21.5-21.7 % overshoot where the robot shows 0.8-0.9 %. The wrist group **agrees**: 2.00 and 1.95 Hz
against 1.89 and 1.94 Hz, 173 and 177 ms against 190 and 171 ms, zeta 1.07-1.12 against 0.93.

With the racket held, the fitted `J/alpha` at the shoulder pitch (0.2304) lands within 2.3 % of the
scene's 0.2357, which is consistent with the commanded gains being applied at nominal scale on that
axis. The ridge is wide, though: the residual doubles across `omega_n` 2.13-2.72 Hz, so this is
consistency, not a determination of `alpha`.

### 4b. The one quantity that does not depend on `J` or `alpha`

For `q'' = a (u - q) - b q'` both `omega_n` and `zeta` scale as `sqrt(alpha)`, so the ratio
**`zeta / omega_n = kd / (2 kp)`** is free of inertia *and* of any gain scale. It is therefore the
clean test of whether the model's damping ratio to stiffness ratio is right, and it can be applied to
every joint without knowing `J`.

| joint | nominal kd / kp | measured kd / kp | ratio | kd that matches the measured ratio |
| --- | --- | --- | --- | --- |
| right_shoulder_pitch | 0.0600 | 0.0953 | **1.59** | 4.77 |
| right_shoulder_roll | 0.0600 | 0.0888 | **1.48** | 4.44 |
| right_shoulder_yaw | 0.0600 | 0.0919 | **1.53** | 4.60 |
| right_elbow | 0.0600 | 0.0852 | **1.42** | 4.26 |
| right_wrist_yaw | 0.1000 | 0.1115 | 1.11 | 2.23 |
| right_wrist_pitch | 0.1000 | 0.1083 | 1.08 | 2.17 |

The robot's effective damping is **1.42-1.59× the nominal on the four proximal joints and only
1.08-1.11× at the two wrist axes**. Because `kp` is separately corroborated by the static sag
(`tau_sag / q_sag` = 51.3 / 50.0 / 47.8 / 50.8 N·m/rad against 50 commanded), the departure is on the
damping axis. Three readings fit: the firmware applies a `kd` larger than the one commanded, the
proximal joints carry real viscous damping the model lacks (harness, gearbox), or the vendor's own
`kd` table differs from the one this test commanded. A gain sweep separates them; the data cannot.

Two consequences. First, the shoulder `kd` that reproduces the measured response is 4.44-4.77 on this
route and 4.78-4.81 on the training session's `2 zeta sqrt(kp J)` route; the two agree within 8 %,
which is the remaining `omega_n` gap of the roll axis and not a disagreement about damping. Second,
**the raised `kd` belongs to the simulator, not to the robot.** The measurement already *is* the robot
at nominal `kd` 3.0; commanding 4.78 to the robot would raise its damping ratio by about the same
factor again, to roughly 1.0-1.1.

The former "3-6× faster everywhere" and "the wrist is 3.5× faster" both compared `omega_n` and are
withdrawn. `J/alpha` divided by the simulator's bare-robot `J` (1.26 / 0.99 / 2.40 / 1.68 / 12.0 /
12.6) is a ratio between model parameters under the assumption that the commanded gains apply with
their nominal scale. It is **not** a measured inertia discrepancy, and with the racket held the
remaining ratios are 1.02 and 0.86 on the shoulder axes, 1.6 at the wrist yaw and 1.7 at the wrist
pitch - roughly the "19-32 %" the training session reports as a frequency gap.

### 4c. Choosing `kd` for the simulator: the residual rule

Two prescriptions were on the table and they disagree. Both are the same damping-ratio match
evaluated at a different frequency: `kd = 2 kp zeta / omega`, where `omega` is the robot's in one and
the simulator's in the other. The value that actually reproduces the measured shape is neither assumed
but **measured**: hold the simulator's frequency (which `kd` cannot change) and choose `kd` that
minimises the same shape residual §3 uses, over all of that joint's 3 and 10 deg steps.

| joint | shipped kd | residual at shipped | `kd` at the optimum | residual there | zeta route | ratio route | residual saved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shoulder_pitch | 3.0 | 9.5 % | **4.74** | 2.1 % | 4.82 | 4.77 | 78 % |
| shoulder_roll | 3.0 | 10.1 % | **4.78** | 2.8 % | 4.80 | 4.44 | 72 % |
| shoulder_yaw | 3.0 | 6.2 % | **4.38** | 2.3 % | 3.87 | 4.60 | 64 % |
| elbow | 3.0 | 4.7 % | **3.90** | 2.9 % | 3.30 | 4.26 | 38 % |
| wrist_yaw | 2.0 | 3.3 % | 2.06 | 3.3 % | 1.74 | 2.23 | 1 % |
| wrist_pitch | 2.0 | 4.9 % | 1.96 | 4.9 % | 1.65 | 2.18 | 0 % |

Three results, none of which either prescription produced on its own:

1. **The shoulder values already chosen (4.81 / 4.78) are confirmed** - the optimum is 4.74 / 4.78 and
   the residual falls from 9.5 and 10.1 % to 2.1 and 2.8 %, the same floor the fitted model reaches.
2. **The shoulder yaw and the elbow want raising too**, to 4.38 and 3.90, removing 64 % and 38 % of their
   residual. On these two joints the optimum tracks the *ratio* route (4.60 / 4.26), not the zeta route,
   because the simulator's frequency is 19-29 % high there and the measured shape penalises the
   resulting time compression.
3. **The wrists want no change at all.** Their residual is already flat at the 3.3-4.9 % measurement
   floor, so 2.0 sits within 3 % of the optimum. The zeta route would have softened them by 15 % and the
   ratio route stiffened them by 10 %, both against the data. The training session's decision to leave
   the wrists alone was right, though for a better reason than the `(J, alpha)` argument it gave.

`kd` at the optimum implies `zeta` above 1 on the yaw, elbow and wrists (1.05, 1.10, and 1.07-1.12),
which is consistent with the measured overshoot there being 0-1.8 %. The optimum inherits the
simulator's frequency error; if the `(J, alpha)` axis is ever resolved, recompute rather than keep
these numbers.

**How much of the simulator side is now validated.** The diagonals in the table above no longer come
from the constants: the training session reads them from a built scene and reports them, and its values
reproduce the armature exactly (PFP-59 4.951e-3, PFP-41 8.092e-4) and the shoulder diagonals within
1-2 % of the earlier estimate. What is still not validated: joint and contact coupling, boundary
conditions, the carry pose held against a real load, and the four `pending` diagonals. The rows are
isolated-joint model estimates at one pose and stay labelled as such.

### 4a. Identifiability limits, stated correctly

- **A gain sweep cannot separate `alpha` from `J`.** With `a = alpha kp / J` and `b = alpha kd / J`,
  any number of gain pairs still only identifies `alpha / J`, and an unknown load or friction torque
  `c = tau / J` scales with the same factor: `(J, alpha, tau) -> k(J, alpha, tau)` leaves every
  response identical. An earlier draft called a `kp 10 -> 100` sweep "the only way" to get an
  absolute inertia. That is wrong. It tests whether the commanded gains reach the servo with the
  nominal scale and whether the response is linear in them; it does not produce an inertia.
  Breaking `alpha / J` needs an independent torque calibration, a known added inertia, a known load
  or gravity torque, or a known `J`.
- **The clock offset and the transport delay cannot be separated from step data.** Both enter as one
  summed time shift, so unequal hold lengths would remove pattern-matching ambiguity but not this
  one. What would help is an absolute timestamp shared by both sides, or a publish time recorded with
  the same clock as the response.

## 5. What this means, and what it does not

- The measured joint dynamics and the simulator's are of the same order, with the same speed. A
  wholesale replacement of the actuator model is **not** supported by this data. The correction to
  consider is small: the simulator is more lightly damped than the robot, and the robot's approach
  has a slow component the second-order form does not contain.
- No shaping, rate limiting or filtering by the vendor HAL is needed to explain the measurements,
  and none is established. The earlier "the response is a ramp, so the HAL shapes the target" line
  is withdrawn: with a correct integrator and a shape-only fit, a second-order response reproduces
  the transitions to 2–4 % RMS.
- The residual 2–4 % is systematic, not noise, and §3a shows why: the overshoot changes with
  amplitude, which no linear second-order model can do. Fitting friction is the candidate; it is not
  tested here.

## 6. What these data cannot settle

1. The transport delay. The two logs share one clock but their origins differ by a constant that the
   run does not record; from the code path it is 7.25 s plus a few milliseconds, and the data-driven
   estimates scatter over 7.30–7.43 s. Anything below ~0.1 s of latency is inside that.
2. Whether `kp` and `kd` reach the servo with their nominal scale. `alpha` and `J` are degenerate,
   and a gain sweep does not break that (see §4a). It would still show whether the response scales
   with the commanded gains at all, which is a different and cheaper question.
3. `right_wrist_roll`. Its ridge spans 3–32 Hz.
4. Torque. `effort` is published, but its sign and origin are unresolved: it correlates with the
   commanded PD torque as −0.90…+0.28 across joints, so it is not that torque.
5. Pose and payload dependence. One pose, nothing held, no repeat.
6. The small amplitudes. 0.5 and 1 deg are 10–20 position counts; the stiction numbers in §2 are
   order-of-magnitude.
7. The simulator's armature in a built scene, which decides the wrist row of §4.
