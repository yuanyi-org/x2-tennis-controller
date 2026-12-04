# Audit — X2 joint-step model and timing

Date: 2026-11-09, 13:06 (+08). Scope: offline software and recorded-position analysis only.

## Conclusion

**Do not reject a second-order model from the original fit.**
The original numerical integrator and response-time definition contain errors.
These errors invalidate the reported bandwidth, equivalent inertia, and speed ratio against the simulator.

An independent analytic fit describes the larger recorded transitions substantially better.
This result concerns response shape only. It does not identify physical inertia, transport delay, or a predictive actuator model.

Sources:

- [Raw-data inventory](DATA-joint-step-20261109.md).
- [Original report](REPORT-joint-step-response.md). Its affected claims require correction.
- [`joint_step_fit.py`](../../tools/joint_step_fit.py), inspected before concurrent repairs.
- Measurement clarification from the `JugglingController` session.

## 1. Numerical error

The inspected `simulate_coeff()` used these position-derivative stages:

```python
k3q = q + 0.5 * h * k2q
k4q = q + h * k3q
```

For state `(q, qd)`, they must instead use velocity stages:

```python
k3q = qd + 0.5 * h * k2v
k4q = qd + h * k3v
```

A unit-step check used `omega_n = 20 rad/s`, `zeta = 1`, and a 0.5 ms grid.
The analytic response is `1 - (1 + omega_n*t) * exp(-omega_n*t)`.

| Time after step | Original integrator | Analytic response |
| --- | ---: | ---: |
| 0.10 s | 0.341401 | 0.593994 |
| 1.00 s | 1.104364 | 1.000000 |

The maximum absolute error was 0.285648.
A constant equilibrium, `q = u = 1` with zero velocity, drifted to 1.110617 at 1 s.
Thus even the static offset was corrupted.

The owning session received this finding. A concurrent source edit corrected these two stages during this audit.
That edit does not establish that the full fitter, plots, or previous numeric artifacts are corrected.

## 2. Timing error

`steps_of()` locates each measured 50% crossing.
`fit_block()` samples around that crossing plus its fitted shift.
Its `t63_ms` therefore uses this shifted response reference, not the command edge.

`identify()` then treats that number as elapsed time from the command edge.
The simulator column uses elapsed time from its input step.
These time definitions differ. Their ratio cannot establish a robot/simulator speed ratio.

The original command snapshots also miss exact edge times by approximately one logging interval.
State callback times and command-relative times share a clock, but their zero offset was not saved explicitly.
Correlation absorbs response lag into the estimated clock offset.
It cannot recover transport delay independently.

The original fit also starts integration at time zero while requesting negative-time output.
This truncates the model's pre-zero dynamics despite its earlier input-step argument.
A complete repair must address the time grid, initial equilibrium, and metric definitions together.

## 3. Independent shape-only baseline

Derived artifacts:

```text
/home/agiuser/data/robot234_step/shape_audit_20261109/
  x2_joint_step_shape_audit.py
  x2_joint_step_shape_audit.json
  x2_joint_step_shape_audit.png
  joint_step_fit_snapshot.py
```

Method:

1. Read the cached native position samples from `arm.npz` and targets from `commands.csv`.
2. Reuse only the existing step segmentation and plateau extraction helpers.
3. Select 3 and 10 deg transitions, including returns: eight transitions per joint.
4. Normalize each transition with its measured pre-step and post-step positions.
5. Fit an analytic second-order step response, without the faulty integrator.
6. Share natural frequency and damping ratio across each joint's eight transitions.
7. Fit a separate time origin for each transition.
8. Fit native samples from -0.4 to +0.6 s relative to the measured 50% crossing.
9. Score samples from -0.02 to +0.40 s relative to each fitted onset.

The analytic formula agrees with `scipy.signal.step` within `3.5e-14` on the tested grid.
Checks covered damping ratios 0.719, 1.0, 1.071, and 5.0 at 20 rad/s.

Root-mean-square error (RMS) below is expressed as a percentage of observed travel.

| Joint | Natural frequency, Hz | Damping ratio | Transition RMS, % |
| --- | ---: | ---: | ---: |
| shoulder_pitch | 2.436 | 0.719 | 1.79 |
| shoulder_roll | 2.748 | 0.763 | 2.33 |
| shoulder_yaw | 3.389 | 0.956 | 1.65 |
| elbow | 4.217 | 1.071 | 1.91 |
| wrist_yaw | 2.681 | 0.937 | 2.94 |
| wrist_pitch | 2.880 | 0.963 | 3.46 |
| wrist_roll | 14.251 | 5.000 | 1.79 |

The wrist-roll damping ratio reaches its imposed upper bound.
Its two poles are not separately established. A first-order baseline is appropriate for comparison.

**Limitations:** these are in-sample shape fits, not independent predictions.
Measured endpoints absorb static gain, friction, and load effects.
Fitted time origins absorb timing uncertainty and delay.
The fit does not test small-step travel, absolute lag, changed gains, changed pose, or joint coupling.
Its error is not directly comparable with the original 13.6% figure because the scoring procedure differs.

The old fit does not establish that target shaping exists.
The new fit does not establish that target shaping is absent.

## 4. Recommended identification sequence

1. Repair and test the fitter before collecting larger robot motions.
2. Log every changed target with its publication time and the common clock origin.
3. Log source timestamps and callback timestamps separately.
4. Check velocity against position differences before using it in a dynamics fit.
5. Start with delay plus first-order or second-order dynamics and a static offset/gain model.
6. Keep low-amplitude travel loss separate from transient-shape fitting.
7. Validate on held-out complete transitions without fitting their timing or endpoints from their outputs.
8. Add friction, a velocity limit, an extra pole, or pose dependence only when residuals support it.

A future supervised collection should repeat both directions within an already approved motion envelope.
Modest gain changes should vary one gain at a time, subject to the operator's safety limits.
Use bounded smooth periodic excitation later to test the policy's relevant frequency range.
A large step or a wide gain jump is not the first required experiment.

Effort semantics remain unknown. Do not use that field as calibrated joint torque.
The current records contain one pose and one gain pair per joint.
Robot motion, deployment, and simulator parameter changes are **not authorized** by this audit.

## 5. Input identity and reproduction

SHA-256:

```text
arm.npz       2dc725edbcc5eb0afcdc48c0e9195ef2fb68913a7e15a172241311d83fe427e1
commands.csv  12d04400aa358048340547ee80ec5b1a3e838a1c04748406027f78c2e71813c5
fit.json      c80fa9680f3863d4eb426ac25bc482bde088ecf0d1ca8c57bd055ff07c571009
```

The script uses a frozen helper snapshot for step segmentation and embeds the original clock estimates.
It does not call the snapshot's model fitter or integrator.
The owner subsequently regenerated the live `fit.json`; its hash above records the initial audit input.
A repeat with frozen helpers and offsets reproduces the saved audit JSON exactly.
The current output destinations are `/tmp/x2_joint_step_shape_audit.{json,png}`.
The artifact directory retains copies of this audit's outputs.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 \
  /home/agiuser/data/robot234_step/shape_audit_20261109/x2_joint_step_shape_audit.py
```

Raw recordings and original fit artifacts were not changed by this audit.
No controller, simulator, training, or robot process was started.

## 6. Follow-up limits after the owner's repair

The owner reports a repaired fitter, 30 passing tests, and a separate shape fit with 2.1–4.3% RMS.
The report remains the current analysis; this audit preserves independent evidence and its scoring definition.
Do not merge the two error metrics as if they used identical alignment and windows.

Three interpretation limits remain:

- Gain sweeps alone cannot separate a common gain scale from inertia. In `a = alpha*kp/J`, changing `kp` still identifies `alpha/J`. Calibrated torque, known loading, known added inertia, or independently known inertia is needed to break this ambiguity.
- Unequal hold lengths cannot separate a constant unknown clock offset from a constant delay. They can reduce step-pattern matching ambiguity. An independent common-time reference is still needed.
- Compare overshoot at matched amplitudes and with the same endpoint/window rules. A pooled median cannot establish that a model over-predicts a particular larger transition.

The revised simulator table also retained suspect values when inspected.
For example, damping ratios 0.91 and 0.88 imply analytic overshoots of 0.101% and 0.297%, not 10.6%.
The owner received this finding and the request to regenerate the table.
The simulator damping comparison and the proposed residual mechanism remain **not validated** by this audit.

### Regenerated simulator estimates and bandwidth

The owner subsequently regenerated the table and removed a second armature contribution.
The owner verified that `mj_fullM` already includes the model's armature.
The updated estimate substitutes mjlab actuator-group armature for the XML placeholder.
This is an isolated-joint estimate, **not** a replay of a built training scene.

Do not interpret a natural-frequency ratio as a response-speed ratio when damping differs.
For the unity-gain second-order model, the minus-3-decibel bandwidth is:

```text
f_bw = f_n * sqrt(1 - 2*zeta^2 + sqrt((2*zeta^2 - 1)^2 + 1))
```

Using the owner's rounded fitted and estimated parameters:

| Joint | Fitted natural frequency / damping | Estimated sim natural frequency / damping | Fitted bandwidth | Estimated sim bandwidth |
| --- | --- | --- | ---: | ---: |
| wrist_yaw | 2.65 Hz / 0.93 | 9.19 Hz / 2.89 | 1.889 Hz | 1.639 Hz |
| wrist_pitch | 2.72 Hz / 0.93 | 9.63 Hz / 3.03 | 1.939 Hz | 1.634 Hz |

These bandwidths are calculated from models, not measured frequency responses.
The estimated simulator models have a slow time constant near 97 ms and a fast time constant near 3 ms.
Their larger natural frequency therefore does **not** establish a 3.5-fold faster wrist response.
The reported simulator rise time near 213 ms also contradicts that speed interpretation.

Keep the wrist estimates with their provenance and limitations.
A comparison of fitted `J/alpha` with simulator inertia remains conditional on the assumed servo structure.
It is not a measurement of a physical inertia mismatch.
A complete comparison still requires actual scene parameters, boundary conditions, joint coupling, and matching response metrics.
