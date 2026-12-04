# PLAN — offline observation replay and diffusion-vs-encoder latent comparison

Status: design, not yet validated. Owner: operator. Date: 2026-10-20 (+08).

## Question

Take recorded observations from before the first divergence, through single support.
At every sample compute

    a_t^D = D(z_t^D, o_t)
    a_t^E = D(E(r_t, o_t), o_t)

where `z_t^D` is the latent the diffusion lane actually consumed, `E(r_t, o_t)` is the normal
VAE encoder on the matched reference frame, and `o_t` is the same 99-value decoder
conditioning including the previous action. Then compare raw actions, joint targets after the
bundle's own scaling and joint order, and requested torque from the run's own gains under the
measured joint state. This is an offline test; it needs no hardware run.

## The five quantities and where they come from

| Quantity | Definition in code | Source in the record |
|---|---|---|
| `o_t` (99) | `projected_gravity` 3, `gyro` 3, `q - default_joint_position` 31, `dq` 31, `previous_action` 31 (bundle `schema.conditioning_fields`) | pelvis IMU `/aima/hal/imu/torso/state`, joint states, `act0..30` of `samples_*.csv` |
| `r_t` (68) | clip frame `q` 31, `dq` 31, anchor-orientation error 6 (rows `(0,0),(0,1),(1,0),(1,1),(2,0),(2,1)` of `measured_anchor^* * frame.anchor`) | bundle `motions/<member>.json` at the chosen clip frame, plus the entry alignment |
| `a_t^E` | `D(E(r_t,o_t), o_t)` | ONNX encoder then decoder from the bundle |
| `a_t^D` | the action the lane produced | `act0..30` in `samples_*.csv`; the exact `(z,o)` pair exists only in a `d5-window-*.bin` record |
| `tau_t` | `kp * (q_target - q_meas) - kd * dq_meas` | bundle gains `kp`/`kd`, `default_joint_position`, `action_scales`; measured `q`,`dq` from the bag |

The 135-D state, root height and the estimator are **not** needed: nothing in `o_t` or `r_t`
consumes them. Root `z`/`vz` are integrated from the IMU from the engagement origin and are
needed only if a full 41x167 window replay is wanted.

## Steps

0. **Decoder gate.** For one run that has a `d5-window-*.bin`: read the record's decoder
   latent, conditioning and action, run `decoder.onnx`, and compare with the recorded action.
   The latent must be denormalized exactly once (`DenormalizeLatent`). Reproduce with the same
   execution-provider class as the run, or set an explicit tolerance; a CPU-vs-TensorRT
   difference is not an alignment error. Acceptance: element-wise agreement with the recorded
   action at the stated tolerance on every accepted record.
1. **Reconstruct the robot record.** For the R9 capture
   `~/data/20261013T115202Z_diffusionR9` (engagement at about +116.5 s, 60 deg tilt at
   +120.181 s): per control tick, rebuild `o_t` from the bag and the CSV, and `r_t` from the
   bundle at the frame the lane selected. Every tick in the window must reconstruct; a refused
   tick is a defect to report, not to skip.
2. **Three decode arms.** `a^D` = logged action; `a^E = D(E(r_t,o_t),o_t)`; and the
   reference-conditioned control `D(E(r_t,o_t^ref), o_t^ref)` where `o_t^ref` takes gravity,
   gyro, `q`, `dq` from the reference frame instead of the measured state. The third arm is
   what separates "the reference or its timing is wrong" from "the state is unrecoverable".
3. **Joint targets.** Map actions with the bundle's `action_scales`, joint order and
   `default_joint_position`. Independent check: the reconstructed targets must reproduce the
   logged `tgt*` and `pub*` columns of the same CSV ticks.
4. **Torque.** `tau = kp*(q_target - q_meas) - kd*dq_meas` with the run's own gains and the
   measured state at the same instant. Report per joint; ankle, knee and hip first. Compare
   against the 36 N m ankle rating.
5. **Plots and the verdict.** Per-tick `|a^D|` vs `|a^E|`; torque per joint; reference-vs-
   measured pose error on the same axes; local sensitivity `||da||/||dz||` from small
   perturbations of `z^E` at the same `o_t`. Report the first tick where the two arms
   separate, and which joint.

## Reading the result

| Outcome | Interpretation |
|---|---|
| `a^D` reproduces, `tau^D` excessive, `tau^E` normal | the generated latent or its selected timing is implicated |
| both excessive and the reference error is already large | reference or phase problem: fix the selection first |
| both excessive and the reference error is small | the robot is outside the recoverable region; inspect earlier ticks |
| `a^D` does not reproduce | fix inputs, provider, normalization or alignment before judging quality |

Do not compare action norms alone, and do not call a raw action a joint angle. A small latent
error can move a sensitive joint a long way, which is why step 5 measures that ratio.

## Limits that must be stated in the result

- The 10-13 bag has no window trace and no plan dump, so `z^D` cannot be recovered for it;
  step 0 runs on a later trace-bearing run, and `a^D` on the robot record is taken as logged.
- Single support is not measurable from the bag (no contact or foot-force topics). It is taken
  from the reference clip's gait phase and labelled a proxy.
- Reproducing an observation is not recovering the true state: every input is an estimate.
- One capture, one engagement, no repetition.

## Artefacts

Scripts and outputs under `~/data/20261020_obs-replay/`, never inside the repository except
this plan. Report with the numbers, the plots, and the case each result falls into.
