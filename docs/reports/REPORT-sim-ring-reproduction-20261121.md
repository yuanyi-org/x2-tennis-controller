# Reproduction of the late-lane leg oscillation in the closed-loop simulator

Status: **simulation result, reviewed pending.** No hardware was used for any number in this
report. Report date 2026-11-21 (+08). Author session `JugglingSim2Real` (`01a1ca45`).

Scope: does the leg oscillation recorded on robot `.162` in run `20261121T033229Z` reappear
when the simulator starts from that run's own recorded state? Answer: **yes for the amplitude
and the persistence, no for an exact frequency, and only under the policy that produced it.**
Round 4 repeats the question after a correction to the recorded pose, and the answer does not
change: 44.50x with the corrected frame against 52.06x with the previous one.

---

## 1. The hardware observation this report is about

Run `20261121T033229Z`, robot `.162`, policy `m6_r11_s7` with measured right-arm kd
(`6739b0a757efbd05…`), 255 tennis lane rows (5.24 s), 6 contacts, 69 contacts per minute,
apex 398 mm. The lane collapses at the end.

| quantity | value |
|---|---|
| contact window | 2.49–4.39 s |
| oscillation frequency | 5.71–6.28 Hz |
| sample spacing | 20.6 ms → Nyquist 24.3 Hz |
| right-knee torque, logged `eff9` (device-reported, over-reports ~1.6x) | 14.5 → **66.2 N·m** peak |
| compiled plant limits, actuator and aggregate joint | **±120 N·m**, both enabled — not 48 |
| action RMS per second, bins of the logged `act` over 29 joints | 0.66 / 0.35 / 0.36 / 0.58 / 0.80 / **1.31** (last bin 0.24 s, the rest 1 s) |
| last-second velocity RMS | right knee 2.34, right ankle roll 2.21, waist yaw 1.93, left hip yaw 1.89 rad/s |

The last-second row is the phenomenon. The four values above are the largest of the 31 joints;
the remaining channels are smaller, and this listing does not show that they are coupled.

## 2. What had already been excluded before this experiment

| candidate | evidence it is not the cause |
|---|---|
| plant | an open-loop replay of the whole lane with the **recorded targets and the command effort zeroed** — the simulator applies its own PD, it is not a measured-torque replay — reproduced the motion at 5.97 Hz, correlation 0.70, RMS ratio 1.13 |
| gains | all five tennis ONNX files carry the **same leg kp/kd** (`joint_damping` diff is only the four right-arm joints) |
| 110–120 ms command dead time | it was the recorder's `depth=50` subscriber queue, proven by an isolated ROS control: depth 50 gives 98–148 ms, depth 1 gives ~2 ms |
| velocity-estimator lag | logged `vel` against `d(pos)/dt` at the ring frequency: coherence 1.00, gain 0.97–1.91, phase −1.8 to +4.5 ms |
| ball-history spacing | the hardware feeds the policy 25/92/151 ms slots; replayed at that timing the policy keeps the ball up for 17.7 s with quiet legs (knee 0.05 rad/s) |

So the excitation is generated upstream of the plant, in the policy's commands. This report
tests the next question: is it carried by the state the policy was in?

## 3. Method: the branch experiment

For every recorded lane row, reset the simulator to that row's own state and run 1.0 s of
closed loop. Each branch is one draw from the same state the robot was in.

Seeding, per branch, from row `k`:

| input | source |
|---|---|
| joint position, velocity, 31 joints | recorded `pos<i>` / `vel<i>` |
| base attitude | recorded `quat_w/x/y/z` |
| base position | recorded `robot_wx/wy/wz` (mocap pelvis world position) |
| base linear velocity | finite difference of the recorded position over the lane's own `t_mono` |
| actor `actions` term | `act[k-1]`, because the recorded actor term at row k is row k−1's action (bit-exact on 247/254 rows) |
| engagement blend | **disarmed** (`--blend-s 0`); the hardware had finished its 0.5 s blend at these rows |
| first target | option: the policy's own first output, or the **recorded `tgt` row** |
| ball term | the recorded 12 values, copied verbatim every tick; no ball body, no contact force |
| command | the recorded command row |

Plant: the mjlab X2 tennis task, 1 ms physics x 20 substeps, the deploy config's kp, and the
policy contract's `joint_damping` injected and read back (`max |d| = 0.000e+00`, the harness
fails above 1e-9). Control step 20 ms, 50 ticks per branch.

Seeds: a 1.0 s branch needs 50 rows, so the 255-row lane gives **206 seedable rows** (0 to 205,
latest seed 4.226 s). Groups by start time are declared and written to `groups.json` **before
the first branch runs**: `engagement` (0–0.5 s), `quiet_settled` (1.2–2.0 s), `quiet`
(0–2.0 s), `contact` (2.0–4.4 s), `ring_seed` (last 1.5 s), `late_seed`, `post_loss` (empty by
construction), `last_0p5s` (empty by construction).

Metrics per branch: joint-velocity RMS over 0.3–1.0 s, RMS of the final 0.2 s, the 4–12 Hz
power share, and the 3–15 Hz peak frequency (bin width **1.4286 Hz**).

Cost: 0.89–0.90 s per branch, 182–185 s per 206-branch pass.

## 4. The four rounds, and what each one fixed

An independent reviewer found three seeding defects in round 1. All three were fixed and the
sweep was re-run. A second reviewer then found that the round-2 contrast was confounded by the
seed's own command mismatch; round 3 removes that confound.

| round | seeding | ring_seed / quiet, right knee | status |
|---|---|---:|---|
| 1 | blend re-armed per branch, `act[k]`, base at (0,0) with FK height, zero velocity | 2.984 / 0.562 = **5.3x** | three P1 defects, superseded |
| 2 | blend disarmed, `act[k−1]`, base from mocap | 1.952 / 0.0375 = **52x** | P1s fixed; contrast confounded |
| 3 | round 2 **plus the recorded `tgt` as the first target** | 1.948 / 0.037 = **53x** | confound removed, result unchanged |
| 4 | round 3 **plus the corrected mocap frame**: marker body converted to the pelvis, lane aligned to the surveyed floor, velocity over distinct capture frames | 1.883 / 0.042 = **44.50x** | frame defect removed; see §7 |

The round-2 confound: the ring-window seeds carry a first-target residual of 0.138 rad against
the recorded target, while the quiet seeds carry 0.002–0.004 rad. The group that rings was also
the group whose seed disagreed most with its own command, so a 0.14 rad step at tick 0 could
have produced the motion. Round 3 applies the recorded `tgt` on tick 0, which sets that
residual to **0.000** in every group, and the contrast does not change (1.948 against 1.952).

## 5. Results, round 3, all 206 seeds, `--first-target recorded`

Medians. Velocity RMS in rad/s over 0.3–1.0 s, final-0.2 s RMS, and the modal peak.

| group | n | right knee | final 0.2 s | modal peak (count) | left knee | right hip roll | left hip roll |
|---|---:|---:|---:|---:|---:|---:|---:|
| quiet_settled | 38 | 0.047 | 0.050 | 4.29 (38/38) | 0.082 | 0.020 | 0.020 |
| quiet | 97 | 0.037 | 0.021 | 4.29 (86/97) | 0.066 | 0.022 | 0.022 |
| engagement | 59 | 0.028 | 0.005 | 4.29 (48/59) | 0.051 | 0.028 | — |
| contact | 109 | 0.799 | 0.766 | **4.29 (39/109)** | 0.261 | 0.136 | 0.187 |
| **ring_seed** | 24 | **1.948** | **2.067** | **7.14 (8/24)** | **0.828** | **0.323** | **0.472** |
| late_seed | 7 | 1.615 | 2.362 | 5.71 (3/7) | 0.876 | 0.495 | 0.618 |

Peak-bin histogram for `ring_seed`, right knee, round 3: **4.29 Hz 5 branches, 5.71 Hz 7,
7.14 Hz 8, 8.57 Hz 4**. The distribution is split across two adjacent bins, so its median
(6.43 Hz) falls **between** bins and is not a mode. An earlier version of this table quoted
that median as if it were a measured frequency; it is not. The modal bin is 7.14 Hz at 8 of 24
branches, and the bin that contains the hardware window (5.71–6.28 Hz) holds 7 of 24.
For comparison, `quiet` is 4.29 Hz on 86 of 97 branches.

The two distributions separate at the extrema by **3.82x**: `ring_seed` minimum 0.7794 against
`quiet` maximum 0.2038. The p10/p90 ratio is **13.51x** (1.2810 / 0.0948); that is a percentile
ratio, not a gap between the extremes, and an earlier version of this report called it a
"13x gap". `ring_seed` p10/p50/p90 = 1.281 / 1.948 / 4.046.

It does not decay inside the second: final-0.2 s 2.067 against 1.948 for the whole 0.3–1.0 s
window. The quiet groups do settle (0.037 → 0.021).

## 6. Control: the same seeds under a different policy (round 3)

Same 206 seeds, same lane, same plant, same plant gains (the two ONNX files have identical
31-joint kp and kd), same ball term, same first-target rule. Only the weights differ. Round 4
repeats this control with the corrected frame; its numbers are in §7, and the conclusion is the
same (8.61x against 44.50x, still decaying).

| group | m6 right knee | **p4-bed30 right knee** | m6 final | **bed30 final** | m6 modal peak | **bed30 modal peak** |
|---|---:|---:|---:|---:|---:|---:|
| quiet | 0.037 | 0.086 | 0.021 | 0.081 | 4.29 (86/97) | 4.29 (48/97) |
| contact | 0.799 | 0.370 | 0.766 | 0.394 | 4.29 (39/109) | — |
| **ring_seed** | **1.948** | **0.717** | **2.067** | **0.623** | **7.14 (8/24)** | **4.29 (15/24)** |

`p4-bed30` is 2.7x quieter in the ring window, it **decays** (0.717 → 0.623) where m6 grows
(1.948 → 2.067), and it has **no mode in the band** (4.29 Hz, the lowest bin). Its contrast
against its own quiet group is 8.3x, against m6's 51.95x in the same round.

## 7. Round 4: the corrected mocap frame

Rounds 1–3 seeded the pose from the wrong body. The recording's `robot_w*` and `robot_q*` are the
raw motion-capture **marker body**, not the pelvis (`hardware_evidence.cc:80-96`, "the raw
motion-capture measurement the control tick used, before the pelvis conversion"), and the harness
wrote that attitude straight into a world-frame root setter. An independent reviewer supplied
the exact conversion, and round 4 repeats the whole sweep with it.

**Frame, as implemented** (`--base-from mocap`, default remains `legacy` so rounds 1–3 stay
reproducible):

| quantity | construction |
|---|---|
| pelvis pose | `R_WP = R_WB R_PB^T`, `p_WP = p_WB − R_WP t_PB`, body-to-pelvis rpy `[9.456507257, −9.150115987, −43.759992106]`, `t = [−0.040344, 0.002864, 0.006904]` |
| floor | surveyed plane `n·p = d` with `d = −0.00759394009045`; `R_align` is the minimal rotation taking `n` to `ẑ`; `p_ref` lies on the plane, so the plane maps exactly to `z = 0` |
| attitude | `imu_heading`: `R_seed = R_align Rz(Δψ) R_IMU`, one `Δψ` per row; this is an IMU-tilt / mocap-heading estimate, not a measured synchronised attitude |
| velocity | central difference of `p_WP` over **distinct** `mocap_capture_stamp_us` frames, rotated into the aligned world; 233 distinct frames of 255 rows, 22 rows share the stamp above them, 0 frames without a usable neighbour |
| gravity | sim gravity set to `R_align (0,0,−1) · 9.81 = [0.028, −0.067, −9.810] m/s²` and the actor's gravity term built from the same vector |

**Acceptance checks, run before any leg result was read:**

| check | value |
|---|---|
| tick-0 foot clearance, sole spheres against `z = 0` | median **−1.58 mm**, p10 −2.05, p90 −1.21, min −4.37, max −0.18, n = 206 |
| FK prediction with the surveyed plane | −5.74 mm: the plane sits 5.7 mm above the FK sole plane, plus 1.8 mm of foot-sphere against chain difference. The surveyed plane is **not** used as the physics datum; the fitted lane constant is, and it is labelled FITTED |
| seeded `projected_gravity` against recorded `obs3:6` | **0.000577 / 0.003309 / 0.016120** (p50/p90/max, n = 206) — reproduces the reviewer's independent numbers exactly. The other three conventions, same rows: `full_mocap+sim_z` 0.004582/0.007227/0.016220, `imu_heading+sim_z` 0.007354/0.008686/0.020951, `full_mocap+mocap_vertical` 0.008744/0.010221/0.015635 |
| heading `Δψ` | p10/p50/p90 = 67.64 / 67.77 / 67.96°, span 66.60–69.17° |
| seed velocity | median `|v|` 0.0371 m/s, p90 0.0807 (rounds 1–2 seeded zero) |

Absolute yaw is a gauge on level ground. The defect was **mixing headings** — one frame for the
translation and another for the attitude — not the size of the 68° offset, and a fixed lane
registration is run as a sensitivity arm for that reason.

**Result.** Same 206 seeds, same first-target rule, same ball replay.

| arm | ring_seed | quiet | ratio | ring final 0.2 s | modal bin |
|---|---:|---:|---:|---:|---:|
| legacy frame and datum, current code (control) | 1.952 | 0.0375 | 52.06x | 2.182 | 7.14 Hz (9/24) |
| **mocap, `imu_heading` + mocap vertical (main)** | **1.883** | **0.0423** | **44.50x** | **2.367** | 5.71 Hz (11/24) |
| mocap, `full_mocap` + sim `−Z` (sensitivity) | 2.163 | 0.0437 | 49.45x | 2.466 | 5.71 Hz (11/24) |
| mocap, fixed lane heading registration (sensitivity) | 1.932 | 0.0423 | 45.64x | 2.394 | 5.71 Hz (8/24) |
| mocap, **p4-bed30** policy | 0.649 | 0.0754 | 8.61x | **0.561** | 4.29 Hz (11/24) |

Per-joint ratios under the main arm: right knee 44.5x, left knee 12.4x, right hip roll 14.4x,
left hip roll 25.9x. Under p4-bed30: right knee 8.6x, left knee 2.9x, right hip roll 10.2x,
left hip roll 12.7x.

**What the frame correction did, and did not do.** It moved the ratio from 52.06x to 44.50x,
−14%, by raising the quiet median (0.0375 → 0.0423) and lowering the ring median slightly
(1.952 → 1.883). It did not change the sign, the order of magnitude, or the growth: the ring
group's final 0.2 s is still above its mean in every m6 arm, and still below it under p4-bed30.
The result is insensitive to both convention choices (fixed heading −2.7%, full mocap + sim `−Z`
+11%). The fitted datum is the one change that would have mattered had it gone the other way,
and the control arm measures it: same code, legacy datum, 52.06x against round 3's 51.95x.

### 7.1 The training ladder, two seeds — the single-seed answer did not replicate

m6 is the last of five chained curriculum rungs (`S5-Noise → S9a-Drop-Tail → S9c-Pose-Quad →
S10-Visible-Ball → S11-Tilted-Start`). Every rung's final checkpoint, for both seeds, was
exported and swept on the same 206 seeds with the plant held common (all ten exports carry
identical gain metadata; the seed-7 S11 export reproduces the deployed policy to `0.000e+00`;
every arm's recorded ONNX sha matches the file on disk).

Right knee, ring median / final 0.2 s, rad/s, growth = final / ring:

| stage | seed 7 | growth | seed 17 | growth |
|---|---:|---:|---:|---:|
| S5-Noise | 0.306 / 0.219 | 0.71x | 0.095 / 0.052 | 0.54x |
| S9a-Drop-Tail | 0.577 / 0.521 | 0.90x | 0.645 / 0.475 | 0.74x |
| S9c-Pose-Quad | 0.402 / 0.223 | 0.55x | **0.786** / 0.304 | 0.39x |
| S10-Visible-Ball | 0.600 / 0.571 | 0.95x | 0.233 / 0.191 | 0.82x |
| S11-Tilted-Start | **1.897 / 2.336** | **1.23x** | 0.278 / 0.283 | 1.02x |

Seed 7 has exactly one rung that grows, S11. Seed 17 has none: its largest rung is S9c, and its
S11 neither grows nor decays (1.02x) and is not elevated. Across the five rungs the two seeds
correlate at `r = −0.21` (n = 5). **"The ring is introduced at the S11 rung" is therefore
withdrawn**: two seeds cannot attribute a behaviour to a curriculum rung, and the second seed
contradicts the first.

What survives is narrower. Within seed 7 — the seed that was deployed — the ring is present at
S11 and absent from S10 and every earlier rung, on these 206 seeds in this configuration. The ring
is a **seed-specific outcome of training**, not an inevitable product of the ladder, and the same
curriculum produced a policy (seed 17's S11) that does not ring in this harness. Whether that
policy juggles or rings on the robot is untested.

The two-seed note, with per-joint numbers and histograms, is
`~/data/sim_branch/sweep5_ladder/REPORT.md`.

## 8. What this establishes

1. A 1 s closed loop seeded from the last 1.5 s of the m6 lane produces a **sustained leg
   oscillation 44.50x** above the pre-contact seeds of the same run (right knee 44.5x, left hip
   roll 25.9x, right hip roll 14.4x, left knee 12.4x), with **no decay** inside the second: the
   final 0.2 s is 2.367 against a 0.3–1.0 s mean of 1.883 rad/s. The amplitude claim is separate
   from any frequency claim: the peak-bin distribution spans 4.29–8.57 Hz and is reported as a
   histogram, not as a mode.
2. The oscillation is **not a response to the seed's command mismatch**. Removing that mismatch
   (recorded first target, residual 0.000) leaves the amplitude unchanged.
3. It is **not a property of the recorded state alone**. Under `p4-bed30`, the same seeds give a
   third of the amplitude (0.649 against 1.883), a decaying response (0.561 final), and a lower
   peak bin.
4. It survives the **frame correction**, which is the only defect found so far that could have
   manufactured it: 44.50x with the corrected pose against 52.06x with the previous pose, same
   code, same seeds.

## 9. What this does not establish

- **The exact frequency, or even that the ring has one mode.** The bin is 1.4286 Hz wide and the
`ring_seed` peak distribution spans four bins in round 3 (**5 / 7 / 8 / 4** at 4.29 / 5.71 /
7.14 / 8.57 Hz) and three in round 4 (**8 / 11 / 5** at 4.29 / 5.71 / 7.14 Hz). A median of a
distribution that spans four bins is meaningless as a frequency: round 3's median lands between
5.71 and 7.14, which is where the withdrawn 6.43 came from. The hardware window 5.71–6.28 Hz is
narrower than one bin and holds 7 of 24 branches in round 3 and 11 of 24 in round 4; the round-3
modal bin, 7.14 Hz, is outside it. The `contact` group's mode is 4.29 Hz (39/109 and 45/109),
which is inside both the search band and the 4–12 Hz share band, so the share cannot separate
the ring from low-frequency motion either. The periodogram uses 35 samples at 50 Hz, has no
anti-alias filter and no significance test, and picks the largest bin in 3–15 Hz whether or not
it is prominent. Lengthening the branch does not help unless the scored slice changes: 100 ms
more gives 1.25 Hz bins, 1.4 s of scored data gives 0.714 Hz. No claim about 5.9 Hz follows
from this evidence.
- **Anything about the post-ball-loss window.** A 1 s branch needs 50 rows; the latest seed is
  4.226 s; the hardware ring lives at 4.4–5.2 s. The `post_loss` group is empty by construction
  and is reported as an empty row in every table.
- **Which channel of the state carries it.** The seeded joint velocity is part of the state, and
  the recorded `joint_vel` columns are anomalous on this lane. Four quantities must not be
  confused, and all four are reported per group in every round-4 pass:

  | quantity | ring rows | quiet rows |
  |---|---:|---:|
  | input mismatch `median_k max_leg |vel[k] − obs_joint_vel[k]|` | 2.442 | 0.04884 |
  | raw leg speed `median_k max_leg |vel[k]|` | 1.355 | 0.0855 |
  | seed right-knee velocity, median `|qdot|` | 0.818 | 0.0122 |
  | right-knee RMS over rows k+15:k+50 | 1.988 | 0.0366 |

  The first row is a data-quality statement about the record, not a speed: in the ring rows the
  logged velocity disagrees with the actor's own velocity input by 2.4 rad/s. The other three
  say the seeds are already moving, which is why the branch is described as measuring later
  velocity under replayed ball inputs rather than as a response from rest. The three-way
  bisection (position only, velocity only, action only) has not been run.
- **That the frame correction is unnecessary in principle.** It is necessary: the previous pose
  was the marker body, with a heading that mixed frames. What round 4 shows is that the defect
  was not large enough to create the result, not that it was harmless.
- **A physical gravity direction.** The sim gravity follows the surveyed floor, which is 0.4224°
  from **mocap +Z**; whether mocap `+Z` is true vertical is not measured here. The gravity
  residual includes sensor timing and estimator disagreement and is not bounded by that angle.
- **Generality.** The control lane in round 2 manufactured a late ring from quiet recorded
  states (3.35 rad/s median, n = 13, at the 7.14 Hz bin, with `max_abs_action` 8.63 against
  4.9–6.5 earlier), so the harness can ring without a m6 ring state.
- **Hardware fidelity.** There is no sensor delay beyond the 20 ms tick test, no ball body and no
  ball contact force, and the sim departs from the recording at tick 1, not within ticks: the
  action history at tick 1 differs from the recorded action by 3.741 rad and the emitted leg
  target differs by 0.448 rad, while tick 0 agrees to 4.77e-8 rad because it is overridden with
  the recorded target. The compiled plant does have actuator and aggregate joint limits
  (**±120 N·m**, both enabled), so "no torque limit" is wrong; how often and how long those
  limits saturate in a branch is **unmeasured**.
- **Any statement about p4-bed30 in general.** It was seeded in a state its own lane never
  produced.

## 10. Open items, ranked by value

1. **State bisection** under m6: seed position only, velocity only, action only, and each pair.
   206 branches per arm, 3 minutes each. This names the channel and converts a correlation into
   a mechanism.
2. **Frequency resolution**: 100 ms of extra branch length or a longer seed window would halve
   the bin width; the current metric cannot separate 5.9 Hz from 6.4 Hz.
3. **Post-loss seeding**: use a lane whose ring occurs at least 1 s before the lane ends, or
   permit branches shorter than 1 s with the metric redefined.
4. **The control-lane anomaly**: 13 branches ring hard from quiet states. If that is a replay
   divergence, say so with the action magnitude; if not, it weakens the specificity claim.

## 11. Reproduction

```bash
cd ~/projects/x2_docker
# round 4, m6 policy, corrected mocap frame (main arm)
MUJOCO_GL=egl MJLAB_TENNIS_BED_SOLREF=-100000,-30 ~/projects/mjlab/.venv/bin/python \
  tools/closed_loop_replay/run_replay.py \
  --run-dir ~/data/robot162_runs/20261121T033229Z \
  --onnx x2_controller/x2_rl_deploy_controller/config/rl_model/x2_velocity_tennis_m6r11s7-measuredkd.onnx \
  --deploy-config x2_controller/x2_rl_deploy_controller/config/hardware/x2_tennis_mocap_hardware_162_jointlock_spaced.yaml \
  --branch-sweep --seconds 1.0 --branch-stride 1 --delay-ms 0 --first-target recorded \
  --base-from mocap --output-dir ~/data/sim_branch/sweep4/m6_mocap
# sensitivity arms: --mocap-attitude full_mocap --mocap-gravity sim_z  -> sweep4/m6_mocap_fullmocap_simz
#                    --mocap-heading fixed                          -> sweep4/m6_mocap_fixedheading
# datum control:     --base-from legacy                             -> sweep4/m6_legacy_baseline
# control policy:    --onnx ... p4bed30-measuredkd.onnx             -> sweep4/bed30_mocap

# round 3, m6 policy, recorded first target (legacy frame, kept for comparison)
MUJOCO_GL=egl MJLAB_TENNIS_BED_SOLREF=-100000,-30 ~/projects/mjlab/.venv/bin/python \
  tools/closed_loop_replay/run_replay.py \
  --run-dir ~/data/robot162_runs/20261121T033229Z \
  --onnx x2_controller/x2_rl_deploy_controller/config/rl_model/x2_velocity_tennis_m6r11s7-measuredkd.onnx \
  --deploy-config x2_controller/x2_rl_deploy_controller/config/hardware/x2_tennis_mocap_hardware_162_jointlock_spaced.yaml \
  --branch-sweep --seconds 1.0 --branch-stride 1 --delay-ms 0 --first-target recorded \
  --output-dir ~/data/sim_branch/sweep3/first_target_recorded

# the control: same command, --onnx ... p4bed30-measuredkd.onnx,
# --output-dir ~/data/sim_branch/sweep3/bed30_first_target_recorded
```

Harness changes this experiment added (working tree, uncommitted): contract `joint_damping`
into the plant with a read-back check (`--gains`), `--delay-ms`, `--branch-sweep` with the state
reset, `--blend-s`, `--first-target {policy,recorded}`, the per-branch metrics and the declared
`groups.json`; and for round 4 `--base-from {legacy,mocap}` with the marker-body to pelvis
conversion, the plane alignment, the three attitude conventions, the sim gravity vector set to
the mocap vertical and passed to the observation builder, and the velocity clock over distinct
capture stamps. `--base-from` defaults to `legacy`, so rounds 1–3 stay reproducible.

Harness caveat: repeated runs are **not bit-reproducible** — four runs of the unmodified harness
differ by up to 0.28 rad over 100 frames on this GPU. Compare branches within one sweep, and
average larger sweeps.

## 12. Evidence

| item | path |
|---|---|
| sweep round 1 | `~/data/sim_branch/sweep/{a_target_delay0,b_target_delay20,c_control_delay20}/` |
| sweep round 2 (corrected seeding) | `~/data/sim_branch/sweep2/{a_target_delay0,b_target_delay20,c_control_delay20}/` |
| **sweep round 3 (recorded first target)** | `~/data/sim_branch/sweep3/first_target_recorded/` |
| **control, p4-bed30 on the same seeds** | `~/data/sim_branch/sweep3/bed30_first_target_recorded/` |
| **sweep round 4, corrected frame** | `~/data/sim_branch/sweep4/m6_mocap/` (main), `.../m6_mocap_fullmocap_simz/`, `.../m6_mocap_fixedheading/`, `.../bed30_mocap/`, `.../m6_legacy_baseline/` (datum control), `.../seed_check_mocap/`, `.../seed_check_legacy/` |
| per-branch table and declared groups | `<pass>/branches/{branches.csv,groups.json}` |
| build contract and seeding record | `<pass>/validation_report.json` |
| reviewer 1 | `~/data/sim_branch/review.md` |
| reviewer 2 | `~/data/sim_branch/review2.md` |
| observation-consistency check | `~/data/sim_branch/obs_consistency.md` |
| hardware run under study | `~/data/robot162_runs/20261121T033229Z/` |
| hardware record of all policies flown | `~/data/TENNIS-HARDWARE-TESTS.md` |
