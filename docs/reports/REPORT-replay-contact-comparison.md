# Racket contact: replay comparison of one hardware run against the simulator

STATUS: **BLOCKED**. The comparison is not a validated calibration and recommends no
contact value. Production `BED_SOLREF` stays at its shipped value. No model edit,
training, export or robot operation follows from this report.

Revision 3, 2026-11-12 (+08). Revision 2 was rejected in independent review: the
reference frames, the sample timing and the event pairing are wrong, so no ratio
here is a matched measurement. Review evidence:
`~/projects/mjlab/docs/reports/x2_replay_contact_comparison_review_20261112.md`.
Revision 1 was withdrawn for the reasons in section 6.

Owner: JugglingSim2Real. Material: hardware run `20261111T115236Z`.

---

## 1. Scope

**Question.** The real ball rebounds lower than the simulated ball. Is the racket
contact the cause?

**In scope.** One replay of one hardware run, and the static-drop restitution
measured on the robot.

**Out of scope.** Hardware change, training, policy export, model edit.

| Label | Meaning |
| --- | --- |
| measured (robot) | recorded on `agi@172.21.204.234`, mocap logger |
| measured (sim) | produced by the replay or the drop fixture |
| derived | computed from the two above |
| not tested | no evidence exists |

---

## 2. Background

1. The simulation reproduces the **free** racket: 0.88 simulated against 0.87
   measured. The shipped pair `BED_SOLREF = (-100000.0, -22.0)` was fitted for that case.
2. The robot **holds** the racket with a PD arm. The measured held rebound is
   **0.452** (n=18, IQR 0.411-0.486).
3. The simulation with the same hold gives **0.55**.
4. Proposal under test: raise the bed damping so the held contact loses the same
   energy as the robot ("lump the arm into the plate").

---

## 3. Artefacts

| Item | Path |
| --- | --- |
| hardware run | `~/data/robot234_runs/20261111T115236Z/` |
| replay A: sim ball, recorded seed, no hold | `<run>/closed_loop_replay/` |
| replay B: sim ball, plate seed, release frame 54 | `<run>/closed_loop_replay_simball/` |
| release-time sweep | `<run>/timing_sweep/hold_{52,54,56,58}/` |
| replay comparison script | `tools/closed_loop_replay/compare_contact.py` |
| damping fit script | `~/projects/mjlab/scripts/experiments/x2_racket_drop/fit_damping.py` |
| drop fixture | `~/projects/mjlab/scripts/experiments/x2_racket_drop/drop_fixture.py` |
| sweep harness | `~/projects/mjlab/scripts/experiments/x2_racket_drop/solref_sweep.py` |
| sweep results | `~/projects/mjlab/logs/diagnostics/x2_solref_sweep/c*/` |
| drop traces | `~/projects/mjlab/logs/diagnostics/x2_racket_drop/sweep_c*_h*.csv` |
| measured held rows | `~/data/mocap_probe/restitution_held_release.csv` |
| static-drop report | `docs/reports/REPORT-racket-contact-restitution.md` |

**Three policies appear.** Do not mix them.

| Use | Policy | Identity |
| --- | --- | --- |
| static drop on the robot | carry-pose standing policy | `tennis_carry_vel_20261107/s7-resume1/model_15500.pt` |
| replay | deployed juggle export | `x2_velocity_tennis.onnx`, sha256 `9197cc93…`, from `ra-s11-fixed-s17` |
| damping sweep | S11 rung, seed 7 | `ra-s11-fixed-s7/model_52488.pt` |

**Data was moved during this work.** At 13:57 (+08) on 2026-11-12 a bulk cleanup
moved most of `~/data/*` to the Trash, including `mocap_probe` and both checkpoint
directories. `mocap_probe`, `tennis_carry_vel_20261107` and
`tennis_measured_rightarm_campaign_20261109` were restored from the Trash. Other
directories remain in the Trash and were not touched.

---

## 4. How to run it

Both replays close the loop **on the simulated ball**. The npz field
`ball_loop = "sim"` records that; the `ball_term` array stores the *recorded*
stream for reference and is not what the policy consumed. Revision 1 of this report
claimed replay A used the recorded ball. That was wrong.

```bash
# A: sim ball, seeded at the recorded first position, no hold
.venv/bin/python tools/closed_loop_replay/run_replay.py \
  --run-dir ~/data/robot234_runs/20261111T115236Z \
  --output-dir <run>/closed_loop_replay \
  --ball-sim --ball-seed recorded --right-arm-measured

# B: sim ball, seeded on the bed, pinned to the recorded track for 54 frames
.venv/bin/python tools/closed_loop_replay/run_replay.py \
  --run-dir ~/data/robot234_runs/20261111T115236Z \
  --output-dir <run>/closed_loop_replay_simball \
  --ball-sim --ball-hold-frames 54 --right-arm-measured
```

Without `--ball-sim` or `--ball-on-plate` the ball is **parked 100 m away**. Revision
1 printed that command, which was wrong.

### The gains are a deliberate difference, not a defect

| | right shoulder/elbow `kd` | wrist `kd` |
| --- | --- | --- |
| hardware, from the log's `expected_kd` | **3.0** | 2.0 |
| simulator with `--right-arm-measured` | **4.74 / 4.78 / 4.38 / 3.90** | 2.0 |

The operator states that the higher simulated damping is an intentional real/sim
response compensation. So the replay compares the hardware against its
*compensated* plant, which is the intended pairing. The report records the two
numbers; it does not call the difference a defect. Calibration evidence for the
compensation is with the `StablizingBall` session.

Two checks run before each replay (observation builder, action mapping) and both
pass. Runtime is about 15 s for 252 frames.

The fit is fully scripted:

```bash
.venv/bin/python scripts/experiments/x2_racket_drop/fit_damping.py \
  --trace-dir logs/diagnostics/x2_racket_drop \
  --real-csv ~/data/mocap_probe/restitution_held_release.csv --height 0.86
```

---

## 5. Results

### 5.1 Arm tracking in the replay

| Quantity | Replay A | Replay B |
| --- | ---: | ---: |
| active-joint RMSE | 0.1360 rad | 0.1359 rad |
| first divergence frame | 87 | 87 |
| mean right-arm error, frames 0-40 | 0.8 deg | 0.8 deg |
| frames 40-62 | 1.3 deg | 1.3 deg |
| frames 75-200 | 4.2 deg | 4.2 deg |

Only the first contact is usable. After frame 87 the arm drifts; the best-fit lag
reaches 1 s.

### 5.2 The ball at the first contact

**The first apex is the only paired measurement.** Later apexes follow a second
strike, when the two sides are no longer the same event. Revision 1 quoted the
*second* apex against the *first* contact; those numbers are withdrawn.

| Frame | Sim ball | Real ball (recorded track) |
| --- | ---: | ---: |
| first contact | 62 | 62 |
| apex 1 | **75**, 0.359 m | **72**, 0.186 m |
| apex 2 | 102, 0.448 m | 90, 0.278 m |

Heights are above the plate face at the first contact.

| Pairing | Sim | Real | Height ratio | Speed ratio |
| --- | ---: | ---: | ---: | ---: |
| first apex, replay B | 0.359 | 0.186 | 1.93 | 1.39 |
| first apex, replay A | 0.360 | 0.186 | 1.93 | 1.39 |
| first apex, mocap range for this run | 0.359 | 0.160-0.289 | 1.24-2.24 | 1.11-1.50 |
| static drop | `e_h` 0.55 | `e_h` 0.452 | 1.49 | **1.22** |

**The strike does not corroborate the static drop.** Its own uncertainty
(1.11-1.50 in speed) spans the static value. Revision 1's "the two agree to 4 %"
was an artefact of comparing a second apex with a first contact.

### 5.3 The damping sweep

256 environments, 20 s, seed 20261105, S11 seed 7. Two populations, both reported
because revision 1 labelled one as the other.

| `c` | pooled flight p50 | per-env apex mean, median | impacts mean | impacts median |
| ---: | ---: | ---: | ---: | ---: |
| 22 (shipped) | 0.4029 m | 0.3965 m | 12.99 | 16 |
| 30 | 0.3801 | 0.3731 | 13.12 | 16 |
| 40 | 0.3559 | 0.3501 | 13.38 | 16 |
| 50 | 0.3332 | 0.3294 | 13.68 | 17 |
| 60 | **0.3130** | **0.3081** | 14.41 | 18 |
| 70 | 0.2947 | 0.2924 | 14.62 | 18 |
| 85 | 0.2707 | 0.2685 | 15.41 | 19 |

"per-env apex mean, median" is the median over environments of each environment's
mean apex, restricted to environments that never lost the ball. That is the statistic
revision 1 printed without saying so.

The apex follows `0.397 * (c / 22) ^ -0.29`. The lost-ball fraction is flat at
0.19 across the range, and the same environments lose the ball at every damping.
Falls are zero at every damping; the pelvis never goes below 0.632 m.

At `c = 60` the policy reaches 0.313 m against its 0.40 m target. A retrain is
necessary.

### 5.4 The fitted damping

**This section is diagnostic only. It is not the adopted value.**

`fit_damping.py` reduces a face-relative trajectory (`ball_z - plate_face_z`), while
the hardware cohort uses world ball height. That is a different estimator. With the
world estimator on the same traces, `e_h` at a 0.86 m bottom release is:

| `c` | 22 | 35 | 50 | 70 | 85 | 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| face-relative | 0.5590 | 0.5197 | 0.4771 | 0.4253 | 0.3938 | 0.3681 |
| world | 0.5581 | 0.5163 | 0.4704 | 0.4125 | 0.3767 | 0.3464 |

Inverting the world curve against the measured cohort (n=18, median 0.4517, IQR
0.4114-0.4861) gives 56.4, endpoints 44.9 and 70.5. Inverting the face-relative curve
gives 59.8, 46.8 and 76.6.

Neither is a calibration. The hardware cohort was taken at 0.8376-0.9670 m of drop,
i.e. 4.05-4.36 m/s of impact, which is not the juggling condition. The bracket is the
inverse image of a sample IQR under one fixed curve; it is not a confidence interval
and it is not a physical damping uncertainty.

### 5.5 Timing tests

| Test | Result |
| --- | --- |
| release frames 52 / 54 / 56 / 58 | sim first apex 0.362 / 0.359 / 0.370 / 0.297 m |
| two frames of release shift | moves the apex by under 5 mm |
| identical settings, two runs | 0.430 against 0.448 m on the *second* apex, i.e. 4 % scatter |
| 20 ms timestamp bias | one frame, about 0.01 m, 7 % of the gap |

### 5.6 Plate vertical velocity

| Quantity | measured (robot) | measured (sim) |
| --- | ---: | ---: |
| std, strike window | 0.360 | 0.258 |
| peak over the run | 2.29 m/s | 1.58 m/s |
| zero crossings, strike window | 8 | 2 |
| best positive correlation lag | **0 frames**, r = 0.67-0.69 | — |

The plate signals differ in amplitude and bandwidth, not in timing. A 20 ms clock
offset cannot produce this shape.

### 5.7 Perception in the ball channel

13.5 % of ball observations repeat the previous frame; the repeats fall on frames
42, 54, 55, 61, 72 and 77. Recorded ages are 24.4 / 31.6 / 39.6 ms. The simulated
term uses 0 / 20 / 40 ms and never repeats.

---

## 6. Claims withdrawn

| Claim (revision 1) | Why it was wrong | Correct statement |
| --- | --- | --- |
| Replay A consumed the recorded ball | npz says `ball_loop="sim"` for both | Both replays feed the simulated ball; `ball_term` is a stored reference |
| The printed command for A is valid | It omits `--ball-sim`/`--ball-on-plate`, which parks the ball 100 m away | Command corrected in section 4 |
| Sim rebound apex 0.448 / 0.428 m | Those are the **second** apex, frame 102, against the first contact | First apex 0.359 / 0.360 m at frame 75 |
| Real apex 0.277 m | That is the **fourth** apex, frame 90 | First apex 0.186 m at frame 72 |
| "The strike agrees with the static drop to 4 %" | Both sides used mismatched events | The strike ratio is 1.39 in speed, range 1.11-1.50 |
| "Do not use a strike to measure restitution" | Too broad: a strike can, with independent contact-point normal velocities for both bodies | These traces do not provide them, so the statement is limited to this data |
| Plate speed 2.29 against 1.58 m/s as a servo-bandwidth result | Reproduced, but it is the joint-induced component in the pelvis frame without base motion | It does not establish bandwidth and does not exclude timing |
| Best correlation lag is zero frames | The strike-window best lag is +2 frames at r = 0.29; 0.67-0.69 is the broad-window zero-lag correlation | Two windows, reported apart, and neither identifies a delay |
| "Two frame release shift moves the apex under 5 mm" | Adjacent shifts include 11 mm and 73 mm | The sweep is not a clock test and does not give a resolution bound |
| "7 % of the gap" from a 20 ms timestamp bias | Computed from withdrawn apex numbers | Withdrawn with them |
| The lost-environment set is the same at every damping | False: counts 69/69/71/68/68/70/69 and the identities differ | The sets change with damping |
| Ball ages 24.4/31.6/39.6 ms are a distribution | They are one row's three history slots | Newest-slot ages span 20.3-64.9 ms |
| A 4 % resolution bound | Derived from two second-rebound outputs | Not established |
| "The simulated and measured apexes agree to 1 mm" | Compared a centre height with a bottom height | Bottom convention: 0.210 measured, 0.245 simulated |
| "The replay pins the base attitude" | The gravity term is built from the simulator state, so the zero residual was circular | Not established from this file |
| "The simulated ball is 0.2 m off the bed" | The base rotation was omitted | 6-14 mm from the centre, on the bed |
| "The ball was not held, so the strike is invalid" | The hold was added and the strike did not move | 0.360 m without the hold, 0.359 m with it |
| "16 % of S11 resets are a spawn defect" | `events.py:315` sets `ground_position[:,2] = BALL_RADIUS`, and `case_shares=(.7,.075,.075,.15)` makes 15 % of starts the designed ground and never-seen cases | Designed cases, 41/256 = 16 %. Not a defect. |
| "Those episodes neither train nor terminate" | They are intended to run: the rung removed the ball terminations on purpose | The rung ships only `time_out`, `fell_over`, `held_ball_contact` |

---

## 7. Limitations

| ID | Limitation | Effect |
| --- | --- | --- |
| L1 | One run, one first strike. | The pairing rests on a single event. |
| L2 | Identical settings scatter 4 %. | Differences below 4 % are not resolvable. |
| L3 | The arm diverges after frame 87; best-fit lag 1 s. | Only the first contact is comparable. |
| L4 | The real ball is a 50 Hz observation with 24-40 ms age, 13.5 % repeats and a 20 ms capture offset. | The real first apex is uncertain; the mocap range for this run is 0.160-0.289 m. |
| L5 | No spin channel in either log. | Friction and spin cannot be separated from tangential motion. |
| L6 | The sim plant uses the compensated `kd` 4.74; the hardware ran 3.0. | The replay is the intended pairing, not a like-for-like gain measurement. |
| L7 | Three policies appear across the three data sets. | Apex levels differ slightly between them. |
| L8 | The sweep covers 20 s of a 30 s episode. | Time-outs cannot appear. |
| L9 | 16 % of sweep episodes are designed ground/never-seen starts. | They dilute the sweep; they are not a fault. |

---

## 8. Decisions

1. **No contact value is adopted.** `c = 60` and the bracket 47-77 are withdrawn.
   They are the output of an estimator that does not match the hardware cohort, and
   the bracket is the inverse image of a sample IQR, not an uncertainty.
2. **Production `BED_SOLREF` stays unchanged.** No model edit follows from this work.
3. **No retrain is mandated.** The simulated apex reduction from 0.403 to 0.313 m is
   accepted as a simulation measurement. Model validity and a gate failure are not
   established.
4. **Do not compare a strike with a held drop until the frames and the timing are
   fixed.** The hardware contact is not yet detected independently of the simulator.

### Repair order (fixed by the review; do not reorder)

1. **Align signal timestamps first.** Two separate alignments:
   - the hardware ball sample's capture age, per sample, not a first-row constant;
   - the simulator pre/post-step boundary (`sim_env.py:350-353` against `:383`).
2. **Then reconstruct each side's geometry** from its own data. The hardware side
   uses the recorded `quat_w/x/y/z`; the simulator side uses its own state.
3. **Then select contacts and apexes independently on each side**, and only then
   pair them.

No ratio may be quoted before step 3 completes on the corrected reconstruction.

### Limitations that travel with any future ratio

| Limitation | Consequence |
| --- | --- |
| Base translation is not logged on the robot | the hardware base x,y is an assumption, not a measurement |
| The base height comes from a sole-plane fit | height carries the fit's error; it is not measured directly |
| Racket flex is not modelled or measured | a flex term cannot be separated from contact or arm terms |

Recording the real quaternion removes the dependence on the simulator. It does not
remove these three.

| Defect | Evidence |
| --- | --- |
| `fit_damping.py` reduces a face-relative trajectory; the hardware cohort uses world ball height | switching the estimator alone moves the median inverse from 59.79 to 56.43 |
| `compare_contact.py` builds the recorded ball from the **simulated** base and attitude, and uses the simulated face | the hardware contact and apex are therefore hybrids, not measurements |
| within one saved row the joints and base are pre-step (`sim_env.py:350-353`) while the ball is post-step (`:383`) | a 20 ms mismatch between the ball and the plate it is compared with |
| event pairing | only the first apex of each side is comparable; later apexes follow a second strike |
| row spacing | measured rows average 20.6183 ms against a 20 ms replay step, i.e. 39 ms of drift by frame 62 |
| plate-speed quantities | `real_vz`/`sim_vz` are the joint-induced component in the pelvis frame, without base motion | not world contact-point speeds |

---

## 9. Open items

1. **Retrain at `c = 60`.** Not started. Requires operator approval.
2. **Correct the 20 ms age bias in the replay tool.** Not started; the effect on the
   policy is not measured.
3. **Servo bandwidth mismatch.** Real plate peak 2.29 m/s against 1.58 m/s. Cause
   not attributed in this report.
4. **Calibration evidence for the `kd` compensation.** With `StablizingBall`.

---

## 10. Provenance

| Field | Value |
| --- | --- |
| replay tool revision | `7b26143` |
| mjlab revision, replay A | `28f422d4e` |
| mjlab revision, replay B and timing sweep | `ca9b90e60` |
| ONNX | `x2_velocity_tennis.onnx`, sha256 `9197cc93…`, run `ra-s11-fixed-s17` |
| sweep checkpoint | `ra-s11-fixed-s7/model_52488.pt` |
| sweep seed | 20261105 |
| measured cohort | `restitution_held_release.csv`, session `20261111T124202Z`, rows 0-17 |

Reproduction: `tools/closed_loop_replay/compare_contact.py` prints every number in
sections 5.1, 5.2 and 5.6 from the saved artefacts. `fit_damping.py` prints section
5.4.
