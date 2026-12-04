# Report — racket restitution map, measured on the held racket

- Date: 2026-11-12 (+08).
- Repository: `/home/agiuser/projects/x2_docker`, branch `fxy/test/flow-runner`.
- Scope: measurement. One racket, one ball, one robot (`.234`), one arm pose. **Not** a policy result.
- Status: the spatial map is **measured**. The simulator is **not** changed by this report.
  `BED_SOLREF` is unchanged.

## 1. Question

The tennis policy juggles in simulation and fails on the robot. The simulated string-bed
contact returns a single restitution at every point and every speed. Does the real held racket
do that?

The previous report (`REPORT-racket-contact-restitution.md`, 2026-11-11) measured one number,
`e = 0.39`, over 34 drops at unknown contact positions. It also established two facts that this
report uses: the free racket returns 0.87, and a single value cannot show where the ball hit.

## 2. Answer

No. The held racket has a strong spatial structure. At an impact speed of 2.85 m/s:

| area | e |
|---|---|
| long axis, proximal (throat) | **0.60** |
| centre | **0.46** |
| short axis, both sides | **0.22** |
| long axis, distal (tip) | **0.01** |

The tip returns almost nothing. The throat is the most elastic point. The gradient along the
shaft is monotone, and the across-face value saturates at about 0.22 beyond 5 cm from the centre.

## 3. Method

### 3.1 Data

| session | robot run | rows | ring capacity | session | kept |
|---|---|---:|---:|---:|---:|
| A | `20261112T131059Z` | 2 500 | 2 500 | 237 s | 21 % |
| B | `20261112T135407Z` | 2 500 | 2 500 | 260 s | 19 % |
| **C** | **`20261112T141830Z`** | **14 177** | **30 000** | **292 s** | **97 %** |

Session C is the measurement. A and B supply the impact-speed dependence only, because their
ring truncated them (section 8). Session C holds 51 drops at the operator's threshold, 49 of them with a
contact and a rebound, and 48 usable.

The operator aimed at five areas in five consecutive blocks, ten drops each: the centre, the two
ends of the rim along the shaft, and the two ends along the short axis. He released the ball by
hand from a nominal 0.4 m; the actual height is measured per drop and never assumed.

The robot stood still and held the arm with the standing lane (mode 5, `a`+`3`). The arm gains
are the tennis lane's gains: kp 50 / kd 3.0 on shoulder and elbow, 20 / 2.0 on the wrists. The
measured restitution therefore includes the arm's compliance. It does not describe a free
racket.

### 3.2 Frames

The plate pose comes from the forward kinematics of the logged joint angles, composed with the
pelvis pose from the motion capture. The pelvis attitude is

    R_pelvis = R_body . R_bp^T ,  R_bp = Rz(yaw) . Ry(pitch) . Rx(roll)

with the stored body-to-pelvis rotation `(-9.135, -13.834, 101.079) deg` and offset
`(0.0240, 0.0028, 0.0242) m`. This is the inverse of the transform the controller applies to the
ball, `M = R_bp . R_body^T`.

The inverse convention `R_body . R_bp` was rejected by measurement, not by argument: it puts a
ball resting on the bed **1.14 m** from the bed centre in the pelvis frame, where the convention
above gives **0.125 m**.

Contact coordinates are read in the bed frame: `x` along the shaft toward the tip, `y` across the
face. The bed is 0.157 m by 0.117 m half-extents.

### 3.3 Counting drops and contacts

A drop is a release, so the segmentation uses the lift:

1. Keep the ball only while it is within 1.0 m of the plate centre.
2. Mark every sample more than 0.30 m above the plate.
3. Take the peak of each excursion as the release.
4. Take the first local minimum below `peak - 0.05 m` as the contact.
5. Take the first local maximum after that contact as the rebound apex.

This counts 51 drops for session C. The count is stable between 49 and 53 for thresholds from
0.25 m to 0.40 m, so it does not depend on the threshold.

### 3.4 Restitution

Restitution comes from heights along the plate normal, never from a velocity ratio:

    e = sqrt( (h_apex_after - h_c) / (h_release - h_c) )

`h_c` is the contact datum, measured from the ball at rest on the plate in the same log. For
session C, `h_c = +0.0044 m`. The release height gives the impact speed,
`v_in = sqrt(2 g (h_release - h_c))`.

A 2 mm error in the apex gives 0.005 in `e` at these drop heights. The apex is fitted to a
three-point parabola, and the mocap delivered the ball at about 20 Hz in this session.

### 3.5 Validity rules

- Reject `e > 1`. A passive contact cannot add energy. Such a point is the operator's hand
  lifting the ball inside the rebound window.
- Reject a contact outside 0.17 m of the bed centre.
- Report a median with the interquartile range and the full range. Do not report a mean.

One drop of 49 failed these rules.

## 4. Results

### 4.1 Per area, session C

All five areas were struck at the same impact speed. The comparison is therefore direct and does
not need a speed correction.

| area | n | x (m) | y (m) | e median | IQR | range | v_in (m/s) |
|---|---:|---:|---:|---:|---|---|---:|
| long axis, proximal (throat) | 10 | -0.133 | -0.018 | **0.60** | 0.59-0.61 | 0.57-0.62 | 2.90 |
| centre | 9 | -0.030 | +0.002 | **0.46** | 0.44-0.47 | 0.40-0.47 | 2.85 |
| short axis, -y rim | 11 | -0.015 | -0.100 | **0.22** | 0.17-0.29 | 0.00-0.38 | 2.90 |
| short axis, +y | 8 | -0.013 | +0.054 | **0.22** | 0.13-0.26 | 0.00-0.38 | 2.92 |
| long axis, distal (tip) | 10 | +0.105 | -0.015 | **0.01** | 0.00-0.12 | 0.00-0.19 | 2.85 |

### 4.2 The pattern

- **Along the shaft the gradient is monotone.** It runs from 0.60 at the throat, through 0.46 at
  the centre, to 0.01 at the tip. The energy ratio between the two ends is 3 600.
- **Across the face the value falls fast and then stops falling.** It is 0.46 at the centre,
  already 0.22 at 5.4 cm, and still 0.22 at 10 cm. Both sides agree, so the across-face term is
  symmetric.
- **The tip does not bounce.** Six of its ten drops rebound less than 1 mm above the plate.

### 4.3 Repeatability

The two elastic areas repeat well. The dead areas do not.

| area | spread of `e` |
|---|---|
| throat | +-0.02 |
| centre | +-0.03 |
| short axis | +-0.10 |
| tip | +-0.10 |

### 4.4 Impact-speed dependence

Sessions A and B supply the speed range, 0.34 to 2.95 m/s, with 48 contacts:

    e = 0.541 - 0.131 v_n                     n = 48, rms 0.212
        (+-0.068) (+-0.032)

With the contact point included:

    e = 0.589 - 0.144 v_n - 1.166 x + 0.110 y   n = 48, rms 0.200
        (+-0.074) (+-0.031) (+-0.503)  (+-0.486)

The `x` term is determined (t = -2.3). The `y` term is not determined by those two sessions
(t = 0.2), but session C measures it directly in section 4.1.

But do not use the speed term. Two checks, run after this report was first written, weaken it.

- **Position was not controlled.** In sessions A and B the impact speed correlates with the
  distance from the centre, `corr(v, |x|) = -0.33`: the fast drops landed near the centre and the
  slow ones away from it. Inside `|x| < 0.06` and `|y| < 0.06` (n = 9) the slope is
  `+0.047 +- 0.067`, which is not distinguishable from zero.
- **The two sessions are not one hardware state.** Inside that centre box, sessions A and B return
  0.00 / 0.00 / 0.30 / 0.35 at 2.2 to 3.0 m/s, where session C returns 0.40 to 0.47 at the same
  speed. The racket was adjusted by hand during the day and the time of that adjustment is not
  recorded. So A and B may describe a differently aligned racket, and the difference between them
  and C is larger than any speed effect.

The speed dependence is **unestablished**. Nothing in sections 2, 4.1 or 6.1
depends on it.

## 5. Checks

### 5.1 The dead tip is the string bed, not the rim

A rim strike deflects the ball sideways. The horizontal displacement after each tip contact is
0.02 to 0.07 m, the same as after a centre contact. The ball therefore lands on the strings and
loses its energy there.

### 5.2 The two sessions agree on the mid-face region

Session B's mid-face contacts (y about +0.05) returned 0.30 at 2.85 m/s. Session C's +y point at
y = +0.054 returns 0.22. The two sessions agree on that region.

This also corrects an earlier reading. The 0.30 block of session B was reported as "centre". It
was mid-face. The true centre returns 0.46.

### 5.3 The plate height offset

The measured contact datum puts the FK bed face **29 mm above the real string plane**. The
previous report found 50 to 65 mm at the standing pose. The offset is consistent in sign and
close in size. It affects every chain-based ball height, and it does not affect `e`, because `e`
uses heights measured from the same datum.

### 5.4 The frame offset does not bias the ordering

The measured position of a ball resting on the bed is 0.125 m from the FK bed centre. Part of
that is placement, part may be a frame offset of order 8 cm. A constant offset moves every area
label by the same amount. It does not change the order of the measured restitutions, and it does
not change any `e` in section 4.1.

The areas in section 4.1 are labelled by the operator's aim, not by the measured distance from
the true centre.

## 6. What this changes

### 6.1 For the simulator

The shipped contact returns about `e = 0.55` at every point. Against this measurement:

| area | measured | simulator | simulator / measured |
|---|---:|---:|---:|
| throat | 0.60 | 0.55 | 0.92 |
| centre | 0.46 | 0.55 | 1.20 |
| short axis | 0.22 | 0.55 | 2.5 |
| tip | 0.01 | 0.55 | 55, so the simulator returns a clean bounce where the robot returns none |

The error is not a constant. It is a shape. One `solref` pair cannot represent this map.

**A uniform local contact does not give a uniform held-system restitution.** A one-drop CPU smoke
of the five-region fixture (2026-11-12 18:23 UTC, Warp on CPU, carry policy, vendor gains,
median-speed releases, **not** a matched baseline) returns **0.68 / 0.59 / 0.50 / 0.57 / 0.39** for
throat / centre / -y / +y / tip with the shipped uniform band. So the coupled system produces a
spatial span of about 0.29 with the contact parameter held identical, and the ordering already
matches the measurement. This smoke does **not** isolate the cause: the lever arm, the pose
dependence of the finite-gain PD loop, and the per-region release geometry all move together.

The real defect in the table above is different, and it is not a category error. The `0.55` column
is itself a **held-system** value, measured in an earlier fixture at one contact position and four
drop heights (see the provenance paragraph below). Comparing one held-system region against five
measured regions is the error. A region-resolved held-system baseline from the same protocol is
what the table needs, and that is the matched-baseline step. Until it exists the per-area ratios
are indicative only.

The fitting target that follows from this is the full coupled system, not a local coefficient: the
objective is `e_sim(theta) = e_real` at the matched protocol, and its increment form is the same
equation. Reporting the fitted `theta` as a material property is what would be wrong.

**Where the simulator value comes from.** It is not the value the constant is documented
against. `tennis_constants.py` records the fit to a colleague's rebounds (0.17, 0.23, 0.31,
0.42 m from drops of 0.20 to 0.50 m), which imply `e = 0.88` to `0.92`. The simulated held arm at
the shipped gains returns 0.545 to 0.547 over 0.50 and 0.90 m drop heights
(`x2_tennis_sim_restitution_review_20261111.md`, revision re-check). A plane contact with the same
solref returns 0.895 in a separate probe, so the 0.895 against 0.545 gap is consistent with the arm
being the difference. That probe used a plane, not the racket geometry, so treat the attribution as
strongly indicated and not as a measurement of the racket alone.

Two further properties of the simulated value matter for any refit. It is **flat in impact
speed**: 0.5389 / 0.5469 / 0.5448 for drops of 0.50 / 0.70 / 0.90 m, which is 3.1 to 4.2 m/s.
That is consistent with an ideal linear contact, where `e` depends on the damping ratio and not on
the incoming speed. Do not read this as a mismatch, because section 4.4 shows that the robot's own
speed dependence is unestablished. And the simulated value sits only 1.18 times above the measured
centre.
If the real arm absorbs more energy than the simulated arm, then a bed fitted to reproduce 0.46
must be softer than the real strings. The fitted map is therefore an output-matching value, not a
material property, and it must not be reused for a free racket or different arm gains.

### 6.2 For the policy

The contact point decides whether the ball returns at all. A tip contact removes the ball. A
throat contact returns 0.60, which is more than the centre.

This gives a concrete target for a contact-point reward: the policy should aim at the centre to
throat band, and avoid the last 5 cm at the tip.

### 6.3 For the previous report

`REPORT-racket-contact-restitution.md` stands on its two measurements: 0.87 free and 0.39 held.
Its single held number is now known to be an average over unrecorded positions, and its
statement "the shipped bed model is correct, do not change `BED_SOLREF`" applies to the centre and
throat only.

## 7. Limitations

- **One session.** 48 drops, one operator aiming by eye, one ball, one racket, one arm pose.
- **Small samples per area.** 8 to 11 drops. The interquartile ranges in section 4.1 are the
  honest uncertainty.
- **The +y point is not on the rim.** It landed 5.4 cm from the centre, where the -y point
  landed 10 cm. The two short-axis rows are therefore not a symmetric pair. Both returned 0.22,
  which is why the across-face term is read as saturated and not as linear.
- **Not measured:** the tip beyond x = +0.12; the four corners; any dependence on the arm gains;
  any dependence on the ball's spin or horizontal speed; the simulator under this protocol.
- **The arm is holding.** These numbers describe the held racket with the tennis lane's gains.
  They do not describe a free racket (0.87) and they do not describe a different grip.

## 8. Logging defect found during this measurement

The controller keeps the evidence samples in a ring buffer in memory and writes the CSV only at
shutdown. The ring holds 2 500 samples at the 20 ms record interval, which is 50 s. Any longer
session loses its start silently.

Sessions A and B lost 79 % and 81 % of their data this way. Session C kept 97 % because the
operator raised the ring.

Fix, applied on the robot only:

    evidence:
      ring_buffer_s: 60.0     # was 5.0

Capacity is `ring_buffer_s / control_period_s` with `control_period_s = 1/publish_hz = 0.002 s`,
so `60.0` gives 30 000 rows, which is 600 s at 50 Hz. No rebuild is needed; it is a YAML value.

Two open items:

1. The **repository copy still holds `5.0`**. The next deploy from the source tree will restore
   the 50 s ring.
2. Nothing warns that a log is truncated. A guard should compare the first row's `t_mono` with
   zero and refuse to report counts when the log is short.

## 9. Artefacts

| path | content |
|---|---|
| `~/data/robot234_runs/20261112T141830Z/` | session C: `samples_*.csv` (102 MB), manifest, events |
| `~/data/robot234_runs/20261112T131059Z/`, `.../135407Z/` | sessions A and B |
| `~/data/robot234_runs/_step1_review/racket_calib/` | analysis bundle |
| `drops.py` | frame chain: pelvis from the mocap, plate from the FK |
| `drops_by_peak.py` | drop segmentation by lift peak |
| `area_map.py` | one restitution per drop, and the five-area grouping |
| `improve_fit.py`, `position_fit.py` | contact extraction and the joint fits |
| `report_numbers.py` | every number in this report |
| `RESULTS-drops.md` | working notes, including the frame-convention check |

Reproduce:

    cd ~/data/robot234_runs/_step1_review/racket_calib
    /home/agiuser/projects/mjlab/.venv/bin/python report_numbers.py

## 10. Next steps

Not authorised yet; recorded in order of value per hour:

1. **Mirror `ring_buffer_s: 60.0` into the repository**, so a redeploy cannot undo the fix. Also
   add the truncation guard.
2. **Run the same protocol in the simulator** at the same pose and gains. Without it, section 6.1
   compares the robot with the *shipped* contact, not with a measured one.
3. **Extend the map to the corners and the outer tip.** Four areas, ten drops each.
4. **Repeat one area at two arm poses.** This separates the string bed from the arm's compliance.

A contact model that can represent this map needs a spatial term. The two candidate forms are a
lookup over the bed and an analytic falloff from a sweet spot to the rim. The measurement in this
report can size either.
