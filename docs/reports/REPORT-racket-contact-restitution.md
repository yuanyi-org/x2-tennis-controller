# Report — racket contact restitution, measured on the real racket and on the robot

- Date: 2026-11-11 (+08).
- Repository: `/home/agiuser/projects/x2_docker`, branch `fxy/test/flow-runner`.
- Scope: software and measurement. One racket, one ball, one robot (`.234`). **Not** a policy result.
- Status: measured. The bed model is **validated, not changed**. The arm's share is measured; the
  simulator's share is **not yet measured** with the same protocol.
- Update 2026-11-12: the single held value below is an average over unrecorded contact positions.
  The spatial map is now measured in
  [`REPORT-racket-restitution-map.md`](REPORT-racket-restitution-map.md): 0.60 at the throat, 0.46 at
  the centre, 0.22 across the face, 0.01 at the tip. Read this report with that one.

## 1. Question

The tennis policy juggles in simulation and fails on the robot. A closed-loop replay of the
best hardware run showed the simulated ball bouncing about **1.5x higher** than the real ball
(sim apex 349-367 mm against real 203-288 mm). The open question was whether the simulated
string-bed contact is too elastic.

## 2. Method

Two motion-capture sessions (`tools/mocap_logger.py`, ball body `Tennis_10MK`, ~100 Hz, one
`CLOCK_MONOTONIC_RAW` receipt clock). The ball was dropped onto the racket repeatedly:

| session | racket mounted on | tracked bodies |
| --- | --- | --- |
| `20261111T124202Z` | the robot, standing lane (`a`+`3`) | `robot-234`, `Tennis_10MK` only (`nbodies` = 2 in every frame) |
| `20261111T125848Z` | a rigid box | `robot-234`, `Tennis_10MK` only |

**No racket rigid body was tracked.** The racket's motion is not measurable in either session: in
the robot session it can only be inferred from the 31 joint angles through
`tools/racket_chain.json` (which puts the plate face at 1.0775 m, see section 6), and in the box
session the racket is assumed rigid and static.

The robot ran the juggling gains during the measurement: kp 50 / kd 3.0 on shoulder pitch, roll,
yaw and elbow, 20 / 2.0 on the three wrists. The standing lane and the tennis lane publish
identical gains (max difference 0.0 over all 31 joints in the same log), so 0.39 is the
juggling configuration. Only a 0.49 s engagement blend differs, which starts from the
joint-default values 30/20/20/50/50/20/20 with kd 1.0.

Restitution from the ballistic arcs, one value per bounce:

```
e = sqrt( (z_apex_after - z_impact) / (z_apex_before - z_impact) )
```

`tools/mocap_restitution.py` reproduces every number below. The bed must be given explicitly:
the auto-detected value is only valid when the ball is resting at the *end* of the log, which is
true for the box session and **false** for the robot session, where it returns a wrong 1.1095 m.

```
python3 tools/mocap_restitution.py --session ~/data/mocap_probe/20261111T124202Z --bed 1.0245 --band 0.06
python3 tools/mocap_restitution.py --session ~/data/mocap_probe/20261111T125848Z --bed 0.8652 --band 0.06
```

The bed comes from the resting ball in each session: 1.058 - 0.0335 = 1.0245 m on the robot,
0.8986 - 0.0335 = 0.8652 m on the box.

**Sampler bias, bounded.** One sample per 10 ms cannot resolve a 4-6 ms contact, and the analyser
smooths `z` over 3 samples (~30 ms) before it picks the impact minimum, so the minimum is always
sampled above the true one. A synthetic bounce (ideal instantaneous contact, 100 Hz sampling, 4 mm
noise, 300 random phases) puts the net bias at **-0.005 at e = 0.87 and -0.020 at e = 0.43** for
the measured impact speeds, and at most -0.034 at the juggling speed of 2.5 m/s. The bias is
negative, it grows as `e` falls, and the 3-sample smoothing *reduces* it (without smoothing the
same test reads 0.402 for a true 0.43). A real contact is flatter than the ideal one, so these
are upper bounds. Corrected, the two results become e ~ 0.875 free-standing and e ~ 0.41 on the
robot: the conclusion does not move.

**Do not use the velocity ratio on this data.** A 100 Hz feed holds 0-1 samples inside a 4-6 ms
contact, so a line fitted over "the 40 ms after the impact" averages the compression phase with
the release and biases `v_out` low. That estimator returned 0.53 for the free racket where the
heights give 0.87. The earlier 0.34 for the robot-held racket happened to agree with the heights
(0.39), but only by accident.

## 3. Results

| system | n | **e median** | IQR | energy ratio `e²` |
| --- | ---: | ---: | ---: | ---: |
| racket free on a rigid box | 25 | **0.87** | 0.86-0.88 | **0.76** |
| racket held by the robot | 34 | **0.39** | 0.28-0.46 | 0.15 |
| ball on the floor (this session) | 4 | 0.72 | 0.63-0.74 | 0.52 |

The free-racket energy ratio **0.76 reproduces the 0.767 already recorded** in the operator video
measurement quoted by `tennis_constants.py`. Two independent methods and two sessions agree, so
the racket itself is ordinary.

The robot-held racket returns **0.39**, and its spread (0.28-0.46) is much wider than the
free racket's (0.86-0.88). The arm therefore contributes most of the variance as well as most of
the loss.

## 4. What this changes

1. **The shipped bed model is correct. Do not change `BED_SOLREF`.**
   `tennis_constants.py` fits `BED_SOLREF = (-100000.0, -22.0)` to rebounds implying `e ≈ 0.89`.
   The measurement gives 0.87 on the free racket. The earlier plan to damp the bed to
   `e = 0.40` would have encoded the *arm's* loss inside the *plate's* contact, which is wrong:
   the bed would then be wrong whenever the racket is held differently, and the arm would stay
   unmodelled.
2. **The gap sits in the arm.** The racket drops from 0.87 to 0.39 when the robot holds it. The
   arm removes roughly half the ball's speed in a 5 ms impact, at the same gains the tennis lane
   uses, so this is the juggling configuration.
3. **The simulator's share is not known yet.** The closed-loop replay gives `e ≈ 0.72`, but that
   number comes from a moving racket and the biased velocity estimator, so it is **not
   comparable** with the 0.39 above. A static-racket drop in the simulator, analysed with
   `tools/mocap_restitution.py`, is the missing measurement.

## 5. Next step, in order

1. Run the same drop protocol **in the simulator**: hold the right arm at the carry pose with the
   exported kp/kd, seed the ball 0.9 m above the bed, and measure the rebound. Then the sim and
   the robot are compared like for like.
2. If the simulated `e` is near 0.85, the simulator is missing the arm's impact compliance.
   Candidate controls, in order of physical meaning: the right arm's `armature` and joint
   friction, the `kp`/`kd` of the racket-holding joints, and the compliance of the racket mount.
   A lumped "effective bed" that reproduces 0.39 is a fallback, not a model: it is valid only for
   this racket, this grip and these gains.
3. If the simulated `e` is near 0.39, the contact is already right and the apex gap has another
   cause — most likely the racket's velocity at the contact instant, which the replay showed to
   be `+0.6 m/s` in the sim against `−0.5 … +0.6` on the robot.

## 6. Side finding, unverified

The racket chain (`tools/racket_chain.json`) puts the plate face at **1.0775 m** in the standing
pose, with a 2.5 deg tilt. The ball rests with its centre at **1.058 m**, so the real bed is about
1.00-1.02 m: **50-65 mm below the chain's face**. Either the chain or the racket mount is off by
that amount, or the arm holds a steady-state error of about 2 deg at the wrist. This does not
change `e`, but it shifts any chain-based ball gap by that amount. The sim-versus-real *joint and
racket position* comparison is unaffected, because both sides used the same chain.

## 7. Artefacts

| path | content |
| --- | --- |
| `~/data/mocap_probe/20261111T124202Z/` | racket on the robot, 90 s |
| `~/data/mocap_probe/20261111T125848Z/` | racket on a rigid box, 90 s, bed height from the resting ball |
| `tools/mocap_restitution.py` | the analyser used for every number here |
| `~/data/robot234_runs/20261111T115236Z/closed_loop_replay/` | the replay that exposed the apex gap |

## 8. Limitations

- One racket, one ball, one robot, one day. No repeat at a different site or with a different grip.
- Impact speed 2.7-4.4 m/s in the free-racket session against ~2.5 m/s in juggling. A tennis ball's
  restitution falls with speed, so the juggling-relevant `e` is probably slightly higher than 0.87.
- The robot-held session's ball was lifted and released by hand, so the release height varies and
  the racket may have been slightly moving.
- The ball's spin is not measured. An oblique impact on a tilted bed exchanges spin, so a part of
  the robot-held spread may be spin, not arm compliance.
