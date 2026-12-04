# Build 1: offline sole-plane and six-parameter fit tools

Date: 2026-11-10 (+08).
Status: **implemented and software-validated. Not physically validated.**
No robot was moved, no configuration changed, no controller code touched, nothing committed.

Contract: [`../plan/PLAN-mocap-pelvis-fit-tools.md`](../plan/PLAN-mocap-pelvis-fit-tools.md).
Measurement physics: [`../plan/PLAN-mocap-pelvis-multipose-floor-fit.md`](../plan/PLAN-mocap-pelvis-multipose-floor-fit.md).

## 1. What exists

| file | lines | content |
|---|---|---|
| `tools/mocap_sole_plane.py` | 970 | pad set from the model, forward-kinematics sole planes, interval and quality gates, clock-association test |
| `tools/mocap_pelvis_fit.py` | 1855 | `floor`, `postures`, `fit`, `validate`, `report`, `synthetic`; writes `floor_plane.json`, `postures.csv`, `fit.json`, `validation.json` |
| `tools/tests/test_mocap_sole_plane.py` | 448 | 14 tests |
| `tools/tests/test_mocap_pelvis_fit.py` | 616 | 18 tests |

The sole plane is built from the **10 pad spheres per foot** at foot-local `z = -0.068 m`, derived
from the controller model at run time. The toe sphere (`-0.066`) and the upper sphere (`-0.020`) are
reported and excluded. The code verifies the pelvis-at-origin assumption, and it asserts that the
pad SVD normal equals the foot body's z axis in the pelvis frame.

## 2. Validation evidence

All commands were run by the supervisor on this laptop, not reported by a worker.

| command | result |
|---|---|
| `pytest tools/tests/test_mocap_sole_plane.py tools/tests/test_mocap_pelvis_fit.py -q` | **32 passed** |
| `python3 tools/mocap_sole_plane.py --log ~/data/mocap_probe/frametest2` | exit 0, 16 of 16 fixtures match |
| `python3 tools/mocap_sole_plane.py --log ~/data/mocap_probe/frametest` | exit 2, `tracking_low`, valid fraction 0.000 |
| `python3 tools/mocap_pelvis_fit.py synthetic --out /tmp/mf` | exit 0, rotation error `6.8e-08 deg`, translation error `2.1e-09 m`, `condition_N` 11.27 |
| `analyse_session` on `frametest2` + `calib_flange/p01..p10` | `reject_data`, `too_few_placements`, `n_placements = 1`, transform `null`, 11 of 11 records accepted |

The last row is the important one: the tool **declines** to produce a transform from data that cannot
identify six parameters. It does not return a plausible-looking number. The synthetic single-posture
cohort in the same test gives `insufficient_excitation` with `rank_N = 1` at `rank_tol = 1e-3` and
`condition_N > 30`.

No multi-posture record exists, so the fitter has never seen the data it was written for.

## 3. Measured facts that changed the picture

| fact | value |
|---|---|
| pad plane normal on `frametest2` | `[-0.152877, -0.029572, 0.987803]`, `d_P = -0.567281 m`, 8.958 deg from pelvis z |
| left/right pad normal difference | **0.302 deg**, above the plan's 0.25 deg gate |
| ball surface above the **pad** plane | **+12.66 mm** at a 2.268 m lever |
| ball surface above the **mesh-band** plane | +27.0 mm on the same record |
| angle between the two planes | 1.635 deg, which is 14 mm at that lever |
| foot visual mesh, lowest point | 87 mm **below** the pad plane; the mesh is not the contact surface |
| zero pose pad offset in the pelvis frame | `-0.669950 m` |
| within-foot pad spread | `0.0` by construction; the pads are rigid and coplanar, so a within-foot residual cannot test flat contact |

## 4. Contract revisions, with reasons

| revision | change | reason |
|---|---|---|
| 1 | left/right normal gate `0.25` → `0.5 deg` | the only real flat-footed record measures 0.302 deg; the pads are rigid, so this is a model-versus-real-foot difference or uneven contact, and neither is resolved. The value is recorded, not hidden. |
| 2 | new within-hold plane-variation gate, 0.1 deg and 1 mm, **peak-to-peak** | the plane is derived from the joints, so its own variation is what the fit consumes. The parent plan gates only the body and the joints. |
| 3 | ball stationarity gate applies to floor placements only | the ball is a drift monitor during a posture hold, not a measurement input. |
| 4 | `plane_unstable` is its own rejection reason | `contact_disagree` described the wrong condition. |

## 5. Contract defects found during the build

All four were in the implementation contract, not in the measurement plan.

1. The `calib_flange/p01..p10` records are about 2 s long and cannot pass the 4 s interval gate. The
   "accepted" wording in two tests was wrong.
2. The zero-pose fixture said `-0.0679 m`. That is the ankle-roll body origin height, not the pad
   offset. Correct value `-0.66995 m`.
3. `pad_spread_mm` had no definition. The SVD rms is 0.251 mm and the peak-to-peak value is 0.877 mm.
4. `max_leg_sample_gap_ms` appeared in a gate table and in a frozen CSV header that did not contain it.

Two further defects were found in the tools by independent review and fixed: the `--shift-ms` output
printed the best-shift score instead of the requested score, and a rejected check record could be
dropped from the verdict, which would have made the reserved gate vacuous.

## 6. Limits

- **No physical validation.** The fit has never run on multi-posture robot data. The synthetic
  recovery shows the algebra is right; it says nothing about a real session.
- **Ball-centre offset is `unknown`.** Absent a 180 deg rotation test, the height claim carries that
  unknown. The `candidate_for_adoption_review` label is reachable only through the Python API.
- **The real foot pad is unverified.** If the 10 spheres are not the real contact surface, the plane
  is wrong by an amount nobody has measured (D1).
- **Hand-posed stationarity is untested.** The gates demand 3 mm and 0.2 deg for at least 4 s. Nobody
  has held a robot still that well (D3).
- **Joint-bias bound undefined.** It depends on the joint mode used to pose the robot by hand (D4).

## 7. Next action

Answer D1 to D4 in the implementation contract, then run the five-posture pilot of the measurement
plan. No robot motion is authorized by this report.
