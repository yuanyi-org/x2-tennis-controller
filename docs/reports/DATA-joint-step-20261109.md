# Data record — X2 right-arm joint step test, run `20261109T033956Z`

A record of what was collected, where it is, and what the plots show. No interpretation.

**Basis for the inertia used in any simulator comparison:** the joints were stepped at the carry pose
with the tennis racket attached, so the comparison model is the tennis scene with the racket welded on,
not the bare robot. Mass-matrix diagonals at that pose, read from a built scene (mjlab commit
`428124ed1`, `src/mjlab/asset_zoo/robots/agibot_x2/right_arm_measured.py` reports them): right shoulder
pitch **0.2357** kg m2 (0.1851 bare), right shoulder roll **0.2333**, right wrist yaw **0.0440**
(0.0060 bare), right wrist pitch **0.0396** (0.0055 bare). `wrist_yaw` is a PFP-59 group in mjlab, not
PFP-41. Right shoulder yaw **0.0870**, elbow **0.0630**, wrist roll **0.0052**. The racket is nearly all
shoulder: the elbow diagonal is 0.0630 against 0.0628 bare, and `wrist_roll` is 0.0052 against 0.0440 at
`wrist_yaw` because the racket lies along the roll axis — those two rows are not comparable.

## 1. Session

| item | value |
| --- | --- |
| robot | `agi@172.21.204.234`, aarch64 |
| tool | `tools/joint_step_test.py`, md5 `7b9a7d5c776043bfabb7a70f750ead63` |
| run directory | `/home/agi/data/joint_step/20261109T033956Z/` on the robot |
| directory stamp | `20261109T033956Z` = 03:39:56 UTC = **11:39:56 (+08)**, 2026-11-09 |
| files written | 11:48 (+08) |
| vendor state | `Develop_MC`, status `IN_READY` |
| controller | stopped; the tool was the only publisher on the four command topics |
| config | `x2_tennis_hardware.yaml` from release `x2-policy-tennis-20261108-s11-carry-2780c88` |
| pose | carry pose (`joint_default.pose`, 31 joints) |
| joints tested | all seven right-arm joints, one block each, in this order: shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_yaw, wrist_pitch, wrist_roll |
| amplitudes per joint | −0.5, +0.5, −1, +1, −3, +3, −10, +10 deg |
| hold | 3.0 s out, 3.0 s back |
| ramp that started the run | minimum-jerk, 3.0 s, from DAMPING to the carry pose |
| gains in STEP mode | shoulder and elbow `kp 50 / kd 3`, wrist `kp 20 / kd 2` on the tested joint; vendor RL gains on the other 30 joints |
| commanded rate | 500 Hz |
| end | `ended: signal` — the operator stopped it after the last block |
| messages handled | 271 721 state messages, 231 302 command messages |

Two earlier runs from the same session are on the robot and are **not** analysed:

| run | span (files) | joint | notes on their own contents |
| --- | --- | --- | --- |
| `20261109T032540Z` | 2.9 MB, 5 205 state messages, modes `damping`, `joint_default` | none | stopped before any STEP block; `steps.csv` empty |
| `20261109T033213Z` | 1.5 MB, 2 616 state messages, `modes_seen` empty | none | stopped during startup |

## 2. Files in the run directory (robot), 149 MB total

| file | size | rows | content |
| --- | --- | --- | --- |
| `states.csv` | 155 052 896 B | 271 721 | 94 columns: `t_mono`, 31 × `pos:<joint>`, 31 × `vel:<joint>`, 31 × `eff:<joint>`; one row per received `JointStateArray`, so a row fills only the group that arrived and the other columns stay empty |
| `commands.csv` | 596 053 B | 8 945 | `t_rel, mode, phase, joint, target, kp, kd, amplitude_deg`; one row per ~52 ms (about 19 Hz) |
| `events.csv` | 10 924 B | 158 | `t_rel, mode, text`; every key press, mode change, sequence boundary and settling note |
| `steps.csv` | 9 765 B | 56 | per-step measurement written by the tool |
| `summary.txt` | 7 909 B | — | the same table as text |
| `meta.json` | 2 303 B | — | config path, amplitude list, settle and ramp times, rate, per-joint gains, modes seen, menu, message counts, `ended` |

Measured rates and coverage in `states.csv`:

- total span 517.1 s; row interval median 1.9 ms over all groups;
- right-arm joints: **69 830 samples each, 10.0 ms median interval** (about 135 Hz);
- `eff:` columns for the right arm are populated; largest absolute value 12.18 Nm
  (`right_shoulder_pitch_joint`);
- left-arm and leg columns are populated at their own group rates and were not analysed.

Known defects in these files, as written:

1. `steps.csv` and `summary.txt` attribute **every** step window to the joint selected last
   (`right_wrist_roll_joint`), so their 56 rows do not describe the seven blocks. Fixed in the tool
   after this run; the raw files were not rewritten.
2. `states.csv` carries only `t_mono`. Its origin precedes `commands.csv`'s `t_rel` by about 7.4 s,
   because the subscriptions start before `t_start` is taken. Rows in later runs also carry `t_rel`.
3. The tool logged commands at about 19 Hz, so a recorded command edge can be up to 52 ms later than
   the edge it records.

## 3. Local copies (this laptop)

Fetched with `ssh … 'tar czf - states.csv commands.csv' > run.tgz` (6.8 MB compressed).

```
~/data/robot234_step/
├── run.tgz                      6.8 MB   compressed fetch as received
├── states.csv                   148 MB   271 721 rows, as written on the robot
├── commands.csv                 583 KB   8 945 rows, as written on the robot
├── events.csv, meta.json, steps.csv, summary.txt      as written on the robot
├── cutlist.txt                  120 B    column indices extracted from states.csv
├── arm.csv                      65 MB    the 40 columns of interest (t_mono + right arm) with empty fields left empty
├── arm_nan.csv                  77 MB    the same with empty fields as `nan`
├── arm.npz                      2.8 MB   numeric array (271 721 × 40) used by the analysis
├── fit.json                     43 KB    full output of joint_step_fit.py, per joint and per step
├── tau_exp.npz                  2.3 KB   intermediate exponential time constants (exploratory, superseded)
├── x2_right_arm_step_fit.png    111 KB   three-joint overlay figure
└── steps/                                seven per-joint figures, one panel per step
```

Per-joint figures, all 7 present, 320–407 KB each:

```
steps/steps_right_shoulder_pitch_joint.png
steps/steps_right_shoulder_roll_joint.png
steps/steps_right_shoulder_yaw_joint.png
steps/steps_right_elbow_joint.png
steps/steps_right_wrist_yaw_joint.png
steps/steps_right_wrist_pitch_joint.png
steps/steps_right_wrist_roll_joint.png
```

## 3a. A defect in the tool that this run exposed

The tool called the vendor system-state service **synchronously inside its control loop**, every 5 s,
with a 3 s deadline. The command log shows the result: **15 holes of 3.01-3.05 s** in 507 s, i.e. the
call hit its deadline every time it was attempted rather than answering in milliseconds. Every key
the operator pressed during one of those holes was read only when it ended:

| hole start | duration | next event, and its time |
| --- | --- | --- |
| 285.05 s | 3.020 s | `STEP mode on right_wrist_yaw_joint` at 288.0647 s |
| 430.07 s | 3.028 s | `menu: 1=right_shoulder_pitch, ...` at 433.0963 s |
| 440.06 s | 3.044 s | `sequence armed` at 443.0985 s |
| 500.06 s | 3.043 s | `DAMPING: stiffness 0, ...` at **503.1044 s** |

The last row is the operator's `0`: pressed during the hole, acted on 3.043 s later. Nothing was
published for the whole of each hole, so the stop latency was up to 3 s.

Fixed in `tools/joint_step_test.py` md5 `36edab5f59ba8294f428b2ac0fbeb401`: the periodic check runs
`ros2 service call` on a worker thread and the loop only reads a snapshot (worst observed poll 6 us).
The data above are **not** affected by the defect - the states are untouched, and the 3 s holes fall
between step windows - but any future run's command log should show no hole longer than one tick.

## 4. What each plot shows

`x2_right_arm_step_fit.png` — three panels, one 10 deg step each for shoulder_pitch, elbow and
wrist_roll. Normalised travel against time from each step's own 50 % crossing. Measured against the
identified second-order response. This is the figure that shows the 13.6 % residual.

`steps/steps_<joint>.png` — one figure per joint, one panel per step (12 panels when the block yields
12 usable steps). In every panel:

- dashed black: the commanded step, drawn as the change from the pre-step target;
- solid blue: the measured joint position, same zero and units;
- dotted red: the identified second-order servo, stepping at the reference edge;
- text box: onset relative to the reference edge, `t63`, 10–90 % rise, overshoot.

The x axis is time from the reference edge, with the edge placed so that the onsets of that joint's
steps centre on zero. The panel title states the commanded step and the measured travel for that
step. The figure title states the joint, `kp`, `kd`, the identified `omega_n` and `zeta`, and the
static sag.

## 5. Code used

| file | purpose |
| --- | --- |
| `tools/joint_step_test.py` | the tool that ran on the robot; also deployed at `~/xyfff/joint_step/` on `.234` |
| `tools/joint_step_fit.py` | reads `states.csv` + `commands.csv`, fits the servo per joint, writes `fit.json`, `--sim` adds the simulator column |
| `tools/plot_joint_steps.py` | writes the seven per-joint figures from a run directory plus `fit.json` |
| `tools/tests/test_joint_step_test.py` | planner, gate, logger-call and summary-window tests |
| `docs/reports/REPORT-joint-step-response.md` | the report, including the interpretation |
| `docs/reports/x2_right_arm_step_fit.png` | copy of the three-joint figure |

`joint_step_fit.py` needs `numpy` and `scipy` only. The robot has `numpy 1.26.1` and `scipy 1.8.0`;
`scipy` warns about the numpy version pair and ran.

## 6. What these data do not contain

- No torques breakdown: `effort` is recorded, but nothing states whether it is measured or
  reconstructed, and it was not used in any fit.
- No HAL-internal log: neither the system-state machine, nor the command actually applied, nor any
  interpolation the firmware may perform.
- No independent joint reference: no external encoder, no marker, no camera.
- One pose only (the carry pose). No payload. No repeat of the same block.
- No joint-level gains from the firmware side. `kp` and `kd` are only what the tool sent.
- The small steps (0.5, 1 deg) are close to the recorded position quantisation (about 3e-4 rad) and
  to the friction limit; the later analysis kept them but the fits were dominated by the 3 and 10 deg
  steps.
