# Handover: tennis sim-to-real, state at 2026-11-23 22:55 (+08)

Session scope: the stereo/ESS ball lane, a new joint-delay measurement, four P16 lowered-carry
arms installed and flown, and two sim experiments that both returned nothing usable. Nothing was
committed. No controller code and no controller config changed in this session.

Terms follow [`docs/glossary.md`](../glossary.md): a **tick** is one controller cycle (20 ms,
50 Hz policy); a **row** is one line of `samples_<run>.csv`; a **lane** is the part of a run where
one engagement mode is active; the **tennis lane** means rows with `true_observation_width == 112`.

---

## 1. Robot state right now

`.162` (`agi@172.21.204.162`, password `1`), release **`x2-policy-x2-policy-20261123-robot162-spaced`**
is the only release on the box.

| item | value |
| --- | --- |
| active tennis ONNX | **`ac0fd660`** = `x2_velocity_tennis_lowcarry20-r11-s17.onnx` |
| previous | `d150360a` -> `96c6c1b0` -> `a7fd297f` -> `1cba1fa1` (all this session) |
| switch tool | `~/xyfff/switch_tennis_162.sh <short-name>`, prints hash before and after |
| install vs switch | installing a file never changes the active policy; only the switch tool does |

The active arm is the **jammed** one by design. It was the last of four flown tonight. The operator
flew all four P16 `r11` finals and none removed the ring:

| arm | ONNX sha256 (prefix) | operator verdict |
| --- | --- | --- |
| `lowcarry-r11-s7` (-10 cm, s7) | `a7fd297f` | still rings |
| `lowcarry-r11-s17` (-10 cm, s17) | `96c6c1b0` | no good |
| `lowcarry20-r11-s7` (-20 cm, s7) | `d150360a` | rings |
| `lowcarry20-r11-s17` (-20 cm, s17) | `ac0fd660` | flown last; sim predicts jam (47.94 of 48 N·m) |

Installed but not flown this session: `m6pose-a-s7` `c568ffae`, `m6pose-c-wyaw-kp30` `1cba1fa1`,
`p4bed30_wyaw_kp30` `88a10d9a`, `p4bed30_measuredkd` `4643aa54`,
`m6p2z_shipped` `22788b22`.

Record: `x2_controller/x2_rl_deploy_controller/config/rl_model/ACTIVE-TENNIS.md` (P16 section added).

## 2. Joint delay on `.162`: measured, and it is not 116 ms

Run `step_delay_20261123T214538`. Telemetry only: robot suspended, no controller running, three
joints, `+3 +5 +8` deg twice each, instantaneous targets. Recorded with `ros2 bag record`:
state 500 Hz, command 393 Hz, `recv - stamp` p50 0.25 ms.

| joint | to 0.05 deg | to 0.2 deg | t50 |
| --- | --- | --- | --- |
| right knee, 8 deg | **10.3 ms** | 12.4 ms | 44 ms |
| right knee, 5 deg | **11.7 ms** | 15.2 ms | 46 ms |
| right knee, 3 deg | **13.2 ms** | 18.2 ms | 47 ms |
| waist yaw, 8 deg | 17.7 ms | **23.7 ms** | 157 ms |
| waist yaw, 5 deg | 21.9 ms | **35.9 ms** | 182 ms |
| waist yaw, 3 deg | 28.9 ms | **54.8 ms** | 233 ms |

Left knee matches the right knee within 1 ms. Quote the 0.2 deg column for the waist: its pre-step
span reaches 0.110 deg because 1.5 s of settle is shorter than its own settling time.

Method, scripts, raw CSVs, figure: `~/data/robot162_step_delay_20261123/` (`REPORT.md`,
`levels.py`, `fit_delay.py`, `plot_step.py`, `step_delay_8deg.png`). Bag on the robot at
`~/xyfff/records/step_delay_20261123T214538/`.

Limits: `meas_stamp` is zero on every state message, so the encoder capture instant is unknown and
the result is **publish to observed crossing**, not firmware dead time. Sampling 2 ms, command
2.5 ms, so +-2-3 ms per value. Four edges per amplitude. One posture, suspended, no contact.

**Do not quote phase.** A hypothetical pure 10 ms delay is 21.2 deg at 5.9 Hz, but this
measurement does not establish a pure delay; the 0.05 deg crossing includes the servo's own ramp to
threshold. Do not convert t50 into phase either.

## 3. All-joint delay: the run is done, the extraction is not

The operator ran the full sweep at 22:37 with the new recorder. Data is back locally:

`~/data/robot162_jointstep_all_20261123/jointstep_20261123T223713/` — bag 627 MB, 324.8 s,
topics `/aima/hal/joint/{leg,waist,arm,head}/{state,command}`.

Tool run: `joint_step_test.py --publish --amplitudes-deg 3 5 --settle-s 2.0`, keys `d` then `A`
`sweep every joint, twice` then `A`, `q`. So expect 29-31 joints with two amplitudes each way.

**Next action, unfinished.** Two ways to get per-joint CSVs:

1. On `.162` (needs the vendor type): `python ~/xyfff/extract_joint_step.py <bag> <out>` then pull
   with `ssh ... "tar cf - <out>" | tar xf -`. The repo copies are
   `tools/robot162/extract_joint_step.py`, `tools/robot162/analyse_all_joints.py`,
   `tools/robot162/record_joint_step_162.sh`.
2. Locally, with no ROS: the bag carries its own schemas and `rosbags` is in
   `~/.cache/uv/archive-v0/*/rosbags`. This was the path in progress when the session ended.

Then `python tools/robot162/analyse_all_joints.py <extract dir>` prints one line per joint with the
0.05 deg, 0.2 deg and t50 columns and a `dirty` flag for joints whose baseline was still moving.
Nothing else is needed: the analyser is written and the method is the one in section 2.

**Done 2026-11-24 01:55 (+08), by path 2.** The local `rosbags` extraction ran on the offline robot.
31 joints, **one** amplitude (3 deg) each way, not 3 and 5. Results, gains and exclusions:
[`docs/reports/REPORT-joint-latency-162-20261124.md`](../reports/REPORT-joint-latency-162-20261124.md).
Data: `~/data/robot162_jointstep_all_20261123/extract_local/`. The analyser also needed a fix: it
scored the pose ramp and the release as steps, which changed the median for 18 of 31 joints.

## 4. ESS lane: in-play accuracy is good, identity after stop is not

Bag `20261123T204622`, analysed by the ESS session
(`~/data/robot162_runs/rec_20261123T204622/analysis/REPORT.md`):

- During tennis: **53 mm median, 77 mm p90** off the mocap ball, n = 1056, **0 above 0.40 m**.
  Median signed range error +4 mm; the residual is transverse, 46 mm.
- After the stop: 60 of 62 above 0.40 m. The detector accepts a yellow marking on a black case.
  `reason=ok` is emitted on known wrong points (#1383, #1444, #1533).
- Rate is not the defect: 1 204 of 1 262 exposures during tennis = **28.6 Hz**, refusals
  52 `no_ball`, 5 `ambiguous`, 1 `depth_spread`.
- No depth retune is justified: held-out optical-Z MAE 21.5/22.9 mm as shipped, 19.2/20.3 mm with
  +0.43 px extra disparity, 19.6/20.6 mm with scale 0.973. The differences are not distinguishable
  on a 0.323-0.476 m Z span.
- `--fb-px-m` is inert: `tennis_node.py` calls `apply_ball_disparity_offset(xyz, offset)` with two
  arguments, so the helper default 6.475 always runs. It happened to equal the configured value.
- Candidate gate: core colour fill below 0.70. Flags 59/60 post-stop errors and 2/1 204 in-play
  points, but also refuses one correct clipped ball (#1365) and passes one 630 mm error (#1379).
  Shadow-only. Spec frozen at `analysis/GATE-SPEC.md`.

The controller **does not subscribe** to `/x2/tennis/ball_diagnostics`, so `reason` cannot mislead
the robot today. Do not build a gate on it.

## 5. Sim: two experiments, no result, and one retraction

1. The sim publisher now reproduces the measured `.162` stream (25.5 Hz, 100-150 ms, stalls) and
   still juggles 53-55 contacts in 30 s. Ball age alone is insufficient in the sim plant.
2. Adding the measured ESS error (bias +33/+28/+10 mm, scatter 18/18/30 mm) changed **nothing**:
   arm B and arm E each returned 55, 55, 55 contacts. Verdict `inconclusive at n=3`, and the metric
   is saturated by the operator's own 30 s key timing. **That experiment cannot measure the ESS
   term.**
3. Defect found in that experiment, my error: `noise_mm` in the publisher is a **uniform half-width,
   not a standard deviation**. Arm E therefore injected SD 10.4/10.4/17.3 mm, about 60 % of target.
   Correct half-widths would be 31/31/52.
4. **Retraction.** `e p50 = 1.000` in that scorer is degenerate: both apex windows contain the
   segment maximum, so the quotient is 1.0 by construction. The repository's own measurement of the
   same sim contact is **0.545-0.547** for the held arm (`REPORT-racket-restitution-map.md` §6.1)
   against the robot's 0.452. The sentence "the sim contact is far more forgiving, e 1.00 versus
   0.46" is withdrawn. Report and retraction: `~/data/sim_branch/ess_injection_20261123/REPORT.md`.

Consequence: the sim juggles with a realistic contact and a realistic ball age, so neither is the
explanation for the robot's failures. The remaining measured differences are the waist-pitch
over-command and its rail, the right-knee net work injection, and the real racket's restitution map
(0.60 at the throat to 0.01 at the tip), which one `solref` pair cannot represent.

## 6. Waist: pitch and yaw must not be conflated

- `waist_pitch_joint` = **eff13**: 1 895 of 1 970 engaged rows within 1 N·m of -77 on the long p4
  run (96.2 %). Commanded -0.97 to -1.69 rad against a +-0.314 rad range.
- `waist_yaw_joint` = **eff12**: **zero** engaged rows within 1 N·m of -77 in B/C/D/p4. Range
  -12.53 to +14.55 N·m in p4 only; wider in B/C/D.

## 7. Access and instrument gotchas

- Managed container **`.37:31505`** accepts the operator's key (`ssh -p 31505 fushan@10.14.64.37`).
  `.48` ports 31472 and 30860 refuse. Do **not** use `sshpass` with `PreferredAuthentications=password`
  on these: it suppresses the key and reports `Permission denied (publickey)`.
- `/mnt/fushan/mjlab-ra-lowcarry-src` and `-lowcarry20-src` contain only a deployed `mjlab/`
  package: no repo root, no `.venv`, no git. The exporter cannot run there. The training session
  (intercom `StablizingBall`) can export in the real trees; that is how tonight's four ONNX files
  were made.
- **`scp` from `.162` fails** (`Connection closed`). Use `ssh ... "tar cf - <dir>" | tar xf -`.
- `ros2 bag record` must run in a shell that has sourced the release `bin/env.sh`, or
  `aimdk_msgs` typesupport does not resolve and the joint topics are recorded as nothing.
- `joint_step_test.py` crashed at startup on line 1102 (`log.info(fmt, arg)` raises `TypeError` in
  rcutils). Fixed to `%`-formatting; backup `joint_step_test.py.bak-20261123` beside it.

## 8. What is not established

- Why the robot rings. Six families have now failed to remove it: P15 rate arms (4/4), P17 posture
  arms (4/4), `m6pose-c` + waist-yaw kp 30, and all four P16 lowered-carry finals.
- Whether any of tonight's arms juggle at all rather than ring: the operator's verdicts are
  categorical, no run logs were fetched for the four P16 flights.
- Whether the all-joint delay differs between the leg, waist, arm and head groups. The three joints
  measured differ mainly by gain, not by transport.
- Whether the low-pelvis posture that "lost the lean" in sim changes contact behaviour on hardware.

## 9. Housekeeping

- Repository `x2_docker`, branch `fxy/test/flow-runner`, HEAD **`9864d87`**, about 63 files still
  dirty from several sessions. Nothing was committed tonight.
- Untracked but useful now: `tools/robot162/{extract_joint_step.py, analyse_all_joints.py,
  record_joint_step_162.sh}`.
- `docs/reports/REPORT-sim-ring-reproduction-20261121.md` still carries retracted 44.50x
  band-pass claims. Fix before any commit.
- `NOW.md` is owned by another session; this handover is not a substitute for its one-line update.
