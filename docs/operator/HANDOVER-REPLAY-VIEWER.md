# Handover: an interactive replay viewer for recorded runs

Date: 2026-11-20 (+08). Status: **survey complete, nothing implemented, nothing installed**.
Scope: one offline tool. It adds no controller behaviour, changes no contract, and proves nothing
about policy quality. Every number below is a measurement on the named artifact, or is labelled a
projection.

Terms follow [`docs/glossary.md`](../glossary.md): a **tick** is one controller cycle (20 ms, 50 Hz
policy); a **row** is one line of `samples_<run>.csv`, written at 48.5 Hz; a **run** is one
controller process and its evidence files; a **lane** is the part of a run in which one engagement
mode is active.

**A row is not always a tick.** On the reference run, 46 of 1713 row transitions in the RL window
skip a `control_tick` (2.7 %), and the row cadence is 20.61 ms, not 20.00 ms. Step by row, and
label the step with the record's own `control_tick`, so a skipped tick is visible instead of
silent.

## 1. The task

Build an RViz-like player for one recorded **run**:

- 3D scene with the real geometry: X2 links, racket and string bed, ball, floor.
- Transport: play, pause, rate, scrub, **step forward**, **step backward**, loop a selected range.
- Camera: orbit, zoom, pan; a world view **and** a pelvis-frame view.
- Numeric channels in the same window, on the same time cursor: joint positions, `eff`,
  `cmd_eff`, the ball vector, contract markers.
- Input is what the robot already wrote. No ROS. No robot. Offline on the laptop.

Acceptance: locating "the swing where the ball was lost" becomes a two-minute exercise instead of
an analysis pass.

## 2. Why it is wanted now

The tennis policy `p4-bed30` sustains 3 to 10 plate contacts, then loses the ball. In all five of
its `.162` runs the plate passes through the model's head cylinder 0.04 to 0.36 s before the last
accepted contact. The mp4 renders make that visible once the tick is known
(`~/data/robot162_runs/20261120T064044Z/video/064044_free_slowmo_0.5x.mp4`, strike at playback
8.1 s). Finding the tick cost a separate Python pass (`racket_vs_body.py`). Step-back removes that
pass.

## 3. What already exists — read this before writing anything

`tools/replay_run.py` is the current player. It already solves the hard parts:

| part | what it does |
|---|---|
| frame extraction | one frame per CSV row from `samples_<run>.csv`; `--state rl` keeps states 4 and 5 |
| world placement | the record has **no world pelvis position**; the tool derives it from the feet, so the stance stays put and the pelvis sways (2 to 105 mm on the reference run). Do not pin the pelvis — the feet slide if you do |
| ball | placed at the recorded `obs100..102`, converted with that tick's own joints and pelvis attitude. That is the number the policy received, not a re-estimate |
| no-observation case | `true_observation_width == 112` **and** a non-zero vector are both required. Zeros mean "no ball observation", not "ball at the pelvis origin" |
| viewers | `--viewer viser` (browser, mjviser), `--viewer gui` (MuJoCo window), `--video out.mp4` (offscreen) |
| overlay | lane, `t`, ball vector in the pelvis frame, world height, sample age |

Working-tree changes made on 2026-11-20, not committed:

- `--camera {free,pelvis,chase}` for the video path. `free` is the original fixed viewpoint.
  `pelvis` fixes the camera pose in the pelvis frame, so the drawn ball keeps the exact bearing and
  range the policy saw. `chase` follows the pelvis position and heading with a level horizon,
  because the pelvis of these runs tilts up to 19° and a pelvis-locked camera swings the horizon.
- the pelvis-frame ball vector in the overlay (`Frames.ball_pelvis`).

The file is not executable. Run it with the venv interpreter, which it re-execs into anyway:

```bash
cd ~/projects/x2_docker
R=~/data/robot162_runs/20261120T064044Z
/home/agiuser/projects/mjlab/.venv/bin/python tools/replay_run.py \
    --run $R/samples_20261120T064044Z.csv \
    --start 29.95 --end 35.41 \
    --viewer viser                     # or: --camera chase --video /tmp/a.mp4
```

Reference artifacts from this session:

| artifact | content |
|---|---|
| `~/data/robot162_runs/20261120T064044Z/video/064044_free.mp4` | the view the operator prefers |
| `…/064044_free_slowmo_0.5x.mp4` | the same, 0.5×, made from a 96 fps render then `setpts=2.0` |
| `…/064044_chase.mp4`, `…/064044_pelvis.mp4` | level-horizon chase, and the literal pelvis frame |
| `…/064044_strike_slowmo.mp4` | 0.25× around the head strike, 3.6 to 4.4 s |
| `~/data/robot162_runs/rank_bounces.py` | contact gate, contact ranking, post-contact ball path |
| `~/data/robot162_runs/racket_vs_body.py` | plate-to-body clearance per tick, in FK |

Do not confuse this with [`STATE-WINDOW-VISUALIZER.md`](STATE-WINDOW-VISUALIZER.md). That tool
renders a D5 planner window; this one replays hardware evidence.

## 4. The data contract

Input is one run directory written by the controller. The viewer may rely on these fields and on
nothing else.

| item | meaning |
|---|---|
| `samples_<run>.csv` | 476 columns, one row per logged tick at 48.5 Hz, ring of **2500 rows ≈ 51.5 s**. A longer run loses its head |
| `manifest_<run>.json` | `policy_contracts[0].joint_order`: the 31 joint names in the order of `pos0..30` |
| `events_<run>.jsonl` | `mode`, `latch`, `ball_observation`, `tennis_engage_joint_ring`, `policy_switch`, … |
| `t_mono` | robot monotonic clock, the playback time base |
| `t_wall` | epoch seconds. **A different clock**; ball events carry `t_wall` only |
| `state` | `4` and `5` are the RL states. Both standing (`a+3`) and tennis (`a+t`) are inside them |
| `true_observation_width` | `102` = standing lane, `112` = tennis lane, other = hold or blend |
| `quat_w..quat_z` | pelvis attitude, world from pelvis |
| `pos0..30` | the 31 measured joint positions, in `joint_order` |
| `obs100..102` | ball position in the pelvis frame, newest history slot |
| `obs103` | age of that ball sample, seconds |
| `eff0..30`, `cmd_eff0..30` | measured effort and commanded effort, per joint |
| `tgt0..30` | the policy-side target: `default_joint_pos + act * action_scale` to machine precision on 209 of 232 tennis rows of the reference run. The other 23 rows are the first 0.45 s of the lane, where the target is blended toward the previous one (see rule 3) |
| `pub0..30` | the published command. Bit-identical to `tgt` on the 29 action joints; on a joint under `joint_lock` it is pinned to the lock value (`pub30 = 0.0620`) while `tgt30` still ramps from the default (`0.0618`) |
| `kp0..30`, `kd0..30` | the servo gains actually used on that row. `kp = 0` on a locked joint: the command is damping only |
| `act0..30` | the raw action, 31 wide. In the 112 layout the 29 actions exclude the head joints, so `act29 = act30 = 0` |
| `mocap_valid`, `mocap_frame_id`, `ball_wx..wz`, `robot_wx..wz`, `robot_qw..qz` | the **world-frame** mocap stream. On the reference tennis lane `mocap_valid = 1` for all 232 rows and the ball is 0.761 m from the robot body (a plate-carried ball is about 0.73 m). Beware the known ~180° `robot_q` flip on some sessions |
| `active_policy_identity` | read this column separately. `np.genfromtxt(names=True)` returns NaN for it |

Five rules that break a viewer when ignored:

1. **The tennis lane is not the whole RL window.** On the reference run the RL window is 35.31 s
   but the tennis lane is the last 232 rows, 4.76 s in span, starting at +30.551 s from the first
   RL row. Select it with `--start` / `--end` relative to the RL window start. Confirm with
   `true_observation_width == 112`.
2. **The ball is an observation, not a trajectory.** Between two slots it is repeated, and when the
   tracker drops out the old sample is held. Show `obs103` next to it, and mark ticks whose sample
   is older than 0.5 s.
3. **The target is not the action, and the action is not the observation.** Read `tgt`; do not
   reconstruct the target from `act`, and never use `obs68:96` as the command — that is the runner
   input representation (`evidence_observation_representation = runner_input`) and it differs from
   `act` (mean |diff| 0.59, max 5.78 on the reference run). The identity `tgt = default + act *
   action_scale` is exact on 90 % of rows. The first 0.45 s of a lane is an engagement blend: there
   `tgt` is pulled toward the previous target (`alpha = 0.995` on the second row, residual 0 to
   machine precision), so exclude that stretch from any tracking metric.
4. **Do not size the window from the manifest.** `ring_buffer_s` reads `5.0` while the file holds
   2500 samples, about 51.5 s. Take the window from the rows.
5. **`active_policy_identity` is the contract name** (`tennis`), not the model. The arm identity is
   the contract's `sha256` in the manifest plus the operator's switch log. The manifest lists every
   configured contract (standing 112, standing_carry 102 with 31 actions, legacy-local-tracking
   164), so branch on `true_observation_width`, never on a hard-coded width.

The model is `sim_model/x2tennis/robot/x2tennis/model_info/scene.xml` (`meshdir="../meshes"`, 45
STL files), the same geometry the rehearsal uses. The plate centre is the site `face_center` at
`(0.515, 0.0, 0.0015)` in the racket body.

## 5. Survey result: which tool to build on

Facts checked on 2026-11-20 against the projects' own pages. Effort figures are projections.

| tool | input | robot model | step forward / backward | ROS | licence | activity | effort from our CSV |
|---|---|---|---|---|---|---|---|
| **Rerun** | `.rrd`, MCAP directly, or log from Python | meshes plus `Transform3D` per link; any frame can be a view origin | documented timeline controls: stop, play, pause, **step**, loop; `←`/`→` 0.1 s, `⇧` 0.1→1 s; arrow step lands on the next logged event | no | MIT / Apache-2.0 | very active; 0.28 added ROS-style named frames, 0.36 current | **3 to 4 h** for a first version |
| **Lichtblick** | local MCAP, ROS 1 bag, ROS 2 bag, rosbridge | URDF as a 3D-panel custom layer; selectable display frame | seek `←`/`→` 100 ms, `⇧` 10 ms, `⌥` 500 ms. **Not tick-exact**; our tick is 20.6 ms | no | MPL-2.0, open core, no seats | active: v1.31.0 released 2026-11-16; 1243 stars | **0.5 to 1 day**: write an MCAP with `tf`, URDF, joint states, markers |
| Foxglove 2.x | MCAP, ROS | same as Lichtblick | same shortcuts | no | proprietary, metered | commercial | **reject**: opening local files requires a developer seat |
| RViz2 + `ros2 bag play` (+ `rqt_bag`) | a real ROS bag | native URDF/TF | the bag plays forward only; step back means restarting with `--start-offset`. `rqt_bag` steps message by message but has no 3D | **yes** | BSD/Apache | mature | **1 to 2 days**: `rviz2`, `rqt_bag` and `rosbag2_storage_mcap` are **absent** from the `x2-humble` container, and the container needs X11 or VNC |
| PlotJuggler | MCAP, bags, CSV | none | time cursor, arrow step, zoom | no | mixed GPL/LGPL | active | about 1 h, but **no 3D** |
| **viser** (installed, 1.0.27) | our own frames | the exact MuJoCo model | **none built in** | no | MIT | active | **100 to 150 lines** in `tools/replay_run.py` |
| `mujoco-csv-replay` | CSV | MJCF | time slider, `<<`/`>>`, play speed, half-speed | no | unspecified | tiny hobby project | read for the pattern; do not depend on it |
| TAMSVIZ, Webviz, ROSView, BAGEL, `rosbag_viewer` | bags, MCAP, HDF5 | varies | varies | mostly no | mixed | TAMSVIZ stale, Webviz archived (ROS 1), the rest new and unverified | not recommended now |

What is installed today: `mujoco 3.11.0`, `viser 1.0.27`, `trimesh 4.8.3`, `yourdfpy 0.0.58`,
`imageio 2.37.0` in `/home/agiuser/projects/mjlab/.venv`. **No** `rerun-sdk`, `mcap`, or Qt on the
host. The `x2-humble` container has `ros2 bag` but not `rviz2`, `rqt_bag` or
`rosbag2_storage_mcap`.

## 6. Recommended plan, in order

1. **Rerun first.** `pip install rerun-sdk` in the mjlab venv. Log, per tick, on two timelines
   (`log_tick` as a sequence and `t_wall` as a duration): `Transform3D` for the 31 links from the
   logged joints and the pelvis attitude, a `Mesh3D` per link from the MJCF meshes, a sphere for the
   ball at `obs100..102`, and scalars for `pos`, `eff`, `cmd_eff`, the ball vector and its age.
   Reuse `Frames` from `tools/replay_run.py`; do not write a second CSV reader.
2. **Two 3D views in one layout**: `origin="/world"` and `origin="/world/pelvis"`. That answers
   "the free view" and "as the policy sees" at the same time.
3. **Row-exact stepping.** Log one entry per CSV row on a sequence timeline (`log_tick`), so one
   step is exactly one logged row. Do not synthesise a 50 Hz timeline and do not offer a
   millisecond step: neither lands on a real row. Show `control_tick` beside the step so a skipped
   tick is visible.
4. **Markers for the analysis.** Contact ticks from `rank_bounces.py` (gate in §7), apex ticks, and
   the last contact of a lane. These turn the player into a reviewer.
5. **Fallback, only if Rerun disappoints**: add a slider plus `<<` / `>>` to the existing viser
   path. Keep `--video` untouched; it is the only path that shares with people who have no tool.

## 7. Acceptance checks

Use run `20261120T064044Z` and these known values. They come from this session's measurements.

| check | expected |
|---|---|
| tennis lane | last 232 rows, 4.76 s span, first row at +30.551 s from the first RL row; window `--start 29.95 --end 35.41` covers it plus 0.6 s of lead-in |
| contact count on the lane | **10** (the highest of the five `p4-bed30` runs), 126 per minute |
| closest plate-to-body clearance | **−2.1 cm** at `t = 4.06 s`, against `head_pitch_link` |
| ball at `t = 4.1 s` | `(+0.12, +0.13, +0.69) m` in the pelvis frame, world `z = 1.317 m`, sample age 23 ms |
| contact gate | local minimum of the height along the plate normal, 2 cm fall and rise within 0.3 s each side, lateral ≤ 0.5 m, height −0.05 to +0.15 m, 3-D distance ≤ 0.3 m, contacts 0.15 s apart |
| agreement with the video path | ball-to-plate distance at the same tick within 1 mm of `tools/replay_run.py` |

The clearance value uses the model's head collision geometry: a cylinder of radius 74 mm and
half-height 50 mm at `head_pitch_link` + 0.015 m, `contype 1`, and the model has **no contact
exclusions**. The real head is larger, so the real clearance is worse than −2.1 cm, not better.

## 8. Traps

1. `tools/replay_run.py` is not executable; call it through the venv python.
2. MuJoCo's offscreen framebuffer defaults to 640×480 and refuses a larger render until
   `offwidth`/`offheight` are raised. `replay_video` already does this.
3. `--state rl` keeps states 4 **and** 5. Both lanes are inside it. See §4 rule 1.
4. `t_mono` and `t_wall` are different clocks. Never mix them in one cursor.
5. `np.genfromtxt(names=True)` reads `active_policy_identity` as NaN.
6. The record has no world pelvis position. Feet anchoring is the reconstruction, not a choice.
7. A pelvis-frame camera swings the horizon by up to 19° on these runs. That is honest, and it is
   why `chase` exists.
8. The ring is 2500 rows, about 51.5 s at the logged 48.5 Hz. A 60 s run gives you its last
   51.5 s, and the head is the part that is missing.
9. Rows are written at 48.5 Hz while the policy runs at 50 Hz, and 2.7 % of ticks are absent from
   the record. Step by row, show `control_tick`, and never interpolate a row to make a 50 Hz grid.
10. The ball vector is an observation. During a tracker dropout the controller holds the last
    sample; the viewer must show the age, or it will draw a stationary ball as if it were measured.
11. Do not put a second CSV parser or a second FK in the new tool. The existing `Frames` class and
    `probe()` already encode the feet, the attitude and the model.
12. Nothing in this repository is committed by this session. Coordinate with the commit peer
    (`subagent-chat-01a1ef48-7ae2-73ae`) before committing.

## 9. Non-goals

- No change to the controller, the configs, the model, or the sim/replay numerics.
- No new recording and no robot access.
- No re-derivation of the ball: the viewer shows what the policy received.
- No editing of `rank_bounces.py` / `racket_vs_body.py` thresholds. They are the acceptance oracle
  for this handover.

## 10. Files this handover touches

| path | state |
|---|---|
| `tools/replay_run.py` | modified in the working tree: `--camera {free,pelvis,chase}`, `Frames.ball_pelvis`, overlay line |
| `docs/operator/HANDOVER-REPLAY-VIEWER.md` | this document |
| `docs/README.md` | index entries for this document |
| `~/data/robot162_runs/20261120T064044Z/` | the reference run, its videos, `rank_bounces.py`, `racket_vs_body.py` |
| `~/data/robot162_runs/` | the other four `p4-bed30` runs: `064215`, `064407`, `065149`, `065244` |
