# State window visualiser — operator notes

Date: 2026-10-21 (+08). Tool: `x2_controller/x2_rl_deploy_controller/tools/diffusion_d5/visualize_x2_state.py`.
Terms follow [`docs/glossary.md`](../glossary.md): a **row** is one 167-value token, a **window**
is 41 rows of one denoised trajectory, a **tick** is one controller cycle, a **record** is the window
binary of one controller process, and an **entry** is one cycle's block inside that record.

Status: implemented and verified on one recorded flow plan. This tool adds no controller behaviour,
changes no contract, and proves nothing about policy quality. Every value below is a measurement on
the named artifact or a direct consequence of the code.

## 1. What this tool answers

The D5 planner returns a window of 41 token rows. Each row holds 135 robot-state channels and 32
latent channels. This tool turns the 135 state channels of every row into a robot pose and writes
one image per row.

It answers four questions:

1. Does the state window describe a robot pose at all, or is the row empty?
2. Does the twenty body origins of a row agree with a real joint configuration? The image states
   the reprojection residual in millimetres.
3. Does the pose from the state agree with the pose from the decoded action, on the row the cycle
   executed? The second image panel is that comparison.
4. Where is the robot in the window frame at each row? Each image states the root position.

It does not answer whether the motion is good, stable, or safe. It is not a policy evaluation.

## 2. The input: one entry of one record

The tool reads a **record**: the window binary one controller process wrote. It is the only debug
artifact that carries the full 41 x 167 window. Inside it, one **entry** per owned controller cycle
holds that tick's window and the decoder's inputs and output.

| Item | Value |
|---|---|
| Switch | `X2_DEBUG` set (the sim GPU configuration sets `debug: true`, which is the same switch) |
| Cap | `sim.diffusion.cycle_trace_records` (also `hardware.diffusion.cycle_trace_records`); default **512**, so a record keeps the first 512 owned cycles: 10.2 s at 50 Hz, 28.5 MB. Set it lower for a quick check, higher for more than one engagement |
| Path | `logs/hardware_runs/d5-window-<pid>-<wallclock_us>.bin`, relative to the controller's working directory |
| Content | one entry per owned controller cycle: control tick, status, the executed row, the 41 x 167 window, the decoder latent, conditioning and action |
| Byte layout | `tools/diffusion_d5/read_window_trace.py` is the one authority; this tool imports it and never re-declares the layout |

An entry with `WAITING_FOR_PLAN` carries an empty window. Only an entry whose plan was accepted has
rows to draw.

### 2.1 Why a record holds ten entries and covers a fraction of a second

Two rules bound what a record contains:

1. **The cap.** `cycle_trace_records` limits the record to its first *N* entries and then stops
   writing (`diffusion_runtime.cc`, `traced < cycle_trace_records` for the JSON trace, the same
   counter for the window record). The default is **512**.
2. **Ownership.** An entry is written only in the branch that produces an action, so entries are the
   cycles this lane owned. A tick that produced no action leaves a gap instead of an entry.

At 50 Hz, 512 entries is 10.2 s, which covers one engagement. Records written before 2026-10-22
used the old default of 10, which is 0.2 s: the entries at ticks 501-511 of the 16:50 record are
such a record, an 11-tick span with one gap, 0.22 s of a multi-second engagement. `--list-entries`
prints the coverage and the cap note on every listing, so the bound is visible where it matters.

Sizes, from 55,582 bytes per entry: 10 entries 0.56 MB, 100 entries 5.6 MB, 512 entries 28.5 MB,
1000 entries 55.6 MB. The writer also stops at a 512 MiB ceiling, about 9,659 entries or 193 s. To
change the bound, set the key in the configuration before the run:

```yaml
sim:
  diffusion:
    cycle_trace_records: 1024    # 1024 entries = 20.5 s at 50 Hz = 56.9 MB
```

The JSON cycle trace (`d5-cycle-trace.jsonl`) uses the same cap per process but opens the file in
append mode, so that one file accumulates the first *N* entries of every controller process that
wrote to it. It is not a continuous log of one run.

## 3. Requirements

- Python with `numpy`, `scipy`, `pillow`, `mujoco`. `matplotlib` is optional and drives the GL-free
  backend. The mjlab virtual environment satisfies all of these.
- The bundle directory: `descriptor.json` holds the joint names, default pose and action scales;
  `stats.json` holds the per-channel mean and standard deviation needed to denormalise the state.
- The X2 model `x2_ultra.xml`. The tool looks for `$X2_MODEL_XML`, then
  `<projects>/mjlab/src/mjlab/asset_zoo/robots/agibot_x2/xmls/x2_ultra.xml`. Pass `--model` to
  override.
- For the default backend, a working offscreen OpenGL context (`MUJOCO_GL=egl`, which the tool sets
  when it is unset). Use `--backend mpl` when no GL context is available.

## 4. Commands

### 4.1 The wrapper (start here)

`analysis/tools/flow_viz` runs from the repository root and resolves the four things that are easy
to get wrong: the newest record, the entry to draw, the bundle that produced it (read from the run
manifest's `selected_policy_name`), and an interpreter that can import MuJoCo.

```bash
cd ~/projects/x2_docker
analysis/tools/flow_viz                                  # newest record, first entry with a window
analysis/tools/flow_viz --list-records                   # which records exist; writes nothing
analysis/tools/flow_viz --list-entries                   # which entries the record holds
analysis/tools/flow_viz --list-entries --entry 2         # one entry's fields, no figure
analysis/tools/flow_viz --entry 3 --sheet --gif          # one entry, plus sheet and animation
analysis/tools/flow_viz --dry-run --entry 3              # print the resolved command and stop
analysis/tools/flow_viz --record PATH --entry 3          # another record, explicit path
analysis/tools/flow_viz --clean-log --dry-run            # how much the controller logs hold
analysis/tools/flow_viz --clean-log                      # empty the controller log directory
analysis/tools/flow_viz --clean-res                      # empty this tool's output directory
```

The two cleaning flags delete **everything** in their folder and then exit; they never render in the
same run, because cleaning the log directory would delete the record the run was about to read.
`--clean-log` empties `x2_controller/x2_rl_deploy_controller/logs/hardware_runs/` (window records,
the JSON cycle trace, plan dumps, phase traces, sample CSVs, debug logs). `--clean-res` empties
`logs/flow_viz/`. Both print the file count and the size they removed, refuse nothing short of a
missing directory, and warn when the newest log file is under two minutes old, because that suggests
a controller is still writing.

It prints two resolved lines before it renders:

```text
record   : d5-window-93515-1792654019467074.bin  (542.9 KB, 2026-10-22 15:26:59 (+08), pid 93515, 10 entries)
entry    : 2 of 0..9  (tick 1251, ACTION, executes plan row 2 = window row 10, window yes)
```

The `record` line names the file, so it is the same for every entry in that record. The `entry` line
names the cycle. Images go to the gitignored
`logs/flow_viz/<record stem>/<entry_auto|entry_NN|tick_NN>/`, one subdirectory per selected entry, so
a later run does not overwrite an earlier figure.

When the run succeeds, the wrapper opens the most informative figure of that directory in the
desktop viewer, in this order: `sheet.png`, the `row_*_executed.png` card (it carries the action
panel and changes most between nearby cycles), `window.gif`, and last the lowest-numbered
`row_*.png`. The anchor card `row_08_current.png` is deliberately last: it is the row-8 frame
origin, so it looks almost the same in every entry of one engagement. Only files written by that
run count, so a stale sheet in a reused directory is not shown. `--no-show` suppresses the viewer,
and `--dry-run` never opens anything.

### 4.2 The tool directly

Run from `x2_docker/x2_controller/x2_rl_deploy_controller`.

```bash
# 1. Which records exist? (path, pid, entry count, tick span, write time)
python3 tools/diffusion_d5/visualize_x2_state.py --list-records

# 2. Which entries does one record hold, and which carry a window?
python3 tools/diffusion_d5/visualize_x2_state.py \
    --record logs/hardware_runs/d5-window-<pid>-<us>.bin --list-entries

# 3. Draw every row of the first entry that has a window.
python3 tools/diffusion_d5/visualize_x2_state.py \
    --record logs/hardware_runs/d5-window-<pid>-<us>.bin \
    --bundle-dir config/rl_model/flow36-baseline \
    --out /tmp/x2_vis --sheet --gif

# 4. A selected entry and a selected row range.
python3 tools/diffusion_d5/visualize_x2_state.py ... --entry 3 --rows 8:25

# 5. No GL: skeleton fallback.
python3 tools/diffusion_d5/visualize_x2_state.py ... --backend mpl --rows 8:10

# 6. Draw a ground plane at -rebase_z (see section 6.4).
python3 tools/diffusion_d5/visualize_x2_state.py ... --floor

# 7. Pin the three sub-2-mm-lever joints to the default pose as well.
python3 tools/diffusion_d5/visualize_x2_state.py ... --pin-weak
```

Options: `--entry N` or `--tick T` select the entry; `--list-entries` prints the first 20 entries and
summarises the rest, so a 512-entry record stays readable (`--limit N` changes that, `--limit 0`
lists all); `--rows` accepts `0:41`, `8,9,40`, or `8:25`;
`--width`/`--height` set the panel size (default 640 x 480); `--azimuth`/`--elevation` set the camera
(default 120, 12); `--no-action-column` drops the second panel. `--record-index` is an accepted alias
of `--entry`, and `--trace` of `--record`.

A `--rows` range that excludes the executed row prints a note and produces no action panel, so widen
the range to include it.

The decoded action is drawn on the card of the row the entry executed (window row 10, plan row 2 in
the reference record in section 9). Every other card names that row in its header, and the contact
sheet names it in its title bar.

## 5. What one image states

Each image is a card: a text header, one or two render panels, a footer.

| Field | Meaning |
|---|---|
| `entry N \| tick T \| STATUS \| executes plan row R (window row W) \| flags` | the entry, and the plan row the cycle executed with the window row it occupies |
| `row i/40 (executed, clean, latent clean)` | the window row and its role, and whether its state and latent channels were clean (measured or restored) or generated |
| `state IK residual: max X mm, mean Y mm` | distance between the solved pose's twenty body origins and the row's own origins |
| `LOW CONFIDENCE: ...` | the residual exceeded 50 mm, so the row is not consistent with any joint pose |
| `root: x y z (row-8 frame)` | the row's pelvis position |
| panel 1 title | `pose from the 135-D state (least-squares IK)` |
| panel 2 title | `pose from the decoded action (contract command map)`, drawn only for the row this entry executed |

## 6. Four facts to know before reading an image

### 6.1 Nine of the 31 joints are not observable

The state carries twenty body origins, positions only. Some joints move no origin at all, because
the observed link origin lies on that joint's axis. These nine stay at the bundle's default pose:

`left_ankle_roll`, `right_ankle_roll`, `left_wrist_pitch`, `left_wrist_roll`, `right_wrist_pitch`,
`right_wrist_roll`, `right_wrist_yaw`, `head_yaw`, `head_pitch`.

So a foot roll, a hand rotation or a head angle in the image is the default pose, not a measurement.
`--pin-weak` also pins `left_ankle_pitch`, `right_ankle_pitch` and `left_wrist_yaw`, whose lever
arms are under 2 mm per radian.

### 6.2 An empty row is reported, not drawn

A zero-fill history start writes the token that decodes to exact zeros. Such a row has no pose. The
tool skips it and names it on the console. On the reference artifact below, rows 0 to 7 were skipped
and 33 rows were drawn.

### 6.3 The frame is row 8

The 135-D state is not world frame. The root block is relative to the window's rebase root in the
rebase yaw frame, and each body block is relative to its own row's root. The tool re-expresses every
row in the row-8 frame: row 8's pelvis sits at the origin, with identity orientation. Only the root
pose is transformed, so joint angles and body geometry are untouched. The image is therefore
comparable across rows, and its absolute placement in the world is not known.

### 6.4 The ground height is not in the state

`--floor` draws a plane at `-rebase_z`, which assumes the recorded pelvis stood exactly that far
above flat ground. That is an assumption about the terrain, not a measurement. The default draws no
floor.

## 7. Outputs

| Output | Content |
|---|---|
| `row_<i>_<kind>.png` | one card per drawn row; `<kind>` is `past`, `current`, `executed` or `future`. `executed` is the row the cycle decoded an action for, and it is the only card with the action panel |
| `sheet.png` | contact sheet of the drawn rows (`--sheet`) |
| `window.gif` | the drawn rows in order, 160 ms each (`--gif`) |
| `rows.csv` | one line per row: kind, clean flags, drawn flag, reason, residual, root position, image path, and all 31 solved joint angles |

`rows.csv` is the machine-readable result. It holds the joint angles even for rows whose image is
not drawn, when a pose exists.

## 8. Scripting interface

The module exposes the five steps separately, so a notebook can reuse any stage.

| Function | Purpose |
|---|---|
| `X2Model.load(model_path, bundle_dir, pin_weak=False, floor=False)` | model, contract, statistics and the IK solver |
| `render_pose(model, joints, out_path, root_position, root_quaternion_wxyz, camera=None)` | 31 joint angles to one PNG |
| `body_positions_to_joints(model, body_positions, root_position, root_rotation, seed=None)` | twenty origins to 31 joint angles, returns `(joints, residual_per_body)` |
| `visualize_window(model, states, out_dir, ...)` | an `(N, 135)` denormalised window to one card per row |
| `parse_window_trace(path)` | a record to entries with `states`, `latents`, `decoder_action` (the name predates the glossary: one element of the list is an **entry**) |

`render_pose` and `set_joints` refuse a joint vector that is not exactly 31 values, non-finite, or
outside the model limits, and the message names the offending joints. The model joint order is
asserted equal to the bundle's `action_contract.joint_names` at load time, so a misaligned action
vector cannot be rendered silently.

## 9. Reference measurement

Record: `logs/hardware_runs/d5-window-93515-1792654019467074.bin`, entry 2, tick 1251, bundle
`flow36-baseline`, written 2026-10-22 15:26:59 (+08). Measured on this host:

| Row kind | Rows | IK reprojection residual |
|---|---|---|
| current row 8 (clean) | 1 | **0.12 mm** |
| executed row 10 | 1 | 6.84 mm |
| guided keyframe rows 24 and 38 (clean) | 2 | 0.91 and 0.92 mm |
| generated rows | 30 | 4.7 to 10.2 mm |
| zero-token history rows | 8 | not drawn: no pose in the state |

33 rows drawn, 8 skipped, worst residual 10.2 mm at row 20, mean of per-row maxima 6.0 mm. Runtime:
about 4 s for one entry. The 0.12 mm on the measured row is the control that the denormalisation and
the inverse hybrid transform are correct. The 4 to 10 mm on generated rows is the model's own
inconsistency between its predicted origins and any joint pose. It is not a tool error and it is not
a policy error; it is a property of the predicted state.

## 10. Refusals

| Message | Cause |
|---|---|
| `the pose needs all 31 joint angles in contract order` | a short or long joint vector |
| `joint angle(s) outside the model limits: ...` | a value outside the MJCF range |
| `missing required file: .../descriptor.json` | wrong `--bundle-dir` |
| `entry N (tick T) has no window` | the entry was a `WAITING_FOR_PLAN` cycle |
| `entry index 99 is outside 0..9` | bad `--entry` |
| `no entry at control tick N; ticks in this record: ...` | bad `--tick` |
| `--record PATH is required ...` | the tool was called without a record |
| `row indices outside 0..40` | bad `--rows` |
| `row 8 ... carries no state` | the window has no current row, so no frame exists |
| `the model joint order does not match the bundle action contract` | wrong model or wrong bundle |

The process exits with status 2 on any refusal. The wrapper refuses `--record 2` with a pointer to
`--entry 2`, because an integer is an entry index, not a record.

## 11. Limits

- Software only. The tool was exercised on flow records, one bundle and one record family. No
  diffusion record was available, but nothing in the tool is family-specific: it reads only
  `descriptor.json` and `stats.json`.
- One decoded action exists per entry, for the row that cycle executed. Other rows have no action
  panel.
- The body block of the state is rotated by yaw only, so a row with pitch or roll is reconstructed
  by the state's own convention, not by a measured body rotation. The residual shows the difference.
- Only the EGL rendering path was exercised. `--backend mpl` draws the same origins without GL.
- A record holds only the first `cycle_trace_records` entries of its process (default 512, 10.2 s).
  Longer engagements need a larger cap; the JSON cycle trace does not help, because it applies the
  same per-process cap and appends across processes.
- The images do not support any claim about tracking quality, stability, or hardware behaviour.

## 12. Related documents

- [`docs/glossary.md`](../glossary.md) — the terms this page uses.
- `tools/diffusion_d5/read_window_trace.py` — the byte layout and a `--dump-index` / `--dump-tick`
  dump of one entry.
- `tools/diffusion_d5/README.md` — bundle tooling and the visualiser's own options.
- `include/x2_rl_deploy_controller/diffusion_types.h` — the frozen dimensions: 135 state channels,
  32 latent, 167 per row, 41 rows, current row 8, 50 Hz.
- `src/diffusion_numerics.cc` — the hybrid packer this tool inverts
  (`HybridStatePacker::NormalizeWorldStateRow`; `HybridToWorld` is the runtime's own partial inverse).
- mjlab `state.py` — the same packing on the training side (`mjlab-x2-diffusion-state-hybrid-135-v1`).
