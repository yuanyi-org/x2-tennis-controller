# Inspect one recorded X2 run in Viser

This laptop tool reads saved evidence. It needs no ROS, controller, or robot. It draws the recorded joints with the existing MuJoCo model; it does not step the simulation.

```bash
cd ~/projects/x2_docker
R=~/data/robot162_runs/20261120T064044Z
../mjlab/.venv/bin/python tools/replay_run.py \
  --viewer viser --run "$R/samples_20261120T064044Z.csv" --start 29.95 --end 35.41
```

Open the local URL printed by the command (default `http://localhost:8080`). Playback starts paused. `Ctrl-C` stops the server. The laptop environment already includes NumPy, MuJoCo, Viser 1.0.27 and mjviser 0.0.14. The controller release does not need these packages.

## Find the swing

1. Click **derived · last bounce**. In the example, the cursor goes to `control_tick 3007`.
2. Click **previous row** four times. Tick `3002` has the smallest model clearance between the string bed and head cylinder: **−2.14 cm**. This is model overlap, not a measured physical impact.
3. Select a joint. Compare `tgt` (controller target), `pub` (published command), and `pos` (encoder position). The effort chart separates `cmd_eff` (unclipped calculated demand) from `eff` (device-reported effort). `kp` and `kd` are the gains on this row. Absent channels show `nan`, not zero.
4. For the geometry used in the distance check, open **Geometry → Geoms** and enable **G3**. Turn off **G1** if a visual mesh hides a collision shape. The **pelvis-frame camera** shows the swing from a fixed pose relative to the pelvis. Turn it off to return to free orbit.

## Time and data conventions

- Step or scrub by **saved row**, not policy tick. The example goes directly from tick `2813` to `2815`. `csv data row` is zero-based; add 2 for the line number including the header.
- Play uses `t_mono`. The speed and loop limits apply to playback. Manual stepping and marker jumps can inspect rows outside the loop. On resume, playback returns to the loop if necessary.
- By default `--start` and `--end` are relative to the first retained reinforcement-learning row. The example window includes 261 rows; 232 use the tennis observation. A full ring may have discarded the start of the run.
- World position uses a **feet-anchored reconstruction**, not a motion-capture pelvis measurement. By default the ball is the policy observation, not a fresh world measurement. A zero vector means no observation. Its age is displayed when present; `--stale-s` controls the stale label (default 0.5 s). If you request a raw estimator overlay, the readout names the source separately.
- Both markers are **computed on the selected window**. A bounce candidate needs a nonzero observation less than 0.5 s old and a local height minimum along the plate normal. The gate requires a 2 cm fall and rise within 0.3 s on each side. It also checks lateral distance ≤0.5 m, height −0.05 to +0.15 m, centre distance ≤0.3 m, and ≥0.15 s between candidates. The example has 10 detections. A clip can cut off the evidence for an edge event.

The existing `--video out.mp4` and `--viewer gui` outputs are also available. This tool does not compare runs or overlay motion-capture world poses. For the background survey see [the handover](HANDOVER-REPLAY-VIEWER.md).

## Local checks

```bash
../mjlab/.venv/bin/python -m pytest -q tools/tests/test_replay_viewer.py
```

Tests that use the example skip when the recording is absent. Headless Chrome validation used the real viewer: three charts loaded, the last-bounce button selected tick `3007`, four backward clicks reached `3002`, and four forward clicks returned to `3007`. Play and pause also worked. Visual agreement of the camera angle with the video was not graded.
