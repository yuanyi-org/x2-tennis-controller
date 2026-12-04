# Handover: simulator replay against run `20261111T091736Z`

Written 2026-11-11 17:5x (+08). Repo `x2_docker`, branch `fxy/test/flow-runner`, HEAD `7b26143`.
I have not committed any of this work. `tools/closed_loop_replay/` is untracked.

## 1. What this work is for

The robot cannot juggle the tennis ball in the a+t lane. The question this work asks is
narrow and checkable:

> Run the deployed policy in the training simulator from the recorded initial state, for the
> recorded duration, and compare the result with the robot.

Four replays and four videos exist. I separated two questions on purpose:

1. **Joints.** Does the same policy, given the same ball the robot saw, move the joints the
   same way? (open-loop ball)
2. **Ball.** Can the simulator juggle when the policy reads the simulated ball? (closed-loop
   ball)

## 2. The recorded run

```
run        20261111T091736Z   on .234, release x2-policy-tennis-20261111-standlane
policy     x2_velocity_tennis.onnx sha 9197cc93 (model_52488, campaign ra-s11-fixed-s17)
a+t lane   opens 77.22 s, operator stop at 83.42 s -> 300 control frames at 50 Hz (6.0 s)
log        ~/data/robot234_runs/20261111T091736Z/{samples_*,events_*,manifest_*}.{csv,jsonl,json}
```

The ball is 4 mm from the plate centre on the first frame that carries a ball sample. Frame 0
carries a zero-filled `ball_hist_pelvis`; the replay skips it.

## 3. Results, all four replays

```
replay dir                              plant kd   ball     contacts  RMSE    corr    amp
closed_loop_replay                      3.0        log         0      0.0740  0.738   2.46
closed_loop_replay_measured             4.74       log         0      0.0706  0.771   2.52
closed_loop_replay_simball              3.0        sim         4      0.5539  0.074   7.35
closed_loop_replay_simball_measured     4.74       sim         6      0.4606  0.037   7.02
```

`plant kd` is the right-shoulder-pitch value. The measured plant is
`kd 4.74 / 4.78 / 4.38 / 3.90` on shoulder pitch/roll/yaw and elbow, `kp 50` throughout;
wrists stay `kp 20 / kd 2.0`.

Interpretation:

- **Joints.** The sim over-moves the arm by **2.5x** and correlates at 0.74. The measured
  plant does not fix it (2.46 -> 2.52, i.e. slightly worse). The error is small early
  (worst joint 0.030 rad at lane t+0.52 s) and accumulates over the 6 s.
- **Ball.** With the ball fed back, the sim touches it 6 times, lifts it about 0.11 m, and
  loses it to the floor by t+1.5 s. It cannot juggle.
- **Damping is not the cause.** Measurement has rejected four hypotheses: the global damping
  multiplier, a torque lag of 20-40 ms, a 420-run per-joint `kd` sweep, and the measured plant.
  One candidate remains: the torque-to-motion response of the joint. The pure-plant test
  measured that the sim moves **19.3x** more than the robot for the same commanded torque step.

## 4. Videos

All in `~/data/rl_runs/`, all 1600x800 unless noted:

```
real-run.mp4          1 248 798 B   the robot, a+t lane, world frame (mocap attitude applied)
open-ball.mp4         4 307 256 B   real vs sim, ball = logged input,  plant kd 4.74
closed-ball.mp4       4 572 263 B   real vs sim, ball = simulated,    plant kd 4.74
closed-ball-kd3.mp4   4 648 945 B   real vs sim, ball = simulated,    plant kd 3.0
measured-arm.mp4      4 301 640 B   duplicate configuration of open-ball.mp4
```

`real-run.mp4` is one robot. The other four are side-by-side panels: REAL (logged joints) and
SIMULATOR (simulated joints). In `open-ball.mp4` both panels draw the logged ball, so the
joint difference is the only variable. In `closed-ball.mp4` the SIMULATOR panel draws the
simulated ball and its footer says `SIMULATED ball, fed back to the policy`.

`measured-arm.mp4` is redundant. Delete it or delete `open-ball.mp4`; keep one.

## 5. How to run it

All commands run from `x2_docker/tools/closed_loop_replay`. Use
`MUJOCO_GL=egl` and `/home/agiuser/projects/mjlab/.venv/bin/python`.

Open-loop ball, measured plant (about 1 minute):

```bash
python run_replay.py --run-dir ~/data/robot234_runs/20261111T091736Z \
  --frames 300 --right-arm-measured \
  --output-dir ~/data/robot234_runs/20261111T091736Z/closed_loop_replay_measured \
  --device cuda:0 --heartbeat-every 50
```

Closed-loop ball, measured plant:

```bash
python run_replay.py --run-dir ~/data/robot234_runs/20261111T091736Z \
  --frames 300 --ball-on-plate --ball-sim --right-arm-measured \
  --output-dir ~/data/robot234_runs/20261111T091736Z/closed_loop_replay_simball_measured \
  --device cuda:0 --heartbeat-every 50
```

Render a replay directory (about 10 s, writes `<dir>/closed_loop_replay/compare_real_sim.mp4`
when the directory is itself a replay):

```bash
python render_compare_video.py --run-dir <replay-dir>
```

Flags that matter:

| flag | effect |
| --- | --- |
| `--right-arm-measured` | plant `kd` 4.74/4.78/4.38/3.90. This is the plant the campaign trained on. |
| `--ball-on-plate` | seed the ball at its recorded first-frame position, and skip the zero-ball frames |
| `--ball-sim` | feed the policy the simulated ball, and reseat the ball on the bed surface |
| `--output-dir` | keep the four replays apart; they all write the same file names |

Every run prints `sim plant right arm kp [...] kd [...]` from the compiled model. Check that
line before you study any result.

## 6. Traps found the hard way

These cost four failed runs. All are mine, and all are silent.

1. **Joint names carry a `robot/` prefix in the compiled model.** `mj_name2id` on the bare name
   returns -1, and `jnt_qposadr[-1]` maps every joint to the slot of the ball, so the robot stays at
   its default pose and nothing errors. Resolve bare then `"robot/" + name`, then assert that
   every joint is found, that there are no duplicates, and that `adr.min() > 6`.
2. **`env.sim.mj_data` is a stale copy on a warp (cuda) environment.** If you read `geom_xmat`
   there after a reset, you get the default pose. Entity data
   (`env.scene["ball"].data.root_link_pos_w`) and `model.*` are authoritative. This produced a
   seed normal 77 deg from the truth.
3. **The first a+t frame has a zero-filled ball term.** If you seed from that frame, the ball
   goes to the pelvis origin, and then falls 0.67 m to the floor. `--ball-on-plate` trims to the first frame
   that carries a ball. Clamp the frame count after the trim.
4. **The recorded ball sits 4 mm from the plate CENTRE, i.e. inside the 1.5 mm bed.** Seed at
   the plate centre plus one radius along the plate normal instead.
5. **The plate datum.** `tools/racket_chain.json` FK agrees with the compiled string bed to
   1.5 mm at the same pose. The local x of the bed is the face normal. Use the chain. Do not read
   the bed from `mj_data`.

## 7. What is verified, and what is not

Verified:

- The observation builder and the policy path reproduce the recorded action to 4.8e-07 (earlier
  run, same harness).
- The chain and the compiled scene agree: racket origin 0.0 mm, bed centre 1.5 mm, face normal
  0.00 deg.
- The seed writes without error (reseat 2.3e-08 m).

Not verified, and stated as such:

- The log has no pelvis **translation**, so the pelvis sits at x = y = 0. The attitude is real.
- The log has no base **linear velocity**, so the replay sets it to 0.
- The ball start velocity is 0, on your instruction that the ball rests on the plate.
- `capture_offset_s = 0.020` stays unchanged, and no test has validated it against a ball in motion.
- The open-loop ball run is the only one whose joint comparison is meaningful. In the
  closed-loop runs the arm diverges because the ball went its own way.

## 8. Next steps

1. **Settle the 2.5x.** Run the pure-plant test at the measured plant: apply one recorded
   `cmd_eff` torque step open loop, no PD and no policy, and compare the joint displacement with
   the robot. The test either reproduces the 19.3x or it fails to.
2. **If it does**, the mismatch is armature inertia or friction, which no gain touches. Fit
   those two from the step-response data. Note that J and alpha are not separable from
   one step.
3. **If it does not**, the divergence is in the observation path or the policy, and the next
   check is the recorded action replay at the same plant.
4. **The closed-loop ball cannot juggle.** Do not tune the bed for it: the bed already
   reproduces its own drop calibration to 30 mm rms at 1 ms.
5. **Decide the frame-check gates** from the one `c` measurement in run `20261111T083222Z`:
   normal 0.16 deg (limit 1.0), offset -33.0 mm (limit 10). The normal passes easily; the
   offset is spot-dependent and cannot be an absolute gate.

## 9. Related documents

```
docs/reports/REPORT-joint-step-response.md     right-arm step identification
docs/reports/DATA-joint-step-20261109.md        the run behind it
docs/reports/REPORT-sim-vs-robot-servo.md       24 joints, sim against robot
docs/operator/HANDOVER-MOCAP-PELVIS-FIT.md      the body -> pelvis transform
```
