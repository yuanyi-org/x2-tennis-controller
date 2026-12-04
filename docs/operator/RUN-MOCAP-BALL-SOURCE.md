# Running the controller with the motion-capture ball source

Status: verified on robot `.234` on 2026-11-09 (+08), observe-only, release
`x2-policy-tennis-20261109-mocap-00cd030c`. The controller read the ball at 769.7 mm from the left
camera against a tape value of 760 mm, and its pelvis-frame value agreed with an independent
computation from the same frames to 0.35 mm. Not verified: a commanding tennis run, and the
105-wide `ball_pos` term.

## The switch is the config file, not a flag

The source is selected in `hardware.ball_observation.source`. There is deliberately no runtime key,
so a run's evidence never mixes two sources.

| you want | `--config` |
|---|---|
| motion capture | `x2_tennis_mocap_hardware.yaml` |
| head stereo (the shipped default) | `x2_tennis_hardware.yaml` |

The mocap file differs from the default in exactly three ways: `source: mocap`, no block-level
`topic`, and the `mocap:` block enabled. A `diff` of the two files is the whole change.

## Observe-only: read the ball, command nothing

```
R=~/xyfff/x2_policy_deploy/releases/x2-policy-tennis-20261109-mocap-00cd030c
cd $R
X2_SKIP_ORIN_BOOST=1 ./bin/launch.sh --observe-only --config x2_tennis_mocap_hardware.yaml
```

- `--observe-only` constructs **zero command publishers** and prints
  `[observe-only] zero command publishers constructed (assertion passed)`. It does not apply the
  `Develop_MC` gate and does not stop the native motion controller.
- `X2_SKIP_ORIN_BOOST=1` avoids the `sudo` prompt for the Orin clock lock. Without it, either enter
  the password or run `sudo nvpmodel -m 0 && sudo jetson_clocks` once per boot.

## Commanding: the tennis lane

```
X2_SKIP_ORIN_BOOST=1 ./bin/launch.sh --hardware --config x2_tennis_mocap_hardware.yaml
```

`--hardware` runs the offline command-ready preflight and then applies the `Develop_MC` / `IN_READY`
gate itself, which stops the native motion controller. The operator safety steps in
`RELEASE_README.md` still apply (harness, independent e-stop).

In the console: `a` then `t` engages the tennis policy. It **refuses until one ball estimate has
arrived**, and `0` stops. `X2_SKIP_MODE_CHECK=1` bypasses the state gate; that is an unverified
launch and not a substitute for the gate.

## Before starting: three things must be true

1. **The OptiTrack relay is running.** `pgrep -af ros2_bridge` must show
   `ros2_bridge.py --config .../robot-ros2.json`. If it is absent, nothing is published.
2. **Motive solves the `robot-234` body, not just the ball.** The pelvis frame comes from that rigid
   body, so a solved ball alone produces no estimate. Symptom when the body is lost: every frame is
   refused as `mocap_ball.tracking_invalid`. On 2026-11-09 this happened for a full run (0 of 3441
   frames) while the ball was solved in all 3441; the controller behaved correctly and reported it.
3. **Nothing else is publishing the same joint topics.**

The startup line confirms which source was built:

```
ball observation: source=mocap topic=/optitrack/frames (require_ready true)
                  robot_body=robot-234 ball_body=Tennis_10MK capture_offset_s=0.020 history=latest
```

## Reading the result

Evidence is buffered in memory and **written when the controller stops**, so a hard kill loses it.
Press `Ctrl-C` once and let the process exit, then:

```
grep ball_observation $R/logs/hardware_runs/events_*.jsonl | tail -3
```

A working line, once per second:

```
source=mocap frame=pelvis x=0.7937 y=0.4373 z=0.6099 sample_seq=2868 capture_stamp_us=... arrival_us=...
... mocap_frames_received=2868 mocap_decode_failures=0 mocap_tracking_invalid=0 mocap_dropped_frame_ids=1235
```

What each field tells you:

- `frame=pelvis` — the point is already in the pelvis frame, so no camera mount was applied.
- `x/y/z` — the ball centre in the pelvis frame, metres.
- the age you can derive is `event time - capture_stamp_us`; it must never be smaller than
  `capture_offset_s` (20 ms). Measured in service: median 25.8 ms, min 20.6 ms.
- `mocap_frames_received` versus `mocap_dropped_frame_ids` — the relay delivered roughly 57 % of the
  source's frame ids, so a large drop count is normal, not a fault.
- `mocap_tracking_invalid` rising means the robot body lost tracking (see item 2 above).

**Do not analyse a swing from this line.** The event is rate-limited to 1 Hz on purpose, so a ball
moving at several m/s aliases into a slow, smooth track. The per-frame record is the observation in
`samples_<run>.csv`: during the tennis lane `true_observation_width` is `112` and the last 12 columns
(`obs100`..`obs111`) are the `ball_hist_pelvis` term - three samples, each `x, y, z, age` in the
pelvis frame, at the 50 Hz control rate. `obs100..obs102` is the same number this line prints, only
per tick. Checked on 2026-11-09: the two agree to 0.0 mm, and a 9.5 s tennis window carried 312
distinct ball positions instead of 9.

A line named `ball_observation_unavailable` instead carries the reason: `ball_observation.no_estimate_yet`
(nothing accepted yet), `mocap_ball.tracking_invalid`, `mocap_ball.payload_unparsable`,
`mocap_ball.body_absent`, and so on.

## Changing the measured values

The transform and the latency are config, with no code default, because they belong to one robot at
one marker mounting:

```yaml
mocap:
  capture_offset_s: 0.020
  rotation_body_to_pelvis_rpy_deg: [-9.463005, 4.868461, 104.660342]
  translation_body_origin_in_pelvis_m: [0.038219, 0.001777, 0.023853]
```

Provenance: the transform is the floor-plane fit of 2026-11-10 (session
`floor6d_20261110T115206`, 8 hand-posed holds). It replaces the 2026-11-09 flange-and-tape
calibration: the rotation changes by 7.395 deg, of which yaw 7.325 deg. It is labelled `fit_unvalidated`: no held-out
posture was recorded, and the translation is uncertain by 10-25 mm because the robot stood at two
floor spots whose offsets differ by about 9 mm. The rotation reproduced to 0.31 deg across data
subsets. `../reports/REPORT-mocap-frame-calibration.md` records the earlier tape measurement. Run
`20261109T100134Z` gives the 20 ms. Edit the file in the release, or edit the repo and redeploy. A
rotation that is not orthonormal, a missing key, a `mocap:` block under `source: stereo`, or a
`mean_error_m` key is refused at load rather than ignored.
