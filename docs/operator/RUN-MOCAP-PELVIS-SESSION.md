# Runbook: multi-posture pelvis calibration session

Status: **procedure only.** No robot motion is authorized by this document. The operator decides that.
Measurement plan: [`../plan/PLAN-mocap-pelvis-multipose-floor-fit.md`](../plan/PLAN-mocap-pelvis-multipose-floor-fit.md).
Tool contract: [`../plan/PLAN-mocap-pelvis-fit-tools.md`](../plan/PLAN-mocap-pelvis-fit-tools.md).

Operator-confirmed conditions for this session: **the robot is posed by hand in damping mode, inside a
safety harness.** There is no controller posture command and no motion primitive.

## What the session must produce

| output | source |
|---|---|
| one world floor plane, in the capture frame | 12 ball placements on the floor |
| one sole plane per robot posture, in the pelvis frame | 12 s records of the leg encoders |
| drift check of the floor plane | 6 more placements at the end |
| held-out check of the fit | 5 reserved postures, declared before the fit |

The fit needs **at least three linearly independent sole normals**. Neutral, forward, backward, left
and right supply four directions with opposite pairs.

## Preflight: exactly one relay stack, and a usable frame rate

Run this before the first record. It takes a minute and it has already caught one real fault.

```bash
source /opt/ros/humble/setup.bash
source ~/aimdk/install/setup.bash 2>/dev/null || source ~/ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ros2 topic info -v /optitrack/frames | grep "Publisher count"
ros2 topic hz /optitrack/frames
```

| observation | meaning |
|---|---|
| `Publisher count: 1` | correct |
| `Publisher count: 2` | **two relay stacks are running.** Both use one MQTT client id per broker, so the broker keeps kicking one session. The rate then varies with the measurement window and holes of 0.6-0.9 s appear. Fix it before recording: the analysis needs no duplicate frame ids. |
| `ros2 topic hz` 120 Hz or more, no gap above 150 ms | correct |
| `ros2 topic hz` 20-110 Hz, changing between runs, gaps above 0.5 s | the relay path is degraded. Do not record. |

A real record passes when it holds **200 or more distinct frame ids with no gap above 100 ms**. At
90 Hz that is 2.2 s, so every 8 s and 12 s record passes comfortably. The wrapper prints this check
after each record.

Where the loss is, if the rate is low: measure both brokers in the same 20 s window. The upstream
broker is `172.21.204.235:1883`, topic `optitrack/motive/frames`. The robot-local broker is
`127.0.0.1:1884`, topic `robot/optitrack/frames`. The ROS publisher is
`~/optitrack_robot_relay/ros2_bridge.py`. A healthy pair gives about 180 Hz at both points.

Measured 2026-11-10 (+08), two relay stacks running: upstream 180.1 Hz, local 41.6 Hz, 78 % of frames
lost between them, `ros2 topic hz` between 22 and 110 Hz depending on the window. After stopping the
duplicate relay stack: upstream 180.0 Hz, local 180.3 Hz, `ros2 topic hz` 123.7 Hz with a 101 ms
maximum gap, and a real 8 s record of 671 frames (95 Hz, maximum gap 57 ms, no gap above 100 ms).
The remaining gap between 180 Hz at the broker and 95 Hz in the file is the python reader with
`--depth 1`, not lost time: no interval is missing.

## Hard conditions

1. **One surface.** Both feet and every ball placement sit on the same surface for the whole session.
   Not a mat for the feet and bare floor for the ball.
2. **Both soles flat during every record, including the floor survey.** A lifted foot or a rock onto
   a pad edge rejects the record. Check visually before each record. The encoders cannot prove flat
   contact: the model's pad set is rigid and coplanar, so only a visual check, the left/right normal
   agreement and the fit residual give evidence. Take one photo of the feet from the side for each
   pose.
3. **The feet carry the robot.** The harness is a catch, not a load path. A harness that lifts the
   robot changes the sole geometry it is meant to measure.
4. **Nobody touches the robot or the ball during a record.** Hands on the robot between records are
   fine. Hands on it during a record are not.
5. **Do not move the markers or the marker mount.** Do not move the capture volume or recalibrate
   OptiTrack during the session.
6. **Never reuse an output directory.** The logger overwrites its CSVs without a warning.

## Pose set

Target tilts are goals, not commands. The actual tilt is measured from the encoders afterwards, so an
approximate pose is acceptable. What is **not** acceptable is a lifted foot or a moving hold.

| record | pose | instruction | target |
|---|---|---|---|
| `pilot_n0` | neutral | Stand the robot with both feet flat and parallel, weight even, knees slightly bent. **Do not squat**; keep the ankle pitch above about -15 deg so it has travel in both directions. | pelvis near level |
| `pilot_pitch_fwd` | forward lean | Push the pelvis forward slowly until the torso is over the toes. Keep both heels down. Stop if a heel lifts. | 6-10 deg pitch |
| `pilot_pitch_back` | backward lean | Lean the pelvis back until the weight moves to the heels. Keep both toes down. Stop if a toe lifts. | 6-10 deg pitch |
| `pilot_roll_left` | roll left | Shift the pelvis sideways over the left foot. Keep both soles flat. Stop if the right foot starts to unload or slide. | 5-8 deg roll |
| `pilot_roll_right` | roll right | Mirror of the above over the right foot. | 5-8 deg roll |

The ankle roll range is **±15 deg**, so 5-8 deg leaves margin. The ankle pitch range is **-46 to
+26 deg**, which is why the neutral pose must not be a deep crouch: a crouch sits near the negative
limit and blocks the forward lean.

**The tilt must come from the joints, with both soles on the floor.** Keep the feet in the same two
spots for the whole session where that is convenient. Do not produce a tilt by rocking the robot onto
a toe or a heel edge: the encoders then report a foot plane that is not the floor plane, and the fit
absorbs the difference as a transform error.

Practical trick: hold the lean by resting the torso against a fixed padded support at the right
height. The operator then only guides the robot, and the hold becomes passive. A passive hold is
much easier to keep inside 3 mm and 0.2 deg for 8 s.

## Order of work

Block 1, floor and pilot. About 20 min including placement.

| step | records | duration each | notes |
|---|---|---|---|
| 1 | `floor_fit_01` .. `floor_fit_12` | 8 s | 12 placements, 2 m x 2 m spread, ball unsupported, hand removed |
| 2 | `floor_check_01` .. `floor_check_06` | 8 s | 6 reserved placements, same rules, never used in the fit |
| 3 | `pilot_n0`, `pilot_pitch_fwd`, `pilot_pitch_back`, `pilot_roll_left`, `pilot_roll_right` | 12 s | leave the ball at one visible floor reference for all five |
| 4 | send block 1 for review | — | the fitter reports pass or reject per record |

Block 2, repeats and validation, only after block 1 passes.

| step | records | duration each | notes |
|---|---|---|---|
| 5 | `repeat2_<pose>` x5 | 12 s | second visit to each accepted pose |
| 6 | `repeat3_<pose>` x5 | 12 s | third visit, poses in reverse order |
| 7 | `pose_check_01` .. `pose_check_05` | 12 s | held out: one new neutral, two intermediate tilts, two combined pitch-and-roll |
| 8 | `floor_end_01` .. `floor_end_06` | 8 s | back at the initial posture, 6 distributed placements |
| 9 | optional: `ball_centre_00`, `ball_centre_180` | 8 s | ball resting, rotated 180 deg in place between the two records |

That is 15 fit postures, 5 held-out postures, 12 fit floor placements, 6 reserved and 6 end-check
placements. About 8 min of raw data plus placement and transitions.

## Ball placements

- Spread 12 placements over about **2 m x 2 m**. Include the area around the feet.
- Stay outside the robot's motion envelope: the ball must not be touched or shadowed by the robot.
- Do not place them in one line or a narrow strip; the fit rejects a degenerate spread.
- Keep roughly the same ball orientation at every placement.
- The ball rests unsupported. Remove the hand, then start the record.
- Label each placement in the manifest. Labels are names, not coordinates.

## Recorder commands

Run on the robot with ROS and the vendor workspace loaded:

```bash
source /opt/ros/humble/setup.bash
source ~/aimdk/install/setup.bash 2>/dev/null || source ~/ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd ~/xyfff/mocap_logger

SESSION="$HOME/mocap_log/floor6d_$(TZ=Asia/Shanghai date +%Y%m%dT%H%M%S%z)"
RECORD=pilot_n0
DURATION=12          # 8 for a floor placement

OUT="$SESSION/$RECORD"
if [ -e "$OUT" ]; then printf 'Refuse existing output: %s\n' "$OUT"; else
  python3 mocap_logger.py --duration "$DURATION" --groups leg --depth 1 --no-ball --out "$OUT"
fi
```

- Set `SESSION` once. Change only `RECORD` and `DURATION` afterwards.
- `--no-ball` disables the camera ball estimate only. The OptiTrack ball record is unaffected.
- `--depth 1` keeps the receipt stamps tight. A deeper queue adds queue time to every stamp.
- Start the record only after the hold is still. Wait 2 s after the visible motion stops.
- The analysis trims the first and last 2 s.

## Manifest

`$SESSION/manifest.csv`, one row per record:

```text
record_id,purpose,repeat_id,pose_label,ball_location_label,operator_contact_ok,notes
floor_fit_01,floor_fit,1,neutral,p01,yes,
pilot_n0,pose_fit,1,neutral,ref,yes,hand-posed damping, harness as catch only
```

`purpose` is one of `floor_fit`, `floor_check`, `pose_fit`, `pose_check`, `floor_end`.
Assign it **before** the fit. `repeat_id` is `pilot`, `repeat2` or `repeat3`. A rejected record is
kept, with the reason in `notes`.

## Check after each record

Look at the recorder summary and the pose:

1. Both soles flat, no heel or toe lift, no rocking.
2. The robot did not move during the record.
3. The mocap reported both bodies valid. A body that is out of the capture volume is absent, not
   zero.

If a record fails any of these, fix the pose and record it again under a new name. Do not delete the
failed record.

## Stop conditions

Stop the session, without deciding to continue, on: foot slip, a foot that will not stay flat, a
loose marker mount, an OptiTrack restart, an unexplained change of surface, or any safety fault.
Report it. A session with two safe postures is a result of the form `insufficient excitation`, not a
failure to hide.

## What to send back

```bash
sshpass -p 1 ssh agi@172.21.204.234 'tar cf - -C ~/mocap_log <session>' | tar xf -
```

Send the whole session directory, including the manifest and every rejected record. The parent runs:

```bash
python3 tools/mocap_pelvis_fit.py postures --session <session>
python3 tools/mocap_pelvis_fit.py floor    --session <session>
```

and reports which records pass, the measured normals, and the condition number before block 2 starts.
