# Run a tennis simulation A/B: latest-three versus spaced ball history

Status (2026-11-25, 20:10 +08): the two simulation tennis configs now ship `history: spaced`
(`x2_tennis.yaml` for the stereo estimate, `x2_tennis_mocap.yaml` for the simulator's own ball), so
this A/B no longer needs two files: it toggles the shared block-level key
`hardware.ball_observation.history` in `x2_tennis_mocap.yaml` and changes nothing else.  The earlier
file pair `x2_tennis_mocap_replay[_spaced].yaml` is retired; the backed-up copies are in
`~/data/config_backup_20261125/`.  The **closed-loop spaced run is not tested**.

## 1. What the A/B changes

The 112-wide tennis export reads three ball samples in the `ball_hist_pelvis` term.  The selector
decides which accepted samples fill those three slots.  Both modes use the same accepted samples,
the same capture stamps, the same ages at the read and the same padding rule.

| mode | slot 0 | slot 1 | slot 2 |
| --- | --- | --- | --- |
| `latest` (default) | newest accepted sample | second-newest accepted sample | third-newest accepted sample |
| `spaced` | newest accepted sample | newest retained sample at or before slot 0 capture stamp minus 60 ms | newest retained sample at or before slot 0 capture stamp minus 120 ms |

`spaced` keeps at most 64 accepted samples.  It never interpolates, never invents a timestamp and
never relabels a position.  If no retained sample reaches a target, the slot repeats the oldest
retained sample.  At a stream gap, slots 1 and 2 can repeat one sample.  The repeated slots keep
that sample's true capture stamp and true age.  Slot 0 is the same sample and age in both modes.

The selector clears retained samples on an engagement reset and on a capture-stamp epoch change.
A motion-capture `frame_id` counter restart is a separate stream epoch: in `spaced` mode it cuts
the retained ring to the held newest sample immediately, and the next accepted sample starts the
ring alone.  In `latest` mode that event changes nothing.  Readiness, hold, ordering and refusal
semantics are unchanged.

## 2. Exact configurations

| run | config | difference |
| --- | --- | --- |
| baseline | `x2_tennis_mocap.yaml`, `history: latest` | one key set to the shipped selector for the trial |
| spaced | `x2_tennis_mocap.yaml`, `history: spaced` | the file as shipped |

`x2_tennis_mocap.yaml` lives in `x2_controller/x2_rl_deploy_controller/config/hardware/`.  The
block-level key is the shared selector, so the same toggle applies to `x2_tennis.yaml` on the
stereo lane.  Both arms use the same replay publisher:
`tools/tennis_shadow/publisher_mocap_replay.json`.

The fixed 60/120 ms spacing has no config key.  A different spacing is a new mode, not a new
number in the same evidence.

## 3. Preflight

Run these **inside `x2-humble`** before a launch. `--check-config` does not start the controller.

```bash
cd /work/x2_docker
./start_controller.sh --config x2_tennis_mocap.yaml --check-config
```

Run it once per arm: the preflight also fails on a `history` value the parser does not accept, so a
typos in the toggle is caught before a launch.

The policy export named by the config must be installed.  A missing export makes the preflight
refuse the launch.

## 4. Launch the baseline

Terminal 1, **on the host**: this restarts the shared simulator. Use it only when available.

```bash
cd ~/projects/x2_docker
BALL_PUBLISHER_CONFIG=/work/x2_docker/tools/tennis_shadow/publisher_mocap_replay.json \
  ./start_harness.sh --tennis
```

Terminal 2, **inside `x2-humble`**, starts the baseline controller.  The baseline is the shipped
file with the selector set to `latest` for this run:

```bash
cd /work/x2_docker
CFG=x2_controller/x2_rl_deploy_controller/config/hardware/x2_tennis_mocap.yaml
sed -i 's/^    history: spaced$/    history: latest/' $CFG
grep -n '^    history:' $CFG          # must print: 131:    history: latest
./start_controller.sh --config x2_tennis_mocap.yaml
```

Use the normal tennis engagement procedure from the same starting pose. The ball release is a separate input: press `r` after the same wait in each trial. Stop the trial and let the controller exit normally so it writes the evidence files.

## 5. Launch the spaced run

Stop the baseline controller. Restore the same initial simulator state, including the ball weld (GUI Reset), and use the same publisher profile. For a matched trace phase, also restart the replay from the same point. In the container, put the selector back and start the spaced arm:

```bash
cd /work/x2_docker
CFG=x2_controller/x2_rl_deploy_controller/config/hardware/x2_tennis_mocap.yaml
sed -i 's/^    history: latest$/    history: spaced/' $CFG
grep -n '^    history:' $CFG          # must print: 131:    history: spaced
./start_controller.sh --config x2_tennis_mocap.yaml
```

Engage the same way.  Use a fresh evidence directory or a new run stamp if both runs must be kept
apart.

## 6. What to check

- Both preflights pass.
- The controller startup line names `source=mocap` and the replay topic
  `/x2/sim/mocap/frames`.
- The manifest field `ball_observation_history` and the startup line record `latest` or `spaced`,
  so the two runs are identifiable from their own evidence.
- Filter `samples_<run>.csv` to `active_policy_identity=tennis` and `true_observation_width=112`. The ball history is `obs100` through `obs111`, regardless of the padded CSV width.
- In `spaced` mode, slot 0 is the newest sample. After warm-up, before age clipping, and with enough retained history, `obs107 - obs103` is at least 0.060 s and `obs111 - obs103` is at least 0.120 s (allow for float rounding). These differences come from actual sample stamps, not assigned offsets. A repeated selection keeps its original age.
- In `latest` mode, the three slots are the three most recently accepted samples.

The `obs` ages are the actor's values: the adapter clips each age at 1.0 s.  The provider's true
age for the newest sample is derived from the 1 Hz `ball_observation` event's `capture_stamp_us`
and the event time.  The 1 Hz line is rate-limited; do not use it to reconstruct a swing.  Use the
per-tick observation columns for that.

## 7. Focused local checks

```bash
cd /home/agiuser/projects/x2_docker/x2_controller/x2_rl_deploy_controller
g++ -std=c++17 -O1 -I include -I /usr/include/eigen3 \
  tests/ball_sample_store_tests.cc src/ball_sample_store.cc -lyaml-cpp \
  -o /tmp/x2_ball_sample_store_tests
/tmp/x2_ball_sample_store_tests
```

The config parser cases are in `x2_hardware_logic_tests`, a host target of
`build_controller.sh`.  The provider wiring and frame-id-restart case are in
`x2_mocap_ball_provider_tests`, which needs the ROS 2 container and is registered with ctest.

## 8. Limits

- This document does not claim a policy outcome, a contact change or a hardware result.
- The two runs use one publisher fixture and one policy export.  A different publisher or policy
  is a different experiment.
- The A/B changes the history selection only.  It does not change the publisher, the measured
  transform, the physical configuration, the action layout or the observation layout.
