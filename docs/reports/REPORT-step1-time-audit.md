# Step 1: time and identity audit of replay `20261111T115236Z`

Status: **revision 3 — time/identity checkpoint only**. Software audit; nothing else.

No model, gain, contact, training, export or robot action follows. No ratio, no
paired flight and no contact time is claimed. World geometry is off by default.

Superseded: revision 1 (rejected, S1-S7) and revision 2 (partial acceptance). Their
live statements are removed here, not merely header-marked. Both are frozen in
`~/projects/mjlab/logs/diagnostics/x2_step1_review_20261112/`.

## 1. What each timestamp measures

| Signal | Producer | Measures | Acquisition time |
| --- | --- | --- | --- |
| `t_mono`, `t_wall` | `RecordSample()` entry, `hardware_evidence.cc:56` | the row instant | is the row instant, not an acquisition |
| joints, effort, attitude | `SensorBoard` copy later in the same function, `:75` | the value copied **after** the row stamp | **unknown**; the copy time is not logged |
| `sensor_age_us` | `WorstSensorAgeUs` at the call site, `hardware_runtime.cc:1539` | age of the **stalest** armed gated sensor, whole ms | not a pose age; never subtracted |
| `action_age_us` | accepted result to row write, `:71` | result age at the row | not the build delay, not inference duration |
| ball slot age | observation build | read clock minus the sample's capture stamp | `t_row - age` is **not** the capture time |
| simulation state | before `env.step`, `sim_env.py:350-353` | pre-step state | no simulator clock is saved |
| simulation ball | after `env.step`, `:381-384` | post-step ball | same clock as the next state |

Row facts: 252 rows over **5.175184 s**, step median 20.594 ms, range 20.048-21.546 ms.
`action_age_us`: median **9831.5 µs**, max **20059 µs**.

## 2. Three clocks, kept apart

| Clock | Definition |
| --- | --- |
| hardware row time | `t_mono` |
| simulation elapsed time | `state_index × step`, step 0.020 s from the task configuration (**not** stored in the artefacts) |
| row index | the execution counter |

The npz copies the hardware labels, so equal timestamp arrays prove a shared **label**.
Hardware spans 5.175184 s; the simulation advances 251 × 20 ms = 5.020000 s. The
labels therefore diverge by **+39.912 ms at state 63** and **+155.184 ms at the last
row**. Every simulation series is drawn and tabulated on its own clock. A cross-clock
comparison is **refused**: no shared origin and no capture-time evidence exist.

A `--sim-step` override is reported as `caller override (...); not read from the
artefacts`, and a non-positive or non-finite step is rejected.

## 3. Sample identity is unresolved

The provider keeps three history samples and a per-sample `capture_stamp_us`. The
evidence row records only the derived age, so **no source identity reaches the
analysis**. The consequence is stated rather than papered over:

- 756 raw slot reads are kept, each with its row, slot, position and age;
- **0 merged groups**; no acquisition time is synthesised;
- 9 valid reads have an arithmetic `t_row - age` **outside the row interval**. They
  are excluded from time-ordered use, not extrapolated to. This is an arithmetic
  statement about the stand-in, **not** evidence of nine captures before the lane
  started: identity and capture time are both unresolved, so how many acquisitions
  those nine reads represent is unknown;
- oldest raw slot age **112.530 ms**;
- duplicate coordinates stay duplicate reads. They are not evidence of one
  acquisition, and they are not evidence of several.

Revision 2 merged equal coordinates inside a rolling 200 ms window. That was wrong
in both directions and is withdrawn: fresh observations 100 ms apart merged, three
slots of one row merged, a genuine re-read 300 ms later split, and ambiguous midpoints
were still consumed by the geometry path. No merging exists now.

## 4. Validation and refusal

| Condition | Behaviour |
| --- | --- |
| negative age | invalid, reason `negative_age` |
| non-finite position or age | invalid, reason `nonfinite` |
| all-zero slot | invalid, reason `no_sample` |
| row timestamps not finite or not increasing | raise |
| ages not ordered away from slot 0 | raise |
| replay timestamps or joints differ from the lane | refuse, exit 2 |
| `sim_step <= 0`, NaN or inf | raise |
| plot failure | exit 4 |

The reason is computed from the read itself. Deriving it from `valid` previously hid
every negative age behind `None`.

## 5. What is deliberately not produced

- **No world reconstruction by default.** `hardware_side()` is a visualisation helper
  behind `--visualize-assumed-capture`; it declares in its docstring and in its
  `notes` that `t_row - age` is a stand-in, not a capture time.
- **No events.** The event branch is removed. The earlier version accepted
  `--assume-shared-origin` but never applied an origin: it compared hardware absolute
  times near 19 s against simulation elapsed times near 1 s.
- **No ratio, no apex, no contact time, no pairing.**

## 6. Unknowns and the fields that would resolve them

Unknown: pose acquisition time; ball capture time; sample identity; simulator clock;
controller-to-simulator origin; the mocap capture instant (receipt minus a configured
20 ms, not measured).

Minimum future recording fields, none of them acquired here. This is a recording
specification, not approval to record or deploy:

1. per-slot `capture_stamp_us` **and** a sequence number. Note that the provider's
   stamp is itself *receipt minus a configured offset*: it is an approximation, so the
   publisher's source stamp and its clock domain must be recorded too;
2. per-source acquisition **and** receipt stamps with their clock domains, for joints,
   IMU and ball. A `SensorBoard` copy timestamp does **not** recover acquisition time:
   the copy time and the acquisition time are different quantities;
3. the observation-build timestamp, so the read-to-record delay stops being inferred
   from an action age;
4. `env.sim.data.time` per replay frame, so the reconstruction stops assuming a
   fixed step from a common origin;
5. **within-step** contact evidence for the simulator. A once-per-control-step
   `ball_contact` flag can miss an impact shorter than a step, so it cannot certify
   one even when it is present.

## 7. Reproduction

```
cd ~/projects/x2_docker
/home/agiuser/projects/mjlab/.venv/bin/python tools/closed_loop_replay/compare_contact.py \
    --run-dir ~/data/robot234_runs/20261111T115236Z \
    --replay closed_loop_replay_simball \
    --out-dir ~/data/robot234_runs/20261111T115236Z/step1_time_audit_v3 \
    --plots
/home/agiuser/projects/mjlab/.venv/bin/python -m pytest \
    tools/closed_loop_replay/tests/test_timeline_contact.py -q
```

Outputs: `time_audit.csv`, `samples_reads.csv`, `summary.json`, `provenance.json`
(sha256 of the CSV, npz, manifest, chain, four code files, the test file and every
output), `timeline_audit.png`.

Tests: **25 passed**. They check known answers, not the robot: clock separation, step
validation and truthful override provenance, refusal of unordered timestamps, negative
and non-finite read rejection with the right reason, absence of any merging API, and
the simulation series never drawn on hardware labels.

## 7b. Event definitions (implemented, not yet emitted)

`contact_events.py` now separates the quantities the review said were conflated:

| Quantity | Definition |
| --- | --- |
| impact candidate | gap within ±60 mm **and** inside the bed footprint plus ball radius **and** a local minimum of world height **and** an adjacent-sample velocity reversal |
| ballistic apex | maximum of the ball's **own world height** inside one flight; the gap maximum is reported separately as `gap_at_apex_m` |
| flight | bounded by the next near-bed minimum, never across a segment break |
| censored | flight or apex cut by a gap, an invalid read or an endpoint |
| status | `candidate_trajectory_only`, `censored`, `ambiguous`, `rejected`; `confirmed` is never produced |

A candidate 10 m to the side of the racket is rejected by the footprint test. Two
competing minima inside one flight window are marked `ambiguous`, not resolved.
Pairing refuses without an origin mapping, and a match with several candidates inside
the tolerance is returned as `competing` with all of them.

## 8. Limitations

- One run, one replay.
- No acquisition rate is claimed. Identity is unresolved, so counting reads per second
  would count re-reads as acquisitions.
- Read-to-record delays vary per row, and the affected signals use different producer
  paths. There is no reason for them to cancel, and none is assumed.
- Traceability item S7 remains partial: the event path has no CLI, so no contact table
  is emitted yet, and the plot has no command, velocity or uncertainty marks.
