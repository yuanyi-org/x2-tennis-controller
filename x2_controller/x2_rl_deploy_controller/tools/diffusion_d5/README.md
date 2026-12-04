# diffusion_d5 tooling (bundle lane)

Simulation-only offline tooling for the X2 D5 diffusion bundle.  These tools prepare and check
the artifact closure that `src/diffusion_bundle.cc` loads, and the cross-language numerical
fixture that the numerics harness consumes.  They never train, never launch a
simulator/controller/robot, never write into a model store or the mjlab checkout, and never
modify a frozen source.

## Files

| File | Purpose |
| --- | --- |
| `fixture_schema.py` | Frozen `x2-d5-numeric-fixture-v1` layout: pure-Python world-state probe, fixture assembly and schema validation (no torch/ONNX). |
| `world_motion.py` | Frozen reference-motion extraction: pelvis root alias, 20 tracked bodies from the contract, float32 canonicalisation. `load_reference_frames` reads a full clip; `load_reference_window` is the frozen nine-row oracle entry point (numpy only). |
| `guidance_reference.py` | Schema/validation for the optional `x2-d5-guidance-reference-v1` world-state table and the member-contract binding (pure Python, no numpy). |
| `export_guidance_reference.py` | Export one guidance-reference table from the ORIGINAL tracking NPZ through `world_motion.load_reference_frames`. |
| `make_bundle_fixture.py` | Structural bundle fixture (synthetic bytes, real hashes) for the C++ closure tests; the `valid` case installs one guidance reference and the `flow_*` cases exercise the schema-2 flow descriptor (one valid, five refusals). |
| `build_bundle.py` | Assemble one real `descriptor.json` and copy the frozen closure into a NEW private output; `--sampler-method euler_x0` emits the schema-2 flow shape. |
| `emit_stats.py` | Convert the frozen statistics-only `projection.npz` into the bounded stats artifact. |
| `export_bootstrap_encoder.py` | Export the missing bootstrap encoder `reference[1,68] -> latent[1,32]` from the same frozen mixed-10k VAE. |
| `emit_oracle_fixture.py` | Emit the single source-bound Python oracle fixture: `x2-d5-numeric-fixture-v1` (DDIM, default) or `x2-d5-numeric-fixture-v2` (flow, `--sampler euler_x0`). |
| `check_source_descriptor.py` | Compatibility probe: assemble a scratch closure from the FROZEN, unchanged legacy descriptor plus the selected member contract/motion. |
| `read_window_trace.py` | Byte-layout authority for the controller's `X2_DEBUG` per-cycle trace (`d5-window-*.bin`): header, records, window/latent/action blocks. |
| `visualize_x2_state.py` | Render the 135-D state window as X2 poses: least-squares IK on the 20 observed body origins, one labelled PNG per row, optional contact sheet, GIF and CSV report. |
| `tests/test_bundle_tools.py` | Tooling self-test: fixture, descriptor rules, source-descriptor seam, `build_bundle.py` guards. |
| `tests/test_fixture_schema.py` | Executes world-state/fixture construction and the stats-artifact seam; checks the shared schema against an independently written key/shape list. |
| `tests/test_guidance_reference.py` | Guidance-reference exporter, frame reader and `build_bundle --guidance-reference` self-test. |

## State window visualiser (`visualize_x2_state.py`)

Renders one **entry** of one **record** as robot poses.  Terms are fixed in
[`docs/glossary.md`](../../../../docs/glossary.md): a row is one 167-value token (135 state + 32
latent), a window is 41 rows of one denoised trajectory, a tick is one controller cycle (50 Hz), a
record is the window binary of one controller process, and an entry is one cycle's block inside it.

Requires `mujoco`, `numpy`, `scipy`, `pillow` and (for the fallback backend) `matplotlib`; it reads
the bundle's `descriptor.json` and `stats.json` and mjlab's `x2_ultra.xml` (auto-located, or
`--model`).

```bash
python3 visualize_x2_state.py --list-records                 # which records exist
python3 visualize_x2_state.py --record FILE --list-entries    # first 20 entries, then a summary
#   --limit N lists N entries, --limit 0 lists all
python3 visualize_x2_state.py --record FILE \
    --entry 2 --bundle-dir config/rl_model/flow36-baseline --out /tmp/x2_vis --sheet --gif
#   --trace is the old name of --record; --record-index an alias of --entry; --list of --list-entries
```

What each image states, and why:

- the row, whether it is past/current/executed/future, and whether its state and latent channels are
  clean (measured or restored) or generated;
- the reprojection residual of the IK fit.  MEASURED on real flow records: 0.1 mm on the current
  row, about 1 mm on the guided keyframe rows, 4-10 mm on generated rows.  A residual above 50 mm
  marks the row LOW CONFIDENCE instead of drawing it as if it were a measurement;
- for the row the entry executed, a second panel from the decoded action
  (`q = default + action_scale * raw`), which is an independent cross-check of the whole chain.

Limits: nine of the 31 joints move no observed origin (ankle roll, wrist pitch/roll, right wrist
yaw, head yaw/pitch) and stay at the default pose.  The twenty origins are positions only, so a
row whose state block is the raw-zero token has no pose and is reported, not drawn.  The state is
expressed in the row-8 frame, so the ground height is unknown: `--floor` draws a plane at
`-rebase_z`, which is an assumption about the terrain, not a measurement.  A record holds only its
first `cycle_trace_records` entries (default 512, 10.2 s at 50 Hz, 28.5 MB).

Operator procedure, options and measured reference values:
[`docs/operator/STATE-WINDOW-VISUALIZER.md`](../../../../docs/operator/STATE-WINDOW-VISUALIZER.md).

## Bounded stats artifact schema

Plain JSON with the four statistics arrays plus an OPTIONAL source identity:

```json
{"state_mean": [135], "state_std": [135], "latent_mean": [32], "latent_std": [32],
 "statistics_sha256": "<optional, 64 lowercase hex>"}
```

- `statistics_sha256` is the SOURCE statistics identity recorded by the training pipeline.  It is
  **not** a self-hash of this JSON; the closure identity of the artifact is the asset SHA-256
  computed over the bytes actually consumed.  Both identities stay separate.
- The statistics are DOUBLE precision end to end: the P0 headers store
  `DiffusionBundleContract::state_mean/state_std/latent_mean/latent_std` and
  `FeatureStats::mean/std` as `std::vector<double>`.  Parsing, storage and the descriptor/artifact
  equality check all use double, with no float32 rounding anywhere.
- The standard-deviation floor is applied in double: exactly `1e-6` passes, one source-double ulp
  below `1e-6` is rejected (`stats_std_floor_exact` / `stats_std_floor_ulp_below` fixture cases).
  The floor is checked before any graph token is cast to float32.
- Means only have to be finite.  Standard deviations must be finite and `>= 1e-6`.
- Widths are 135/135/32/32 and the values must equal the descriptor `statistics` block exactly.
  That inline block keeps exactly the four arrays (no `statistics_sha256`).  The 135 width is the
  CONTROLLER LANE width (`diffusion_types.h`, `kStateDim`), not necessarily the width of the model:
  see the reduced-layout mode below.
- Action metadata (joint order, defaults, scales, gains) stays float32; the schedule and every
  graph tensor stay float32.

### Reduced state layouts (`--source-slices`, `--source-report`)

A model trained on a reduced state representation carries fewer state channels than the controller
lane is compiled for, and the lane refuses a narrower statistics array.  `emit_stats.py` therefore
places the source channels at their lane positions and fills the rest:

```sh
python3 emit_stats.py --projection PATH/projection.npz --out NEW_DIR \
    --source-slices root_rot6d:0:6,root_angular_velocity:6:9,body_positions:9:69,body_linear_velocities:69:129
# or read the same layout from the D5 export gate's REPORT.json, which avoids a transcription:
python3 emit_stats.py --projection PATH/projection.npz --out NEW_DIR --source-report PATH/REPORT.json
```

Rules: every source channel keeps its own value and position; the lane channels the model does not
own receive `mean 0.0` / `std 1.0`; the source layout must tile `[0, width)` exactly and every
named group must exist in the lane layout, or the tool refuses.  The output report lists the
source layout, the dropped lane groups and the filled channels.  A model without those channels
never reads the filler: the lane-token adapter in
`mjlab/src/mjlab/tasks/tracking/diffusion/lane_adapter.py` gathers the model's channels out of the
lane token and the lane keeps the filler channels from its own input.

`emit_stats.py` reads the optional identity from the `projection.npz` `metadata` JSON.  The
numerics lane's `ParseStateLatentStats` accepts the same optional key.

## Numeric fixture schema (`x2-d5-numeric-fixture-v1`)

Top-level keys are exactly `schema_version`, `input`, `expected`; every array is a plain nested
list (never a `{shape, values}` wrapper).  No host paths appear in the fixture: ONNX paths are
command-line arguments of the harness.

```text
input   state_mean[135] state_std[135] latent_mean[32] latent_std[32]
        alpha_bar[1001] action_scale[31] action_offset[31] selected_plan_row (0..32)
        world_states: [9 x {root_position[3] root_quaternion_wxyz[4]
                            root_linear_velocity[3] root_angular_velocity[3]
                            body_positions[20][3] body_linear_velocities[20][3]}]
        raw_latents[8][32] conditioning[99] initial_noise[41][167]
expected hybrid_states[9][135] normalized_tokens[41][167]
         clean_mask{state_clean[41] latent_clean[41]}   (0/1)
         step_ids[20][41][2] samples[20][41][167] x0_hat[20][41][167]
         raw_latent_plan[33][32] selected_action[31] physical_target[31]
```

- `normalized_tokens` is the assembled clean window produced by the reference packer: rows 0..8
  state, rows 0..7 latent, unknown entries zero.
- `samples[j]` is the PRE-JUMP denoiser input of jump `j`; `step_ids[j]`/`x0_hat[j]` are that
  jump's step ids and x0 prediction.
- `raw_latent_plan[i]` is the denormalized latent of window row `8 + i` after the last jump.
- `selected_action` decodes `raw_latent_plan[selected_plan_row]` with `input.conditioning`;
  `physical_target = action_offset + action_scale * selected_action` (no clamp, no filter).
  `action_offset` is the frozen deployment `default_joint_position`, `action_scale` is the frozen
  deployment `scales`, matching `BuildAdapterTarget` (`default + action * scale`).
- Comparison is owned by the C++ harness at `atol = rtol = 1e-5`; this tooling never loosens the
  tolerance and never substitutes a self-consistency oracle.

## Numeric fixture schema (`x2-d5-numeric-fixture-v2`, flow)

The flow (Euler x0) fixture shares the v1 `input`/`expected` layout with three differences, so a
DDIM fixture and a flow fixture never share a schema string:

```text
input   state_mean[135] state_std[135] latent_mean[32] latent_std[32]
        action_scale[31] action_offset[31] selected_plan_row (0..32)
        world_states: [9 x {...}]  raw_latents[8][32]  conditioning[99]
        initial_noise[41][167]
        sampler: {method: "euler_x0", max_level: 1..1000, steps: 1..64, levels[steps+1]}
expected hybrid_states[9][135] normalized_tokens[41][167]
         clean_mask{state_clean[41] latent_clean[41]}
         step_ids[steps][41][2] samples[steps][41][167] x0_hat[steps][41][167]
         final_tokens[41][167]
         raw_latent_plan[33][32] selected_action[31] physical_target[31]  (optional)
```

- `input.alpha_bar` is absent: the Euler loop needs no diffusion schedule.
- `input.sampler.levels` must EQUAL `BuildFlowGrid(max_level, steps)`, the half-to-even grid
  `levels[i] = round(max_level * (steps - i) / steps)`; a merely plausible ladder is refused.
- `samples[j]` is the pre-update denoiser input of update `j`; `final_tokens` is the window after
  the last update and mask restore. `raw_latent_plan`, `selected_action` and `physical_target` are
  optional because they need a decoder, which the sampler comparison does not.
- The C++ harness reads `--sampler euler_x0` for this schema and `--sampler ddim` for v1; a sampler
  flag that contradicts the fixture schema is refused.

## Guidance reference (`x2-d5-guidance-reference-v1`)

The guided diffusion path fixes reference frames `f+16` and `f+30`.  The existing VAE motion
table (`q`/`dq`/`anchor_quat_wxyz`) cannot supply the full 135-channel state, so an OPTIONAL
ordered `guidance_references` list is added to the bundle descriptor.  Each entry is
`{ "id", "member_id", "path", "sha256" }`: a display id, a VAE cohort member, a
bundle-relative table and its digest.  The id is a plain file-name token (`[A-Za-z0-9._-]`, not
`.`/`..`) because the tooling writes `references/<id>.json`.  A bundle without the list installs
no guided references and keeps the unguided `a+7` path; a bundle can list any member of its
frozen cohort, not only the bootstrap member.

The table is compact JSON (`src/diffusion_guidance.cc`, `guidance_reference.py`):

```json
{
  "format": "x2-d5-guidance-reference",
  "schema_version": 1,
  "member_id": "<VAE cohort member id>",
  "source_motion_sha256": "<64 lowercase hex: SHA-256 of the source tracking NPZ>",
  "control_hz": 50.0,
  "body_names": ["pelvis", "..."],
  "member_contract_json": "<OPTIONAL exact member contract.json text>",
  "frames": [{"root_position": [3], "root_quaternion_wxyz": [4],
              "root_linear_velocity": [3], "root_angular_velocity": [3],
              "body_positions": [20, 3], "body_linear_velocities": [20, 3]}]
}
```

Rules: at least 17 frames (the minimum that supplies the near `f+16` keyframe), 50 Hz, all
values finite, every root quaternion non-degenerate, `member_id` a member of the frozen VAE
cohort, `body_names` the diffusion bootstrap contract order, and the root pose/twist the same
pelvis body as body slot 0 (exact float32 equality).  No resampling.  Future keyframe states are
clean; the future latents stay generated.

The bootstrap member needs no extra field.  Any other cohort member must embed its original
exact `member_contract_json`; the closure loader binds those bytes to that member's
`files.contract.json` digest in the UNCHANGED source VAE descriptor, and the guidance loader
checks the shared model id and the bootstrap body order.  No source contract or descriptor is
rewritten.

Export one table from the original tracking NPZ (host Python + numpy):

```sh
python3 <this dir>/export_guidance_reference.py \
  --motion <ORIGINAL_TRACKING_NPZ> \
  --member-contract <SRC>/mixed/<member>/contract.json \
  --out <NEW_PRIVATE_DIR>/references/serve_l.json \
  [--start-frame 0] [--frames N] [--overwrite] [--frozen-root DIR]
```

The tool verifies `sha256(NPZ) == provenance.motion_sha256`, uses the contract's
`tracked_bodies`/`tracked_body_indices` mapping, requires the frozen 50 Hz rate, refuses a clip
shorter than 17 frames or an existing output without `--overwrite`, and embeds the exact member
contract bytes.  Then attach it to a bundle with `build_bundle.py --guidance-reference
<ID>=<PATH>` (repeatable), which validates the cohort member binding, copies the table to
`references/<ID>.json` and emits the descriptor entry.

`diffusion_bundle_tests` checks the declaration, the hashed bytes and the cohort-member
association; `diffusion_guidance_tests` checks the table contents, the member binding, the
one-time XY/yaw alignment (height preserved) and the `2 -> 1 -> finished` selection boundaries.

## Descriptor rules (mirror of `src/diffusion_bundle.cc`)

The descriptor shape is one choice. `schema_version: 1` is the frozen `family:
"diffusion_tracking"` closure with a `schedule` block and `dimensions.ddim_updates` (20), exactly
as before. `schema_version: 2` is the `family: "flow_tracking"` closure: it REQUIRES a `sampler`
block `{method: "euler_x0", max_level: 1..1000, steps: 1..64, levels[steps+1]}`, REQUIRES
`dimensions.step_updates` equal to `sampler.steps`, REFUSES a `schedule` and refuses
`dimensions.ddim_updates`, and declares no `guidance_references`. The declared `levels` must equal
the grid `BuildFlowGrid(max_level, steps)` derives from the pair; a mismatch is refused. Any
family/schema/sampler contradiction (schema 1 with a `sampler` or `flow_tracking`, schema 2 with a
`schedule`, `diffusion_tracking` or no `sampler`) is refused. `build_bundle.py --sampler-method
euler_x0 --flow-steps N --flow-max-level M` emits the schema-2 shape and derives the levels with the
same half-to-even rule; a flow build refuses `--guidance-reference`.

Rejected: `simulation_only != true`; guided or unknown `task_mode`; wrong `family` or
`schema_version`; any dimension that differs from the frozen constants
(135/32/167/99/31, window 41, current row 8, past 8, future 32, 20 DDIM updates, 0.02 s); a
missing or empty task identity string; `backend.name != "cpu_ort"`; an empty `bootstrap_member`
(a cohort may declare its own member id, for example `vgk001`); an action contract that is not the frozen 31-joint order or has non-positive
scales/KP; non-finite statistics, a non-finite mean or a standard deviation below 1e-6; a
schedule that is not 1001 finite levels with `alpha_bar[0] == 1.0` and strictly decreasing, or
`eta != 0`; defaults other than warning 4 / source age 0.5 s / future skew 0 s; an asset path that
is absolute, escapes the bundle directory or duplicates another asset; a declared SHA-256 that
does not match the bytes actually loaded.  A `guidance_references` display id must be a plain
file-name token and its table's `member_id` must match the declaration.  A non-bootstrap cohort
member reference must embed its exact `member_contract_json`, which must hash to that member's
`files.contract.json` digest in the source VAE descriptor; a member that is not in the source
cohort is rejected.  No source contract or descriptor is rewritten.

Cross-asset identity checks are **identity only, never a compatibility matrix**.  The source legacy
VAE descriptor is copied UNCHANGED as provenance and is never rewritten:

- `model_id` is the VAE student/cohort identity and must equal the declared `vae_identity`;
- for a v2 descriptor the root `contract_id` IS the selected member action/frame contract identity
  and must equal the declared `contract_identity`;
- for a v3 descriptor the root `contract_id` is the COHORT identity and is deliberately NOT compared
  with the member contract.  The selected member is the unique entry whose `teacher_id` equals
  `bootstrap_member`, and that member's `contract_id` must equal the declared `contract_identity`;
- the selected member's `contract.json`/`motion.json` hashes must equal the loaded D5 assets, and
  the reused VAE contract must declare the same joint order, defaults, scales, gains, semantics,
  anchor and IMU source as the D5 action contract;
- the source `encoder.onnx`/`decoder.onnx` hashes are validated **structurally only** (present,
  64-hex).  They name the ORIGINAL legacy exports (legacy decoder output `actions`), not the
  re-exported D5 runtime graphs (D5 decoder output `action`), so they are never required to equal,
  or differ from, the D5 runtime hashes.  The D5 encoder/decoder bytes are still hashed strictly by
  the D5 asset closure and validated by the D5 ONNX path;
- the stats artifact (with or without the optional source identity) must equal the descriptor
  statistics block.  A missing artifact is a load error; nothing is substituted.

### Identity map (do not confuse these)

| Field | Meaning |
| --- | --- |
| `task.vae_identity` | VAE student/cohort `model_id` from the source legacy descriptor |
| `task.contract_identity` | selected member action/frame contract (v2 root `contract_id`, v3 member `contract_id`) |
| `task.projection_identity` | statistics-only source identity (for example the `projection.npz` / `statistics_sha256`) |
| `task.model_identity` | the D5 diffusion denoiser identity |
| parity evidence | the active diffusion semantic identity and the compatible legacy checkpoint identity are reported by the parity gate; they are NOT VAE cohort/member identifiers |

### P0 header comment (applied by the interfaces lane)

`diffusion_bundle.h` now documents the same distinction (applied 2026-10-08): "The
`vae_descriptor_json` asset is an UNCHANGED source VAE descriptor, retained as provenance.  Its
source encoder/decoder digests are not the runtime D5 re-export digests.  Bind the source model ID
and selected member's contract/motion; V3 root `contract_id` is the cohort ID.  Current D5 graph
bytes are bound separately by `denoiser_onnx`/`encoder_onnx`/`decoder_onnx` assets."  This lane copies
that header byte-identically and does not modify it.

## Frozen sources (PLAN-frozen.md section 7)

| Role | Path (mjlab root) | SHA256 |
| --- | --- | --- |
| Diffusion denoiser | `logs/diffusion/d2-no-mixtures-bulk/checkpoint-best.pt` | `252fb3a8ddd8da98f8cd3c8890328bec38aa5107767b13a576e5db8a43b956ae` |
| Statistics only | `logs/diffusion/d1-bulk-no-mixtures/offline/projection.npz` | `e258cf27bdfd7e9e3d81762287f1afd992738e0c5f6c81222e8c1b2c065217fe` |
| VAE cohort member | `logs/distillation/mixed-10k/checkpoint-final.pt` | `69891dffb59af31539388e40041efe30242a2028f2876b746d1f7c5ef44ac117` |
| Cohort manifest | `configs/distillation/x2_tennis_mixed.yaml` | `587550f26345a278f14c350404be11843dca379d708c2a3c418f0aa8340f9b2d` |
| Active contract | `docs/plans/beyondmimic_diffusion_d1_no_mixtures_contract.yaml` | tracked, read at run time |

The denoiser and decoder ONNX bytes are reused from the accepted parity export
(`logs/diagnostics/diffusion-d5-parity-20261008-run8/`).  The bootstrap encoder, motion table and
action contract come from the same frozen VAE.  No newer VAE is substituted.

## Real mjlab APIs used

The model-dependent tools call only existing frozen APIs:

- `replay_integration.load_active_contract`, `load_normalizer_bundle`, `load_denoiser`,
  `load_vae_decoder` (the same calls as the accepted parity gate `validate.py:_run`);
- `state.WorldState`, `state.world_to_hybrid`;
- `noising.apply_clean_mask`, `noising.clean_mask`;
- `sampler.ddim_jump` (the production DDIM jump);
- `distillation.export.EXPORT_OPSET`, `distillation.export._EncoderGraph`,
  `distillation.export._graph_metadata` for the bootstrap encoder export.

API existence and signatures were verified against the installed mjlab (`inspect.signature`) —
see `evidence/bundle/validation.log`.

## Commands

CPU-only, no sync, from the mjlab root for the model tools:

```sh
export CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1
export UV_PROJECT_ENVIRONMENT=/home/agiuser/projects/mjlab/.venv
```

1. Statistics artifact (fast, host Python + numpy):

```sh
uv run --no-sync python <this dir>/emit_stats.py \
  --projection logs/diffusion/d1-bulk-no-mixtures/offline/projection.npz \
  --out <NEW_PRIVATE_DIR>/stats
```

2. Bootstrap encoder (frozen checkpoint; expected cost 2-5 min, CPU):

```sh
uv run --no-sync python <this dir>/export_bootstrap_encoder.py \
  --repo-root "$PWD" \
  --contract docs/plans/beyondmimic_diffusion_d1_no_mixtures_contract.yaml \
  --vae-checkpoint logs/distillation/mixed-10k/checkpoint-final.pt \
  --vae-manifest configs/distillation/x2_tennis_mixed.yaml \
  --vae-member tennis_001 --model-id <VAE_DESCRIPTOR_MODEL_ID> \
  --contract-id <VAE_DESCRIPTOR_CONTRACT_ID> \
  --out <NEW_PRIVATE_DIR>/encoder
```

3. Bundle closure (fast, host Python; copies the frozen bytes into a new directory).  The source
descriptor and the selected member contract/motion are the FROZEN artifacts, copied unchanged:

```sh
SRC=/home/agiuser/projects/x2_docker/x2_controller/x2_rl_deploy_controller/config/rl_model
python3 <this dir>/build_bundle.py --out <NEW_PRIVATE_DIR>/bundle \
  --denoiser-onnx <parity>/denoiser.onnx \
  --encoder-onnx <NEW_PRIVATE_DIR>/encoder/encoder.onnx \
  --decoder-onnx <parity>/vae_decoder.onnx \
  --stats-json <NEW_PRIVATE_DIR>/stats/stats.json \
  --motion-json "$SRC/mixed/tennis_001/motion.json" \
  --vae-contract-json "$SRC/mixed/tennis_001/contract.json" \
  --vae-descriptor-json "$SRC/mixed.yaml" \
  --contract-identity e8f669357e5be8a401690fcb928ffbf59b3a6fcb0dcb8f3b2fd6095cf0c677d2 \
  --vae-identity 6c4c91c4ea616311dc885554f89ffd2dae43888b1fd3a1735e30a33f2e09cd52 \
  --projection-identity <statistics source identity from emit_stats> \
  --model-identity <D5 denoiser identity from the parity report> \
  --source-revision-x2 eee71d8093b43898feb5f0417c1a932d3d765178 \
  --source-revision-mjlab f237f30c19704d9b7799cdf0752cfdb1a119ffe7 \
  --frozen-root /home/agiuser/projects/x2_docker
```

Those two example identifiers are the FROZEN source values used by the compatibility probe; they
are documentation, not a runtime allowlist.  The controller never hardcodes them.

3b. Compatibility probe for the frozen source descriptor (no model needed, fast):

```sh
python3 <this dir>/check_source_descriptor.py --work-dir <NEW_PRIVATE_DIR>/compat \
  --source-descriptor "$SRC/mixed.yaml" \
  --member-contract "$SRC/mixed/tennis_001/contract.json" \
  --member-motion "$SRC/mixed/tennis_001/motion.json" \
  --vae-identity 6c4c91c4ea616311dc885554f89ffd2dae43888b1fd3a1735e30a33f2e09cd52 \
  --contract-identity e8f669357e5be8a401690fcb928ffbf59b3a6fcb0dcb8f3b2fd6095cf0c677d2
# then load the produced closure (placeholder runtime graph bytes, synthetic statistics):
diffusion_bundle_tests <fixture_root> <scratch_dir> <NEW_PRIVATE_DIR>/compat/source_descriptor_compat
```

That third argument is only needed for the private closure lane. `ctest` runs the same suite with
two arguments and no external asset: `make_bundle_fixture.py` generates the case fixture into the
build tree (`diffusion_bundle_fixture/`), and the suite reports `all passed (277 checks)`. Corrupt
one byte of `valid/decoder.onnx` in that fixture and the registered test fails, which is the check
that it really executes.

## Frozen reference window for the oracle fixture

With `--world-motion PATH --world-start-frame 45` the nine world states come from ONE frozen mjlab
tracking window (rows 45..53 of `body_pos_w`/`body_quat_w`/`body_lin_vel_w`/`body_ang_vel_w`,
wxyz quaternions).  The root pose/twist is the SAME pelvis body that fills D5 body slot 0, and the
20 tracked bodies come from the frozen contract
`provenance.sensor_anchor.tracked_bodies`/`tracked_body_indices`.  The npz bytes are bound to
`provenance.motion_sha256`.  Arrays are canonicalised to float32 FIRST; the frozen float64
`world_to_hybrid`/normalization and the native PyTorch 20-jump DDIM then run on exactly those
stored values.  The reference poses are KINEMATIC numeric test inputs, never measured or executed
history.  Without `--world-motion` the pelvis-consistent synthetic probe is used and the report
says so.

## Tests

```sh
python3 <this dir>/tests/test_bundle_tools.py <SCRATCH_DIR>
python3 <this dir>/tests/test_fixture_schema.py <SCRATCH_DIR>
python3 <this dir>/tests/test_guidance_reference.py <SCRATCH_DIR>
# closure suite; the optional third argument loads one extra closure that must be accepted
diffusion_bundle_tests <fixture_root> <scratch_dir> [extra_closure_dir]
# flow harness path (needs the real flow denoiser ONNX; schema v2, --sampler euler_x0)
x2_diffusion_numeric_harness --fixture <flow_oracle.json> --denoiser <flow_denoiser.onnx> --sampler euler_x0
```

4. Python oracle fixture (frozen denoiser + VAE; expected cost 3-8 min, CPU):

```sh
uv run --no-sync python <this dir>/emit_oracle_fixture.py \
  --repo-root "$PWD" \
  --contract docs/plans/beyondmimic_diffusion_d1_no_mixtures_contract.yaml \
  --normalization-bundle logs/diffusion/d1-bulk-no-mixtures/offline/projection.npz \
  --diffusion-checkpoint logs/diffusion/d2-no-mixtures-bulk/checkpoint-best.pt \
  --vae-checkpoint logs/distillation/mixed-10k/checkpoint-final.pt \
  --vae-manifest configs/distillation/x2_tennis_mixed.yaml \
  --vae-member tennis_001 --vae-contract <exported contract.json> \
  --out <NEW_PRIVATE_DIR>/oracle
```

4b. Flow oracle fixture (exported flow denoiser ONNX + the SAME frozen VAE; needs the host
venv because it imports torch and ONNX Runtime).  Omit `--diffusion-checkpoint`:

```sh
uv run --no-sync python <this dir>/emit_oracle_fixture.py \
  --repo-root "$PWD" \
  --contract docs/plans/beyondmimic_diffusion_d1_no_mixtures_contract.yaml \
  --normalization-bundle logs/diffusion/d1-bulk-no-mixtures/offline/projection.npz \
  --sampler euler_x0 --flow-steps 6 \
  --flow-denoiser-onnx logs/diagnostics/flow-onnx-latency-20261015-a/denoiser.onnx \
  --vae-checkpoint logs/distillation/mixed-10k/checkpoint-final.pt \
  --vae-manifest configs/distillation/x2_tennis_mixed.yaml \
  --vae-member tennis_001 --vae-contract <exported contract.json> \
  --out <NEW_PRIVATE_DIR>/flow_oracle
# then, in the container:
x2_diffusion_numeric_harness --fixture <NEW_PRIVATE_DIR>/flow_oracle/oracle_fixture.json \
  --denoiser logs/diagnostics/flow-onnx-latency-20261015-a/denoiser.onnx --sampler euler_x0
```

5. Tests (fast, any Python 3.12; `test_fixture_schema.py` needs numpy for its stats part):

```sh
python3 <this dir>/tests/test_bundle_tools.py <SCRATCH_DIR>
python3 <this dir>/tests/test_fixture_schema.py <SCRATCH_DIR>
```
## Generated artifacts and Git

`logs/` is ignored by Git.  Generated fixtures, exported ONNX files and the oracle JSON stay
under `<worktree>/evidence/bundle/`, never in the source tree or the handoff tar.  The tools
refuse to overwrite a non-empty output directory and refuse to write inside a declared frozen
root.

## Status and limitations

Executed in this lane (see `evidence/bundle/validation.log`):

- `py_compile` on all ten tool/test files; `--help` import check for all four model/offline
  commands with the real host/venv interpreters (this exercises the torch and ONNX Runtime imports).
- `g++ -Werror` syntax checks of the loader and its test; the C++ closure suite passes
  `169/169` checks on the fixture and `174/174` with the REAL closure at `evidence/real-assets/bundle`
  loaded through the optional third argument (its double statistics and its exactly-`1e-6` floor are
  preserved).  The suite covers the v2 root contract identity, the v3 selected member (cohort root
  `contract_id` must differ from the member contract), source-vs-runtime graph hashes (differing and
  coincidentally equal), wrong member/contract/motion/teacher/duplicate/empty-member rejection,
  runtime-byte hash rejection, the exactly-`1e-6` accept and the one-double-ulp-below reject.
- **Real frozen source compatibility executed**: `mixed.yaml` + `mixed/tennis_001/{contract.json,
  motion.json}` from `/home/agiuser/projects/x2_docker/x2_controller/x2_rl_deploy_controller/config/`
  are accepted unchanged (cohort `4f88acb3…` vs member `e8f66935…`, model_id `6c4c91c4…`, motion
  340 frames).
- `tests/test_bundle_tools.py` `780/780`; `tests/test_fixture_schema.py` `131/131` (it really
  executes the world-state probe, the fixture assembly/validation, the stats-artifact seam, the
  world-motion extraction against the REAL frozen npz + deployment contract, and the pelvis alias
  invariants).
- mjlab API existence/signature check for every symbol the model tools call.

Not executed (not tested) until the parent runs them under a monitor, because they need the
frozen checkpoints:

- `export_bootstrap_encoder.py`, `emit_oracle_fixture.py`, and the real
  `emit_stats.py`/`build_bundle.py` runs against the frozen model store.  The cross-language
  numerical parity of the C++ path therefore remains unproven; the harness comparison is only as
  strong as the oracle values it will be given.
- The bootstrap encoder is a deterministic-mean encoder (`mu_head`); the export verifies
  wrapper-vs-native and ONNX-vs-PyTorch FP32 at `atol = rtol = 1e-5`, but that check has not run
  on the frozen checkpoint yet.
- The D5 runtime graph bytes (`denoiser.onnx`, `vae_decoder.onnx`, the re-exported encoder) and the
  real statistics artifact still have to be supplied by the parent; until then the real closure
  cannot be assembled and the D5 ORT-path graph validation cannot run.

## Flow (Euler x0) tooling status

Executed in this lane:

- `build_bundle.py --sampler-method euler_x0` emits the schema-2 shape (family `flow_tracking`,
  the `sampler` block, `dimensions.step_updates`, no `schedule`, no `guidance_references`) and
  refuses `--guidance-reference` and flow flags on the DDIM shape.  The DDIM descriptor bytes are
  frozen by a sha256 assertion in `tests/test_bundle_tools.py`.
- `make_bundle_fixture.py` writes one valid flow case and five flow refusal cases; the C++ closure
  suite covers the flow accept/refuse rules in memory (see `tests/diffusion_bundle_tests.cc`).
- `tests/diffusion_numeric_harness.cc --sampler euler_x0` accepted a `x2-d5-numeric-fixture-v2`
  fixture and printed the comparison against the real flow denoiser ONNX (exit 0).  The expected
  `samples`/`step_ids`/`final_tokens` for that run were computed by an independent Python reference
  of the section-6 update because the container has no Python ONNX Runtime; the denoiser outputs
  were shared with the harness.  The update arithmetic, the step-id rule and the mask restore are
  therefore cross-checked, not the exported graph itself.

Not executed (needs the host venv: torch + ONNX Runtime):

- `emit_oracle_fixture.py --sampler euler_x0` against the flow denoiser ONNX, and the subsequent
  harness comparison against that independently emitted oracle.  Use command 4b above.
