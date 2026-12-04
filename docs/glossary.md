# Glossary

The X2 D5 workstream uses five words with fixed meanings. Code identifiers and older documents
sometimes use a different word for the same thing; the last column is the bridge.

| Term | Meaning | Where it appears |
|---|---|---|
| **row** | one token of the trajectory model: **135 state channels + 32 latent channels = 167 values**. The state half carries the root pose and velocity plus 20 body positions and velocities; the latent half is the plan's own representation. | `kStateDim`, `kLatentDim`, `kTokenDim` in `diffusion_types.h`; `STATE_DIM`, `LATENT_DIM` in the tooling |
| **window** | **41 rows** of one denoised trajectory: 8 past rows, the current row at index 8, and 32 future rows. One window is one plan. | `kWindowRows`; `record.states` (41 x 135) and `record.latents` (41 x 32) |
| **tick** | one controller cycle, currently **50 Hz**. Ticks are the clock for plan selection and for the action watchdog. | `control_tick`, `plan_source_tick`; `samples_*.csv` |
| **record** | the **window binary one controller process wrote**: `logs/hardware_runs/d5-window-<pid>-<wallclock_us>.bin`. A record holds at most `cycle_trace_records` entries, **default 512**: 10.2 s at 50 Hz, 28.5 MB, and only the cycles the lane owned. | file `d5-window-*.bin`; `--record PATH`; code says "trace" in places (`parse_window_trace`, `cycle_trace_records`) |
| **entry** | **one per-cycle block inside a record**: that tick's window, the row the scheduler executed, the decoder's latent, conditioning and action, and the rebase frame. | `--entry N`; code calls it a record (`TraceRecord`, `parse_record`) because the field names predate this glossary |

## Rows have names too

A row is addressed by its index inside the window, 0 to 40, and by the role it plays:

| Name | Index | Meaning |
|---|---|---|
| past row | 0-7 | history the request supplied. Zero-filled when no history was injected. |
| current row | 8 | the anchor of the row-8 frame: the window's origin. `root_position` is 0 by construction. |
| future row | 9-40 | denoised rows the plan may execute later. |
| plan row | `chosen_row` | the row's index inside the accepted plan, `window row - 8`. |
| window row | `selected_window_row` | the row's index inside the window, `plan row + 8`. |
| executed row | `selected_window_row` of an entry | the row the cycle actually commanded. It is the only row with a decoded action. |
| keyframe rows | 24 and 38 | the two guidance keyframes the request fixed when a reference clip is engaged. |

## Two conventions that caused misunderstandings

1. `selected_window_row` is **not** the plan row. `src/diffusion_runtime.cc` sets
   `selected_window_row = consumed.row + kCurrentRow`, so plan row 2 is window row 10. The tooling
   prints both.
2. A record and an entry are not interchangeable. `--record` names the binary; `--entry` names the
   cycle inside it. Before this glossary, `--record N` meant the entry, which is why the tool now
   refuses an integer passed to `--record` and points at `--entry`.

## Other artifacts of one controller process

A record is the window binary only. The same process also writes:

| Artifact | Content |
|---|---|
| `d5-cycle-trace.jsonl` | one JSON object per cycle, **not capped**: every entry of the engagement, with the action and the chosen latent |
| `d5-plan.jsonl` | the first accepted plan: states, latents, conditioning |
| `x2-phase-trace-*.csv` | `control_frame, reference_frame, measured_frame` |
| `samples_*.csv`, `manifest_*.json` | the control loop samples, and the policy/bundle contract of the run |
