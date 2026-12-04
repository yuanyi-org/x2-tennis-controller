# Glossary

Terms that documents in this folder rely on, with the fixed meaning they use.

| Term | Meaning | Where it appears |
|---|---|---|
| **tick** | one controller cycle, 50 Hz (20 ms). Ticks are the clock for policy selection and for the action watchdog. | `control_tick`; `samples_*.csv` |

The VAE, diffusion and flow-matching lanes were removed from the controller. The `row`,
`window`, `record` and `entry` vocabulary, and the `d5-window-*.bin` trace format that went with
it, no longer describe anything in this repository. The design history stays in `docs/plan/`.
