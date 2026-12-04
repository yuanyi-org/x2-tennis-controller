# What is active on robot `.162`

Updated: **2026-11-25 21:19 (+08)**. Robot: `agi@172.21.204.162`.

This page is **state, not evidence**. It records which controller release and which policy files
are installed and which one is active right now. Measurements, gate numbers and provenance stay in
their own reports; links are at the end.

---

## 1. How "active" is decided

| thing | what decides it |
| --- | --- |
| controller release | whichever `bin/launch.sh` the operator runs on the robot |
| tennis policy | the file `config/rl_model/x2_velocity_tennis.onnx` inside that release |
| who changes the tennis policy | only `~/xyfff/switch_tennis_162.sh`; it prints the hash before and after |
| standing policy (`a+3`) | `config/rl_model/x2_velocity_standing_carry_vel.onnx`, fixed by the hardware config |
| installing a file | **never** activates it |

Two releases are installed side by side. They do not share `config/rl_model/`; each has its own.

## 2. Releases

| release | deployed (+08) | controller binary | tennis slot now |
| --- | --- | --- | --- |
| `x2-policy-20261125-205732-8fff7dc-caf17c38` | 2026-11-25 21:19 | `49e22151f73e6548`, 5 901 368 B | `b807c2ca` (P14) |
| `x2-policy-20261124-140749-bd52864-dirty-caf17c38` | 2026-11-24 14:13 | `5b54fe86e0ad`, 5 868 736 B | `bf4fa761` (kd7) |
| `x2-policy-x2-policy-20261123-robot162-spaced` | was 2026-11-23, **removed 2026-11-24 15:02** | `000bd4d51f75` (was) | **gone** |

**Two releases are installed, and neither has been launched since 2026-11-24 20:08.** "The active
policy" is therefore release-dependent: `bd52864-dirty` holds `bf4fa761` (`m6lat-kd7`) and
`8fff7dc` holds `b807c2ca` (P14). No controller process is running, so no policy is engaged right
now. Say which release you launch when you report an "active" policy.

**The old release was deleted at 2026-11-24 15:02:50 (+08) by the operator, deliberately.**
`~/xyfff/x2_policy_deploy/releases/` holds only the new release. The operator confirmed the removal;
the timestamp matches, and it predates the 15:42 config edit by forty minutes, so it is unrelated to
that change. The old release is **not** a rollback target any more — do not plan around it.

Consequences, current as of 15:43:

- **`switch_tennis_162.sh` is broken.** Its default `X2_TENNIS_RELEASE` names the removed directory,
  so `--list` exits 2 with `no active policy at .../x2-policy-x2-policy-20261123-robot162-spaced/...`.
  It fails closed: nothing is changed. But switching does not work until the target is repointed.
- The 20 ONNX that lived only there are gone from the robot, including `266e79ce` (`m6lat-kd17`),
  `72bc1430` (`m6lat-dk7`), `7cff1c01` (`m6lat-dk17`) and `ac0fd660` (`lowcarry20-r11-s17`).
- Partly recoverable from this workstation, by hash: the old controller binary is byte-identical to
  `x2_docker/dist-aarch64/x2-policy-20261123-173459-afc14e8-dirty-caf17c38` (`000bd4d51f75`);
  `bf4fa761`, `266e79ce`, `72bc1430`, `7cff1c01` are in `~/data/x2_tennis_m6lat_20261124/onnx/`;
  `ac0fd660`, `d150360a`, `a7fd297f`, `96c6c1b0` are in
  `~/data/x2_tennis_lowcarry_ladders_20261123/onnx/`; `4643aa54`, `619be356`, `22788b22` are in the
  repository `config/rl_model/`. The remaining old-release policies (`m6pose-a/b/c/d`,
  `m6pose-c-wyaw-kp30`, `p4bed30_wyaw_kp30`) are not all mirrored locally.
- Reconstruction is possible in principle from those copies, but it is **not planned**; they are
  recorded only so a deliberate rollback target could be rebuilt if it is ever wanted again.

### `8fff7dc` provenance (newest)

| field | value |
| --- | --- |
| tarball sha256 | `c7f3d1481ec16c123542b246c08e4795c91f5f066c900be4ae6015a6c60bb7be`, 88 866 604 B |
| transfer check | sha256 re-computed **on the robot before extraction**: identical, same size |
| `sha256sum -c SHA256SUMS` | **1917/1917 OK, 0 FAILED** — the bundle is clean as shipped |
| git | `8fff7dc255005190`, branch `fxy/test/flow-runner`, tree **clean** |
| delta over `bd52864` | `086272a` operator velocity seam (`command.twist`), `8a6d961` simulation config consolidation |
| binary | `49e22151f73e6548`, 5 901 368 B, ELF aarch64, ORT 1.23.0 |
| shipped policies | `x2_velocity_recovery-n25` `caf17c38`, `x2_qianghuo_dr` `85ab5477`, `x2_velocity_standing_carry_vel` `619be356`, `x2_velocity_tennis_p14-m6w-p4-s7` `b807c2ca` |
| tennis slot | created by hand after deploy: `cp x2_velocity_tennis_p14-m6w-p4-s7.onnx x2_velocity_tennis.onnx` |
| launched | **never**. Not engaged, not run, no motion |

Two properties of this binary that matter:

1. **The velocity seam exists in code but not in any hardware config.** `086272a` adds the
   operator twist seam; every hardware config lacks a `twist` block, so the loader resolves
   `ZeroTwistSource` and `command` stays `(0,0,0)`. Behaviour is identical to `bd52864` until a
   config block is added. **Do not add one** without an explicit decision: the tennis arms are
   trained at zero command.
2. **The slot file is outside `SHA256SUMS`.** The bundle ships no `x2_velocity_tennis.onnx`, so the
   hand copy adds one unlisted file. `sha256sum -c` still reports 1917/1917 OK; the slot file is the
   one file it does not cover.

### `8fff7dc` hardware config set (pruned 2026-11-25 21:43)

The bundle shipped 17 hardware configs, 10 of them tennis. The operator asked for two tennis
configs: one mocap and one stereo. Seven were removed from **this deployed release only** — the
repository copy is untouched, so the next build brings them back unless the repo is pruned too.

| kept tennis config | ball source |
| --- | --- |
| `x2_tennis_mocap_hardware_162_jointlock_spaced.yaml` | mocap, .162 datum, `robot-162` / `Tennis_10MK` |
| `x2_tennis_hardware_162_jointlock_spaced.yaml` | **new**, stereo on `/x2/tennis/ball_camera` |

The stereo file did not exist before: the only stereo configs had no head lock and no torque
ceiling. It was derived from the mocap twin by replacing `hardware.ball_observation` alone; every
other block parses identical, and it carries no mocap datum because the camera estimate already
arrives in the pelvis frame. sha256 `e6f46374ac51ef0c`.

Removed from both `config/hardware/` and `install/share/.../config/hardware/`:
`x2_tennis_hardware{, _spaced}`, `x2_tennis_mocap_hardware{,_spaced}`,
`x2_tennis_mocap_hardware_jointlock{,_spaced}`, `x2_tennis_mocap_hardware_162_jointlock`.
The two sim configs (`x2_tennis.yaml`, `x2_tennis_mocap.yaml`) and every non-tennis config stay.

Consequences to expect:

- `sha256sum -c SHA256SUMS` now reports **1903 OK, 14 `FAILED open or read`, 0 mismatched**, exit 1.
  The 14 are exactly the seven removals × two directories. Nothing is corrupted; the files are gone.
- The new stereo twin is **not** in `SHA256SUMS`, the same status as the tennis slot file.
- All three surviving configs still pass: mocap twin, stereo twin and `x2_standing.yaml`, each
  `config check: PASS` / `command readiness: allowed` / `launch mode hardware: eligible`.

### `bd52864-dirty` provenance (previous)

| field | value |
| --- | --- |
| tarball sha256 | `14fba0a33323809ce05ae7cbc16e1b70ebe018e5117b8d95eceb0536e3c38f46` |
| `sha256sum -c SHA256SUMS` at deploy | 1 915 / 1 915 OK |
| git | `bd52864`, branch `fxy/test/flow-runner`, **dirty**, `hardware_ready: true` |
| arch / runtime | aarch64, onnxruntime 1.23.2, Ubuntu 22.04 |
| purpose (its README) | standing-policy / controller-plumbing validation |

Two properties that change behaviour and are easy to forget:

1. **It enforces an actuator torque ceiling.** Resolved at load as `ratio x robot_model effort
   limit`; enforced as a projection of the position target in the single publish funnel, so it
   covers RL, `JOINT_DEFAULT` and the latch. The earlier binary had no such ceiling and the HAL
   clamps nothing. **A `torque_limit:` block was added to the 162 tennis config on 2026-11-24 15:42:**
   `default: 1.0` with `waist_pitch_joint: 0.8`, which resolves to **38.4 N·m** against the 48 N·m
   nominal. History: added at 0.5 (24 N·m) at 15:42, the operator deleted the key at 16:00:44, and it
   was restored at 0.8 (file sha256 `0dd4a82a461b33d5`). Every other joint stays at ratio 1.0. In
   `bd52864-dirty` the block is a hand edit; in `8fff7dc` the same 0.8 value ships inside the
   checksummed bundle. `--check-config` still prints nothing about torque, so 38.4 N·m is the
   documented resolution rule, not a printed readout; the next run's manifest should show
   `torque_limit_ratios` naming `waist_pitch_joint`. Before the block, the run manifest recorded
   `torque_limit_source=robot_model`, `default_ratio=1.000000`, `min_nm=0.600`, `max_nm=120.000`,
   `ratios=none`. Joints with `kp <= 0` are skipped, so the two head joints are exempt while
   `joint_lock` holds them.
2. **The dirty set includes controller C++ source**, not only docs: `source_runners.cc` modified,
   `twist_command_source.{h,cc}` and its test newly added. The binary is 17 568 B larger than the
   previous one. This is a new twist/velocity command source path.

## 3. Policy files, `bd52864-dirty`

| file | size | sha256 (prefix) | role |
| --- | ---: | --- | --- |
| `x2_velocity_tennis.onnx` | 908 424 | `bf4fa761` | **active slot in this release** — `m6lat-kd7`, set 2026-11-24 20:08 |
| `x2_velocity_tennis_p4bed30_measuredkd.onnx` | 908 474 | `4643aa54` | named copy of the active slot |
| `x2_velocity_tennis_m6lat-kd7.onnx` | 908 424 | `bf4fa761` | rollback |
| `x2_velocity_standing_carry_vel.onnx` | 888 943 | `619be356` | `a+3` standing, required by the tennis config |
| `x2_qianghuo_dr.onnx` | 3 961 894 | `85ab5477` | tracking lane |
| `x2_velocity_recovery-n25.onnx` | 888 210 | `caf17c38` | shipped standing default |

Contract as checked on the robot, `2026-11-24 14:42`:
`bin/launch.sh --check-config --config x2_tennis_mocap_hardware_162_jointlock_spaced.yaml`
→ `config check: PASS`, rc 0, tennis obs 112 / actions 29, standing obs 102 / actions 31.

**This bundle is no longer checksum-clean.** Tennis ONNX files were added by hand and are not listed
in `SHA256SUMS` or `manifest.json`, and the 162 tennis config was edited in both its
`config/hardware/` and `install/share/.../config/hardware/` copies. `sha256sum -c SHA256SUMS` reports
**1913 OK, 2 FAILED** — exactly those two edited copies, sha256 `0dd4a82a461b33d5`. So this directory
is "verified release plus local additions and one local config edit", not the verified artifact.
The `8fff7dc` release is the clean one (§2).

## 4. Policy files, old release (directory removed 15:02)

The release directory is gone, so these files are no longer on the robot. Kept as the inventory of
what was lost and of what a reconstruction must supply. It held 20 ONNX files; the rollback set was:

| file | sha256 (prefix) |
| --- | --- |
| `x2_velocity_tennis.onnx` | `266e79ce` (`m6lat-kd17`) |
| `x2_velocity_tennis_m6lat-kd7.onnx` | `bf4fa761` |
| `x2_velocity_tennis_m6lat-dk7.onnx` | `72bc1430` |
| `x2_velocity_tennis_m6lat-kd17.onnx` | `266e79ce` |
| `x2_velocity_tennis_m6lat-dk17.onnx` | `7cff1c01` |
| `x2_velocity_tennis_lowcarry20-r11-s17.onnx` | `ac0fd660` |
| `x2_velocity_tennis_p4bed30_measuredkd.onnx` | `4643aa54` |
| `x2_velocity_standing_carry_vel.onnx` | `619be356` |

## 5. Slot history

| time | release | active tennis | note |
| --- | --- | --- | --- |
| before 11:23 | old | `ac0fd660` `lowcarry20-r11-s17` | lowered carry, jammed by design |
| 11:23 | old | `bf4fa761` `m6lat-kd7` | operator switch |
| 11:54 | old | `72bc1430` `m6lat-dk7` | operator switch |
| 11:56 | old | `266e79ce` `m6lat-kd17` | operator switch |
| 14:13 | — | — | new release deployed, **no tennis ONNX shipped** |
| 14:25 | new | `bf4fa761` `m6lat-kd7` | tennis and standing assets copied in |
| 14:42 | new | `4643aa54` P4-bed30 (measured kd) | installed; first run 14:44, 191.30 s |
| 20:08 | `bd52864` | `bf4fa761` `m6lat-kd7` | operator switch, guarded, 0 controller procs |
| 2026-11-25 21:19 | `8fff7dc` | `b807c2ca` P14 `m6w-p4-s7` | fresh release deployed side by side; slot created by hand; **not launched** |

Runs of the day. **Watch the ball channel, not just the duration.** In the four 11:5x and 14:27 runs the
ball barely moved (z range 0.02–0.05 m, static at about 1.42 m), so those engagements were not
juggling attempts with a live ball. The 14:44 run is the only one with a moving ball.

| run | release | arm that ran | tennis engaged | ball z over the retained window |
| --- | --- | --- | ---: | --- |
| `20261124T035051Z` | old | `bf4fa761` `m6lat-kd7` (inferred from switch time) | 1.66 s | 1.43–1.45 m, static |
| `20261124T035518Z` | old | `72bc1430` `m6lat-dk7` (inferred) | 1.10 s | 1.38–1.42 m, static |
| `20261124T035746Z` | old | `266e79ce` `m6lat-kd17` (inferred) | 1.82 s | 1.42–1.45 m, static |
| `20261124T062722Z` | new | `bf4fa761` `m6lat-kd7` (certain: only one tennis file present) | 1.57 s | 1.41–1.44 m, static |
| `20261124T064405Z` | new | `4643aa54` P4-bed30 (certain) | **191.30 s** | 0.01–1.78 m, moving |

All five ended by operator stop. Local artifacts in `~/data/robot162_runs/`.

## 6. Switch and rollback

```bash
# The script default names the removed 2026-11-23 release, so ALWAYS name the target.
# Newest release (P14 on the slot):
export X2_TENNIS_RELEASE=$HOME/xyfff/x2_policy_deploy/releases/x2-policy-20261125-205732-8fff7dc-caf17c38
~/xyfff/switch_tennis_162.sh --list
~/xyfff/switch_tennis_162.sh --show

# Previous release (kd7 on the slot):
export X2_TENNIS_RELEASE=$HOME/xyfff/x2_policy_deploy/releases/x2-policy-20261124-140749-bd52864-dirty-caf17c38
```

Short names, by release — they are **not** interchangeable, each release has its own
`config/rl_model/`:

| release | short names that resolve |
| --- | --- |
| `8fff7dc` | `p14` (the slot); bundle also ships `p14-m6w-p4-s7` and the standing / tracking / recovery files |
| `bd52864` | `p4bed30`, `measuredkd`, `m6lat-kd7`, `kd7` |

`m6lat-dk7` and `m6lat-dk17` exist in **no** current release. Copy them across from
`~/data/x2_tennis_m6lat_20261124/onnx/` if you want them available again.

`m6lat-kd7`, `kd7`, `p4bed30` and `measuredkd` each match exactly one file in the new release, so
the short form works there. `m6lat-dk7` and `m6lat-kd17` are **not** in the new release; they exist
only in the old one, so copy them across first if you want them available in both.

Switching is a file copy. It does not launch anything and does not move the robot.

## 7. Where the evidence lives

- Policy register, gate numbers, per-joint clamp tally:
  [`mjlab/docs/reports/x2_tennis_policy_register_20261114.md`](../../../mjlab/docs/reports/x2_tennis_policy_register_20261114.md)
- Tennis install history and gain choices:
  [`config/rl_model/ACTIVE-TENNIS.md`](../../x2_controller/x2_rl_deploy_controller/config/rl_model/ACTIVE-TENNIS.md)
  inside the controller package. That file is under `.gitignore`, so it is filesystem-only.
- Joint latency measured on this robot:
  [`REPORT-joint-latency-162-20261124.md`](../reports/REPORT-joint-latency-162-20261124.md)
- Robot, release and switch-tool context:
  [`HANDOVER-TENNIS-SIM2REAL-20261123.md`](HANDOVER-TENNIS-SIM2REAL-20261123.md)
- Run artifacts: on the robot under `<release>/bin/logs/hardware_runs/`; local copies in
  `~/data/robot162_runs/`

## 8. What this page does not claim

- It does not claim any installed policy is validated. Every P20 arm and P4-bed30 on the new
  controller is **not hardware validated** in this configuration.
- **P14 `b807c2ca` has never been launched.** Its 112/29 contract was verified by `--check-config`
  on the robot through the `8fff7dc` binary at 21:19, and its metadata is byte-identical to the
  P4-bed30 export. It has produced no motion and no run log. It carries the `p4` waist-jam lineage
  (register §6.10: 554 sim bounces, waist on its stop), and no jammed arm has ever run under the
  0.8 torque ceiling.
- The `inferred` arm attributions in §5 are reconstructed from switch timestamps, because the run
  manifest records `policy_path` only, never the hash.
- P4-bed30 has run once on the new controller: `20261124T064405Z`, 191.30 s of tennis, ended by
operator stop. That run is **not scored** here: no bounce or contact count, no ring check, and no
torque-clamp read. Its ball feed repeated identical frames in 12.8 % of samples, which alone makes
naive local-minimum bounce counts unreliable.
