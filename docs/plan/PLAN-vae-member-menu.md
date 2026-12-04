# Plan: operator-selected reference motion for VAE tracking (`a+4`/`a+6` member menu)

Status: **implementation plan; design settled with the operator. No hardware activation is
authorized by this document.** Source snapshot: x2_docker `main` @ `298668c`, plus the
pre-existing dirty tree (`README.md`, `REAL_ROBOT_DEPLOYMENT.md` modified — preserve untouched).
The design decisions below were fixed in a grilling session on 2026-09-29; do not relitigate them
without the operator.

## Goal and scope

Replace the stateless circular rotation of `vae_tracking` bundle members with an **explicit
operator pick**. On `a+4`/`a+6` the controller prints the selected bundle's members as
`r<id>: <teacher_id> (<s> s)`; the operator types `r<id>` then Enter; the chosen member engages
and plays to its outcome. The rotation pointer and its selection path are deleted.

- Applies to the `vae_tracking` family only. PPO tracking (`a+4` on a `.onnx` policy) and the
  vendor lane (`a+5`) are unchanged.
- Always on: **the same binary and behavior in simulation and on the robot** — no config gate.
- `a+4` endpoint semantics are unchanged: full clip, then hold the authored final reference frame
  while inference continues. `a+6` is unchanged: the same clip, then hand over to standing
  `recovery.early_s` (0.16 s) before the last frame.
- Not in scope: mid-clip member switching, persistent/reorderable playlists, multi-clip
  streaming, any change to the shared student graphs, any training change.

## Frozen decisions (from the design interview)

1. **Replace, not override.** No default member and no rotation fallback; an engagement with no
   valid pick does not happen.
2. **VAE bundles only**; PPO/vendor lanes keep today's behavior.
3. **Always on, sim == hardware** (no environment branch, consistent with the controller's
   one-code-path rule).
4. **Both `a+4` and `a+6` open the menu**; the only difference stays the endpoint outcome.
5. **Refuse mid-clip; allow when idle.** The menu opens when the VAE lane is not actively
   playing: standing, or an `a+4` clip sitting in its endpoint hold. An actively playing clip is
   refused and continues.
6. **`rid` = per-bundle ordinal**, base-7 over the digit alphabet `{3..9}`, prefix `r`:
   `r3…r9` (1st–7th), `r33…r39` (8th–14th), `r43`, `r44` (15th, 16th). It is **not** stable
   across bundles. `teacher_id` comes from the bundle and must never be edited or renumbered.
7. **Menu line** is `r<id>: <teacher_id> (<seconds> s)`.
8. **Input**: `r` + digits, Enter commits; **empty Enter cancels**; an unknown/malformed id prints
   a message and **reprints the menu** with no state change; **no timeout**; partial input is
   echoed.
9. **`0`/`1` latch damping at all times**, including mid-menu, and dismiss the menu; `2`/`h`/`s`/`a`
   keep their mode meaning and also dismiss the menu.
10. **The near-stillness gate is evaluated at commit**, not at `a+4`/`a+6`; `a+4`'s endpoint hold
    counts as idle for re-prompting.

## Frozen interfaces (implementer must match)

### Pure helpers (ROS-free, unit-tested)

In `include/x2_rl_deploy_controller/vae_tracking_adapter.h` (replacing
`SelectVaeRotationMember`/`AdvanceVaeRotation`, which are deleted):

```cpp
/// Ordinal `member_index + 1` (v) rendered as the v-th element of the ordered sequence of
/// positive integers whose decimal digits are all in {3,4,5,6,7,8,9}, in increasing numeric
/// order. Equivalently shortlex: all length-1 values first, then length-2 as fixed-width base-7
/// with digit d in 0..6 mapped to the character '3'+d, then length 3, etc. Prefixed with 'r'.
/// member 0 -> "r3", member 6 -> "r9", member 7 -> "r33", member 13 -> "r39", member 14 -> "r43",
/// member 15 -> "r44".
std::string VaeMemberRid(int member_index);

/// Strict inverse. Accepts only a leading 'r' followed by one or more digits in [3..9] and a
/// value in [1, member_count]. On success writes the 0-based member index. Returns false and
/// fills `error` otherwise. `member_count <= 0` is always false.
bool ParseVaeMemberRid(std::string_view text, int member_count, int *member_index, std::string *error);
```

### Classifier (pure, in `runtime_policy_logic.{h,cc}`)

- Extend `ClassifyVaeEngagement(...)` with a `bool vae_clip_midplay` input and a new verdict
  `ENGAGE_VAE_RESTART`: when the active policy is `VAE_TRACKING` and the clip is **not** midplay
  (endpoint reached), a fresh pick is allowed and re-inits from the current pose with the switch
  blend, exactly like `ENGAGE_STANDING_SWITCH`. When `vae_clip_midplay` is true it stays
  `REFUSE_POLICY_SWITCH`.
- Add `VaeEngagement ClassifyVaeMenuOpen(bool observe_only, bool configured, bool latched,
  bool blending, bool mid_rl_switch, int active_policy, bool joint_default_complete,
  bool vae_clip_midplay)`: the same refusal order as engagement, so the menu never opens when a
  commit could only be refused. (A pure predicate is fine if the verdict is unused.)
- `active_policy` keeps the numeric ActivePolicy encoding (0 standing, 1 PPO tracking,
  2 vendor, 3 vae).

### Runtime

- `void RequestVaePolicy(int member_index, bool with_recovery)` replaces
  `RequestVaePolicy(bool)`.
- Delete `vae_rotation_next_`, `AdvanceVaeRotationNext()`, `VaeSelectedMemberCount()`'s rotation
  use, and the `vae_rotation_advance` evidence event. `SelectedMember(int)` stays (now only ever
  called with the operator's index; observe-only keeps member 0).
- `VaeBundlePayload::SelectedMember` is unchanged except that its doc comment no longer describes
  rotation.

## Runtime state machine

Keyboard-thread-only state (no atomics; `HandleKey` runs there):

```
bool        menu_open_{false};
bool        menu_with_recovery_{false};   // from a+4 (false) / a+6 (true)
std::string menu_buffer_;                 // exactly what the operator has typed
```

### `a+4`/`a+6` (after the existing arm window)

`RequestTrackingPolicy(with_recovery)` routes VAE bundles to a new `OpenVaeMemberMenu(with_recovery)`:

1. `ClassifyVaeMenuOpen(...)`; on refusal print the existing refusal reason and return — no menu.
2. `vae_bundle_.member_count() <= 0` → refuse (`bundle has no members`).
3. Set `menu_open_ = true`, `menu_with_recovery_ = with_recovery`, clear `menu_buffer_`, print the
   menu once, emit `vae_menu_open` (with the policy id, member count, a+4/a+6).

### Menu bytes (`HandleMenuKey`)

While `menu_open_`:

| byte | action |
|---|---|
| `0`, `1` | close menu; `EnterLatchedDamping("operator_stop", ...)` |
| `\n`, `\r` | commit: buffer empty → cancel (close, print `cancelled`, `vae_menu_cancel`); valid → close, call `RequestVaePolicy(index, menu_with_recovery_)`; invalid → print `unknown reference id '<buf>'`, reprint menu, `vae_menu_unknown` |
| `0x7f`/`\b` | drop the last byte, re-echo the prompt |
| `r` | start the buffer with `r` (or append if already started); echo |
| `3`…`9` | append **only if** the buffer already starts with `r`; echo; otherwise ignored as today |
| `?` | reprint the menu (manual redraw after stray log lines) |
| `2`, `h`, `s`, `a`, `A` | close menu, fall through to normal `HandleKey` handling |
| anything else | ignored |

Echo is required because the terminal is in raw mode with `ECHO` off. Echo the full buffer as
`\r> <buf>` after each accepted byte and print a newline on close.

### Commit

`RequestVaePolicy(member_index, with_recovery)` re-runs the (extended) classification with
`vae_clip_midplay` sampled under `vae_adapter_mutex_`
(`active_policy_ == VAE_TRACKING && !vae_active_motion_.at_endpoint()`), applies the
near-stillness gate for `ENGAGE_STANDING_SWITCH`/`ENGAGE_VAE_RESTART`, then re-binds
`vae_active_motion_ = vae_bundle_.members[member_index].motion` (replace
`SelectedMember(vae_rotation_next_)` with `SelectedMember(member_index)`), resets the pipeline and
generation, and arms recovery when `with_recovery || cfg_.recovery.enabled`. On any commit-time
refusal the menu is already closed; the operator re-arms to retry.

`EnsureVaeObserveOnlySession` keeps member 0 (`SelectedMember(0)`); observe-only still refuses all
activation keys.

## Menu rendering

```
reference motions: <policy_name>  (a+4 = hold at end, a+6 = hand over)
  r3:   tennis_000      (9.1 s)
  r4:   tennis_001      (6.8 s)
  r33:  tennis_003_ss   (7.6 s)
select r<id> + Enter  |  empty Enter cancels  |  0/1 stop  |  ? redraw
```

Seconds = `motion_frames / fps` (one decimal). `teacher_id` is read from
`VaeMemberPayload::teacher_id`; `fps`/`frame_count` from the loaded member.

## Evidence and logging

- `vae_menu_open` — policy id, member count, `a+4`/`a+6`.
- `vae_menu_select` — `rid`, 0-based index, `teacher_id`, motion sha256.
- `vae_menu_cancel`, `vae_menu_unknown` — the buffer.
- Engagement keeps the existing `request` event plus `member N (<teacher_id>)`; add the `rid`
  so a log is unambiguous even though the id is positional.
- Remove `vae_rotation_advance`. Keep `vae_endpoint`, `vae_recovery_arm`, etc. unchanged.

## Tests (ROS-free, `x2_vae_runtime_tests`)

Replace `MemberRotation()` with:

1. `VaeMemberRid` for 0…255 → the ordered shortlex IDs through `r736`; monotone distinct.
2. `ParseVaeMemberRid` round-trips every id for 1…256 members; rejects: empty, no `r`, `r`,
   `r2`, `r10`, `r30`, `rx3`, `r3x`, leading zero digit `r03`, value `> member_count`,
   whitespace, and any digit outside `{3..9}`.
3. `ClassifyVaeMenuOpen`: opens in standing / pre-RL-after-JD; refuses observe-only, not
   configured, latched, during blend, before JOINT_DEFAULT, mid-clip VAE, and other motion
   policies.
4. Extended `ClassifyVaeEngagement`: `VAE_TRACKING` + endpoint → fresh re-engagement verdict;
   `VAE_TRACKING` + midplay → `REFUSE_POLICY_SWITCH`; all pre-existing cases unchanged.
5. Keep the `SelectedMember` index tests (index 0/1, out-of-range) adapted to direct indices.

`tests/run_vae_runtime_gate.sh` must still pass (it compiles every declared CMake source and the
controller translation unit). No new CMake source files are needed unless the implementer splits
logic into a new `.cc`; prefer keeping the helpers header-inline or in the existing
`vae_tracking_adapter.cc`/`runtime_policy_logic.cc`.

## Documentation (parent-owned, after acceptance)

Update `README.md` (VAE tracking bundles section), `REAL_ROBOT_DEPLOYMENT.md` §18.1/§18.4 (menu
instead of rotation), and `HARDWARE_CONTROLLER_DESIGN.md` if it describes the rotation. Do not
disturb the pre-existing dirty hunks in `README.md`/`REAL_ROBOT_DEPLOYMENT.md`; keep the diff
minimal and adjacent only.

## Work topology and lane board

The change is one tightly coupled operator-input seam: the pure encode/parse + classifier and the
`hardware_runtime.cc` keyboard state machine share the exact interface above, and the tests run
against the same translation units. **One writer.** No parallel source mutation.

| Stage | Owner | Boundary | Gate / handoff |
|---|---|---|---|
| Implement | Luna worker | Only `x2_controller/x2_rl_deploy_controller/{include,src,tests}`; no docs; no commits, stashes, resets, releases, robot access. Preserve the pre-existing dirty `README.md`/`REAL_ROBOT_DEPLOYMENT.md`. | Focused `x2_vae_runtime_tests` build/run + `tests/run_vae_runtime_gate.sh`; exact changed-file list, diff stat, and handoff report |
| Review | Fresh Luna reviewer | Source read-only; compare against this plan, not the unrelated dirty changes | Findings with file:line evidence; BLOCK/CLEAN; parent disposition |
| Sim rehearsal (optional) | Luna validator | Read-only source; isolated build/log/temp only; must not stop or replace a user/other-session process | Headless harness + FIFO keys: two picks in non-sequential order, correct member + handover per pick; zero safety latches |
| Accept | Parent | Inspect the diff, resolve findings, write docs, update `research/NOW.md` | Final commands, artifacts, outcomes, limitations |

All implementation/review subagents use `lingzhi/gpt-5.6-luna:max`. Execute the writer, then the
reviewer, then the optional rehearsal. Do not switch model or execution protocol after an
infrastructure failure without reporting it.

## Validation

1. `x2_vae_runtime_tests` and the other ROS-free suites pass; `tests/run_vae_runtime_gate.sh`
   passes on the pinned container image (it also compiles `src/hardware_runtime.cc`).
2. Manual reasoning check against the runtime: no remaining call site uses a rotation index; the
   `a+4`/`a+6` endpoint behavior is untouched; PPO/vendor lanes are untouched.
3. Sim rehearsal (if run): the menu prints, a valid pick engages that exact `teacher_id`, a
   non-sequential order works, empty Enter cancels without engaging, an unknown id reprints
   without engaging, `0` stops mid-menu, and `a+6` still hands over at the member's own clip
   length. Harness force is 0 N post-release. Report actual member order, handover frames,
   latches and any fall; a fall is evidence, not a reason to hide results.
4. Not claimed by this work: endpoint-hold stability, hardware behavior, or policy quality.

## Completion

Implementation and test evidence are reported separately from the optional sim rehearsal. No
commit, hardware deployment, or trained-policy change is part of this task.
