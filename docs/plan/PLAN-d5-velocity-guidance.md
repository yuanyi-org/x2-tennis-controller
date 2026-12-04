# Plan — D5 root-velocity guidance (`a+9`)

Status: plan only.  Nothing is implemented, built or run.

## Goal

Add a third D5 engagement mode.  The operator presses `a+9`, then holds a direction with
`w`, `a`, `s` or `d`.  The plan is steered toward a fixed world-frame planar velocity of
0.5 m/s in that direction.  No reference clip is needed.

This is test-time guidance.  The denoiser and the VAE are unchanged.  The model is not retrained.

## Decisions taken

| # | Decision | Value |
|---|---|---|
| 1 | Goal source | Keyboard `w`/`s`/`a`/`d`, 0.5 m/s |
| 2 | Goal components | Planar `vx`, `vy` only.  No yaw-rate term |
| 3 | Guidance form | Reconstruction guidance (identity Jacobian).  Not input-VJP |
| 4 | Console key | `a+9` |
| 5 | Samplers | Both `DDIM` and `EULER_X0` |

## Verified facts this plan depends on

All from the current source.

| Fact | Location |
|---|---|
| Window is 41 rows: 8 past, current row 8, 32 future | `diffusion_types.h:36-42` |
| Task mode has exactly two values and others are refused | `diffusion_types.h:175-196` |
| Six gates decide mode support | `diffusion_types.h:185`, `diffusion_protocol.cc:389`, `diffusion_planner_worker.cc:303`, `diffusion_numerics.cc:387`, `diffusion_runtime.cc:553`, `diffusion_runtime.cc:1127` |
| Payload version is 3 and decode requires an exact match | `diffusion_protocol.h:81`, `diffusion_protocol.cc:367` |
| Both samplers predict `x0` then step, and re-apply the clean mask | `diffusion_numerics.cc:815-890`, `:902-990` |
| DDIM is 20 deterministic jumps, `eta = 0` | `diffusion_types.h:47-50` |
| Flow step is `ratio * sample + (1 - ratio) * x0_hat`, `ratio = dest / source` | `diffusion_numerics.cc:971-976` |
| The packer stores the 135-channel statistics but exposes no accessor | `diffusion_numerics.cc:433-456` |
| There is no `cmd_vel` or joystick input in the controller | grep: no match |
| Key bytes in use: 0,1,2,h,s,a+3..a+8.  `a+9` is free | `hardware_console.cc:270-340` |
| `s` currently prints status.  `a` is the arm prefix | `hardware_console.cc:229-235`, `:338` |

## Goal frame

The direction frame is latched, not live.  This follows the operator instruction "use the
orientation when the velocity goal mode is engaged".

1. At the **first plan request of the engagement**, copy `rebase.yaw` into `velocity_yaw0`.
   Do not update it again until the engagement closes.
2. Map the key to a unit vector `d0` in that latched frame (ROS REP-103: `x` forward,
   `y` left, `z` up):

   | Key | `d0` | World goal |
   |---|---|---|
   | `w` | `(1, 0)` | 0.5 m/s forward |
   | `s` | `(-1, 0)` | 0.5 m/s backward |
   | `a` | `(0, 1)` | 0.5 m/s left |
   | `d` | `(0, -1)` | 0.5 m/s right |

3. World goal: `g_w = 0.5 * R_z(velocity_yaw0) * d0`.  It does not rotate with the robot.
4. Per request, express the goal in the packed hybrid channel:

   ```
   g_ch = (g_w - rebase.linear_velocity) * R_z(rebase.yaw)^T
   ```

   `rebase` already carries the centre position, yaw and linear velocity that the packer used.
   No second measurement is read, so the goal cannot disagree with the packed window.

## Cost and gradient

The hybrid root linear-velocity channel is already `(v - v_center) * R_center^T`
(`diffusion_numerics.cc`, same equation as `mjlab state.py:369-372`).  Therefore the cost in
the channel frame is diagonal.

For the guided row set `R = {9, ..., 40}` and channels `c in {x, y}`:

```
G(x0) = 0.5 * sum_{i in R} || v_ch(x0, i) - g_ch ||^2
```

With `v_ch = mean_c + std_c * u` for the normalized token value `u`:

```
dG/du(i, c) = std_c^2 * (u(i, c) - u_goal(i, c))
u_goal(c)   = (g_ch(c) - mean_c) / std_c
```

So the gradient is closed form and sparse: 2 entries per row, 64 entries total.  No
denoiser derivative is needed for the cost.  This is the whole reason reconstruction
guidance is viable here.

`mean_c` and `std_c` come from the packer statistics for channels 9 and 10 of the 135-D state
(the `root_linear_velocity` block).  Add one accessor to `HybridStatePacker` to read them.

## Update rule

Insert one update in each sampler, between `x0_hat` and the existing jump.  Both samplers use
the same helper.

```
1. x0 = denoiser(sample, step_ids)
2. ApplyCleanMask(x0)                       // fixed rows must be clean before G is evaluated
3. g  = dG/du(x0)                           // rows 9..40, channels x and y only
4. zero every entry that is not (row in R, channel in {x,y}) or that has its clean bit set
5. L2-normalise g to gradient_clip_norm (1.0) if it exceeds it
6. s  = sigma_squared(source level)
7. x0 -= strength * s * g
8. run the existing jump on x0, then ApplyCleanMask as today
```

`sigma_squared` must come from one helper so the two samplers cannot drift:

```
DDIM : 1 - alpha_bar[source]
Flow : (level / max_level)^2        // the same ratio the flow step uses
```

The DDIM expression is the factor mjlab uses (`guidance.py`).  The flow expression is the
variance of the interpolation noise at the same ratio.

## What this guidance is and is not

- It changes only 2 of the 167 token columns, on 32 rows.  Bodies, latents and the six root
  pose/twist channels are untouched.
- It is **not** numerically equal to mjlab D4a.  That path differentiates through the frozen
  denoiser (input-VJP).  This path does not.  `strength` is therefore a different quantity and
  a value from a D4a run does not transfer.  Record that in the config comment.
- The gradient clip will bind often.  The gradient has 64 entries; with `std` near 0.5 and a
  velocity error near 1 m/s, its norm is near 2.0 against a clip of 1.0.  When the clip binds,
  the update behaves like fixed-magnitude descent and the error magnitude stops modulating it.
  Treat `gradient_clip_norm` as a first-class tuning knob, not a safety afterthought.

## Seams to change

| File | Seam | Change |
|---|---|---|
| `diffusion_types.h` | `DiffusionTaskMode` | add `VELOCITY_GUIDANCE = 2`; extend `IsSupportedGuidanceMode` |
| `diffusion_types.h` | new struct `VelocityGuidanceSpec` | `goal_ch[2]`, `mean[2]`, `std[2]`, `strength`, `first_row`, `last_row`, `active` |
| `diffusion_types.h` | `PlannerRequest`, `AcceptedPlan` | carry the spec; a plan whose mode is not the current mode stays refused |
| `diffusion_protocol.h` | `kPayloadVersion` | `3` -> `4` |
| `diffusion_protocol.cc` | encode and decode | one fixed-size spec block; refuse a spec on a non-velocity request and a missing spec on a velocity request |
| `diffusion_numerics.h` | `SamplerConditions` | carry the spec |
| `diffusion_numerics.h` | `HybridStatePacker` | add `const StateLatentStats& Statistics() const` |
| `diffusion_numerics.cc` | `ValidateRequestCleanMask` | `VELOCITY_GUIDANCE` uses the frozen measured mask, as unguided does |
| new `diffusion_velocity_guidance.{h,cc}` | pure function | gradient and update; no ORT, no packer, unit-testable |
| `diffusion_numerics.cc` | both sampler loops | call the update between `x0_hat` and the jump |
| `diffusion_planner_worker.cc` | request validation, conditions fill | pass the spec through |
| `diffusion_runtime.cc` | `CurrentGuidanceMode` | three-valued |
| `diffusion_runtime.cc` | `BuildRequest` | compute `g_ch` from `rebase` and `velocity_yaw0`; latch `velocity_yaw0` at the first request |
| `diffusion_runtime.cc` | close and standby | clear the spec and the latch |
| `hardware_console.cc` | `HandleKey` | modal `w`/`a`/`s`/`d` handler |
| `hardware_diffusion_host.cc` | new `RequestVelocityGuidance` | `a+9`; refusals mirror `a+7`, and no reference clip is required |
| `hardware_config.cc` | new keys | `velocity_guidance` block |
| `hardware_runtime.cc` | manifest assembly | record mode, direction, goal, `yaw0`, strength |

## Keyboard precedence

The requested keys collide with two existing keys: `s` prints status, and `a` opens the
arm-modifier window.  Resolution:

- Add one modal guard at the top of `HandleKey`, next to the existing `menu_open_` guard.
  While a velocity engagement is prepared and not closed, `w`/`a`/`s`/`d` set the direction
  and do not reach the arm modifier or the help/status switch.
- `0`, `1` (damping stop) and `2` (JOINT_DEFAULT) stay outside the modal guard, so the stop
  path and the reset path are never blocked.
- Consequence to document in the help text: while this mode is engaged, `a+3`..`a+8` and `s`
  are unavailable.  The operator leaves with `0`/`1` or with `2`.

Alternative if the operator prefers to keep `a+3` reachable: let `a` set the arm window and
the left goal together, and move the status print from `s` to `p`.  This is a smaller
behaviour change but it needs runbook edits.

## Configuration

```yaml
diffusion:
  velocity_guidance:
    enabled: true          # admit a+9
    speed_mps: 0.5         # magnitude used by every direction key
    strength: 0.0          # 0 keeps both samplers bit-identical to today
    gradient_clip_norm: 1.0
    first_row: 9           # never below kCurrentRow + 1
    last_row: 40
```

Validation: `speed_mps` in `[0, 3]`, `strength` a non-negative finite number with **no upper
bound** (it is the operator's sweep knob; an overflow is refused by the sampler's finite check,
not by the config), `first_row` in `[9, 40]`,
`last_row` in `[first_row, 40]`, `gradient_clip_norm` in `(0, 100]`.

## Evidence

Manifest fields: `diffusion_guidance_mode`, `velocity_direction`, `velocity_goal_world_xy`,
`velocity_yaw0`, `velocity_strength`, `velocity_grad_norm_last`, `velocity_grad_norm_max`.

Plan trace: the applied gradient norm per reverse level, bounded to `kDdimUpdates`.

## Tests

Add cases to existing files.

| File | Case |
|---|---|
| new `diffusion_velocity_guidance_tests.cc` | Closed-form gradient equals central differences on a synthetic row set |
| same | Zero gradient when the measured velocity already equals the goal |
| same | Rows outside `[first_row, last_row]`, the `z` channel, the latent columns and every clean entry stay exactly zero |
| same | The clip binds above the bound and preserves the gradient direction |
| `diffusion_numerics_tests.cc` | `strength = 0` gives a bit-identical plan to the unguided sampler, for DDIM and for flow |
| `diffusion_numerics_tests.cc` | Mean predicted planar speed rises monotonically with `strength` on a frozen window |
| `diffusion_numerics_tests.cc` | Rows 0..8 are bit-identical after guidance, both samplers |
| `diffusion_runtime_codec_tests.cc` | Version 4 round trip; a version 3 payload is refused; a spec on an unguided request is refused |
| `diffusion_runtime_guidance_tests.cc` | `a+9` admission and refusal paths; `CurrentGuidanceMode` transitions; the accepted-plan mode check rejects a plan from the previous engagement |
| `hardware_logic_core_tests.cc` | `w`/`a`/`s`/`d` do not reach the arm modifier while the mode is engaged; `0`/`1`/`2` still work |

## Validation sequence

1. `./build_controller.sh sim` and the host test suites (`./build_controller.sh sim --test`).
2. The unit suites.  The gate is `ctest -I 1,30`, not `-I 1,29`: this change adds
   `diffusion_velocity_guidance_tests` as CTest 30, outside the historical range.  Run it from
   `~/ws/build/x2_rl_deploy_controller` inside the `x2-humble` container after sourcing ROS and
   the workspace.
3. Headless sim, `denoise_delay_ms: 0`, one direction, four `strength` values including 0.
   Check the plan's mean velocity over rows 9..40 against the goal, and the applied gradient
   norm.  `strength = 0` must match the unguided run bit for bit.
4. One sim run with `denoise_delay_ms` set to the measured Orin plan age, for the plan-staleness
   question raised on 2026-10-23.
5. Hardware: not authorized by this plan.  The operator owns activation.

## Risks and limits

- **Approximation.**  Reconstruction guidance is not input-VJP.  Expect a weaker and less
  accurate effect per unit `strength`, and expect tuning that does not transfer from mjlab.
- **Reachability.**  The D5 model was trained on a continuation corpus of a bounded speed
  range.  A 0.5 m/s goal may be outside that range for some clips.  A guidance run that
  produces a plan the robot cannot follow is a model limit, not a guidance bug.  Measure the
  plan-level velocity before reading the robot-level result.
- **No position objective.**  The cost constrains velocity only.  The predicted position is
  free to drift, exactly as it is today.
- **Keyboard collision.**  `a` and `s` change meaning while the mode is engaged.  See above.
- **Hardware behaviour is not validated by this plan.**

## Out of scope

- Exact input-VJP guidance.
- A yaw-rate goal.
- A subscribed `cmd_vel` or joystick topic.
- Retraining, or a new bundle.
- Plan chaining and the keyframe mode's behaviour.

## Open questions

- Should the ladder in `velocity_guidance.speed_mps` be in the plan, or fixed at 0.5?
- Should the goal survive a mode switch inside the lane, or be cleared like the keyframe
  selection is on `a+7`?
