# Report — tennis target slew limit

- Date: 2026-11-07 (+08).
- Repository: `/home/agiuser/projects/x2_docker`, branch `fxy/test/flow-runner`.
- Scope: software, `safety.tennis_joint_rate_limit`, the 112-wide tennis family only.
- Status: implemented; measured in the simulator; **not tested on a robot**.
- Update 2026-11-11 (+08): **disabled** in `x2_tennis.yaml`, `x2_tennis_hardware.yaml` and
  `x2_tennis_mocap_hardware.yaml` (`max_rad_s: 1000000.0`). The limit was added for the earlier
  policies that swung the robot wildly. It removed about 78 % of the commanded motion on the legs
  and the waist (22 % kept on left ankle pitch) while the exempt right arm passed through
  unchanged. See `HANDOVER-SIM-REPLAY-COMPARISON.md`. The policy's own targets still exceed the
  mechanical limits, so this report's saturation argument no longer bounds the commanded motion.

## 1. Why

Commit `6ce2200` removed target slew limiting from every lane. That decision came from a
validated policy whose legitimate landing motion was 24 rad/s, and it is still right for
standing, tracking, diffusion and joint-default. The tennis family is different: the policy
is not converged, its action magnitudes on the robot reached 25 against a simulated 2.7, and
a fall is the expected outcome of a bad ball estimate rather than a policy the operator can
trust. A bound on how fast the commanded target may move limits what one bad inference can
do to the machine.

## 2. What it is, and what it is not

`safety.tennis_joint_rate_limit.max_rad_s` bounds the rate of the **commanded target
position** of every joint the tennis export drives, except the joints named in
`exempt_joints`. Default absent = no limit, so no other lane changes behaviour.

It is **not** a bound on measured joint speed. The PD still pulls toward the target, so a
large target error remains possible; the torque-saturation counter stays the evidence for
that. It is also not a torque or current limit, and it says nothing about the ball.

The step is measured from the last **emitted** target, so consecutive cycles compose into a
ramp at exactly the configured rate whatever the control period is. The first command after
engagement is seeded with the measured pose, so enabling the limit cannot itself create a
step. The limit applies to the RL command path only (`JointCommandPipeline::Step`); the
JOINT_DEFAULT minimum-jerk trajectory and the damping profile are unchanged, so arming the
robot and the 3 s transition to the carry pose behave exactly as before.

## 3. Measured, simulator, 2026-11-07

Config `x2_tennis.yaml`, `max_rad_s: 2.0`, exempt = the seven right-arm joints
(`right_shoulder_pitch/roll/yaw`, `right_elbow`, `right_wrist_yaw/pitch/roll`). Both runs used
the s9c export, the suspended harness and the same key sequence. The rate is computed from
the recorded `tgt<i>` columns of `samples_<run>.csv` as `|Δtarget| / Δt` between consecutive
500 Hz rows, restricted to rows in `RL_BLEND`/`RL_ACTIVE`.

| run | limiter | worst non-exempt target rate | worst exempt (right arm) | max measured joint speed |
|---|---|---|---|---|
| `20261107T063933Z` | off | **33.22 rad/s** | 43.98 rad/s | 14.45 rad/s |
| `20261107T071828Z` | on | **1.95 rad/s** | 3.00 rad/s | 4.71 rad/s |

The limit holds to its own value on the limited joints, and the exempt arm keeps its full
rate, which is the intent: the racket arm is the one group that must move quickly.

Both runs fell inside about one second of `RL_ACTIVE` (`tilt_exceeded`, 95.5° and 88.4°).
The unlimited run fell as well, and faster, so the fall is **not** attributable to the
limiter. The two runs also differ in ball state — the ball was released before engagement in
the first and stayed welded in the second — so neither is a clean balance test.

## 4. Open question: 2 rad/s on the legs

The configured value covers the legs. A recovery step needs more: the unlimited run recorded
14.45 rad/s of measured joint speed, and the limited run only 4.71 rad/s, because the legs
could not follow their targets faster than 2 rad/s. **Not measured:** whether a leg-limited
run can stay upright on its own for longer than the roughly 1 s both runs survived. Until a
run shows that, treat the leg limit as unvalidated for balance.

The knob is in the configuration, so the alternatives need no code change:

```yaml
  tennis_joint_rate_limit:
    max_rad_s: 2.0
    exempt_joints: [ ...seven right-arm joints... , left_hip_pitch_joint, ... ]  # legs free
```

or a larger `max_rad_s` for the whole body.

## 5. Gates

- `x2_hardware_logic_tests`: new cases pin the arithmetic (one cycle step = rate × dt,
  100 cycles reach exactly the rate, a sign reversal is limited from the last emitted target,
  a 20 ms period allows a proportional step, the exempt joint is untouched, gains are never
  limited, and `max_rad_s: 0` limits nothing).
- `x2_hardware_logic_config_tests`: the block is optional; a missing rate, a non-positive
  rate, a malformed list or a non-map block each produce one error.
- A launch prints `tennis joint rate limit: 2 rad/s (7 exempt)`, so an operator can see that
  the limiter is on rather than infer it.
- `--check-config` passes on `x2_tennis.yaml` and `x2_tennis_hardware.yaml`; structure check
  passes with the `safety` block parser moved to `src/hardware_config_safety.cc`.

## 6. Limitations

- **Not tested on a robot.** Every number above is simulator.
- The limit does not make a bad ball estimate safe; it only bounds how fast the command may
  chase it. An out-of-distribution ball still produces a wrong pose, just reached slower.
- Nothing limits the exempt right arm, the ball-release path, or the joint-default trajectory.
- The measured joint speed can still exceed the target rate transiently, because the PD acts
  on target error and the joints carry momentum.
