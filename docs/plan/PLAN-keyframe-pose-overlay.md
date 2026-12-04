# Plan: keyframe pose overlay for the D5 lane

Status: NOT IMPLEMENTED. Paused by the operator on 2026-10-17 after the first stages were
reverted. The findings below still hold: the mode, the mask rule, the row writer and both
samplers already exist, so the only new work is an input path for a pose. Do not start it
without a decision to pay for that input path.

## Goal

Give the D5 controller a pose target that does not need a reference clip. While a pose file is
configured, every plan fixes **one complete future state row** (16 ticks ahead) to that pose. The
robot drives toward the pose and then holds it.

The capability is family-neutral. The request builder, the clean mask, the row writer and both
samplers are shared by the diffusion and the flow family, so one change serves both.

The operator decided:

- **rolling offset**, not a one-shot absolute tick. There is no tick epoch and no expiry rule.
- the pose is aligned to the robot: its root lands at the robot's measured root, its height is the
  pose's own root `z`, and its facing is aligned to the robot's measured yaw. The pose therefore
  means "adopt this posture, here and facing the way you face".

## What already exists (do not re-implement)

| Piece | Location |
|---|---|
| `DiffusionTaskMode::KEYFRAME_INPAINTING`, `IsSupportedGuidanceMode` | `include/x2_rl_deploy_controller/diffusion_types.h:175-193` |
| Mask rule: future **state** rows may be fixed, future **latent** rows never | `src/diffusion_numerics.cc:420-432` |
| `WriteKeyframeRow(packer, rebase, target, request, error)` | `src/diffusion_noise.cc:26-46` |
| `KeyframeTarget { window_row, aligned_state }` | `include/x2_rl_deploy_controller/diffusion_guidance.h:215` |
| `GuidanceAlignment`, `AlignReferenceFrame` | `include/x2_rl_deploy_controller/diffusion_guidance.h:174-184`, `src/diffusion_guidance.cc:431` |
| Fixed rows restored before and after every update | `src/diffusion_numerics.cc` (DDIM and Euler) |
| Request assembly and the guided write block | `src/diffusion_runtime.cc:1370-1445` |
| `kKeyframeNearOffset = 16`, `kKeyframeNearRow = 24` | `include/x2_rl_deploy_controller/diffusion_guidance.h:63-66` |

The `a`+8 engagement already runs this mode. It is driven by a reference clip, at rows 24 and 38.

## Change set

### K1 - pose file loader and config key

New unit `include/x2_rl_deploy_controller/keyframe_pose.h` + `src/keyframe_pose.cc`:

```c++
/// Load one world-frame pose row.  The file is YAML, like the bundle descriptor and the
/// hardware config.  A refusal here happens at startup, before any engagement can run.
bool LoadKeyframePoseFile(const std::string& path, WorldState* pose, std::string* error);
```

File format, schema `x2-d5-keyframe-pose-v1`:

```yaml
schema: x2-d5-keyframe-pose-v1
root_position: [x, y, z]
root_quaternion_wxyz: [w, x, y, z]
root_linear_velocity: [x, y, z]                  # optional, default zero
root_angular_velocity: [x, y, z]                 # optional, default zero
body_positions: [[x, y, z], ... 20 rows]         # required, frozen body count
body_linear_velocities: [[x, y, z], ... 20 rows] # optional, default zero
```

Refusals: file unreadable, not a mapping, unknown or missing `schema`, missing required key, wrong
row count, non-finite value, quaternion with a norm outside 1e-3 of unity.

Config: `sim.diffusion.keyframe_pose_file` (string, empty means off) in `hardware_config`, parsed and
stored beside the other `sim.diffusion` keys.

### K2 - overlay in the request builder

1. `diffusion_guidance` gains one helper that builds the pose alignment from the pose row and the
   request's rebase frame:

   ```c++
   /// origin = the pose's own root; target = the robot's measured root XY with the pose's own
   /// root z; yaw = measured yaw minus the pose's yaw.  A rigid transform of the whole pose.
   bool BuildPoseAlignment(const WorldState& pose, const HybridRebaseFrame& rebase,
                           GuidanceAlignment* alignment, std::string* error);
   ```

2. The runtime loads the pose once during preparation and refuses when a guidance clip selection
   and a pose file are both active. One of them owns the keyframe rows.

3. In the request builder, beside the `guidance_active` block, a pose block:

   ```c++
   if (keyframe_pose_active) {
     // row 24, the near offset the guided engagement uses
     KeyframeTarget target{aligned_pose, kKeyframeNearRow};
     WriteKeyframeRow(*packer, rebase, target, &built, &error);
   }
   ```

   The row content is `AlignReferenceFrame(pose, alignment)`, then normalized by the same packer
   call the measured prefix uses. The future latent stays unknown. The current row stays the
   measured pose, so the executed first action is not a teleport.

4. The mode predicate becomes "clip guidance **or** pose file active", so
   `PlannerRequest::guidance_mode` is `KEYFRAME_INPAINTING` in both cases.

### K3 - tests (critical paths only)

1. Loader: valid file; missing file; 19 body rows; non-finite value; non-unit quaternion.
2. Overlay: a built request carries `KEYFRAME_INPAINTING`, `state_clean[24] == 1`,
   `latent_clean[24] == 0`, rows 0..8 unchanged, row 24 equals the normalized aligned pose, and
   every other future row is untouched.
3. Off by default: without a pose file the request mask is the frozen mask and the mode is
   unguided.
4. One flow run of the builder path, to prove the flow sampler accepts the mask.

## Out of scope

One-shot absolute ticks, clip guidance for the flow family, any guidance cost or gradient, new
console keys, bundle descriptor changes, and a pose in odometry coordinates.

## Acceptance

- Build with zero failures.
- New tests pass; the existing guidance, bundle and flow suites stay green.
- `--check-config` passes with a pose file configured, and refuses a malformed one.
- One sim engagement per family with the overlay active. The parent runs this.
