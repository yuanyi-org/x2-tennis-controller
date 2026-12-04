# X2 forward kinematics for the D5 state

The trained X2 diffusion policy consumes a 135-value world state that contains the
origins and linear velocities of 20 tracked bodies
(`x2_rl_deploy_controller/include/x2_rl_deploy_controller/diffusion_types.h`,
`kBodyCount = 20`).  On hardware those bodies are not measured.  They must be
reconstructed by forward kinematics from the measured joint positions and
velocities.  This directory holds the table and the reference implementation for
that reconstruction.

Status: the table and the reference implementation are validated against MuJoCo.
The controller-side C++ port exists as `src/x2_body_kinematics.cc` (Stage B of
`docs/plan/PLAN-hardware-root-state-integration.md`): it compiles the table into a
header and is compared against a recorded MuJoCo fixture by
`tests/x2_body_kinematics_tests.cc`.

## Files

| File | Role |
| --- | --- |
| `x2_body_table.json` | Generated data: the 33-body tree, the 31 hinges, the frozen 20-body contract order |
| `generate_x2_body_table.py` | Writes the table from the deployment MJCF and validates it immediately |
| `x2_fk.py` | Numpy-only forward kinematics that reads the table; the reference for the C++ port |
| `generate_cpp_body_table.py` | Renders `x2_body_table.json` into the compiled header `include/x2_rl_deploy_controller/x2_body_table_generated.h`; `--check` proves the header is current |
| `generate_cpp_kinematics_fixtures.py` | Records the MuJoCo inputs and expected outputs of `tests/x2_body_kinematics_tests.cc`; `--check` proves the fixture is current |
| `verify_x2_fk.py` | The MuJoCo comparison, the bundle-contract cross-check, the generated-header check, the fixture-shape check, and the tests that need no simulator |
| `test_x2_fk.py` | Test entry point |

## The C++ port

| File | Role |
| --- | --- |
| `include/x2_rl_deploy_controller/x2_body_kinematics.h` | The interface: `RootState`, `TrackedBodyState`, `ComputeTrackedBodyState` |
| `include/x2_rl_deploy_controller/x2_body_table_generated.h` | The compiled table; generated, never edited by hand |
| `src/x2_body_kinematics.cc` | The table walk and the refusal rules |
| `tests/x2_body_kinematics_tests.cc` | The fixture comparison, the finite-difference check and the refusal cases |
| `tests/fixtures/x2_body_kinematics_fixtures.json` | The recorded MuJoCo fixture |

The port needs no MuJoCo, no ORT and no ROS at run time or at test time.

## Regenerate and validate

```bash
cd x2_controller/x2_rl_deploy_controller/tools/x2_kinematics
/home/agiuser/projects/mjlab/.venv/bin/python3 generate_x2_body_table.py \
  --mjcf /home/agiuser/projects/mjlab/src/mjlab/asset_zoo/robots/agibot_x2/xmls/x2_ultra.xml \
  --out x2_body_table.json --check-samples 512
```

MuJoCo is needed only to generate and to compare.  `x2_fk.py` and the tests in
`verify_x2_fk.py` need numpy alone, so the controller lane and the robot can run
them:

```bash
python3 test_x2_fk.py        # 7 checks, no MuJoCo
```

Regenerate the compiled header and the C++ fixture, and check both for staleness:

```bash
python3 generate_cpp_body_table.py --check
/home/agiuser/projects/mjlab/.venv/bin/python3 generate_cpp_kinematics_fixtures.py --check
```

`test_x2_fk.py` runs the header check itself, so a table change that was not rendered into
the header fails there.  The fixture check needs MuJoCo, and the C++ test reads only the
recorded file.

Run the C++ test (container, or any host with Eigen and yaml-cpp; the CMake target is
`x2_body_kinematics_tests`, ctest name `body_kinematics_tests`):

```bash
x2_body_kinematics_tests tests/fixtures/x2_body_kinematics_fixtures.json
```

## Validation evidence (2026-10-11)

512 random configurations, joints drawn inside 80 % of their ranges, random root
pose and twist, compared against MuJoCo `mj_kinematics` and `mj_jac`:

| Quantity | Worst error |
| --- | --- |
| Body origins, all 33 bodies | 9.9e-16 m |
| Body origins, the 20 tracked bodies | 9.9e-16 m |
| Body orientations, quaternion separation | 0.0 (bit-exact) |
| Body-origin linear velocities, all bodies | 3.3e-15 m/s |
| Body-origin linear velocities, the 20 tracked | 3.3e-15 m/s |

The self-checks that need no simulator also pass: the contract (33 bodies, 31
hinges, 20 tracked in the frozen order), invariance under a root rotation, and
the analytic velocities against a central finite difference of the positions.

Independent of that, the table is cross-checked against a **deployed bundle's own
contract**, which is the list the trained model was exported against:

```bash
python3 verify_x2_fk.py --contract ../../config/rl_model/vgk8-baseline/references/vgk000.json
```

All eight `vgk8-baseline` references pass: the tracked order equals the bundle's
`tracked_bodies` and the reference's `body_names`, each `tracked_body_indices`
entry maps to the same name, and the 32 contract `robot_bodies` equal table
indices 1 to 32, with MuJoCo's world body at 0.  The anchor body is `torso_link`
at contract index 15, which is what the controller anchors on.

This is **software validation only**.  It proves that the table reproduces the
model.  It does not prove that the model matches the physical robot's link
geometry or joint offsets.

## Validation evidence: the C++ port (2026-10-12)

`tests/x2_body_kinematics_tests.cc` compares the C++ port against 14 recorded MuJoCo
cases (`tests/fixtures/x2_body_kinematics_fixtures.json`): two fixed cases (zero joints with
an identity root, and a far, rotated root) and twelve with random joints inside 80 % of the
ranges, a random root pose and a random root twist.  The recorded expected values are
`data.xpos` and `mj_jac @ data.qvel` from MuJoCo itself, so the oracle does not depend on
`x2_fk.py`.  The fixture writes the joint values in a shuffled order per case, so the run
proves the name mapping rather than the file order.

| Quantity | Worst error in the C++ run of 2026-10-12 | Limit in the test |
| --- | --- | --- |
| Tracked body origins | 2.2e-6 m | 1.0e-4 m |
| Tracked body world linear velocities | 1.2e-6 m/s | 1.0e-4 m/s |

The residual is the float32 arithmetic of the controller state, not a model difference.
The suite also checks, without MuJoCo, that the analytic velocity equals a central finite
difference of the positions (worst 1.3e-5 m/s), that the re-exported body order equals the
frozen literal, that the root pose passes through unchanged, and that missing, repeated and
non-finite measurements are refused with a reason that names the item.

## Frame contract

Source: `mjlab/src/mjlab/tasks/tracking/diffusion/runtime_x2.py:532-545`, which
builds the state the policy was trained on.

| State field | Frame |
| --- | --- |
| root position, root quaternion | world |
| root linear velocity, **root angular velocity** | world |
| body positions, body linear velocities | world |

Consequences for hardware:

* `x2_fk.forward(...)` returns world-frame positions and velocities, so its
  output is used directly.
* The torso IMU gyro is a **body-frame** angular velocity.  It must be rotated by
  the root orientation before it enters `state[12:15]`.  This is a real
  conversion, not a formality.
* The D5 packing then rotates the position and velocity differences into the
  current row's yaw frame (`src/diffusion_numerics.cc`), which is a separate step
  and does not change what the caller must supply.

## Traps found while validating

* MuJoCo's free-joint velocity is a hybrid: the translational part is in the
  **global** frame, the rotational part in the **body** frame.  Feeding a
  world-frame angular velocity into `qvel[3:6]` silently produces a large
  velocity error that only appears when the root is rotated.
* A free joint takes its pose from `qpos`, so the root body's own `body_pos` is
  unused.  The table keeps the value but `x2_fk.py` never applies it, and a test
  proves that.
* Every hinge in this model has `jnt_pos = 0`, so the anchor sits at the body
  origin.  A hinge rotation therefore never moves its own body origin, and the
  velocity recursion uses the parent's angular velocity for the offset term.
* An orientation error measured as `2*arccos(|dot|)` is ill-conditioned near
  zero: a machine-epsilon quaternion difference reads as 1e-7 rad.  Use the
  vector separation `min(|q1-q2|, |q1+q2|)`, which is `2 sin(theta/2)`.

## Notes for the integration owner

* The table is data only.  It is compiled into
  `include/x2_rl_deploy_controller/x2_body_table_generated.h`; nothing here needs MuJoCo at
  runtime.
* The walk is over the 33 bodies in topological order, then the velocity pass over the same
  order.
* Measured joint positions and velocities enter `ComputeTrackedBodyState` as named values,
  never as an index.  The HAL order and the ONNX metadata order are not the table's order.
* The 20 tracked bodies feed a 135-value row; the pelvis is row 0 of both the table's
  tracked list and the state layout.
* The root enters as world-frame position, orientation, linear velocity and angular
  velocity.  The measured gyro is body frame and must be rotated by the root orientation
  before it is passed in.
