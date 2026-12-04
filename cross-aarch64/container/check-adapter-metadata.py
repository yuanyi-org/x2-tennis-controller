#!/usr/bin/env python3
"""check-adapter-metadata.py — verify the ONNX metadata the controller relies on.

Runs inside the builder image (needs the `onnx` python package). The controller builds
its observations and gains from the model's own metadata; if a key is missing or a list
has the wrong length, the runtime refuses to start (see policy_adapter.cc,
velocity_adapter.cc). This gate checks the same rules offline, before a release is
packaged, so a bad export cannot reach the robot.

Usage:
  check-adapter-metadata.py <model.onnx> --contract velocity [--expect-joints 31]
                                                     [--dump-json <out.json>]

Exit code 0 = pass, 1 = contract failure, 2 = usage/IO error.
"""
import argparse
import json
import math
import sys

try:
    import onnx
except ImportError:  # pragma: no cover
    print("check-adapter-metadata: onnx python module unavailable", file=sys.stderr)
    sys.exit(2)

# Keep in sync with kRequiredMetadataKeys in policy_adapter.cc.
REQUIRED_KEYS = [
    "joint_names",
    "default_joint_pos",
    "joint_stiffness",
    "joint_damping",
    "action_scale",
    "observation_names",
    "observation_terms_scale",
    "command_names",
]

# Keep in sync with kRequiredOrder in velocity_adapter.cc.
VELOCITY_OBS_ORDER = [
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "actions",
    "command",
]

# The 31 X2 joints, as robot_model.h groups them.
ROBOT_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_yaw_joint", "left_wrist_pitch_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_roll_joint",
    "head_yaw_joint", "head_pitch_joint",
]


def parse_list(value):
    return [v.strip() for v in value.split(",") if v.strip() != ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--contract", default="velocity", choices=["velocity", "tracking"])
    ap.add_argument("--expect-joints", type=int, default=len(ROBOT_JOINTS))
    ap.add_argument("--dump-json", default="")
    args = ap.parse_args()

    report = []
    failures = []

    def ok(msg):
        report.append("ok: " + msg)

    def fail(msg):
        report.append("FAIL: " + msg)
        failures.append(msg)

    try:
        model = onnx.load(args.model)
    except Exception as exc:  # noqa: BLE001 - report any load failure the same way
        print("check-adapter-metadata: cannot load %s: %s" % (args.model, exc), file=sys.stderr)
        return 2

    props = {p.key: p.value for p in model.metadata_props}
    in_shapes = {i.name: [d.dim_value for d in i.type.tensor_type.shape.dim] for i in model.graph.input}
    out_shapes = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in model.graph.output}

    if args.contract == "tracking":
        # Named tracking deployment is compiled/validated by the shared C++ loader. This
        # Python helper deliberately reports independent ONNX facts only: it must not
        # duplicate a fixed 164/order/unit-scale rule and reject a valid 161/167/scaled
        # contract before the authoritative loader sees it.
        missing = [k for k in REQUIRED_KEYS if k not in props]
        if missing:
            fail("missing common metadata key(s): " + ", ".join(missing))
        else:
            ok("common metadata keys present")
        joint_names = parse_list(props.get("joint_names", ""))
        n = len(joint_names)
        if n and len(set(joint_names)) != n:
            fail("joint_names contains duplicates")
        graph_obs = in_shapes.get("obs", [])
        if len(graph_obs) == 2 and graph_obs[0] == 1 and graph_obs[1] > 0:
            ok("obs graph shape %s (C++ loader is contract authority)" % graph_obs)
        else:
            fail("obs must have fixed [1,N] shape; got %s" % graph_obs)
        ts = in_shapes.get("time_step", [])
        if ts != [1, 1]:
            fail("time_step input must be [1,1]; got %s" % ts)
        else:
            ok("time_step input %s" % ts)
        action_shape = out_shapes.get("actions", [])
        if len(action_shape) == 2 and action_shape[0] == 1 and action_shape[1] == n:
            ok("actions output %s matches %d declared joints" % (action_shape, n))
        else:
            fail("actions output %s does not match %d declared joints" % (action_shape, n))
        try:
            scales = [float(v) for v in parse_list(props.get("observation_terms_scale", ""))]
            if not all(math.isfinite(v) for v in scales):
                fail("observation_terms_scale contains non-finite values")
            else:
                ok("observation_terms_scale has %d finite scalar terms" % len(scales))
        except ValueError:
            fail("observation_terms_scale is not a scalar-number list")
        print("\n".join(report))
        passed = not failures
        print("check-adapter-metadata %s (%s facts only; C++ loader is authority)" %
              ("PASS" if passed else "FAIL", args.contract))
        if args.dump_json:
            with open(args.dump_json, "w") as fh:
                json.dump({"contract": args.contract, "pass": passed, "joint_count": n,
                           "graph_obs_dim": graph_obs[1] if len(graph_obs) == 2 else None,
                           "failures": failures, "checks": report}, fh, indent=2)
        return 0 if passed else 1

    # --- velocity contract -----------------------------------------------------------
    missing = [k for k in REQUIRED_KEYS if k not in props]
    if missing:
        fail("missing required metadata key(s): " + ", ".join(missing))
    else:
        ok("all %d required metadata keys present" % len(REQUIRED_KEYS))

    if failures:
        print("\n".join(report))
        print("check-adapter-metadata FAIL")
        return 1

    joint_names = parse_list(props["joint_names"])
    n = len(joint_names)

    if len(set(joint_names)) != n:
        fail("joint_names contains duplicates")
    if n != args.expect_joints:
        fail("joint_names has %d entries, expected %d" % (n, args.expect_joints))
    else:
        ok("joint_names has %d unique entries" % n)

    unknown = [j for j in joint_names if j not in ROBOT_JOINTS]
    if unknown:
        fail("joint_names contains joints the controller does not know: " + ", ".join(unknown))
    if n == len(ROBOT_JOINTS) and set(joint_names) == set(ROBOT_JOINTS):
        if joint_names == ROBOT_JOINTS:
            ok("joint order matches robot_model.h order")
        else:
            ok("joint set matches robot_model.h (different order; the adapter maps by name)")

    def numbers(key, min_value=None):
        """Parse a comma-separated float list and apply per-element rules."""
        try:
            values = [float(v) for v in parse_list(props[key])]
        except ValueError:
            fail("metadata %s is not a list of numbers" % key)
            return None
        if len(values) != n:
            fail("metadata %s has %d values, expected %d" % (key, len(values), n))
            return None
        if not all(math.isfinite(v) for v in values):
            fail("metadata %s contains a non-finite value" % key)
            return None
        if min_value is not None and min(v for v in values) < min_value:
            fail("metadata %s contains a value below %g" % (key, min_value))
            return None
        ok("metadata %s: %d finite values, range %.4g..%.4g" % (key, len(values), min(values), max(values)))
        return values

    default_pos = numbers("default_joint_pos")
    numbers("joint_stiffness", min_value=0.0)
    numbers("joint_damping", min_value=0.0)
    numbers("action_scale")

    obs_names = parse_list(props["observation_names"])
    if obs_names != VELOCITY_OBS_ORDER:
        fail("observation_names is %s, expected %s" % (obs_names, VELOCITY_OBS_ORDER))
    else:
        ok("observation_names is the velocity layout %s" % (VELOCITY_OBS_ORDER,))

    try:
        scales = [float(v) for v in parse_list(props["observation_terms_scale"])]
    except ValueError:
        fail("observation_terms_scale is not a list of numbers")
        scales = None
    if scales is not None:
        if len(scales) != len(obs_names):
            fail("observation_terms_scale has %d values, expected %d (one per observation term)"
                 % (len(scales), len(obs_names)))
        elif any(abs(s - 1.0) > 1e-6 for s in scales):
            fail("observation_terms_scale must be all 1.0 (the actor normalizer is baked into the model); got %s"
                 % (scales,))
        else:
            ok("observation_terms_scale is all 1.0 for %d terms" % len(scales))

    command_names = parse_list(props["command_names"])
    if command_names != ["twist"]:
        fail("command_names is %s, expected ['twist']" % (command_names,))
    else:
        ok("command_names is ['twist'] (a 3-element command)")

    # Derived observation size must match the graph: 3 + 3 + n + n + n + 3.
    derived = 6 + 3 * n + 3
    graph_obs = in_shapes.get("obs", [])
    if len(graph_obs) == 2 and graph_obs[1] == derived:
        ok("derived observation size %d matches the graph input obs%s" % (derived, graph_obs))
    else:
        fail("derived observation size %d does not match graph input obs%s" % (derived, graph_obs))

    action_shape = out_shapes.get("actions", [])
    if len(action_shape) == 2 and action_shape[1] == n:
        ok("actions output %s matches the %d policy joints" % (action_shape, n))
    else:
        fail("actions output %s does not match the %d policy joints" % (action_shape, n))

    if default_pos is not None:
        # The joint-default trajectory walks to this pose; report it for the record.
        ok("default_joint_pos range %.4f..%.4f rad" % (min(default_pos), max(default_pos)))

    print("\n".join(report))
    passed = not failures
    print("check-adapter-metadata %s (%s)" % ("PASS" if passed else "FAIL", args.contract))
    if args.dump_json:
        with open(args.dump_json, "w") as fh:
            json.dump(
                {
                    "contract": args.contract,
                    "pass": passed,
                    "joint_count": n,
                    "derived_obs_dim": derived,
                    "failures": failures,
                    "checks": report,
                },
                fh,
                indent=2,
            )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
