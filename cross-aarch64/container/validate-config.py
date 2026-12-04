#!/usr/bin/env python3
"""validate-config.py — offline controller-config validation (Gate F, structural part).

Runs inside the builder image (needs pyyaml). Parses the YAML, checks the structural
invariants of whichever schema it finds, and FAILS CLOSED if the config contains
simulator-only absolute paths (/work/x2_docker) unless VERIFY_SMOKE=1 is set.

Two schemas are understood:
  rl_config  the simulator/tracking config (seq, kps, kds, num_obs, actor_obs_seq)
  hardware   the hardware release config (robot, policy, command, damping, joint_default,
             limits, safety, evidence); legacy slew_rates is ignored; its policy.path is resolved against

             the config's own directory so a bundle with a broken model path fails here

This gate is deliberately structural: the controller's real loader is exercised by
verify.sh Gate F2 (`--check-config`), so the runtime rules are not duplicated here.

Creates no ROS publishers and touches no robot state. Pure local file parsing.
"""
import os
import sys

try:
    import yaml
except ImportError:  # pragma: no cover
    print("validate-config: pyyaml unavailable", file=sys.stderr)
    sys.exit(2)


def fail(msg):
    print("FAIL: " + msg, file=sys.stderr)
    return False


def validate_hardware(cfg, path, text):
    """Structural checks for the hardware release schema (see config/hardware/)."""
    ok = True

    def fail(msg):
        nonlocal ok
        print("FAIL: " + msg, file=sys.stderr)
        ok = False

    config_dir = os.path.dirname(os.path.abspath(path))
    profile = cfg.get("profile")
    for key in ("robot", "policy", "command", "damping", "joint_default", "limits",
                "safety", "evidence"):
        if not isinstance(cfg.get(key), dict):
            fail("missing/invalid section '%s'" % key)
    if not ok:
        return False

    # The measured native profile is referenced relative to this config. If a section declares
    # a native_profile source but the file is absent, command mode refuses to start, so a
    # bundle missing it is broken even though the config itself parses.
    if isinstance(profile, dict):
        rel = str(profile.get("path") or "")
        if not rel:
            fail("profile.path is empty")
        else:
            resolved = rel if os.path.isabs(rel) else os.path.normpath(os.path.join(config_dir, rel))
            if os.path.exists(resolved):
                print("  profile.path resolves to %s" % resolved)
            else:
                fail("profile.path %r resolves to %s, which does not exist" % (rel, resolved))
        declared = []
        if isinstance(cfg.get("damping"), dict) and cfg["damping"].get("source") == "native_profile":
            declared.append("damping.source")
        if isinstance(cfg.get("joint_default"), dict) and cfg["joint_default"].get("gain_source") == "native_profile":
            declared.append("joint_default.gain_source")
        if declared and rel:
            resolved = rel if os.path.isabs(rel) else os.path.normpath(os.path.join(config_dir, rel))
            if os.path.exists(resolved):
                print("  %s need the native profile: present" % ", ".join(declared))
            else:
                fail("%s need the native profile at %s, which is missing" % (", ".join(declared), resolved))
    elif any((cfg.get("damping") or {}).get("source") == "native_profile",
             (cfg.get("joint_default") or {}).get("gain_source") == "native_profile"):
        fail("a native_profile source is declared but the config has no 'profile' section")

    policy = cfg["policy"]
    if policy.get("adapter") != "velocity":
        fail("policy.adapter is %r, expected 'velocity'" % (policy.get("adapter"),))
    rel = policy.get("path") or ""
    if not rel:
        fail("policy.path is empty")
    else:
        resolved = rel if os.path.isabs(rel) else os.path.normpath(os.path.join(config_dir, rel))
        if os.path.exists(resolved):
            print("  policy.path resolves to %s" % resolved)
        else:
            fail("policy.path %r resolves to %s, which does not exist" % (rel, resolved))
    for key in ("expect_input", "expect_output"):
        if not policy.get(key):
            fail("policy.%s is empty" % key)
    mult = policy.get("gain_multiplier", 0.7)
    if not isinstance(mult, (int, float)) or not (0.5 <= mult <= 1.5):
        fail("policy.gain_multiplier should be near 1.0 (design band 0.7-1.3 x); got %r" % (mult,))

    command = cfg["command"]
    if command.get("publish_hz") != 500:
        fail("command.publish_hz is %r; the measured robot loop is 500 Hz" % (command.get("publish_hz"),))
    inf = command.get("inference_hz")
    if not isinstance(inf, int) or inf <= 0 or inf > command.get("publish_hz", 0):
        fail("command.inference_hz %r is not a positive rate below publish_hz" % (inf,))
    if not isinstance(command.get("acknowledge_unmeasured_profiles"), bool):
        fail("command.acknowledge_unmeasured_profiles must be a boolean")

    damping = cfg["damping"]
    for key in ("stiffness", "damping"):
        v = damping.get(key)
        if not isinstance(v, (int, float)) or v < 0:
            fail("damping.%s is not a non-negative number: %r" % (key, v))
    if not str(damping.get("provenance", "")).strip():
        fail("damping.provenance is empty (every unmeasured value must say where it came from)")

    jd = cfg["joint_default"]
    dur = jd.get("min_duration_s")
    if not isinstance(dur, (int, float)) or dur < 3.0:
        fail("joint_default.min_duration_s must be >= 3.0 (design section 8.3); got %r" % (dur,))
    for key in ("gain_source", "pose_source"):
        if not jd.get(key):
            fail("joint_default.%s is empty" % key)

    safety = cfg["safety"]
    for key in ("sensor_timeout_ms", "action_timeout_ms", "loop_gap_latch_ms", "joy_timeout_ms", "arm_window_ms"):
        v = safety.get(key)
        if not isinstance(v, int) or v <= 0:
            fail("safety.%s is not a positive integer: %r" % (key, v))

    if not cfg["evidence"].get("dir"):
        fail("evidence.dir is empty")

    print("  adapter=%s expect_input=%s expect_output=%s command=%sHz inference=%sHz ack_unmeasured=%s" %
          (policy.get("adapter"), policy.get("expect_input"), policy.get("expect_output"),
           command.get("publish_hz"), inf, command.get("acknowledge_unmeasured_profiles")))
    print("  profiles: damping=%s joint_default.gain_source=%s" %
          (damping.get("provenance", "")[:60], jd.get("gain_source")))

    # Optional second policy: the tracking adapter ('a' then '4'). When present, its model
    # must exist in the bundle and its adapter must be 'tracking' (placeholder deployment).
    tracking = cfg.get("tracking_policy") or {}
    if tracking:
        if not isinstance(tracking, dict):
            fail("tracking_policy must be a section when present")
        elif tracking.get("adapter") != "tracking":
            fail("tracking_policy.adapter is %r, expected 'tracking'" % (tracking.get("adapter"),))
        else:
            tpath = str(tracking.get("path") or "")
            if not tpath:
                fail("tracking_policy.path is empty")
            else:
                tres = tpath if os.path.isabs(tpath) else os.path.normpath(os.path.join(config_dir, tpath))
                if os.path.exists(tres):
                    print("  tracking_policy.path resolves to %s" % tres)
                else:
                    fail("tracking_policy.path %r resolves to %s, which does not exist" % (tpath, tres))
            tmotion = tracking.get("motion") or {}
            start = tmotion.get("start_frame", 0)
            if not isinstance(start, (int, float)) or start < 0:
                fail("tracking_policy.motion.start_frame must be >= 0; got %r" % (start,))
            fpt = tmotion.get("frames_per_tick", 1)
            if not isinstance(fpt, (int, float)) or fpt <= 0:
                fail("tracking_policy.motion.frames_per_tick must be > 0; got %r" % (fpt,))
            print("  tracking: adapter=%s start_frame=%s frames_per_tick=%s" %
                  (tracking.get("adapter"), start, fpt))
    return ok


def main():
    if len(sys.argv) != 2:
        print("usage: validate-config.py <config.yaml>", file=sys.stderr)
        return 2
    path = sys.argv[1]
    smoke = os.environ.get("VERIFY_SMOKE") == "1"

    with open(path) as f:
        try:
            cfg = yaml.safe_load(f)
        except yaml.YAMLError as e:
            fail("YAML parse error: %s" % e)
            return 1

    ok = True
    if not isinstance(cfg, dict):
        fail("config root is not a mapping")
        return 1

    text = open(path).read()

    # Fail closed on simulator-only absolute paths unless smoke mode.
    if "/work/x2_docker" in text:
        if smoke:
            print("WARN: config contains /work/x2_docker paths; allowed because VERIFY_SMOKE=1 (smoke artifact only)")
        else:
            fail("config contains simulator-only path /work/x2_docker; refusing (use --smoke to validate a smoke artifact)")
            return 1

    rl = cfg.get("rl_config")
    if rl is None and isinstance(cfg.get("policy"), dict) and isinstance(cfg.get("command"), dict):
        # Hardware release schema (config/hardware/*.yaml).
        print("config: %s (hardware schema)" % path)
        ok = validate_hardware(cfg, path, text)
        print("validate-config: %s" % ("PASS" if ok else "FAIL"))
        return 0 if ok else 1

    if not isinstance(rl, dict):
        fail("unknown config schema: neither 'rl_config' nor a hardware 'policy'+'command' pair")
        return 1

    policy = rl.get("policy")
    if not isinstance(policy, dict):
        fail("missing rl_config.policy")
        ok = False
    else:
        if policy.get("type") != "onnx":
            fail("policy.type is %r, expected 'onnx'" % (policy.get("type"),))
            ok = False
        if not policy.get("path"):
            fail("policy.path is empty")
            ok = False

    seq = rl.get("seq")
    if not isinstance(seq, list):
        fail("rl_config.seq missing/not a list")
        ok = False
    else:
        seen = set()
        for n in seq:
            if n in seen:
                fail("duplicate joint in seq: %s" % n)
                ok = False
            seen.add(n)

    kps = rl.get("kps")
    kds = rl.get("kds")
    if not isinstance(kps, list) or not isinstance(kds, list) or len(kps) != len(seq) or len(kds) != len(seq):
        fail("kps/kds length mismatch vs seq")
        ok = False

    num_obs = rl.get("num_obs")
    if not isinstance(num_obs, int) or num_obs <= 0:
        fail("num_obs missing/invalid")
        ok = False

    actor_seq = rl.get("actor_obs_seq")
    if not isinstance(actor_seq, list):
        fail("actor_obs_seq missing/not a list")
        ok = False

    dt = rl.get("dt")
    if isinstance(dt, (int, float)) and dt > 0:
        pass
    else:
        fail("rl_config.dt missing/invalid")
        ok = False

    print("config: %s" % path)
    print("  policy.type=%s" % policy.get("type") if isinstance(policy, dict) else "  policy missing")
    print("  joints=%d kps=%d kds=%d num_obs=%s actor_terms=%d" %
          (len(seq), len(kps), len(kds), num_obs, len(actor_seq) if actor_seq else 0))
    if ok:
        print("validate-config: PASS")
        return 0
    print("validate-config: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
