#!/usr/bin/env bash
# Behavioral, independent-parser regression for LoadedPolicyJson (plan section 10, finding B).
#
# It compiles a tiny ROS-free dumper that loads the disposable synthetic tracking fixtures and
# prints the exact LoadedPolicyJson bytes the controller emits for --check-config/evidence. Each
# family's record is then parsed with Python's independent json.load and its truthful diagnostic
# fields (ordered joint/default/action/gain vectors, exported+effective KP/KD, preprocessing
# declarations, available hashes, motion parameters with explicit unknown length/FPS, and the
# frame conventions) are asserted. A policy whose short name contains a double-quote proves the
# JSON string escaping survives an independent parser.
#
# ONNX Runtime location: set X2_ORT_ROOT to override; the default is the local x86 CPU package
# used by the other offline loader checks. No network, ROS, robot, or environment install.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
ort=${X2_ORT_ROOT:-/home/agiuser/projects/deploy/thirdparty/onnxruntime-linux-x64-1.22.0}
fixtures=${1:-}
if [[ -z "$fixtures" ]]; then
  echo "usage: loader_json_contract.sh <fixture-dir>" >&2
  echo "  generate first with tests/generate_policy_loader_fixtures.py <fixture-dir>" >&2
  exit 2
fi
work=$(mktemp -d /tmp/x2-loader-json.XXXXXX)
trap 'rm -rf "$work"' EXIT

cat >"$work/dump.cc" <<'CPP'
#include <cstdio>
#include <memory>
#include <string>
#include "x2_rl_deploy_controller/hardware_config.h"
#include "x2_rl_deploy_controller/policy_catalog.h"
#include "x2_rl_deploy_controller/policy_loader.h"
int main(int argc, char **argv) {
  // argv: <hardware-config> <fixture-dir>
  HardwareConfigLoad config; if (!LoadHardwareConfigBase(argv[1], &config)) { std::fprintf(stderr, "config load failed\n"); return 2; }
  auto env = std::make_shared<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "loader_json_contract");
  const std::string root = argv[2];
  struct Case { const char *name; const char *file; };
  const Case cases[] = {{"gravity161", "gravity161.onnx"}, {"baseline164", "baseline164.onnx"},
                        {"anchor167", "anchor167.onnx"}, {"scaled\" 164", "scaled164.onnx"},
                        {"pelvis164", "pelvis164.onnx"},
                        {"torso_imu164", "torso_imu164.onnx"},
                        {"pelvis_imu164", "pelvis_imu164.onnx"}};
  std::printf("[");
  bool first = true;
  for (const auto &c : cases) {
    ResolvedPolicySpec spec;
    spec.name = c.name; spec.model_path = root + "/" + c.file;
    spec.family = PolicyFamily::TRACKING; spec.mode = ResolvedPolicyMode::NAMED;
    spec.effective_gain_multiplier = 0.8; spec.gain_source = "named sidecar";
    LoadedPolicy loaded; std::string error;
    if (!LoadResolvedPolicy(spec, config.config, env, &loaded, &error)) { std::fprintf(stderr, "load %s: %s\n", c.file, error.c_str()); return 1; }
    if (!first) std::printf(","); first = false;
    std::printf("%s", LoadedPolicyJson(loaded).c_str());
  }
  std::printf("]\n");
  return 0;
}
CPP

g++ -std=c++17 -I"$root/include" -I"$ort/include" -I/usr/include/eigen3 \
  "$work/dump.cc" \
  "$root/src/policy_loader.cc" "$root/src/ort_value_guard.cc" "$root/src/json_util.cc" \
  "$root/src/hardware_config.cc" "$root/src/policy_catalog.cc" "$root/src/policy_adapter.cc" \
  "$root/src/observation_plan.cc" "$root/src/velocity_adapter.cc" "$root/src/tracking_adapter.cc" \
  "$root/src/vendor_tracking_adapter.cc" "$root/src/native_profile.cc" \
  "$root/src/anchor_contract.cc" "$root/src/x2_kinematics.cc" \
  -L"$ort/lib" -lonnxruntime -Wl,-rpath,"$ort/lib" -lyaml-cpp -o "$work/dump"

"$work/dump" "$root/config/hardware/x2_sim_harness.yaml" "$fixtures" >"$work/records.json"
python3 - "$work/records.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    records = json.load(f)
assert isinstance(records, list) and len(records) == 7, records
by_name = {r["name"]: r for r in records}
# String escaping survives an independent parser: the emitted name held a double-quote.
assert 'scaled" 164' in by_name, list(by_name)
expected_width = {"gravity161": 161, "baseline164": 164, "anchor167": 167, 'scaled" 164': 164,
                  "pelvis164": 164, "torso_imu164": 164, "pelvis_imu164": 164}
for name, r in by_name.items():
    assert r["family"] == "tracking", r
    assert r["obs_width"] == expected_width[name], (name, r["obs_width"])
    # Ordered vectors, correct length (31 joints).
    for key in ("joint_order", "default_joint_pos", "action_scale", "exported_kp", "exported_kd",
                "effective_kp", "effective_kd"):
        assert len(r[key]) == 31, (name, key, len(r[key]))
    # Effective gains are exported gains scaled once by the resolved 0.8 multiplier.
    assert abs(r["gain_multiplier"] - 0.8) < 1e-9, r["gain_multiplier"]
    for kp_e, kp in zip(r["effective_kp"], r["exported_kp"]):
        assert abs(kp_e - kp * 0.8) < 1e-6, (name, kp_e, kp)
    for kd_e, kd in zip(r["effective_kd"], r["exported_kd"]):
        assert abs(kd_e - kd * 0.8) < 1e-6, (name, kd_e, kd)
    # Preprocessing declarations.
    pp = r["preprocessing"]
    assert pp["history_length"] == 0 and pp["flatten_history"] is True, pp
    assert pp["embedded_normalization"] is True and pp["deploy_side_noise_or_dr"] is False, pp
    # Available hashes; main config hash is honestly unknown (not fabricated).
    h = r["hashes"]
    assert len(h["model_sha256"]) == 64, h
    assert h["main_config_sha256"] == "unknown", h
    # Motion length/FPS remain explicitly unknown.
    m = r["motion"]
    assert m["length_frames"] == "unknown" and m["fps"] == "unknown", m
    # Frame conventions distinguish pelvis gravity/gyro from the torso anchor.
    fc = r["frame_conventions"]
    assert fc["base_ang_vel_frame"] == "pelvis", fc
    # The physical IMU behind base_ang_vel is reported per policy and comes only from the
    # export's declared sensor provenance: a legacy export means the pelvis IMU, and the
    # torso-IMU fixture must NOT be reported as pelvis (and must not claim the FK source).
    assert fc["base_ang_vel"]["source"] in ("pelvis_imu", "torso_imu"), (name, fc)
    if name == "torso_imu164":
        assert fc["base_ang_vel"]["source"] == "torso_imu", (name, fc)
        assert fc["anchor_orientation"]["source"] == "torso_imu", (name, fc)
        assert fc["anchor_orientation"]["name"] == "torso_link", (name, fc)
    elif name == "pelvis_imu164":
        assert fc["base_ang_vel"]["source"] == "pelvis_imu", (name, fc)
        assert fc["anchor_orientation"]["source"] == "pelvis_imu_plus_waist_fk", (name, fc)
    else:
        # Every pre-existing fixture declares no provenance and must be unchanged.
        assert fc["base_ang_vel"]["source"] == "pelvis_imu", (name, fc)
    if r["obs_width"] in (161, 167):
        assert fc["projected_gravity_frame"] == "pelvis", (name, fc)
    if r["obs_width"] in (164, 167):
        anchor = fc["anchor_orientation"]
        assert isinstance(anchor, dict), (name, fc)
        # pelvis_imu164 is a TORSO anchor read from the pelvis IMU (the FK path);
        # torso_imu164 is the same anchor read from the measured torso IMU.
        assert anchor["name"] == ("pelvis" if name == "pelvis164" else "torso_link"), (name, fc)
        expected_source = {
            "pelvis164": "pelvis_imu",
            "torso_imu164": "torso_imu",
        }.get(name, "pelvis_imu_plus_waist_fk")
        assert anchor["source"] == expected_source, (name, fc)
        assert anchor["reference_index"] >= 0, fc
        assert fc["anchor_ori_b_order"] == "[m00,m01,m10,m11,m20,m21]", fc
print("loader json contract: all passed")
PY
