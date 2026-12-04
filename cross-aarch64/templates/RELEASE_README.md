# X2 Policy — aarch64 release bundle

## Status: BUILD / SMOKE ARTIFACT — NOT HARDWARE-READY

This bundle proves the cross-build pipeline: the controller is a native aarch64
binary built on the workstation against Ubuntu 22.04 / ROS 2 Humble, linked against
ONNX Runtime 1.23.2 (aarch64), and verified offline (ELF architecture, dependency
closure, C++ ONNX smoke test).

It must NOT be used to command the real robot. The hardware-safe runtime phase
(observe-only mode, IMU pose fallback, sensor/inference watchdogs, damping
shutdown, Develop_MC handoff, hardware YAML, bundle-relative resource resolution)
is not implemented yet. See REAL_ROBOT_DEPLOYMENT.md in the repository.

## Contents

- `install/` — colcon merge-install prefix (aimdk_msgs + x2_rl_deploy_controller)
- `models/` — the policy ONNX used for the smoke test
- `config/` — a *smoke* config for offline validation only (may reference simulator
  paths; never used for hardware)
- `third_party/onnxruntime/` — ONNX Runtime aarch64 lib + licenses
- `bin/env.sh` — set the bundle's runtime environment
- `bin/launch.sh` — inert placeholder launcher (refuses to run)
- `manifest.json` — provenance for this exact bundle
- `SHA256SUMS` — checksums of every shipped file

## Verifying this bundle

```bash
sha256sum -c SHA256SUMS
source bin/env.sh
```

## On-PC2 use

Copy the archive to PC2 user storage (`/home/agi/xyfff/x2_policy_deploy/releases/...`;
PC2 is shared, so releases stay under `~/xyfff/`),
extract, and re-verify. Do not activate anything.
