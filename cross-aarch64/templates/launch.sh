#!/usr/bin/env bash
# launch.sh — placeholder launcher for a bundled aarch64 controller release.
#
# HARDWARE-SAFETY WARNING: this bundle is a build/smoke artifact. The hardware-safe
# controller changes (observe-only mode, IMU pose fallback, watchdogs, damping
# shutdown, Develop_MC handoff, hardware YAML, bundle-relative resource resolution)
# are a later phase described in REAL_ROBOT_DEPLOYMENT.md. Do NOT use this launcher
# to command the real robot.
set -euo pipefail
echo "launch.sh: intentionally inert — this is a build/smoke bundle, not a hardware-ready release." >&2
exit 1
