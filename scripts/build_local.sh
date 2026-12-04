#!/usr/bin/env bash
# Build every package in this repository inside an existing ROS 2 environment.
#
# Usage (inside a ROS 2 Humble container or shell):
#   source /opt/ros/humble/setup.bash
#   export ONNXRUNTIME_ROOT=/opt/onnxruntime-linux-x64-1.23.2   # if not under /opt
#   ./scripts/build_local.sh [--test]
#
# Layout: the workspace is outside the source tree by default, so a build never
# writes into the repository.
#
#   X2_BUILD_WS       workspace directory      (default: <repo>/.build-ws)
#   X2_BUILD_TESTING  ON to build the ctests   (default: OFF)
#   X2_BUILD_JOBS     colcon parallel workers  (default: nproc)
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ws="${X2_BUILD_WS:-$repo/.build-ws}"
testing="${X2_BUILD_TESTING:-OFF}"
jobs="${X2_BUILD_JOBS:-$(nproc)}"

for arg in "$@"; do
  case "$arg" in
    --test) testing=ON ;;
    --no-test) testing=OFF ;;
    -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "build_local.sh: unknown argument '$arg'" >&2; exit 2 ;;
  esac
done

if [ -z "${AMENT_PREFIX_PATH:-}" ]; then
  echo "build_local.sh: source /opt/ros/humble/setup.bash first" >&2
  exit 2
fi

if [ -z "${ONNXRUNTIME_ROOT:-}" ] && [ -z "${onnxruntime_DIR:-}" ] &&
   ! ls /opt/onnxruntime-* >/dev/null 2>&1; then
  echo "build_local.sh: ONNX Runtime not found." >&2
  echo "  set ONNXRUNTIME_ROOT to an ONNX Runtime install prefix" >&2
  exit 2
fi

mkdir -p "$ws"
echo "== repository : $repo"
echo "== workspace  : $ws"
echo "== testing    : $testing"
echo "== jobs       : $jobs"
[ -z "${ONNXRUNTIME_ROOT:-}" ] || echo "== ort root   : $ONNXRUNTIME_ROOT"

colcon --log-base "$ws/log" build \
  --base-paths "$repo" \
  --build-base "$ws/build" \
  --install-base "$ws/install" \
  --executor parallel \
  --parallel-workers "$jobs" \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING="$testing" \
  --event-handlers console_cohesion+

if [ "$testing" = ON ]; then
  echo "== ctest"
  ctest --test-dir "$ws/build/x2_rl_deploy_controller" --output-on-failure
fi

echo "== done"
