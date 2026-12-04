#!/usr/bin/env bash
# build.sh — cross-build the controller as aarch64 inside the arm64 builder image.
#
# Usage:
#   ./build.sh               incremental build into .cross-aarch64/workspace
#   ./build.sh --clean       wipe the generated workspace first
#
# The container runs with --network none: the build cannot fetch anything, proving
# that no undeclared network dependency exists. Sources are mounted read-only and
# copied into the generated workspace by container/build-workspace.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/versions.env"

REPO_DIR="${X2_REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
# The controller's D5 snapshot reader includes the simulator shim header by name, and
# CMakeLists resolves it as ${CMAKE_CURRENT_SOURCE_DIR}/../../shim/include.  The generated
# workspace places the controller at /workspace/src/x2_rl_deploy_controller, so the header
# must appear at /workspace/shim/include.  Header-only: it adds no runtime dependency.
SHIM_SRC_DIR="${X2_SHIM_DIR:-$REPO_DIR/shim}"
# Vendored ONNX Runtime headers, ORT API version 22.  The robot's GPU runtime is 1.23.0 and
# the image's 1.23.2 headers declare API 23, which makes OrtGetApiBase()->GetApi() return
# nullptr on the robot (segfault at the first call).  See
# third_party/onnxruntime-api22/README.md.  X2_ORT_API22=0 compiles against the image headers.
ORT_HEADERS_DIR="${X2_ORT_HEADERS_DIR:-$REPO_DIR/third_party/onnxruntime-api22}"
ORT_API22="${X2_ORT_API22:-1}"
# The robot's runtime is ONNX Runtime 1.23.0 and ORT exports VERSIONED symbols, so the link
# library must be 1.23.0 as well: linking the 1.23.2 archive records VERS_1.23.2 and the
# binary then refuses to load on the robot.  Fetched once into the ignored cache (see
# third_party/onnxruntime-api22/README.md).
ORT_RUNTIME_DIR="${X2_ORT_RUNTIME_DIR:-$REPO_DIR/cross-aarch64/.cache/ort-1.23.0-aarch64}"
WORK_DIR="${X2_WORK_DIR:-$REPO_DIR/.cross-aarch64/workspace}"
IMAGE="${IMAGE_TAG:-$IMAGE_NAME:latest}"

usage() {
  sed -n '2,8p' "$0" | sed 's/^# //'
  exit 0
}

[ $# -gt 0 ] && case "$1" in
  --clean) rm -rf "$WORK_DIR"; echo "[build] wiped $WORK_DIR"; shift ;;
  --help|-h) usage ;;
esac

docker image inspect "$IMAGE" >/dev/null 2>&1 || {
  echo "[build] image $IMAGE not found — run ./build-image.sh first" >&2
  exit 1
}

mkdir -p "$WORK_DIR"

echo "=== selected sources (read-only mounts) ==="
echo "  controller : $CONTROLLER_SRC_DIR"
echo "  aimdk_msgs : $AIMDK_MSGS_DIR"
echo "  shim       : $SHIM_SRC_DIR (D5 snapshot header)"
echo "  ort headers: $ORT_HEADERS_DIR (X2_ORT_API22=$ORT_API22)"
echo "  ort runtime: $ORT_RUNTIME_DIR"
if [ "$ORT_API22" != "0" ] && [ ! -f "$ORT_RUNTIME_DIR/libonnxruntime.so.1.23.0" ]; then
  echo "[build] WARNING: no 1.23.0 runtime in $ORT_RUNTIME_DIR; will link the image's 1.23.2" >&2
  echo "[build]          library, which records VERS_1.23.2 and will not load on the robot." >&2
fi
[ -d "$CONTROLLER_SRC_DIR" ] || { echo "missing controller source" >&2; exit 1; }
[ -d "$AIMDK_MSGS_DIR" ] || { echo "missing aimdk_msgs source" >&2; exit 1; }
[ -f "$SHIM_SRC_DIR/include/x2_diffusion_snapshot.h" ] || { echo "missing shim snapshot header: $SHIM_SRC_DIR/include/x2_diffusion_snapshot.h" >&2; exit 1; }
if [ "$ORT_API22" != "0" ] && [ ! -f "$ORT_HEADERS_DIR/include/onnxruntime_c_api.h" ]; then
  echo "missing vendored ONNX Runtime headers: $ORT_HEADERS_DIR/include/onnxruntime_c_api.h" >&2
  echo "(they are committed; see third_party/onnxruntime-api22/README.md)" >&2
  exit 1
fi

echo "=== source hashes (host side, pre-build) ==="
find "$CONTROLLER_SRC_DIR" "$AIMDK_MSGS_DIR" "$SHIM_SRC_DIR" "$ORT_HEADERS_DIR" -type f \
  \( -name '*.cc' -o -name '*.h' -o -name '*.msg' -o -name '*.srv' -o -name '*.xml' -o -name 'CMakeLists.txt' \) \
  -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print "pre_build_source_tree=" $1}'

echo "=== docker run (network none) ==="
# Mount the live container scripts read-only over the baked-in copy so script fixes
# do not require an image rebuild.
docker run --rm --network none \
  -v "$WORK_DIR:/workspace" \
  -v "$SCRIPT_DIR/container:/opt/cross/container:ro" \
  -v "$CONTROLLER_SRC_DIR:/sources/controller:ro" \
  -v "$AIMDK_MSGS_DIR:/sources/aimdk_msgs:ro" \
  -v "$SHIM_SRC_DIR:/sources/shim:ro" \
  -v "$ORT_HEADERS_DIR:/sources/ort-api22:ro" \
  -v "$ORT_RUNTIME_DIR:/sources/ort-runtime:ro" \
  --user "$(id -u):$(id -g)" \
  --workdir /workspace \
  -e HOME=/workspace \
  ${X2_BUILD_JOBS:+-e X2_BUILD_JOBS=$X2_BUILD_JOBS} \
  -e X2_ORT_API22="$ORT_API22" \
  "$IMAGE" \
  /opt/cross/container/build-workspace.sh

echo "[build] done — install tree under $WORK_DIR/install"
echo "[build] build facts under $WORK_DIR/build-facts.txt"
