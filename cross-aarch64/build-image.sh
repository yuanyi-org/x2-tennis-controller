#!/usr/bin/env bash
# build-image.sh — build the arm64 builder image (x2-cross-aarch64:latest).
#
# Network: sources the user's clash proxy script and forwards proxy vars into the
# build. The proxy listens on 127.0.0.1, so --network=host is required for the
# build container to reach it. The Docker daemon's own image pulls are separate;
# if they are slow, configure the daemon proxy (see x2-dev.sh proxy-setup).
#
# The onnxruntime archive must be cached (preflight.sh ensures it). It is copied
# into cross-aarch64/.cache/ so the Dockerfile COPY can see it inside the context.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/versions.env"

PROXY_SCRIPT="${X2_PROXY_SCRIPT:-$HOME/enable_clash_proxy.sh}"
NET_ARGS=()
BUILD_ARGS=(--build-arg "USER_UID=$(id -u)" --build-arg "USER_GID=$(id -g)")

if [ -f "$PROXY_SCRIPT" ]; then
  # shellcheck disable=SC1090
  source "$PROXY_SCRIPT" >/dev/null 2>&1 || true
fi
if [ -n "${HTTP_PROXY:-}" ] || [ -n "${HTTPS_PROXY:-}" ]; then
  # The clash proxy returns 502 for some ubuntu-ports requests; the TUNA apt mirrors
  # are reachable directly from this host, so exclude them from the proxy while
  # letting everything else (GitHub release assets, PyPI, ROS keys) use it.
  NO_PROXY_EXTRA="${NO_PROXY:-localhost,127.0.0.1,::1},mirrors.tuna.tsinghua.edu.cn,.tsinghua.edu.cn"
  BUILD_ARGS+=(
    --build-arg "HTTP_PROXY=${HTTP_PROXY:-}"
    --build-arg "HTTPS_PROXY=${HTTPS_PROXY:-}"
    --build-arg "http_proxy=${http_proxy:-}"
    --build-arg "https_proxy=${https_proxy:-}"
    --build-arg "NO_PROXY=$NO_PROXY_EXTRA"
    --build-arg "no_proxy=$NO_PROXY_EXTRA"
  )
  case "${HTTP_PROXY:-}" in
    *127.0.0.1*|*localhost*)
      NET_ARGS=(--network=host)
      echo "[build-image] loopback proxy ${HTTP_PROXY:-} -> --network=host"
      ;;
    *) echo "[build-image] proxy ${HTTP_PROXY:-} forwarded as build args" ;;
  esac
else
  echo "[build-image] no proxy env; building without explicit proxy (mirrors must be reachable)"
fi

echo "=== ensure onnxruntime archive cached (preflight will download if needed) ==="
"$SCRIPT_DIR/preflight.sh" >/dev/null || {
  echo "[build-image] preflight failed" >&2
  exit 1
}

mkdir -p "$SCRIPT_DIR/.cache"
# ONNXRUNTIME_ARCHIVE == onnxruntime-linux-aarch64-1.23.2.tgz == the Dockerfile
# COPY source name, so no copy is needed; just verify the cache is present.
[ -f "$SCRIPT_DIR/.cache/$ONNXRUNTIME_ARCHIVE" ] || { echo "[build-image] missing cached archive — run preflight.sh" >&2; exit 1; }

echo "=== build $IMAGE_TAG ==="
# The FROM digest already pins the arm64 variant, so no --platform flag is needed
# (and the legacy builder handles the pinned digest correctly under QEMU).
docker build \
  "${NET_ARGS[@]}" \
  "${BUILD_ARGS[@]}" \
  --build-arg "ONNXRUNTIME_SHA256=$ONNXRUNTIME_SHA256" \
  -t "$IMAGE_TAG" \
  -f "$SCRIPT_DIR/Dockerfile" \
  "$SCRIPT_DIR"

echo "[build-image] done: $IMAGE_TAG"
