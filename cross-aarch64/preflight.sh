#!/usr/bin/env bash
# preflight.sh — verify every workstation precondition for the aarch64 cross build.
# Fails fast before any long image build. Non-destructive except for pulling the
# small arm64 ubuntu:22.04 test image if absent (docker pull).
#
# Sources ~/enable_clash_proxy.sh for the test-image pull if present (the daemon
# inherits the shell proxy only through `docker run` network=host; the pull itself
# may need the proxy depending on mirror reachability — we simply attempt it).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROXY_SCRIPT="${X2_PROXY_SCRIPT:-$HOME/enable_clash_proxy.sh}"
source "$SCRIPT_DIR/versions.env"

ok()   { printf '\033[1;32m[preflight]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[preflight] error:\033[0m %s\n' "$*" >&2; exit 1; }

require_docker() {
  command -v docker >/dev/null 2>&1 || die "docker not found on PATH"
  docker info >/dev/null 2>&1 || die "cannot talk to the Docker daemon (socket permission? daemon stopped?)"
}

echo "=== host architecture ==="
case "$(uname -m)" in
  x86_64|amd64) ok "host is amd64 (expected for QEMU user-mode cross build)" ;;
  *) die "host is $(uname -m); the QEMU cross build expects x86_64" ;;
esac

echo "=== QEMU aarch64 binfmt registration ==="
if [ -r /proc/sys/fs/binfmt_misc/qemu-aarch64 ]; then
  if grep -q 'enabled' /proc/sys/fs/binfmt_misc/qemu-aarch64; then
    ok "qemu-aarch64 binfmt registered and enabled"
    head -3 /proc/sys/fs/binfmt_misc/qemu-aarch64
  else
    die "qemu-aarch64 present but disabled; run: sudo update-binfmts --enable qemu-aarch64"
  fi
else
  die "qemu-aarch64 binfmt not registered. Install qemu-user-static + binfmt-support, then: sudo update-binfmts --enable qemu-aarch64"
fi

echo "=== arm64 container smoke test ==="
if [ -f "$PROXY_SCRIPT" ]; then
  # shellcheck disable=SC1090
  source "$PROXY_SCRIPT" >/dev/null 2>&1 || true
fi
out="$(timeout 300 docker run --rm --platform linux/arm64 "$BASE_IMAGE@$BASE_IMAGE_DIGEST" uname -m 2>&1 || true)"
echo "$out" | tail -1
if [ "$(echo "$out" | tail -1)" != "aarch64" ]; then
  die "arm64 container test failed — expected 'aarch64'"
fi
ok "arm64 container executes under QEMU"

echo "=== source inputs ==="
[ -d "$AIMDK_MSGS_DIR" ] || die "aimdk_msgs missing: $AIMDK_MSGS_DIR"
[ -d "$AIMDK_MSGS_DIR/interface/robot" ] || die "aimdk_msgs has no interface/robot: $AIMDK_MSGS_DIR"
if [ -d "$AIMDK_MSGS_DIR/prebuilt_aarch64" ]; then
  ok "aimdk_msgs (vendor snapshot with prebuilt): $AIMDK_MSGS_DIR"
else
  ok "aimdk_msgs (source only): $AIMDK_MSGS_DIR"
fi

[ -d "$CONTROLLER_SRC_DIR" ] || die "controller source missing: $CONTROLLER_SRC_DIR"
ok "controller source: $CONTROLLER_SRC_DIR"

# The controller's D5 snapshot reader includes this simulator shim header by name; the cross
# lane mounts the shim directory read-only and the build fails without it.
SHIM_SRC_DIR="${X2_SHIM_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)/shim}"
[ -f "$SHIM_SRC_DIR/include/x2_diffusion_snapshot.h" ] || die "shim snapshot header missing: $SHIM_SRC_DIR/include/x2_diffusion_snapshot.h"
ok "shim snapshot header: $SHIM_SRC_DIR/include/x2_diffusion_snapshot.h"

[ -f "$POLICY_ONNX" ] || die "policy ONNX missing: $POLICY_ONNX"
ok "policy ONNX: $POLICY_ONNX"

echo "=== pinned downloads ==="
CACHE_DIR="$SCRIPT_DIR/.cache"
mkdir -p "$CACHE_DIR"
if [ -f "$CACHE_DIR/$ONNXRUNTIME_ARCHIVE" ]; then
  got="$(sha256sum "$CACHE_DIR/$ONNXRUNTIME_ARCHIVE" | awk '{print $1}')"
  if [ "$got" = "$ONNXRUNTIME_SHA256" ]; then
    ok "onnxruntime archive cached and checksum OK"
  else
    die "onnxruntime archive checksum mismatch ($got != $ONNXRUNTIME_SHA256); delete $CACHE_DIR/$ONNXRUNTIME_ARCHIVE and rerun"
  fi
else
  echo "onnxruntime archive not cached; downloading via proxy..."
  [ -f "$PROXY_SCRIPT" ] && source "$PROXY_SCRIPT" >/dev/null 2>&1 || true
  curl -fL --retry 3 -o "$CACHE_DIR/$ONNXRUNTIME_ARCHIVE" "$ONNXRUNTIME_URL"
  got="$(sha256sum "$CACHE_DIR/$ONNXRUNTIME_ARCHIVE" | awk '{print $1}')"
  [ "$got" = "$ONNXRUNTIME_SHA256" ] || die "downloaded onnxruntime checksum mismatch ($got)"
  ok "onnxruntime archive downloaded and verified"
fi

echo "=== git state (informational) ==="
REPO_DIR="${X2_REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
if git -C "$REPO_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  ok "repo $REPO_DIR commit $(git -C "$REPO_DIR" rev-parse --short HEAD) (clean=$([ -z "$(git -C "$REPO_DIR" status --porcelain)" ] && echo yes || echo NO))"
else
  echo "not a git worktree: $REPO_DIR"
fi

echo
echo "[preflight] PASS — ready to build the image (./build-image.sh)"
