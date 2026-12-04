#!/usr/bin/env bash
# deploy_controller.sh — copy a built aarch64 release bundle to PC2 and extract it.
#
# The bundle is the tar.gz produced by ./build_controller.sh robot (or
# cross-aarch64/package.sh --hardware). It is scp'd to the robot, extracted under
# the release root (~/xyfff/x2_policy_deploy/releases, i.e. under ~/xyfff — PC2 is
# shared, so nothing of ours goes outside ~/xyfff) and checked against its
# SHA256SUMS there. Nothing is started: activation stays operator-driven.
#
# Usage:
#   ./deploy_controller.sh [HOST] [options]
#
#   HOST                robot address, default 172.21.204.236 (PC2 over Wi-Fi)
#                       (or set X2_ROBOT_HOST)
#
# Options:
#   --release REF       what to deploy: a release id / bundle dir / .tar.gz path
#                       (default: the newest bundle in dist-aarch64)
#   --user NAME         remote user (default agi, or X2_ROBOT_USER)
#   --target DIR        remote release root
#                       (default /home/agi/xyfff/x2_policy_deploy/releases)
#   --password PW       SSH password (or X2_ROBOT_PASSWORD). Uses sshpass for each
#                       ssh/scp call separately: sshpass only feeds the first
#                       prompt of its own process group, so a single wrapper
#                       around a multi-ssh script hangs.
#   --smoke             also run bin/launch.sh --check-config on the robot
#                       (config + ONNX load, no DDS, no motion)
#   --no-verify         skip sha256sum -c after extraction
#   -h, --help          this message
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$SCRIPT_DIR"
DIST_DIR="${X2_DIST_DIR:-$REPO_DIR/dist-aarch64}"

HOST="${X2_ROBOT_HOST:-172.21.204.236}"
REMOTE_USER="${X2_ROBOT_USER:-agi}"
TARGET="${X2_ROBOT_RELEASE_DIR:-}"
TARGET_SET=0
[ -n "$TARGET" ] && TARGET_SET=1
PASSWORD="${X2_ROBOT_PASSWORD:-}"
RELEASE_REF=""
DO_VERIFY=1
DO_SMOKE=0

usage() { sed -n '2,/^set -euo pipefail$/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "error: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --release)  RELEASE_REF="${2:?--release needs a reference}"; shift 2 ;;
    --user)     REMOTE_USER="${2:?--user needs a name}"; shift 2 ;;
    --target)   TARGET="${2:?--target needs a directory}"; TARGET_SET=1; shift 2 ;;
    --password) PASSWORD="${2:?--password needs a value}"; shift 2 ;;
    --smoke)    DO_SMOKE=1; shift ;;
    --no-verify) DO_VERIFY=0; shift ;;
    -h|--help)  usage; exit 0 ;;
    --*)        die "unknown option '$1' (try: $0 --help)" ;;
    *)          HOST="$1"; shift ;;
  esac
done

SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=10)
if [ -n "$PASSWORD" ]; then
  command -v sshpass >/dev/null || die "--password needs sshpass installed on this host"
  rsh()  { sshpass -p "$PASSWORD" ssh "${SSH_OPTS[@]}" "$REMOTE_USER@$HOST" "$@"; }
  rcp()  { sshpass -p "$PASSWORD" scp "${SSH_OPTS[@]}" "$@"; }
else
  rsh()  { ssh "${SSH_OPTS[@]}" "$REMOTE_USER@$HOST" "$@"; }
  rcp()  { scp "${SSH_OPTS[@]}" "$@"; }
fi

# Release root on the robot: under our own ~/xyfff (PC2 is shared), i.e.
# ~/xyfff/x2_policy_deploy/releases for the default user agi.
[ "$TARGET_SET" = 1 ] || TARGET="/home/$REMOTE_USER/xyfff/x2_policy_deploy/releases"

# ------------------------------------------------------------- find the bundle --
resolve_artifact() {
  local ref="$1" candidate
  if [ -z "$ref" ]; then
    candidate="$(ls -1t "$DIST_DIR"/x2-policy-*.tar.gz 2>/dev/null | head -1 || true)"
    [ -n "$candidate" ] || die "no bundle in $DIST_DIR — run ./build_controller.sh robot first"
    printf '%s\n' "$candidate"
    return
  fi
  for candidate in "$ref" "$DIST_DIR/$ref.tar.gz" "$DIST_DIR/$ref" "$DIST_DIR/x2-policy-$ref.tar.gz" \
                   "$DIST_DIR/x2-policy-$ref"; do
    [ -e "$candidate" ] && { printf '%s\n' "$candidate"; return; }
  done
  die "cannot find release '$ref' (looked for it as a path and under $DIST_DIR)"
}

ARTIFACT="$(resolve_artifact "$RELEASE_REF")"

# Normalize to: bundle directory + tarball, both named x2-policy-<id>.
if [ -d "$ARTIFACT" ]; then
  BUNDLE_DIR="${ARTIFACT%/}"
  ARCHIVE="$BUNDLE_DIR.tar.gz"
else
  ARCHIVE="$ARTIFACT"
  BUNDLE_DIR="${ARTIFACT%.tar.gz}"
fi
RELEASE_NAME="$(basename "$BUNDLE_DIR")"
case "$RELEASE_NAME" in
  x2-policy-*) ;;
  *) RELEASE_NAME="x2-policy-$RELEASE_NAME"; BUNDLE_DIR="$(dirname "$BUNDLE_DIR")/$RELEASE_NAME";;
esac

# "Just make a tar ball": create it when only the extracted bundle is present.
if [ ! -f "$ARCHIVE" ]; then
  [ -d "$BUNDLE_DIR" ] || die "neither $ARCHIVE nor $BUNDLE_DIR exists"
  echo "[deploy] creating $ARCHIVE"
  ( cd "$(dirname "$BUNDLE_DIR")" && tar -czf "$RELEASE_NAME.tar.gz" "$RELEASE_NAME" )
  ARCHIVE="$(dirname "$BUNDLE_DIR")/$RELEASE_NAME.tar.gz"
fi
[ -f "$ARCHIVE" ] || die "missing archive $ARCHIVE"

REMOTE_ARCHIVE="/tmp/$RELEASE_NAME.tar.gz"

echo "[deploy] host:    $REMOTE_USER@$HOST"
echo "[deploy] release: $RELEASE_NAME"
echo "[deploy] archive: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
echo "[deploy] target:  $TARGET/$RELEASE_NAME"

# ------------------------------------------------------------------- transfer --
echo "[deploy] checking the robot is reachable"
rsh 'echo "[deploy] connected to $(hostname) ($(uname -m))"'

echo "[deploy] transferring"
rcp "$ARCHIVE" "$REMOTE_USER@$HOST:$REMOTE_ARCHIVE"

echo "[deploy] extracting"
rsh "mkdir -p '$TARGET/$RELEASE_NAME' && tar -xzf '$REMOTE_ARCHIVE' -C '$TARGET/$RELEASE_NAME' --strip-components=1 && rm -f '$REMOTE_ARCHIVE'"

if [ "$DO_VERIFY" = 1 ]; then
  echo "[deploy] verifying checksums on the robot"
  rsh "cd '$TARGET/$RELEASE_NAME' && total=\$(wc -l < SHA256SUMS) && ok=\$(sha256sum -c SHA256SUMS | grep -c ': OK$') && echo \"[deploy] \$ok/\$total files OK\" && [ \"\$ok\" = \"\$total\" ]"
fi

if [ "$DO_SMOKE" = 1 ]; then
  echo "[deploy] smoke test: launch.sh --check-config (no DDS, no motion)"
  rsh "cd '$TARGET/$RELEASE_NAME' && ./bin/launch.sh --check-config"
fi

echo
echo "[deploy] installed: $TARGET/$RELEASE_NAME"
echo "[deploy] nothing was started. On the robot:"
echo "         cd $TARGET/$RELEASE_NAME && ./bin/launch.sh --observe-only  # sensors + policy"
echo "         cd $TARGET/$RELEASE_NAME && ./bin/launch.sh --hardware      # Develop_MC gate, then commands"
