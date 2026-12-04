#!/usr/bin/env bash
# stage.sh — INERT staging of a verified release bundle onto PC2.
#
# This script is intentionally inert by default. It prints the exact commands it
# would run and exits 0 without contacting the robot unless --dry-run=false and
# --execute are both given. Even then it only transfers + verifies checksums +
# extracts into a versioned directory; it never launches a process, calls a ROS
# service, changes system state, or touches /home/agi/aimdk* / /agibot/software.
#
# The robot host address and credentials are never stored in this repository. Use
# an SSH key or agent; `ssh` will prompt.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/versions.env"

REPO_DIR="${X2_REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
DIST_DIR="${X2_DIST_DIR:-$REPO_DIR/dist-aarch64}"
HOST=""
RELEASE_ID=""
EXECUTE=0
DRY=1

usage() {
  sed -n '2,16p' "$0" | sed 's/^# //'
  exit 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --host) HOST="${2:?}"; shift 2 ;;
    --release) RELEASE_ID="${2:?}"; shift 2 ;;
    --execute) EXECUTE=1; shift ;;
    --dry-run=false) DRY=0; shift ;;
    --help|-h) usage ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

if [ -z "$HOST" ] || [ -z "$RELEASE_ID" ]; then
  echo "usage: stage.sh --host <user@host> --release <release-id> [--execute]" >&2
  exit 2
fi

# The release DIRECTORY on the robot is always x2-policy-<id> (same shape as the
# local bundle dir), while --release takes the id, with or without the prefix.
RELEASE_ID="x2-policy-${RELEASE_ID#x2-policy-}"

ARCHIVE="$DIST_DIR/${RELEASE_ID}.tar.gz"
[ -f "$ARCHIVE" ] || { echo "[stage] missing $ARCHIVE" >&2; exit 1; }
sha256sum "$ARCHIVE" > "$DIST_DIR/.stage-${RELEASE_ID}.sha256"

# PC2 is shared with other users, so our releases live under ~/xyfff/ on the robot
# (override with X2_ROBOT_RELEASE_DIR).
TARGET="${X2_ROBOT_RELEASE_DIR:-/home/agi/xyfff/x2_policy_deploy/releases}"
PLAN=( 
  "scp '$ARCHIVE' '$HOST':/tmp/${RELEASE_ID}.tar.gz"
  "ssh '$HOST' 'mkdir -p $TARGET/${RELEASE_ID} && tar -xzf /tmp/${RELEASE_ID}.tar.gz -C $TARGET/${RELEASE_ID} --strip-components=1'"
  "ssh '$HOST' 'sha256sum -c $TARGET/${RELEASE_ID}/SHA256SUMS'"
  "ssh '$HOST' 'test ! -e $TARGET/${RELEASE_ID}/bin/launch.sh -o -z \"\$(head -1 $TARGET/${RELEASE_ID}/bin/launch.sh)\"' || true"
)

echo "[stage] target host: $HOST"
echo "[stage] release:     $RELEASE_ID"
echo "[stage] archive:     $ARCHIVE"
echo "[stage] would place: $TARGET/${RELEASE_ID}"
echo
echo "[stage] commands that would run (ssh/rsync, transfer + checksum + extract only):"
for c in "${PLAN[@]}"; do echo "  $c"; done
echo
if [ "$EXECUTE" = "0" ] || [ "$DRY" = "1" ]; then
  echo "[stage] DRY-RUN — nothing transferred, nothing contacted. Re-run with --execute --dry-run=false to actually stage."
  exit 0
fi

# --- execution path (only reached with --execute --dry-run=false) ------------------
echo "[stage] verifying local gates before transfer..."
"$SCRIPT_DIR/verify.sh" --bundle "$DIST_DIR/${RELEASE_ID}" --smoke >/dev/null || {
  echo "[stage] local verification failed; refusing to stage" >&2
  exit 1
}

echo "[stage] transferring..."
scp "$ARCHIVE" "$HOST":/tmp/${RELEASE_ID}.tar.gz
ssh "$HOST" "mkdir -p $TARGET/${RELEASE_ID}"
ssh "$HOST" "tar -xzf /tmp/${RELEASE_ID}.tar.gz -C $TARGET/${RELEASE_ID} --strip-components=1"
ssh "$HOST" "rm -f /tmp/${RELEASE_ID}.tar.gz"
echo "[stage] verifying checksums on target..."
ssh "$HOST" "cd $TARGET/${RELEASE_ID} && sha256sum -c SHA256SUMS"
echo "[stage] staged (inert): $TARGET/${RELEASE_ID}"
echo "[stage] WARNING: bundle is a build/smoke artifact; do NOT activate."
