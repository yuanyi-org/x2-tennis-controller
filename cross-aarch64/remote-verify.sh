#!/usr/bin/env bash
# remote-verify.sh — READ-ONLY verification of a staged bundle on PC2.
#
# Confirms target architecture/OS, bundle checksums, ELF type, ldd closure, and
# that the bundle was not activated. It does NOT start any process, call any ROS
# service, publish any topic, or enter any developer mode. It runs only harmless
# inspection commands over ssh.
#
# The robot host address/credentials are never stored here; use ssh keys/agent.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${X2_ROBOT_HOST:-}"
RELEASE_ID="${X2_ROBOT_RELEASE:-}"
# PC2 is shared with other users, so our releases live under ~/xyfff/ on the robot
# (override with X2_ROBOT_RELEASE_DIR).
TARGET="${X2_ROBOT_RELEASE_DIR:-/home/agi/xyfff/x2_policy_deploy/releases}"

usage() {
  sed -n '2,12p' "$0" | sed 's/^# //'
  exit 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --host) HOST="${2:?}"; shift 2 ;;
    --release) RELEASE_ID="${2:?}"; shift 2 ;;
    --help|-h) usage ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

if [ -z "$HOST" ] || [ -z "$RELEASE_ID" ]; then
  echo "usage: remote-verify.sh --host <user@host> --release <release-id>" >&2
  exit 2
fi

echo "[remote-verify] read-only checks on $HOST for $RELEASE_ID"

# The release directory is always x2-policy-<id>; accept the id with or without the prefix.
RELEASE_ID="x2-policy-${RELEASE_ID#x2-policy-}"
ssh "$HOST" "set -e
echo '--- target identity ---'
uname -m
. /etc/os-release && echo \$PRETTY_NAME
echo '--- bundle present + checksums ---'
cd $TARGET/${RELEASE_ID}
ls -la
sha256sum -c SHA256SUMS
echo '--- ELF type (controller) ---'
BIN=\$(find install -type f -name x2_rl_deploy_controller | head -1)
file \"\$BIN\"
echo '--- dependency closure ---'
source bin/env.sh >/dev/null 2>&1 || true
ldd \"\$BIN\" | grep -E 'not found' && { echo 'UNRESOLVED'; exit 1; } || echo 'no unresolved dependencies'
echo '--- not activated ---'
pgrep -af x2_rl_deploy_controller || echo 'no controller process running'
echo '--- read-only checks complete ---'
"
