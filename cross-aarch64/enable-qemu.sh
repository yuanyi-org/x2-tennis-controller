#!/usr/bin/env bash
# enable-qemu.sh — verify / assist QEMU aarch64 binfmt registration on the workstation.
#
# This script is intentionally non-destructive: it checks registration and prints the
# exact sudo commands to run manually. It does NOT run sudo itself (the user owns host
# package installs).
set -euo pipefail

echo "=== qemu-aarch64 binfmt registration check ==="
if [ -r /proc/sys/fs/binfmt_misc/qemu-aarch64 ] && grep -q enabled /proc/sys/fs/binfmt_misc/qemu-aarch64; then
  echo "OK: qemu-aarch64 is registered and enabled:"
  head -3 /proc/sys/fs/binfmt_misc/qemu-aarch64
  exit 0
fi

echo "NOT registered. Run these on the workstation (one-time, needs sudo):"
cat <<'EOF'

  sudo apt update
  sudo apt install -y qemu-user-static binfmt-support
  sudo systemctl restart binfmt-support
  sudo update-binfmts --enable qemu-aarch64

Verify afterwards:

  cat /proc/sys/fs/binfmt_misc/qemu-aarch64     # must say 'enabled'
  docker run --rm --platform linux/arm64 ubuntu:22.04 uname -m   # must print aarch64

Fallback (Docker privileged binfmt installer) if the distro package does not register it:

  docker run --privileged --rm tonistiigi/binfmt --install arm64

EOF
exit 1
