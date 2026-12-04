#!/usr/bin/env bash
# verify-elf.sh — runs INSIDE the arm64 builder container.
# Gate C (ELF architecture) and Gate D (dependency closure) over an install prefix
# plus an optional set of bundled third-party .so directories.
#
# Usage: verify-elf.sh <install-prefix> [third_party_lib_dir ...]
set -euo pipefail

set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
set -u

INSTALL="${1:?usage: verify-elf.sh <install-prefix> [libdirs...]}"
shift

if [ ! -d "$INSTALL" ]; then echo "FATAL: install prefix missing: $INSTALL" >&2; exit 1; fi

echo "=== Gate C: ELF architecture ==="
CONTROLLER_BIN="$(find "$INSTALL/lib" -type f -name x2_rl_deploy_controller | head -1)"
if [ -z "$CONTROLLER_BIN" ]; then
  echo "FATAL: x2_rl_deploy_controller not found under $INSTALL/lib" >&2
  exit 1
fi
echo "controller: $CONTROLLER_BIN"
file "$CONTROLLER_BIN"
readelf -h "$CONTROLLER_BIN" | grep -E 'Class:|Machine:'
file "$CONTROLLER_BIN" | grep -q 'ARM aarch64' || { echo "FATAL: controller is not AArch64" >&2; exit 1; }

echo "--- bundled ELF files ---"
BUNDLED_ELFS=""
if [ -n "${1:-}" ]; then
  for dir in "$@"; do
    [ -d "$dir" ] || { echo "WARN: missing third-party lib dir $dir" >&2; continue; }
    while IFS= read -r -d '' f; do
      case "$(file -b "$f")" in
        *ELF*) echo "$f"; file -b "$f" | head -1; BUNDLED_ELFS="$BUNDLED_ELFS $f" ;;
      esac
    done < <(find "$dir" -type f \( -name '*.so' -o -name '*.so.*' \) -print0)
  done
fi

echo "=== Gate D: dependency closure (ldd) ==="
# Environment: ROS Humble + bundled onnxruntime + bundled third-party libs, exactly
# the way the release launcher will set it up. Must show no 'not found'.
export LD_LIBRARY_PATH="/opt/onnxruntime-1.23.2/lib:${LD_LIBRARY_PATH:-}"
# The merge-install prefix: its lib/ carries aimdk_msgs typesupport, exactly what
# install/setup.bash in the release exposes via its library_path environment hook.
if [ -d "$INSTALL/lib" ]; then
  export LD_LIBRARY_PATH="$INSTALL/lib:${LD_LIBRARY_PATH}"
fi
for dir in "$@"; do
  [ -d "$dir" ] && export LD_LIBRARY_PATH="$dir:${LD_LIBRARY_PATH}"
done

ldd "$CONTROLLER_BIN" > /workspace/ldd.txt || true
cat /workspace/ldd.txt
echo "--- unresolved check ---"
if grep -E 'not found' /workspace/ldd.txt; then
  echo "FATAL: unresolved dependencies above" >&2
  exit 1
fi

echo "--- forbidden runtime deps check ---"
if grep -E 'mujoco|X11|libGL|nvcuda|cudart|bandhook' /workspace/ldd.txt; then
  echo "FATAL: controller resolved a simulator/GPU/shim dependency" >&2
  exit 1
fi

echo "=== Gate E: symbol-version audit (max required GLIBC/GLIBCXX) ==="
readelf --version-info "$CONTROLLER_BIN" 2>/dev/null | grep -oE 'GLIBC_[0-9.]+' | sort -V | tail -3 | sed 's/^/max GLIBC: /'
readelf --version-info "$CONTROLLER_BIN" 2>/dev/null | grep -oE 'GLIBCXX_[0-9.]+' | sort -V | tail -3 | sed 's/^/max GLIBCXX: /'

echo "=== verify-elf.sh PASS ==="
