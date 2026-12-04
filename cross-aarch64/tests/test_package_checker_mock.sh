#!/usr/bin/env bash
# Package failure propagation with mocked Docker/tar. No container is started.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP="$(mktemp -d /tmp/x2-package-mock.XXXXXX)"
trap 'rm -rf "$TMP" /tmp/onnxruntime-license-extract' EXIT
STORE="$TMP/store"
WORK="$TMP/work"
DIST="$TMP/dist"
mkdir -p "$STORE" "$WORK/install" "$DIST" "$TMP/bin"
printf synthetic > "$STORE/gravity.onnx"
cat > "$TMP/bin/docker" <<'EOF'
#!/usr/bin/env bash
echo "docker:$*" >> "$X2_TEST_DOCKER_LOG"
case " $* " in
  *' --tracking-policy gravity '*) exit 9 ;;
esac
exit 0
EOF
cat > "$TMP/bin/tar" <<'EOF'
#!/usr/bin/env bash
# Satisfy package.sh's offline archive extraction shape without reading archives.
for ((i=1; i<=$#; ++i)); do
  if [ "${!i}" = -C ]; then
    j=$((i+1)); mkdir -p "${!j}/lib"
  fi
done
mkdir -p /tmp/onnxruntime-license-extract/onnxruntime-linux-aarch64-1.23.2
: > /tmp/onnxruntime-license-extract/onnxruntime-linux-aarch64-1.23.2/LICENSE
: > /tmp/onnxruntime-license-extract/onnxruntime-linux-aarch64-1.23.2/ThirdPartyNotices.txt
# tar -czf destination: leave a deterministic placeholder archive.
for ((i=1; i<=$#; ++i)); do
  if [ "${!i}" = -czf ]; then j=$((i+1)); : > "${!j}"; fi
done
EOF
chmod +x "$TMP/bin/docker" "$TMP/bin/tar"
# The repository's established cached archive is only inspected; mocked tar never reads it.
[ -f "$ROOT/cross-aarch64/.cache/onnxruntime-linux-aarch64-1.23.2.tgz" ] || {
  echo "expected existing ONNX Runtime cache is unavailable" >&2; exit 1;
}

set +e
PATH="$TMP/bin:$PATH" X2_TEST_DOCKER_LOG="$TMP/docker.log" X2_WORK_DIR="$WORK" X2_DIST_DIR="$DIST" \
  "$ROOT/cross-aarch64/package.sh" --hardware --release-id checker-failure --policy-store "$STORE" \
  --include-policy gravity >"$TMP/package.out" 2>&1
status=$?
set -e
[ "$status" -ne 0 ]
if ! grep -F "named policy 'gravity' failed C++ contract/hardware restriction check" "$TMP/package.out" >/dev/null; then
  cat "$TMP/package.out" >&2
  exit 1
fi
# The selected source reached the finished bundle copy before the checker mock failed.
grep -F -- '--tracking-policy gravity' "$TMP/docker.log" >/dev/null
[ ! -e "$DIST/x2-policy-checker-failure" ]
echo 'package checker propagation mock: all passed'
