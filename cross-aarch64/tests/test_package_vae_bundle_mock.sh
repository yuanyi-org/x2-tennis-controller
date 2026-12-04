#!/usr/bin/env bash
# Version-2 VAE bundle packaging through package.sh with mocked Docker/tar. No container is
# started, nothing is built, and no shared build/install/log directory is touched.
#
# Proves: the whole closure lands in config/rl_model at its contained relative layout, the
# descriptor is the recorded selection artifact, the packaged bundle is preflighted by the
# controller check for that name, SHA256SUMS/VERIFY.txt cover the closure, an ambiguous source
# store is rejected before Docker, and a failed gate leaves no bundle behind.
#
# Usage: test_package_vae_bundle_mock.sh [real-fixture-store]
#   The optional fixture store (the handed-off export bundle directory) is packaged instead of
#   the small synthetic bundle, so the real five-file artifact flows through package.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NAME=vae-tennis_000
TMP="$(mktemp -d /tmp/x2-package-vae-mock.XXXXXX)"
trap 'rm -rf "$TMP" /tmp/onnxruntime-license-extract' EXIT
STORE="$TMP/store"
WORK="$TMP/work"
DIST="$TMP/dist"
mkdir -p "$STORE" "$WORK/install" "$DIST" "$TMP/bin"

if [ "$#" -ge 1 ]; then
  # Package the real handed-off bundle: copy the source store so the duplicate-identity case
  # below cannot modify the handed-off directory.
  cp -a "$(realpath "$1")/." "$STORE/"
else
  python3 - "$STORE" "$NAME" <<'PY'
import hashlib, json, sys
from pathlib import Path
store, name = Path(sys.argv[1]), sys.argv[2]
model_id, contract_id = "6" * 64, "b" * 64
files = {
    "contract.json": json.dumps({"model_id": model_id, "contract_id": contract_id,
                                 "family": "vae_tracking", "version": 2}).encode(),
    "decoder.onnx": b"synthetic-decoder",
    "encoder.onnx": b"synthetic-encoder",
    "motion.json": json.dumps({"frames": 2, "fps": 50}).encode(),
    "parity.json": json.dumps({"fixture": {"model_id": model_id, "contract_id": contract_id,
                                           "dtype": "float32"}}).encode(),
}
(store / name).mkdir(parents=True, exist_ok=True)
for key, payload in files.items():
    (store / name / key).write_bytes(payload)
descriptor = {"version": 2, "format": "mjlab-vae-tracking", "family": "vae_tracking",
              "policy_id": name, "model_id": model_id, "contract_id": contract_id,
              "files": {key: {"path": name + "/" + key,
                              "sha256": hashlib.sha256((store / name / key).read_bytes()).hexdigest()}
                        for key in files}}
(store / (name + ".yaml")).write_text(json.dumps(descriptor, indent=2) + "\n")
PY
fi

cat > "$TMP/bin/docker" <<'EOF'
#!/usr/bin/env bash
echo "docker:$*" >> "$X2_TEST_DOCKER_LOG"
case " $* " in
  *' --tracking-policy vae-tennis_000 '*) [ "${X2_TEST_FAIL_VAE_GATE:-0}" != 1 ] || exit 9 ;;
esac
exit 0
EOF
cat > "$TMP/bin/tar" <<'EOF'
#!/usr/bin/env bash
# Satisfy package.sh's offline archive extraction shapes without reading archives.
for ((i=1; i<=$#; ++i)); do
  if [ "${!i}" = -C ]; then j=$((i+1)); mkdir -p "${!j}/lib"; fi
done
mkdir -p /tmp/onnxruntime-license-extract/onnxruntime-linux-aarch64-1.23.2
: > /tmp/onnxruntime-license-extract/onnxruntime-linux-aarch64-1.23.2/LICENSE
: > /tmp/onnxruntime-license-extract/onnxruntime-linux-aarch64-1.23.2/ThirdPartyNotices.txt
for ((i=1; i<=$#; ++i)); do
  if [ "${!i}" = -czf ]; then j=$((i+1)); : > "${!j}"; fi
done
EOF
chmod +x "$TMP/bin/docker" "$TMP/bin/tar"
[ -f "$ROOT/cross-aarch64/.cache/onnxruntime-linux-aarch64-1.23.2.tgz" ] || {
  echo "expected existing ONNX Runtime cache is unavailable" >&2; exit 1;
}

package() {
  PATH="$TMP/bin:$PATH" X2_TEST_DOCKER_LOG="$TMP/docker.log" X2_WORK_DIR="$WORK" X2_DIST_DIR="$DIST" \
    "$ROOT/cross-aarch64/package.sh" --hardware --out "$DIST" --policy-store "$STORE" \
    --include-policy "$NAME" "$@"
}

# --- a well-formed bundle packages, gates and records its closure -------------------
: > "$TMP/docker.log"
package --release-id vae-ok >"$TMP/package.out" 2>&1 || { cat "$TMP/package.out" >&2; exit 1; }
BUNDLE="$DIST/x2-policy-vae-ok"
[ -d "$BUNDLE" ] || { echo "no bundle produced" >&2; exit 1; }
[ -f "$BUNDLE/config/rl_model/$NAME.yaml" ] || { echo "descriptor not packaged" >&2; exit 1; }
for f in $(python3 -c '
import json, sys
descriptor = json.load(open(sys.argv[1]))
print(" ".join(entry["path"] for entry in descriptor["files"].values()))
' "$BUNDLE/config/rl_model/$NAME.yaml"); do
  [ -f "$BUNDLE/config/rl_model/$f" ] || { echo "closure file missing from the bundle: $f" >&2; exit 1; }
  cmp -s "$STORE/$f" "$BUNDLE/config/rl_model/$f" || { echo "packaged bytes differ from source: $f" >&2; exit 1; }
done
# The bundle must not advertise a component graph as a runnable policy.
[ ! -e "$BUNDLE/config/rl_model/encoder.onnx" ] || { echo "component graph leaked to the store top level" >&2; exit 1; }

# The controller check ran against the finished bundle for this exact name.
grep -F -- "--check-config $BUNDLE/config/hardware/x2_standing.yaml --tracking-policy $NAME --policy-dir $BUNDLE/config/rl_model --json" \
  "$TMP/docker.log" >/dev/null || { cat "$TMP/docker.log" >&2; exit 1; }

# The manifest records the descriptor (not a component graph) with no self-referential sidecar,
# and verify.sh's selection reader must therefore re-check this policy from the bundle.
python3 - "$BUNDLE/manifest.json" "$NAME" "$BUNDLE/config/rl_model/$NAME.yaml" <<'PY'
import hashlib, json, sys
manifest = json.load(open(sys.argv[1]))
entries = [entry for entry in manifest["included_policies"] if entry.get("role") == "named"]
assert [entry["name"] for entry in entries] == [sys.argv[2]], entries
entry = entries[0]
assert entry["path"] == "config/rl_model/" + sys.argv[2] + ".yaml", entry
assert entry["sha256"] == hashlib.sha256(open(sys.argv[3], "rb").read()).hexdigest()
assert "sidecar_path" not in entry and "sidecar_sha256" not in entry, entry
PY
[ "$(python3 "$ROOT/cross-aarch64/container/verify_manifest_policies.py" "$BUNDLE/manifest.json")" = "$NAME" ]

# VERIFY.txt and SHA256SUMS must cover the descriptor and every closure file.
python3 - "$BUNDLE" "$NAME" <<'PY'
import hashlib, sys
from pathlib import Path
bundle, name = Path(sys.argv[1]), sys.argv[2]
verify = dict(line.split("=", 1) for line in (bundle / "VERIFY.txt").read_text().splitlines() if "=" in line)
assert verify["named_policy_%s_artifact" % name] == name + ".yaml", verify
descriptor = bundle / "config" / "rl_model" / (name + ".yaml")
assert verify["named_policy_%s_sha256" % name] == hashlib.sha256(descriptor.read_bytes()).hexdigest()
sums = (bundle / "SHA256SUMS").read_text()
for line in verify:
    if not line.startswith("named_policy_%s_bundle_" % name):
        continue
    key = line[len("named_policy_%s_bundle_" % name):-len("_sha256")]
    packaged = bundle / "config" / "rl_model" / name / key
    assert verify[line] == hashlib.sha256(packaged.read_bytes()).hexdigest(), key
    assert hashlib.sha256(packaged.read_bytes()).hexdigest() in sums, key
assert verify["named_policy_%s_bundle_encoder.onnx_sha256" % name] in sums
PY

# --- the controller check failing for this name must reject the whole release --------
set +e
X2_TEST_FAIL_VAE_GATE=1 package --release-id vae-rejected >"$TMP/rejected.out" 2>&1
status=$?
set -e
[ "$status" -ne 0 ] || { echo "a failed VAE gate did not reject the release" >&2; exit 1; }
grep -F "named policy '$NAME' failed C++ contract/hardware restriction check" "$TMP/rejected.out" >/dev/null \
  || { cat "$TMP/rejected.out" >&2; exit 1; }
[ ! -e "$DIST/x2-policy-vae-rejected" ] || { echo "rejected bundle was left behind" >&2; exit 1; }

# --- an ambiguous source store is refused before any Docker work ---------------------
cp -f "$STORE/$NAME/decoder.onnx" "$STORE/$NAME.onnx"
: > "$TMP/docker.log"
set +e
package --release-id vae-ambiguous >"$TMP/ambiguous.out" 2>&1
status=$?
set -e
[ "$status" -ne 0 ] || { echo "duplicate policy identity was packaged" >&2; exit 1; }
grep -F "duplicate policy identity" "$TMP/ambiguous.out" >/dev/null || { cat "$TMP/ambiguous.out" >&2; exit 1; }
[ ! -s "$TMP/docker.log" ] || { echo "Docker was reached for an ambiguous source store" >&2; cat "$TMP/docker.log" >&2; exit 1; }

echo 'package vae bundle mock: all passed'
