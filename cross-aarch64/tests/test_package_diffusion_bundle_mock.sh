#!/usr/bin/env bash
# D5 diffusion-bundle packaging through package.sh with mocked Docker/tar. No container is
# started, nothing is built, and no shared build/install/log directory is touched.
#
# Proves: the declared closure (descriptor + seven assets + guidance references) lands in
# config/rl_model/<name> at its declared relative layout and byte for byte, the descriptor is
# the recorded selection artifact, the D5 gate runs against the opt-in root-state config with
# --launch-mode hardware while a legacy PPO selection keeps the default config and the unchanged
# invocation, a failing D5 gate rejects the whole release and leaves no bundle, a D5 selection
# without the root-state config is refused before Docker, and SHA256SUMS/VERIFY.txt cover the
# closure.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NAME=d5-synthetic
PPO=ppo-legacy
TMP="$(mktemp -d /tmp/x2-package-d5-mock.XXXXXX)"
trap 'rm -rf "$TMP" /tmp/onnxruntime-license-extract' EXIT
STORE="$TMP/store"
WORK="$TMP/work"
DIST="$TMP/dist"
mkdir -p "$STORE" "$WORK/install" "$DIST" "$TMP/bin"

python3 - "$STORE" "$NAME" "$PPO" <<'PY'
import hashlib, json, sys
from pathlib import Path
store, name, ppo = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
assets = {"denoiser_onnx": ("denoiser.onnx", b"synthetic-denoiser"),
          "encoder_onnx": ("encoder.onnx", b"synthetic-encoder"),
          "decoder_onnx": ("decoder.onnx", b"synthetic-decoder"),
          "stats_json": ("stats.json", b'{"state_mean": []}'),
          "motion_json": ("motion.json", b'{"frames": 2, "fps": 50}'),
          "vae_contract_json": ("vae_contract.json", b'{"model_id": "synthetic"}'),
          "vae_descriptor_json": ("vae_descriptor.json", b'{"version": 2}')}
reference = b'{"member_id": "tennis_001"}'
directory = store / name
directory.mkdir(parents=True)
for file_name, payload in assets.values():
    (directory / file_name).write_bytes(payload)
(directory / "references").mkdir()
(directory / "references" / "serve_l.json").write_bytes(reference)
descriptor = {
    "family": "diffusion_tracking",
    "schema_version": 1,
    "simulation_only": True,
    "assets": {key: {"path": file_name,
                     "sha256": hashlib.sha256((directory / file_name).read_bytes()).hexdigest()}
               for key, (file_name, _payload) in assets.items()},
    "guidance_references": [{"id": "serve_l", "member_id": "tennis_001",
                             "path": "references/serve_l.json",
                             "sha256": hashlib.sha256(reference).hexdigest()}],
}
(directory / "descriptor.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
(store / (ppo + ".onnx")).write_bytes(b"ppo-legacy")
PY

cat > "$TMP/bin/docker" <<'EOF'
#!/usr/bin/env bash
echo "docker:$*" >> "$X2_TEST_DOCKER_LOG"
case " $* " in
  *' --tracking-policy d5-synthetic '*)
    [ "${X2_TEST_FAIL_D5_GATE:-0}" != 1 ] || exit 9 ;;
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
    "$ROOT/cross-aarch64/package.sh" --hardware --out "$DIST" --policy-store "$STORE" "$@"
}

# --- the D5 closure packages, gates against the root-state config and records its closure ----
: > "$TMP/docker.log"
package --release-id d5-ok --include-policy "$NAME" --include-policy "$PPO" >"$TMP/package.out" 2>&1 \
  || { cat "$TMP/package.out" >&2; exit 1; }
BUNDLE="$DIST/x2-policy-d5-ok"
[ -d "$BUNDLE" ] || { echo "no bundle produced" >&2; exit 1; }
[ -f "$BUNDLE/config/rl_model/$NAME/descriptor.json" ] || { echo "D5 descriptor not packaged" >&2; exit 1; }
python3 - "$BUNDLE/config/rl_model/$NAME/descriptor.json" "$BUNDLE/config/rl_model" "$NAME" <<'PY'
import hashlib, json, sys
from pathlib import Path
descriptor_path, dest, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
document = json.loads(descriptor_path.read_text(encoding="utf-8"))
source = descriptor_path.parent
for key, entry in document["assets"].items():
    packaged = dest / name / entry["path"]
    assert packaged.read_bytes() == (source / entry["path"]).read_bytes(), key
    assert hashlib.sha256(packaged.read_bytes()).hexdigest() == entry["sha256"], key
for entry in document["guidance_references"]:
    packaged = dest / name / entry["path"]
    assert packaged.read_bytes() == (source / entry["path"]).read_bytes(), entry["id"]
# Only the declared closure is copied: no stray source file rides along.
copied = sorted(path.relative_to(dest / name).as_posix()
                for path in (dest / name).rglob("*") if path.is_file())
expected = sorted(["descriptor.json"] + [entry["path"] for entry in document["assets"].values()]
                  + [entry["path"] for entry in document["guidance_references"]])
assert copied == expected, copied
PY

# The D5 gate uses the opt-in root-state config with --launch-mode hardware; the legacy PPO
# selection keeps the shipped default config and never gets a launch mode.
grep -F -- "--check-config $BUNDLE/config/hardware/x2_standing_root_state.yaml --tracking-policy $NAME --policy-dir $BUNDLE/config/rl_model --launch-mode hardware --json" \
  "$TMP/docker.log" >/dev/null || { cat "$TMP/docker.log" >&2; exit 1; }
grep -F -- "--check-config $BUNDLE/config/hardware/x2_standing.yaml --tracking-policy $PPO --policy-dir $BUNDLE/config/rl_model --json" \
  "$TMP/docker.log" >/dev/null || { cat "$TMP/docker.log" >&2; exit 1; }
if grep -F -- "--check-config $BUNDLE/config/hardware/x2_standing.yaml --tracking-policy $NAME" "$TMP/docker.log" >/dev/null; then
  echo "the D5 selection was gated against the default config" >&2; exit 1;
fi

# The manifest records the descriptor (not a component graph) with no self-referential sidecar,
# and verify.sh's selection reader must therefore re-check both policies from the bundle.
python3 - "$BUNDLE/manifest.json" "$NAME" "$PPO" "$BUNDLE/config/rl_model/$NAME/descriptor.json" <<'PY'
import hashlib, json, sys
manifest = json.load(open(sys.argv[1], encoding="utf-8"))
name, ppo, descriptor = sys.argv[2], sys.argv[3], sys.argv[4]
entries = {entry["name"]: entry for entry in manifest["included_policies"] if entry.get("role") == "named"}
assert sorted(entries) == sorted([name, ppo]), entries
entry = entries[name]
assert entry["path"] == "config/rl_model/" + name + "/descriptor.json", entry
assert entry["sha256"] == hashlib.sha256(open(descriptor, "rb").read()).hexdigest()
assert "sidecar_path" not in entry and "sidecar_sha256" not in entry, entry
assert entries[ppo]["path"] == "config/rl_model/" + ppo + ".onnx", entries[ppo]
PY
[ "$(python3 "$ROOT/cross-aarch64/container/verify_manifest_policies.py" "$BUNDLE/manifest.json" | sort | tr '\n' ' ')" = "$NAME $PPO " ]

# VERIFY.txt and SHA256SUMS must cover the descriptor, every asset and every reference.
python3 - "$BUNDLE" "$NAME" <<'PY'
import hashlib, sys
from pathlib import Path
bundle, name = Path(sys.argv[1]), sys.argv[2]
verify = dict(line.split("=", 1) for line in (bundle / "VERIFY.txt").read_text().splitlines() if "=" in line)
assert verify["named_policy_%s_artifact" % name] == name + "/descriptor.json", verify
descriptor = bundle / "config" / "rl_model" / name / "descriptor.json"
assert verify["named_policy_%s_sha256" % name] == hashlib.sha256(descriptor.read_bytes()).hexdigest()
sums = (bundle / "SHA256SUMS").read_text()
covered = [verify["named_policy_%s_sha256" % name]]
for line in verify:
    if line.startswith("named_policy_%s_asset_" % name) or line.startswith("named_policy_%s_reference_" % name):
        covered.append(verify[line])
assert verify["named_policy_%s_asset_denoiser_onnx_sha256" % name] == \
    hashlib.sha256((bundle / "config" / "rl_model" / name / "denoiser.onnx").read_bytes()).hexdigest()
assert verify["named_policy_%s_reference_serve_l_sha256" % name] == \
    hashlib.sha256((bundle / "config" / "rl_model" / name / "references" / "serve_l.json").read_bytes()).hexdigest()
for digest in covered:
    assert digest in sums, digest
# the descriptor, the seven declared assets and the one guidance reference
assert len(covered) == 1 + 7 + 1, covered
PY

# --- the D5 gate failing for this name must reject the whole release --------------------------
set +e
X2_TEST_FAIL_D5_GATE=1 package --release-id d5-rejected --include-policy "$NAME" >"$TMP/rejected.out" 2>&1
status=$?
set -e
[ "$status" -ne 0 ] || { echo "a failed D5 gate did not reject the release" >&2; exit 1; }
grep -F "named policy '$NAME' failed C++ contract/hardware restriction check" "$TMP/rejected.out" >/dev/null \
  || { cat "$TMP/rejected.out" >&2; exit 1; }
[ ! -e "$DIST/x2-policy-d5-rejected" ] || { echo "rejected bundle was left behind" >&2; exit 1; }

# --- a D5 selection without the root-state config is refused before any Docker work -----------
: > "$TMP/docker.log"
set +e
X2_ROOT_STATE_CONFIG="$TMP/absent-root-state.yaml" package --release-id d5-noconfig --include-policy "$NAME" \
  >"$TMP/noconfig.out" 2>&1
status=$?
set -e
[ "$status" -ne 0 ] || { echo "a D5 selection without the root-state config was packaged" >&2; exit 1; }
grep -F "needs the opt-in root-state config" "$TMP/noconfig.out" >/dev/null || { cat "$TMP/noconfig.out" >&2; exit 1; }
[ ! -s "$TMP/docker.log" ] || { echo "Docker was reached without the root-state config" >&2; cat "$TMP/docker.log" >&2; exit 1; }

echo 'package diffusion bundle mock: all passed'
