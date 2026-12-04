#!/usr/bin/env bash
# End-to-end integration preflight for one packaged version-2 VAE bundle.
#
# Host step (no Docker): package the fixture bundle with the production packaging helper into a
# release-shaped store, exactly as `cross-aarch64/package.sh --include-policy` does.
# Container step (isolated, pinned x2-humble image + ORT 1.23.2): compile the production
# launch/loader sources and run `x2_vae_packaged_preflight` against that packaged store.
#
# ROS-free, no shared build/install/log directory, no simulator, no robot, no GPU, no network.
#
# Usage: $0 <hardware-config> <fixture-bundle-store> <empty-output-dir>
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <hardware-config> <fixture-bundle-store> <empty-output-dir>" >&2
  exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
package="$repo/x2_controller/x2_rl_deploy_controller"
helper="$repo/cross-aarch64/container/package_policy_assets.py"
policy_name="vae-tennis_000"
config=$(realpath "$1")
store=$(realpath "$2")
output=$(realpath -m "$3")
image=sha256:66119957e9bc7c33598921b3292181a5aa35c7b8c52dd30b49ffa3358237b8a1
[[ -f "$config" && -d "$store" && -f "$helper" ]] || { echo "missing gate config, bundle store or packaging helper" >&2; exit 2; }
mkdir -p "$output"
[[ -z "$(find "$output" -mindepth 1 -maxdepth 1 -print -quit)" ]] || {
  echo "gate output directory must be empty: $output" >&2; exit 2;
}
# The hardware config must keep its release shape (config/hardware + sibling config/rl_model),
# because the loader resolves policy.path against the config's own directory.
config_dir=$(dirname "$config")
config_root=$(dirname "$config_dir")
[[ -d "$config_root/rl_model" ]] || { echo "config has no sibling rl_model directory: $config_root" >&2; exit 2; }
container_config="/release_config/$(basename "$config_dir")/$(basename "$config")"

# --- host step: package the fixture bundle exactly as package.sh does -----------------
python3 "$helper" copy --store "$store" --name "$policy_name" --dest "$output/packaged-store" --hardware >/dev/null
[[ -f "$output/packaged-store/$policy_name.yaml" ]] || { echo "packaging produced no descriptor" >&2; exit 1; }
# Writable copies for the no-reopen and duplicate-identity cases: the read-only packaged store
# itself is never modified.
cp -a "$output/packaged-store" "$output/mutated-store"
cp -a "$output/packaged-store" "$output/duplicate-store"
# Any same-name top-level ONNX makes the selection ambiguous; the body is never read.
: > "$output/duplicate-store/$policy_name.onnx"

# This is a local image ID, not a registry manifest digest. Never pull an image.
docker image inspect "$image" > "$output/image-inspect.json"

snapshot=$(mktemp -d /tmp/x2-vae-packaged-preflight.XXXXXX)
container_id=''
cleanup() {
  rc=$?
  trap - EXIT INT TERM
  if [[ -n "$container_id" ]]; then
    timeout 10s docker inspect "$container_id" > "$output/container-inspect.json" 2>&1 || true
    timeout 10s docker rm -f "$container_id" > "$output/container-cleanup.log" 2>&1 || true
  fi
  rm -rf -- "$snapshot"
  printf '%s\n' "$rc" > "$output/host-exit-code.txt"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$snapshot/package"
cp -a "$package/src" "$package/include" "$package/tests" "$package/CMakeLists.txt" "$snapshot/package/"
python3 - "$snapshot" "$output" <<'PY'
import hashlib, json, re, sys
from pathlib import Path
snapshot, output = map(Path, sys.argv[1:])
package = snapshot / 'package'
cmake = (package / 'CMakeLists.txt').read_text()
for target in ('x2_vae_packaged_preflight',):
    match = re.search(r'add_executable\(\s*' + target + r'\s+([^)]*)\)', cmake)
    if match is None:
        raise SystemExit('missing CMake target: ' + target)
    sources = match.group(1).split()
    if not all(re.fullmatch(r'(src|tests)/[A-Za-z0-9_]+\.cc', name) for name in sources):
        raise SystemExit('unsupported source expression in ' + target)
    (snapshot / (target + '.sources')).write_text('\n'.join(sources) + '\n')
    (output / (target + '.sources')).write_text('\n'.join(sources) + '\n')
manifest = {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in package.rglob('*') if path.is_file()}
(output / 'source-manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
PY

cat > "$snapshot/run-inside.sh" <<'INSIDE'
#!/usr/bin/env bash
set -euo pipefail
export HOME=/tmp LD_LIBRARY_PATH=/usr/local/lib
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
cd /src/package
flags=(-O2 -DNDEBUG -std=c++17 -Iinclude -I/usr/include/eigen3 -I/usr/local/include/onnxruntime)
mapfile -t sources < /src/x2_vae_packaged_preflight.sources
printf 'BUILD x2_vae_packaged_preflight from declared CMake sources\n'
g++ "${flags[@]}" "${sources[@]}" -L/usr/local/lib -Wl,-rpath,/usr/local/lib \
  -lonnxruntime -lyaml-cpp -pthread -o /out/x2_vae_packaged_preflight
printf 'RUN packaged-store preflight (fixture store vs packaged store)\n'
/out/x2_vae_packaged_preflight "$X2_CONFIG_IN_CONTAINER" /fixture /packaged \
  /out/mutated-store /out/duplicate-store
printf '{"status":"passed","ort_version":"1.23.2","packaged_bundle_equivalent":true,"no_reopen":true,"hash_change_rejected":true,"duplicate_identity_rejected":true}\n' > /out/results.json
printf 'ALL VAE PACKAGED PREFLIGHT CHECKS PASSED\n'
INSIDE

container_id=$(docker create --label purpose=x2-vae-packaged-preflight \
  --network none --ipc private --read-only --cpus=2 --memory=8g --pids-limit=256 \
  --cap-drop ALL --security-opt no-new-privileges --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,nosuid,nodev,size=536870912 \
  -v "$snapshot:/src:ro" -v "$config_root:/release_config:ro" -v "$store:/fixture:ro" \
  -v "$output/packaged-store:/packaged:ro" -v "$output:/out:rw" \
  -e "X2_CONFIG_IN_CONTAINER=$container_config" \
  --entrypoint /usr/bin/timeout "$image" --signal=TERM --kill-after=3s 110s /bin/bash /src/run-inside.sh)
printf '%s\n' "$container_id" > "$output/container-id.txt"
printf 'Owned container=%s; wall limit=120s; output=%s\n' "$container_id" "$output"
set +e
timeout --signal=TERM --kill-after=5s 120s docker start --attach "$container_id" 2>&1 | tee "$output/run.log"
statuses=("${PIPESTATUS[@]}")
status=${statuses[0]}
actual=$(timeout 10s docker inspect --format '{{.State.ExitCode}}' "$container_id")
inspect_status=$?
set -e
if (( inspect_status != 0 )); then exit "$inspect_status"; fi
if [[ ! "$actual" =~ ^[0-9]+$ ]]; then
  echo "gate harness error: unexpected container exit-code output: $actual" >&2
  exit 1
fi
printf 'attach=%s container=%s tee=%s\n' "$status" "$actual" "${statuses[1]}"
if (( status == 0 && actual != 0 )); then status=$actual; fi
if (( status == 0 && statuses[1] != 0 )); then status=${statuses[1]}; fi
exit "$status"
