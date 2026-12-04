#!/usr/bin/env bash
set -euo pipefail

# ROS-free validation only. No shared build tree, ROS node, GPU, robot, or network.
if [[ $# -ne 3 ]]; then
  echo "usage: $0 <hardware-config> <bundle-store> <empty-output-dir>" >&2
  exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
package="$repo/x2_controller/x2_rl_deploy_controller"
config=$(realpath "$1")
store=$(realpath "$2")
output=$(realpath -m "$3")
image=sha256:66119957e9bc7c33598921b3292181a5aa35c7b8c52dd30b49ffa3358237b8a1
[[ -f "$config" && -d "$store" ]] || { echo "missing gate config or bundle store" >&2; exit 2; }
mkdir -p "$output"
[[ -z "$(find "$output" -mindepth 1 -maxdepth 1 -print -quit)" ]] || {
  echo "gate output directory must be empty: $output" >&2; exit 2;
}
# This is a local image ID, not a registry manifest digest. Never pull an image.
docker image inspect "$image" > "$output/image-inspect.json"
snapshot=$(mktemp -d /tmp/x2-vae-loader.XXXXXX)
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
python3 - "$snapshot" "$output" "$package" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
snapshot, output, source_package = map(Path, sys.argv[1:])
package = snapshot / 'package'
helper = source_package / 'tools' / 'cmake_target_sources.py'
for target in ('x2_vae_loader_gate', 'x2_vae_core_tests'):
    resolved = subprocess.run(
        [sys.executable, str(helper), '--cmake', str(package / 'CMakeLists.txt'), '--target', target],
        capture_output=True, text=True)
    if resolved.returncode != 0:
        raise SystemExit('cannot read the sources of ' + target + ': ' + resolved.stderr.strip())
    sources = [line for line in resolved.stdout.split('\n') if line]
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
for target in x2_vae_loader_gate x2_vae_core_tests; do
  mapfile -t sources < "/src/$target.sources"
  printf 'BUILD %s from declared CMake sources\n' "$target"
  g++ "${flags[@]}" "${sources[@]}" -L/usr/local/lib -Wl,-rpath,/usr/local/lib \
    -lonnxruntime -lyaml-cpp -pthread -o "/out/$target"
done
printf 'RUN real ORT1.23.2 loader and composed parity\n'
/out/x2_vae_loader_gate "/config/$X2_CONFIG_NAME" /bundle | tee /out/loader-gate-output.txt
python3 - <<'PYJSON'
import json, re, sys
text = open('/out/loader-gate-output.txt').read()
for marker, label in (('JSON_BEGIN_V2', 'v2'), ('JSON_BEGIN_V3', 'v3')):
    start = text.index(marker) + len(marker)
    end = text.index('JSON_END_' + label.upper())
    payload = text[start:end].strip()
    document = json.loads(payload)  # raises on malformed JSON
    if label == 'v3':
        assert document.get('members') and len(document['members']) == 2, 'v3 members missing'
        assert document['members'][0]['teacher_id'] == 'tennis_000'
        assert document['members'][1]['frames'] == 340
        assert document['bundle']['descriptor_version'] == 3
    else:
        assert 'members' not in document, 'v2 must not claim cohort members'
print('loaded-policy JSON parses for v2 and v3')
PYJSON
printf 'RUN always-on core/catalog tests under NDEBUG\n'
/out/x2_vae_core_tests /bundle/vae-tennis_000/motion.json
printf 'BUILD overflowed expected-latent fixture in private output only\n'
python3 - <<'PY'
import hashlib, json, shutil
from pathlib import Path
root = Path('/out/negative-parity')
shutil.copytree('/bundle', root)
descriptor_path = root / 'vae-tennis_000.yaml'
descriptor = json.loads(descriptor_path.read_text())
parity_path = root / descriptor['files']['parity.json']['path']
parity = json.loads(parity_path.read_text())
parity['fixture']['expected_latent'][0][0] = 1e100
parity_path.write_text(json.dumps(parity, indent=2) + '\n')
descriptor['files']['parity.json']['sha256'] = hashlib.sha256(parity_path.read_bytes()).hexdigest()
descriptor_path.write_text(json.dumps(descriptor, indent=2) + '\n')
PY
printf 'RUN float32-overflow rejection (expected loader failure)\n'
if /out/x2_vae_loader_gate "/config/$X2_CONFIG_NAME" /out/negative-parity > /out/negative-parity.log 2>&1; then
  echo 'FAIL: overflowed expected latent was accepted' >&2
  exit 1
fi
grep -F 'overflows float32' /out/negative-parity.log
printf '{"status":"passed","ort_version":"1.23.2","real_loader":true,"ndebug_core_tests":true,"parity_overflow_rejected":true}\n' > /out/results.json
printf 'ALL VAE LOADER GATES PASSED\n'
INSIDE
container_id=$(docker create --label purpose=x2-vae-loader-gate \
  --network none --ipc private --read-only --cpus=2 --memory=8g --pids-limit=256 \
  --cap-drop ALL --security-opt no-new-privileges --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,nosuid,nodev,size=536870912 \
  -v "$snapshot:/src:ro" -v "$(dirname "$config"):/config:ro" \
  -v "$store:/bundle:ro" -v "$output:/out:rw" -e "X2_CONFIG_NAME=$(basename "$config")" \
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
printf 'attach=%s container=%s tee=%s\n' "$status" "$actual" "${statuses[1]}"
if (( status == 0 && actual != 0 )); then status=$actual; fi
if (( status == 0 && statuses[1] != 0 )); then status=${statuses[1]}; fi
exit "$status"
