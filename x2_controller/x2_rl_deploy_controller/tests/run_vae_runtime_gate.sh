#!/usr/bin/env bash
set -euo pipefail

# Bounded, isolated check for the vae_tracking RUNTIME lane.
#
# It builds and runs the ROS-free runtime boundary tests (x2_vae_runtime_tests) plus the
# accepted core tests from the declared CMake sources, and then compiles the real controller
# translation unit src/hardware_runtime.cc against the container ROS + ORT headers. That
# translation unit is the only place the VAE lane is wired into the shared controller, so a
# clean compile of it is the minimum proof that the lane is reachable.
#
# Nothing outside the private output directory is written: sources are mounted read-only, the
# container root filesystem is read-only, and no shared build/install/log directory is used.
#
# usage: run_vae_runtime_gate.sh <hardware-config> <bundle-store> <empty-output-dir> [aimdk-include-root]
# The aimdk include root is the directory that resolves the generated package, that is
# <colcon-install>/aimdk_msgs/include/aimdk_msgs. It is derived from the host tree when the
# fourth argument is omitted.
if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 <hardware-config> <bundle-store> <empty-output-dir> [aimdk-include-root]" >&2
  exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
package="$repo/x2_controller/x2_rl_deploy_controller"
config=$(realpath "$1")
store=$(realpath "$2")
output=$(realpath -m "$3")
default_aimdk_root="$repo/install/aimdk_msgs/include/aimdk_msgs"
if [[ ! -d "$default_aimdk_root/aimdk_msgs/msg" ]]; then
  default_aimdk_root="$repo/install/aimdk_msgs/include"
fi
aimdk_include="${4:-$default_aimdk_root}"
image=sha256:66119957e9bc7c33598921b3292181a5aa35c7b8c52dd30b49ffa3358237b8a1
[[ -f "$config" && -d "$store" ]] || { echo "missing gate config or bundle store" >&2; exit 2; }
[[ -d "$aimdk_include/aimdk_msgs" ]] || {
  echo "aimdk include root does not contain the aimdk_msgs package: $aimdk_include" >&2; exit 2;
}
mkdir -p "$output"
[[ -z "$(find "$output" -mindepth 1 -maxdepth 1 -print -quit)" ]] || {
  echo "gate output directory must be empty: $output" >&2; exit 2;
}
# This is a local image ID, not a registry manifest digest. Never pull an image.
docker image inspect "$image" > "$output/image-inspect.json"
snapshot=$(mktemp -d /tmp/x2-vae-runtime.XXXXXX)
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
for target in ('x2_vae_runtime_tests', 'x2_vae_core_tests', 'x2_inference_trace_tests'):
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
start_seconds=$SECONDS
flags=(-O2 -DNDEBUG -std=c++17 -Iinclude -I/usr/include/eigen3 -I/usr/local/include/onnxruntime)
for target in x2_vae_runtime_tests x2_vae_core_tests x2_inference_trace_tests; do
  mapfile -t sources < "/src/$target.sources"
  printf 'BUILD %s from declared CMake sources\n' "$target"
  g++ "${flags[@]}" "${sources[@]}" -L/usr/local/lib -Wl,-rpath,/usr/local/lib \
    -lonnxruntime -lyaml-cpp -pthread -o "/out/$target"
done
printf 'RUN runtime boundary tests (request immutability, clock, switch, endpoint, refusals)\n'
/out/x2_vae_runtime_tests
printf 'RUN accepted core tests\n'
/out/x2_vae_core_tests /bundle/vae-tennis_000/motion.json
printf 'RUN inference trace serialization tests (v2 fields, legacy readability)\n'
/out/x2_inference_trace_tests
printf 'COMPILE the shared controller translation unit (ROS + ORT headers, no link)\n'
# Same rule as the parent gate: /opt/ros/humble/include always, plus a package root only when
# that package nests its own headers. Adding every package directory unconditionally would put
# /opt/ros/humble/include/dds on the path, where dds/features.h shadows glibc features.h.
ros_flags=(-isystem /opt/ros/humble/include)
for dir in /opt/ros/humble/include/*/; do
  pkg=$(basename "$dir")
  if [[ -d "$dir$pkg" ]]; then ros_flags+=("-isystem" "$dir"); fi
done
g++ -std=c++17 -O1 -DNDEBUG -Wall -Wextra -Wpedantic \
  -Iinclude -isystem /usr/include/eigen3 -isystem /usr/local/include/onnxruntime \
  -isystem /aimdk "${ros_flags[@]}" -c src/hardware_runtime.cc -o /out/hardware_runtime.o
printf 'built ROS-free suites and the controller translation unit in %s s\n' "$((SECONDS - start_seconds))"
printf '{"status":"passed","runtime_tests":true,"core_tests":true,"trace_tests":true,"hardware_runtime_compiled":true}\n' \
  > /out/results.json
printf 'ALL VAE RUNTIME GATES PASSED\n'
INSIDE
container_id=$(docker create --label purpose=x2-vae-runtime-gate \
  --network none --ipc private --read-only --cpus=4 --memory=8g --pids-limit=512 \
  --cap-drop ALL --security-opt no-new-privileges --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,nosuid,nodev,size=1073741824 \
  -v "$snapshot:/src:ro" -v "$(dirname "$config"):/config:ro" \
  -v "$store:/bundle:ro" -v "$aimdk_include:/aimdk:ro" -v "$output:/out:rw" \
  -e "X2_CONFIG_NAME=$(basename "$config")" \
  --entrypoint /usr/bin/timeout "$image" --signal=TERM --kill-after=5s 420s /bin/bash /src/run-inside.sh)
printf '%s\n' "$container_id" > "$output/container-id.txt"
printf 'Owned container=%s; wall limit=480s; output=%s\n' "$container_id" "$output"
set +e
timeout --signal=TERM --kill-after=10s 480s docker start --attach "$container_id" > "$output/run.log" 2>&1
attach_status=$?
set -e
actual=$(timeout 10s docker inspect --format '{{.State.ExitCode}}' "$container_id")
inspect_status=$?
cat "$output/run.log"
if (( inspect_status != 0 )); then
  printf 'could not read the container exit code\n' >&2
  exit "$inspect_status"
fi
printf 'attach=%s container=%s\n' "$attach_status" "$actual"
status=$attach_status
if (( status == 0 && actual != 0 )); then status=$actual; fi
exit "$status"
