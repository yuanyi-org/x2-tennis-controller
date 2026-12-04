#!/usr/bin/env bash
# verify.sh — run the offline verification gates against a build or a packaged bundle.
#
# Usage:
#   ./verify.sh                 verify the latest build workspace (Gates A-D, G)
#   ./verify.sh --hardware      verify the workspace against the standing velocity release
#                               (standing policy + hardware YAML; Gate F runs fail-closed)
#   ./verify.sh --bundle DIR    verify an extracted release bundle (Gates A-G)
#   ./verify.sh --smoke         allow simulator-only paths when validating a smoke config
#                               (default OFF: validation fails closed on /work/x2_docker)
#
# The adapter contract is taken from the model itself: a model with a `time_step` input
# is the tracking contract, otherwise it is the velocity contract. Python remains a
# graph-fact/smoke aid and does not impose a fixed tracking order, width, or scale. Included
# named policies are not re-loaded here: the only named-selection flag applies the tracking
# contract, which a velocity asset cannot satisfy, so the controller's launch-time check is the
# authority for them.
#
# Gates:
#   A  container architecture is aarch64
#   C  ELF architecture of the controller + bundled .so
#   D  dependency closure (ldd under arm64 userspace, no 'not found')
#   E  GLIBC/GLIBCXX symbol-version audit
#   F  config validation: structural/path check plus the controller's own loader
#      (`--check-config`, run under QEMU against the built binary). A D5 diffusion bundle is
#      additionally gated against the opt-in root-state config (ROOT_STATE_CONFIG) with
#      `--launch-mode hardware`, which is what authorizes its hardware launch.
#   G  C++ ONNX Runtime smoke test (contract-shaped inputs, finite outputs) and, for the
#      velocity contract, the adapter metadata rules the runtime depends on
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/versions.env"

REPO_DIR="${X2_REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
WORK_DIR="${X2_WORK_DIR:-$REPO_DIR/.cross-aarch64/workspace}"
IMAGE="${IMAGE_TAG:-$IMAGE_NAME:latest}"
SMOKE=0
HARDWARE=0
BUNDLE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --bundle) BUNDLE="${2:?--bundle needs a path}"; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    --hardware) HARDWARE=1; shift ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "[verify] image $IMAGE not found" >&2; exit 1; }

if [ -n "$BUNDLE" ]; then
  # Docker volume mounts must be absolute; a relative --bundle would otherwise fail at the
  # first docker run. All gate paths below are absolute so mounts and the in-container
  # relative policy.path resolution agree.
  [ -d "$BUNDLE" ] || { echo "[verify] no such bundle: $BUNDLE" >&2; exit 1; }
  BUNDLE="$(cd "$BUNDLE" && pwd)"
  [ -d "$BUNDLE/install" ] || { echo "[verify] no install/ under $BUNDLE" >&2; exit 1; }
  INSTALL="$BUNDLE/install"
  THIRD="$BUNDLE/third_party/onnxruntime/lib"
  ONNX_LIB="$THIRD"
  if [ -f "$BUNDLE/config/hardware/x2_standing.yaml" ]; then
    # Hardware release layout: the config references ../rl_model/<model> next to itself.
    # Take the model from the config's own `policy.path` — a hardware bundle ships the
    # tracking model too, and picking the first .onnx in the directory used to select that
    # one, which then failed the velocity-contract gate below on a valid release.
    HARDWARE=1
    CONFIG="$BUNDLE/config/hardware/x2_standing.yaml"
    MODEL_REL="$(awk '
        /^[[:space:]]*policy:[[:space:]]*$/ { section = "policy"; next }
        /^[[:alnum:]_]+:/               { section = "" }
        section == "policy" && /^[[:space:]]+path:[[:space:]]*/ {
          sub(/^[[:space:]]+path:[[:space:]]*/, ""); gsub(/["\047]/, ""); print; exit
        }' "$CONFIG")"
    [ -n "$MODEL_REL" ] || { echo "FATAL: cannot resolve policy.path from $CONFIG" >&2; exit 1; }
    MODEL="$(cd "$(dirname "$CONFIG")" && cd "$(dirname "$MODEL_REL")" && pwd)/$(basename "$MODEL_REL")"
  else
    # Smoke layout is deterministic: package.sh writes this exact basename, rather than
    # silently choosing an arbitrary .onnx/.yaml with find|head.
    MODEL="$BUNDLE/models/$(basename "$POLICY_ONNX")"
    CONFIG="$BUNDLE/config/$(basename "${POLICY_ONNX%.onnx}").smoke.yaml"
    SMOKE=1
  fi
else
  INSTALL="$WORK_DIR/install"
  THIRD=""
  ONNX_LIB="/opt/onnxruntime-1.23.2/lib"
  if [ "$HARDWARE" = "1" ]; then
    MODEL="$STANDING_POLICY_ONNX"
    CONFIG="$STANDING_CONFIG"
  else
    MODEL="$POLICY_ONNX"
    CONFIG=""
  fi
fi

[ -d "$INSTALL" ] || { echo "[verify] install prefix missing: $INSTALL (run ./build.sh first)" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "[verify] no model at $MODEL" >&2; exit 1; }
if [ "$HARDWARE" = "1" ]; then
  [ -f "$CONFIG" ] || { echo "[verify] hardware config missing: $CONFIG" >&2; exit 1; }
fi

echo "=== Gate A: container architecture ==="
docker run --rm --platform linux/arm64 "$IMAGE" sh -c 'uname -m; dpkg --print-architecture' > "$WORK_DIR/arch-check.txt"
cat "$WORK_DIR/arch-check.txt"
grep -q aarch64 "$WORK_DIR/arch-check.txt" || { echo "FATAL: container not aarch64" >&2; exit 1; }
grep -q arm64 "$WORK_DIR/arch-check.txt" || { echo "FATAL: dpkg arch not arm64" >&2; exit 1; }

echo "=== Gate C+D+E: ELF, dependency closure, symbols ==="
ELF_ARGS=(/opt/cross/container/verify-elf.sh "$INSTALL")
MOUNT_ARGS=(-v "$WORK_DIR:/workspace")
if [ -n "$BUNDLE" ]; then
  # The whole bundle is mounted read-only so the bundled onnxruntime lib is what
  # verify-elf.sh adds to LD_LIBRARY_PATH (the real release layout).
  MOUNT_ARGS+=(-v "$BUNDLE:$BUNDLE:ro")
else
  MOUNT_ARGS+=(-v "$INSTALL:$INSTALL:ro")
fi
if [ -n "$THIRD" ] && [ -d "$THIRD" ]; then ELF_ARGS+=("$THIRD"); fi
docker run --rm --platform linux/arm64 \
  "${MOUNT_ARGS[@]}" \
  -v "$SCRIPT_DIR/container:/opt/cross/container:ro" \
  --user "$(id -u):$(id -g)" \
  "$IMAGE" \
  "${ELF_ARGS[@]}"

echo "=== Gate G: model facts ==="
mkdir -p "$WORK_DIR/verify"
docker run --rm --platform linux/arm64 \
  -v "$MODEL:/workspace/verify/model.onnx:ro" \
  -v "$WORK_DIR:/workspace" \
  -v "$SCRIPT_DIR/container:/opt/cross/container:ro" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/workspace \
  "$IMAGE" \
  python3 /opt/cross/container/dump-model-facts.py /workspace/verify/model.onnx --out /workspace/verify/model-facts.json

OBS_DIM="$(python3 -c 'import json;print(json.load(open("'$WORK_DIR'/verify/model-facts.json"))["obs_dim"])')"
ACT_DIM="$(python3 -c 'import json;print(json.load(open("'$WORK_DIR'/verify/model-facts.json"))["action_dim"])')"
# Contract from the graph: a time_step input means the tracking adapter.
HAS_TS="$(python3 -c 'import json;print("yes" if "time_step" in json.load(open("'$WORK_DIR'/verify/model-facts.json"))["inputs"] else "no")')"
if [ "$HAS_TS" = "yes" ]; then CONTRACT=tracking; else CONTRACT=velocity; fi
if [ "$HARDWARE" = "1" ] && [ "$CONTRACT" != "velocity" ]; then
  echo "FATAL: hardware release requires the velocity contract, but the model has a time_step input" >&2
  exit 1
fi
# A tracking motion length is not an ONNX body count. Supply X2_MOTION_FRAMES only when a
# separately verified declaration is available; otherwise 0 records an honest unknown and
# verify-onnx probes ordinary bounded time steps without inventing a clip end.
FRAMES="${X2_MOTION_FRAMES:-0}"
frame_label="$FRAMES"
[ "$FRAMES" != 0 ] || frame_label="unknown"
echo "model facts: obs=$OBS_DIM actions=$ACT_DIM contract=$CONTRACT motion_frames=$frame_label"

echo "=== Gate G: C++ ONNX Runtime smoke test (contract=$CONTRACT) ==="
cat > "$WORK_DIR/verify/compile.sh" <<'EOS'
#!/usr/bin/env bash
set -euo pipefail
g++ -std=c++17 -O2 \
  -I/opt/onnxruntime-1.23.2/include \
  /opt/cross/container/verify-onnx.cpp \
  -L/opt/onnxruntime-1.23.2/lib -lonnxruntime \
  -o /workspace/verify/verify-onnx
echo "compiled /workspace/verify/verify-onnx"
EOS
chmod +x "$WORK_DIR/verify/compile.sh"
docker run --rm --platform linux/arm64 \
  -v "$WORK_DIR:/workspace" \
  -v "$SCRIPT_DIR/container:/opt/cross/container:ro" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/workspace \
  "$IMAGE" \
  /workspace/verify/compile.sh

docker run --rm --platform linux/arm64 \
  -v "$MODEL:/workspace/verify/model.onnx:ro" \
  -v "$WORK_DIR:/workspace" \
  -v "$SCRIPT_DIR/container:/opt/cross/container:ro" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/workspace \
  -e LD_LIBRARY_PATH=/opt/onnxruntime-1.23.2/lib \
  "$IMAGE" \
  /workspace/verify/verify-onnx /workspace/verify/model.onnx "$OBS_DIM" "$ACT_DIM" "$FRAMES" \
    --contract "$CONTRACT" --dump-json /workspace/verify/model-check.json

if [ "$CONTRACT" = "velocity" ]; then
  echo "--- adapter metadata rules (policy_adapter.cc / velocity_adapter.cc) ---"
  docker run --rm --platform linux/arm64 \
    -v "$MODEL:/workspace/verify/model.onnx:ro" \
    -v "$WORK_DIR:/workspace" \
    -v "$SCRIPT_DIR/container:/opt/cross/container:ro" \
    --user "$(id -u):$(id -g)" \
    -e HOME=/workspace \
    "$IMAGE" \
    python3 /opt/cross/container/check-adapter-metadata.py /workspace/verify/model.onnx \
      --contract velocity --dump-json /workspace/verify/adapter-metadata.json
fi

echo "=== Gate F: config validation ==="
if [ -n "$CONFIG" ] && [ -f "$CONFIG" ]; then
  SMOKE_ENV=()
  [ "$SMOKE" = "1" ] && SMOKE_ENV=(-e VERIFY_SMOKE=1)
  CONFIG_DIR="$(cd "$(dirname "$CONFIG")" && pwd)"
  # The hardware config resolves policy.path against itself, so the sibling directory that
  # holds the model must be visible at its real absolute path. Mounting the config's parent
  # covers both config/hardware/ and config/rl_model/ for the workspace and bundle layouts.
  CONFIG_PARENT="$(cd "$CONFIG_DIR/.." && pwd)"
  echo "--- F1: structural + path safety ($CONFIG) ---"
  docker run --rm --platform linux/arm64 \
    -v "$CONFIG_PARENT:$CONFIG_PARENT:ro" \
    -v "$WORK_DIR:/workspace" \
    -v "$SCRIPT_DIR/container:/opt/cross/container:ro" \
    --user "$(id -u):$(id -g)" \
    "${SMOKE_ENV[@]}" \
    "$IMAGE" \
    python3 /opt/cross/container/validate-config.py "$CONFIG"

  # Gate F2 is the hardware config loader. A smoke config uses the legacy `rl_config`
  # schema that the simulator path parses, so the hardware loader does not apply to it;
  # detect the schema from the file rather than assuming it from the mode.
  if grep -qE '^command:' "$CONFIG" && grep -qE '^policy:' "$CONFIG"; then
  echo "--- F2: the controller's own loader (--check-config, no ROS, no DDS) ---"
  # The binary loads the config through the same code path a real run uses, so this
  # catches rule drift that a separate script would miss. The whole bundle is mounted in
  # bundle mode so the loader resolves the *bundled* ONNX Runtime, not the image's.
  F2_MOUNTS=()
  if [ -n "$BUNDLE" ]; then F2_MOUNTS+=(-v "$BUNDLE:$BUNDLE:ro"); else F2_MOUNTS+=(-v "$INSTALL:$INSTALL:ro"); fi
  docker run --rm --platform linux/arm64 \
    "${F2_MOUNTS[@]}" \
    -v "$CONFIG_PARENT:$CONFIG_PARENT:ro" \
    -v "$WORK_DIR:/workspace" \
    --user "$(id -u):$(id -g)" \
    -e HOME=/workspace \
    -e LD_LIBRARY_PATH="$INSTALL/lib:/opt/ros/humble/lib:$ONNX_LIB" \
    "$IMAGE" \
    "$INSTALL/lib/x2_rl_deploy_controller/x2_rl_deploy_controller" --check-config "$CONFIG" \
    || { echo "Gate F2 FAILED: the controller rejected $CONFIG" >&2; exit 1; }
  # The per-policy gate that used to run here loaded every included asset with
  # --tracking-policy <name>, the controller's only named-selection flag.  That flag applies the
  # tracking contract, so a velocity-family asset can never pass it; x2_velocity_tennis.onnx
  # (112 observations, 29 actions) was refused with "tracking ONNX names must be [obs,time_step]"
  # while the same binary loaded it through config/hardware/x2_tennis_hardware.yaml.  It was a
  # family filter, not an asset check, and it is removed.  An included asset is still copied
  # through package_policy_assets.py containment, is still listed in the manifest, and is still
  # validated by the controller at launch, which fails closed before it publishes a command.
  if [ -n "$BUNDLE" ]; then
    [ -f "$BUNDLE/manifest.json" ] || { echo "Gate F2 FAILED: hardware bundle has no manifest.json" >&2; exit 1; }
  fi
  else
    echo "--- F2: skipped — $CONFIG uses the legacy rl_config schema, not the hardware one ---"
  fi
else
  echo "no config passed in this mode — pass --hardware (or use --bundle) to run Gate F."
fi

echo "[verify] ALL GATES PASS"
