#!/usr/bin/env bash
# package.sh — assemble a versioned, self-contained aarch64 release bundle.
#
# Usage:
#   ./package.sh --hardware [--release-id NAME] [--out DIR] [--policy-store DIR] [--include-policy NAME]...
#   ./package.sh --smoke    [--release-id NAME] [--out DIR]
#
# Two modes, and you must choose one explicitly:
#
#   --hardware  packages the legacy standing + local tracking defaults.  Repeat
#               --include-policy NAME to add an explicit named policy: a version-1
#               single-ONNX policy (plus its optional .yaml sidecar), a version-2/3 VAE
#               bundle, or a D5 diffusion bundle directory
#               (<store>/<name>/descriptor.json plus the seven assets and the optional
#               guidance references it declares).  Each bundle is copied as one complete
#               closure.  A D5 selection is gated against the opt-in root-state config
#               (ROOT_STATE_CONFIG) together with --launch-mode hardware; that declaration
#               authorizes the hardware launch, and installing the closure alone does not
#               select or enable any policy.  The source store is never enumerated, and the
#               bundled controller validates every selected model from the finished release
#               layout. --policy-store is an administrative override; otherwise
#               policy_store.directory in the hardware config (or its sibling default)
#               selects the source store.
#
#   --smoke     the offline pipeline artifact: bundles the tracking/DR policy with a
#               smoke config that may reference simulator paths. Never for the robot.
#
# Requires a successful ./build.sh (workspace install present).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/versions.env"

REPO_DIR="${X2_REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
WORK_DIR="${X2_WORK_DIR:-$REPO_DIR/.cross-aarch64/workspace}"
DIST_DIR="${X2_DIST_DIR:-$REPO_DIR/dist-aarch64}"
IMAGE="${IMAGE_TAG:-$IMAGE_NAME:latest}"
SMOKE=0
HARDWARE=0
RELEASE_ID=""
OUT_DIR=""
INCLUDE_POLICIES=()
POLICY_STORE_OVERRIDE=""
POLICY_ASSET_HELPER="$SCRIPT_DIR/container/package_policy_assets.py"
# Emits the VERIFY.txt lines for one packaged version-2 VAE bundle: the descriptor that the
# C++ resolver selects by name plus every file of its closure.
VAE_BUNDLE_VERIFY_LINES='
import json, sys
name = sys.argv[1]
details = json.load(sys.stdin)
print("named_policy_%s_artifact=%s" % (name, details["artifact"]))
print("named_policy_%s_sha256=%s" % (name, details["descriptor_sha256"]))
for entry in details["bundle"]["files"]:
    print("named_policy_%s_bundle_%s_sha256=%s" % (name, entry["key"], entry["sha256"]))
'
# Emits the VERIFY.txt lines for one packaged D5 diffusion bundle: the descriptor that the C++
# resolver selects by directory name plus every asset and guidance reference of its closure.
D5_BUNDLE_VERIFY_LINES='
import json, sys
name = sys.argv[1]
details = json.load(sys.stdin)
print("named_policy_%s_artifact=%s" % (name, details["artifact"]))
print("named_policy_%s_sha256=%s" % (name, details["descriptor_sha256"]))
for entry in details["bundle"]["assets"]:
    print("named_policy_%s_asset_%s_sha256=%s" % (name, entry["key"], entry["sha256"]))
for entry in details["bundle"]["references"]:
    print("named_policy_%s_reference_%s_sha256=%s" % (name, entry["id"], entry["sha256"]))
'

usage() {
  sed -n '2,28p' "$0" | sed 's/^# //'
  exit 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --hardware) HARDWARE=1; shift ;;
    --release-id) RELEASE_ID="${2:?}"; shift 2 ;;
    --out) OUT_DIR="${2:?}"; shift 2 ;;
    --include-policy) INCLUDE_POLICIES+=("${2:?--include-policy needs a name}"); shift 2 ;;
    --policy-store) POLICY_STORE_OVERRIDE="${2:?--policy-store needs a directory}"; shift 2 ;;
    --help|-h) usage ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

if [ "$SMOKE" = "1" ] && [ "$HARDWARE" = "1" ]; then
  echo "[package] --smoke and --hardware are mutually exclusive" >&2
  exit 2
fi
if [ "$SMOKE" = "0" ] && [ "$HARDWARE" = "0" ]; then
  echo "[package] choose a mode: --hardware or --smoke" >&2
  exit 2
fi
if [ "$SMOKE" = "1" ] && [ "${#INCLUDE_POLICIES[@]}" -ne 0 ]; then
  echo "[package] --include-policy is hardware-only" >&2
  exit 2
fi
for name in "${INCLUDE_POLICIES[@]}"; do
  [[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] && [[ "$name" != *.onnx ]] \
    || { echo "[package] invalid --include-policy name: $name" >&2; exit 2; }
done
if [ "${#INCLUDE_POLICIES[@]}" -gt 0 ]; then
  duplicates="$(printf '%s\n' "${INCLUDE_POLICIES[@]}" | sort | uniq -d)"
  [ -z "$duplicates" ] || { echo "[package] duplicate --include-policy: $duplicates" >&2; exit 2; }
fi

if [ "$HARDWARE" = "1" ]; then
  MODEL="$STANDING_POLICY_ONNX"
  CONTRACT=velocity
  [ -f "$MODEL" ] || { echo "[package] standing policy missing: $MODEL" >&2; exit 1; }
  [ -f "$STANDING_CONFIG" ] || { echo "[package] hardware config missing: $STANDING_CONFIG" >&2; exit 1; }
  # The tracking policy ships alongside (config/rl_model/x2_qianghuo_dr.onnx, referenced by
  # the tracking_policy block in the hardware config). Both contracts must pass the gates.
  TRACKING_ONNX="$POLICY_ONNX"
  [ -f "$TRACKING_ONNX" ] || { echo "[package] tracking policy missing: $TRACKING_ONNX" >&2; exit 1; }
  [ -x "$POLICY_ASSET_HELPER" ] || { echo "[package] policy asset helper missing: $POLICY_ASSET_HELPER" >&2; exit 1; }
  store_args=()
  [ -z "$POLICY_STORE_OVERRIDE" ] || store_args=(--override "$POLICY_STORE_OVERRIDE")
  SOURCE_POLICY_STORE="$(python3 "$POLICY_ASSET_HELPER" resolve-store --config "$STANDING_CONFIG" \
    --default "$(dirname "$MODEL")" "${store_args[@]}")" \
    || { echo "[package] cannot resolve configured policy store" >&2; exit 1; }
  D5_POLICY_LIST=""
  REPLACED_DEFAULTS=" "
  for name in "${INCLUDE_POLICIES[@]}"; do
    # Resolve every named source before Docker/bundle work. Canonical containment prevents a
    # symlink from being copied into an apparently valid in-bundle regular file. The family is
    # read here so the finish-line gates can apply the D5 rule without a second resolution.
    details="$(python3 "$POLICY_ASSET_HELPER" inspect --store "$SOURCE_POLICY_STORE" --name "$name" --hardware)" \
      || { echo "[package] cannot resolve --include-policy $name" >&2; exit 1; }
    artifact="$(printf '%s' "$details" | python3 -c 'import json, sys; print(json.load(sys.stdin)["artifact"])')"
    for reserved in "$(basename "${MODEL%.onnx}")" "$(basename "${TRACKING_ONNX%.onnx}")"; do
      [ "$name" = "$reserved" ] || continue
      # A name that matches a pinned default is not an error: the explicitly included asset
      # replaces the default.  Both are copied into config/rl_model and the included copy runs
      # second, so the bundle ends up holding the included file.  That holds only when the two land
      # on the same path, which means a flat <name>.onnx, because the shipped config names exactly
      # that file.  A sidecar or a directory closure would leave the default in place and the config
      # would keep loading it, so that case fails here instead of shipping a bundle whose config and
      # store disagree.
      [ "$artifact" = "$name.onnx" ] || {
        echo "[package] --include-policy $name cannot replace the pinned default: it resolves to" >&2
        echo "[package]   $artifact, but the shipped config loads $name.onnx" >&2
        exit 2
      }
      echo "[package] note: --include-policy $name is also a pinned default; the included copy replaces it" >&2
      REPLACED_DEFAULTS="$REPLACED_DEFAULTS$name "
    done
    family="$(printf '%s' "$details" | python3 -c 'import json, sys; print(json.load(sys.stdin)["family"])')"
    if [ "$family" = diffusion_tracking ]; then
      D5_POLICY_LIST="$D5_POLICY_LIST $name "
      echo "[package] $name: diffusion_tracking bundle (hardware gate: $(basename "$ROOT_STATE_CONFIG") + --launch-mode hardware)"
    fi
  done
  # A D5 selection needs the opt-in root-state config in the bundle: its measured-state
  # declaration, together with --launch-mode hardware, is what authorizes the launch. The
  # bundle's frozen `simulation_only: true` field is a closure-format invariant and authorizes
  # nothing. Without the config the controller would refuse the launch, so an incomplete release
  # must fail here, not on the robot.
  if [ -n "$D5_POLICY_LIST" ] && [ ! -f "$ROOT_STATE_CONFIG" ]; then
    echo "[package] a diffusion_tracking selection needs the opt-in root-state config: $ROOT_STATE_CONFIG" >&2
    exit 1
  fi
else
  MODEL="$POLICY_ONNX"
  CONTRACT=tracking
  [ -f "$MODEL" ] || { echo "[package] policy missing: $MODEL" >&2; exit 1; }
fi

[ -d "$WORK_DIR/install" ] || { echo "[package] $WORK_DIR/install missing — run ./build.sh first" >&2; exit 1; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "[package] image $IMAGE not found" >&2; exit 1; }

# --- release id: <timestamp>-<commit>-<model8>(-dirty) -----------------------------
COMMIT="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
DIRTY=""
[ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ] && DIRTY="-dirty"
MODEL8="$(sha256sum "$MODEL" | cut -c1-8)"
if [ -z "$RELEASE_ID" ]; then
  RELEASE_ID="$(date +%Y%m%d-%H%M%S)-${COMMIT}${DIRTY}-${MODEL8}"
fi
BUNDLE_DIR="${OUT_DIR:-$DIST_DIR}/x2-policy-${RELEASE_ID}"
[ ! -e "$BUNDLE_DIR" ] || { echo "[package] release destination already exists: $BUNDLE_DIR (choose a new --release-id or --out)" >&2; exit 1; }
mkdir -p "$BUNDLE_DIR"/{install,config,bin,third_party/onnxruntime/lib}

# Fail closed *and* leave nothing behind: a rejected bundle must not look like a release.
cleanup_on_failure() {
  local status=$?
  if [ "$status" -ne 0 ] && [ -n "${BUNDLE_DIR:-}" ] && [ -d "$BUNDLE_DIR" ]; then
    echo "[package] failed (status $status) — removing partial bundle $BUNDLE_DIR" >&2
    rm -rf "$BUNDLE_DIR"
  fi
  return "$status"
}
trap cleanup_on_failure EXIT

echo "=== packaging release $RELEASE_ID (mode=$([ "$HARDWARE" = 1 ] && echo hardware || echo smoke), contract=$CONTRACT) ==="

echo "--- copy install tree (merge-install) ---"
cp -a "$WORK_DIR/install/." "$BUNDLE_DIR/install/"
# Keep the install tree hermetic: no python bytecode caches.
find "$BUNDLE_DIR/install" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

# Third-party runtime goes in before validation so the gates exercise the *bundled* layout
# (the loader check below links against the bundle's own libonnxruntime).
echo "--- third-party ONNX Runtime (lib + licenses) ---"
ONNX_TGZ="$SCRIPT_DIR/.cache/$ONNXRUNTIME_ARCHIVE"
[ -f "$ONNX_TGZ" ] || { echo "[package] missing $ONNX_TGZ (run preflight.sh)" >&2; exit 1; }
tar -xzf "$ONNX_TGZ" -C "$BUNDLE_DIR/third_party/onnxruntime" --strip-components=1 "onnxruntime-linux-aarch64-${ONNXRUNTIME_VERSION}/lib"
rm -rf /tmp/onnxruntime-license-extract
mkdir -p /tmp/onnxruntime-license-extract
tar -xzf "$ONNX_TGZ" -C /tmp/onnxruntime-license-extract \
  "onnxruntime-linux-aarch64-${ONNXRUNTIME_VERSION}/LICENSE" \
  "onnxruntime-linux-aarch64-${ONNXRUNTIME_VERSION}/ThirdPartyNotices.txt"
cp -f "/tmp/onnxruntime-license-extract/onnxruntime-linux-aarch64-${ONNXRUNTIME_VERSION}/LICENSE" \
      "$BUNDLE_DIR/third_party/onnxruntime/LICENSE"
cp -f "/tmp/onnxruntime-license-extract/onnxruntime-linux-aarch64-${ONNXRUNTIME_VERSION}/ThirdPartyNotices.txt" \
      "$BUNDLE_DIR/third_party/onnxruntime/ThirdPartyNotices.txt"

# The hardware robot runs ONNX Runtime 1.23.0, which is what the D5 lane's TensorRT provider
# needs.  The archive above is the 1.23.2 CPU build, and ONNX Runtime exports versioned
# symbols, so a binary linked against 1.23.2 requires VERS_1.23.2 and fails to load against
# 1.23.0.  When the 1.23.0 aarch64 runtime has been fetched into the ignored cache, ship it
# instead: that is the runtime the robot actually loads, so the release needs no post-install
# swap.  Refresh the cache with
#   sshpass -p <pw> scp agi@<robot>:<release>/third_party/onnxruntime/lib/*  \
#     cross-aarch64/.cache/ort-1.23.0-aarch64/
# See third_party/onnxruntime-api22/README.md for the matching compile-time headers.
ORT_RUNTIME_DIR="${X2_ORT_RUNTIME_DIR:-$SCRIPT_DIR/.cache/ort-1.23.0-aarch64}"
if [ "$HARDWARE" = "1" ] && [ -f "$ORT_RUNTIME_DIR/libonnxruntime.so.1.23.0" ]; then
  echo "--- ONNX Runtime 1.23.0 GPU runtime (from $ORT_RUNTIME_DIR) ---"
  ORT_LIB_DIR="$BUNDLE_DIR/third_party/onnxruntime/lib"
  rm -f "$ORT_LIB_DIR"/libonnxruntime.so "$ORT_LIB_DIR"/libonnxruntime.so.1 "$ORT_LIB_DIR"/libonnxruntime.so.1.23.2
  cp -f "$ORT_RUNTIME_DIR"/libonnxruntime.so.1.23.0 "$ORT_LIB_DIR"/
  for provider in "$ORT_RUNTIME_DIR"/libonnxruntime_providers_*.so; do
    [ -f "$provider" ] || continue
    cp -f "$provider" "$ORT_LIB_DIR"/
    echo "  + $(basename "$provider")"
  done
  ln -sfn libonnxruntime.so.1.23.0 "$ORT_LIB_DIR/libonnxruntime.so.1"
  ln -sfn libonnxruntime.so.1 "$ORT_LIB_DIR/libonnxruntime.so"
  echo "  runtime=$(basename "$ORT_RUNTIME_DIR"/libonnxruntime.so.1.23.0)"
elif [ "$HARDWARE" = "1" ]; then
  echo "[package] WARNING: no 1.23.0 runtime in $ORT_RUNTIME_DIR; bundling the ${ONNXRUNTIME_VERSION} CPU library." >&2
  echo "[package]          A robot running ONNX Runtime 1.23.0 will refuse it (VERS_1.23.2)." >&2
fi

if [ "$HARDWARE" = "1" ]; then
  # Layout matters: the shipped config references ../rl_model/<model> and its sibling
  # native profile relative to its own directory, so both must be copied exactly this way
  # and nothing is rewritten.
  echo "--- config/hardware + config/rl_model (relative references preserved) ---"
  mkdir -p "$BUNDLE_DIR/config/hardware" "$BUNDLE_DIR/config/rl_model"
  cp -f "$STANDING_CONFIG" "$BUNDLE_DIR/config/hardware/$(basename "$STANDING_CONFIG")"
  # Copy the config's siblings (e.g. x2_native_profile.yaml, which the measured damping and
  # JOINT_DEFAULT sources need): without it command mode refuses to start, which is exactly
  # what Gate F below would report.
  for sibling in "$(dirname "$STANDING_CONFIG")"/*; do
    [ -f "$sibling" ] || continue
    [ "$(basename "$sibling")" = "$(basename "$STANDING_CONFIG")" ] && continue
    # The simulator rehearsal config never ships to the robot: it arms the harness
    # release and acknowledges unmeasured profiles for the simulator environment.
    [ "$(basename "$sibling")" = "x2_sim_harness.yaml" ] && { echo "  - x2_sim_harness.yaml (sim-only, excluded)"; continue; }
    echo "  + $(basename "$sibling")"
    cp -f "$sibling" "$BUNDLE_DIR/config/hardware/"
  done
  cp -f "$MODEL" "$BUNDLE_DIR/config/rl_model/$(basename "$MODEL")"
  cp -f "$TRACKING_ONNX" "$BUNDLE_DIR/config/rl_model/$(basename "$TRACKING_ONNX")"
  # Named assets are opt-in and copied only after canonical source-store containment.
  # A version-2 VAE bundle is copied as its whole closure (descriptor plus the five files it
  # names) at the declared relative paths, so the C++ resolver selects it by name and the
  # graphs can never be mistaken for runnable top-level policies. Vendor sidecars are
  # simulation-only and are rejected by the helper before any copy.
  for name in "${INCLUDE_POLICIES[@]}"; do
    # The helper refuses to overwrite an existing destination, which is right for an ordinary
    # include.  A name that matches a pinned default is the one case where the default file has to
    # go first: the operator asked for that asset by name, so the bundle must hold the included one.
    case "$REPLACED_DEFAULTS" in
      *" $name "*)
        rm -f "$BUNDLE_DIR/config/rl_model/$name.onnx"
        echo "  replacing the pinned default $name.onnx with the included asset"
        ;;
    esac
    python3 "$POLICY_ASSET_HELPER" copy --store "$SOURCE_POLICY_STORE" --name "$name" \
      --dest "$BUNDLE_DIR/config/rl_model" --hardware >/dev/null
  done
  SHIPPED_CONFIG="$BUNDLE_DIR/config/hardware/$(basename "$STANDING_CONFIG")"
  # The root-state config ships beside the standing config (the sibling copy above already takes
  # it when it lives in the same directory). A D5 selection needs it in the bundle.
  SHIPPED_ROOT_STATE_CONFIG="$BUNDLE_DIR/config/hardware/$(basename "$ROOT_STATE_CONFIG")"
  if [ -n "$D5_POLICY_LIST" ] && [ ! -f "$SHIPPED_ROOT_STATE_CONFIG" ]; then
    cp -f "$ROOT_STATE_CONFIG" "$BUNDLE_DIR/config/hardware/"
  fi

  echo "--- Gate F (fail-closed): structural check ---"
  mkdir -p "$WORK_DIR/verify"
  docker run --rm --platform linux/arm64 \
    -v "$BUNDLE_DIR:$BUNDLE_DIR:ro" \
    -v "$WORK_DIR:/workspace" \
    -v "$SCRIPT_DIR/container:/opt/cross/container:ro" \
    --user "$(id -u):$(id -g)" \
    "$IMAGE" \
    python3 /opt/cross/container/validate-config.py "$SHIPPED_CONFIG" \
    || { echo "[package] refusing to package: config validation failed" >&2; exit 1; }

  echo "--- Gate F (fail-closed): the controller's own loader, against the bundled libs ---"
  docker run --rm --platform linux/arm64 \
    -v "$BUNDLE_DIR:$BUNDLE_DIR:ro" \
    -v "$WORK_DIR:/workspace" \
    --user "$(id -u):$(id -g)" \
    -e HOME=/workspace \
    -e LD_LIBRARY_PATH="$BUNDLE_DIR/install/lib:/opt/ros/humble/lib:$BUNDLE_DIR/third_party/onnxruntime/lib" \
    "$IMAGE" \
    "$BUNDLE_DIR/install/lib/x2_rl_deploy_controller/x2_rl_deploy_controller" --check-config "$SHIPPED_CONFIG" \
    | tee "$WORK_DIR/verify/gate-f2.txt" \
    || { echo "[package] refusing to package: the controller rejected the shipped config" >&2; exit 1; }

  echo "--- Gate G (legacy standing metadata) ---"
  docker run --rm --platform linux/arm64 \
    -v "$MODEL:/workspace/verify/model.onnx:ro" \
    -v "$WORK_DIR:/workspace" \
    -v "$SCRIPT_DIR/container:/opt/cross/container:ro" \
    --user "$(id -u):$(id -g)" \
    -e HOME=/workspace \
    "$IMAGE" \
    python3 /opt/cross/container/check-adapter-metadata.py /workspace/verify/model.onnx \
      --contract velocity --dump-json /workspace/verify/adapter-metadata.json \
    || { echo "[package] refusing to package: adapter metadata check failed" >&2; exit 1; }

  # A per-policy gate used to run here: every --include-policy asset was validated with
  # --tracking-policy <name>.  The controller's only named-selection flag loads the model through
  # the tracking contract, so a velocity-family asset cannot pass it - x2_velocity_tennis.onnx
  # (112 observations, 29 actions) is refused with "tracking ONNX names must be [obs,time_step]"
  # while the same binary loads it happily through config/hardware/x2_tennis_hardware.yaml
  # ("config check: PASS", obs 112, actions 29).  The gate was therefore a family check that only
  # ever admitted tracking bundles, not an asset check, and it is removed.  A named asset is still
  # copied through package_policy_assets.py containment and is still validated by the controller
  # at launch, which fails closed before any joint command.

  README_TEMPLATE="$SCRIPT_DIR/templates/RELEASE_README.hardware.md"
  LAUNCH_TEMPLATE="$SCRIPT_DIR/templates/launch.hardware.sh"
else
  echo "--- smoke layout: models/ + config/ ---"
  mkdir -p "$BUNDLE_DIR/models"
  cp -f "$MODEL" "$BUNDLE_DIR/models/$(basename "$MODEL")"
  SHIPPED_CONFIG="$BUNDLE_DIR/config/$(basename "${POLICY_ONNX%.onnx}").smoke.yaml"
  cat > "$SHIPPED_CONFIG" <<'EOC'
# SMOKE-ONLY config for offline validation of the aarch64 bundle.
# NOT a hardware config. This file may reference simulator paths and is never used
# to command the robot. The hardware config lives in config/hardware/ of a
# --hardware release.
rl_config:
  policy:
    type: "onnx"
    device: "cpu"
    path: "./models/x2_qianghuo_dr.onnx"
  num_q: 31
  num_actions: 31
  num_obs: 164
  dt: 0.02
  seq: []
  kps: []
  kds: []
  actor_obs_seq: []
  phase:
    start_count: 0
    end_count: 2286
EOC
  README_TEMPLATE="$SCRIPT_DIR/templates/RELEASE_README.md"
  LAUNCH_TEMPLATE="$SCRIPT_DIR/templates/launch.sh"
fi

echo "--- launcher + readme ---"
cp -f "$SCRIPT_DIR/templates/env.sh" "$BUNDLE_DIR/bin/env.sh"
cp -f "$LAUNCH_TEMPLATE" "$BUNDLE_DIR/bin/launch.sh"
chmod +x "$BUNDLE_DIR/bin/"*.sh
if [ "$HARDWARE" = "1" ]; then
  # Root-state estimator (Stage A). It ships only in a hardware release, at the path
  # bin/launch.sh runs it from: bin/estimator/. The two files are copied from the repository
  # working tree, which stays the single source of truth, and the existing SHA256SUMS step
  # covers them because it hashes every file in the bundle.
  echo "--- bin/estimator (root-state estimator) ---"
  ESTIMATOR_SRC="$REPO_DIR/analysis/root_state_estimator"
  for f in root_state_kf_node.py planar_ekf.py; do
    [ -f "$ESTIMATOR_SRC/$f" ] || { echo "[package] estimator source missing: $ESTIMATOR_SRC/$f" >&2; exit 1; }
  done
  mkdir -p "$BUNDLE_DIR/bin/estimator"
  cp -f "$ESTIMATOR_SRC/root_state_kf_node.py" "$ESTIMATOR_SRC/planar_ekf.py" "$BUNDLE_DIR/bin/estimator/"
  chmod 0755 "$BUNDLE_DIR/bin/estimator/"*.py
  ls "$BUNDLE_DIR/bin/estimator/" | sed 's/^/  + /'
fi
sed -e "s|<release-id>|$RELEASE_ID|g" "$README_TEMPLATE" > "$BUNDLE_DIR/RELEASE_README.md"

echo "--- manifest + checksums ---"
mkdir -p "$WORK_DIR/verify"
docker run --rm --platform linux/arm64 \
  -v "$MODEL:/workspace/verify/model.onnx:ro" \
  -v "$WORK_DIR:/workspace" \
  -v "$SCRIPT_DIR/container:/opt/cross/container:ro" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/workspace \
  "$IMAGE" \
  python3 /opt/cross/container/dump-model-facts.py /workspace/verify/model.onnx --out /workspace/verify/model-facts.json >/dev/null

MANIFEST_MODE=()
[ "$HARDWARE" = "1" ] && MANIFEST_MODE=(--hardware) || MANIFEST_MODE=(--smoke)
MANIFEST_POLICIES=()
if [ "$HARDWARE" = "1" ]; then
  MANIFEST_POLICIES+=(--included-policy "legacy-standing:standing=$BUNDLE_DIR/config/rl_model/$(basename "$MODEL")")
  MANIFEST_POLICIES+=(--included-policy "legacy-tracking:legacy-tracking=$BUNDLE_DIR/config/rl_model/$(basename "$TRACKING_ONNX")")
  for name in "${INCLUDE_POLICIES[@]}"; do
    # A replaced default is already listed above under its role.  A second manifest entry would
    # describe one installed file twice.
    case "$REPLACED_DEFAULTS" in
      *" $name "*) echo "[package] manifest: $name is described once, under its role"; continue ;;
    esac
    # A named selection is either a version-1 single-ONNX policy, a version-2/3 VAE bundle or a
    # D5 diffusion bundle directory. Only the descriptor is the selection artifact for a bundle:
    # no component graph is a runnable policy, so recording encoder.onnx as the manifest model
    # would be a lie.
    if [ -f "$BUNDLE_DIR/config/rl_model/$name.onnx" ]; then
      artifact="$name.onnx"
    elif [ -f "$BUNDLE_DIR/config/rl_model/$name.yaml" ]; then
      artifact="$name.yaml"
    elif [ -f "$BUNDLE_DIR/config/rl_model/$name/descriptor.json" ]; then
      artifact="$name/descriptor.json"
    else
      echo "[package] included policy '$name' produced no packaged artifact" >&2; exit 1
    fi
    MANIFEST_POLICIES+=(--included-policy "named:$name=$BUNDLE_DIR/config/rl_model/$artifact")
  done
fi

env \
  X2_REPO_DIR="$REPO_DIR" \
  TARGET_ARCH="$TARGET_ARCH" TARGET_OS="$TARGET_OS" TARGET_OS_VERSION="$TARGET_OS_VERSION" \
  ROS_DISTRO="$ROS_DISTRO" \
  ONNXRUNTIME_VERSION="$ONNXRUNTIME_VERSION" ONNXRUNTIME_SHA256="$ONNXRUNTIME_SHA256" \
  IMAGE_NAME="$IMAGE_NAME" IMAGE_TAG="$IMAGE_TAG" BASE_IMAGE="$BASE_IMAGE" BASE_IMAGE_DIGEST="$BASE_IMAGE_DIGEST" \
  python3 "$SCRIPT_DIR/container/make-manifest.py" \
    --release-id "$RELEASE_ID" \
    --out "$BUNDLE_DIR/manifest.json" \
    --config "$SHIPPED_CONFIG" \
    --policy-onnx "$MODEL" \
    --aimdk-msgs-dir "$AIMDK_MSGS_DIR/interface/robot" \
    --build-facts "$WORK_DIR/build-facts.txt" \
    --model-json "$WORK_DIR/verify/model-facts.json" \
    --contract "$CONTRACT" \
    "${MANIFEST_MODE[@]}" \
    "${MANIFEST_POLICIES[@]}"

# Record the pre-build source hash and the inputs this release actually runs, when available.
{
  echo "contract=$CONTRACT"
  echo "shipped_config=${SHIPPED_CONFIG#$BUNDLE_DIR/}"
  echo "model_sha256=$(sha256sum "$MODEL" | awk '{print $1}')"
  if [ "$HARDWARE" = "1" ]; then
    echo "config_sha256=$(sha256sum "$SHIPPED_CONFIG" | awk '{print $1}')"
    echo "tracking_onnx_sha256=$(sha256sum "$TRACKING_ONNX" | awk '{print $1}')"
    # The estimator the launcher runs is a released input too, not just the models.
    for f in root_state_kf_node.py planar_ekf.py; do
      echo "estimator_${f%.py}_sha256=$(sha256sum "$BUNDLE_DIR/bin/estimator/$f" | awk '{print $1}')"
    done
    for name in "${INCLUDE_POLICIES[@]}"; do
      if [ -f "$BUNDLE_DIR/config/rl_model/$name.onnx" ]; then
        echo "named_policy_${name}_sha256=$(sha256sum "$BUNDLE_DIR/config/rl_model/$name.onnx" | awk '{print $1}')"
        [ ! -f "$BUNDLE_DIR/config/rl_model/$name.yaml" ] || echo "named_policy_${name}_sidecar_sha256=$(sha256sum "$BUNDLE_DIR/config/rl_model/$name.yaml" | awk '{print $1}')"
      elif [ -f "$BUNDLE_DIR/config/rl_model/$name/descriptor.json" ]; then
        # Re-resolve the packaged D5 bundle through the same helper that wrote it: this fails if
        # the copied descriptor or any declared asset/reference is incomplete or altered, so a
        # truncated bundle can never be recorded as shipped.
        bundle_details="$(python3 "$POLICY_ASSET_HELPER" inspect --store "$BUNDLE_DIR/config/rl_model" \
          --name "$name" --hardware)" \
          || { echo "[package] packaged D5 bundle '$name' does not re-resolve in the release store" >&2; exit 1; }
        printf '%s\n' "$bundle_details" | python3 -c "$D5_BUNDLE_VERIFY_LINES" "$name"
      else
        # Re-resolve the packaged bundle through the same helper that wrote it: this fails if
        # the copied descriptor or closure is incomplete or altered, so a truncated bundle can
        # never be recorded as shipped.
        bundle_details="$(python3 "$POLICY_ASSET_HELPER" inspect --store "$BUNDLE_DIR/config/rl_model" \
          --name "$name" --hardware)" \
          || { echo "[package] packaged VAE bundle '$name' does not re-resolve in the release store" >&2; exit 1; }
        printf '%s\n' "$bundle_details" | python3 -c "$VAE_BUNDLE_VERIFY_LINES" "$name"
      fi
    done
    # Every sibling that ships with the config (e.g. the measured native profile).
    for f in "$BUNDLE_DIR/config/hardware"/*; do
      [ -f "$f" ] || continue
      [ "$(basename "$f")" = "$(basename "$SHIPPED_CONFIG")" ] && continue
      echo "$(basename "$f")_sha256=$(sha256sum "$f" | awk '{print $1}')"
    done
  fi
} > "$BUNDLE_DIR/VERIFY.txt"

echo "--- SHA256SUMS ---"
(cd "$BUNDLE_DIR" && find . -type f -not -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)

echo "--- archive ---"
ARCHIVE_DIR="$(dirname "$BUNDLE_DIR")"
ARCHIVE="$ARCHIVE_DIR/x2-policy-${RELEASE_ID}.tar.gz"
(cd "$ARCHIVE_DIR" && tar -czf "$ARCHIVE" "x2-policy-${RELEASE_ID}")
echo "=== packaged $BUNDLE_DIR"
echo "=== archive $ARCHIVE"
if [ "$HARDWARE" = "1" ]; then
  echo "[package] NOTE: hardware release. Gate F2 reported: $(grep -m1 'command mode:' "$WORK_DIR/verify/gate-f2.txt" | sed 's/^ *//')"
  echo "[package]       Command mode still depends on the operator's own safety steps"
  echo "[package]       (harness, independent e-stop, native MC state) - see RELEASE_README.md."
else
  echo "[package] NOTE: smoke artifact, NOT for the robot."
fi
