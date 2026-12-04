#!/usr/bin/env bash
# build_controller.sh — compile the X2 RL deploy controller for one lane.
#
#   ./build_controller.sh sim      x86-64 controller for the MuJoCo harness lane
#   ./build_controller.sh robot    aarch64 release bundle for the real robot (PC2)
#
# The same source tree serves both lanes (sim2sim unification Stage S5: one
# controller). "sim" builds it inside the x2-humble container so it matches the
# ROS 2 Humble ABI of the prebuilt simulator; "robot" cross-builds it as a native
# aarch64 binary under QEMU and gates + packages a hardware release bundle.
#
# Usage:
#   ./build_controller.sh <sim|robot> [options]
#
# Options:
#   --release-id NAME   robot: release bundle name (default: package.sh auto id,
#                       <date>-<commit><dirty>-<model8>)
#   --jobs N            robot: parallel make jobs inside the emulated build
#                       (default: min(nproc/2, 16))
#   --include-policy N  robot: include one named policy in the release — a version-1
#                       <N>.onnx with its optional .yaml sidecar; repeat to include
#                       several (never discovers all models).  A VAE or diffusion
#                       bundle is refused: those lanes were removed.
#   --test              compile and run the hardware logic unit tests first
#                       (host x86-64, no container, no QEMU — seconds)
#   --clean             robot: delete the cross workspace and rebuild everything.  Needed only when
#                       the tree cannot be trusted: a file whose content changed but whose mtime did
#                       not, or a file removed from the package (CMake's install step copies but
#                       never deletes).  Without it, make and CMake decide what to recompile.
#   --package-only      robot: skip the build stage and repackage the existing install tree.  Use
#                       this after a packaging or gate failure: it needs no compile.
#   -h, --help          this message
#
# Artifacts:
#   sim    <container>~/ws/install/x2_rl_deploy_controller/lib/x2_rl_deploy_controller/x2_rl_deploy_controller
#   robot  dist-aarch64/x2-policy-<id>/ and dist-aarch64/x2-policy-<id>.tar.gz
#          (hand the .tar.gz to ./deploy_controller.sh)
set -euo pipefail

# Docker's socket belongs to the `docker` group and a login session can predate your
# membership in it, so `docker` fails with "permission denied" even though the group
# lists you. Re-run inside the docker group (same trick as x2-dev.sh).
if [ -z "${X2_DOCKER_REEXEC:-}" ] && ! docker info >/dev/null 2>&1 && sg docker -c true >/dev/null 2>&1; then
  export X2_DOCKER_REEXEC=1
  exec sg docker -c "$(printf '%q ' "$0" "$@")"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$SCRIPT_DIR"
CONTROLLER_REL="x2_controller/x2_rl_deploy_controller"
CONTROLLER_DIR="$REPO_DIR/$CONTROLLER_REL"

DIST_DIR="${X2_DIST_DIR:-$REPO_DIR/dist-aarch64}"
X2_DEV="$REPO_DIR/x2-dev.sh"
CROSS_DIR="$REPO_DIR/cross-aarch64"

# Container layout: x2-dev.sh mounts $HOST_MOUNT (default ~/projects) at /work.
HOST_MOUNT="${X2_HOST_MOUNT:-$HOME/projects}"
CONTAINER_MOUNT=/work
CONTAINER_REL="$(realpath --relative-to="$HOST_MOUNT" "$CONTROLLER_DIR" 2>/dev/null || echo "")"
case "$CONTAINER_REL" in
  ""|..*)
    echo "error: $CONTROLLER_DIR is not inside $HOST_MOUNT, so it has no path inside the container." >&2
    echo "       Move the checkout under $HOST_MOUNT or set X2_HOST_MOUNT to the mounted directory." >&2
    exit 1 ;;
esac
CONTAINER_DIR="$CONTAINER_MOUNT/$CONTAINER_REL"

# Vendor sources the sim build needs (README.md §2): the simulator's monitor
# plugin and the controller's system-state service live in different copies.
AIMDK_SDK_DIR="$CONTAINER_MOUNT/x2_references/aimdk-aarch64-artifacts/extra/x2_rl_deploy/aimdk_msgs"
AIMDK_FULL_DIR="$CONTAINER_MOUNT/x2_references/aimdk-aarch64-artifacts/src/aimdk_msgs"

TARGET=""
RELEASE_ID=""
JOBS=""
RUN_TESTS=0
INCLUDE_POLICIES=()
CLEAN=0
PACKAGE_ONLY=0

usage() { sed -n '2,/^set -euo pipefail$/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

die() { echo "error: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    sim|robot)        TARGET="$1"; shift ;;
    --release-id)     RELEASE_ID="${2:?--release-id needs a name}"; shift 2 ;;
    --jobs)           JOBS="${2:?--jobs needs a number}"; shift 2 ;;
    --include-policy) INCLUDE_POLICIES+=("${2:?--include-policy needs a name}"); shift 2 ;;
    --test)           RUN_TESTS=1; shift ;;
    --clean)          CLEAN=1; shift ;;
    --package-only)   PACKAGE_ONLY=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *) die "unknown argument '$1' (try: $0 --help)" ;;
  esac
done

[ -n "$TARGET" ] || { usage >&2; exit 2; }
[ -d "$CONTROLLER_DIR" ] || die "controller source not found: $CONTROLLER_DIR"

# ---------------------------------------------------------------- unit tests ----
# The cross build runs with -DBUILD_TESTING=OFF, so the tests are built here on
# the host instead (Eigen3 + yaml-cpp are enough; no ROS, no ONNX Runtime).
# The source list is taken from the test target in CMakeLists.txt, not from
# src/*.cc: record_controller_run.cc is a ROS node that needs aimdk_msgs headers
# and is deliberately not part of the unit-test target.  The parser resolves the
# named source groups, so a target may be declared with either add_executable()
# or the x2_add_test() helper.
# The host test set.  Every target here is built from its own source list and must
# pass; a target that is registered only with add_test() would otherwise never run
# on the host, so R7's family-host gate would exist on paper and nowhere else.
# ROS-FREE TARGETS ONLY: this set is compiled with g++ and Eigen/yaml-cpp, with no ROS
# include path and no ROS library, so a suite that subscribes through rclcpp cannot be
# listed here however useful it would be - x2_ball_observation_provider_tests and
# x2_mocap_ball_provider_tests are ctest-registered and run in the colcon build instead.
HOST_TEST_TARGETS="x2_hardware_logic_tests x2_policy_family_host_tests x2_joint_history_tests \
 x2_ball_sample_store_tests x2_mocap_ball_adapter_tests x2_tennis_frame_tests \
 x2_twist_command_source_tests x2_command_path_tests"

test_sources() {
  python3 "$CONTROLLER_DIR/tools/cmake_target_sources.py" \
    --cmake "$CONTROLLER_DIR/CMakeLists.txt" --target "$1" | tr '\n' ' '
}

run_one_host_test() {
  local target="$1" sources out
  sources="$(test_sources "$target")"
  [ -n "$sources" ] || die "could not read the sources of $target from $CONTROLLER_DIR/CMakeLists.txt"
  out="${TMPDIR:-/tmp}/$target"
  echo "[test] compiling $target (host x86-64)"
  ( cd "$CONTROLLER_DIR" && g++ -std=c++17 -O1 -I include -I /usr/include/eigen3 \
      $sources -lyaml-cpp -o "$out" ) || die "$target failed to compile"
  echo "[test] running $target"
  # From the package directory, so a fixture a suite defaults to (the mocap adapter's captured
  # payload) is reachable without the caller having to pass it or to stand in this directory.
  ( cd "$CONTROLLER_DIR" && "$out" ) || die "$target failed"
}

run_unit_tests() {
  command -v g++ >/dev/null || die "--test needs g++ on the host"
  command -v python3 >/dev/null || die "--test needs python3 to read the test sources"
  [ -d /usr/include/eigen3 ] || die "--test needs Eigen3 headers (/usr/include/eigen3)"
  local target
  for target in $HOST_TEST_TARGETS; do
    run_one_host_test "$target"
  done
}

# ---------------------------------------------------------------------- sim ----
build_sim() {
  [ -x "$X2_DEV" ] || die "missing $X2_DEV"
  docker inspect -f '{{.State.Running}}' "${X2_CONTAINER:-x2-humble}" 2>/dev/null | grep -q true \
    || die "container '${X2_CONTAINER:-x2-humble}' is not running — start it with: $X2_DEV login"

  # One single-argument command (x2-dev.sh run takes the whole command as $1).
  local cmd
  cmd=$(cat <<EOF
set -e
if [ ! -d ~/union_aimdk_msgs ]; then
  echo "[sim] building the aimdk_msgs union (simulator monitor + GetSystemState)"
  rm -rf ~/union_aimdk_msgs
  cp -a $AIMDK_FULL_DIR ~/union_aimdk_msgs
  cp -a $AIMDK_SDK_DIR/interface/robot/hds ~/union_aimdk_msgs/interface/robot/
fi
for f in ~/ws/install/aimdk_msgs/include/aimdk_msgs/aimdk_msgs/srv/get_system_state.hpp \\
         ~/ws/install/aimdk_msgs/include/aimdk_msgs/aimdk_msgs/msg/process_info.hpp; do
  [ -f "\$f" ] || echo "[sim] warning: \$f missing (workspace not built yet)"
done
mkdir -p ~/ws
cd ~/ws
source /opt/ros/humble/setup.bash
colcon build --cmake-clean-cache --paths ~/union_aimdk_msgs $CONTAINER_DIR
built_source="\$(sed -n 's|^x2_rl_deploy_controller_SOURCE_DIR:STATIC=||p' \\
  ~/ws/build/x2_rl_deploy_controller/CMakeCache.txt)"
[ "\$built_source" = "$CONTAINER_DIR" ] || {
  echo "error: controller build source mismatch: \$built_source (expected $CONTAINER_DIR)" >&2
  exit 1
}
EOF
)

  echo "[sim] building x86-64 controller in the x2-humble container"
  echo "[sim] source: $CONTAINER_DIR"
  "$X2_DEV" run "$cmd"

  local bin="~/ws/install/x2_rl_deploy_controller/lib/x2_rl_deploy_controller/x2_rl_deploy_controller"
  echo "[sim] build finished (inside the container): $bin"
  echo "[sim] check it:  $X2_DEV run 'source /opt/ros/humble/setup.bash && source ~/ws/install/setup.bash && $bin --check-config $CONTAINER_DIR/config/hardware/x2_sim_harness.yaml'"
  echo "[sim] run the lane: ./start_harness.sh (host) then ./start_controller.sh (container)"
}

# -------------------------------------------------------------------- robot ----
build_robot() {
  [ -x "$CROSS_DIR/build.sh" ] || die "missing $CROSS_DIR/build.sh"
  local -a jobs=()
  if [ -n "$JOBS" ]; then jobs=(env "X2_BUILD_JOBS=$JOBS"); fi

  if [ "$PACKAGE_ONLY" = 1 ]; then
    echo "[robot] --package-only: repackaging the existing install tree, no compile"
    [ -x "$REPO_DIR/.cross-aarch64/workspace/install/lib/x2_rl_deploy_controller/x2_rl_deploy_controller" ] \
      || die "--package-only needs a built install tree; run once without it"
  else
    echo "[robot] cross-building aarch64 (QEMU emulation).  A clean rebuild takes ~15 min."
    echo "[robot] Unchanged sources reuse the previous build; a changed file rebuilds its objects only."
    local -a build_args=()
    [ "$CLEAN" = 1 ] && build_args+=(--clean)
    "${jobs[@]}" "$CROSS_DIR/build.sh" "${build_args[@]+"${build_args[@]}"}"
  fi

  echo "[robot] packaging + gating the hardware release"
  local -a pkg=(--hardware)
  [ -n "$RELEASE_ID" ] && pkg+=(--release-id "$RELEASE_ID")
  local policy
  for policy in "${INCLUDE_POLICIES[@]}"; do pkg+=(--include-policy "$policy"); done
  "$CROSS_DIR/package.sh" "${pkg[@]}"

  local bundle id
  id="${RELEASE_ID:-}"
  if [ -z "$id" ]; then
    bundle="$(ls -1dt "$DIST_DIR"/x2-policy-* 2>/dev/null | grep -v '\.tar\.gz$' | head -1 || true)"
  else
    bundle="$DIST_DIR/x2-policy-$id"
  fi
  if [ -z "$bundle" ] || [ ! -d "$bundle" ]; then die "no bundle found in $DIST_DIR"; fi

  echo
  echo "[robot] bundle:  $bundle"
  echo "[robot] archive: $bundle.tar.gz"
  echo "[robot] deploy with: ./deploy_controller.sh --release $(basename "$bundle")"
  echo "[robot] or on the robot itself:"
  echo "        cd <release> && ./bin/launch.sh --observe-only   # sensors + policy, no publishers"
  echo "        cd <release> && ./bin/launch.sh --hardware       # Develop_MC gate, then commands"
}

case "$TARGET" in
  sim)
    if [ -n "$RELEASE_ID" ]; then die "--release-id is robot-only"; fi
    if [ -n "$JOBS" ]; then die "--jobs is robot-only"; fi
    [ "${#INCLUDE_POLICIES[@]}" -eq 0 ] || die "--include-policy is robot-only"
    [ "$CLEAN" = 0 ] || die "--clean is robot-only"
    [ "$PACKAGE_ONLY" = 0 ] || die "--package-only is robot-only"
    if [ "$RUN_TESTS" = 1 ]; then run_unit_tests; fi
    build_sim
    ;;
  robot)
    if [ "$RUN_TESTS" = 1 ]; then run_unit_tests; fi
    build_robot
    ;;
esac
