#!/usr/bin/env bash
# launch.sh — operator entry point for a hardware controller release.
# Read-only list/check modes never query or migrate robot state.
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${X2_LAUNCH_CONFIG:-$BUNDLE_DIR/config/hardware/x2_standing_root_state.yaml}"
CONFIG_DIR="$BUNDLE_DIR/config/hardware"
POLICY_DIR="$BUNDLE_DIR/config/rl_model"
BIN="$BUNDLE_DIR/install/lib/x2_rl_deploy_controller/x2_rl_deploy_controller"
STATE_SRV=/aimdk_5Fmsgs/srv/GetSystemState
MODE=""
TRACKING_POLICY=""
CONFIG_EXPLICIT=0

# Root-state estimator (Stage A). It is started as a child of THIS shell, and it exists only
# when the selected config declares `hardware.root_state`. X2_SKIP_ROOT_STATE_ESTIMATOR=1
# launches without it; the controller then refuses a root state it cannot validate.
ROOT_STATE_TOPIC=/x2_root_state/odometry
ROOT_STATE_ESTIMATOR="$BUNDLE_DIR/bin/estimator/root_state_kf_node.py"
LOGDIR="$BUNDLE_DIR/logs"
est_pid=""
controller_pid=""
stop_requested=0
stop_status=0
cleanup_failed=0
terminal_fd_open=0
terminal_settings=""

usage() {
  cat >&2 <<EOF
Usage: $0 --list-policies [--policy-dir DIR]
       $0 --check-config [--config NAME.yaml] [--tracking-policy NAME] [--policy-dir DIR]
       $0 --observe-only [--config NAME.yaml] [--tracking-policy NAME] [--policy-dir DIR]
       $0 --hardware [--config NAME.yaml] [--tracking-policy NAME] [--policy-dir DIR]

--list-policies and --check-config are offline controller checks: they make no ROS,
DDS, robot state, or mode-migration calls.  --hardware first runs the controller's
command-ready offline preflight, then applies the existing Develop_MC / IN_READY gate.

Environment:
  X2_LAUNCH_CONFIG              config file to run (default
                                <bundle>/config/hardware/x2_standing_root_state.yaml,
                                which declares hardware.root_state and hardware.diffusion;
                                use x2_standing.yaml for the pre-D5 stand).  A config that
                                declares hardware.root_state also starts the root-state
                                estimator unless X2_SKIP_ROOT_STATE_ESTIMATOR=1.
  X2_SKIP_ROOT_STATE_ESTIMATOR  =1 launches without the root-state estimator even when the
                                config declares hardware.root_state
  X2_SKIP_MODE_CHECK            =1 skips the Develop_MC gate (unverified launch, --hardware)
  X2_SKIP_ORIN_BOOST            =1 skips the Orin clock lock (nvpmodel mode 0 + jetson_clocks)
                                that a launch applies first; both commands need root and neither
                                survives a reboot
  X2_ALLOW_NO_TERMINAL          =1 lets --hardware start without a usable /dev/tty.  The
                                controller then latches terminal_lost at once and no
                                keyboard command is accepted.  Unverified launch.

--observe-only and --hardware start the root-state estimator as a child when the config
declares hardware.root_state, wait up to 15 s for its output topic, and stop it on
interrupt.  --check-config and --list-policies start no estimator.

--hardware needs a usable controlling terminal.  The controller's keyboard is the operator
stop authority, so it latches terminal_lost when its stdin reaches EOF.  Run --hardware from
an interactive terminal, from tmux or screen, or over `ssh -t`.
EOF
}
die() { echo "launch.sh: $*" >&2; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --list-policies|--check-config|--observe-only|--hardware)
      [ -z "$MODE" ] || die "conflicting operation modes: $MODE and $1"
      MODE="${1#--}"; shift ;;
    # One configuration file drives a run: it carries the launch mode, the state source and every
    # lane parameter, so only its NAME is needed here (a path is accepted too).
    --config)
      [ "$CONFIG_EXPLICIT" = 0 ] || die "--config repeated"
      requested="${2:?--config needs a file name}"
      if [ -n "${X2_LAUNCH_CONFIG:-}" ] && [ "$X2_LAUNCH_CONFIG" != "$requested" ]; then
        die "--config $requested conflicts with X2_LAUNCH_CONFIG=$X2_LAUNCH_CONFIG"
      fi
      if [ -f "$CONFIG_DIR/$requested" ]; then
        CONFIG="$CONFIG_DIR/$requested"
      elif [ -f "$requested" ]; then
        CONFIG="$requested"
      else
        die "no configuration named '$requested' in $CONFIG_DIR"
      fi
      CONFIG_EXPLICIT=1
      shift 2 ;;
    --tracking-policy) [ -z "$TRACKING_POLICY" ] || die "--tracking-policy repeated"; TRACKING_POLICY="${2:?--tracking-policy needs a name}"; shift 2 ;;
    --policy-dir) POLICY_DIR="${2:?--policy-dir needs a directory}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument '$1'" ;;
  esac
done
[ -n "$MODE" ] || { usage; exit 2; }
[ -x "$BIN" ] || { echo "launch.sh: controller binary missing: $BIN" >&2; exit 1; }
[ -d "$POLICY_DIR" ] || { echo "launch.sh: policy directory missing: $POLICY_DIR" >&2; exit 1; }
if [ "$MODE" != list-policies ]; then [ -f "$CONFIG" ] || { echo "launch.sh: config missing: $CONFIG" >&2; exit 1; }; fi

# A relocated release must not accidentally select policies outside its recorded bundle.
canonical_policy_dir="$(cd "$POLICY_DIR" && pwd -P)"
case "$canonical_policy_dir/" in "$BUNDLE_DIR"/*) POLICY_DIR="$canonical_policy_dir" ;; *) die "--policy-dir must remain inside this release bundle" ;; esac

# The simulator lane exports RMW_IMPLEMENTATION=rmw_cyclonedds_cpp. PC2 has only Fast DDS,
# and the native HAL topics are Fast DDS, so that setting cannot work here. Refuse it when
# the CycloneDDS rmw library is genuinely absent, so a leaked sim environment does not turn
# into a confusing startup failure.
if [ "${RMW_IMPLEMENTATION:-}" = "rmw_cyclonedds_cpp" ]; then
  rmw_lib="/opt/ros/${ROS_DISTRO:-humble}/lib/librmw_cyclonedds_cpp.so"
  if [ ! -e "$rmw_lib" ]; then
    echo "launch.sh: RMW_IMPLEMENTATION=rmw_cyclonedds_cpp but $rmw_lib does not exist." >&2
    echo "  That setting belongs to the simulator lane. On PC2 run with the default RMW" >&2
    echo "  (Fast DDS), i.e. unset RMW_IMPLEMENTATION before launching." >&2
    exit 1
  fi
fi

# shellcheck disable=SC1091
source "$BUNDLE_DIR/bin/env.sh" > /dev/null
selection_args=(--policy-dir "$POLICY_DIR")
[ -n "$TRACKING_POLICY" ] && selection_args+=(--tracking-policy "$TRACKING_POLICY")

# --- Develop_MC gate (--hardware only) -------------------------------------------
query_system_state() {
  local resp
  resp="$(timeout 15 ros2 service call "$STATE_SRV" aimdk_msgs/srv/GetSystemState 2>/dev/null || true)"
  STATE="$(printf '%s' "$resp" | grep -ao "cur_state='[^']*'" | head -1 | cut -d"'" -f2)"
  STATUS="$(printf '%s' "$resp" | grep -ao "curr_status=aimdk_msgs.msg.SystemStatus(value=[0-9]*)" | head -1 | sed 's/.*value=\([0-9]*\)).*/\1/')"
}

require_develop_mc() {
  query_system_state
  if [ "$STATE" = "Develop_MC" ] && [ "$STATUS" = "1" ]; then
    echo "launch.sh: robot state Develop_MC, status IN_READY (verified)"; return 0
  fi
  if [ "$STATE" = "Develop_MC" ]; then
    echo "launch.sh: Develop_MC but status is not IN_READY (value=${STATUS:-unknown}); retry shortly." >&2; return 1
  fi
  echo "launch.sh: robot state is '${STATE:-unreachable}', migrating to Develop_MC..." >&2
  local aimdk_setup="$HOME/aimdk/install/setup.bash"
  if [ ! -f "$aimdk_setup" ]; then
    echo "launch.sh: cannot auto-migrate: $aimdk_setup missing." >&2
    echo "  Migrate manually or re-run with X2_SKIP_MODE_CHECK=1 to proceed at your own risk." >&2; return 1
  fi
  ( set +u; source /opt/ros/humble/setup.bash && source "$aimdk_setup" && timeout 150 ros2 run py_examples migrate_system_state Develop_MC >/dev/null ) \
    || { echo "launch.sh: migration to Develop_MC failed." >&2; return 1; }
  query_system_state
  if [ "$STATE" != "Develop_MC" ]; then echo "launch.sh: migration reported success but state is '${STATE:-unreachable}'." >&2; return 1; fi
  if [ "$STATUS" != "1" ]; then
    echo "launch.sh: Develop_MC but not IN_READY yet (value=${STATUS:-unknown}); waiting 5 s..." >&2; sleep 5; query_system_state
    if [ "$STATE" != "Develop_MC" ] || [ "$STATUS" != "1" ]; then
      echo "launch.sh: Develop_MC not IN_READY after retry (state='${STATE:-unreachable}', status=${STATUS:-unknown})." >&2; return 1
    fi
  fi
  echo "launch.sh: robot state Develop_MC, status IN_READY (migrated)"
}

# --- root-state estimator (Stage A, --observe-only and --hardware only) -----------
# The check is a text check on the two declared keys, not a YAML parse: the controller's own
# parser is the authority on the block, and this launcher must not become a second parser.
config_declares_root_state() {
  [ -f "$CONFIG" ] || return 1
  grep -qE '^hardware:' "$CONFIG" && grep -qE '^[[:space:]]+root_state:' "$CONFIG"
}

# The controller subscribes RELIABLE, so DDS only matches a publisher that offers RELIABLE: a
# BEST_EFFORT publisher cannot feed a RELIABLE subscriber.  (The reverse is fine, which is why
# the HAL's best-effort topics are read with best-effort subscriptions.)  `ros2 topic info -v`
# is the QoS-aware form: the plain topic list says nothing about reliability.
root_state_publisher_present() {
  local info
  info="$(timeout 5 ros2 topic info -v "$ROOT_STATE_TOPIC" 2>/dev/null || true)"
  [ -n "$info" ] || return 1
  grep -Eq 'Publisher count: [1-9]' <<<"$info" || return 1
  grep -q 'Reliability: RELIABLE' <<<"$info"
}

start_root_state_estimator() {
  config_declares_root_state || return 0
  if [ "${X2_SKIP_ROOT_STATE_ESTIMATOR:-0}" = "1" ]; then
    echo "launch.sh: root-state estimator not started (X2_SKIP_ROOT_STATE_ESTIMATOR=1)"
    return 0
  fi
  if [ ! -f "$ROOT_STATE_ESTIMATOR" ]; then
    echo "launch.sh: config declares hardware.root_state but $ROOT_STATE_ESTIMATOR is missing." >&2
    echo "launch.sh: continuing without it; the controller refuses a root state it cannot validate." >&2
    return 0
  fi
  mkdir -p "$LOGDIR"
  local log="$LOGDIR/estimator-$(date -u +%Y%m%dT%H%M%SZ).log"
  # The node keeps running while no consumer exists (the controller is still loading models),
  # and it stops 10 s after a consumer disappears.  The 300 s grace is the node's own default;
  # it is passed explicitly here so the launcher and the node cannot drift apart.
  python3 "$ROOT_STATE_ESTIMATOR" --no-subscriber-grace 300 > "$log" 2>&1 &
  est_pid=$!
  echo "launch.sh: root-state estimator started: pid $est_pid, log $log"
  local deadline=$((SECONDS + 15))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if ! kill -0 "$est_pid" 2>/dev/null; then
      local status=0
      wait "$est_pid" || status=$?
      est_pid=""
      echo "launch.sh: ERROR: the root-state estimator exited during startup (status $status): $log" >&2
      return 0
    fi
    if root_state_publisher_present; then
      echo "launch.sh: root-state estimator publishes $ROOT_STATE_TOPIC"
      return 0
    fi
    sleep 0.2
  done
  # Not fatal: the controller's own gate refuses an unusable root state, and an estimator that
  # is still waiting for its IMU or UWB source may publish later.
  echo "launch.sh: WARNING: no RELIABLE publisher on $ROOT_STATE_TOPIC after 15 s (log $log)." >&2
  echo "launch.sh: continuing: the controller refuses a root state it cannot validate." >&2
}

stop_controller() {
  [ -n "$controller_pid" ] || return 0
  local pid="$controller_pid"
  if kill -0 "$pid" 2>/dev/null; then
    kill -CONT "$pid" 2>/dev/null || true
    # Terminal Ctrl+C may already have started ROS shutdown. Do not immediately
    # send a second signal after ROS restores the child's original dispositions.
    if [ "$stop_requested" -eq 0 ]; then kill -TERM "$pid" 2>/dev/null || true; fi
    local deadline=$((SECONDS + 5))
    while kill -0 "$pid" 2>/dev/null && [ "$SECONDS" -lt "$deadline" ]; do sleep 0.1; done
    if kill -0 "$pid" 2>/dev/null; then
      echo "launch.sh: controller $pid did not stop within 5 s; sending SIGTERM (cleanup failed)" >&2
      cleanup_failed=1
      kill -TERM "$pid" 2>/dev/null || true
      deadline=$((SECONDS + 2))
      while kill -0 "$pid" 2>/dev/null && [ "$SECONDS" -lt "$deadline" ]; do sleep 0.1; done
      if kill -0 "$pid" 2>/dev/null; then
        echo "launch.sh: controller $pid still alive; sending SIGKILL" >&2
        kill -KILL "$pid" 2>/dev/null || true
        deadline=$((SECONDS + 2))
        while kill -0 "$pid" 2>/dev/null && [ "$SECONDS" -lt "$deadline" ]; do sleep 0.1; done
      fi
    fi
  fi
  if kill -0 "$pid" 2>/dev/null; then
    echo "launch.sh: controller $pid is still alive; termination unconfirmed" >&2
    cleanup_failed=1
    return 1
  fi
  wait "$pid" 2>/dev/null || true
  controller_pid=""
}

stop_estimator() {
  [ -n "$est_pid" ] || return 0
  kill -CONT "$est_pid" 2>/dev/null || true
  kill -TERM "$est_pid" 2>/dev/null || true
  for _ in 1 2 3 4 5 6; do
    kill -0 "$est_pid" 2>/dev/null || break
    sleep 0.5
  done
  if kill -0 "$est_pid" 2>/dev/null; then
    echo "launch.sh: root-state estimator did not stop within 3 s; sending SIGKILL" >&2
    cleanup_failed=1
    kill -KILL "$est_pid" 2>/dev/null || true
    local deadline=$((SECONDS + 2))
    while kill -0 "$est_pid" 2>/dev/null && [ "$SECONDS" -lt "$deadline" ]; do sleep 0.1; done
  fi
  if kill -0 "$est_pid" 2>/dev/null; then
    echo "launch.sh: estimator $est_pid is still alive; termination unconfirmed" >&2
    cleanup_failed=1
    return 1
  fi
  wait "$est_pid" 2>/dev/null || true
  est_pid=""
  return 0
}

on_signal() {
  # Trapped signals interrupt bash's wait; they do not prove that the child exited.
  # Record the request once. Cleanup waits for terminal-delivered shutdown before
  # signalling the child again, then confirms termination and reaps both children.
  [ "$stop_requested" -eq 0 ] || return 0
  stop_requested=1
  stop_status="$1"
}

on_exit() {
  local status=$?
  trap - EXIT
  trap '' INT TERM HUP
  stop_controller || cleanup_failed=1
  stop_estimator || cleanup_failed=1
  # The child is gone before this backstop changes its terminal. Restore the exact
  # saved settings, not stty sane, and retain the descriptor across terminal hangup.
  if [ "$terminal_fd_open" -eq 1 ]; then
    if [ -z "$controller_pid" ]; then
      if ! stty "$terminal_settings" <&9; then
        echo "launch.sh: failed to restore the operator terminal" >&2
        cleanup_failed=1
      fi
    fi
    exec 9<&-
  fi
  if [ "$cleanup_failed" -ne 0 ]; then status=1
  elif [ "$stop_requested" -ne 0 ]; then status="$stop_status"; fi
  exit "$status"
}

# The controller's keyboard is the operator's stop authority, and the controller latches
# `terminal_lost` on stdin EOF.  Earlier releases `exec`'d the controller, so the terminal was
# inherited.  The launcher must now stay alive as the parent of the estimator child, and a
# background command in a NON-interactive shell is given /dev/null as stdin (POSIX).  Without
# the redirection below the controller latches at once and no keyboard command is ever read.
#
# Do NOT use `set -m` instead: with job control on, the background controller lands in its own
# process group, and its first terminal read stops it with SIGTTIN.
CONTROLLER_STDIN=""
if { : </dev/tty; } 2>/dev/null; then CONTROLLER_STDIN=/dev/tty; fi

# The launcher stays alive as the parent of BOTH children (no exec): it owns the estimator's
# lifetime and reports the controller's status.  The controller is attached to the controlling
# terminal explicitly, so its keyboard survives the backgrounding above.
run_controller() {
  [ "$stop_requested" -eq 0 ] || return "$stop_status"
  if [ -n "$CONTROLLER_STDIN" ]; then
    exec 9</dev/tty
    terminal_settings="$(stty -g <&9)" || { exec 9<&-; return 1; }
    terminal_fd_open=1
    "$BIN" "$@" <"$CONTROLLER_STDIN" 9<&- &
  else
    "$BIN" "$@" </dev/null &
  fi
  controller_pid=$!
  if [ "$stop_requested" -ne 0 ]; then
    stop_controller || cleanup_failed=1
    return "$stop_status"
  fi
  local status=0
  while :; do
    status=0
    wait "$controller_pid" || status=$?
    if ! kill -0 "$controller_pid" 2>/dev/null; then
      controller_pid=""
      break
    fi
    if [ "$stop_requested" -ne 0 ]; then
      stop_controller || cleanup_failed=1
      status="$stop_status"
      break
    fi
    # An interrupted wait without a stop request must keep owning the live child.
  done
  return "$status"
}

trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap 'on_signal 129' HUP
trap on_exit EXIT

# --- Orin clock lock ("boost") ---------------------------------------------------
# nvpmodel mode 0 (MAXN_SUPER) plus jetson_clocks.  Measured on this robot 2026-10-13: one
# 20-step plan through the deployed worker fell from 93.5 ms to 50.6 ms, because the GPU then ran
# at 1170 MHz instead of about 306 MHz during the short, host-gapped plan bursts.  Neither
# command survives a reboot, so both are re-applied at every launch, before any controller or
# worker starts (the worker's TensorRT engine build also runs at the locked clock).
# Best effort by design: a host without the tools, no sudo privilege, or a failed command warns
# and the launch continues with the clocks unchanged.  X2_SKIP_ORIN_BOOST=1 skips it entirely.
apply_orin_clocks() {
  if [ "${X2_SKIP_ORIN_BOOST:-0}" = "1" ]; then
    echo "launch.sh: orin boost skipped (X2_SKIP_ORIN_BOOST=1)"
    return 0
  fi
  if [ ! -e /etc/nv_tegra_release ]; then
    echo "launch.sh: orin boost skipped (not a Jetson: no /etc/nv_tegra_release)"
    return 0
  fi
  local tool
  for tool in nvpmodel jetson_clocks; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo "launch.sh: WARNING: $tool not found; orin boost skipped" >&2
      return 0
    fi
  done
  local mode
  mode="$(nvpmodel -q 2>/dev/null | tail -1)"
  echo "launch.sh: orin boost: power mode '${mode:-unknown}' -> 0 (MAXN_SUPER), then jetson_clocks"
  if sudo -n true 2>/dev/null; then
    sudo -n nvpmodel -m 0 || echo "launch.sh: WARNING: nvpmodel -m 0 failed (continuing unlocked)" >&2
    sudo -n jetson_clocks || echo "launch.sh: WARNING: jetson_clocks failed (continuing unlocked)" >&2
  elif [ -t 0 ] || { : </dev/tty; } 2>/dev/null; then
    # Plain sudo so its own prompt reads the terminal with echo off; -S would echo the password.
    echo "launch.sh: orin boost: root is required (sudo will ask for the operator password)"
    sudo nvpmodel -m 0 || echo "launch.sh: WARNING: nvpmodel -m 0 failed or was refused (continuing unlocked)" >&2
    sudo jetson_clocks || echo "launch.sh: WARNING: jetson_clocks failed or was refused (continuing unlocked)" >&2
  else
    echo "launch.sh: WARNING: orin boost skipped: root is required and no terminal is available." >&2
    echo "launch.sh: WARNING: run  sudo nvpmodel -m 0 && sudo jetson_clocks  once per boot." >&2
    return 0
  fi
  # Report what is actually in effect, from sysfs (readable without root).
  local gpu_min gpu_max cpu_min cpu_gov
  gpu_min="$(cat /sys/class/devfreq/17000000.gpu/min_freq 2>/dev/null || echo '?')"
  gpu_max="$(cat /sys/class/devfreq/17000000.gpu/max_freq 2>/dev/null || echo '?')"
  cpu_min="$(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_min_freq 2>/dev/null || echo '?')"
  cpu_gov="$(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor 2>/dev/null || echo '?')"
  echo "launch.sh: orin boost: gpu ${gpu_min}-${gpu_max} Hz, cpu policy0 min ${cpu_min} Hz, governor ${cpu_gov}"
  if [ "$gpu_min" != "$gpu_max" ]; then
    echo "launch.sh: WARNING: gpu min and max differ, so the clock lock did not take effect." >&2
  fi
  return 0
}

case "$MODE" in
  list-policies) exec "$BIN" --list-policies --policy-dir "$POLICY_DIR" ;;
  check-config) exec "$BIN" --check-config "$CONFIG" --launch-mode hardware "${selection_args[@]}" ;;
  observe-only)
    apply_orin_clocks
    start_root_state_estimator
    [ "$stop_requested" -eq 0 ] || exit "$stop_status"
    status=0
    run_controller --observe-only "$CONFIG" "${selection_args[@]}" || status=$?
    exit "$status"
    ;;
  hardware)
    # Refuse before any robot service query or migration.  A controller without a terminal
    # cannot be commanded and latches immediately, so this is a launch fault, not a warning.
    if [ -z "$CONTROLLER_STDIN" ]; then
      if [ "${X2_ALLOW_NO_TERMINAL:-0}" != "1" ]; then
        cat >&2 <<'NO_TTY'
launch.sh: refusing --hardware: no usable /dev/tty.
launch.sh: the controller's keyboard is the operator stop authority, and the controller
launch.sh: latches terminal_lost when its stdin reaches EOF.  Run --hardware inside
launch.sh: tmux or screen, or over an interactive `ssh -t` session.
launch.sh: set X2_ALLOW_NO_TERMINAL=1 to launch anyway (unverified, no keyboard).
NO_TTY
        exit 2
      fi
      echo "launch.sh: WARNING: no usable /dev/tty (X2_ALLOW_NO_TERMINAL=1); the controller will latch terminal_lost" >&2
    fi
    # This is deliberately before every robot service query/migration. It validates the
    # actual selected bytes and command gate but does not claim the policy is safe to run.
    apply_orin_clocks
    "$BIN" --check-config "$CONFIG" --require-command-ready "${selection_args[@]}"
    if [ "${X2_SKIP_MODE_CHECK:-0}" != "1" ]; then require_develop_mc || exit 1
    else echo "launch.sh: WARNING: skipping Develop_MC gate (X2_SKIP_MODE_CHECK=1)" >&2; fi
    start_root_state_estimator
    [ "$stop_requested" -eq 0 ] || exit "$stop_status"
    status=0
    run_controller --hardware "$CONFIG" "${selection_args[@]}" || status=$?
    exit "$status"
    ;;
esac
