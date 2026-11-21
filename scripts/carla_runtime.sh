#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

# Generic source-CARLA headless runtime.
#
# The first five arguments define one runtime tuple:
#   ROOT ACTION RPC_PORT CARLA_GPU RUN_DIR
#
# The default paths describe the pinned Track-10 installation, but every path
# can be replaced explicitly with an environment variable.  No packaged
# binary, global Vulkan loader, dummy SDL driver, or guessed Python path is
# selected implicitly.

usage() {
  cat >&2 <<'EOF'
usage: carla_runtime.sh ROOT start|stop|status|smoke RPC_PORT GPU RUN_DIR

Optional explicit path overrides:
  CARLA_ENGINE_PATH       UE4Editor executable
  CARLA_PROJECT_PATH      .uproject file
  CARLA_ROOT_PATH         CARLA installation root used for runtime variables
  CARLA_WRAPPER_PATH      source CarlaUE4.sh wrapper checked for -game
  CARLA_PYTHON            pinned Python executable
  CARLA_PYTHON_EGG        CARLA Python egg
  CARLA_PYTHON_ROOT       CARLA PythonAPI/carla directory
  CARLA_VULKAN_ROOT       task-local Vulkan loader directory
  CARLA_VULKAN_ICD        NVIDIA ICD JSON (defaults below CARLA_VULKAN_ROOT)
  CARLA_XVFB              Xvfb executable
  CARLA_STARTUP_TIMEOUT_SECONDS (default: 240; CARLA cold-cache startup only)
  CARLA_RPC_PROBE_TIMEOUT_SECONDS (default: 5; one API probe)
  CARLA_DISPLAY_NUM       deterministic X display override
  CARLA_PYTHONPATH_EXTRA  task-specific Python paths appended to CARLA paths
EOF
  exit 2
}

[[ $# -eq 5 ]] || usage

die() {
  echo "HEADLESS_CARLA_ERROR: $*" >&2
  exit 2
}

canonical_uint() {
  local value=$1 max=$2 normalized
  [[ "$value" =~ ^[0-9]+$ ]] || return 1
  normalized=$value
  while [[ "${#normalized}" -gt 1 && "${normalized:0:1}" == 0 ]]; do
    normalized=${normalized:1}
  done
  [[ "${#normalized}" -le "${#max}" ]] || return 1
  (( 10#$normalized >= 1 && 10#$normalized <= max )) || return 1
  printf '%s' "$normalized"
}

ROOT_ARG=${1:?root}
ROOT=$(realpath "$ROOT_ARG" 2>/dev/null) || die "invalid task root: $ROOT_ARG"
ACTION=${2:?action}
PORT=${3:?rpc port}
GPU=${4:?carla gpu}
RUN_ARG=${5:?run directory}

case "$RUN_ARG" in
  /*) RUN=$(realpath -m "$RUN_ARG" 2>/dev/null) || die "invalid run directory: $RUN_ARG" ;;
  *) RUN=$(realpath -m "$ROOT/$RUN_ARG" 2>/dev/null) || die "invalid run directory: $RUN_ARG" ;;
esac

ENGINE=${CARLA_ENGINE_PATH:-$ROOT/third_party/runtime/carla/source/UnrealEngine_4.26/Engine/Binaries/Linux/UE4Editor}
PROJECT=${CARLA_PROJECT_PATH:-$ROOT/third_party/runtime/carla/source/CARLA_0.9.15/Unreal/CarlaUE4/CarlaUE4.uproject}
CARLA_ROOT_PATH=${CARLA_ROOT_PATH:-$ROOT/third_party/runtime/carla/source/CARLA_0.9.15}
CARLA_WRAPPER_PATH=${CARLA_WRAPPER_PATH:-$CARLA_ROOT_PATH/CarlaUE4.sh}
PY=${CARLA_PYTHON:-$ROOT/env/uniad-py38/bin/python}
if [[ ! -x "$PY" && -z "${CARLA_PYTHON:-}" ]]; then
  COMMON_GIT=$(git -C "$ROOT" rev-parse --git-common-dir 2>/dev/null || true)
  if [[ -n "$COMMON_GIT" ]]; then
    COMMON_ROOT=$(cd "$(dirname "$COMMON_GIT")" && pwd)
    CANDIDATE="$COMMON_ROOT/env/uniad-py38/bin/python"
    if [[ -x "$CANDIDATE" ]]; then
      PY="$CANDIDATE"
    fi
  fi
fi
source "$ROOT/scripts/carla_python_env.sh"
VULKAN_ROOT=${CARLA_VULKAN_ROOT:-$ROOT/third_party/runtime/carla/deps/vulkan-loader-jammy-1.3.204.1-2}
VULKAN_ICD=${CARLA_VULKAN_ICD:-$VULKAN_ROOT/icd/nvidia-570.153.02.json}
XVFB=${CARLA_XVFB:-/usr/bin/Xvfb}
STARTUP_TIMEOUT_SECONDS=${CARLA_STARTUP_TIMEOUT_SECONDS:-240}
RPC_PROBE_TIMEOUT_SECONDS=${CARLA_RPC_PROBE_TIMEOUT_SECONDS:-5}
PORT_VALID=0
if PORT_CANONICAL=$(canonical_uint "$PORT" 65535); then
  PORT=$PORT_CANONICAL
  PORT_VALID=1
fi
if [[ -n "${CARLA_DISPLAY_NUM:-}" ]]; then
  DISPLAY_NUM=$CARLA_DISPLAY_NUM
elif (( PORT_VALID )); then
  # Keep the historical display range while protecting against malformed
  # arithmetic input.  A root-level lock below prevents modulo collisions.
  DISPLAY_NUM=$((100 + 10#$PORT % 9000))
else
  DISPLAY_NUM=0
fi
if DISPLAY_CANONICAL=$(canonical_uint "$DISPLAY_NUM" 65535); then
  DISPLAY_NUM=$DISPLAY_CANONICAL
else
  DISPLAY_NUM=0
fi
if TIMEOUT_CANONICAL=$(canonical_uint "$STARTUP_TIMEOUT_SECONDS" 2147483647); then
  STARTUP_TIMEOUT_SECONDS=$TIMEOUT_CANONICAL
else
  STARTUP_TIMEOUT_SECONDS=0
fi
if PROBE_TIMEOUT_CANONICAL=$(canonical_uint "$RPC_PROBE_TIMEOUT_SECONDS" 600); then
  RPC_PROBE_TIMEOUT_SECONDS=$PROBE_TIMEOUT_CANONICAL
else
  RPC_PROBE_TIMEOUT_SECONDS=0
fi
DISPLAY_VALUE=":$DISPLAY_NUM"
CARLA_PYTHONPATH_EXTRA=${CARLA_PYTHONPATH_EXTRA:-}

# The display is global to the host while the run directory is not.  This
# lock closes the otherwise possible collision when two ports map to one
# historical display number (PORT modulo 9000).
DISPLAY_LOCK_ROOT="$ROOT/state/carla_display/.carla-display-${DISPLAY_NUM}.lock"
DISPLAY_LOCK_OWNER="$DISPLAY_LOCK_ROOT/owner"
STABLE_CARLA_IDENTITY_FILE="$DISPLAY_LOCK_ROOT/carla.pid.identity"
STABLE_XVFB_IDENTITY_FILE="$DISPLAY_LOCK_ROOT/xvfb.pid.identity"
DISPLAY_LOCK_ACQUIRED=0
STARTUP_ACTIVE=0
STARTUP_ARTIFACTS_TOUCHED=0
RUNTIME_LOCK_ACQUIRED=0

PIDFILE="$RUN/carla.pid"
XVFB_PIDFILE="$RUN/xvfb.pid"
PID_IDENTITY_FILE="$RUN/carla.pid.identity"
XVFB_IDENTITY_FILE="$RUN/xvfb.pid.identity"
TUPLE_FILE="$RUN/runtime_tuple_v1.json"
LOCKDIR="$RUN/.carla-runtime.lock"
LOCK_OWNER="$LOCKDIR/owner"
LOG="$RUN/logs/carla.log"
XVFB_LOG="$RUN/logs/xvfb.log"

SELF=$(realpath "$0" 2>/dev/null) || die "cannot resolve runtime script: $0"

validate_common() {
  [[ "$ROOT" == /* && -d "$ROOT" ]] || die "invalid task root: $ROOT"
  (( PORT_VALID )) || die "invalid RPC port: $PORT"
  [[ "$GPU" =~ ^[0-9]+$ ]] || die "invalid CARLA GPU: $GPU"
  [[ "$DISPLAY_NUM" != 0 ]] || die "invalid display number"
  [[ "$STARTUP_TIMEOUT_SECONDS" != 0 ]] || die "invalid startup timeout"
  [[ "$RPC_PROBE_TIMEOUT_SECONDS" != 0 ]] || die "invalid RPC probe timeout"
  case "$RUN" in
    "$ROOT"/*) ;;
    *) die "run directory must be inside task root: run=$RUN root=$ROOT" ;;
  esac
  [[ "$RUN" != "$ROOT" ]] || die "run directory must not equal task root: $RUN"
  [[ -x "$PY" ]] || die "missing pinned Python: $PY"
}

validate_start_paths() {
  for path_name in ENGINE PROJECT CARLA_ROOT_PATH CARLA_WRAPPER_PATH PY CARLA_EGG CARLA_PY_ROOT VULKAN_ROOT VULKAN_ICD XVFB; do
    path_value=${!path_name}
    [[ "$path_value" == /* ]] || die "$path_name must be an absolute path: $path_value"
  done
  [[ -x "$ENGINE" ]] || die "missing UE4Editor: $ENGINE"
  [[ -f "$PROJECT" ]] || die "missing CARLA project: $PROJECT"
  [[ -f "$CARLA_EGG" ]] || die "missing CARLA Python egg: $CARLA_EGG"
  [[ -d "$CARLA_PY_ROOT" ]] || die "missing CARLA Python root: $CARLA_PY_ROOT"
  [[ -d "$VULKAN_ROOT/root/usr/lib/x86_64-linux-gnu" ]] \
    || die "missing task-local Vulkan loader directory: $VULKAN_ROOT/root/usr/lib/x86_64-linux-gnu"
  [[ -d "$VULKAN_ROOT/nvidia-lib" ]] \
    || die "missing task-local NVIDIA library directory: $VULKAN_ROOT/nvidia-lib"
  [[ -x "$XVFB" ]] || die "missing fixed Xvfb executable: $XVFB"
  [[ -f "$VULKAN_ICD" ]] || die "missing explicit Vulkan ICD: $VULKAN_ICD"
  [[ -f "$CARLA_WRAPPER_PATH" ]] || die "missing source CARLA wrapper: $CARLA_WRAPPER_PATH"
  grep -Eq '(^|[[:space:]])-game([[:space:]]|$)' "$CARLA_WRAPPER_PATH" \
    || die "source CARLA wrapper is missing -game"
}

pid_running() {
  local pid=$1 state
  kill -0 "$pid" 2>/dev/null || return 1
  state=$(ps -o stat= -p "$pid" 2>/dev/null | tr -d '[:space:]') || return 1
  [[ -n "$state" && "$state" != Z* ]]
}

pid_cmdline() {
  local pid=$1
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  tr '\0' ' ' < "/proc/$pid/cmdline"
}

proc_starttime() {
  # /proc/<pid>/stat field 22 is the process start tick.  Removing the
  # variable-width "pid (comm)" prefix first keeps this correct when the
  # command name contains spaces or parentheses.
  local pid=$1 stat rest
  stat=$(cat "/proc/$pid/stat" 2>/dev/null) || return 1
  rest=${stat#*) }
  [[ "$rest" != "$stat" ]] || return 1
  set -- $rest
  [[ $# -ge 20 ]] || return 1
  printf '%s' "${20}"
}

identity_file_for_kind() {
  case "$1" in
    carla) printf '%s' "$PID_IDENTITY_FILE" ;;
    xvfb) printf '%s' "$XVFB_IDENTITY_FILE" ;;
    *) return 1 ;;
  esac
}

stable_identity_file_for_kind() {
  case "$1" in
    carla) printf '%s' "$STABLE_CARLA_IDENTITY_FILE" ;;
    xvfb) printf '%s' "$STABLE_XVFB_IDENTITY_FILE" ;;
    *) return 1 ;;
  esac
}

record_pid_identity() {
  local pid=$1 kind=$2 file stable start owner
  file=$(identity_file_for_kind "$kind") || die "unknown process kind: $kind"
  stable=$(stable_identity_file_for_kind "$kind") || die "unknown process kind: $kind"
  [[ -f "$DISPLAY_LOCK_OWNER" ]] || die "display lock owner missing before PID record"
  owner=$(<"$DISPLAY_LOCK_OWNER")
  [[ "$owner" == "$RUN" ]] || die "display lock owner changed before PID record"
  start=$(proc_starttime "$pid") || die "cannot read process start time: pid=$pid kind=$kind"
  # The display lock lives in project state, outside a movable experiment run.
  # Write it first so an interrupted run-directory write still has ownership proof.
  printf 'pid=%s\nstarttime=%s\n' "$pid" "$start" > "$stable"
  chmod 600 "$stable"
  printf 'pid=%s\nstarttime=%s\n' "$pid" "$start" > "$file"
  chmod 600 "$file"
}

pid_identity_matches() {
  local pid=$1 kind=$2 file stable source recorded_pid recorded_start current_start found=0
  file=$(identity_file_for_kind "$kind") || return 1
  stable=$(stable_identity_file_for_kind "$kind") || return 1
  current_start=$(proc_starttime "$pid") || return 1
  for source in "$file" "$stable"; do
    [[ -e "$source" ]] || continue
    [[ -s "$source" ]] || return 1
    recorded_pid=$(sed -n 's/^pid=//p' "$source")
    recorded_start=$(sed -n 's/^starttime=//p' "$source")
    [[ "$recorded_pid" == "$pid" && "$recorded_start" =~ ^[0-9]+$ ]] || return 1
    [[ "$current_start" == "$recorded_start" ]] || return 1
    if [[ "$source" == "$stable" ]]; then
      [[ -f "$DISPLAY_LOCK_OWNER" ]] || return 1
      [[ "$(<"$DISPLAY_LOCK_OWNER")" == "$RUN" ]] || return 1
    fi
    found=1
  done
  (( found ))
}

pid_owned() {
  local pid=$1 kind=$2 cmd
  cmd=$(pid_cmdline "$pid") || return 1
  case "$kind" in
    carla)
      [[ "$cmd" == *"$ENGINE"* ]] \
        && [[ "$cmd" == *"$PROJECT"* ]] \
        && [[ "$cmd" == *"-carla-rpc-port=$PORT"* ]] \
        && pid_identity_matches "$pid" "$kind"
      ;;
    xvfb)
      [[ "$cmd" == *"$XVFB"* ]] && [[ "$cmd" == *"$DISPLAY_VALUE"* ]] \
        && pid_identity_matches "$pid" "$kind"
      ;;
    *) return 1 ;;
  esac
}

owned_pid_source() {
  local file=$1 kind=$2 stable
  if [[ -e "$file" ]]; then
    [[ -s "$file" ]] || die "empty PID file: $file"
    printf '%s' "$file"
    return
  fi
  stable=$(stable_identity_file_for_kind "$kind") || die "unknown process kind: $kind"
  if [[ -e "$stable" ]]; then
    [[ -s "$stable" ]] || die "empty stable PID identity: $stable"
    [[ -f "$DISPLAY_LOCK_OWNER" && "$(<"$DISPLAY_LOCK_OWNER")" == "$RUN" ]] \
      || die "stable PID identity lacks the matching display lock owner"
    printf '%s' "$stable"
  fi
}

pid_from_source() {
  local source=$1 kind=$2
  if [[ "$source" == "$(stable_identity_file_for_kind "$kind")" ]]; then
    sed -n 's/^pid=//p' "$source"
  else
    cat "$source"
  fi
}

pidfile_live_owned() {
  local file=$1 kind=$2 pid
  [[ -s "$file" ]] || return 1
  pid=$(<"$file")
  [[ "$pid" =~ ^[0-9]+$ ]] || die "invalid PID file: $file"
  pid_running "$pid" || return 1
  pid_owned "$pid" "$kind" || die "PID ownership mismatch: file=$file pid=$pid kind=$kind"
}

port_free() {
  "$PY" - "$1" <<'PY'
import socket
import sys
port = int(sys.argv[1])
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    sock.bind(('127.0.0.1', port))
except OSError:
    raise SystemExit(1)
finally:
    sock.close()
PY
}

signal_owned_pid() {
  local pid=$1 signal=$2 pgid
  pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]' || true)
  [[ -n "$pgid" ]] || return 1
  if [[ "$pgid" == "$pid" ]]; then
    kill "$signal" -- "-$pid" 2>/dev/null || true
  else
    # setsid normally gives us a private group.  If an explicitly verified
    # process is not its own group leader, signal only that process.
    kill "$signal" "$pid" 2>/dev/null || true
  fi
}

stop_owned_pidfile() {
  local file=$1 kind=$2 pid source stable
  source=$(owned_pid_source "$file" "$kind")
  [[ -n "$source" ]] || return 0
  stable=$(stable_identity_file_for_kind "$kind") || die "unknown process kind: $kind"
  pid=$(pid_from_source "$source" "$kind")
  [[ "$pid" =~ ^[0-9]+$ ]] || die "invalid owned PID source: $source"
  if pid_running "$pid"; then
    pid_owned "$pid" "$kind" || die "PID ownership mismatch; refusing to kill pid=$pid source=$source"
    signal_owned_pid "$pid" TERM || die "cannot inspect process group for pid=$pid"
    for _ in $(seq 1 20); do
      pid_running "$pid" || break
      sleep 1
    done
    if pid_running "$pid"; then
      pid_owned "$pid" "$kind" || die "PID identity changed during stop: pid=$pid"
      signal_owned_pid "$pid" KILL || die "cannot inspect process group for pid=$pid"
      for _ in $(seq 1 5); do
        pid_running "$pid" || break
        sleep 1
      done
    fi
    if pid_running "$pid"; then
      # Check if the process is a zombie or already dead but PID file remains.
      # This can happen when UE4 crashes (SIGSEGV) and the CrashReportClient
      # runs briefly in the same PID before exiting.
      local state
      state=$(ps -o stat= -p "$pid" 2>/dev/null | tr -d '[:space:]' || true)
      if [[ "$state" == Z* ]]; then
        echo "HEADLESS_CARLA_NOTE: owned process already zombie/exited pid=$pid source=$source" >&2
      else
        die "owned process did not stop: pid=$pid source=$source"
      fi
    fi
  fi
  rm -f -- "$file" "$(identity_file_for_kind "$kind")" "$stable"
}

display_occupied() {
  [[ -e "/tmp/.X11-unix/X$DISPLAY_NUM" || -e "/tmp/.X$DISPLAY_NUM-lock" ]]
}

acquire_display_lock() {
  mkdir -p "$ROOT/state/carla_display" || die "cannot create display lock root: $ROOT/state/carla_display"
  if ! mkdir "$DISPLAY_LOCK_ROOT" 2>/dev/null; then
    local owner
    owner=$(cat "$DISPLAY_LOCK_OWNER" 2>/dev/null || printf 'unknown')
    die "display lock occupied: display=$DISPLAY_VALUE owner=$owner lock=$DISPLAY_LOCK_ROOT"
  fi
  DISPLAY_LOCK_ACQUIRED=1
  printf '%s\n' "$RUN" > "$DISPLAY_LOCK_OWNER"
}

release_display_lock() {
  [[ -d "$DISPLAY_LOCK_ROOT" ]] || return 0
  local owner=''
  [[ -f "$DISPLAY_LOCK_OWNER" ]] || die "display lock owner file missing: $DISPLAY_LOCK_ROOT"
  IFS= read -r owner < "$DISPLAY_LOCK_OWNER" || true
  [[ "$owner" == "$RUN" ]] || die "display lock owner mismatch: expected=$RUN observed=$owner"
  rm -f -- "$DISPLAY_LOCK_OWNER"
  rmdir "$DISPLAY_LOCK_ROOT" || die "display lock did not release: $DISPLAY_LOCK_ROOT"
  DISPLAY_LOCK_ACQUIRED=0
}

cleanup_start_failure() {
  # Cleanup is deliberately conservative: a PID is killable only when its
  # command line still proves ownership by this tuple.  Unknown/reused PIDs
  # remain untouched and are reported for diagnosis.
  local file kind pid source stable cleanup_failed=0
  for file in "$PIDFILE" "$XVFB_PIDFILE"; do
    if [[ "$file" == "$PIDFILE" ]]; then kind=carla; else kind=xvfb; fi
    source=$(owned_pid_source "$file" "$kind")
    [[ -n "$source" ]] || continue
    stable=$(stable_identity_file_for_kind "$kind")
    pid=$(pid_from_source "$source" "$kind")
    if [[ "$pid" =~ ^[0-9]+$ ]] && pid_running "$pid" && pid_owned "$pid" "$kind"; then
      signal_owned_pid "$pid" TERM || cleanup_failed=1
      for _ in $(seq 1 20); do
        pid_running "$pid" || break
        sleep 1
      done
      if pid_running "$pid" && pid_owned "$pid" "$kind"; then
        signal_owned_pid "$pid" KILL || cleanup_failed=1
        for _ in $(seq 1 5); do
          pid_running "$pid" || break
          sleep 1
        done
      fi
      if pid_running "$pid"; then
        echo "HEADLESS_CARLA_CLEANUP_REFUSED: owned process remains pid=$pid source=$source" >&2
        cleanup_failed=1
      else
        rm -f -- "$file" "$stable"
        if [[ "$kind" == carla ]]; then
          rm -f -- "$PID_IDENTITY_FILE"
        else
          rm -f -- "$XVFB_IDENTITY_FILE"
        fi
      fi
    elif [[ "$pid" =~ ^[0-9]+$ ]] && pid_running "$pid"; then
      echo "HEADLESS_CARLA_CLEANUP_REFUSED: PID ownership changed pid=$pid source=$source" >&2
      cleanup_failed=1
    else
      rm -f -- "$file" "$stable"
      if [[ "$kind" == carla ]]; then
        rm -f -- "$PID_IDENTITY_FILE"
      else
        rm -f -- "$XVFB_IDENTITY_FILE"
      fi
    fi
  done
  if (( ! cleanup_failed && STARTUP_ARTIFACTS_TOUCHED )); then
    rm -f -- "$RUN/display.env" "$RUN/rpc.ready" "$RUN/runtime.env" "$RUN/rpc.error" \
      "$PID_IDENTITY_FILE" "$XVFB_IDENTITY_FILE"
  fi
  if (( RUNTIME_LOCK_ACQUIRED && ! cleanup_failed )); then
    if [[ -d "$LOCKDIR" ]]; then
      local lock_owner=''
      if [[ -f "$LOCK_OWNER" ]]; then
        lock_owner=$(<"$LOCK_OWNER")
      fi
      if [[ "$lock_owner" == "$RUN" ]]; then
        rm -f -- "$LOCK_OWNER"
        rmdir "$LOCKDIR" 2>/dev/null || true
        RUNTIME_LOCK_ACQUIRED=0
      else
        echo "HEADLESS_CARLA_CLEANUP_REFUSED: runtime lock owner changed observed=$lock_owner" >&2
        cleanup_failed=1
      fi
    fi
  fi
  if (( DISPLAY_LOCK_ACQUIRED && ! cleanup_failed )); then
    local display_owner=''
    if [[ -f "$DISPLAY_LOCK_OWNER" ]]; then
      display_owner=$(<"$DISPLAY_LOCK_OWNER")
    fi
    if [[ "$display_owner" == "$RUN" ]]; then
      rm -f -- "$DISPLAY_LOCK_OWNER"
      rmdir "$DISPLAY_LOCK_ROOT" 2>/dev/null || true
      DISPLAY_LOCK_ACQUIRED=0
    else
      echo "HEADLESS_CARLA_CLEANUP_REFUSED: display lock owner changed observed=$display_owner" >&2
      cleanup_failed=1
    fi
  fi
  return "$cleanup_failed"
}

cleanup_on_exit() {
  local code=$?
  if (( STARTUP_ACTIVE )); then
    STARTUP_ACTIVE=0
    cleanup_start_failure || true
  fi
  return "$code"
}

trap cleanup_on_exit EXIT

probe_rpc() {
  DISPLAY="$DISPLAY_VALUE" PYTHONPATH="$CARLA_EGG:$CARLA_PY_ROOT" \
    CARLA_RPC_PROBE_TIMEOUT_SECONDS="$RPC_PROBE_TIMEOUT_SECONDS" \
    "$PY" - "$PORT" <<'PY'
import carla
import os
import sys
client = carla.Client('127.0.0.1', int(sys.argv[1]))
client.set_timeout(float(os.environ['CARLA_RPC_PROBE_TIMEOUT_SECONDS']))
world = client.get_world()
print('rpc_ready version=%s map=%s frame=%s' %
      (client.get_server_version(), world.get_map().name, world.get_snapshot().frame), flush=True)
PY
}

write_runtime_env() {
  local tmp="$RUN/.runtime.env.tmp.$$"
  {
    printf '%s\n' '# Generated by carla_runtime.sh; source only for this run tuple.'
    printf 'export CARLA_RUNTIME_ROOT=%q\n' "$ROOT"
    printf 'export CARLA_RUNTIME_RUN_DIR=%q\n' "$RUN"
    printf 'export CARLA_RPC_PORT=%q\n' "$PORT"
    printf 'export CARLA_GPU=%q\n' "$GPU"
    printf 'export CARLA_ENGINE_PATH=%q\n' "$ENGINE"
    printf 'export CARLA_PROJECT_PATH=%q\n' "$PROJECT"
    printf 'export CARLA_ROOT_PATH=%q\n' "$CARLA_ROOT_PATH"
    printf 'export CARLA_ROOT=%q\n' "$CARLA_ROOT_PATH"
    printf 'export CARLA_PYTHON=%q\n' "$PY"
    printf 'export CARLA_PYTHON_EGG=%q\n' "$CARLA_EGG"
    printf 'export CARLA_PYTHON_ROOT=%q\n' "$CARLA_PY_ROOT"
    printf 'export CARLA_PYTHONPATH_EXTRA=%q\n' "$CARLA_PYTHONPATH_EXTRA"
    printf 'export PYTHONPATH=%q\n' "$PYTHONPATH_VALUE"
    printf 'export CARLA_VULKAN_ROOT=%q\n' "$VULKAN_ROOT"
    printf 'export CARLA_VULKAN_ICD=%q\n' "$VULKAN_ICD"
    printf 'export VK_ICD_FILENAMES=%q\n' "$VULKAN_ICD"
    printf 'export CARLA_XVFB=%q\n' "$XVFB"
    printf 'export CARLA_STARTUP_TIMEOUT_SECONDS=%q\n' "$STARTUP_TIMEOUT_SECONDS"
    printf 'export CARLA_RPC_PROBE_TIMEOUT_SECONDS=%q\n' "$RPC_PROBE_TIMEOUT_SECONDS"
    printf 'export HOME=%q\n' "$HOME"
    printf 'export TMPDIR=%q\n' "$TMPDIR"
    printf 'export XDG_CACHE_HOME=%q\n' "$XDG_CACHE_HOME"
    printf 'export XDG_RUNTIME_DIR=%q\n' "$XDG_RUNTIME_DIR"
    printf 'export DISPLAY=%q\n' "$DISPLAY_VALUE"
    printf 'export DISPLAY_NUM=%q\n' "$DISPLAY_NUM"
    printf 'export SDL_VIDEODRIVER=x11\n'
    printf 'export LIBGL_ALWAYS_INDIRECT=1\n'
    printf 'export LD_LIBRARY_PATH=%q\n' "$LD_LIBRARY_PATH_VALUE"
    printf 'export CARLA_RUNTIME_LOCK=%q\n' "$LOCKDIR"
    printf 'export CARLA_DISPLAY_LOCK=%q\n' "$DISPLAY_LOCK_ROOT"
  } > "$tmp"
  chmod 600 "$tmp"
  mv -f -- "$tmp" "$RUN/runtime.env"
}

write_runtime_tuple() {
  local tmp="$RUN/.runtime_tuple_v1.json.tmp.$$"
  CARLA_RUNTIME_ROOT="$ROOT" CARLA_RUNTIME_RUN_DIR="$RUN" CARLA_RPC_PORT="$PORT" \
    CARLA_GPU="$GPU" CARLA_ENGINE_PATH="$ENGINE" CARLA_PROJECT_PATH="$PROJECT" \
    CARLA_ROOT_PATH="$CARLA_ROOT_PATH" CARLA_PYTHON="$PY" \
    CARLA_VULKAN_ROOT="$VULKAN_ROOT" CARLA_VULKAN_ICD="$VULKAN_ICD" \
    CARLA_XVFB="$XVFB" CARLA_STARTUP_TIMEOUT_SECONDS="$STARTUP_TIMEOUT_SECONDS" \
    CARLA_RPC_PROBE_TIMEOUT_SECONDS="$RPC_PROBE_TIMEOUT_SECONDS" DISPLAY="$DISPLAY_VALUE" \
    "$PY" - "$tmp" <<'PY'
import json
import os
import pathlib
import sys

destination = pathlib.Path(sys.argv[1])
payload = {
    "schema_version": "headless_runtime_tuple_v1",
    "root": os.environ["CARLA_RUNTIME_ROOT"],
    "run_dir": os.environ["CARLA_RUNTIME_RUN_DIR"],
    "rpc_port": int(os.environ["CARLA_RPC_PORT"]),
    "carla_gpu": int(os.environ["CARLA_GPU"]),
    "display": os.environ["DISPLAY"],
    "engine": os.environ["CARLA_ENGINE_PATH"],
    "project": os.environ["CARLA_PROJECT_PATH"],
    "carla_root": os.environ["CARLA_ROOT_PATH"],
    "python": os.environ["CARLA_PYTHON"],
    "vulkan_root": os.environ["CARLA_VULKAN_ROOT"],
    "vulkan_icd": os.environ["CARLA_VULKAN_ICD"],
    "xvfb": os.environ["CARLA_XVFB"],
    "startup_timeout_seconds": int(os.environ["CARLA_STARTUP_TIMEOUT_SECONDS"]),
    "rpc_probe_timeout_seconds": int(os.environ["CARLA_RPC_PROBE_TIMEOUT_SECONDS"]),
    "headless_flags": [
        "-game", "-RenderOffScreen", "-nosound", "-unattended", "-NoSplash",
        "-quality-level=Low", "-fps=10",
    ],
}
temporary = destination.with_name(destination.name + ".write")
temporary.write_text(
    json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
temporary.replace(destination)
PY
  chmod 600 "$tmp"
  mv -f -- "$tmp" "$TUPLE_FILE"
}

validate_runtime_tuple() {
  [[ -s "$TUPLE_FILE" ]] || die "missing runtime tuple evidence: $TUPLE_FILE"
  "$PY" - "$TUPLE_FILE" "$ROOT" "$RUN" "$PORT" "$GPU" "$DISPLAY_VALUE" <<'PY'
import json
import pathlib
import sys

path, root, run_dir, port, gpu, display = sys.argv[1:]
value = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
expected = {
    "root": root,
    "run_dir": run_dir,
    "rpc_port": int(port),
    "carla_gpu": int(gpu),
    "display": display,
}
for key, item in expected.items():
    if value.get(key) != item:
        raise SystemExit("runtime tuple mismatch: {}={!r} expected={!r}".format(key, value.get(key), item))
if value.get("schema_version") != "headless_runtime_tuple_v1":
    raise SystemExit("runtime tuple schema mismatch")
PY
}

run_smoke() {
  validate_start_paths
  "$SELF" "$ROOT" start "$PORT" "$GPU" "$RUN"
  SMOKE_STARTED=1
  smoke_cleanup() {
    local exit_code=$?
    if (( SMOKE_STARTED )); then
      "$SELF" "$ROOT" stop "$PORT" "$GPU" "$RUN" >/dev/null 2>&1 || true
    fi
    exit "$exit_code"
  }
  trap smoke_cleanup EXIT INT TERM HUP
  "$SELF" "$ROOT" status "$PORT" "$GPU" "$RUN"
  [[ -s "$RUN/rpc.ready" ]] || die "smoke missing RPC handshake artifact: $RUN/rpc.ready"
  "$SELF" "$ROOT" stop "$PORT" "$GPU" "$RUN"
  SMOKE_STARTED=0
  trap - EXIT INT TERM HUP
  echo "HEADLESS_CARLA_SMOKE=PASS port=$PORT display=$DISPLAY_VALUE run=$RUN"
}

validate_common

case "$ACTION" in
  start)
    validate_start_paths
    mkdir -p "$RUN/logs" "$RUN/runtime-home" "$RUN/tmp" "$RUN/cache" "$RUN/runtime"
    chmod 700 "$RUN/runtime-home" "$RUN/runtime"
    if [[ -e "$PIDFILE" ]]; then
      if pidfile_live_owned "$PIDFILE" carla; then
        die "CARLA tuple already alive pid=$(<"$PIDFILE")"
      fi
      rm -f -- "$PIDFILE"
    fi
    if [[ -e "$XVFB_PIDFILE" ]]; then
      if pidfile_live_owned "$XVFB_PIDFILE" xvfb; then
        die "display tuple already alive pid=$(<"$XVFB_PIDFILE")"
      fi
      rm -f -- "$XVFB_PIDFILE"
    fi
    for artifact in "$RUN/display.env" "$RUN/rpc.ready" "$RUN/runtime.env" "$RUN/rpc.error" \
      "$TUPLE_FILE" "$PID_IDENTITY_FILE" "$XVFB_IDENTITY_FILE"; do
      [[ -e "$artifact" ]] && die "run contains prior runtime artifact; use a fresh run directory: $artifact"
    done
    port_free "$PORT" || die "CARLA RPC port occupied: $PORT"
    STARTUP_ACTIVE=1
    acquire_display_lock
    if display_occupied; then
      die "fixed X display occupied: $DISPLAY_VALUE"
    fi
    mkdir "$LOCKDIR" 2>/dev/null || die "CARLA runtime tuple is locked: $RUN"
    printf '%s\n' "$RUN" > "$LOCK_OWNER"
    RUNTIME_LOCK_ACQUIRED=1
    PYTHONPATH_VALUE="$CARLA_EGG:$CARLA_PY_ROOT"
    if [[ -n "$CARLA_PYTHONPATH_EXTRA" ]]; then
      PYTHONPATH_VALUE="$PYTHONPATH_VALUE:$CARLA_PYTHONPATH_EXTRA"
    fi
    LD_LIBRARY_PATH_VALUE="$VULKAN_ROOT/root/usr/lib/x86_64-linux-gnu:$VULKAN_ROOT/nvidia-lib:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu"
    if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
      LD_LIBRARY_PATH_VALUE="$LD_LIBRARY_PATH_VALUE:$LD_LIBRARY_PATH"
    fi
    export HOME="$RUN/runtime-home" TMPDIR="$RUN/tmp" XDG_CACHE_HOME="$RUN/cache" \
      XDG_RUNTIME_DIR="$RUN/runtime" DISPLAY="$DISPLAY_VALUE" SDL_VIDEODRIVER=x11 \
      LIBGL_ALWAYS_INDIRECT=1 CARLA_ROOT="$CARLA_ROOT_PATH" \
      LD_LIBRARY_PATH="$LD_LIBRARY_PATH_VALUE" VK_ICD_FILENAMES="$VULKAN_ICD" \
      PYTHONPATH="$PYTHONPATH_VALUE" CARLA_PYTHONPATH_EXTRA \
      CARLA_STARTUP_TIMEOUT_SECONDS="$STARTUP_TIMEOUT_SECONDS"
    STARTUP_ARTIFACTS_TOUCHED=1
    nohup setsid "$XVFB" "$DISPLAY_VALUE" -screen 0 1920x1080x24 -nolisten tcp \
      -ac +extension GLX +render -noreset >"$XVFB_LOG" 2>&1 < /dev/null &
    xvfb_pid=$!
    record_pid_identity "$xvfb_pid" xvfb
    printf '%s\n' "$xvfb_pid" > "$XVFB_PIDFILE"
    sleep 1
    pidfile_live_owned "$XVFB_PIDFILE" xvfb || die "Xvfb exited or ownership changed during startup"
    [[ -S "/tmp/.X11-unix/X$DISPLAY_NUM" ]] || die "Xvfb socket missing"
    nohup setsid env DISPLAY="$DISPLAY_VALUE" SDL_VIDEODRIVER=x11 LIBGL_ALWAYS_INDIRECT=1 \
      HOME="$HOME" TMPDIR="$TMPDIR" XDG_CACHE_HOME="$XDG_CACHE_HOME" XDG_RUNTIME_DIR="$XDG_RUNTIME_DIR" \
      CARLA_ROOT="$CARLA_ROOT" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" VK_ICD_FILENAMES="$VK_ICD_FILENAMES" \
      "$ENGINE" "$PROJECT" -game -RenderOffScreen -nosound -unattended -NoSplash \
      ${CARLA_QUALITY_LEVEL:+-quality-level="$CARLA_QUALITY_LEVEL"} ${CARLA_NO_RENDERING:+-no-rendering} -fps=10 -graphicsadapter="$GPU" -carla-rpc-port="$PORT" \
      -r.GenerateMeshDistanceFields=0 -r.DistanceFields=0 >"$LOG" 2>&1 < /dev/null &
    carla_pid=$!
    record_pid_identity "$carla_pid" carla
    printf '%s\n' "$carla_pid" > "$PIDFILE"
    printf 'display=%s\n' "$DISPLAY_VALUE" > "$RUN/display.env"
    deadline=$((SECONDS + STARTUP_TIMEOUT_SECONDS))
    while (( SECONDS < deadline )); do
      pidfile_live_owned "$PIDFILE" carla || { tail -n 60 "$LOG" >&2 || true; die "UE4Editor exited or ownership changed before RPC listener"; }
      if probe_rpc >"$RUN/rpc.ready" 2>"$RUN/rpc.error"; then
        write_runtime_env
        write_runtime_tuple
        rm -f -- "$RUN/rpc.error"
        STARTUP_ACTIVE=0
        echo "HEADLESS_CARLA_START=PASS pid=$(<"$PIDFILE") port=$PORT display=$DISPLAY_VALUE"
        exit 0
      fi
      sleep 2
    done
    cat "$RUN/rpc.error" >&2 || true
    tail -n 60 "$LOG" >&2 || true
    die "RPC listener did not become ready within ${STARTUP_TIMEOUT_SECONDS}s"
    ;;
  stop)
    owned_to_stop=0
    [[ -e "$PIDFILE" || -e "$STABLE_CARLA_IDENTITY_FILE" ]] && owned_to_stop=1
    stop_owned_pidfile "$PIDFILE" carla
    stop_owned_pidfile "$XVFB_PIDFILE" xvfb
    for _ in $(seq 1 10); do
      display_occupied || break
      sleep 1
    done
    display_occupied && die "X display still occupied after stop: $DISPLAY_VALUE"
    release_display_lock
    if [[ -d "$LOCKDIR" ]]; then
      [[ -f "$LOCK_OWNER" ]] || die "runtime lock owner file missing: $LOCKDIR"
      lock_owner=$(<"$LOCK_OWNER")
      [[ "$lock_owner" == "$RUN" ]] || die "runtime lock owner mismatch: expected=$RUN observed=$lock_owner"
      rm -f -- "$LOCK_OWNER"
      rmdir "$LOCKDIR" || die "runtime lock did not release: $LOCKDIR"
    fi
    rm -f -- "$PIDFILE" "$XVFB_PIDFILE" "$PID_IDENTITY_FILE" "$XVFB_IDENTITY_FILE" \
      "$RUN/display.env" "$RUN/rpc.ready" "$RUN/runtime.env" "$RUN/rpc.error"
    if (( owned_to_stop )); then
      # TCP TIME_WAIT can hold the port for ~60s after the owning process
      # exits; wait up to 90s so the next route on the same tuple does not
      # see a stale STOPPED_EXTERNAL_PORT state.
      for _ in $(seq 1 90); do
        port_free "$PORT" && break
        sleep 1
      done
      port_free "$PORT" || die "RPC port still occupied 90s after owned stop: $PORT"
    else
      port_free "$PORT" || die "RPC port occupied without a task-owned PID: $PORT"
    fi
    echo "HEADLESS_CARLA_STOP=PASS port=$PORT"
    ;;
  status)
    carla_live=0
    xvfb_live=0
    stale=0
    if [[ -e "$PIDFILE" ]]; then
      [[ -s "$PIDFILE" ]] || die "empty PID file: $PIDFILE"
      carla_pid=$(<"$PIDFILE")
      [[ "$carla_pid" =~ ^[0-9]+$ ]] || die "invalid PID file: $PIDFILE"
      if pid_running "$carla_pid"; then
        pid_owned "$carla_pid" carla || die "CARLA PID ownership mismatch: pid=$carla_pid"
        carla_live=1
      else
        stale=1
      fi
    fi
    if [[ -e "$XVFB_PIDFILE" ]]; then
      [[ -s "$XVFB_PIDFILE" ]] || die "empty PID file: $XVFB_PIDFILE"
      xvfb_pid=$(<"$XVFB_PIDFILE")
      [[ "$xvfb_pid" =~ ^[0-9]+$ ]] || die "invalid PID file: $XVFB_PIDFILE"
      if pid_running "$xvfb_pid"; then
        pid_owned "$xvfb_pid" xvfb || die "Xvfb PID ownership mismatch: pid=$xvfb_pid"
        xvfb_live=1
      else
        stale=1
      fi
    fi
    if (( carla_live && xvfb_live )); then
      [[ -s "$PID_IDENTITY_FILE" ]] || { echo "HEADLESS_CARLA_STATUS=DEGRADED reason=carla_identity_missing port=$PORT"; exit 2; }
      [[ -s "$XVFB_IDENTITY_FILE" ]] || { echo "HEADLESS_CARLA_STATUS=DEGRADED reason=xvfb_identity_missing display=$DISPLAY_VALUE"; exit 2; }
      [[ -s "$RUN/runtime.env" ]] || { echo "HEADLESS_CARLA_STATUS=DEGRADED reason=runtime_env_missing run=$RUN"; exit 2; }
      [[ -s "$RUN/rpc.ready" ]] || { echo "HEADLESS_CARLA_STATUS=DEGRADED reason=rpc_ready_missing run=$RUN"; exit 2; }
      [[ -s "$RUN/display.env" ]] || { echo "HEADLESS_CARLA_STATUS=DEGRADED reason=display_metadata_missing run=$RUN"; exit 2; }
      validate_runtime_tuple
      [[ -d "$LOCKDIR" && -f "$LOCK_OWNER" ]] || { echo "HEADLESS_CARLA_STATUS=DEGRADED reason=runtime_lock_missing run=$RUN"; exit 2; }
      lock_owner=$(<"$LOCK_OWNER")
      [[ "$lock_owner" == "$RUN" ]] || die "runtime lock owner mismatch: expected=$RUN observed=$lock_owner"
      display_occupied || { echo "HEADLESS_CARLA_STATUS=DEGRADED reason=display_missing port=$PORT display=$DISPLAY_VALUE"; exit 2; }
      if ! probe_rpc >/dev/null 2>&1; then
        echo "HEADLESS_CARLA_STATUS=DEGRADED reason=rpc_unreachable pid=$carla_pid port=$PORT display=$DISPLAY_VALUE"
        exit 2
      fi
      lock_state=missing
      if [[ -d "$DISPLAY_LOCK_ROOT" ]]; then
        [[ -f "$DISPLAY_LOCK_OWNER" ]] || die "display lock owner file missing: $DISPLAY_LOCK_ROOT"
        lock_owner=$(<"$DISPLAY_LOCK_OWNER")
        [[ "$lock_owner" == "$RUN" ]] || die "display lock owner mismatch: expected=$RUN observed=$lock_owner"
        lock_state=held
      fi
      if [[ "$lock_state" != held ]]; then
        echo "HEADLESS_CARLA_STATUS=DEGRADED reason=display_lock_missing pid=$carla_pid port=$PORT display=$DISPLAY_VALUE"
        exit 2
      fi
      echo "HEADLESS_CARLA_STATUS=RUNNING pid=$carla_pid xvfb_pid=$xvfb_pid port=$PORT display=$DISPLAY_VALUE lock=held"
      exit 0
    fi
    if (( carla_live || xvfb_live || stale )); then
      echo "HEADLESS_CARLA_STATUS=PARTIAL carla_live=$carla_live xvfb_live=$xvfb_live stale_pid=$stale port=$PORT display=$DISPLAY_VALUE"
      exit 2
    fi
    if [[ -d "$DISPLAY_LOCK_ROOT" ]]; then
      echo "HEADLESS_CARLA_STATUS=STALE_LOCK display=$DISPLAY_VALUE lock=$DISPLAY_LOCK_ROOT"
      exit 2
    fi
    if display_occupied; then
      echo "HEADLESS_CARLA_STATUS=STOPPED_EXTERNAL_DISPLAY display=$DISPLAY_VALUE"
      exit 2
    fi
    if ! port_free "$PORT"; then
      echo "HEADLESS_CARLA_STATUS=STOPPED_EXTERNAL_PORT port=$PORT"
      exit 2
    fi
    echo "HEADLESS_CARLA_STATUS=STOPPED port=$PORT display=$DISPLAY_VALUE"
    exit 1
    ;;
  smoke)
    run_smoke
    ;;
  *)
    die "unknown action: $ACTION"
    ;;
esac
