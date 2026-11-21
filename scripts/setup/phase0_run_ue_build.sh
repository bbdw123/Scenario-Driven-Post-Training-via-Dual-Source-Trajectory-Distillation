#!/usr/bin/env bash
set -Eeuo pipefail

# Run one UE4.26 source step inside the isolated Track 10 root.
# Usage: phase0_run_ue_build.sh TASK_ROOT generate|build [JOBS] [RUN_TAG]
# This wrapper never installs or removes host-wide packages.

ROOT=${1:?usage: phase0_run_ue_build.sh TASK_ROOT generate\|build [JOBS]}
STEP=${2:?usage: phase0_run_ue_build.sh TASK_ROOT generate\|build [JOBS]}
JOBS=${3:-8}
RUN_TAG=${4:-20260911}

case "$STEP" in
  generate|build) ;;
  *) echo "unsupported step: $STEP" >&2; exit 2 ;;
esac
case "$JOBS" in
  ''|*[!0-9]*) echo "JOBS must be a positive integer: $JOBS" >&2; exit 2 ;;
esac
(( JOBS > 0 )) || { echo "JOBS must be positive" >&2; exit 2; }

UE="$ROOT/third_party/runtime/carla/source/UnrealEngine_4.26"
LOGDIR="$ROOT/state/setup_logs"
HOME_DIR="$ROOT/state/cache/setup/ue/${STEP}-${RUN_TAG}/home"
TMP_DIR="$ROOT/state/cache/tmp-ue-${STEP}-${RUN_TAG}"
XDG_DIR="$ROOT/state/cache/xdg-ue-${STEP}-${RUN_TAG}"
LOG="$LOGDIR/phase0_ue_${STEP}_${RUN_TAG}.log"
EXIT_FILE="$LOGDIR/phase0_ue_${STEP}_${RUN_TAG}.exit"

[[ -d "$UE" && ! -L "$UE" ]]
[[ -f "$UE/.ue4dependencies" ]]
[[ -z "$(git -C "$UE" status --porcelain=v1)" ]]
[[ "$JOBS" -le 32 ]]

install -d -m 700 "$LOGDIR" "$HOME_DIR" "$TMP_DIR" "$XDG_DIR"
umask 077
exec >>"$LOG" 2>&1

trap 'rc=$?; printf "%s\n" "$rc" >"$EXIT_FILE"; chmod 600 "$EXIT_FILE"' EXIT

date -Is
echo "UE_STEP_BEGIN"
echo "step=$STEP"
echo "jobs=$JOBS"
echo "run_tag=$RUN_TAG"
echo "root=$ROOT"
echo "source=$UE"
echo "head=$(git -C "$UE" rev-parse HEAD)"
echo "branch=$(git -C "$UE" symbolic-ref --short -q HEAD || echo DETACHED)"
echo "os=$( . /etc/os-release; printf "%s-%s" "$ID" "$VERSION_ID" )"

export HOME="$HOME_DIR"
export XDG_CACHE_HOME="$XDG_DIR"
export TMPDIR="$TMP_DIR"
export UE4_ROOT="$UE"
cd "$UE"

if [[ "$STEP" == generate ]]; then
  bash ./GenerateProjectFiles.sh
else
  [[ -f Makefile ]]
  make -j"$JOBS"
fi

echo "UE_STEP_DONE"
