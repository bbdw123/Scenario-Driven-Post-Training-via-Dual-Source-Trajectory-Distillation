#!/usr/bin/env bash
set -Eeuo pipefail

# Run the UE4.26 dependency/bootstrap step inside the isolated Track 10 root.
# This script deliberately does not install or remove host-wide packages.

ROOT=${1:?usage: phase0_run_ue_setup.sh TASK_ROOT}
SRC="$ROOT/third_party/runtime/carla/source/UnrealEngine_4.26"
LOGDIR="$ROOT/state/setup_logs"
HOME_DIR="$ROOT/state/cache/setup/ue/setup-20260911/home"
TMP_DIR="$ROOT/state/cache/tmp-ue-setup-20260911"
XDG_DIR="$ROOT/state/cache/xdg-ue-setup-20260911"
LOG="$LOGDIR/phase0_ue_setup_20260911.log"
EXIT_FILE="$LOGDIR/phase0_ue_setup_20260911.exit"

[[ -d "$SRC" && ! -L "$SRC" ]]
[[ ! -e "$SRC/Build/OneTimeSetupPerformed" ]]
[[ -z "$(git -C "$SRC" status --porcelain=v1)" ]]

install -d -m 700 "$LOGDIR" "$HOME_DIR" "$TMP_DIR" "$XDG_DIR"
umask 077
exec >>"$LOG" 2>&1

rc=0
trap 'rc=$?; printf "%s\\n" "$rc" >"$EXIT_FILE"; chmod 600 "$EXIT_FILE"' EXIT

date -Is
echo "SETUP_BEGIN"
echo "root=$ROOT"
echo "source=$SRC"
echo "head=$(git -C "$SRC" rev-parse HEAD)"
echo "os=$( . /etc/os-release; printf "%s-%s" "$ID" "$VERSION_ID" )"

export HOME="$HOME_DIR"
export XDG_CACHE_HOME="$XDG_DIR"
export TMPDIR="$TMP_DIR"
cd "$SRC"

bash ./Setup.sh
echo "SETUP_DONE"
