#!/usr/bin/env bash
# UniAD Stage-1 profile. Lifecycle and retention stay in the shared collector
# inherited from the final OnSite submission.
#
# The first positional argument is an optional existing batch ID. The wrapper
# keeps the historical shadow + two-second takeover defaults and forwards
# capture-profile choices explicitly. Collected runs default to compact data.
# Use --capture-profile planner_replay only for a training contract that needs
# exact native PlanningHead replay inputs.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)

if [[ $# -gt 0 && "$1" != -* ]]; then
  SERIES_ID=$1
  shift
  for token in "$@"; do
    if [[ "$token" == "--series-id" || "$token" == --series-id=* ]]; then
      echo "collect.sh: batch ID was supplied twice (positional and --series-id)" >&2
      exit 2
    fi
  done
  set -- --series-id "$SERIES_ID" "$@"
fi

DRIVE_MODE=""
TAKEOVER_MODE=""
WORKERS=""
FORWARD_ARGS=()
ARGS=("$@")

for ((index = 0; index < ${#ARGS[@]}; index++)); do
  token=${ARGS[index]}
  case "$token" in
    --drive-mode)
      (( index + 1 < ${#ARGS[@]} )) || { echo "collect.sh: --drive-mode requires a value" >&2; exit 2; }
      DRIVE_MODE=${ARGS[index + 1]}
      ((index += 1))
      ;;
    --drive-mode=*) DRIVE_MODE=${token#*=} ;;
    --takeover-mode)
      (( index + 1 < ${#ARGS[@]} )) || { echo "collect.sh: --takeover-mode requires a value" >&2; exit 2; }
      TAKEOVER_MODE=${ARGS[index + 1]}
      ((index += 1))
      ;;
    --takeover-mode=*) TAKEOVER_MODE=${token#*=} ;;
    --workers)
      (( index + 1 < ${#ARGS[@]} )) || { echo "collect.sh: --workers requires a value" >&2; exit 2; }
      WORKERS=${ARGS[index + 1]}
      ((index += 1))
      ;;
    --workers=*) WORKERS=${token#*=} ;;
    *) FORWARD_ARGS+=( "$token" ) ;;
  esac
done

[[ -n "$DRIVE_MODE" ]] || DRIVE_MODE=shadow
if [[ -z "$TAKEOVER_MODE" ]]; then
  [[ "$DRIVE_MODE" == shadow ]] && TAKEOVER_MODE=teacher_2s || TAKEOVER_MODE=off
fi
[[ -n "$WORKERS" ]] || WORKERS=2

exec bash "$ROOT/scripts/workflows/collection/collect.sh" \
  --model uniad --stage stage1 --source b \
  --drive-mode "$DRIVE_MODE" --takeover-mode "$TAKEOVER_MODE" --workers "$WORKERS" \
  "${FORWARD_ARGS[@]}"
