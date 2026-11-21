#!/usr/bin/env bash
# UniAD Stage-1 profile; all lifecycle work stays in the shared collector.
#
# The first positional argument is an optional existing batch ID, so resuming
# a batch is a single typed command:
#
#   bash .../collect.sh 20260917T150955Z --resume
#
# The wrapper keeps the historical shadow + two-second takeover defaults, while
# making the controller and capture mode explicit for every other combination:
#
#   --drive-mode shadow  -> teacher_2s takeover by default
#   --drive-mode uniad|teacher -> takeover off by default
#
# Pure UniAD capture is therefore an explicit, reproducible choice:
#
#   bash .../collect.sh --drive-mode uniad --collect-data \
#     --capture-profile planner_replay --episode-role anchor ...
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
      if (( index + 1 >= ${#ARGS[@]} )); then
        echo "collect.sh: --drive-mode requires a value" >&2
        exit 2
      fi
      DRIVE_MODE=${ARGS[index + 1]}
      ((index += 1))
      ;;
    --drive-mode=*)
      DRIVE_MODE=${token#*=}
      ;;
    --takeover-mode)
      if (( index + 1 >= ${#ARGS[@]} )); then
        echo "collect.sh: --takeover-mode requires a value" >&2
        exit 2
      fi
      TAKEOVER_MODE=${ARGS[index + 1]}
      ((index += 1))
      ;;
    --takeover-mode=*)
      TAKEOVER_MODE=${token#*=}
      ;;
    --workers)
      if (( index + 1 >= ${#ARGS[@]} )); then
        echo "collect.sh: --workers requires a value" >&2
        exit 2
      fi
      WORKERS=${ARGS[index + 1]}
      ((index += 1))
      ;;
    --workers=*)
      WORKERS=${token#*=}
      ;;
    *)
      FORWARD_ARGS+=( "$token" )
      ;;
  esac
done

if [[ -z "$DRIVE_MODE" ]]; then
  DRIVE_MODE=shadow
fi
if [[ -z "$TAKEOVER_MODE" ]]; then
  if [[ "$DRIVE_MODE" == "shadow" ]]; then
    TAKEOVER_MODE=teacher_2s
  else
    TAKEOVER_MODE=off
  fi
fi
if [[ -z "$WORKERS" ]]; then
  WORKERS=2
fi

exec bash "$ROOT/scripts/workflows/collection/collect.sh" \
  --model uniad --stage stage1 --source b \
  --drive-mode "$DRIVE_MODE" --takeover-mode "$TAKEOVER_MODE" --workers "$WORKERS" \
  "${FORWARD_ARGS[@]}"
