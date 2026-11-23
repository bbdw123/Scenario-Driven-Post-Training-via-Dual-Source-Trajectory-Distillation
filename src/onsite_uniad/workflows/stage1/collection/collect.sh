#!/usr/bin/env bash
# UniAD B2D220 Stage-1 profile. Lifecycle and retention stay in the shared
# collector inherited from the final OnSite submission.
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

exec bash "$ROOT/scripts/workflows/collection/collect.sh" \
  --model uniad --stage stage1 --source b \
  --route-pool uniad_27_train --drive-mode shadow \
  --takeover-mode teacher_2s "$@"
