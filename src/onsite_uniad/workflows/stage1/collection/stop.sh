#!/usr/bin/env bash
# UniAD Stage-1 stop profile; registry lookup and cleanup stay common.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)
exec bash "$ROOT/scripts/workflows/collection/stop.sh" "$@"
