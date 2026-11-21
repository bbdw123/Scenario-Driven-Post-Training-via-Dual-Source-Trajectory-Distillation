#!/usr/bin/env bash
# One numbered workflow step; implementation remains in src/.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
exec "$ROOT/scripts/onsite.sh" "native-forward" "$@"
