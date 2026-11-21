#!/usr/bin/env bash
# Shared collection launch. Model/stage/source/mode are explicit API arguments.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
exec bash "$ROOT/scripts/onsite.sh" series-status launch -- "$@"
