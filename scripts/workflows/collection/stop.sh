#!/usr/bin/env bash
# Shared, model-neutral safe stop. Ownership resolution is implemented in Python.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
exec bash "$ROOT/scripts/onsite.sh" series-stop "$@"
