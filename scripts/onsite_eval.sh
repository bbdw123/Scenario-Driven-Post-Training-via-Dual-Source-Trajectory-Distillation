#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${ROOT}/env/uniad-py38/bin/python" -m src.onsite_common.runtime.closed_loop_eval --root "${ROOT}" "$@"
