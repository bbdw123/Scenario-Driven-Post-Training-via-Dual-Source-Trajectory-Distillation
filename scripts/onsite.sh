#!/usr/bin/env bash
# Public command surface. Python implementations live under src/.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${ONSITE_PYTHON:-$ROOT/env/uniad-py38/bin/python}
# The bundled conda runtime carries the C++/ICU ABI used by MMCV dataset plugins.
# Put it first before Python starts so lazy native imports (including occupancy
# label generation) resolve the same libraries as the official model runtime.
ENV_LIB="$ROOT/env/uniad-py38/lib"
if [[ -d "$ENV_LIB" ]]; then
  export LD_LIBRARY_PATH="$ENV_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# Git worktrees share the authoritative project environment, which is kept
# outside the worktree. Resolve it deterministically without changing the
# active checkout or copying environment files into Git.
if [[ ! -x "$PYTHON" && -z "${ONSITE_PYTHON:-}" ]]; then
  COMMON_GIT=$(git -C "$ROOT" rev-parse --git-common-dir 2>/dev/null || true)
  if [[ -n "$COMMON_GIT" ]]; then
    COMMON_ROOT=$(cd "$(dirname "$COMMON_GIT")" && pwd)
    CANDIDATE="$COMMON_ROOT/env/uniad-py38/bin/python"
    if [[ -x "$CANDIDATE" ]]; then
      PYTHON="$CANDIDATE"
    fi
  fi
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "onsite: required project interpreter is missing: $PYTHON" >&2
  exit 2
fi
# Native dataset and CARLA tools use the same pinned runtime as collection.
source "$ROOT/scripts/carla_python_env.sh"
if [[ -f "$CARLA_EGG" ]]; then
  export PYTHONPATH="$CARLA_EGG${PYTHONPATH:+:$PYTHONPATH}"
elif [[ -n "${CARLA_PYTHON_EGG:-}" ]]; then
  echo "onsite: configured CARLA Python egg is missing: $CARLA_EGG" >&2
  exit 2
fi
# Native commands use the vendored Bench2DriveZoo registry, never a system MMCV.
case "${1:-}" in
  posttraining|posttraining-vad)
    export PYTHONPATH="$ROOT/third_party/upstream/Bench2DriveZoo:$ROOT/third_party/upstream/Bench2DriveZoo/adzoo${PYTHONPATH:+:$PYTHONPATH}"
    ;;
esac
cd "$ROOT"
exec "$PYTHON" -m src.onsite_common.cli "$@"
