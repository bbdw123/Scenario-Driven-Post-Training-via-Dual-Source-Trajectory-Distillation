#!/usr/bin/env bash
set -Eeuo pipefail

# Install Linux CMake into a named, project-isolated build environment.
# Usage: phase0_prepare_cmake.sh TASK_ROOT

ROOT=${1:?usage: phase0_prepare_cmake.sh TASK_ROOT}
VERSION=3.27.9
ENV_NAME=${ONSITE_BUILD_ENV_NAME:-uniad-py38}
[[ "$ENV_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$ENV_NAME" != "." && "$ENV_NAME" != ".." ]] || { echo "invalid project build environment name: $ENV_NAME" >&2; exit 2; }
ENV_DIR="$ROOT/env/$ENV_NAME"
PYTHON="$ENV_DIR/bin/python"
LOG="$ROOT/state/setup_logs/phase0_cmake_20260911.log"

[[ -d "$ROOT" && ! -L "$ROOT" ]]
[[ -d "$ENV_DIR" && ! -L "$ENV_DIR" && -x "$PYTHON" ]]
install -d -m 700 "$ROOT/state/cache" "$ROOT/state/cache/tmp-cmake" "$ROOT/state/cache/xdg-cmake" "$ROOT/state/cache/setup/cmake/home" "$ROOT/state/setup_logs"
umask 077
exec >>"$LOG" 2>&1

date -Is
echo "CMAKE_BEGIN"
echo "version=$VERSION"
echo "root=$ROOT"
echo "python=$PYTHON"

export HOME="$ROOT/state/cache/setup/cmake/home"
export TMPDIR="$ROOT/state/cache/tmp-cmake"
export XDG_CACHE_HOME="$ROOT/state/cache/xdg-cmake"

if [[ ! -x "$ENV_DIR/bin/cmake" ]] || ! "$ENV_DIR/bin/cmake" --version 2>/dev/null | grep -q "cmake version $VERSION"; then
  "$PYTHON" -m pip install --no-cache-dir --upgrade "cmake==$VERSION"
fi

[[ -x "$ENV_DIR/bin/cmake" ]]
"$ENV_DIR/bin/cmake" --version
file "$ENV_DIR/bin/cmake"
echo "CMAKE_DONE"
