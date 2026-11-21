#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=${1:?usage: $0 TASK_ROOT pythonapi|editor|launch [jobs]}
STEP=${2:?usage: $0 TASK_ROOT pythonapi|editor|launch [jobs]}
JOBS=${3:-8}
CARLA="$ROOT/third_party/runtime/carla/source/CARLA_0.9.15"
UE="$ROOT/third_party/runtime/carla/source/UnrealEngine_4.26"
ENV_NAME=${ONSITE_BUILD_ENV_NAME:-uniad-py38}
[[ "$ENV_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$ENV_NAME" != "." && "$ENV_NAME" != ".." ]] || { echo "invalid project build environment name: $ENV_NAME" >&2; exit 2; }
ENV="$ROOT/env/$ENV_NAME"
[[ -d "$ENV" && ! -L "$ENV" && -x "$ENV/bin/cmake" ]] || { echo "project build environment lacks cmake: $ENV" >&2; exit 2; }
SETUP="$ROOT/state/cache/setup/carla"
LOG="$SETUP/logs/carla_build_${STEP}.log"
mkdir -p "$SETUP/logs" "$SETUP/tmp" "$SETUP/home" "$SETUP/home/.cache"
export HOME="$SETUP/home" TMPDIR="$SETUP/tmp" XDG_CACHE_HOME="$SETUP/home/.cache" UE4_ROOT="$UE"
export PATH="$ENV/bin:$ROOT/third_party/build_tools/autotools/usr/bin:$UE/Engine/Extras/ThirdPartyNotUE/SDKs/HostLinux/Linux_x64/v17_clang-10.0.1-centos7/x86_64-unknown-linux-gnu/bin:$PATH"
export CPPFLAGS="-I$ROOT/third_party/build_tools/zlib-1.2.13/include ${CPPFLAGS:-}"
export LDFLAGS="-L$ROOT/third_party/build_tools/zlib-1.2.13/lib ${LDFLAGS:-}"
export PERL5LIB="$ROOT/third_party/build_tools/autotools/usr/share/autoconf:$ROOT/third_party/build_tools/autotools/usr/share/automake-1.16 ${PERL5LIB:-}"
export CMAKE_PREFIX_PATH="$ROOT/third_party/build_tools/zlib-1.2.13:${CMAKE_PREFIX_PATH:-}"
export ZLIB_ROOT="$ROOT/third_party/build_tools/zlib-1.2.13"
exec > >(tee -a "$LOG") 2>&1
echo "CARLA_BUILD_BEGIN step=$STEP jobs=$JOBS $(date -Is)"
test -x "$ENV/bin/cmake"; test -f "$CARLA/Unreal/CarlaUE4/Content/Carla/.version"
test -d "$CARLA/Unreal/CarlaUE4/Content/ZhiLing"
case "$STEP" in
  pythonapi) make -C "$CARLA" PythonAPI -j"$JOBS" ;;
  editor) make -C "$CARLA" CarlaUE4Editor -j"$JOBS" ;;
  launch) make -C "$CARLA" launch -j"$JOBS" ;;
  *) echo "unknown step: $STEP"; exit 2 ;;
esac
echo "CARLA_BUILD_DONE step=$STEP $(date -Is)"
