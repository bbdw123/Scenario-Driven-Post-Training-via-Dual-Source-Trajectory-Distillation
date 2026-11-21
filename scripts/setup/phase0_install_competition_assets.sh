#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=${1:?usage: $0 TASK_ROOT}
CARLA="$ROOT/third_party/runtime/carla/source/CARLA_0.9.15"
STAGE="$ROOT/state/cache/carla-assets-stage-20260911"
PLUG="$ROOT/competition/release-assets/v1.0.0/Plugins.7z"
ZHI="$ROOT/competition/release-assets/v1.0.0/ZhiLing.7z"
LOG="$ROOT/state/setup_logs/phase0_install_competition_assets_20260911.log"
mkdir -p "$ROOT/state/setup_logs"
exec > >(tee -a "$LOG") 2>&1
echo "PRIVATE_ASSETS_BEGIN $(date -Is)"
test -d "$STAGE/plugins"; test -d "$STAGE/zhi"
if [[ ! -e "$CARLA/Unreal/CarlaUE4/Plugins/RoadRunnerRuntime" ]]; then
  mkdir -p "$CARLA/Unreal/CarlaUE4/Plugins"
  shopt -s nullglob
  for d in "$STAGE/plugins"/*; do mv "$d" "$CARLA/Unreal/CarlaUE4/Plugins/"; done
  shopt -u nullglob
fi
if [[ ! -e "$CARLA/Unreal/CarlaUE4/Content/ZhiLing" ]]; then
  mv "$STAGE/zhi/ZhiLing" "$CARLA/Unreal/CarlaUE4/Content/ZhiLing"
fi
test -f "$CARLA/Unreal/CarlaUE4/Content/ZhiLing/tongji_T/Town01.umap"
sha256sum "$PLUG" "$ZHI" > "$ROOT/state/cache/private-assets-installed-20260911.sha256"
echo "PRIVATE_ASSETS_DONE $(date -Is)"
