#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=${1:?usage: $0 TASK_ROOT}
CARLA="$ROOT/third_party/runtime/carla/source/CARLA_0.9.15"
STAGE="$ROOT/state/cache/carla-assets-stage-20260911"
LOG="$ROOT/state/setup_logs/phase0_install_carla_content_20260911.log"
mkdir -p "$ROOT/state/setup_logs"
exec > >(tee -a "$LOG") 2>&1
echo "CONTENT_BEGIN $(date -Is)"
test -d "$STAGE/base/Content/Carla"
test -d "$STAGE/additional/Content/Carla"
test ! -e "$CARLA/Unreal/CarlaUE4/Content"
if rsync -a --dry-run --checksum --existing "$STAGE/additional/Content/" "$STAGE/base/Content/" | grep -q .; then
  echo 'ERROR: content collision'; exit 2
fi
mv "$STAGE/base/Content" "$CARLA/Unreal/CarlaUE4/Content"
rsync -a --ignore-existing "$STAGE/additional/Content/" "$CARLA/Unreal/CarlaUE4/Content/"
test ! -e "$CARLA/Unreal/CarlaUE4/Content/Carla/.version"
printf '%s\n' '20231108_c5101a5' > "$CARLA/Unreal/CarlaUE4/Content/Carla/.version"
test -f "$CARLA/Unreal/CarlaUE4/Content/Carla/.version"
test ! -e "$CARLA/Unreal/CarlaUE4/Content/ZhiLing"
echo "CONTENT_DONE $(date -Is)"
