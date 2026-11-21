#!/usr/bin/env bash
set -Eeuo pipefail

# Stage and install the matching CARLA resources and private scene/plugins.
# Run only after the UE4.26 build succeeds and before the first plugin-enabled
# launch. The script never overwrites an existing CARLA content/plugin path.

ROOT=${1:?usage: phase0_stage_carla_assets.sh TASK_ROOT}
CARLA="$ROOT/third_party/runtime/carla/source/CARLA_0.9.15"
BASE_ARCHIVE="$ROOT/third_party/runtime/carla/archives/CARLA_0.9.15.tar.gz"
ADDITIONAL_ARCHIVE="$ROOT/third_party/runtime/carla/archives/AdditionalMaps_0.9.15.tar.gz"
PLUGIN_ARCHIVE="$ROOT/competition/release-assets/v1.0.0/Plugins.7z"
ZHILING_ARCHIVE="$ROOT/competition/release-assets/v1.0.0/ZhiLing.7z"
SEVENZ="$ROOT/third_party/build_tools/p7zip-jammy-16.02+dfsg-8/root/usr/lib/p7zip/7z"
STAGE="$ROOT/state/cache/carla-assets-stage-20260911"
LOG="$ROOT/state/setup_logs/phase0_carla_assets_20260911.log"

[[ -d "$CARLA" && ! -L "$CARLA" ]]
[[ -f "$BASE_ARCHIVE" && -f "$ADDITIONAL_ARCHIVE" ]]
[[ -f "$PLUGIN_ARCHIVE" && -f "$ZHILING_ARCHIVE" ]]
[[ -x "$SEVENZ" ]]
[[ ! -e "$CARLA/Unreal/CarlaUE4/Content" ]]
[[ ! -e "$CARLA/Unreal/CarlaUE4/Plugins/RoadRunnerCarlaContent" ]]
[[ ! -e "$STAGE" ]]

install -d -m 700 "$ROOT/state/cache" "$ROOT/state/setup_logs" "$STAGE/base" "$STAGE/additional" "$STAGE/plugins" "$STAGE/zhi"
umask 077
exec >>"$LOG" 2>&1

date -Is
echo "ASSETS_BEGIN"
echo "root=$ROOT"
echo "carla=$CARLA"
echo "base_archive=$BASE_ARCHIVE"
echo "additional_archive=$ADDITIONAL_ARCHIVE"
echo "plugin_archive=$PLUGIN_ARCHIVE"
echo "zhiling_archive=$ZHILING_ARCHIVE"

echo "extracting base CARLA content"
tar -xzf "$BASE_ARCHIVE" -C "$STAGE/base" --strip-components=1
echo "extracting additional CARLA content"
tar -xzf "$ADDITIONAL_ARCHIVE" -C "$STAGE/additional" --strip-components=1
[[ -d "$STAGE/base/Content/Carla" ]]
[[ -d "$STAGE/additional/Content/Carla" ]]

echo "extracting competition plugins"
"$SEVENZ" x "$PLUGIN_ARCHIVE" -o"$STAGE/plugins" -y
echo "extracting ZhiLing scenes"
"$SEVENZ" x "$ZHILING_ARCHIVE" -o"$STAGE/zhi" -y
[[ -d "$STAGE/plugins/RoadRunnerCarlaContent" ]]
[[ -d "$STAGE/zhi/ZhiLing" ]]
[[ -z "$(find "$STAGE" -type l -print -quit)" ]]

echo "checking additional-content collisions"
conflicts=$(rsync -a --dry-run --checksum --existing --out-format='%i %n' \
  "$STAGE/additional/Content/Carla/" "$STAGE/base/Content/Carla/")
[[ -z "$conflicts" ]] || { echo "additional-content conflicts:"; echo "$conflicts"; exit 1; }

echo "installing base CARLA content"
mv "$STAGE/base/Content" "$CARLA/Unreal/CarlaUE4/Content"
echo "merging additional CARLA content"
rsync -a --ignore-existing "$STAGE/additional/Content/Carla/" "$CARLA/Unreal/CarlaUE4/Content/Carla/"
[[ ! -e "$CARLA/Unreal/CarlaUE4/Content/Carla/.version" ]]
printf '%s\n' 20231108_c5101a5 > "$CARLA/Unreal/CarlaUE4/Content/Carla/.version"

echo "installing ZhiLing under Content/ZhiLing"
[[ ! -e "$CARLA/Unreal/CarlaUE4/Content/ZhiLing" ]]
mv "$STAGE/zhi/ZhiLing" "$CARLA/Unreal/CarlaUE4/Content/ZhiLing"

echo "installing RoadRunner plugins"
for plugin in "$STAGE/plugins"/*; do
  [[ -d "$plugin" ]] || continue
  name=${plugin##*/}
  [[ ! -e "$CARLA/Unreal/CarlaUE4/Plugins/$name" ]]
  mv "$plugin" "$CARLA/Unreal/CarlaUE4/Plugins/$name"
done

echo "manifest"
{
  echo "carla_content_version=20231108_c5101a5"
  echo "base_archive=$(sha256sum "$BASE_ARCHIVE")"
  echo "additional_archive=$(sha256sum "$ADDITIONAL_ARCHIVE")"
  echo "plugin_archive=$(sha256sum "$PLUGIN_ARCHIVE")"
  echo "zhiling_archive=$(sha256sum "$ZHILING_ARCHIVE")"
  echo "content_dirs=$(find "$CARLA/Unreal/CarlaUE4/Content" -mindepth 1 -maxdepth 1 -type d -printf "%f " | tr -s " ")"
  echo "plugin_dirs=$(find "$CARLA/Unreal/CarlaUE4/Plugins" -mindepth 1 -maxdepth 1 -type d -printf "%f " | tr -s " ")"
} > "$STAGE/manifest.txt"
cat "$STAGE/manifest.txt"
echo "ASSETS_DONE"
