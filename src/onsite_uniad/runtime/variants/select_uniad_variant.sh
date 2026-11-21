#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=$(realpath "${1:?task root}")
VARIANT=${2:?variant: amp_mixed, original_fp32, or optimized_tf32}
case "$VARIANT" in amp_mixed|original_fp32|optimized_tf32) ;; *) echo "VARIANT_ERROR: unsupported variant: $VARIANT" >&2; exit 2 ;; esac
MANIFEST="$ROOT/protocol/manifests/uniad_variants.json"
SOURCE="$ROOT/protocol/manifests/variants/$VARIANT"
AGENT_TARGET="$ROOT/third_party/official/competition/onsite-train-test-integration/leaderboard/team_code/uniad_b2d_trajectory_agent.py"
TRANSFORMER_TARGET="$ROOT/third_party/upstream/Bench2DriveZoo/mmcv/models/modules/transformer.py"
DECODER_TARGET="$ROOT/third_party/upstream/Bench2DriveZoo/mmcv/core/bbox/coder/detr3d_track_coder.py"
for path in "$MANIFEST" "$SOURCE/uniad_b2d_trajectory_agent.py" "$SOURCE/transformer.py" "$SOURCE/detr3d_track_coder.py" "$AGENT_TARGET" "$TRANSFORMER_TARGET" "$DECODER_TARGET"; do
  [[ -f "$path" ]] || { echo "VARIANT_ERROR: missing path: $path" >&2; exit 2; }
done

if [[ ${ONSITE_PARALLEL_WORKER:-0} != 1 ]]; then
python3 - "$ROOT" <<'PY'
import os, sys
from pathlib import Path
root = sys.argv[1]
ancestors = {os.getpid()}
cursor = os.getpid()
while cursor > 1:
    try:
        stat = (Path('/proc') / str(cursor) / 'stat').read_text()
        parent = int(stat.rsplit(')', 1)[1].split()[1])
    except (FileNotFoundError, PermissionError, ValueError, IndexError):
        break
    ancestors.add(parent)
    if parent == cursor:
        break
    cursor = parent
for proc in Path('/proc').glob('[0-9]*'):
    try:
        pid = int(proc.name)
        if pid in ancestors: continue
        cmd = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
    except (FileNotFoundError, PermissionError, ValueError):
        continue
    if 'select_uniad_variant.sh' in cmd:
        continue
    if root in cmd and any(x in cmd for x in ('UE4Editor', 'leaderboard_evaluator.py', 'src/onsite_uniad/runtime/worker/closed_loop.sh')):
        raise SystemExit('VARIANT_ERROR: owned CARLA/evaluator process active: pid={} cmd={}'.format(pid, cmd))
PY

fi
python3 - "$MANIFEST" "$VARIANT" "$SOURCE" "$AGENT_TARGET" "$TRANSFORMER_TARGET" "$DECODER_TARGET" <<'PY'
import hashlib, json, os, pathlib, shutil, sys
manifest_path, variant, source, agent_target, transformer_target, decoder_target = sys.argv[1:]
manifest = json.loads(pathlib.Path(manifest_path).read_text())
expected = manifest['variants'][variant]['sha256']
targets = {'uniad_b2d_trajectory_agent.py': pathlib.Path(agent_target), 'transformer.py': pathlib.Path(transformer_target), 'detr3d_track_coder.py': pathlib.Path(decoder_target)}
for name, target in targets.items():
    src = pathlib.Path(source) / name
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != expected[name]: raise SystemExit('VARIANT_ERROR: snapshot hash mismatch: {}'.format(name))
    current = hashlib.sha256(target.read_bytes()).hexdigest()
    if current == expected[name]:
        continue  # already at target variant; idempotent for parallel workers
    temp = target.with_name(target.name + '.variant.tmp')
    shutil.copyfile(src, temp); os.chmod(temp, 0o644); os.replace(temp, target)
marker = pathlib.Path(manifest_path).parent / 'selected_uniad_variant'
if not (marker.is_file() and marker.read_text().strip() == variant):
    temp = marker.with_name(marker.name + '.tmp'); temp.write_text(variant + chr(10), encoding='utf-8'); os.chmod(temp, 0o644); os.replace(temp, marker)
print('UNIAD_VARIANT_SELECTED={} precision={}'.format(variant, manifest['variants'][variant]['precision']))
PY
