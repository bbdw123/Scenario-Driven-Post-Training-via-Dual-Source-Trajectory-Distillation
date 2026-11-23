#!/usr/bin/env bash
set -Eeuo pipefail

# Canonical closed-loop worker. Paths may be absolute or relative to ROOT, but
# are normalized once so a worker can never create ROOT/ROOT/... directories.
ROOT=$(realpath "${1:?task root}")
EVALUATOR_LD_LIBRARY_PATH=${LD_LIBRARY_PATH-}
export ONSITE_PROJECT_ROOT="$ROOT"
[[ -z "${ONSITE_SCENARIO_CONTROL_PROFILE+x}${ONSITE_SCENARIO_CONTROL_BINDING+x}" ]] || {
  echo "CLOSED_LOOP_WORKER_ERROR: retired scenario control environment is forbidden" >&2
  exit 2
}
MAP_OVERRIDE=${8:?CARLA map override}
PYTHONPATH="$ROOT" "$ROOT/env/uniad-py38/bin/python" - "$ROOT" "${7:?route id}" "$MAP_OVERRIDE" "${5:?run directory}" <<'PYMAP'
import hashlib
import json
import os
import sys
from pathlib import Path
from src.onsite_common.data_contract.raw.map_assets import (
    require_official_map_name, require_route_map_asset, require_official_opendrive_pin)
from src.onsite_common.experiments.identity import RunPaths
root_text, route_id, asset, run_text = sys.argv[1:]
root = Path(root_text).resolve()
town = require_official_map_name(asset)
require_route_map_asset(root, asset, town, route_id)
run = Path(run_text)
run = (run if run.is_absolute() else root / run).resolve()
paths = RunPaths.from_active_dir(root, run)
if asset.startswith('/Game/Carla/') and paths.identity.source not in ('b', 'b2d'):
    raise ValueError('native CARLA worker requires official B or B2D source')
snapshot = paths.experiment_dir / 'resolved_config.json'
if snapshot.is_symlink() or not snapshot.is_file():
    raise ValueError('worker requires the owned frozen resolved config')
claim = json.loads((paths.experiment_dir / 'claim.json').read_text())
if hashlib.sha256(snapshot.read_bytes()).hexdigest() != claim['config_sha256']:
    raise ValueError('worker resolved config SHA-256 differs from its experiment claim')
resolved = json.loads(snapshot.read_text())
binding = resolved['map_binding']
if (resolved['route']['route_id'] != route_id or binding['asset'] != asset
        or binding['town'] != town or resolved['map_asset'] != asset):
    raise ValueError('worker map differs from the frozen resolved config')
require_official_opendrive_pin(root, asset, binding['xodr_sha256'])
if not asset.startswith('/Game/'):
    raise ValueError('worker map asset must be an absolute /Game path')
PYMAP
DRIVE_MODE=${ONSITE_DRIVE_MODE:?closed-loop drive mode is required}
case "$DRIVE_MODE" in
  uniad|shadow)
    VARIANT=${UNIAD_VARIANT:?UniAD runner variant is required}
    SELECT_VARIANT="$ROOT/src/onsite_uniad/runtime/variants/select_uniad_variant.sh"
    [[ -x "$SELECT_VARIANT" ]] || { echo "CLOSED_LOOP_WORKER_ERROR: missing variant selector: $SELECT_VARIANT" >&2; exit 2; }
    if [[ ${ONSITE_PARALLEL_WORKER:-0} == 1 ]]; then
      echo "UNIAD_VARIANT_PRESELECTED=$VARIANT (parallel worker)"
    else
      bash "$SELECT_VARIANT" "$ROOT" "$VARIANT"
    fi
    case "$VARIANT" in
      optimized_tf32) export UNIAD_PRECISION=tf32 ;;
      amp_mixed) export UNIAD_PRECISION=amp_mixed ;;
      original_fp32) export UNIAD_PRECISION=fp32 ;;
      *) echo "CLOSED_LOOP_WORKER_ERROR: unsupported variant: $VARIANT" >&2; exit 2 ;;
    esac ;;
  teacher) VARIANT=teacher ;;
  *) echo "CLOSED_LOOP_WORKER_ERROR: invalid drive mode: $DRIVE_MODE" >&2; exit 2 ;;
esac
PORT=${2:?CARLA RPC port}
TM_PORT=${3:?traffic manager port}
GPU=${4:?UniAD CUDA-visible GPU}
RUN_ARG=${5:?run directory}
OUT_ARG=${6:?result directory}
ROUTE=${7:?route id}
case "$RUN_ARG" in /*) RUN=$(realpath -m "$RUN_ARG") ;; *) RUN=$(realpath -m "$ROOT/$RUN_ARG") ;; esac
case "$OUT_ARG" in /*) OUT=$(realpath -m "$OUT_ARG") ;; *) OUT=$(realpath -m "$ROOT/$OUT_ARG") ;; esac

CARLA="$ROOT/third_party/runtime/carla/source/CARLA_0.9.15"
REPO="$ROOT/third_party/official/competition/onsite-train-test-integration"
PY="$ROOT/env/uniad-py38/bin/python"
CARLA_EGG="$CARLA/PythonAPI/carla/dist/carla-0.9.15-py3.8-linux-x86_64.egg"
CARLA_PY="$CARLA/PythonAPI/carla"
CARLA_LAUNCHER="$ROOT/scripts/carla_runtime.sh"
CARLA_GPU_RANK=${CARLA_GPU_RANK:-0}
# Wall-clock bound only guards infrastructure. Original FP32 and Teacher use
# the unchanged official 60 game seconds; amp_mixed/optimized_tf32 use a run-local overlay.
WORKER_TIMEOUT_SECONDS=${WORKER_TIMEOUT_SECONDS:-3600}
if [[ "$VARIANT" == amp_mixed || "$VARIANT" == optimized_tf32 ]]; then
  BLOCKED_GAME_SECONDS=${ONSITE_AGENT_BLOCKED_GAME_SECONDS:?optimized runner requires resolved AgentBlockedTest seconds}
  BLOCKED_RULE_KIND=${ONSITE_AGENT_BLOCKED_RULE_KIND:?optimized runner requires resolved family policy rule}
  BLOCKED_MIN_SPEED_MPS=${ONSITE_AGENT_BLOCKED_MIN_SPEED_MPS:?optimized runner requires resolved blocked min speed}
else
  BLOCKED_GAME_SECONDS=60
  BLOCKED_MIN_SPEED_MPS=0.1
  BLOCKED_RULE_KIND=official_unmodified
  [[ -z "${ONSITE_AGENT_BLOCKED_GAME_SECONDS:-}" || "$ONSITE_AGENT_BLOCKED_GAME_SECONDS" == 60 ]] || {
    echo "CLOSED_LOOP_WORKER_ERROR: official runner AgentBlockedTest must remain 60 game seconds" >&2; exit 2;
  }
fi
[[ "$BLOCKED_GAME_SECONDS" =~ ^[0-9]+$ ]] && (( BLOCKED_GAME_SECONDS >= 1 )) || {
  echo "CLOSED_LOOP_WORKER_ERROR: invalid AgentBlockedTest game seconds: $BLOCKED_GAME_SECONDS" >&2; exit 2;
}
if [[ "$VARIANT" == amp_mixed || "$VARIANT" == optimized_tf32 ]] && (( BLOCKED_GAME_SECONDS > 60 )); then
  echo "CLOSED_LOOP_WORKER_ERROR: collection AgentBlockedTest exceeds 60 game seconds" >&2; exit 2
fi
case "$BLOCKED_MIN_SPEED_MPS" in
  0.1|0.2|0.3) ;;
  *) echo "CLOSED_LOOP_WORKER_ERROR: unsupported AgentBlockedTest min speed: $BLOCKED_MIN_SPEED_MPS" >&2; exit 2 ;;
esac
if [[ "$BLOCKED_RULE_KIND" != reviewed_fast_fail* && "$BLOCKED_MIN_SPEED_MPS" != 0.1 ]]; then
  echo "CLOSED_LOOP_WORKER_ERROR: non-fast-fail blocked min speed must remain official 0.1 m/s" >&2; exit 2
fi
CARLA_RUN="$RUN/carla"
ROUTES_FILE="$RUN/routes_${ROUTE}.xml"
LOG_DIR=${ONSITE_LOG_DIR:-$RUN/logs}

mkdir -p "$LOG_DIR" "$OUT"
PYTHONPATH="$ROOT" "$PY" -m src.onsite_uniad.runtime.variants.blocked_test_overlay \
  --root "$ROOT" --run-dir "$RUN" --result-dir "$OUT" \
  --variant "$VARIANT" --game-seconds "$BLOCKED_GAME_SECONDS" \
  --min-speed-mps "$BLOCKED_MIN_SPEED_MPS" --rule-kind "$BLOCKED_RULE_KIND" \
  >"$LOG_DIR/blocked_evaluator_binding.log"
[[ -s "$OUT/blocked_evaluator_binding.json" ]] || { echo "CLOSED_LOOP_WORKER_ERROR: blocked evaluator binding missing" >&2; exit 2; }
printf '%s\n' "$$" > "$RUN/worker.pid"
# Create the event stream even for a clean route.  An empty, explicit stream
# means "no recorded events"; a missing file would be an ambiguous/incomplete
# artifact for the offline analyser.
: > "$OUT/event_timeline_v1.jsonl"

die() { echo "CLOSED_LOOP_WORKER_ERROR: $*" >&2; exit 2; }
# The launcher records PID + /proc starttime, so a reused PID never becomes
# proof that this worker owns a process. The detached UE4 launch has no reliable
# numeric exit status; only its verified disappearance is retryable evidence.
proc_starttime() {
  local stat rest
  stat=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  rest=${stat#*) }
  [[ "$rest" != "$stat" ]] || return 1
  set -- $rest
  [[ $# -ge 20 ]] || return 1
  printf '%s' "${20}"
}
proc_zombie() {
  local state
  state=$(ps -o stat= -p "$1" 2>/dev/null | tr -d '[:space:]')
  [[ "$state" == Z* ]]
}
carla_process_state() {
  local current
  if ! current=$(proc_starttime "$CARLA_PID"); then return 1; fi
  [[ "$current" == "$CARLA_STARTTIME" ]] || return 2
  proc_zombie "$CARLA_PID" && return 1
  return 0
}
eval_process_owned() {
  local current command
  current=$(proc_starttime "$EVAL_PID") || return 1
  [[ "$current" == "$EVAL_STARTTIME" ]] || return 1
  command=$(tr '\0' ' ' < "/proc/$EVAL_PID/cmdline" 2>/dev/null) || return 1
  [[ "$command" == *'src.onsite_common.runtime.seeded_entrypoint'* && \
     "$command" == *"$ONSITE_SEED_MANIFEST"* ]]
}
kill_process_group() {
  local pid=${1:-} pgid
  [[ -n "$pid" ]] || return 0
  if ! kill -0 "$pid" 2>/dev/null || proc_zombie "$pid"; then return 0; fi
  [[ "$pid" == "$EVAL_PID" ]] && eval_process_owned || return 1
  pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]') || return 1
  [[ "$pgid" == "$pid" ]] || return 1
  kill -TERM -- "-$pid" 2>/dev/null || return 1
  for _ in $(seq 1 20); do
    if ! kill -0 "$pid" 2>/dev/null || proc_zombie "$pid"; then return 0; fi
    sleep 1
  done
  eval_process_owned || return 1
  kill -KILL -- "-$pid" 2>/dev/null || return 1
  for _ in $(seq 1 5); do
    if ! kill -0 "$pid" 2>/dev/null || proc_zombie "$pid"; then return 0; fi
    sleep 1
  done
  return 1
}
ports_released() {
  "$PY" - "$PORT" "$TM_PORT" <<'PYPORTS'
import socket
import sys
for raw in sys.argv[1:]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(('127.0.0.1', int(raw)))
        except OSError:
            raise SystemExit(1)
PYPORTS
}
resources_released() {
  ports_released || return 1
  [[ ! -e "$CARLA_RUN/carla.pid" && ! -e "$CARLA_RUN/xvfb.pid" && \
     ! -e "$CARLA_RUN/.carla-runtime.lock" ]] || return 1
  [[ -z "${CARLA_DISPLAY_LOCK:-}" || ! -e "$CARLA_DISPLAY_LOCK" ]]
}
wait_for_release() {
  for _ in $(seq 1 10); do
    resources_released && return 0
    sleep 1
  done
  return 1
}
write_infrastructure_marker() {
  local reason=$1 evidence=$2
  "$PY" - "$RUN/infrastructure_failure_v1.pending.json" "$reason" "$evidence" \
    "$ROUTE" "$PORT" "$TM_PORT" "${CARLA_PID:-}" "${CARLA_STARTTIME:-}" <<'PYMARKER'
import json
import pathlib
import sys
path, reason, evidence, route, rpc, tm, pid, starttime = sys.argv[1:]
payload = {
    'schema_version': 'closed_loop_infrastructure_failure_v1',
    'retryable': True,
    'reason': reason,
    'identity_evidence': evidence,
    'route_id': route,
    'carla_port': int(rpc),
    'traffic_manager_port': int(tm),
    'carla_pid': int(pid) if pid else None,
    'carla_starttime': int(starttime) if starttime else None,
}
pathlib.Path(path).write_text(json.dumps(payload, sort_keys=True, indent=2) + '\n', encoding='utf-8')
PYMARKER
}
EVAL_PID=
EVAL_STARTTIME=
CARLA_PID=
CARLA_STARTTIME=
CARLA_STARTED=0
CARLA_START_ATTEMPTED=0
cleanup() {
  local code=$? stop_status=0 cleanup_ok=1
  trap - EXIT
  set +e
  if ! kill_process_group "$EVAL_PID"; then
    echo "CLOSED_LOOP_WORKER_ERROR: evaluator cleanup refused unowned or live process" >&2
    code=2
    cleanup_ok=0
  fi
  if (( CARLA_STARTED )); then
    bash "$CARLA_LAUNCHER" "$ROOT" stop "$PORT" "$CARLA_GPU_RANK" "$CARLA_RUN" \
      >"$LOG_DIR/carla_stop.log" 2>&1
    stop_status=$?
    if (( stop_status != 0 )); then
      echo "CLOSED_LOOP_WORKER_ERROR: task-owned CARLA stop failed status=$stop_status log=$LOG_DIR/carla_stop.log" >&2
      code=2
      cleanup_ok=0
    fi
  fi
  if (( CARLA_START_ATTEMPTED || CARLA_STARTED )); then
    if ! wait_for_release; then
      echo "CLOSED_LOOP_WORKER_ERROR: RPC/TM port or task-owned runtime lock/PID remains after stop port=$PORT tm=$TM_PORT run=$CARLA_RUN" >&2
      code=2
      cleanup_ok=0
    fi
  fi
  if (( cleanup_ok )) && [[ -s "$RUN/infrastructure_failure_v1.pending.json" ]]; then
    mv -- "$RUN/infrastructure_failure_v1.pending.json" "$RUN/infrastructure_failure_v1.json" || code=2
  fi
  printf '%s\n' "$code" > "$RUN/exit.code"
  exit "$code"
}
trap cleanup EXIT
trap 'exit 143' INT TERM

[[ -x "$PY" ]] || die "missing pinned Python: $PY"
[[ -n "${ONSITE_SEED_MANIFEST:-}" ]] || die "ONSITE_SEED_MANIFEST is required for every live worker"
[[ -f "$ONSITE_SEED_MANIFEST" ]] || die "seed manifest missing: $ONSITE_SEED_MANIFEST"
SEED_VALUES=$(PYTHONPATH="$ROOT" "$PY" - "$ONSITE_SEED_MANIFEST" "$ROUTE" <<'PYSEED'
import sys
from src.onsite_common.experiments.seeds import read_seed_manifest
manifest = read_seed_manifest(sys.argv[1], route_id=sys.argv[2])
print(manifest["environment_seed"], manifest["traffic_manager_seed"])
PYSEED
) || die "seed manifest validation failed"
read -r HASH_SEED TM_SEED <<< "$SEED_VALUES"
export PYTHONHASHSEED="$HASH_SEED"
[[ -x "$CARLA_LAUNCHER" ]] || die "missing canonical CARLA launcher: $CARLA_LAUNCHER"
[[ -f "$CARLA_EGG" ]] || die "missing CARLA Python egg: $CARLA_EGG"
[[ -n "${ONSITE_ROUTE_XML:-}" ]] || die "ONSITE_ROUTE_XML is required"
[[ -f "$ONSITE_ROUTE_XML" ]] || die "route XML missing: $ONSITE_ROUTE_XML"
SHADOW_MODE=${ONSITE_TEACHER_SHADOW_MODE:?Teacher shadow mode is required}
OFFICIAL_TRAJECTORY_AGENT="$ROOT/third_party/official_trajectory/competition_20260915/official_uniad_trajectory_export.py"
OFFICIAL_TRAJECTORY_BRIDGE="$ROOT/src/onsite_uniad/runtime/official_trajectory_bridge"
OFFICIAL_TEACHER_BRIDGE="$ROOT/src/onsite_uniad/collection/official_bridge"
case "$DRIVE_MODE:$SHADOW_MODE" in
  uniad:off)
    TEAM_AGENT_PATH="$OFFICIAL_TRAJECTORY_AGENT" ;;
  shadow:observe)
    [[ "${ONSITE_SHADOW_RUNTIME_DIR:-}" == "$RUN" ]] || die "shadow runtime must equal the run directory"
    [[ -n "${ONSITE_TEACHER_SHADOW_VERSION:-}" ]] || die "shadow Teacher version is required"
    TEACHER_ASSET=$(PYTHONPATH="$ROOT" "$PY" - "$ROOT" "$ONSITE_TEACHER_SHADOW_VERSION" shadow_observation <<'PYTEACHER'
import os
import sys
from pathlib import Path
from src.onsite_common.teacher.versions import resolve_teacher
spec = resolve_teacher(sys.argv[2], root=Path(sys.argv[1]))
for name, value in spec.environment.items():
    if os.environ.get(name) != value:
        raise ValueError("registered Teacher environment mismatch: {}".format(name))
print(spec.shadow_agent_path, spec.agent_config)
PYTEACHER
) || die "shadow Teacher asset/capability verification failed"
    read -r SHADOW_AGENT_PATH TEACHER_CONFIG <<< "$TEACHER_ASSET"
    [[ -f "$SHADOW_AGENT_PATH" ]] || die "registered shadow agent missing: $SHADOW_AGENT_PATH"
    TEAM_AGENT_PATH="$OFFICIAL_TRAJECTORY_AGENT"
    export ONSITE_ROUTE_ID="$ROUTE" ;;
  teacher:off)
    case "${ONSITE_COLLECT_SENSOR:-}" in
      0) ;;
      1) ;;
      *) die "ONSITE_COLLECT_SENSOR must be 0 or 1" ;;
    esac
    [[ -n "${ONSITE_TEACHER_VERSION:-}" ]] || die "control Teacher version is required"
    TEACHER_ASSET=$(PYTHONPATH="$ROOT" "$PY" - "$ROOT" "$ONSITE_TEACHER_VERSION" <<'PYTEACHER'
import os
import sys
from pathlib import Path
from src.onsite_common.teacher.versions import resolve_teacher
spec = resolve_teacher(sys.argv[2], root=Path(sys.argv[1]))
# Only require raw_episode when actually collecting data (not just initializing sensors)
if os.environ.get("CAPTURE_UNIAD_FEATURES") == "1":
    raise RuntimeError("standalone Teacher raw collection has no adapter")
for name, value in spec.environment.items():
    if os.environ.get(name) != value:
        raise ValueError("registered Teacher environment mismatch: {}".format(name))
print(spec.agent_path, spec.agent_sha256, spec.control_agent_path,
      spec.agent_config, spec.generator_version)
PYTEACHER
) || die "control Teacher asset verification failed"
    read -r TEACHER_SOURCE_PATH TEACHER_AGENT_SHA256 TEACHER_CONTROL_AGENT TEACHER_CONFIG TEACHER_GENERATOR_VERSION <<< "$TEACHER_ASSET"
    [[ -f "$TEACHER_CONTROL_AGENT" ]] || die "registered Teacher control adapter missing"
    TEAM_AGENT_PATH="$OFFICIAL_TRAJECTORY_AGENT" ;;
  *) die "drive mode and shadow setting disagree: $DRIVE_MODE/$SHADOW_MODE" ;;
esac
[[ -f "$TEAM_AGENT_PATH" ]] || die "selected driving agent is missing: $TEAM_AGENT_PATH"
if [[ "$DRIVE_MODE" == teacher ]]; then
  [[ -f "$OFFICIAL_TEACHER_BRIDGE/uniad_b2d_agent.py" ]] || die "official Teacher base bridge missing"
else
  [[ -f "$OFFICIAL_TRAJECTORY_BRIDGE/uniad_b2d_agent.py" ]] || die "official UniAD base bridge missing"
fi
[[ $(sha256sum "$TEAM_AGENT_PATH" | cut -d' ' -f1) == 57acfc8d5490b4bdbca22eb902f523c844d22abfd834f06be1dc2ad7eaf443de ]] || die "official trajectory snapshot SHA-256 mismatch"
if [[ "$DRIVE_MODE" == teacher ]]; then
  CHECKPOINT="$TEACHER_SOURCE_PATH"
  CHECKPOINT_SHA256="$TEACHER_AGENT_SHA256"
  GENERATOR_VERSION="$TEACHER_GENERATOR_VERSION"
else
  CHECKPOINT=${UNIAD_CHECKPOINT:?UniAD checkpoint is required}
  [[ -f "$CHECKPOINT" ]] || die "missing UniAD checkpoint: $CHECKPOINT"
  CHECKPOINT_SHA256=$(sha256sum "$CHECKPOINT" | awk '{print $1}')
  GENERATOR_VERSION=uniad_closed_loop_v1
fi

"$PY" - "$ONSITE_ROUTE_XML" "$ROUTES_FILE" "$ROUTE" <<'PY'
import sys
import xml.etree.ElementTree as ET
src, dst, route_id = sys.argv[1:]
root = ET.parse(src).getroot()
matches = [node for node in root.findall('.//route') if node.get('id') == route_id]
if len(matches) != 1:
    raise SystemExit(f'route_selection_failed: id={route_id!r} matches={len(matches)}')
selected = ET.Element(root.tag, root.attrib)
selected.append(matches[0])
ET.ElementTree(selected).write(dst, encoding='utf-8', xml_declaration=True)
print(f'route_selection=PASS id={route_id} town={matches[0].get("town")}')
PY

PYTHONPATH="$ROOT" "$PY" - "$ROOT" "$RUN" "$ONSITE_ROUTE_XML" "$ROUTES_FILE" "$ROUTE" "$MAP_OVERRIDE" "$OUT/route_input_preparation.json" <<'PYROUTE'
import sys
from pathlib import Path
from src.onsite_common.experiments.identity import RunPaths
from src.onsite_common.runtime.route_input import prepare_explicit_route, prepare_selected_route
root, run, source, selected, route_id, map_asset, report = sys.argv[1:]
paths = RunPaths.from_active_dir(Path(root), Path(run))
if (paths.identity.source == "b2d"
        or os.environ.get("ONSITE_ROUTE_SOURCE_KIND") == "official_b2d_v004_xml"):
    result = prepare_explicit_route(
        Path(selected), Path(source), route_id, Path(root), map_asset, Path(report),
        source_kind="official_b2d_v004_xml")
else:
    result = prepare_selected_route(
        Path(selected), Path(source), route_id, Path(root), map_asset, Path(report))
print("route_input_preparation=", result)
PYROUTE

"$PY" - "$ROUTES_FILE" "$RUN/asset_metadata.json" "$CHECKPOINT" "$CHECKPOINT_SHA256" "$ROUTE" "$ONSITE_ROUTE_XML" "${ONSITE_ROUTE_SOURCE_KIND:-configured_project_source}" "$VARIANT" "$DRIVE_MODE" "$GENERATOR_VERSION" "$BLOCKED_GAME_SECONDS" "$BLOCKED_MIN_SPEED_MPS" "$BLOCKED_RULE_KIND" "$SENSOR_TAP_HZ" "$ONSITE_HEAVY_CAPTURE_HZ" <<'PY'
import json
import pathlib
import sys
import os
import xml.etree.ElementTree as ET

route_file, metadata_file, checkpoint, checkpoint_sha256, route_id, route_source, route_source_kind, runner_variant, drive_mode, generator_version, blocked_seconds, blocked_min_speed, blocked_rule, runtime_hz, heavy_hz = sys.argv[1:]
route = ET.parse(route_file).getroot().find('.//route')
if route is None or route.get('id') != route_id:
    raise SystemExit('metadata_route_selection_failed')
scenario = route.find('./scenarios/scenario')
if scenario is None or not scenario.get('type'):
    raise SystemExit('metadata_scenario_type_missing')
metadata = {
    'schema_version': 'closed_loop_asset_v1',
    'evaluator_namespace': 'b2d_proxy',
    'generator_version': generator_version,
    'drive_mode': drive_mode,
    'control_authority': 'teacher' if drive_mode == 'teacher' else 'uniad',
    'canonical': False,
    'purpose': 'closed_loop_experiment',
    'route_id': route_id,
    'town': route.get('town'),
    'scenario_family': scenario.get('type'),
    'scenario_name': scenario.get('name'),
    'checkpoint_path': checkpoint,
    'checkpoint_sha256': checkpoint_sha256,
    'runner_variant': runner_variant,
    'leaderboard_ruleset_variant': ('collection_accelerated_blocked' if runner_variant in ('amp_mixed', 'optimized_tf32') else 'official_unmodified'),
    'agent_blocked_game_seconds': int(blocked_seconds),
    'agent_blocked_min_speed_mps': float(blocked_min_speed),
    'blocked_policy_rule_kind': blocked_rule,
    'collection_accelerated_blocked_seconds': (int(blocked_seconds) if runner_variant in ('amp_mixed', 'optimized_tf32') else None),
    'runtime_hz': float(runtime_hz),
    'heavy_hz': float(heavy_hz),
    'route_source': route_source,
    'route_source_kind': route_source_kind,
    'capture': {
        'features': 'enabled_if_requested',
        'native_capture_profile': os.environ.get('ONSITE_CAPTURE_PROFILE', 'compact'),
        'images_saved': False,
        'runtime_hz': float(runtime_hz),
        'heavy_hz': float(heavy_hz),
        'timestamp_source': 'carla_elapsed_seconds',
    },
}
pathlib.Path(metadata_file).write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding='utf-8')
PY

# The generic runtime owns the CARLA-side paths and writes them to
# runtime.env.  Keep only the explicit project additions here so the same
# source file can be consumed by UniAD, VAD, and adversarial workers.
export CARLA_PYTHONPATH_EXTRA="$CARLA/PythonAPI:$REPO/leaderboard:$REPO/leaderboard/team_code:$REPO/scenario_runner:$ROOT/third_party/upstream:$ROOT/third_party/upstream/Bench2DriveZoo:$ROOT/third_party/upstream/Bench2DriveZoo/adzoo:$ROOT/third_party/carla_garage/Bench2Drive/leaderboard/team_code"
export PYTHONPATH="$ROOT:$CARLA_EGG:$CARLA_PY:$CARLA_PYTHONPATH_EXTRA"
"$PY" - <<'PY'
import carla
assert hasattr(carla, 'TrafficLightState'), (carla.__file__, getattr(carla, '__version__', None))
import agents
import srunner
import json, os
options = json.loads(os.environ.get("ONSITE_SUPERVISION_CONFIG", '{"enabled": false}'))
if options["enabled"]:
    from src.onsite_common.collection.supervision.sources import load_official
    root = os.environ["PYTHONPATH"].split(":")[0]
    collector, _ = load_official(root, "collector")
    prepare, _ = load_official(root, "prepare")
    assert callable(collector.Env_Manager.get_bounding_boxes)
    assert callable(prepare.preprocess)
    print("official_supervision_dependency_gate=PASS")
print('dependency_gate=PASS', carla.__file__)
PY

# Fail before starting CARLA if the official UniAD integration drifts.
if [[ "$DRIVE_MODE" != teacher ]]; then (
  cd "$REPO"
  "$PY" - "$ROOT" "$REPO" <<'PYMODEL'
import importlib
import sys
from pathlib import Path
root, official = map(Path, sys.argv[1:])
expected = (root / "third_party/upstream/Bench2DriveZoo").resolve()
for link in (official / "Bench2DriveZoo", official / "leaderboard/Bench2DriveZoo"):
    if not link.is_symlink() or link.resolve() != expected:
        raise SystemExit("UniAD official integration binding invalid: {}".format(link))
anchor = official / "Bench2DriveZoo/data/others/b2d_motion_anchor_infos_mode6.pkl"
if not anchor.is_file():
    raise SystemExit("UniAD motion anchor missing: {}".format(anchor))
importlib.import_module("Bench2DriveZoo.team_code.pid_controller")
print("uniad_integration_gate=PASS", anchor)
PYMODEL
) || die "UniAD official integration gate failed"; fi

# The evaluator must load our full competition map override, not only the Town suffix.
[[ $(grep -Fc 'map_to_load = os.environ.get("CARLA_MAP_OVERRIDE", town)' \
  "$REPO/leaderboard/leaderboard/leaderboard_evaluator.py") -eq 1 ]] || \
  die "official evaluator no longer consumes the full CARLA map override"
[[ $(grep -Fc 'self.client.load_world(map_to_load, reset_settings=False)' \
  "$REPO/leaderboard/leaderboard/leaderboard_evaluator.py") -eq 1 ]] || \
  die "official evaluator map load call changed"

# The pinned official evaluator must consume the TM seed that this worker passes.
[[ $(grep -Fc 'self.traffic_manager.set_random_device_seed(args.traffic_manager_seed)'   "$REPO/leaderboard/leaderboard/leaderboard_evaluator.py") -eq 1 ]] ||   die "official evaluator no longer applies traffic_manager_seed"

if ! command -v nvidia-smi >/dev/null; then die "nvidia-smi is required for resource gate"; fi
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader > "$RUN/resource_snapshot.csv"
grep -Eq "^${CARLA_GPU_RANK},|^${GPU}," "$RUN/resource_snapshot.csv" || die "requested GPU is absent: uniad=$GPU carla=$CARLA_GPU_RANK"
"$PY" - "$PORT" "$TM_PORT" <<'PY'
import socket
import sys
for raw in sys.argv[1:]:
    port = int(raw)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(('127.0.0.1', port))
    except OSError as exc:
        raise SystemExit('worker port occupied: {} ({})'.format(port, exc))
    finally:
        sock.close()
PY

CARLA_START_ATTEMPTED=1
if ! bash "$CARLA_LAUNCHER" "$ROOT" start "$PORT" "$CARLA_GPU_RANK" "$CARLA_RUN" "$MAP_OVERRIDE" >"$LOG_DIR/carla_start.log" 2>&1; then
  # The launcher's mixed "exit or ownership changed" diagnostic alone is not
  # sufficient for retry. Require a task-local UE4 fatal record as well.
  if grep -Fq 'HEADLESS_CARLA_ERROR: UE4Editor exited or ownership changed before RPC listener' "$LOG_DIR/carla_start.log" && \
     [[ -s "$CARLA_RUN/logs/carla.log" ]] && \
     grep -Eiq 'Fatal error|Assertion failed|SIGSEGV|Signal 11|core dumped' "$CARLA_RUN/logs/carla.log"; then
    write_infrastructure_marker carla_exited_before_rpc "$CARLA_RUN/logs/carla.log"
  fi
  die "CARLA launcher failed; see $LOG_DIR/carla_start.log"
fi
CARLA_STARTED=1
[[ -s "$CARLA_RUN/carla.pid" && -s "$CARLA_RUN/carla.pid.identity" ]] || die "CARLA launcher omitted task-owned PID identity"
CARLA_PID=$(<"$CARLA_RUN/carla.pid")
[[ "$CARLA_PID" =~ ^[0-9]+$ ]] || die "invalid CARLA PID record"
[[ $(sed -n 's/^pid=//p' "$CARLA_RUN/carla.pid.identity") == "$CARLA_PID" ]] || die "CARLA PID identity mismatch"
CARLA_STARTTIME=$(sed -n 's/^starttime=//p' "$CARLA_RUN/carla.pid.identity")
[[ "$CARLA_STARTTIME" =~ ^[0-9]+$ ]] || die "invalid CARLA starttime identity"
carla_process_state || die "task-owned CARLA exited or ownership changed before evaluator launch"
[[ -s "$CARLA_RUN/rpc.ready" ]] || die "CARLA launcher returned without rpc.ready"
[[ -f "$CARLA_RUN/runtime.env" ]] || die "CARLA launcher returned without runtime.env"
bash -n "$CARLA_RUN/runtime.env" || die "generated runtime.env is not valid shell: $CARLA_RUN/runtime.env"
# shellcheck disable=SC1090
source "$CARLA_RUN/runtime.env"
[[ "${CARLA_RPC_PORT:-}" == "$PORT" ]] || die "runtime.env RPC mismatch: expected=$PORT observed=${CARLA_RPC_PORT:-missing}"
[[ "${CARLA_RUNTIME_RUN_DIR:-}" == "$CARLA_RUN" ]] || die "runtime.env run mismatch: expected=$CARLA_RUN observed=${CARLA_RUNTIME_RUN_DIR:-missing}"
[[ "${CARLA_INITIAL_MAP_ASSET:-}" == "$MAP_OVERRIDE" ]] || die "runtime.env initial map mismatch: expected=$MAP_OVERRIDE observed=${CARLA_INITIAL_MAP_ASSET:-missing}"
[[ "${CARLA_INITIAL_MAP_XODR_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] || die "runtime.env initial map XODR SHA-256 missing"

ROUTE_TOWN=$("$PY" - "$ROUTES_FILE" <<'PYTOWN'
import sys
import xml.etree.ElementTree as ET
route = ET.parse(sys.argv[1]).getroot().find("route")
if route is None or not route.get("town"):
    raise SystemExit("selected route Town missing")
print(route.get("town"))
PYTOWN
)
PYTHONPATH="$ROOT:${PYTHONPATH:-}" "$PY" -m src.onsite_common.runtime.map_startup \
  --root "$ROOT" --port "$PORT" --asset "$MAP_OVERRIDE" --town "$ROUTE_TOWN" --route-id "$ROUTE" \
  --output "$OUT/map_startup.json" \
  >"$LOG_DIR/map_startup.log" 2>&1 || die "official CARLA map startup check failed; see $LOG_DIR/map_startup.log"

export CARLA_USE_EXTERNAL=1
export SCENARIO_RUNNER_ROOT="$REPO/scenario_runner" LEADERBOARD_ROOT="$REPO/leaderboard" CHALLENGE_TRACK_CODENAME=SENSORS
export TEAM_AGENT="$TEAM_AGENT_PATH"
mkdir -p "$OUT/official_trajectory"
export TRAJECTORY_OUTPUT_DIR="$OUT/official_trajectory"
if [[ "$DRIVE_MODE" == teacher ]]; then
  export PYTHONPATH="$ROOT/src/onsite_uniad/collection/official_bridge:$ROOT:${PYTHONPATH:-}"
else
  if [[ "$DRIVE_MODE" == uniad && "$VARIANT" == original_fp32 ]]; then
    # The manual's FP32 path uses the upstream Bench2DriveZoo agent as the
    # unmodified official wrapper base. The headless worker supplies actual
    # project ports/checkpoint instead of the upstream shell's hard-coded ones.
    UPSTREAM_UNIAD_AGENT="$ROOT/third_party/upstream/Bench2DriveZoo/team_code/uniad_b2d_agent.py"
    [[ -f "$UPSTREAM_UNIAD_AGENT" ]] || die "official FP32 UniAD base missing"
    [[ $(sha256sum "$UPSTREAM_UNIAD_AGENT" | cut -d' ' -f1) == 91985e9dbe82a333440bf9a9af882a34e3e96d1365793a3dd7d5cffcdae41147 ]] || die "official FP32 UniAD base SHA-256 mismatch"
    export PYTHONPATH="$ROOT:$ROOT/third_party/upstream/Bench2DriveZoo/team_code:${PYTHONPATH:-}"
  else
    export PYTHONPATH="$ROOT:$OFFICIAL_TRAJECTORY_BRIDGE:${PYTHONPATH:-}"
  fi
fi
if [[ "$DRIVE_MODE" == teacher ]]; then
  export TEAM_CONFIG="$TEACHER_CONFIG"
else
  export TEAM_CONFIG="$ROOT/third_party/upstream/Bench2DriveZoo/adzoo/uniad/configs/stage2_e2e/base_e2e_b2d.py+$CHECKPOINT+route$ROUTE"
fi
export CHECKPOINT_ENDPOINT="$OUT/result.json" SAVE_PATH="$OUT/record" TIMELINE_PATH="$OUT/frame_timeline_v1.json"
if [[ "$DRIVE_MODE" == uniad && "$VARIANT" == original_fp32 ]]; then
  # The official CSV wrapper requests SAVE_PATH empty; the upstream UniAD base
  # otherwise writes redundant camera/BEV artifacts in addition to its CSV.
  export SAVE_PATH=
fi
# The unmodified PDM-Lite base agent reads ROUTES when it creates its record path.
export ROUTES="$ROUTES_FILE"
COLLECT_SENSOR=${ONSITE_COLLECT_SENSOR:-1}
case "$COLLECT_SENSOR" in
  0) unset SENSOR_TAP_ROOT; export SENSOR_TAP_MODE=disabled ;;
  1) [[ -n "${SENSOR_TAP_HZ:-}" && -n "${ONSITE_HEAVY_CAPTURE_HZ:-}" ]] || die "collection frequencies must come from the stage profile"; export SENSOR_TAP_ROOT="$OUT/sensor_stream_v1" SENSOR_TAP_MODE=required SENSOR_TAP_HZ ONSITE_HEAVY_CAPTURE_HZ ;;
  *) die "ONSITE_COLLECT_SENSOR must be 0 or 1" ;;
esac
export METRIC_INFO_PATH="$OUT/metric_info_v1.jsonl" EVENT_TIMELINE_PATH="$OUT/event_timeline_v1.jsonl"
if [[ "${ONSITE_ROUTE_SOURCE_KIND:-}" == "official_b2d_v004_xml" ]]; then
  export CARLA_MAP_OVERRIDE="$ROUTE_TOWN"
else
  export CARLA_MAP_OVERRIDE="$MAP_OVERRIDE"
fi
export ROUTES_SUBSET="$ROUTE" CUDA_VISIBLE_DEVICES="$GPU"
export IS_BENCH2DRIVE=1 RECORD_PATH= RESUME=False REPETITIONS=1 SAVE_IMAGES=0
export CAPTURE_UNIAD_FEATURES="$COLLECT_SENSOR" SCHEMA_VERSION=closed_loop_frame_v1
export EVALUATOR_NAMESPACE=b2d_proxy GENERATOR_VERSION="$GENERATOR_VERSION"

# carla_runtime.sh sources runtime.env, which may replace PYTHONPATH. Keep the
# project package importable when the evaluator executes from the official repo.
if [[ -n "$EVALUATOR_LD_LIBRARY_PATH" ]]; then
  export LD_LIBRARY_PATH="$EVALUATOR_LD_LIBRARY_PATH"
else
  unset LD_LIBRARY_PATH
fi
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
cd "$REPO"
if [[ "$VARIANT" == amp_mixed || "$VARIANT" == optimized_tf32 ]]; then
  export ONSITE_LEADERBOARD_OVERLAY="$RUN/blocked_evaluator_overlay"
else
  unset ONSITE_LEADERBOARD_OVERLAY
fi
setsid "$PY" -m src.onsite_common.runtime.seeded_entrypoint \
  --manifest "$ONSITE_SEED_MANIFEST" --applied-output "$RUN/applied_seeds.json" \
  --script leaderboard/leaderboard/leaderboard_evaluator.py -- \
  --routes="$ROUTES_FILE" --repetitions=1 --track=SENSORS --checkpoint="$CHECKPOINT_ENDPOINT" \
  --agent="$TEAM_AGENT" --agent-config="$TEAM_CONFIG" --debug=0 --record= \
  --port="$PORT" --traffic-manager-port="$TM_PORT" --traffic-manager-seed="$TM_SEED" --gpu-rank="$CARLA_GPU_RANK" \
  >"$LOG_DIR/evaluator.log" 2>&1 &
EVAL_PID=$!
EVAL_STARTTIME=$(proc_starttime "$EVAL_PID") || die "cannot record evaluator process identity"
printf '%s\n' "$EVAL_PID" > "$RUN/evaluator.pid"
# Infrastructure timeout measures lack of CARLA game-time progress. A slow but
# advancing UniAD route can exceed the configured seconds in wall time.
latest_evaluator_game_time() {
  tail -c 16384 "$LOG_DIR/evaluator.log" | awk '
    match($0, /Game time = [0-9]+(\.[0-9]+)?/) {
      last = substr($0, RSTART + 12, RLENGTH - 12)
    }
    END { if (last != "") print last }
  '
}
refresh_evaluator_deadline() {
  local observed
  observed=$(latest_evaluator_game_time)
  [[ -n "$observed" ]] || return 0
  if [[ -n "$last_game_time" ]] && ! awk -v current="$observed" -v prior="$last_game_time" \
      'BEGIN { exit !(current + 0 > prior + 0) }'; then
    return 0
  fi
  last_game_time=$observed
  deadline=$((SECONDS + WORKER_TIMEOUT_SECONDS))
}

last_game_time=
deadline=$((SECONDS + WORKER_TIMEOUT_SECONDS))
timed_out=0
while kill -0 "$EVAL_PID" 2>/dev/null; do
  state=$(ps -o stat= -p "$EVAL_PID" 2>/dev/null | tr -d ' ' || true)
  [[ "$state" == Z* ]] && break
  if carla_process_state; then
    :
  else
    carla_status=$?
    if (( carla_status == 1 )); then
      write_infrastructure_marker owned_carla_process_exited "$CARLA_RUN/carla.pid.identity"
      die "verified task-owned CARLA UE4 process exited during evaluator pid=$CARLA_PID"
    fi
    die "CARLA process identity changed during evaluator pid=$CARLA_PID"
  fi
  refresh_evaluator_deadline
  if (( SECONDS >= deadline )); then
    echo "CLOSED_LOOP_WORKER_ERROR: evaluator game-time progress stalled for ${WORKER_TIMEOUT_SECONDS}s last_game_time=${last_game_time:-none}" >&2
    timed_out=1
    kill_process_group "$EVAL_PID"
    break
  fi
  sleep 2
done
set +e
wait "$EVAL_PID"
eval_status=$?
set -e
EVAL_PID=
if (( timed_out )); then die "evaluator timed out"; fi
[[ -s "$CHECKPOINT_ENDPOINT" ]] || { tail -n 80 "$LOG_DIR/evaluator.log" >&2 || true; die "evaluator exited without result.json"; }
# The official evaluator returns nonzero when an auxiliary criterion such as
# MinSpeedTest fails even though it has written a complete, eligible route
# result. Preserve that score and let the project verifier classify the route;
# only tolerate the exit when the immutable result is fully terminal.
if (( eval_status != 0 )); then
  if ! "$PY" - "$CHECKPOINT_ENDPOINT" <<'PYRESULT'
import json
import sys

try:
    from src.onsite_common.evaluation.closed_loop_scorecards import (
        has_scored_driving_outcome,
    )
    with open(sys.argv[1], "r", encoding="utf-8") as stream:
        result = json.load(stream)
    checkpoint = result.get("_checkpoint")
    records = checkpoint.get("records") if isinstance(checkpoint, dict) else None
    status = records[0].get("status") if isinstance(records, list) and len(records) == 1 and isinstance(records[0], dict) else None
    valid = (
        result.get("entry_status") == "Finished"
        and result.get("eligible") is True
        and has_scored_driving_outcome(status)
    )
except (ImportError, OSError, ValueError, TypeError, AttributeError, IndexError):
    valid = False
sys.exit(0 if valid else 1)
PYRESULT
  then
    tail -n 80 "$LOG_DIR/evaluator.log" >&2 || true
    die "evaluator exited with status $eval_status and no complete eligible result"
  fi
  echo "CLOSED_LOOP_WORKER_WARN: evaluator status=$eval_status but result.json is complete and eligible; preserving score" >&2
fi
# Check if CARLA terminated after the evaluator finished. If the CARLA
# process is no longer running but the result is complete, record this
# as an infrastructure marker so the parent can handle it appropriately.
if (( CARLA_STARTED )); then
  if ! pid_running "$CARLA_PID" 2>/dev/null; then
    write_infrastructure_marker carla_exited_after_scoring "$CARLA_RUN/logs/carla.log"
    echo "CLOSED_LOOP_WORKER_WARN: CARLA exited after scoring route=$ROUTE pid=$CARLA_PID" >&2
  fi
fi

echo "CLOSED_LOOP_WORKER=PASS route=$ROUTE result=$CHECKPOINT_ENDPOINT"
