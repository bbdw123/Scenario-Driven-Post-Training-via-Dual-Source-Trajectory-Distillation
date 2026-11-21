#!/usr/bin/env bash
# Shared stage profile. A model provider must be selected explicitly.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
usage() {
  echo "usage: scripts/stage.sh <validation|stage1> <closed-loop|train> --model uniad|vad [options]"
}
if [[ $# -eq 1 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  usage
  exit 0
fi
if [[ $# -lt 3 ]]; then usage >&2; exit 2; fi
stage=$1
command=$2
shift 2
case "$stage" in validation|stage1) ;; *) echo "unknown stage profile: $stage" >&2; exit 2;; esac
case "$command" in closed-loop|train) ;; *) echo "unsupported stage command: $command" >&2; exit 2;; esac
model=
forwarded=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      [[ $# -ge 2 && -z "$model" ]] || { echo "exactly one --model is required" >&2; exit 2; }
      model=$2; shift 2;;
    --model=*)
      [[ -z "$model" ]] || { echo "exactly one --model is required" >&2; exit 2; }
      model=${1#--model=}; shift;;
    --stage|--stage=*) echo "stage is supplied by scripts/stage.sh" >&2; exit 2;;
    *) forwarded+=("$1"); shift;;
  esac
done
case "$model" in
  uniad) ;;
  vad) echo "VAD $command provider is not registered" >&2; exit 2;;
  *) echo "--model uniad|vad is required" >&2; exit 2;;
esac
exec "$ROOT/scripts/onsite.sh" "$command" --stage "$stage" "${forwarded[@]}"
