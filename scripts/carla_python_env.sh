#!/usr/bin/env bash
# Sourced by the public CLI and CARLA runtime; caller defines the project ROOT.
if [[ -z "${ROOT:-}" ]]; then
  echo "carla_python_env: ROOT is required" >&2
  return 2
fi
CARLA_EGG=${CARLA_PYTHON_EGG:-$ROOT/third_party/runtime/carla/source/CARLA_0.9.15/PythonAPI/carla/dist/carla-0.9.15-py3.8-linux-x86_64.egg}
CARLA_PY_ROOT=${CARLA_PYTHON_ROOT:-$ROOT/third_party/runtime/carla/source/CARLA_0.9.15/PythonAPI/carla}
