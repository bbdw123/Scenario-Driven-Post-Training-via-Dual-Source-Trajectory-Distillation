#!/usr/bin/env python3
"""Single public Python command router for the OnSite project.

Implementation lives in the domain packages under ``src``.  This module keeps
one stable command surface so a new route or experiment never needs a new
script file.
"""
from __future__ import annotations

import importlib
import runpy
import sys
from typing import Sequence

RUNPY_ONLY = {
    "failure-download", "failure-table", "failure-report",
}

COMMANDS = {
    "closed-loop": "src.onsite_common.runtime.closed_loop",
    "closed-loop-series": "src.onsite_common.runtime.closed_loop_series",
    "series-status": "src.onsite_common.runtime.series_dashboard",
    "series-stop": "src.onsite_common.runtime.series.control",
    "training-status": "src.onsite_common.runtime.training_dashboard",
    "preflight": "src.onsite_uniad.workflows.prepare.preflight",
    "derive": "src.onsite_uniad.collection.representation.builder",
    "audit": "src.onsite_common.collection.sensor_audit",
    # Post-training has one public entry point. train is a pipeline mode,
    # not a second command that aliases the same orchestration.
    "posttraining": "src.onsite_uniad.training.posttraining_v1",
    "parity": "src.onsite_uniad.native.loader_parity",
    "native-forward": "src.onsite_uniad.workflows.prepare.native_forward",
    "native-loader": "src.onsite_uniad.workflows.prepare.native_loader",
    "resource": "src.onsite_common.runtime.resource_cli",
    "build-episode": "src.onsite_uniad.collection.metric_adapter",
    "budget": "src.onsite_common.runtime.collection_budget",
    "inventory": "src.onsite_common.routes.inventory_cli",
    "competition-evaluator-check": "src.onsite_common.evaluation.competition_v1",
    "teacher-version": "src.onsite_common.teacher.versions",
    "assess-student": "src.onsite_common.analysis.teacher_assessment",
    "derive-advantage": "src.onsite_common.analysis.advantage",
    "observation-replay-audit": "src.onsite_common.analysis.observation_replay",
    "batch-analysis": "src.onsite_common.analysis.batch",
    "failure-download": "src.onsite_common.analysis.b2d_failure.download_sources",
    "failure-table": "src.onsite_common.analysis.b2d_failure.build_canonical_table",
    "failure-report": "src.onsite_common.analysis.b2d_failure.plot_report",
}


def _usage() -> str:
    names = ", ".join(COMMANDS)
    return f"usage: scripts/onsite.sh <command> [command options]\ncommands: {names}"


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        print(_usage())
        return 0 if args else 2
    command = args.pop(0)
    module_name = COMMANDS.get(command)
    if module_name is None:
        print(f"unknown command: {command}\n{_usage()}", file=sys.stderr)
        return 2
    sys.argv = [module_name, *args]
    if command in RUNPY_ONLY:
        runpy.run_module(module_name, run_name="__main__")
        return 0
    module = importlib.import_module(module_name)
    entry = getattr(module, "main", None)
    if entry is None:
        raise RuntimeError(f"registered command has no main(): {command}")
    result = entry()
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
