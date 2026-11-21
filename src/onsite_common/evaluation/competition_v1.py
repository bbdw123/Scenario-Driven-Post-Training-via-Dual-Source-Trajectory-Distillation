"""Strict boundary for the official OnSite competition evaluator.

The evaluator source is vendored as a read-only snapshot under
``third_party/official_evaluation/competition_v1``.  This module does not
reimplement any score formula and never converts a ``b2d_proxy`` result into a
competition score.  It only audits the declared official entrypoint and runs it
when all of its imports are actually available.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from src.onsite_common.evaluation.base import EvaluatorAdapter


OFFICIAL_SCORED_STATUSES = frozenset({"evaluated", "algorithm_failure_incomplete_eval"})


class OfficialEvaluatorUnavailable(RuntimeError):
    """Raised when the official evaluator cannot be executed safely."""


@dataclass(frozen=True)
class OfficialEvaluatorSpec:
    """Resolved source and manifest paths for one official evaluator version."""

    root: Path
    source_repository: str
    source_branch: str
    source_commit: str
    entrypoint: Path
    source_document: Path
    manifest_path: Path

    @classmethod
    def discover(cls, root: Optional[Path] = None) -> "OfficialEvaluatorSpec":
        project_root = Path(__file__).resolve().parents[3]
        resolved_root = Path(root) if root is not None else (
            project_root / "third_party" / "official_evaluation" / "competition_v1"
        )
        resolved_root = resolved_root.resolve()
        manifest_path = resolved_root / "SOURCE_MANIFEST.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"official evaluator manifest is missing: {manifest_path}")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        # SOURCE_MANIFEST.json is our exact-file inventory of the official
        # EvaluationSystem snapshot. Its source key is source_repo; score
        # namespace and entrypoints are fixed by this adapter, not inferred
        # from optional manifest fields.
        source_repo = payload.get("source_repo")
        source_branch = payload.get("source_branch")
        source_commit = payload.get("source_commit")
        files = payload.get("files")
        if not all(isinstance(value, str) and value for value in
                   (source_repo, source_branch, source_commit)):
            raise ValueError("official evaluator manifest is missing source provenance")
        if not isinstance(files, list) or not files:
            raise ValueError("official evaluator manifest has no source file inventory")
        entrypoint = resolved_root / "EvaluationSystem" / "competition_evaluate.py"
        source_document = resolved_root / "EvaluationSystem" / "评价体系与本地测评使用说明.md"
        return cls(
            root=resolved_root,
            source_repository=source_repo,
            source_branch=source_branch,
            source_commit=source_commit,
            entrypoint=entrypoint,
            source_document=source_document,
            manifest_path=manifest_path,
        )

    @property
    def python_root(self) -> Path:
        return self.root / "EvaluationSystem"


def _module_available(name: str, search_root: Path) -> bool:
    """Check a declared dependency without importing evaluator code."""

    previous = list(sys.path)
    try:
        sys.path.insert(0, str(search_root))
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            return False
    finally:
        sys.path[:] = previous


def audit_official_evaluator(root: Optional[Path] = None) -> Dict[str, Any]:
    """Return a machine-readable availability report; never invent a score."""

    try:
        spec = OfficialEvaluatorSpec.discover(root)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        return {
            "evaluator_namespace": "competition_v1",
            "status": "INCOMPLETE",
            "reason": str(exc),
        }

    rules_file = spec.python_root / "evaluateUtils" / "TrafficRule_compliance" / "onsite.json"
    required_files = [spec.entrypoint, spec.source_document, rules_file]
    missing_files = [str(path) for path in required_files if not path.is_file()]
    # The official entrypoint declares this package.  It is intentionally not
    # replaced with a local approximation when the upstream tree omits it.
    declared_modules = ["evaluateUtils"]
    missing_modules = [
        name for name in declared_modules if not _module_available(name, spec.python_root)
    ]
    status = "READY" if not missing_files and not missing_modules else "INCOMPLETE"
    return {
        "evaluator_namespace": "competition_v1",
        "status": status,
        "source_repository": spec.source_repository,
        "source_branch": spec.source_branch,
        "source_commit": spec.source_commit,
        "entrypoint": str(spec.entrypoint),
        "source_document": str(spec.source_document),
        "manifest": str(spec.manifest_path),
        "missing_files": missing_files,
        "missing_modules": missing_modules,
        "score_produced": False,
    }


def _pythonpath(spec: OfficialEvaluatorSpec) -> str:
    current = os.environ.get("PYTHONPATH", "")
    values = [str(spec.python_root)]
    if current:
        values.append(current)
    return os.pathsep.join(values)


def run_official_evaluator(
    scenario_dir: Path,
    result_dir: Path,
    *,
    root: Optional[Path] = None,
    scenario: Optional[str] = None,
    python_executable: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the upstream local evaluator after an explicit availability gate."""

    audit = audit_official_evaluator(root)
    if audit.get("status") != "READY":
        raise OfficialEvaluatorUnavailable(json.dumps(audit, ensure_ascii=False, sort_keys=True))
    spec = OfficialEvaluatorSpec.discover(root)
    scenario_dir = Path(scenario_dir).resolve()
    result_dir = Path(result_dir).resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    command = [
        python_executable or sys.executable,
        str(spec.entrypoint),
        "--trajectory-dir",
        str(scenario_dir.parent),
        "--result-dir",
        str(result_dir),
    ]
    selected = scenario or scenario_dir.name
    command.extend(["--scenario", selected])
    environment = dict(os.environ)
    environment["PYTHONPATH"] = _pythonpath(spec)
    completed = subprocess.run(command, check=False, env=environment, text=True, capture_output=True)
    if completed.returncode != 0:
        raise OfficialEvaluatorUnavailable(
            "official evaluator failed with exit code {}\nstdout={}\nstderr={}".format(
                completed.returncode, completed.stdout[-4000:], completed.stderr[-4000:]
            )
        )
    output_path = result_dir / f"{selected}.json"
    if not output_path.is_file():
        raise OfficialEvaluatorUnavailable(f"official evaluator did not write {output_path}")
    return json.loads(output_path.read_text(encoding="utf-8"))


class CompetitionEvaluatorAdapter(EvaluatorAdapter):
    """Normalize one official result while preserving the ``competition_v1`` namespace."""

    evaluator_namespace = "competition_v1"

    def __init__(
        self,
        scenario_dir: Optional[Path] = None,
        result_dir: Optional[Path] = None,
        *,
        result_path: Optional[Path] = None,
        evaluator_root: Optional[Path] = None,
        python_executable: Optional[str] = None,
    ) -> None:
        self._scenario_dir = Path(scenario_dir).resolve() if scenario_dir else None
        self._result_dir = Path(result_dir).resolve() if result_dir else None
        self._result_path = Path(result_path).resolve() if result_path else None
        self._evaluator_root = Path(evaluator_root).resolve() if evaluator_root else None
        self._python_executable = python_executable
        self._episode_meta: Dict[str, Any] = {}
        self._frame_count = 0

    def reset(self, episode_meta: Dict[str, Any]) -> None:
        self._episode_meta = dict(episode_meta)
        self._frame_count = 0

    def update(self, frame_state: Dict[str, Any]) -> None:
        del frame_state
        self._frame_count += 1

    def _load_payload(self) -> Mapping[str, Any]:
        if self._result_path is not None:
            if not self._result_path.is_file():
                raise FileNotFoundError(f"competition_v1 result is missing: {self._result_path}")
            return json.loads(self._result_path.read_text(encoding="utf-8"))
        if self._scenario_dir is None or self._result_dir is None:
            raise OfficialEvaluatorUnavailable(
                "competition_v1 requires a scenario_dir/result_dir or an existing result_path"
            )
        return run_official_evaluator(
            self._scenario_dir,
            self._result_dir,
            root=self._evaluator_root,
            scenario=self._scenario_dir.name,
            python_executable=self._python_executable,
        )

    def finalize(self) -> Dict[str, Any]:
        payload = self._load_payload()
        scores = payload.get("scores", {})
        if not isinstance(scores, Mapping):
            raise ValueError("competition_v1 result scores must be an object")
        return {
            "episode_score": payload.get("total_score"),
            "dimensions": dict(scores),
            "events": payload.get("metrics", {}).get("compliance_violations", []),
            "validity": "valid" if payload.get("result_status") in OFFICIAL_SCORED_STATUSES | {"complete"} else "unknown",
            "metadata": {
                "evaluator_namespace": self.evaluator_namespace,
                "source_commit": audit_official_evaluator(self._evaluator_root).get("source_commit"),
                "scenario": payload.get("scenario"),
                "frame_count": self._frame_count,
                "official_result": payload,
            },
        }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit official OnSite competition_v1 evaluator availability")
    parser.add_argument("--root", type=Path, help="official_evaluation/competition_v1 directory")
    parser.add_argument("--output", type=Path, help="write the audit JSON to this path")
    args = parser.parse_args(argv)
    result = audit_official_evaluator(args.root)
    serialized = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0 if result.get("status") == "READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
