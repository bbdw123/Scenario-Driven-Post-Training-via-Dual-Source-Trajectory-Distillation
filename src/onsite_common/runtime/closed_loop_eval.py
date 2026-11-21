"""Thin no-capture closed-loop evaluator over the canonical series worker.

This adapter only resolves a model checkpoint and route selection. It never
creates a raw episode or changes the collection writer; all CARLA execution,
route validation, scorecards, seeds and experiment ownership remain in
``closed_loop_series``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Mapping, Optional, Sequence, Tuple

from src.onsite_common.configuration.project import ProjectConfig
from src.onsite_common.routes.route_pools import POOL_PATHS
from src.onsite_common.runtime.closed_loop import ROOT, _resolve_checkpoint
from src.onsite_common.experiments.identity import validate_id


class RouteSelectionError(ValueError):
    """The requested route file/directory is not canonical or is ambiguous."""


def _fingerprint(element: ET.Element) -> Tuple:
    """Return an XML-shape fingerprint independent of whitespace/attr order."""
    text = (element.text or "").strip()
    attributes = tuple(sorted((str(key), str(value))
                              for key, value in element.attrib.items()))
    children = tuple(_fingerprint(child) for child in list(element))
    return (element.tag, attributes, text, children)


def _route_elements(path: Path) -> Mapping[str, Tuple]:
    if path.is_symlink() or not path.is_file():
        raise RouteSelectionError("route XML must be a regular file: {}".format(path))
    try:
        root = ET.parse(str(path)).getroot()
    except (ET.ParseError, OSError) as error:
        raise RouteSelectionError("cannot parse route XML {}: {}".format(path, error)) from error
    result = {}
    for element in root.iter("route"):
        route_id = element.attrib.get("id")
        if not route_id:
            raise RouteSelectionError("route without id in {}".format(path))
        fingerprint = _fingerprint(element)
        prior = result.get(route_id)
        if prior is not None and prior != fingerprint:
            raise RouteSelectionError("route id {} has conflicting definitions in {}".format(route_id, path))
        result[route_id] = fingerprint
    if not result:
        raise RouteSelectionError("route XML contains no <route> elements: {}".format(path))
    return result


def _xml_files(route_dir: Path) -> List[Path]:
    if route_dir.is_symlink() or not route_dir.is_dir():
        raise RouteSelectionError("route directory must be a regular directory: {}".format(route_dir))
    files = sorted(path for path in route_dir.rglob("*.xml")
                   if path.is_file() and not path.is_symlink())
    if not files:
        raise RouteSelectionError("route directory contains no XML files: {}".format(route_dir))
    return files


def resolve_route_ids(root: Path, source: str, *, route_file: Optional[Path] = None,
                      route_dir: Optional[Path] = None,
                      route_ids: Optional[Sequence[str]] = None) -> List[str]:
    """Resolve explicit IDs or canonical-checked XML routes to sorted IDs."""
    selected = [str(value) for value in (route_ids or ())]
    if selected and (route_file is not None or route_dir is not None):
        raise RouteSelectionError("route IDs cannot be combined with route XML/file directory")
    if selected:
        if len(selected) != len(set(selected)):
            raise RouteSelectionError("duplicate --route-id")
        if any(not value.strip() for value in selected):
            raise RouteSelectionError("route IDs must be nonempty")
        canonical = _route_elements(ProjectConfig.load(root).require_route_xml(source))
        unknown = [route_id for route_id in selected if route_id not in canonical]
        if unknown:
            raise RouteSelectionError(
                "route IDs are absent from canonical {} route XML: {}".format(source, unknown))
        return selected
    if route_file is None and route_dir is None:
        raise RouteSelectionError("one of --route-id, --route-file or --route-dir is required")
    files = [route_file.resolve()] if route_file is not None else _xml_files(route_dir.resolve())
    canonical = _route_elements(ProjectConfig.load(root).require_route_xml(source))
    merged = {}
    for path in files:
        for route_id, fingerprint in _route_elements(path).items():
            if route_id not in canonical:
                raise RouteSelectionError(
                    "route {} from {} is absent from canonical {} route XML".format(
                        route_id, path, source))
            if canonical[route_id] != fingerprint:
                raise RouteSelectionError(
                    "route {} from {} differs from canonical {} route XML".format(
                        route_id, path, source))
            prior = merged.get(route_id)
            if prior is not None and prior != fingerprint:
                raise RouteSelectionError(
                    "route {} has conflicting XML definitions".format(route_id))
            merged[route_id] = fingerprint
    if not merged:
        raise RouteSelectionError("route selection is empty")
    return sorted(merged)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model", required=True,
                        help="registered model name; current no-capture evaluator supports uniad")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--candidate-record", type=Path, help="registered non-official checkpoint lineage")
    parser.add_argument("--source", choices=("b2d", "a", "b"), default="b2d")
    parser.add_argument("--stage", choices=("validation", "stage1"), default="validation")
    routes = parser.add_mutually_exclusive_group()
    routes.add_argument("--route-id", action="append", dest="route_ids")
    routes.add_argument("--route-file", type=Path)
    routes.add_argument("--route-dir", type=Path)
    parser.add_argument("--route-pool", choices=tuple(POOL_PATHS))
    parser.add_argument("--series-id")
    parser.add_argument("--variant", choices=("amp_mixed", "optimized_tf32", "original_fp32"))
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--port", type=int)
    parser.add_argument("--tm-port", type=int)
    parser.add_argument("--carla-gpu", type=int)
    parser.add_argument("--model-gpu", type=int)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--infra-retries", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _command(args: argparse.Namespace, root: Path, route_ids: Sequence[str]) -> List[str]:
    if args.model != "uniad":
        raise ValueError(
            "model {!r} is not registered by the current UniAD closed-loop worker; "
            "do not silently run it as UniAD".format(args.model))
    checkpoint_arg = args.checkpoint if args.checkpoint.is_absolute() else root / args.checkpoint
    checkpoint = checkpoint_arg.resolve(strict=True)
    if args.repeat < 0 or args.workers <= 0:
        raise ValueError("repeat and workers must be nonnegative/positive")
    series_id = validate_id(args.series_id or
                            "eval_{}".format(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    command = [str(root / "scripts/onsite.sh"), "closed-loop-series",
               "--root", str(root), "--stage", args.stage, "--source", args.source,
               "--drive-mode", "uniad",
               "--checkpoint", str(checkpoint), "--no-collect-data",
               "--episode-role", "evaluation", "--series-id", series_id,
               "--repeat", str(args.repeat), "--workers", str(args.workers),
               "--infra-retries", str(args.infra_retries)]
    if args.candidate_record is not None:
        record_arg = (args.candidate_record if args.candidate_record.is_absolute()
                      else root / args.candidate_record)
        command.extend(("--candidate-record", str(record_arg.resolve(strict=True))))
    for route_id in route_ids:
        command.extend(("--route-id", route_id))
    for flag, value in (("--variant", args.variant), ("--port", args.port),
                        ("--tm-port", args.tm_port), ("--carla-gpu", args.carla_gpu),
                        ("--model-gpu", args.model_gpu), ("--timeout", args.timeout)):
        if value is not None:
            command.extend((flag, str(value)))
    if args.dry_run:
        command.append("--dry-run")
    return command


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.resolve(strict=True)
    config = ProjectConfig.load(root)
    if args.model not in config.model_checkpoints:
        raise ValueError("model is absent from protocol project config: {}".format(args.model))
    if args.route_pool is not None and (args.stage, args.source) != ("stage1", "b2d"):
        raise RouteSelectionError(
            "--route-pool is only valid for Stage-1 B2D evaluation")
    if args.route_pool is not None and (args.route_ids or args.route_file or args.route_dir):
        raise RouteSelectionError("--route-pool cannot be combined with explicit route selection")
    if args.route_pool is not None:
        route_ids = []
    else:
        route_file = None
        if args.route_file is not None:
            route_file = (args.route_file if args.route_file.is_absolute()
                          else root / args.route_file).resolve()
        route_dir = None
        if args.route_dir is not None:
            route_dir = (args.route_dir if args.route_dir.is_absolute()
                         else root / args.route_dir).resolve()
        route_ids = resolve_route_ids(
            root, args.source, route_file=route_file, route_dir=route_dir,
            route_ids=args.route_ids)
    command = _command(args, root, route_ids)
    if args.route_pool is not None:
        index = command.index("--source")
        command[index:index] = ["--route-pool", args.route_pool]
    checkpoint_path = _resolve_checkpoint(root, config, args.checkpoint, args.candidate_record)
    payload = {"status": "DRY_RUN" if args.dry_run else "RUNNING",
               "model": args.model, "checkpoint": str(checkpoint_path),
               "collect_data": False, "route_ids": route_ids or None,
               "route_pool": args.route_pool, "command": command}
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2), flush=True)
    if args.dry_run:
        return 0
    return subprocess.call(command, cwd=str(root))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RouteSelectionError, ValueError) as error:
        print("closed-loop-eval: {}".format(error), file=sys.stderr)
        raise SystemExit(2)
