"""Pin official AgentBlockedTest bytes and build a run-local accelerated override.

The official leaderboard source is read and hashed, never edited. Only checked
AgentBlockedTest game-time, min-speed and scenario-switch binding change in the
optimized run's private leaderboard module; original FP32 and Teacher remain official.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

MANIFEST_REL = Path("protocol/manifests/leaderboard_blocked_variant_v1.json")
PACKAGE_INIT = "from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _registered_source(root: Path) -> tuple[Path, str, bytes]:
    manifest = json.loads((root / MANIFEST_REL).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or set(manifest) != {
            "schema_version", "official_route_scenario", "official_sha256", "anchor"}:
        raise ValueError("blocked-test variant manifest requires exact fields")
    if manifest["schema_version"] != "leaderboard_blocked_variant_v1":
        raise ValueError("blocked-test variant manifest schema mismatch")
    source = (root / manifest["official_route_scenario"]).resolve()
    source.relative_to(root)
    anchor = manifest["anchor"].encode("utf-8")
    if not isinstance(manifest["official_sha256"], str) or len(manifest["official_sha256"]) != 64:
        raise ValueError("blocked-test official SHA-256 is invalid")
    return source, manifest["official_sha256"], anchor


CRITERION_IMPORT = (b"from src.onsite_uniad.runtime.variants."
                    b"collection_blocked_criterion import CollectionActorBlockedTest\n")


def build_evaluator_overlay(
    source: Path, overlay_root: Path, *, expected_sha256: str,
    anchor: bytes, game_seconds: int, min_speed_mps: float,
) -> Mapping[str, Any]:
    """Bind one accelerated criterion while preserving official source bytes."""
    if isinstance(game_seconds, bool) or not isinstance(game_seconds, int) or not 1 <= game_seconds <= 60:
        raise ValueError("collection blocked game seconds must be an integer in 1..60")
    if min_speed_mps not in (0.1, 0.2, 0.3):
        raise ValueError("accelerated blocked min speed must be 0.1, 0.2 or 0.3 m/s")
    official = source.read_bytes()
    if _sha256(official) != expected_sha256:
        raise ValueError("official route_scenario.py SHA-256 drift")
    if official.count(anchor) != 1 or official.count(b"ActorBlockedTest(") != 1:
        raise ValueError("official AgentBlockedTest anchor is not unique")
    import_anchor = b"from srunner.scenarios.basic_scenario import BasicScenario\n"
    criterion_anchor = b"criteria.add_child(ActorBlockedTest("
    if official.count(import_anchor) != 1 or official.count(criterion_anchor) != 1:
        raise ValueError("official AgentBlockedTest import/callsite anchor is not unique")
    replacement = anchor.replace(b"max_time=60.0", ("max_time={}.0".format(game_seconds)).encode("ascii"))
    if replacement.count(b"max_time=") != 1:
        raise ValueError("blocked-test replacement anchor is invalid")
    time_change = game_seconds != 60
    patched = official.replace(anchor, replacement, 1)
    speed_change = min_speed_mps != 0.1
    if speed_change:
        speed_anchor = b"min_speed=0.1, "
        if official.count(speed_anchor) != 1:
            raise ValueError("official AgentBlockedTest min-speed anchor is not unique")
        patched = patched.replace(speed_anchor,
                                  ("min_speed={:.1f}, ".format(min_speed_mps)).encode("ascii"), 1)
    patched = patched.replace(import_anchor, import_anchor + CRITERION_IMPORT, 1)
    patched = patched.replace(criterion_anchor,
                              b"criteria.add_child(CollectionActorBlockedTest(", 1)
    if overlay_root.exists():
        raise FileExistsError("blocked-test overlay already exists: {}".format(overlay_root))
    scenarios = overlay_root / "leaderboard/scenarios"
    scenarios.mkdir(parents=True, exist_ok=False)
    for package in (overlay_root / "leaderboard", scenarios):
        (package / "__init__.py").write_text(PACKAGE_INIT, encoding="ascii")
    target = scenarios / "route_scenario.py"
    target.write_bytes(patched)
    if target.read_bytes() != patched:
        raise IOError("blocked-test overlay bytes changed after write")
    return {
        "ruleset_variant": "collection_accelerated_blocked",
        "collection_accelerated_blocked_seconds": game_seconds,
        "agent_blocked_game_seconds": game_seconds,
        "agent_blocked_min_speed_mps": min_speed_mps,
        "official_source": str(source),
        "official_source_sha256": expected_sha256,
        "generated_module": str(target),
        "generated_module_sha256": _sha256(patched),
        "overlay_root": str(overlay_root),
        "source_content_modified": False,
        "overlay_change_count": 2 + int(time_change) + int(speed_change),
        "scenario_blocked_switch_policy": "ignore_scenario_timeout_switch",
        "collection_blocked_criterion": CRITERION_IMPORT.decode("ascii").strip(),
    }


def prepare(
    root: Path, result_dir: Path, run_dir: Path, *,
    variant: str, game_seconds: int, min_speed_mps: float, rule_kind: str,
) -> Mapping[str, Any]:
    root, result_dir, run_dir = root.resolve(), result_dir.resolve(), run_dir.resolve()
    source, expected, anchor = _registered_source(root)
    if variant not in ("amp_mixed", "optimized_tf32", "original_fp32", "teacher"):
        raise ValueError("unknown blocked-test runner variant")
    allowed = ({"reviewed_fast_fail", "reviewed_cautious", "generic_unreviewed",
                "reviewed_fast_fail_cli_override", "reviewed_cautious_cli_override",
                "generic_unreviewed_cli_override"} if variant in ("amp_mixed", "optimized_tf32")
               else {"official_unmodified"})
    if rule_kind not in allowed:
        raise ValueError("blocked-test policy rule does not match runner variant")
    if variant not in ("amp_mixed", "optimized_tf32") and min_speed_mps != 0.1:
        raise ValueError("official original/Teacher min speed must remain 0.1 m/s")
    if not rule_kind.startswith("reviewed_fast_fail") and min_speed_mps != 0.1:
        raise ValueError("non-fast-fail accelerated min speed must remain 0.1 m/s")
    if variant in ("amp_mixed", "optimized_tf32"):
        record = dict(build_evaluator_overlay(
            source, run_dir / "blocked_evaluator_overlay",
            expected_sha256=expected, anchor=anchor, game_seconds=game_seconds,
            min_speed_mps=min_speed_mps))
    else:
        if game_seconds != 60:
            raise ValueError("official original/Teacher AgentBlockedTest must remain 60 game seconds")
        official = source.read_bytes()
        if _sha256(official) != expected or official.count(anchor) != 1:
            raise ValueError("official AgentBlockedTest source SHA/anchor drift")
        record = {
            "ruleset_variant": "official_unmodified",
            "collection_accelerated_blocked_seconds": None,
            "official_blocked_game_seconds": 60,
            "agent_blocked_game_seconds": 60,
            "agent_blocked_min_speed_mps": 0.1,
            "official_source": str(source),
            "official_source_sha256": expected,
            "source_content_modified": False,
            "overlay_change_count": 0,
        }
    record["schema_version"] = "blocked_evaluator_binding_v1"
    record["runner_variant"] = variant
    record["blocked_policy_rule_kind"] = rule_kind
    output = result_dir / "blocked_evaluator_binding.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    return record


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("amp_mixed", "optimized_tf32", "original_fp32", "teacher"), required=True)
    parser.add_argument("--game-seconds", type=int, required=True)
    parser.add_argument("--min-speed-mps", type=float, required=True)
    parser.add_argument("--rule-kind", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(
        args.root, args.result_dir, args.run_dir,
        variant=args.variant, game_seconds=args.game_seconds,
        min_speed_mps=args.min_speed_mps, rule_kind=args.rule_kind), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
