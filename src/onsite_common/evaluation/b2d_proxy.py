"""Adapter for the existing Bench2Drive result JSON as ``b2d_proxy``.

This adapter deliberately treats the leaderboard output as a proxy artifact.
It does not infer event timestamps from infraction strings and never emits the
future ``competition_v1`` namespace.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.onsite_common.evaluation.base import EvaluatorAdapter


class B2DProxyEvaluatorAdapter(EvaluatorAdapter):
    """Normalize one B2D result JSON into the project evaluator contract."""

    evaluator_namespace = "b2d_proxy"

    _ROUTE_RECORD_PATTERN = re.compile(r"^RouteScenario_(?P<route>[^_]+)_rep(?P<rep>[0-9]+)$")

    def __init__(self, result_path: str | Path | None = None, route_id: str | None = None,
                 event_timeline_path: str | Path | None = None) -> None:
        self._result_path = Path(result_path) if result_path is not None else None
        self._route_id = route_id
        self._event_timeline_path = Path(event_timeline_path) if event_timeline_path else None
        self._episode_meta: Dict[str, Any] = {}
        self._frames: List[Dict[str, Any]] = []

    def reset(self, episode_meta: Dict[str, Any]) -> None:
        self._episode_meta = dict(episode_meta)
        self._frames.clear()

    def update(self, frame_state: Dict[str, Any]) -> None:
        self._frames.append(dict(frame_state))

    def finalize(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "episode_score": None,
            "dimensions": {},
            "events": [],
            "validity": "unknown",
            "metadata": {
                "evaluator_namespace": self.evaluator_namespace,
                "event_timestamp_available": False,
                "frame_count": len(self._frames),
            },
        }
        if self._result_path is None:
            result["metadata"]["reason"] = "result_path_not_configured"
            return result

        payload = json.loads(self._result_path.read_text(encoding="utf-8"))
        if self._event_timeline_path and self._event_timeline_path.exists():
            events = []
            for line in self._event_timeline_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    if isinstance(item, dict) and ("carla_elapsed_seconds" in item or "frame" in item):
                        events.append(item)
            result["events"] = events
            result["metadata"]["event_timestamp_available"] = bool(events)
            result["metadata"]["event_timeline_path"] = str(self._event_timeline_path)
        checkpoint = payload.get("_checkpoint", {})
        records = checkpoint.get("records", [])
        if not isinstance(records, list):
            raise ValueError("B2D result JSON records must be a list")
        record, raw_route_id = self._select_record(records)
        canonical_route_id = self.canonical_route_id(raw_route_id)
        if canonical_route_id is None:
            canonical_route_id = raw_route_id
        result["metadata"].update(
            {
                "result_path": str(self._result_path),
                "entry_status": payload.get("entry_status"),
                # ``route_id`` is the explicit Part-A id when the B2D record
                # follows its RouteScenario_<id>_rep<n> grammar.  Preserve the
                # serialized identifier separately for audit/reproducibility.
                "route_id": canonical_route_id if record else self._route_id,
                "route_record_id": raw_route_id,
            }
        )
        if record is None:
            result["metadata"]["reason"] = "no_matching_route_record"
            return result

        scores = record.get("scores", {})
        if not isinstance(scores, dict):
            raise ValueError("B2D route record scores must be an object")
        result["episode_score"] = scores.get("score_composed")
        result["dimensions"] = {
            key: scores[key]
            for key in ("score_route", "score_penalty", "score_composed")
            if key in scores
        }
        result["metadata"].update(
            {
                "status": record.get("status"),
                "infractions": record.get("infractions", {}),
                "duration": record.get("meta", {}),
                # Keep route provenance in the adapter contract so analysis
                # consumers do not need to parse the raw leaderboard JSON a
                # second time.  Older result files may omit these fields;
                # callers must then record the family/town as unknown rather
                # than guessing from a directory name.
                "scenario_name": record.get("scenario_name"),
                "town_name": record.get("town_name"),
            }
        )
        result["validity"] = "valid" if payload.get("entry_status") == "Finished" else "unknown"
        return result

    @classmethod
    def canonical_route_id(cls, value: Any) -> Optional[str]:
        """Return the explicit Part-A route id represented by a B2D record id.

        B2D serializes a route such as Part-A id ``6501`` as
        ``RouteScenario_6501_rep0``.  Only that documented grammar is
        normalized; all other identifiers remain exact-match identifiers.
        Returning ``None`` for a non-matching value prevents accidental fuzzy
        matching on arbitrary substrings.
        """

        if not isinstance(value, str):
            return None
        match = cls._ROUTE_RECORD_PATTERN.fullmatch(value)
        return match.group("route") if match else None

    @classmethod
    def _record_matches_hint(cls, record_id: Any, route_hint: str) -> bool:
        if record_id == route_hint:
            return True
        canonical_record = cls.canonical_route_id(record_id)
        canonical_hint = cls.canonical_route_id(route_hint) or route_hint
        return canonical_record is not None and canonical_record == canonical_hint

    def _select_record(self, records: List[Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        candidates = [record for record in records if isinstance(record, dict)]
        if self._route_id is not None:
            candidates = [
                record for record in candidates if self._record_matches_hint(record.get("route_id"), self._route_id)
            ]
        if len(candidates) > 1:
            raise ValueError("B2D result contains multiple matching route records")
        if not candidates:
            return None, None
        raw_route_id = candidates[0].get("route_id")
        if not isinstance(raw_route_id, str) or not raw_route_id:
            raise ValueError("B2D route record route_id must be a non-empty string")
        return candidates[0], raw_route_id
