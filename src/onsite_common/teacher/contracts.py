"""Explicit teacher/scorer contracts; no competition score is assumed."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from numbers import Integral, Real
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class TeacherProposal:
    proposal_id: str
    trajectory: Sequence[Sequence[float]]
    speed_profile: Sequence[float] = ()
    valid: bool = True
    source: str = "unknown"
    control: Optional[Mapping[str, float]] = None
    timestamp: Optional[float] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TeacherProposalBatch:
    proposals: Sequence[TeacherProposal]
    timestamp: float
    source: str


@dataclass(frozen=True)
class TeacherScore:
    proposal_id: str
    total_score: Optional[float]
    component_scores: Mapping[str, float]
    valid: bool
    hard_rejection_reason: Optional[str] = None
    scorer_namespace: str = "pdm_proxy_v0"
    scorer_version: str = "0"
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


def strict_json_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    """Return strict JSON primitives while rejecting lossy or nonfinite values."""
    def normalize(item: Any, path: str) -> Any:
        if item is None or isinstance(item, (str, bool)):
            return item
        if isinstance(item, Integral):
            return int(item)
        if isinstance(item, Real):
            number = float(item)
            if not math.isfinite(number):
                raise ValueError(f"{path} must be finite")
            return number
        if isinstance(item, Mapping):
            normalized = {}
            for key, child in item.items():
                if not isinstance(key, str):
                    raise ValueError(f"{path} keys must be strings")
                normalized[key] = normalize(child, f"{path}.{key}")
            return normalized
        if isinstance(item, (list, tuple)):
            return [normalize(child, f"{path}[{index}]")
                    for index, child in enumerate(item)]
        raise ValueError(f"{path} contains unsupported JSON value {type(item).__name__}")

    normalized = normalize(value, label)
    if not isinstance(normalized, Mapping):
        raise ValueError(f"{label} must be a mapping")
    json.dumps(normalized, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return normalized


@dataclass(frozen=True)
class TeacherScoreBatch:
    scores: Sequence[TeacherScore]
    scorer_namespace: str
    scorer_version: str


class TeacherPolicyAdapter:
    def reset(self, episode_meta: Mapping[str, Any]) -> None: raise NotImplementedError
    def propose(self, privileged_state: Mapping[str, Any], route_context: Mapping[str, Any], scenario_context: Mapping[str, Any]) -> TeacherProposalBatch: raise NotImplementedError
    def update(self, **kwargs: Any) -> None: pass
    def close(self) -> None: pass


class TeacherScorerAdapter:
    def reset(self, episode_meta: Mapping[str, Any]) -> None: raise NotImplementedError
    def score(self, proposal_batch: TeacherProposalBatch, privileged_state: Mapping[str, Any], scenario_context: Mapping[str, Any], *, reject_hard_constraints: bool = True) -> TeacherScoreBatch: raise NotImplementedError
    def finalize(self) -> Mapping[str, Any]: return {}


class TeacherSelector:
    """Select only valid, scored proposals; invalid/unknown scores are rejected."""
    def select(self, proposals: TeacherProposalBatch, scores: TeacherScoreBatch) -> TeacherProposal:
        by_id = {s.proposal_id: s for s in scores.scores if s.valid and s.total_score is not None}
        candidates = [p for p in proposals.proposals if p.valid and p.proposal_id in by_id]
        if not candidates:
            raise ValueError("no valid scored teacher proposal")
        return max(candidates, key=lambda p: float(by_id[p.proposal_id].total_score))
