"""Stable adapter contract shared by open-loop and competition evaluators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class EvaluatorAdapter(ABC):
    """Consume frame states without exposing evaluator implementation details."""

    @abstractmethod
    def reset(self, episode_meta: Dict[str, Any]) -> None:
        """Start a new episode."""

    @abstractmethod
    def update(self, frame_state: Dict[str, Any]) -> None:
        """Consume one frame of normalized state."""

    @abstractmethod
    def finalize(self) -> Dict[str, Any]:
        """Return score, dimensions, events, validity, and metadata."""
