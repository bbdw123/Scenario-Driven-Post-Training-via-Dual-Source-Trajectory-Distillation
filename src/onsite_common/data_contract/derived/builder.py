"""Shared derived-dataset builder interface.

The storage protocol is model-neutral. UniAD and VAD adapters implement the
same immutable episode to derived representation boundary.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

@dataclass(frozen=True)
class BuildRequest:
    episode: Path
    output: Path
    schema_version: str

@dataclass(frozen=True)
class BuildResult:
    status: str
    output: str
    sample_count: int
    schema_version: str
    facts: Mapping[str, Any]
    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "output": self.output,
                "sample_count": self.sample_count, "schema_version": self.schema_version,
                "facts": dict(self.facts)}

class DerivedDatasetBuilder(ABC):
    """Common immutable input/output contract for model-specific converters."""
    @abstractmethod
    def build(self, request: BuildRequest) -> BuildResult:
        raise NotImplementedError
    @property
    @abstractmethod
    def model_name(self) -> str:
        raise NotImplementedError
