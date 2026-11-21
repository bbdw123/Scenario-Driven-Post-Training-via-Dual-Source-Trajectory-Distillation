"""Model-neutral evaluation adapters and official score boundaries."""

from .policy import (
    DIAGNOSTIC_EVALUATOR_NAMESPACES,
    FINAL_EVALUATOR_NAMESPACE,
    configured_evaluator_namespace,
    require_explicit_diagnostic,
)
from .competition_v1 import (
    CompetitionEvaluatorAdapter,
    OfficialEvaluatorSpec,
    OfficialEvaluatorUnavailable,
    audit_official_evaluator,
    run_official_evaluator,
)

__all__ = [
    "DIAGNOSTIC_EVALUATOR_NAMESPACES",
    "FINAL_EVALUATOR_NAMESPACE",
    "configured_evaluator_namespace",
    "require_explicit_diagnostic",
    "CompetitionEvaluatorAdapter",
    "OfficialEvaluatorSpec",
    "OfficialEvaluatorUnavailable",
    "audit_official_evaluator",
    "run_official_evaluator",
]
