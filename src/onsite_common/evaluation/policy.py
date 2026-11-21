"""Central evaluator namespace policy.

``competition_v1`` is the only namespace allowed for current closed-loop
metrics. ``b2d_proxy`` remains readable for historical diagnostics but requires
an explicit opt-in and can never be relabeled as an official result.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

FINAL_EVALUATOR_NAMESPACE = "competition_v1"
DIAGNOSTIC_EVALUATOR_NAMESPACES = frozenset({"b2d_proxy"})


def configured_evaluator_namespace(config: Optional[Mapping[str, Any]] = None) -> str:
    """Resolve a config namespace, defaulting to the official standard."""

    section = config.get("evaluation", {}) if isinstance(config, Mapping) else {}
    value = section.get("evaluator_namespace", FINAL_EVALUATOR_NAMESPACE) if isinstance(section, Mapping) else FINAL_EVALUATOR_NAMESPACE
    namespace = str(value)
    if namespace != FINAL_EVALUATOR_NAMESPACE and namespace not in DIAGNOSTIC_EVALUATOR_NAMESPACES:
        raise ValueError(f"unsupported evaluator namespace: {namespace}")
    return namespace


def require_explicit_diagnostic(namespace: str, *, explicit: bool) -> None:
    """Reject proxy metrics unless the caller explicitly asks for them."""

    if namespace in DIAGNOSTIC_EVALUATOR_NAMESPACES and not explicit:
        raise ValueError(
            f"{namespace} is diagnostic-only; pass --evaluator-namespace {namespace} explicitly"
        )
