"""Model-neutral teacher proposal, scoring and selection contracts."""

from .versions import (
    DEFAULT_TEACHER_VERSION, TeacherRuntimeSpec,
    get_teacher_version, resolve_teacher, resolve_teacher_for_route,
)
from .contracts import (
    TeacherPolicyAdapter,
    TeacherProposal,
    TeacherProposalBatch,
    TeacherScore,
    TeacherScoreBatch,
    TeacherScorerAdapter,
    TeacherSelector,
)

__all__ = [
    "DEFAULT_TEACHER_VERSION", "TeacherRuntimeSpec",
    "get_teacher_version", "resolve_teacher", "resolve_teacher_for_route",
    "TeacherPolicyAdapter", "TeacherProposal", "TeacherProposalBatch",
    "TeacherScore", "TeacherScoreBatch", "TeacherScorerAdapter", "TeacherSelector",
]
