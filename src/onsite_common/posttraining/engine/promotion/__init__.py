"""Evidence-backed checkpoint promotion and anchor verification."""
from .gate import decide_promotion, require_promoted_candidate
__all__ = ["decide_promotion", "require_promoted_candidate"]
