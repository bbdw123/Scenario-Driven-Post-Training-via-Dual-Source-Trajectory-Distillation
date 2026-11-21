"""Teacher v4: independent control, multimodal candidates and proxy scorer."""
from .generator import COORDINATE_FRAME, DEFAULT_CONFIG_PATH, TeacherV4Generator, V4GeneratorConfig
from .scorer import TeacherV4Scorer, V4ScorerConfig
from .live_context import TeacherV4LiveContext, build_teacher_v4_live_context
from .control_backend.shadow import TeacherV4ShadowAdapter, V4ShadowObservation
__all__ = ["COORDINATE_FRAME", "DEFAULT_CONFIG_PATH", "TeacherV4Generator", "TeacherV4Scorer", "V4GeneratorConfig", "V4ScorerConfig", "TeacherV4LiveContext", "build_teacher_v4_live_context", "TeacherV4ShadowAdapter", "V4ShadowObservation"]
