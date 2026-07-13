"""GOAT — extract the number painted on a goat's body from video."""

from . import constants  # noqa: F401  (side-effect: paddle env vars)
from .config import Config
from .api import DetectionResult, detect_number

__all__ = ["Config", "GoatPipeline", "DetectionResult", "detect_number"]
__version__ = "0.2.0"


def __getattr__(name):  # PEP 562 — lazy heavy imports
    if name == "GoatPipeline":
        from .pipeline import GoatPipeline
        return GoatPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
