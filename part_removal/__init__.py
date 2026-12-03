"""Anchor-tracked YOLO + zoomed VLM part-removal verification."""

from .config import Config, ConfigError, load_config
from .fusion import FusionDecision, FusionOutcome, fuse_verification
from .models import Detection, PartState, VLMResult
from .pipeline import PartRemovalPipeline

__all__ = [
    "Config",
    "ConfigError",
    "Detection",
    "FusionDecision",
    "FusionOutcome",
    "PartRemovalPipeline",
    "PartState",
    "VLMResult",
    "fuse_verification",
    "load_config",
]

__version__ = "1.0.0"
