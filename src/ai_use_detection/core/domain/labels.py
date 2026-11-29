"""Labels used by the detection pipeline."""

from enum import Enum


class DetectionLabel(str, Enum):
    """Supported model output labels."""

    LIVE = "LIVE"
    DEEPFAKE = "DEEPFAKE"
    TTS = "TTS"
    AI_ASSISTED = "AI_ASSISTED"
    UNKNOWN = "UNKNOWN"
