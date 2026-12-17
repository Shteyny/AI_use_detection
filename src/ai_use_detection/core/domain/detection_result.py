"""Domain object representing one model decision."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ai_use_detection.core.domain.labels import DetectionLabel


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Prediction with confidence values and optional explanation metadata."""

    label: DetectionLabel
    confidence: float
    probabilities: Mapping[DetectionLabel, float] = field(default_factory=dict)
    explanation: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    fallback_head: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in the range [0.0, 1.0]")
        for label, probability in self.probabilities.items():
            if not isinstance(label, DetectionLabel):
                raise TypeError("probabilities keys must be DetectionLabel values")
            if not 0.0 <= probability <= 1.0:
                raise ValueError("each probability must be in the range [0.0, 1.0]")
