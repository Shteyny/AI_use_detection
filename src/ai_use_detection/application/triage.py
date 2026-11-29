"""Converts a model result into a moderator-facing triage status."""

from dataclasses import dataclass
from enum import Enum

from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel


class TriageStatus(str, Enum):
    """Human-review priority; never an automatic enforcement action."""

    NORMAL = "NORMAL"
    REVIEW = "REVIEW"
    HIGH_PRIORITY = "HIGH_PRIORITY"


@dataclass(frozen=True, slots=True)
class TriagePolicy:
    """Configurable confidence thresholds for moderator alerts."""

    review_threshold: float = 0.50
    high_priority_threshold: float = 0.80

    def __post_init__(self) -> None:
        if not 0 <= self.review_threshold <= 1:
            raise ValueError("review_threshold must be in [0, 1]")
        if not 0 <= self.high_priority_threshold <= 1:
            raise ValueError("high_priority_threshold must be in [0, 1]")
        if self.review_threshold > self.high_priority_threshold:
            raise ValueError("review_threshold cannot exceed high_priority_threshold")


class TriageService:
    """Applies a transparent rule-based policy to a prediction."""

    SUSPICIOUS_LABELS = {
        DetectionLabel.DEEPFAKE,
        DetectionLabel.TTS,
        DetectionLabel.AI_ASSISTED,
    }

    def __init__(self, policy: TriagePolicy | None = None) -> None:
        self._policy = policy or TriagePolicy()

    def evaluate(self, result: DetectionResult) -> TriageStatus:
        """Return review priority; a human moderator makes the final decision."""
        if result.label not in self.SUSPICIOUS_LABELS:
            return TriageStatus.NORMAL
        if result.confidence >= self._policy.high_priority_threshold:
            return TriageStatus.HIGH_PRIORITY
        if result.confidence >= self._policy.review_threshold:
            return TriageStatus.REVIEW
        return TriageStatus.NORMAL
