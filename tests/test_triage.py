import pytest

from ai_use_detection.application.triage import TriagePolicy, TriageService, TriageStatus
from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel


def test_live_is_always_normal():
    service = TriageService()
    result = DetectionResult(DetectionLabel.LIVE, 0.99)
    assert service.evaluate(result) is TriageStatus.NORMAL


@pytest.mark.parametrize(
    ("confidence", "expected"),
    [
        (0.30, TriageStatus.NORMAL),
        (0.60, TriageStatus.REVIEW),
        (0.90, TriageStatus.HIGH_PRIORITY),
    ],
)
def test_suspicious_label_triage(confidence, expected):
    result = DetectionResult(DetectionLabel.DEEPFAKE, confidence)
    assert TriageService().evaluate(result) is expected


def test_policy_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        TriagePolicy(review_threshold=0.9, high_priority_threshold=0.5)
