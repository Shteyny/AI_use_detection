import pytest

from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel


def test_detection_result_accepts_valid_confidence():
    result = DetectionResult(label=DetectionLabel.LIVE, confidence=0.95)
    assert result.label is DetectionLabel.LIVE
    assert result.confidence == 0.95


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_detection_result_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        DetectionResult(label=DetectionLabel.LIVE, confidence=confidence)
