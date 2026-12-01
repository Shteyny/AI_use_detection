import pytest

from ai_use_detection.application.fusion import fuse_results
from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel as L


def test_fusion_excludes_unknown_and_preserves_probabilities():
    video = DetectionResult(L.DEEPFAKE, 0.8, {L.DEEPFAKE: 0.8, L.LIVE: 0.2})
    audio = DetectionResult(L.LIVE, 0.6, {L.TTS: 0.4, L.LIVE: 0.6})
    result = fuse_results([video, audio, DetectionResult(L.UNKNOWN, 0)])
    assert result.probabilities[L.LIVE] == pytest.approx(0.4)
    assert sum(result.probabilities.values()) == pytest.approx(1)
    assert fuse_results([]).label == L.UNKNOWN
    assert fuse_results([video]).confidence == 0.8


def test_fusion_requires_complete_evidence():
    with pytest.raises(ValueError):
        fuse_results([DetectionResult(L.TTS, 0.9)])
