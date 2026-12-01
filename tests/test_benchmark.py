import pytest

pytest.importorskip("cv2")

from ai_use_detection.evaluation.benchmark import run_benchmark


def test_benchmark_smoke():
    result = run_benchmark(iterations=2)
    assert result["iterations"] == 2
    assert result["audio_2s_features"]["p95_ms"] > 0
    assert result["video_320x240_detector_only"]["p95_ms"] > 0
