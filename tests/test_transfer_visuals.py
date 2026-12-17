from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("filename", ["video-efficientnet.json", "video-uadfv.json"])
def test_gradcam_matches_classifier_without_changing_prediction(filename):
    torch = pytest.importorskip("torch")
    from ai_use_detection.core.domain.labels import DetectionLabel
    from ai_use_detection.models.transfer import TransferClassifier

    bundle = Path(__file__).resolve().parents[1] / "checkpoints" / filename
    if not bundle.is_file():
        pytest.skip("requires published video weights")
    torch.set_num_threads(2)
    classifier = TransferClassifier(bundle, "video", "cpu")
    faces = np.random.default_rng(42).random((16, 96, 96, 3), dtype=np.float32)
    before = classifier.predict(faces)
    explanation = classifier.explain(faces)
    after = classifier.predict(faces)
    assert explanation["p_deepfake"] == pytest.approx(
        before.probabilities[DetectionLabel.DEEPFAKE], abs=1e-5
    )
    assert np.isfinite(explanation["heatmap"]).all()
    assert explanation["heatmap"].min() >= 0
    assert explanation["heatmap"].max() <= 1
    assert after.probabilities == before.probabilities
    assert all(p.grad is None for p in classifier.encoder.model.parameters())
