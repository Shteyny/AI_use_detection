import pytest

import ml_engine as m


def test_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "CACHE", {})
    out = m.analyze(tmp_path / "none", {"audio"})
    assert out["audio"]["status"] == "missing_checkpoint"
    assert out["audio"]["score"] is None and out["status"] == "failed"


@pytest.mark.parametrize("kind", ["audio", "video"])
def test_real(kind):
    example = next(
        x for x in m.CONFIG["examples"] if x["truth"] == ("TTS" if kind == "audio" else "DEEPFAKE")
    )
    path = m.ROOT / example["path"]
    if not path.exists() or m.status()[kind] == "missing_checkpoint":
        pytest.skip("requires trained bundle and demo media")
    assert m.analyze(path, {kind})[kind]["label"] in ("LIVE", example["truth"])


def test_auto_cpu_mock(monkeypatch):
    torch = pytest.importorskip("torch")
    import transformers

    from ai_use_detection.models.transfer import SpeechEncoder

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class MockEncoder:
        config = type("Config", (), {"num_hidden_layers": 12})

        def eval(self):
            return self

        def to(self, device):
            assert device.type == "cpu"
            return self

    for factory in (transformers.AutoFeatureExtractor, transformers.AutoModel):
        monkeypatch.setattr(factory, "from_pretrained", lambda *a, **kw: MockEncoder())
    assert SpeechEncoder("mock").device.type == "cpu"


def test_expanded_uses_saved_threshold_with_mock_encoder(monkeypatch):
    import numpy as np

    from ai_use_detection.core.domain.labels import DetectionLabel
    from ml_engine import expanded_audio

    sample = np.zeros(32000, dtype=np.float32)

    class MockEncoder:
        def encode(self, batch):
            assert batch[0] is sample
            return features

    monkeypatch.setattr(expanded_audio, "SpeechEncoder", lambda *args: MockEncoder())
    detector = expanded_audio.ExpandedAudioClassifier(
        m.ROOT / "experiments/audio_expansion/selected_head.npz", m.ROOT, "cpu"
    )
    head = detector.head
    features = np.zeros((1, head.feature_dim))
    for score, expected in [(0.75, DetectionLabel.LIVE), (0.90, DetectionLabel.TTS)]:
        logit = np.log(score / (1 - score))
        standardized = (logit - head.intercept) * head.coef / (head.coef @ head.coef)
        features[0, head.columns] = head.mean + head.scale * standardized
        result = detector.predict(sample, 16000)
        assert result.label == expected
        assert result.probabilities[DetectionLabel.TTS] == pytest.approx(score)


def test_live_speech_alert_requires_adjacent_segments():
    from backend.app.main import confirm_live_speech

    def segment(label):
        return {"audio": {"label": label, "report": {"label": label, "windows": [label]}}}

    first = segment("TTS")
    previous = confirm_live_speech(first, 0, None)
    assert first["audio"]["label"] == first["audio"]["report"]["label"] == "UNKNOWN"
    assert first["audio"]["report"]["windows"] == ["TTS"]
    second = segment("TTS")
    previous = confirm_live_speech(second, 4.25, previous)
    assert second["audio"]["label"] == "TTS"
    skipped = segment("TTS")
    assert confirm_live_speech(skipped, 13, previous) == 13
    assert skipped["audio"]["label"] == "UNKNOWN"
    assert confirm_live_speech(segment("LIVE"), 17, 13) is None
