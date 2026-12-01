import json

import numpy as np
import pytest

pytest.importorskip("torch")

from ai_use_detection.models import transfer


def bundle(tmp_path, kind="audio", scale=1):
    np.savez(
        tmp_path / "head.npz",
        mean=np.zeros(2),
        scale=np.full(2, scale),
        coef=np.ones(2),
        intercept=np.array(0.0),
    )
    path = tmp_path / "model.json"
    path.write_text(
        json.dumps({"version": 1, "kind": kind, "encoder_path": "unused", "head_path": "head.npz"})
    )
    return path


class Encoder:
    def __init__(self, *_):
        pass

    def encode(self, samples):
        return np.ones((len(samples), 2), dtype=np.float32)


def test_inference_uses_saved_standardization_and_head(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "SpeechEncoder", Encoder)
    classifier = transfer.TransferClassifier(bundle(tmp_path), "audio")
    values = np.sin(2 * np.pi * 440 * np.arange(32000) / 16000) * 0.1
    result = classifier.predict(values, 16000)
    assert result.label.value == "TTS"
    assert result.confidence == pytest.approx(1 / (1 + np.exp(-2)))
    assert classifier.predict(np.zeros(32000), 16000).label.value == "UNKNOWN"


def test_invalid_head_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "SpeechEncoder", Encoder)
    with pytest.raises(ValueError):
        transfer.TransferClassifier(bundle(tmp_path, scale=0), "audio")
