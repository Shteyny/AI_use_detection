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
