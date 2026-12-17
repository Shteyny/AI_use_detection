import ml_engine


def test_default_video_and_overrides(monkeypatch):
    monkeypatch.delenv("VIDEO_MODEL", raising=False)
    checkpoints = ml_engine.ROOT / "checkpoints"
    assert ml_engine.bundle("video") == checkpoints / "temporal/video.json"
    monkeypatch.setenv("VIDEO_MODEL", "baseline")
    assert ml_engine.bundle("video") == checkpoints / "video-uadfv.json"
    monkeypatch.setenv("VIDEO_MODEL", "ff23")
    assert ml_engine.bundle("video") == checkpoints / "ff23/video-ff23.json"
