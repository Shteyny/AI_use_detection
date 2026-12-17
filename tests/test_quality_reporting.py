import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ai_use_detection.application.quality import AudioQuality, assess_audio
from ai_use_detection.application.reporting import audio_report, result_window, video_report
from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel as L


def test_silence_clipping_and_short_audio_are_rejected():
    assert not assess_audio(np.zeros(32000), 16000).usable
    assert not assess_audio(np.ones(32000), 16000).usable
    assert not assess_audio(np.ones(100), 16000).usable


def test_speech_fraction_uses_complete_twenty_ms_frames(monkeypatch):
    class Detector:
        def __init__(self, mode):
            pass

        def is_speech(self, frame, rate):
            assert len(frame) == 640 and rate == 16000
            return bool(np.std(np.frombuffer(frame, dtype="<i2")) > 100)

    monkeypatch.setitem(sys.modules, "webrtcvad", SimpleNamespace(Vad=Detector))
    values = np.concatenate([np.zeros(16000), np.random.default_rng(42).normal(0, 0.1, 16000)])
    quality = assess_audio(values, 16000)
    assert quality.usable
    assert quality.speech_fraction == 0.5


@pytest.mark.parametrize("values,rate", [([np.nan], 16000), ([[1]], 16000), ([1], 0)])
def test_invalid_audio(values, rate):
    with pytest.raises(ValueError):
        assess_audio(values, rate)


def test_audio_report_accounts_for_unknown_and_tail():
    quality = AudioQuality(2, -20, 0, 0.8, True, ())
    result = DetectionResult(L.TTS, 0.9, {L.TTS: 0.9, L.LIVE: 0.1})
    first = result_window(result, quality, 0, 2)
    second = result_window(DetectionResult(L.UNKNOWN, 0), quality, 2, 4)
    report = audio_report([first, second], "test", 4.5, 10)
    assert report["coverage"] == pytest.approx(2 / 4.5)
    assert report["review_required"]
    assert "1 из 1" in report["conclusion_ru"]
    assert report["windows"][0]["label_ru"].startswith("Признаки")


def test_video_intervals_do_not_mix_people():
    events = [
        {"track_id": person, "frame": frame, "label": "DEEPFAKE", "score": 0.9}
        for frame in range(3)
        for person in (1, 2)
    ]
    report = video_report(events, 5, 25, "test", 100)
    assert len(report["intervals"]) == 2
    assert report["coverage"] == 0.6
    assert all(i["end_s"] == pytest.approx(0.12) for i in report["intervals"])


def test_file_verdict_requires_disjoint_strong_windows_on_one_track():
    events = [
        {"track_id": 1, "frame": i, "label": "DEEPFAKE", "score": 0.99} for i in range(15, 32)
    ]
    for i in (0, 8, 16):
        events[i].update(window_start=i, window_score=0.99)

    def verdict(rows):
        return video_report(rows, 32, 30, "test", 0)["label"]

    assert verdict(events[:16]) == "UNKNOWN"  # only overlapping windows and cached labels
    assert verdict(events) == "DEEPFAKE"
    assert verdict([*events[:-1], {**events[-1], "track_id": 2}]) == "UNKNOWN"
    assert verdict([*events[:8], {**events[8], "window_score": 0.6}, *events[9:]]) == "UNKNOWN"
    assert verdict([*events[:10], *events[11:]]) == "UNKNOWN"
    assert verdict([{**events[0], "label": "LIVE", "window_score": 0.1}]) == "LIVE"
    assert verdict([]) == "UNKNOWN"


def test_mixed_speech_keeps_intervals_for_review():
    windows = [
        {"start_s": 0, "end_s": 2, "label": "LIVE"},
        {"start_s": 2, "end_s": 4, "label": "TTS"},
    ]
    report = audio_report(windows, "test", 4, 10)
    assert report["label"] == "UNKNOWN"
    assert report["review_required"]
    assert report["windows"] == windows


def test_track_median_ignores_cached_labels_and_keeps_faces_separate():
    from ai_use_detection.application.reporting import track_verdict

    def track(person, scores):
        return [{"track_id": person, "window_score": p} for p in scores]

    original = track(1, [0.1, 0.9, 0.2])
    cached = [{"track_id": 1, "score": 0.99}] * 10
    assert track_verdict(original + cached) == "LIVE"
    assert track_verdict(original + track(2, [0.9, 0.7, 0.3])) == "DEEPFAKE"
    assert track_verdict(track(1, [0.9]) + track(2, [0.8, 0.9])) == "UNKNOWN"
    assert track_verdict(track(1, [0.1, 0.5, 0.9])) == "UNKNOWN"


def test_sparse_beeps_and_steady_tone_are_not_speech():
    time = np.arange(32000) / 16000
    tone = 0.2 * np.sin(2 * np.pi * 400 * time)
    beeps = tone * ((time % 0.5) < 0.04)
    assert not assess_audio(beeps, 16000).usable
    assert not assess_audio(tone, 16000).usable
