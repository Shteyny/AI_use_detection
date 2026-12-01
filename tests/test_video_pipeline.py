import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("av")

from ai_use_detection.application.pipeline import VideoPipeline
from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel as L
from ai_use_detection.ui.streaming import LiveAudioProcessor, LiveVideoProcessor
from ai_use_detection.video.capture import OpenCVSource
from ai_use_detection.video.faces import HaarFaceDetector, prepare_face


class Detector:
    boxes = np.array([[5.0, 5, 30, 30]])

    def detect_boxes(self, frame):
        return self.boxes


class Classifier:
    calls = 0

    def predict(self, sequence):
        self.calls += 1
        score = 0.9 if self.calls == 1 else 0.5
        return DetectionResult(L.DEEPFAKE, score, {L.DEEPFAKE: score, L.LIVE: 1 - score})


def test_crop_clips_bounds_and_converts_color():
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    frame[:, :, 2] = 255
    crop = prepare_face(frame, (-5, -5, 30, 30))
    assert crop.shape == (96, 96, 3)
    np.testing.assert_array_equal(crop[0, 0], [1, 0, 0])
    with pytest.raises(ValueError):
        prepare_face(frame, (50, 50, 60, 60))


def test_window_tracking_smoothing_and_no_stale_result():
    detector, classifier = Detector(), Classifier()
    pipeline = VideoPipeline(detector, classifier, window_size=2, inference_stride=2, smoothing=0.5)
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    assert pipeline.process(frame)[0].result.label == L.UNKNOWN
    result = pipeline.process(frame)[0]
    assert result.track_id == 1
    assert result.result.confidence == 0.9
    pipeline.process(frame)
    assert classifier.calls == 1
    assert pipeline.process(frame)[0].result.confidence == pytest.approx(0.7)
    detector.boxes = np.empty((0, 4))
    assert pipeline.process(frame) == []
    detector.boxes = Detector.boxes
    assert pipeline.process(frame)[0].result.label == L.UNKNOWN
    detector.boxes = np.empty((0, 4))
    for _ in range(10):
        pipeline.process(frame)
    assert not pipeline._windows
    assert not pipeline._results


def test_no_model_never_claims_live():
    pipeline = VideoPipeline(Detector(), window_size=1)
    assert pipeline.process(np.zeros((40, 40, 3), dtype=np.uint8))[0].result.label == L.UNKNOWN


def test_capture_roundtrip_and_release(tmp_path):
    import cv2

    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (40, 40))
    assert writer.isOpened()
    for index in range(5):
        writer.write(np.full((40, 40, 3), index * 30, dtype=np.uint8))
    writer.release()
    with OpenCVSource(path) as source:
        assert [index for index, _ in source.frames(stride=2)] == [0, 2, 4]
    assert source.read_frame() is None
    with pytest.raises(OSError):
        OpenCVSource(tmp_path / "missing.avi")


def test_haar_empty_frame_has_no_faces():
    assert HaarFaceDetector().detect_boxes(np.zeros((100, 100, 3), dtype=np.uint8)).shape == (0, 4)


def test_realtime_processors_and_error_visibility():
    import av

    processor = LiveVideoProcessor(VideoPipeline(Detector()))
    frame = av.VideoFrame.from_ndarray(np.zeros((40, 40, 3), dtype=np.uint8), format="bgr24")
    assert processor.recv(frame).width == 40
    assert len(processor.snapshot()[0]) == 1
    processor.on_ended()
    assert processor.snapshot()[0] == []
    audio = LiveAudioProcessor(None)
    assert audio.snapshot() == (None, "")


def test_audio_queued_frames_are_not_dropped(monkeypatch):
    import asyncio

    import av

    from ai_use_detection.application.quality import AudioQuality

    monkeypatch.setattr(
        "ai_use_detection.ui.streaming.assess_audio",
        lambda *_: AudioQuality(2, -20, 0, 0.8, True, ()),
    )

    class AudioClassifier:
        calls = 0

        def predict(self, samples, rate):
            self.calls += 1
            assert samples.shape == (32000,)
            assert rate == 16000
            return DetectionResult(L.LIVE, 0.8, {L.LIVE: 0.8, L.TTS: 0.2})

    classifier = AudioClassifier()
    processor = LiveAudioProcessor(classifier)
    frames = []
    for index in range(120):
        frame = av.AudioFrame.from_ndarray(
            np.zeros((1, 960), dtype=np.int16), format="s16", layout="mono"
        )
        frame.sample_rate = 48000
        frame.pts = index * 960
        frames.append(frame)
    assert len(asyncio.run(processor.recv_queued(frames))) == len(frames)
    assert classifier.calls == 1
    assert processor.snapshot()[0].label == L.LIVE
    assert len(processor.buffer) < 32000


def test_temporal_buffers_stay_bounded_under_load():
    pipeline = VideoPipeline(Detector(), window_size=16)
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    for _ in range(1000):
        pipeline.process(frame)
    assert len(pipeline._windows) == 1
    assert len(pipeline._windows[1]) == 16
