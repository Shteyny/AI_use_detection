"""WebRTC processors publish snapshots without calling Streamlit from worker threads."""

from threading import Lock

import av
import cv2
import numpy as np

from ai_use_detection.application.pipeline import VideoPipeline
from ai_use_detection.application.quality import assess_audio
from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel
from ai_use_detection.core.ports.detection import AudioClassifier


def draw_observations(frame: np.ndarray, observations: list) -> np.ndarray:
    result = frame.copy()
    for observation in observations:
        x1, y1, x2, y2 = map(int, observation.bbox)
        color = (0, 180, 255) if observation.priority.value != "NORMAL" else (170, 170, 170)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        text = f"#{observation.track_id} {observation.result.label.value}"
        if observation.result.probabilities:
            text += f" {observation.result.confidence:.2f}"
        cv2.putText(
            result, text, (max(0, x1), max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
        )
    return result


class LiveVideoProcessor:
    def __init__(self, pipeline: VideoPipeline) -> None:
        self.pipeline = pipeline
        self.lock = Lock()
        self.observations = []
        self.error = ""
        self.latency_ms = 0.0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        array = frame.to_ndarray(format="bgr24")
        try:
            observations = self.pipeline.process(array)
            with self.lock:
                self.observations = observations
                self.latency_ms = self.pipeline.last_latency_ms
                self.error = ""
            return av.VideoFrame.from_ndarray(
                draw_observations(array, observations), format="bgr24"
            )
        except Exception as error:
            with self.lock:
                self.error = str(error)
                self.observations = []
            return frame

    def snapshot(self) -> tuple:
        with self.lock:
            return list(self.observations), self.latency_ms, self.error

    def on_ended(self) -> None:
        with self.lock:
            self.observations = []


class LiveAudioProcessor:
    def __init__(self, classifier: AudioClassifier | None) -> None:
        self.classifier = classifier
        self.resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        self.buffer = np.empty(0, dtype=np.float32)
        self.lock = Lock()
        self.result = None
        self.error = ""

    def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
        if self.classifier is None:
            return frame
        try:
            for converted in self.resampler.resample(frame):
                self.buffer = np.concatenate((self.buffer, converted.to_ndarray().reshape(-1)))
                while len(self.buffer) >= 32000:
                    chunk = self.buffer[:32000]
                    quality = assess_audio(chunk, 16000)
                    result = (
                        self.classifier.predict(chunk, 16000)
                        if quality.usable
                        else DetectionResult(
                            DetectionLabel.UNKNOWN, 0, explanation="; ".join(quality.reasons)
                        )
                    )
                    self.buffer = self.buffer[32000:]
                    with self.lock:
                        self.result, self.error = result, ""
        except Exception as error:
            self.buffer = np.empty(0, dtype=np.float32)
            with self.lock:
                self.error, self.result = str(error), None
        return frame

    def snapshot(self) -> tuple:
        with self.lock:
            return self.result, self.error

    async def recv_queued(self, frames: list[av.AudioFrame]) -> list[av.AudioFrame]:
        # Audio samples must remain contiguous even if inference takes more than
        # one frame interval. WebRTC's default recv fallback drops queued frames.
        return [self.recv(frame) for frame in frames]

    def on_ended(self) -> None:
        self.buffer = np.empty(0, dtype=np.float32)
        with self.lock:
            self.result = None
