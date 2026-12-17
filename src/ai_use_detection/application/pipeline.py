"""Bounded per-face temporal windows, tracking and score smoothing."""

from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import numpy as np

from ai_use_detection.application.triage import TriageService, TriageStatus
from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel
from ai_use_detection.core.ports.detection import VideoClassifier
from ai_use_detection.tracking.iou_tracker import IoUTracker
from ai_use_detection.video.faces import prepare_face


class BoxDetector(Protocol):
    def detect_boxes(self, frame: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class FaceObservation:
    track_id: int
    bbox: tuple
    result: DetectionResult
    priority: TriageStatus
    window_start_frame_offset: int | None = None
    window_deepfake_score: float | None = None


class VideoPipeline:
    def __init__(
        self,
        detector: BoxDetector,
        classifier: VideoClassifier | None = None,
        window_size: int = 16,
        inference_stride: int = 8,
        smoothing: float = 0.4,
        max_faces: int = 8,
    ) -> None:
        for value in (window_size, inference_stride, max_faces):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("window_size, inference_stride and max_faces must be positive")
        if not 0 < smoothing <= 1:
            raise ValueError("smoothing must be in (0,1]")
        self.detector, self.classifier = detector, classifier
        self.window_size, self.inference_stride = window_size, inference_stride
        self.smoothing, self.max_faces = smoothing, max_faces
        self.tracker = IoUTracker(max_age=5)
        self.triage = TriageService()
        self._windows: dict[int, deque] = {}
        self._counts: dict[int, int] = {}
        self._results: dict[int, DetectionResult] = {}
        self.last_latency_ms = 0.0

    def explanation_window(self, track_id: int):
        """Return the window only on a fresh inference step."""
        window = self._windows.get(track_id)
        count = self._counts.get(track_id, 0)
        if (
            window is not None
            and len(window) == self.window_size
            and (count - self.window_size) % self.inference_stride == 0
        ):
            return list(window)
        return None

    def process(self, frame: np.ndarray) -> list[FaceObservation]:
        start = perf_counter()
        boxes = self.detector.detect_boxes(frame)
        if len(boxes):
            # Keep largest faces to bound CPU and memory in crowded conferences.
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            boxes = boxes[np.argsort(-areas, kind="stable")[: self.max_faces]]
        tracks = self.tracker.update(boxes)
        active = {track.track_id for track in tracks}
        for track_id in set(self._windows) - active:
            self._windows.pop(track_id)
            self._counts.pop(track_id, None)
            self._results.pop(track_id, None)
        observations = []
        for track in tracks:
            if not track.is_detected:
                # Never join a new temporal sequence to samples before a detection gap.
                self._windows.pop(track.track_id, None)
                self._counts.pop(track.track_id, None)
                self._results.pop(track.track_id, None)
                continue
            key = track.track_id
            window = self._windows.setdefault(key, deque(maxlen=self.window_size))
            window.append(prepare_face(frame, track.bbox))
            count = self._counts.get(key, 0) + 1
            self._counts[key] = count
            raw_score = None
            if self.classifier and len(window) == self.window_size:
                if (
                    key not in self._results
                    or (count - self.window_size) % self.inference_stride == 0
                ):
                    result = self.classifier.predict(list(window))
                    raw_score = result.probabilities.get(DetectionLabel.DEEPFAKE)
                    previous = self._results.get(key)
                    if previous and result.probabilities and previous.probabilities:
                        probs = {
                            label: self.smoothing * result.probabilities.get(label, 0.0)
                            + (1 - self.smoothing) * previous.probabilities.get(label, 0.0)
                            for label in result.probabilities.keys() | previous.probabilities.keys()
                        }
                        label = max(probs, key=probs.get)
                        result = DetectionResult(
                            label,
                            probs[label],
                            probs,
                            result.explanation,
                            fallback_head=result.fallback_head,
                        )
                    self._results[key] = result
            result = self._results.get(
                key,
                DetectionResult(
                    DetectionLabel.UNKNOWN,
                    0.0,
                    explanation="Model not loaded"
                    if self.classifier is None
                    else "Collecting window",
                ),
            )
            observations.append(
                FaceObservation(
                    key,
                    track.bbox,
                    result,
                    self.triage.evaluate(result),
                    self.window_size - 1 if raw_score is not None else None,
                    raw_score,
                )
            )
        self.last_latency_ms = (perf_counter() - start) * 1000
        return observations
