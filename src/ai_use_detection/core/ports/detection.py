"""Interfaces for detection and explainability components."""

from typing import Protocol

import numpy as np

from ai_use_detection.core.domain.detection_result import DetectionResult


class FaceDetector(Protocol):
    """Detects and optionally aligns faces in a frame."""

    def detect(self, frame: np.ndarray) -> list[np.ndarray]:
        """Return face crops found in the frame."""


class VideoClassifier(Protocol):
    """Classifies a sequence of face crops."""

    def predict(self, face_sequence: list[np.ndarray]) -> DetectionResult:
        """Return the video-based prediction."""


class AudioClassifier(Protocol):
    """Classifies an audio sample or feature sequence."""

    def predict(self, audio_samples: np.ndarray, sample_rate: int) -> DetectionResult:
        """Return the audio-based prediction."""


class Explainer(Protocol):
    """Produces an explanation artifact for a model decision."""

    def explain(self, model_input: np.ndarray, class_index: int) -> np.ndarray:
        """Return a heatmap or other explanation array."""
