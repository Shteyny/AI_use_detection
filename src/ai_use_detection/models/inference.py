"""Validated CPU checkpoints, shared preprocessing and domain adapters."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ai_use_detection.audio.io import resample_mono
from ai_use_detection.audio.mel_spectrogram import AudioFeatures, log_mel_spectrogram
from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel
from ai_use_detection.models.networks import build_network


def audio_input(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    features = log_mel_spectrogram(resample_mono(samples, sample_rate, 16000))
    if len(features) < 2:
        raise ValueError("audio is too short")
    return ((features + 50.0) / 50.0)[None, :, :]


def video_input(sequence: list[np.ndarray] | np.ndarray) -> np.ndarray:
    array = np.asarray(sequence, dtype=np.float32)
    if array.ndim != 4 or array.shape[1:] != (96, 96, 3) or len(array) == 0:
        raise ValueError("expected nonempty (T, 96, 96, 3) prepared RGB faces")
    if not np.isfinite(array).all() or np.any(array < 0) or np.any(array > 1):
        raise ValueError("face values must be finite and in [0,1]")
    return array.transpose(0, 3, 1, 2).copy()


def checkpoint_metadata(kind: str) -> dict:
    return {
        "version": 3 if kind == "video" else 2,
        "kind": kind,
        "labels": ["LIVE", "DEEPFAKE" if kind == "video" else "TTS"],
        "audio_features": asdict(AudioFeatures()),
        "face_size": 96,
        "audio_normalization": "(db+50)/50",
    }


class CheckpointClassifier:
    def __init__(self, path: str | Path, kind: str) -> None:
        self.model = build_network(kind)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        metadata = checkpoint_metadata(kind)
        if payload.get("metadata") != metadata:
            raise ValueError("checkpoint format or preprocessing does not match")
        if payload.get("training_samples", 0) <= 0:
            raise ValueError("checkpoint has no training provenance")
        self.model.load_state_dict(payload["state_dict"], strict=True)
        if not all(torch.isfinite(p).all() for p in self.model.parameters()):
            raise ValueError("checkpoint contains nonfinite weights")
        self.model.eval()
        self.labels = [DetectionLabel(label) for label in metadata["labels"]]
        self.kind = kind

    def _predict(self, values: np.ndarray) -> DetectionResult:
        with torch.inference_mode():
            scores = self.model(torch.from_numpy(values[None]).float()).softmax(dim=1)[0].numpy()
        if not np.isfinite(scores).all():
            raise ValueError("model returned nonfinite scores")
        index = int(np.argmax(scores))
        return DetectionResult(
            self.labels[index],
            float(scores[index]),
            dict(zip(self.labels, map(float, scores), strict=True)),
            "Experimental model score; requires human review and independent validation.",
        )


class TorchVideoClassifier(CheckpointClassifier):
    def __init__(self, path: str | Path) -> None:
        super().__init__(path, "video")

    def predict(self, face_sequence: list[np.ndarray]) -> DetectionResult:
        return self._predict(video_input(face_sequence))


class TorchAudioClassifier(CheckpointClassifier):
    def __init__(self, path: str | Path) -> None:
        super().__init__(path, "audio")

    def predict(self, audio_samples: np.ndarray, sample_rate: int) -> DetectionResult:
        samples = np.asarray(audio_samples, dtype=np.float64)
        if samples.ndim == 1 and len(samples) and np.isfinite(samples).all():
            if np.sqrt(np.mean(samples**2)) < 1e-4:
                return DetectionResult(
                    DetectionLabel.UNKNOWN,
                    0.0,
                    explanation="Insufficient audio energy for classification",
                )
        return self._predict(audio_input(audio_samples, sample_rate))
