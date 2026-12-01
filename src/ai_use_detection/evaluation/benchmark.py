"""Synthetic CPU smoke/load checks; never reports model detection accuracy."""

import platform
from time import perf_counter

import cv2
import numpy as np

from ai_use_detection.application.pipeline import VideoPipeline
from ai_use_detection.audio.mel_spectrogram import log_mel_spectrogram
from ai_use_detection.video.faces import HaarFaceDetector


def run_benchmark(iterations: int = 100) -> dict:
    if iterations < 1:
        raise ValueError("iterations must be positive")
    rng = np.random.default_rng(42)
    rate = 16000
    signal = np.sin(2 * np.pi * 440 * np.arange(rate * 2) / rate)
    audio_times, video_times = [], []
    pipeline = VideoPipeline(HaarFaceDetector())
    for _ in range(iterations):
        start = perf_counter()
        features = log_mel_spectrogram(signal + rng.normal(0, 0.1, len(signal)))
        assert np.isfinite(features).all()
        audio_times.append((perf_counter() - start) * 1000)
        frame = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        frame = cv2.resize(cv2.resize(frame, (80, 60)), (320, 240))
        start = perf_counter()
        pipeline.process(frame)
        video_times.append((perf_counter() - start) * 1000)

    def summary(times):
        return {
            "mean_ms": float(np.mean(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "max_ms": float(np.max(times)),
        }

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "iterations": iterations,
        "audio_2s_features": summary(audio_times),
        "video_320x240_detector_only": summary(video_times),
        "scope": "Synthetic noisy audio/degraded random frames; no trained model accuracy",
    }
