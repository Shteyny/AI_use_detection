"""PCM WAV input with explicit normalization, downmixing and resampling."""

import wave
from pathlib import Path

import numpy as np


def resample_mono(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Windowed-sinc resampling with an anti-alias low-pass filter on downsampling."""
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("audio must be finite and mono")
    for rate in (source_rate, target_rate):
        if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
            raise ValueError("sample rates must be positive integers")
    if source_rate == target_rate or len(audio) == 0:
        return audio.copy()
    cutoff = min(1.0, target_rate / source_rate)
    radius = int(np.ceil(16 / cutoff))
    taps = np.arange(-radius, radius + 1)
    kernel = cutoff * np.sinc(cutoff * taps) * np.hanning(len(taps))
    kernel /= kernel.sum()
    filtered = np.convolve(np.pad(audio, radius, mode="edge"), kernel, mode="valid")
    count = max(1, round(len(audio) * target_rate / source_rate))
    return np.interp(np.arange(count) * source_rate / target_rate, np.arange(len(audio)), filtered)


def read_wav(path: str | Path, target_rate: int = 16000) -> tuple[np.ndarray, int]:
    """Read uncompressed 8/16/32-bit PCM; IEEE float/24-bit WAV are rejected."""
    with wave.open(str(path), "rb") as source:
        width = source.getsampwidth()
        if source.getcomptype() != "NONE" or width not in (1, 2, 4):
            raise ValueError("expected 8/16/32-bit PCM WAV")
        raw = source.readframes(source.getnframes())
        rate, channels = source.getframerate(), source.getnchannels()
    dtype = {1: "u1", 2: "<i2", 4: "<i4"}[width]
    samples = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    samples = (samples - 128) / 128 if width == 1 else samples / (2 ** (8 * width - 1))
    samples = samples.reshape(-1, channels).mean(axis=1)
    return resample_mono(samples, rate, target_rate), target_rate
