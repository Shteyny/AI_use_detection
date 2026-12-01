"""Uncentered, one-sided STFT with explicit end padding."""

import numpy as np

from ai_use_detection.audio.framing import frame_signal
from ai_use_detection.audio.windows import hann_window


def stft(
    signal: np.ndarray,
    n_fft: int = 512,
    hop_length: int = 160,
    win_length: int | None = None,
    pad_end: bool = True,
) -> np.ndarray:
    """Return complex spectra shaped (time, frequency); no amplitude normalization.

    Frames start at sample zero. Short windows are right-padded before the FFT.
    Empty input gives (0, n_fft // 2 + 1).
    """
    window_length = n_fft if win_length is None else win_length
    window = hann_window(window_length)
    if isinstance(n_fft, bool) or not isinstance(n_fft, int) or n_fft < window_length:
        raise ValueError("n_fft must be an integer >= win_length")
    frames = frame_signal(signal, window_length, hop_length, pad_end)
    if len(frames) == 0:
        return np.empty((0, n_fft // 2 + 1), dtype=np.complex128)
    return np.fft.rfft(frames * window, n=n_fft, axis=1)
