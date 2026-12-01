"""HTK mel scale and triangular filters sampled at real FFT frequencies."""

import numpy as np


def hz_to_mel(frequency: np.ndarray | float) -> np.ndarray:
    values = np.asarray(frequency, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("frequency must be finite and nonnegative")
    return 2595.0 * np.log10(1.0 + values / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    values = np.asarray(mel, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("mel must be finite and nonnegative")
    return 700.0 * np.expm1(values * np.log(10.0) / 2595.0)


def mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 40,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> np.ndarray:
    """Return (mel, frequency) area-normalized filters; reject empty bands."""
    for name, value in (("sample_rate", sample_rate), ("n_fft", n_fft), ("n_mels", n_mels)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    upper = sample_rate / 2 if f_max is None else f_max
    if not (np.isfinite(f_min) and np.isfinite(upper) and 0 <= f_min < upper <= sample_rate / 2):
        raise ValueError("require 0 <= f_min < f_max <= Nyquist")
    edges = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(upper), n_mels + 2))
    frequencies = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    rising = (frequencies[None, :] - edges[:-2, None]) / np.diff(edges)[:-1, None]
    falling = (edges[2:, None] - frequencies[None, :]) / np.diff(edges)[1:, None]
    bank = np.maximum(0, np.minimum(rising, falling))
    bank *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    if np.any(bank.sum(axis=1) == 0):
        raise ValueError("empty mel bands: increase n_fft or reduce n_mels")
    return bank
