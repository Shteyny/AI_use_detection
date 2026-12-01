"""Log-mel power features used by both training and inference."""

from dataclasses import dataclass

import numpy as np

from ai_use_detection.audio.mel_filterbank import mel_filterbank
from ai_use_detection.audio.stft import stft


@dataclass(frozen=True)
class AudioFeatures:
    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int = 160
    n_mels: int = 40
    floor: float = 1e-10

    def __post_init__(self) -> None:
        mel_filterbank(self.sample_rate, self.n_fft, self.n_mels)
        if isinstance(self.hop_length, bool) or not isinstance(self.hop_length, int):
            raise ValueError("hop_length must be a positive integer")
        if self.hop_length <= 0 or not np.isfinite(self.floor) or self.floor <= 0:
            raise ValueError("hop_length and floor must be positive")


def log_mel_spectrogram(signal: np.ndarray, config: AudioFeatures | None = None) -> np.ndarray:
    """Return (time, mel) float32 features in dB relative to power 1.

    No clip-relative normalization: silence remains at 10*log10(floor).
    """
    config = config or AudioFeatures()
    spectrum = stft(signal, config.n_fft, config.hop_length)
    bank = mel_filterbank(config.sample_rate, config.n_fft, config.n_mels)
    power = np.abs(spectrum) ** 2 / config.n_fft
    return (10.0 * np.log10(np.maximum(power @ bank.T, config.floor))).astype(np.float32)
