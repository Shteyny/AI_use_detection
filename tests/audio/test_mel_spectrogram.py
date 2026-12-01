import numpy as np
import pytest

from ai_use_detection.audio.mel_filterbank import hz_to_mel, mel_to_hz
from ai_use_detection.audio.mel_spectrogram import AudioFeatures, log_mel_spectrogram


def test_silence_empty_and_short_input():
    assert log_mel_spectrogram(np.array([])).shape == (0, 40)
    silent = log_mel_spectrogram(np.zeros(32000))
    assert silent.shape == (198, 40)
    assert silent.dtype == np.float32
    np.testing.assert_allclose(silent, -100)
    assert log_mel_spectrogram(np.zeros(2)).shape == (1, 40)


def test_pipeline_tone_location_and_power_scaling():
    signal = np.sin(2 * np.pi * 1000 * np.arange(16000) / 16000)
    original = signal.copy()
    features = log_mel_spectrogram(signal)
    doubled = log_mel_spectrogram(signal * 2)
    centers = mel_to_hz(np.linspace(hz_to_mel(0), hz_to_mel(8000), 42))[1:-1]
    peak = features.mean(axis=0).argmax()
    assert centers[peak] == pytest.approx(1000, abs=100)
    np.testing.assert_allclose(doubled[:, peak] - features[:, peak], 20 * np.log10(2), atol=1e-5)
    np.testing.assert_array_equal(signal, original)


@pytest.mark.parametrize(
    "kwargs",
    [{"floor": 0}, {"floor": np.nan}, {"hop_length": True}, {"hop_length": 0}, {"sample_rate": -1}],
)
def test_feature_config_validation(kwargs):
    with pytest.raises(ValueError):
        AudioFeatures(**kwargs)
