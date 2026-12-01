import numpy as np
import pytest

from ai_use_detection.audio.stft import stft


def test_dc_and_impulse_fft_scaling():
    spectra = stft(np.ones(8), n_fft=8, hop_length=8)
    assert spectra.shape == (1, 5)
    np.testing.assert_allclose(spectra[0, 0], 4.0)
    impulse = np.zeros(8)
    impulse[4] = 1
    np.testing.assert_allclose(np.abs(stft(impulse, 8, 8)), 1.0)


def test_tone_peak_is_at_expected_bin():
    signal = np.sin(2 * np.pi * 8 * np.arange(256) / 256)
    assert np.abs(stft(signal, 256, 128)[0]).argmax() == 8


def test_window_padding_and_frames():
    result = stft(np.arange(6.0), 8, 2, win_length=4)
    expected = np.fft.rfft([[0, 0.5, 2, 1.5], [0, 1.5, 4, 2.5]], n=8, axis=1)
    np.testing.assert_allclose(result, expected, atol=1e-14)


def test_empty_short_and_end_padding():
    assert stft(np.array([])).shape == (0, 257)
    assert stft(np.ones(3), 8, 2).shape == (1, 5)
    assert stft(np.ones(3), 8, 2, pad_end=False).shape == (0, 5)
    assert stft(np.ones(9), 8, 2).shape == (2, 5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_fft": 0},
        {"n_fft": True},
        {"n_fft": 3, "win_length": 4},
        {"hop_length": 0},
        {"pad_end": 1},
    ],
)
def test_invalid_stft_config(kwargs):
    with pytest.raises(ValueError):
        stft(np.ones(8), **kwargs)


@pytest.mark.parametrize("signal", [np.ones((2, 2)), np.array([np.nan]), np.array([np.inf])])
def test_invalid_signal(signal):
    with pytest.raises(ValueError):
        stft(signal)
