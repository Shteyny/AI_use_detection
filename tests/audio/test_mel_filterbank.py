import numpy as np
import pytest

from ai_use_detection.audio.mel_filterbank import hz_to_mel, mel_filterbank, mel_to_hz


def test_htk_scale_and_roundtrip():
    assert float(hz_to_mel(1000)) == pytest.approx(999.9855371396244)
    frequencies = np.array([0, 50, 1000, 8000])
    np.testing.assert_allclose(mel_to_hz(hz_to_mel(frequencies)), frequencies, atol=1e-10)


def test_filter_shape_support_and_area():
    filters = mel_filterbank(n_fft=4096, n_mels=40)
    assert filters.shape == (40, 2049)
    assert np.all(filters >= 0)
    assert np.all(filters[:, 0] == 0)
    np.testing.assert_allclose(filters.sum(axis=1) * 16000 / 4096, 1.0, atol=0.005)
    assert np.all(np.diff(filters.argmax(axis=1)) > 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_rate": 0},
        {"n_fft": 0},
        {"n_mels": True},
        {"f_min": -1},
        {"f_max": 9000},
        {"f_max": np.nan},
        {"n_fft": 8, "n_mels": 100},
    ],
)
def test_invalid_bank(kwargs):
    with pytest.raises(ValueError):
        mel_filterbank(**kwargs)


@pytest.mark.parametrize("function", [hz_to_mel, mel_to_hz])
@pytest.mark.parametrize("value", [-1, np.inf, np.nan])
def test_invalid_scale_values(function, value):
    with pytest.raises(ValueError):
        function(value)
