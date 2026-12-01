import numpy as np
import pytest

from ai_use_detection.audio.windows import hann_window


def test_periodic_hann_known_values():
    np.testing.assert_allclose(hann_window(4), [0, 0.5, 1, 0.5], atol=1e-15)


@pytest.mark.parametrize("length", [1, 2, 5, 64])
def test_symmetric_hann_matches_numpy(length):
    np.testing.assert_allclose(hann_window(length, periodic=False), np.hanning(length), atol=1e-14)


@pytest.mark.parametrize("length", [0, -1, True, 2.5])
def test_invalid_length(length):
    with pytest.raises(ValueError):
        hann_window(length)


def test_rejects_nonboolean_periodicity():
    with pytest.raises(ValueError):
        hann_window(4, periodic=1)
