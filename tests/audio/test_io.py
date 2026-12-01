import wave

import numpy as np
import pytest

from ai_use_detection.audio.io import read_wav, resample_mono


def test_pcm_stereo_downmix(tmp_path):
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(np.array([[16384, -16384], [8192, 8192]], dtype="<i2").tobytes())
    samples, rate = read_wav(path)
    assert rate == 16000
    np.testing.assert_allclose(samples, [0, 0.25])


def test_resampling_suppresses_above_nyquist_and_preserves_passband():
    time = np.arange(48000) / 48000
    low = resample_mono(np.sin(2 * np.pi * 1000 * time), 48000, 16000)
    high = resample_mono(np.sin(2 * np.pi * 14000 * time), 48000, 16000)
    assert len(low) == 16000
    assert np.std(low[100:-100]) == pytest.approx(1 / np.sqrt(2), abs=0.01)
    assert np.std(high[100:-100]) < 0.01


@pytest.mark.parametrize(
    "samples,source,target", [([np.nan], 16000, 16000), ([[1]], 16000, 16000), ([1], 0, 1)]
)
def test_invalid_resampling(samples, source, target):
    with pytest.raises(ValueError):
        resample_mono(samples, source, target)
