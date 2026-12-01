"""Measurable input-quality checks; never treated as proof of authenticity."""

from dataclasses import asdict, dataclass

import numpy as np

from ai_use_detection.audio.io import resample_mono


@dataclass(frozen=True)
class AudioQuality:
    duration_s: float
    rms_dbfs: float
    clipping_fraction: float
    speech_fraction: float | None
    usable: bool
    reasons: tuple[str, ...]

    def to_dict(self):
        return asdict(self)


def assess_audio(samples: np.ndarray, sample_rate: int) -> AudioQuality:
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Аудио должно быть одномерным и не содержать NaN/Inf")
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("Некорректная частота дискретизации")
    duration = len(values) / sample_rate
    rms = float(np.sqrt(np.mean((values - values.mean()) ** 2))) if len(values) else 0.0
    dbfs = float(20 * np.log10(max(rms, 1e-6)))
    clipping = float(np.mean(np.abs(values) >= 0.999)) if len(values) else 0.0
    speech = None
    try:
        import webrtcvad

        signal = resample_mono(values, sample_rate, 16000)
        pcm = (np.clip(signal, -1, 1) * 32767).astype("<i2")
        detector = webrtcvad.Vad(2)
        decisions = [
            detector.is_speech(pcm[i : i + 320].tobytes(), 16000)
            for i in range(0, len(pcm) - 319, 320)
        ]
        speech = float(np.mean(decisions)) if decisions else 0.0
    except ImportError:
        pass
    reasons = []
    if duration < 2 - 1e-6:
        reasons.append("Для устойчивого анализа требуется не менее двух секунд")
    if dbfs < -55:
        reasons.append("Сигнал слишком тихий или содержит тишину")
    if clipping > 0.1:
        reasons.append("Сильная перегрузка сигнала: более 10% отсчётов у предела амплитуды")
    if speech is not None and speech < 0.1:
        reasons.append("Речевой детектор не нашёл достаточного количества речи")
    return AudioQuality(duration, dbfs, clipping, speech, not reasons, tuple(reasons))
