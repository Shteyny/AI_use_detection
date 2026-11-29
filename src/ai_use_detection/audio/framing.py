"""Разбиение аудиосигнала на перекрывающиеся кадры."""

import numpy as np
from numpy.typing import NDArray


def frame_signal(
    signal: NDArray[np.float64],
    frame_length: int,
    hop_length: int,
    pad_end: bool = False,
) -> NDArray[np.float64]:
    """Разбивает одномерный сигнал на кадры фиксированной длины.

    Args:
        signal: Одномерный аудиосигнал.
        frame_length: Количество отсчётов в одном кадре.
        hop_length: Шаг между началами соседних кадров.
        pad_end: Дополнять ли последний неполный кадр нулями.

    Returns:
        Двумерный массив формы (n_frames, frame_length).

    Raises:
        ValueError: При некорректных параметрах или сигнале.
    """
    if not isinstance(frame_length, int) or isinstance(frame_length, bool):
        raise ValueError("frame_length должен быть целым числом.")

    if not isinstance(hop_length, int) or isinstance(hop_length, bool):
        raise ValueError("hop_length должен быть целым числом.")

    if frame_length <= 0:
        raise ValueError("frame_length должен быть положительным.")

    if hop_length <= 0:
        raise ValueError("hop_length должен быть положительным.")

    if not isinstance(pad_end, bool):
        raise ValueError("pad_end должен иметь тип bool.")

    audio = np.asarray(signal, dtype=np.float64)

    if audio.ndim != 1:
        raise ValueError("Аудиосигнал должен быть одномерным.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Аудиосигнал не должен содержать NaN или Inf.")

    signal_length = len(audio)

    if signal_length == 0:
        return np.empty((0, frame_length), dtype=np.float64)

    if signal_length < frame_length:
        if not pad_end:
            return np.empty((0, frame_length), dtype=np.float64)

        padded = np.zeros(frame_length, dtype=np.float64)
        padded[:signal_length] = audio

        return padded.reshape(1, frame_length)

    n_frames = 1 + (signal_length - frame_length) // hop_length

    if pad_end:
        remainder = (signal_length - frame_length) % hop_length

        if remainder != 0:
            n_frames += 1

    required_length = (n_frames - 1) * hop_length + frame_length

    if required_length > signal_length:
        padded = np.zeros(required_length, dtype=np.float64)
        padded[:signal_length] = audio
        audio = padded

    return np.lib.stride_tricks.sliding_window_view(
        audio,
        frame_length,
    )[::hop_length][:n_frames].copy()
