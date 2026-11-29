"""Тесты разбиения аудиосигнала на кадры."""

import numpy as np
import pytest

from ai_use_detection.audio.framing import frame_signal


def test_frame_signal_basic() -> None:
    signal = np.arange(8, dtype=np.float64)

    frames = frame_signal(signal, frame_length=4, hop_length=2)

    expected = np.array(
        [
            [0, 1, 2, 3],
            [2, 3, 4, 5],
            [4, 5, 6, 7],
        ],
        dtype=np.float64,
    )

    np.testing.assert_array_equal(frames, expected)


def test_frame_signal_without_overlap() -> None:
    signal = np.arange(8, dtype=np.float64)

    frames = frame_signal(signal, frame_length=4, hop_length=4)

    assert frames.shape == (2, 4)


def test_frame_signal_with_padding() -> None:
    signal = np.arange(7, dtype=np.float64)

    frames = frame_signal(
        signal,
        frame_length=4,
        hop_length=2,
        pad_end=True,
    )

    expected = np.array(
        [
            [0, 1, 2, 3],
            [2, 3, 4, 5],
            [4, 5, 6, 0],
        ],
        dtype=np.float64,
    )

    np.testing.assert_array_equal(frames, expected)


def test_frame_signal_short_signal_without_padding() -> None:
    signal = np.array([1.0, 2.0])

    frames = frame_signal(signal, frame_length=4, hop_length=2)

    assert frames.shape == (0, 4)


def test_frame_signal_short_signal_with_padding() -> None:
    signal = np.array([1.0, 2.0])

    frames = frame_signal(
        signal,
        frame_length=4,
        hop_length=2,
        pad_end=True,
    )

    np.testing.assert_array_equal(
        frames,
        np.array([[1.0, 2.0, 0.0, 0.0]]),
    )


def test_frame_signal_empty() -> None:
    frames = frame_signal(
        np.array([], dtype=np.float64),
        frame_length=4,
        hop_length=2,
    )

    assert frames.shape == (0, 4)


def test_frame_signal_does_not_modify_original() -> None:
    signal = np.arange(8, dtype=np.float64)
    original = signal.copy()

    frame_signal(signal, frame_length=4, hop_length=2)

    np.testing.assert_array_equal(signal, original)


def test_frame_signal_returns_independent_array() -> None:
    signal = np.arange(8, dtype=np.float64)

    frames = frame_signal(signal, frame_length=4, hop_length=2)
    frames[0, 0] = 100.0

    assert signal[0] == 0.0


@pytest.mark.parametrize(
    ("frame_length", "hop_length"),
    [
        (0, 1),
        (-1, 1),
        (4, 0),
        (4, -1),
        (1.5, 1),
        (4, 1.5),
    ],
)
def test_frame_signal_rejects_invalid_parameters(
    frame_length: int,
    hop_length: int,
) -> None:
    with pytest.raises(ValueError):
        frame_signal(
            np.arange(8, dtype=np.float64),
            frame_length,
            hop_length,
        )


def test_frame_signal_rejects_multidimensional_input() -> None:
    signal = np.zeros((2, 4))

    with pytest.raises(ValueError, match="одномерным"):
        frame_signal(signal, frame_length=4, hop_length=2)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), -float("inf")])
def test_frame_signal_rejects_non_finite_values(invalid_value: float) -> None:
    signal = np.array([1.0, invalid_value, 3.0])

    with pytest.raises(ValueError, match="NaN или Inf"):
        frame_signal(signal, frame_length=2, hop_length=1)


def test_frame_signal_rejects_invalid_pad_end() -> None:
    with pytest.raises(ValueError, match="bool"):
        frame_signal(
            np.arange(8, dtype=np.float64),
            frame_length=4,
            hop_length=2,
            pad_end=1,  # type: ignore[arg-type]
        )
