"""Symmetric and periodic Hann windows, independent of FFT libraries."""

import numpy as np


def hann_window(length: int, periodic: bool = True) -> np.ndarray:
    """Return a periodic FFT window or a symmetric filter-design window."""
    if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
        raise ValueError("length must be a positive integer")
    if not isinstance(periodic, bool):
        raise ValueError("periodic must be bool")
    if length == 1:
        return np.ones(1, dtype=np.float64)
    denominator = length if periodic else length - 1
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(length) / denominator)
