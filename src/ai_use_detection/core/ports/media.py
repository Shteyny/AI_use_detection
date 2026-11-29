"""Interfaces for media input adapters."""

from typing import Protocol

import numpy as np


class VideoSource(Protocol):
    """Produces video frames as NumPy arrays."""

    def read_frame(self) -> np.ndarray | None:
        """Return the next frame, or None when the stream has ended."""

    def close(self) -> None:
        """Release the underlying video resource."""


class AudioSource(Protocol):
    """Produces chunks of mono audio samples."""

    def read_chunk(self) -> np.ndarray | None:
        """Return the next audio chunk, or None when the stream has ended."""

    def close(self) -> None:
        """Release the underlying audio resource."""
