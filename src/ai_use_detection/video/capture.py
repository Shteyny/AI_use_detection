"""OpenCV source with explicit resource ownership."""

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


class OpenCVSource:
    def __init__(self, source: int | str | Path = 0) -> None:
        self._capture = cv2.VideoCapture(str(source) if isinstance(source, Path) else source)
        if not self._capture.isOpened():
            self.close()
            raise OSError(f"Cannot open video source: {source}")

    @property
    def fps(self) -> float:
        value = float(self._capture.get(cv2.CAP_PROP_FPS))
        return value if np.isfinite(value) and value > 0 else 25.0

    def read_frame(self) -> np.ndarray | None:
        ok, frame = self._capture.read()
        return frame if ok else None

    def frames(self, stride: int = 1) -> Iterator[tuple[int, np.ndarray]]:
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
            raise ValueError("stride must be a positive integer")
        index = 0
        while (frame := self.read_frame()) is not None:
            if index % stride == 0:
                yield index, frame
            index += 1

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> "OpenCVSource":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
