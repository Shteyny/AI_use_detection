"""Bundled Haar baseline; no downloaded model or claimed deepfake capability."""

import cv2
import numpy as np


def validate_frame(frame: np.ndarray) -> None:
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or not frame.size:
        raise ValueError("expected a nonempty uint8 BGR frame (H, W, 3)")


def face_bounds(frame: np.ndarray, bbox: tuple, margin: float):
    box = np.asarray(bbox, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all() or not 0 <= margin <= 1:
        raise ValueError("invalid bbox or margin")
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must have positive area")
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    left, top = max(0, int(np.floor(x1 - dx))), max(0, int(np.floor(y1 - dy)))
    right = min(frame.shape[1], int(np.ceil(x2 + dx)))
    bottom = min(frame.shape[0], int(np.ceil(y2 + dy)))
    if right <= left or bottom <= top:
        raise ValueError("bbox lies outside the frame")
    return left, top, right, bottom


def prepare_face(frame: np.ndarray, bbox: tuple, size: int = 96, margin: float = 0.1):
    """Clip a padded box, resize, convert BGR to RGB and scale to [0,1]."""
    validate_frame(frame)
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("size must be a positive integer")
    left, top, right, bottom = face_bounds(frame, bbox, margin)
    crop = cv2.resize(frame[top:bottom, left:right], (size, size))
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


class HaarFaceDetector:
    def __init__(self, min_size: int = 40) -> None:
        if not isinstance(min_size, int) or min_size <= 0:
            raise ValueError("min_size must be positive")
        self.min_size = min_size
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if self._cascade.empty():
            raise OSError("OpenCV face cascade is unavailable")

    def detect_boxes(self, frame: np.ndarray) -> np.ndarray:
        validate_frame(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(self.min_size, self.min_size)
        )
        return np.asarray([(x, y, x + w, y + h) for x, y, w, h in boxes], dtype=np.float64).reshape(
            -1, 4
        )

    def detect(self, frame: np.ndarray) -> list[np.ndarray]:
        return [prepare_face(frame, tuple(box)) for box in self.detect_boxes(frame)]
