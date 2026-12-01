"""OpenCV YuNet adapter; model artifact is obtained separately from OpenCV Zoo."""

from pathlib import Path

import cv2
import numpy as np

from ai_use_detection.video.faces import prepare_face, validate_frame


class YuNetFaceDetector:
    def __init__(self, path: str | Path, confidence: float = 0.85):
        if not Path(path).is_file() or not 0 < confidence <= 1:
            raise ValueError("Отсутствует модель YuNet или неверен порог")
        self.detector = cv2.FaceDetectorYN.create(str(path), "", (320, 320), confidence, 0.3, 5000)

    def detect_boxes(self, frame: np.ndarray) -> np.ndarray:
        validate_frame(frame)
        scale = min(1.0, 640 / max(frame.shape[:2]))
        image = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        self.detector.setInputSize((image.shape[1], image.shape[0]))
        _, faces = self.detector.detect(image)
        if faces is None:
            return np.empty((0, 4), dtype=np.float64)
        boxes = faces[:, :4].astype(np.float64)
        boxes[:, 2:] += boxes[:, :2]
        return boxes / scale

    def detect(self, frame: np.ndarray) -> list[np.ndarray]:
        return [prepare_face(frame, tuple(box)) for box in self.detect_boxes(frame)]
