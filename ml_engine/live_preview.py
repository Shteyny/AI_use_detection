"""Incremental Grad-CAM preview for a single screen-sharing session."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from ai_use_detection.application.pipeline import VideoPipeline
from ai_use_detection.video.yunet import YuNetFaceDetector
from ml_engine import CONFIG, ROOT, model
from ml_engine.visuals import processing_frame


class LivePreview:
    def __init__(self):
        self.classifier = model("video")
        detector = YuNetFaceDetector(ROOT / CONFIG["face_detector"])
        # The encoder consumes four images. Live samples arrive at the preview rate.
        self.pipeline = VideoPipeline(detector, window_size=4, inference_stride=4)
        self.track = None
        self.mask = None

    def render(self, data):
        with Image.open(BytesIO(data)) as header:
            if header.format != "JPEG" or max(header.size) > 720:
                raise ValueError("Invalid preview frame")
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid JPEG")
        faces = self.pipeline.process(frame)
        tracked = next((face for face in faces if face.track_id == self.track), None)
        if tracked is None:
            self.track = self.mask = None
        for face in [tracked] if tracked else faces:
            window = self.pipeline.explanation_window(face.track_id)
            if window is not None:
                self.mask = self.classifier.explain(window)["heatmap"]
                self.track = face.track_id
                tracked = face
                break
        return dict(
            image=processing_frame(frame, tracked.bbox if tracked else None, self.mask),
            mapped=tracked is not None,
        )
