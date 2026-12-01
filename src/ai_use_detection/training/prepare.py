"""Prepare local labeled source files into model-ready NPZ clips."""

import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from ai_use_detection.audio.io import read_wav
from ai_use_detection.tracking.iou_tracker import IoUTracker
from ai_use_detection.video.capture import OpenCVSource
from ai_use_detection.video.faces import HaarFaceDetector, prepare_face


def prepare_manifest(source_manifest: str | Path, destination: str | Path, kind: str) -> Path:
    """Keep provided group/label on every clip; never infer ground truth from media."""
    if kind not in ("audio", "video"):
        raise ValueError("kind must be audio or video")
    source = Path(source_manifest).resolve()
    records = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("source manifest must be a nonempty list")
    output = Path(destination).resolve()
    if output.exists():
        raise FileExistsError("choose a new output directory to avoid overwriting data")
    for row in records:
        if type(row.get("label")) is not int or row["label"] not in (0, 1):
            raise ValueError("each source needs a binary label")
        if not isinstance(row.get("group"), str) or not row["group"].strip():
            raise ValueError("each source needs a group")
        if not (source.parent / row["path"]).is_file():
            raise FileNotFoundError(row["path"])
    output.mkdir(parents=True)
    rows = []

    def save(row: dict, **arrays) -> None:
        name = f"clip_{len(rows):06d}.npz"
        np.savez_compressed(output / name, **arrays)
        rows.append({"path": name, "label": row["label"], "group": row["group"]})

    for row in records:
        path = source.parent / row["path"]
        if kind == "audio":
            samples, rate = read_wav(path)
            for start in range(0, len(samples) - 32000 + 1, 32000):
                save(
                    row,
                    audio=samples[start : start + 32000].astype(np.float32),
                    sample_rate=np.array(rate),
                )
        else:
            detector, tracker = HaarFaceDetector(), IoUTracker()
            windows = defaultdict(lambda: deque(maxlen=16))
            with OpenCVSource(path) as capture:
                for _, frame in capture.frames():
                    boxes = detector.detect_boxes(frame)
                    # Source-level labels require unambiguous single-subject clips.
                    if len(boxes) != 1:
                        boxes = np.empty((0, 4))
                    tracks = tracker.update(boxes)
                    visible = {t.track_id for t in tracks if t.is_detected}
                    for missing in set(windows) - visible:
                        del windows[missing]
                    for track in tracks:
                        if track.is_detected:
                            window = windows[track.track_id]
                            window.append(prepare_face(frame, track.bbox))
                            if len(window) == 16:
                                save(row, faces=np.asarray(window))
                                window.clear()
    if not rows:
        raise ValueError("no full clips: need >=2 seconds audio or 16 consecutive face detections")
    manifest = output / "manifest.json"
    manifest.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
