"""Train with the same per-frame YuNet crops and tracking as inference."""

import hashlib
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT = Path(
    os.environ.get("AI_USE_PROJECT_ROOT", Path(__file__).resolve().parents[1])
)
WORK = Path(os.environ.get("AI_USE_VIDEO_RUN", PROJECT / "reports/video_yunet"))
RAW = PROJECT / "data/raw/vidtimit"
WORK.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(PROJECT / "src"))
from ai_use_detection.evaluation.metrics import binary_metrics
from ai_use_detection.models.transfer import VisionEncoder
from ai_use_detection.tracking.iou_tracker import IoUTracker
from ai_use_detection.video.faces import prepare_face
from ai_use_detection.video.yunet import YuNetFaceDetector


def faces_for(frames, detector):
    tracker = IoUTracker(max_age=5)
    identity = None
    faces = []
    for frame in frames:
        boxes = detector.detect_boxes(frame)
        if len(boxes) != 1:
            return None
        tracks = [t for t in tracker.update(boxes) if t.is_detected]
        if len(tracks) != 1:
            return None
        t = tracks[0]
        if identity is not None and t.track_id != identity:
            return None
        identity = t.track_id
        faces.append(prepare_face(frame, t.bbox))
    return np.stack(faces)


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    original = json.loads(
        (PROJECT / "data/processed/deepfaketimit-full/splits.json").read_text()
    )
    paired = {}
    for row in original:
        part = int(Path(row["path"]).stem.split("-")[-2])
        paired.setdefault((row["person"], row["sentence"], part), {})[row["label"]] = (
            row
        )
    detector = YuNetFaceDetector(
        PROJECT / "checkpoints/face_detection_yunet_2023mar.onnx"
    )
    encoder = VisionEncoder(
        os.environ.get(
            "VIDEO_ENCODER_PATH", str(PROJECT / "checkpoints/efficientnet_b0.pth")
        ),
        os.environ.get("VIDEO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"),
    )
    samples = []
    metadata = []
    features = []
    rows = []
    seen = {}
    skipped = 0

    def flush():
        if samples:
            features.append(encoder.encode(samples))
            rows.extend(metadata)
            samples.clear()
            metadata.clear()

    for index, ((person, sentence, part), labels) in enumerate(paired.items()):
        if set(labels) != {0, 1}:
            raise ValueError("Unpaired original metadata")
        with zipfile.ZipFile(RAW / (person + ".zip")) as archive:
            names = sorted(
                (
                    n
                    for n in archive.namelist()
                    if n.startswith(f"{person}/video/{sentence}/")
                    and (not n.endswith("/"))
                )
            )
            capture = cv2.VideoCapture(str(RAW / f"{person}-{sentence}-fake.avi"))
            count = min(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), len(names))
            start = max(0, (count // 3 if part == 0 else 2 * count // 3) - 8)
            capture.set(cv2.CAP_PROP_POS_FRAMES, start)
            real = []
            fake = []
            for frame_index in range(start, start + 16):
                (ok, frame) = capture.read()
                if not ok or frame_index >= len(names):
                    break
                original_frame = cv2.imdecode(
                    np.frombuffer(archive.read(names[frame_index]), np.uint8),
                    cv2.IMREAD_COLOR,
                )
                if original_frame is None:
                    break
                real.append(original_frame)
                fake.append(frame)
            capture.release()
        if len(real) != 16:
            skipped += 1
            continue
        crops = [faces_for(real, detector), faces_for(fake, detector)]
        if any((c is None for c in crops)):
            skipped += 1
            continue
        for label, clip in enumerate(crops):
            digest = hashlib.sha256(clip.tobytes()).hexdigest()
            if digest in seen:
                raise ValueError("Duplicate prepared window")
            seen[digest] = (person, sentence, part, label)
            record = {k: v for (k, v) in labels[label].items() if k != "path"}
            record.update(
                part=part,
                sha256=digest,
                source_id=f"{person}-{sentence}-{part}-{label}",
            )
            samples.append(clip)
            metadata.append(record)
        if len(samples) >= 8:
            flush()
        if index % 25 == 0:
            print(
                "YuNet pairs", index, "/", len(paired), "skipped", skipped, flush=True
            )
    flush()
    X = np.concatenate(features)
    y = np.array([r["label"] for r in rows])
    masks = {
        s: np.array([r["split"] == s for r in rows])
        for s in ["train", "validation", "test"]
    }
    groups = defaultdict(set)
    for r in rows:
        groups[r["group"]].add(r["split"])
    assert all((len(s) == 1 for s in groups.values()))
    assert all((set(y[mask]) == {0, 1} for mask in masks.values()))
    np.savez_compressed(WORK / "features.npz", features=X)
    (WORK / "manifest.json").write_text(json.dumps(rows, indent=2))
    scaler = StandardScaler().fit(X[masks["train"]])
    scaled = scaler.transform(X)
    candidates = []
    best = None
    best_loss = float("inf")
    for strength in [0.0001, 0.001, 0.01, 0.1, 1.0]:
        head = LogisticRegression(C=strength, max_iter=1500, random_state=42)
        head.fit(scaled[masks["train"]], y[masks["train"]])
        scores = head.predict_proba(scaled[masks["validation"]])[:, 1]
        loss = float(log_loss(y[masks["validation"]], scores))
        record = {
            "C": strength,
            "validation_loss": loss,
            "metrics": binary_metrics(y[masks["validation"]].tolist(), scores.tolist()),
        }
        candidates.append(record)
        print("Candidate", record, flush=True)
        if loss < best_loss:
            best_loss = loss
            best = head
    np.savez_compressed(
        WORK / "video-efficientnet.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        coef=best.coef_[0],
        intercept=best.intercept_[0],
    )
    bundle = {
        "version": 1,
        "kind": "video",
        "encoder_path": os.environ.get(
            "VIDEO_ENCODER_PATH", str(PROJECT / "checkpoints/efficientnet_b0.pth")
        ),
        "head_path": "video-efficientnet.npz",
        "training_samples": int(masks["train"].sum()),
        "C": best.C,
        "feature_dim": int(X.shape[1]),
        "manifest_digest": hashlib.sha256(
            json.dumps(rows, sort_keys=True).encode()
        ).hexdigest(),
        "selection": "minimum validation log loss; fixed threshold 0.5",
        "candidates": candidates,
        "preprocessing": "YuNet per frame; prepare_face; IoUTracker; continuous 16-frame windows",
        "skipped_pairs": skipped,
        "counts": dict(Counter((r["split"] for r in rows))),
    }
    (WORK / "video-efficientnet.json").write_text(json.dumps(bundle, indent=2))
    test_scores = best.predict_proba(scaled[masks["test"]])[:, 1]
    truth = y[masks["test"]]
    report = {
        "kind": "video",
        "metrics": binary_metrics(truth.tolist(), test_scores.tolist()),
        "roc_auc": float(roc_auc_score(truth, test_scores)),
        "pr_auc": float(average_precision_score(truth, test_scores)),
        "provenance": bundle,
        "limitations": "Previously seen corpus/split; inference preprocessing corrected after smoke failure. No new independent evaluation claimed.",
    }
    (WORK / "video-efficientnet-test.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
