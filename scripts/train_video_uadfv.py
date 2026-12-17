"""Fit our video head on paired UADFV clips. Run from the project root."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import av
import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from ai_use_detection.application.reporting import classify_face_windows
from ai_use_detection.models.transfer import TransferClassifier, VisionEncoder
from ai_use_detection.video.yunet import YuNetFaceDetector
from scripts.train_video_yunet import faces_for

ROOT = Path("checkpoints")
DIGESTS = {
    "real": "fdf2ce70e4162eabdf953b3f2041eadbf157b8015f40f82a8681d2ed6545074a",
    "fake": "f84d20bd45c320f2cd1561bd838f37bd9ec0f05b8604254714875865f7b0ef88",
}


def extract(data, detector, encoder):
    with av.open(io.BytesIO(data), options={"protocol_whitelist": "file"}) as media:
        stream = media.streams.video[0]
        if stream.frames < 48:
            return []
        starts = np.linspace(0, stream.frames - 16, 5, dtype=int)
        frames = []
        clips = []
        for i, frame in enumerate(media.decode(video=0)):
            if i in starts:
                frames = []
            if i >= starts[0] and len(frames) < 16:
                frames.append(frame.to_ndarray(format="bgr24"))
                if len(frames) == 16:
                    clip = faces_for(frames, detector)
                    if clip is not None:
                        clips.append(clip)
        return encoder.encode(clips) if clips else []


def collect(folder):
    detector = YuNetFaceDetector(ROOT / "face_detection_yunet_2023mar.onnx")
    encoder = VisionEncoder(str(ROOT / "efficientnet_b0.pth"), "cpu")
    rows = []
    for label, (kind, expected) in enumerate(DIGESTS.items()):
        path = folder / f"uadfv-{kind}.zip"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected archive: {path}")
        with ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if name.startswith(kind + "/") and name.endswith(".mp4"):
                    pair = int(Path(name).stem.split("_")[0])
                    features = extract(archive.read(name), detector, encoder)
                    rows.extend((pair, label, vector) for vector in features)
                    print(name, len(features), flush=True)
    pairs, labels, features = zip(*rows)
    return np.array(pairs), np.array(labels), np.stack(features)


def train(pairs, labels, features):
    ids = np.random.default_rng(42).permutation(49)
    train_ids, val_ids, test_ids = np.split(ids, [30, 39])
    train_mask = np.isin(pairs, train_ids)
    scaler = StandardScaler().fit(features[train_mask])
    x = scaler.transform(features)
    best_loss = np.inf
    for strength in [0.0001, 0.001, 0.01, 0.1, 1.0]:
        head = LogisticRegression(C=strength, max_iter=1500, class_weight="balanced")
        head.fit(x[train_mask], labels[train_mask])
        scores = head.predict_proba(x)[:, 1]
        truth, predictions = [], []
        for pair in val_ids:
            for label in (0, 1):
                subset = scores[(pairs == pair) & (labels == label)]
                if len(subset):
                    truth.append(label)
                    predictions.append(np.median(subset))
        loss = log_loss(truth, predictions)
        if loss < best_loss:
            best, best_loss = head, loss
    head_path = ROOT / "video-uadfv.npz"
    np.savez_compressed(
        head_path,
        mean=scaler.mean_,
        scale=scaler.scale_,
        coef=best.coef_[0],
        intercept=best.intercept_[0],
    )
    bundle = dict(
        version=1,
        kind="video",
        aggregation="track_median",
        fallback_head="video-efficientnet.npz",
        min_similarity=0.8,
        encoder_path="efficientnet_b0.pth",
        head_path=head_path.name,
        C=best.C,
        validation_loss=float(best_loss),
        train_ids=train_ids.tolist(),
        validation_ids=val_ids.tolist(),
        test_ids=test_ids.tolist(),
        training_samples=int(train_mask.sum()),
        head_sha256=hashlib.sha256(head_path.read_bytes()).hexdigest(),
    )
    (ROOT / "video-uadfv.json").write_text(json.dumps(bundle, indent=2))
    print(bundle)
    evaluate(pairs, labels, features, test_ids)


def evaluate(pairs, labels, features, test_ids):
    classifier = TransferClassifier(ROOT / "video-uadfv.json", "video", "cpu")
    scores = classifier.probabilities(features)
    fallback = np.array([classifier._select_head(v) is classifier.fallback for v in features])
    expected = ["LIVE", "DEEPFAKE"]
    for label, name in enumerate(expected):
        outcomes = []
        for pair in test_ids:
            mask = (pairs == pair) & (labels == label)
            use_fallback = fallback[mask].sum() * 2 >= mask.sum()
            outcomes.append(classify_face_windows(scores[mask], use_fallback))
        print(name, {k: outcomes.count(k) for k in [*expected, "UNKNOWN"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    arrays = collect(args.folder)
    np.savez_compressed(
        args.folder / "uadfv-features.npz", pairs=arrays[0], labels=arrays[1], features=arrays[2]
    )
    train(*arrays)
