"""Evaluate calibrated video decisions against the baseline using common face samples."""

import json
from collections import Counter

import numpy as np
import torch

from ai_use_detection.application.reporting import track_verdict
from ai_use_detection.models.transfer import TransferClassifier
from scripts.full_data import target
from scripts.train_full import OUT, read, scores_for


@torch.inference_mode()
def evaluate(model, rows):
    config = json.loads((OUT / "video.json").read_text())
    baseline = TransferClassifier("checkpoints/video-uadfv.json", "video", "cpu")
    scores = scores_for(model, rows)
    for row in scores:
        clips = read(target(row))
        events = []
        if len(clips) >= 3:
            features = baseline.encoder.encode(list(clips))
            for vector, score in zip(features, baseline.probabilities(features)):
                events.append(
                    dict(
                        track_id=1,
                        window_score=float(score),
                        fallback_head=baseline._select_head(vector) is baseline.fallback,
                    )
                )
        row["baseline"] = track_verdict(events)
        row["candidate"] = "UNKNOWN"
        if row["logit"] is not None:
            prob = float(
                1 / (1 + np.exp(-np.clip(config["scale"] * row["logit"] + config["bias"], -50, 50)))
            )
            row["score"] = prob
            row["candidate"] = "DEEPFAKE" if prob >= 0.6 else "LIVE" if prob <= 0.4 else "UNKNOWN"
    summary = {}
    for subset, selected in [("all", scores), ("fresh", [r for r in scores if not r["prior"]])]:
        summary[subset] = {}
        for name in ["baseline", "candidate"]:
            summary[subset][name] = {}
            for label in ["real", "fake"]:
                outcomes = Counter(r[name] for r in selected if r["label"] == int(label == "fake"))
                summary[subset][name][label] = dict(outcomes)
    (OUT / "predictions.json").write_text(json.dumps(scores, indent=2))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Completed", summary, flush=True)
