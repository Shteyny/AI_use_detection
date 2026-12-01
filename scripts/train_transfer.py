"""Train heads on train only, choose regularization by validation log loss."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from ai_use_detection.evaluation.metrics import binary_metrics
from ai_use_detection.models.transfer import SpeechEncoder, VisionEncoder
from ai_use_detection.training.data import read_manifest, validate_splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--kind", choices=["audio", "video"], required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cache", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = read_manifest(args.manifest)
    validate_splits(rows)
    digest = hashlib.sha256(
        json.dumps([(r["sha256"], r["split"], r["label"]) for r in rows]).encode()
        + str(Path(args.encoder).resolve()).encode()
    ).hexdigest()
    cache = Path(args.cache)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["digest"]) != digest:
                raise ValueError("cached feature provenance differs")
            features = data["features"]
    else:
        encoder = (SpeechEncoder if args.kind == "audio" else VisionEncoder)(args.encoder)
        parts = []
        for start in range(0, len(rows), args.batch_size):
            samples = []
            for row in rows[start : start + args.batch_size]:
                with np.load(row["path"], allow_pickle=False) as data:
                    samples.append(data["audio"] if args.kind == "audio" else data["faces"])
            parts.append(encoder.encode(samples))
            if start % 100 < args.batch_size:
                print("Encoded", start, "/", len(rows), flush=True)
        features = np.concatenate(parts)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, features=features, digest=np.array(digest))
        del encoder
        torch.cuda.empty_cache()
    labels = np.array([r["label"] for r in rows])
    indices = {
        s: np.array([r["split"] == s for r in rows]) for s in ["train", "validation", "test"]
    }
    scaler = StandardScaler().fit(features[indices["train"]])
    scaled = scaler.transform(features)
    candidates = []
    best = None
    best_loss = float("inf")
    for strength in [0.0001, 0.001, 0.01, 0.1, 1.0]:
        head = LogisticRegression(C=strength, max_iter=1000, random_state=42)
        head.fit(scaled[indices["train"]], labels[indices["train"]])
        scores = head.predict_proba(scaled[indices["validation"]])[:, 1]
        loss = log_loss(labels[indices["validation"]], scores)
        candidates.append(
            {
                "C": strength,
                "validation_loss": float(loss),
                "metrics": binary_metrics(labels[indices["validation"]].tolist(), scores.tolist()),
            }
        )
        print("Candidate", strength, "validation", loss, flush=True)
        if loss < best_loss:
            best_loss, best = loss, head
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    weights = destination.with_suffix(".npz")
    np.savez_compressed(
        weights,
        mean=scaler.mean_,
        scale=scaler.scale_,
        coef=best.coef_[0],
        intercept=best.intercept_[0],
    )
    info = {
        "version": 1,
        "kind": args.kind,
        "encoder_path": str(Path(args.encoder).resolve()),
        "head_path": weights.name,
        "training_samples": int(indices["train"].sum()),
        "manifest_digest": digest,
        "C": best.C,
        "selection": "minimum validation log loss",
        "candidates": candidates,
        "training_groups": sorted({r["group"] for r in rows if r["split"] != "test"}),
        "feature_dim": int(features.shape[1]),
    }
    destination.write_text(json.dumps(info, indent=2), encoding="utf-8")
    # Test evaluated only after model selection has finished.
    test_scores = best.predict_proba(scaled[indices["test"]])[:, 1]
    truth = labels[indices["test"]]
    report = {
        "kind": args.kind,
        "metrics": binary_metrics(truth.tolist(), test_scores.tolist()),
        "roc_auc": float(roc_auc_score(truth, test_scores)),
        "pr_auc": float(average_precision_score(truth, test_scores)),
        "provenance": info,
        "predictions": [
            {**row, "score": float(score)}
            for row, score in zip(
                [r for r in rows if r["split"] == "test"], test_scores, strict=True
            )
        ],
    }
    report_path = Path("reports") / (destination.stem + "-test.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
