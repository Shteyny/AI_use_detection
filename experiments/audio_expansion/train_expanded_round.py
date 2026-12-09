"""Train an experimental head from a fixed snapshot of completed downloads.

No test examples are read for fitting, threshold search or model selection.
Additional LibriSpeech data is LIVE only; per-source validation remains explicit.
"""

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(os.environ.get('AI_USE_PROJECT_ROOT', Path(__file__).resolve().parents[2]))
BASE = Path(os.environ.get('AI_USE_TRAINING_OUTPUT', ROOT / 'reports/audio-research'))
sys.path.insert(0, str(ROOT / "src"))
from ai_use_detection.models.transfer import SpeechEncoder


def metrics(truth, pred):
    tp = int(np.sum((truth == 1) & pred))
    tn = int(np.sum((truth == 0) & ~pred))
    fp = int(np.sum((truth == 0) & pred))
    fn = int(np.sum((truth == 1) & ~pred))
    return {
        "samples": len(truth),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "recall": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="expanded_001")
    args = parser.parse_args()
    if Path(args.run).name != args.run or not args.run.replace("_", "").isalnum():
        parser.error("Run name must be a simple name, not a path")
    out = BASE / args.run
    out.mkdir(exist_ok=False)
    data_root = Path("E:/AIUseData/librispeech-reference")
    downloaded = json.loads((data_root / "manifest.json").read_text(encoding="utf8"))
    new_rows = [r for r in downloaded if r["split"] in ("train", "validation")]
    old_rows = json.loads((BASE / "splits.json").read_text())
    old_mask = np.array([r["split"] in ("train", "validation") for r in old_rows])
    with np.load(BASE / "features.npz", allow_pickle=False) as archive:
        expected = json.loads((BASE / "audio-wavlm-modern.json").read_text())[
            "manifest_digest"
        ]
        if str(archive["digest"]) != expected:
            raise ValueError("Old feature cache provenance mismatch")
        old_features = archive["features"][old_mask]
    old_rows = [r for r in old_rows if r["split"] in ("train", "validation")]
    if not new_rows or {r["split"] for r in new_rows} != {"train", "validation"}:
        raise ValueError(
            "Need completed new train and validation speakers before training"
        )
    assignments = {}
    for row in new_rows:
        if row["group"] in assignments and assignments[row["group"]] != row["split"]:
            raise ValueError("New speaker crosses split boundaries")
        assignments[row["group"]] = row["split"]
    # Capture exactly this completed manifest; later downloads belong to next round.
    (out / "input_snapshot.json").write_text(
        json.dumps({"old_rows": old_rows, "new_rows": new_rows}, indent=2),
        encoding="utf8",
    )
    encoder = SpeechEncoder(r"E:\AIUseRuntime\models\wavlm-base-plus", "cuda")
    parts = []
    seen = set()
    for start in range(0, len(new_rows), 8):
        samples = []
        for row in new_rows[start : start + 8]:
            with np.load(row["path"], allow_pickle=False) as data:
                if int(data["sample_rate"]) != 16000:
                    raise ValueError("Unexpected sample rate")
                audio = data["audio"]
                if (
                    audio.ndim != 1
                    or len(audio) < 32000
                    or not np.isfinite(audio).all()
                ):
                    raise ValueError("Invalid completed recording")
                offset = (len(audio) - 32000) // 2
                audio = audio[offset : offset + 32000].astype(np.float32)
            fingerprint = hashlib.sha256(audio.tobytes()).hexdigest()
            if fingerprint in seen:
                raise ValueError("Duplicate cropped audio in new data")
            seen.add(fingerprint)
            row["crop_sha256"] = fingerprint
            samples.append(audio)
        parts.append(encoder.encode(samples))
        if start % 80 == 0:
            print("GPU features", start, "/", len(new_rows), flush=True)
    X = np.concatenate([old_features, np.concatenate(parts)])
    rows = old_rows + new_rows
    y = np.array([r["label"] for r in rows])
    train = np.array([r["split"] == "train" for r in rows])
    val = ~train
    domain = np.array(
        [
            "librispeech"
            if r["group"].startswith("librispeech:")
            else "modern"
            if r["group"].startswith("mlaad:")
            else "asvspoof"
            for r in rows
        ]
    )
    cells = Counter(zip(domain[train], y[train]))
    domains_per_class = Counter(label for _, label in cells)
    weights = np.array(
        [
            1 / (domains_per_class[label] * cells[(d, label)])
            for d, label in zip(domain[train], y[train])
        ]
    )
    weights *= len(weights) / weights.sum()
    audit = {
        "new_clips": len(new_rows),
        "new_speakers": len(assignments),
        "train": int(train.sum()),
        "validation": int(val.sum()),
        "new_by_split": dict(Counter(r["split"] for r in new_rows)),
        "snapshot_is_complete_download": (data_root / "provenance.json").exists(),
        "limitations": "Experimental source mixture; new corpus contains LIVE only. No test evaluated. Cross-corpus speaker identity/pretraining overlap not established.",
    }
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit), flush=True)
    blocks = X.shape[1] // 1536
    representations = {
        "all": np.arange(X.shape[1]),
        "early": np.arange(1536),
        "layer6_mean": np.arange(3072, 3840),
        "all_mean": np.concatenate(
            [np.arange(b * 1536, b * 1536 + 768) for b in range(blocks)]
        ),
        "early_std": np.arange(768, 1536),
    }
    records = []
    best = None
    with threadpool_limits(limits=4):
        for name, columns in representations.items():
            scaler = StandardScaler().fit(X[train][:, columns], sample_weight=weights)
            fitX = scaler.transform(X[train][:, columns])
            valX = scaler.transform(X[val][:, columns])
            for strength in [1e-6, 1e-5, 1e-4, 1e-3, 0.01]:
                model = LogisticRegression(C=strength, max_iter=1500, random_state=42)
                model.fit(fitX, y[train], sample_weight=weights)
                scores = model.predict_proba(valX)[:, 1]
                selected = None
                for threshold in np.unique(
                    np.r_[0.5, np.quantile(scores, np.linspace(0, 1, 301))]
                ):
                    pred = scores >= threshold
                    parts = {
                        d: metrics(y[val][domain[val] == d], pred[domain[val] == d])
                        for d in sorted(set(domain[val]))
                    }
                    values = [
                        v
                        for m in parts.values()
                        for k, v in m.items()
                        if k in ("recall", "specificity", "f1") and v is not None
                    ]
                    key = (min(values), float(np.mean(values)))
                    if selected is None or key > selected[0]:
                        selected = (key, float(threshold), parts)
                key, threshold, parts = selected
                record = {
                    "name": name,
                    "C": strength,
                    "threshold": threshold,
                    "objective": key[0],
                    "validation": parts,
                }
                records.append(record)
                print(json.dumps(record), flush=True)
                if best is None or key > best:
                    best = key
                    np.savez_compressed(
                        out / "selected_head.npz",
                        columns=columns,
                        mean=scaler.mean_,
                        scale=scaler.scale_,
                        coef=model.coef_[0],
                        intercept=model.intercept_[0],
                        threshold=np.array(threshold),
                        feature_dim=np.array(X.shape[1]),
                    )
                    (out / "best_validation.json").write_text(
                        json.dumps(record, indent=2)
                    )
    (out / "validation_search.json").write_text(json.dumps(records, indent=2))
    (out / "snapshot_with_hashes.json").write_text(
        json.dumps(rows, indent=2), encoding="utf8"
    )
    print(
        "Training round finished. No test evaluated; working application unchanged.",
        flush=True,
    )


if __name__ == "__main__":
    main()
