"""Select audio heads and thresholds on validation only; test stays sealed."""

import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "4"
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(os.environ.get("AI_USE_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path(os.environ.get("AI_USE_TRAINING_OUTPUT", ROOT / "reports/audio-research"))
DEST = OUT / "search"
DEST.mkdir(exist_ok=True)
rows = json.loads((OUT / "splits.json").read_text())
with np.load(OUT / "features.npz", allow_pickle=False) as archive:
    assert (
        str(archive["digest"])
        == json.loads((OUT / "audio-wavlm-modern.json").read_text())["manifest_digest"]
    )
    X = archive["features"]
y = np.array([r["label"] for r in rows])
train = np.array([r["split"] == "train" for r in rows])
val = np.array([r["split"] == "validation" for r in rows])
modern = np.array([r["group"].startswith("mlaad:") for r in rows])
best, records = -1.0, []


def metrics(y, pred):
    tp = np.sum((y == 1) & pred)
    tn = np.sum((y == 0) & ~pred)
    fp = np.sum((y == 0) & pred)
    fn = np.sum((y == 1) & ~pred)
    return {
        "recall": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(2 * tp / (2 * tp + fp + fn)),
    }


def validate(scores):
    domains = modern[val]
    truth = y[val]
    thresholds = np.unique(np.r_[0.5, np.quantile(scores, np.linspace(0, 1, 201))])
    result = None
    for threshold in thresholds:
        pred = scores >= threshold
        parts = {
            name: metrics(truth[mask], pred[mask])
            for name, mask in [("asvspoof", ~domains), ("modern", domains)]
        }
        objective = min(v for part in parts.values() for v in part.values())
        average = np.mean([v for part in parts.values() for v in part.values()])
        key = (objective, average)
        if result is None or key > result[0]:
            result = key, float(threshold), parts
    return result


def run(name, model, columns, weights=None):
    global best
    start = time.perf_counter()
    try:
        kwargs = {"head__sample_weight": weights} if weights is not None else {}
        with threadpool_limits(limits=4):
            model.fit(X[train][:, columns], y[train], **kwargs)
            scores = model.predict_proba(X[val][:, columns])[:, 1]
        key, threshold, parts = validate(scores)
        record = {
            "name": name,
            "objective": key[0],
            "threshold": threshold,
            "validation": parts,
            "seconds": time.perf_counter() - start,
        }
        records.append(record)
        if key[0] > best:
            best = key[0]
            joblib.dump(
                {
                    "model": model,
                    "columns": columns,
                    "threshold": threshold,
                    "selection": record,
                },
                DEST / "best.joblib",
            )
            (DEST / "best_validation.json").write_text(json.dumps(record, indent=2))
        (DEST / "validation_search.json").write_text(json.dumps(records, indent=2))
        print(json.dumps(record), flush=True)
    except Exception as error:
        print(name, type(error).__name__, str(error), flush=True)


all_columns = np.arange(X.shape[1])
# WavLM concatenates mean/std at layers 1, 3, 6, 6, 12 (deduplicated).
blocks = X.shape[1] // 1536
representations = {
    "all": all_columns,
    "early": np.arange(1536),
    "middle": np.arange(1536, 3072),
    "last": np.arange((blocks - 1) * 1536, blocks * 1536),
}
for representation, columns in representations.items():
    for strength in [1e-5, 1e-4, 1e-3, 1e-2, 0.1]:
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "head",
                    LogisticRegression(C=strength, max_iter=1500, random_state=42),
                ),
            ]
        )
        run(f"logistic-{representation}-{strength}", model, columns)

for n in [64, 256]:
    for gamma in ["scale", 0.001, 0.01]:
        for strength in [0.1, 1.0, 10.0]:
            model = Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "pca",
                        PCA(n_components=n, random_state=42, svd_solver="randomized"),
                    ),
                    (
                        "head",
                        SVC(
                            C=strength,
                            gamma=gamma,
                            probability=True,
                            random_state=42,
                            cache_size=512,
                        ),
                    ),
                ]
            )
            run(f"rbf-pca{n}-g{gamma}-c{strength}", model, all_columns)

for leaf in [2, 8, 24]:
    model = Pipeline(
        [
            (
                "head",
                ExtraTreesClassifier(
                    n_estimators=400,
                    min_samples_leaf=leaf,
                    max_features=0.1,
                    n_jobs=4,
                    random_state=42,
                    class_weight="balanced",
                ),
            )
        ]
    )
    run(f"extratrees-leaf{leaf}", model, all_columns)

print("Finished validation selection. Test has not been evaluated.", flush=True)
