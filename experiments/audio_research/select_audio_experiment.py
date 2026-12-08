"""Select once on validation; evaluate selected candidate on fixed regression sets."""

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("AI_USE_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path(os.environ.get("AI_USE_TRAINING_OUTPUT", ROOT / "reports/audio-research"))
sys.path.insert(0, str(ROOT / "src"))
from ai_use_detection.evaluation.metrics import binary_metrics

search = json.loads((OUT / "search/best_validation.json").read_text())
variants = [("search", search)]
for name in ["finetune", "finetune_augmented", "finetune_full"]:
    variants.append(
        (name, json.loads((OUT / name / "best_validation.json").read_text()))
    )
name, record = max(variants, key=lambda p: p[1]["objective"])
selection = {
    "selected": name,
    "validation": record,
    "candidates": dict(variants),
    "criterion": "maximum of worst per-domain validation recall/specificity/F1; test not used for selection",
    "limitations": "Existing test sets have already been exposed in earlier experiments. These are regression results, not a new independent certification.",
}
(OUT / "selection.json").write_text(json.dumps(selection, indent=2))
rows = json.loads((OUT / "splits.json").read_text())
asv = json.loads((ROOT / "data/processed/asvspoof-demo/splits.json").read_text())
threshold = record["threshold"]
if name == "search":
    bundle = joblib.load(OUT / "search/best.joblib")
    model = bundle["model"]
    columns = bundle["columns"]
    with np.load(OUT / "features.npz", allow_pickle=False) as archive:
        features = archive["features"]
    with np.load(
        os.environ.get(
            "AI_USE_ASVSPOOF_CACHE", str(ROOT / "data/features/asvspoof-wavlm.npz")
        ),
        allow_pickle=False,
    ) as archive:
        asv_features = archive["features"]
    # Export the selected linear model without executable pickle data.
    if "pca" not in model.named_steps and hasattr(model.named_steps["head"], "coef_"):
        scale = model.named_steps["scale"]
        head = model.named_steps["head"]
        np.savez_compressed(
            OUT / "search/selected_head.npz",
            columns=columns,
            mean=scale.mean_,
            scale=scale.scale_,
            coef=head.coef_[0],
            intercept=head.intercept_[0],
            threshold=np.array(threshold),
            feature_dim=np.array(features.shape[1]),
        )

        def score(X):
            with np.load(OUT / "search/selected_head.npz", allow_pickle=False) as w:
                z = ((X[:, w["columns"]] - w["mean"]) / w["scale"]) @ w["coef"] + w[
                    "intercept"
                ]
                return 1 / (1 + np.exp(-np.clip(z, -50, 50)))

        check = score(features[:16])
        assert np.allclose(
            check, model.predict_proba(features[:16, columns])[:, 1], atol=1e-6
        )
    else:

        def score(X):
            return model.predict_proba(X[:, columns])[:, 1]

    def evaluate(dataset, X):
        mask = np.array([r["split"] == "test" for r in dataset])
        truth = np.array([r["label"] for r in dataset])[mask]
        scores = score(X[mask])
        return {
            **binary_metrics(truth.tolist(), scores.tolist(), threshold),
            "roc_auc": float(roc_auc_score(truth, scores)),
        }

    results = {
        "modern": evaluate(rows, features),
        "asvspoof": evaluate(asv, asv_features),
    }
else:
    # The training module defines the exact architecture; safe state_dict only.
    import finetune_audio as training

    model = training.FineTunedAudio().cuda().eval()
    state = torch.load(
        OUT / name / "best_weights.pt", map_location="cpu", weights_only=True
    )
    incompatible = model.load_state_dict(state, strict=False)
    assert not incompatible.unexpected_keys
    processor = training.processor

    def evaluate(dataset):
        test = [r for r in dataset if r["split"] == "test"]
        scores = []
        for start in range(0, len(test), 8):
            audio = []
            for row in test[start : start + 8]:
                with np.load(row["path"], allow_pickle=False) as data:
                    audio.append(data["audio"])
            batch = processor(
                audio, sampling_rate=16000, padding=True, return_tensors="pt"
            )["input_values"].cuda()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                scores.extend(torch.sigmoid(model(batch).float()).cpu().tolist())
        truth = [r["label"] for r in test]
        return {
            **binary_metrics(truth, scores, threshold),
            "roc_auc": float(roc_auc_score(truth, scores)),
        }

    results = {"modern": evaluate(rows), "asvspoof": evaluate(asv)}
for metrics in results.values():
    metrics["all_three_at_least_90"] = all(
        metrics[k] >= 0.9 for k in ["recall", "specificity", "f1"]
    )
final = {"selection": selection, "regression_results": results, "threshold": threshold}
(OUT / "final_experiment.json").write_text(json.dumps(final, indent=2))
print(json.dumps(final, indent=2), flush=True)
