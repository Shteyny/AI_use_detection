"""Binary metrics with explicit undefined values and review records."""

import numpy as np


def binary_metrics(truth: list[int], scores: list[float], threshold: float = 0.5) -> dict:
    actual, probabilities = np.asarray(truth), np.asarray(scores, dtype=float)
    if actual.ndim != 1 or probabilities.shape != actual.shape or not len(actual):
        raise ValueError("truth and scores must be equally sized nonempty vectors")
    if not np.isin(actual, [0, 1]).all():
        raise ValueError("truth must contain binary labels")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("scores must be finite probabilities")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    predicted = probabilities >= threshold
    tp = int(np.sum((actual == 1) & predicted))
    tn = int(np.sum((actual == 0) & ~predicted))
    fp = int(np.sum((actual == 0) & predicted))
    fn = int(np.sum((actual == 1) & ~predicted))

    def divide(a: int, b: int) -> float | None:
        return a / b if b else None

    recall = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    f1 = divide(2 * tp, 2 * tp + fp + fn)
    return {
        "samples": len(actual),
        "threshold": threshold,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "recall": recall,
        "specificity": specificity,
        "precision": divide(tp, tp + fp),
        "f1": f1,
        "accuracy": (tp + tn) / len(actual),
        "targets_met": all(
            value is not None and value >= target
            for value, target in ((recall, 0.90), (specificity, 0.80), (f1, 0.85))
        ),
    }
