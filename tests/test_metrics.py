import pytest

from ai_use_detection.evaluation.metrics import binary_metrics


def test_confusion_metrics():
    metrics = binary_metrics([1, 1, 0, 0, 0], [0.9, 0.1, 0.7, 0.2, 0.3])
    assert (metrics["tp"], metrics["fn"], metrics["fp"], metrics["tn"]) == (1, 1, 1, 2)
    assert metrics["recall"] == 0.5
    assert metrics["specificity"] == pytest.approx(2 / 3)
    assert metrics["f1"] == 0.5
    assert not metrics["targets_met"]


def test_undefined_metrics_and_perfect_results():
    assert binary_metrics([0], [0.1])["recall"] is None
    assert not binary_metrics([0], [0.1])["targets_met"]
    assert binary_metrics([0, 1], [0.1, 0.9])["targets_met"]


@pytest.mark.parametrize(
    "truth,scores", [([], []), ([2], [0.1]), ([1], [float("nan")]), ([1], [1.1]), ([1, 0], [0.5])]
)
def test_rejects_invalid_metrics(truth, scores):
    with pytest.raises(ValueError):
        binary_metrics(truth, scores)
