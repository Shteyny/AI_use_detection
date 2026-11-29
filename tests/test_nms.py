import numpy as np
import pytest

from ai_use_detection.preprocessing.nms import non_max_suppression


def test_empty_input():
    result = non_max_suppression(
        np.empty((0, 4)),
        np.empty(0),
    )

    assert result.dtype == np.int64
    assert len(result) == 0


def test_single_box():
    boxes = [[0, 0, 100, 100]]
    scores = [0.95]

    result = non_max_suppression(boxes, scores)

    np.testing.assert_array_equal(result, [0])


def test_suppresses_overlapping_boxes():
    boxes = [
        [0, 0, 100, 100],
        [10, 10, 110, 110],
    ]
    scores = [0.95, 0.80]

    result = non_max_suppression(
        boxes,
        scores,
        iou_threshold=0.5,
    )

    np.testing.assert_array_equal(result, [0])


def test_keeps_non_overlapping_boxes():
    boxes = [
        [0, 0, 100, 100],
        [200, 200, 300, 300],
    ]
    scores = [0.95, 0.80]

    result = non_max_suppression(boxes, scores)

    np.testing.assert_array_equal(result, [0, 1])


def test_result_sorted_by_confidence():
    boxes = [
        [0, 0, 50, 50],
        [100, 100, 150, 150],
        [200, 200, 250, 250],
    ]
    scores = [0.4, 0.9, 0.7]

    result = non_max_suppression(boxes, scores)

    np.testing.assert_array_equal(result, [1, 2, 0])


def test_max_detections():
    boxes = [
        [0, 0, 50, 50],
        [100, 100, 150, 150],
        [200, 200, 250, 250],
    ]
    scores = [0.4, 0.9, 0.7]

    result = non_max_suppression(
        boxes,
        scores,
        max_detections=2,
    )

    np.testing.assert_array_equal(result, [1, 2])


def test_equal_scores_preserve_original_order():
    boxes = [
        [0, 0, 100, 100],
        [10, 10, 110, 110],
    ]
    scores = [0.8, 0.8]

    result = non_max_suppression(boxes, scores)

    np.testing.assert_array_equal(result, [0])


def test_threshold_boundary_keeps_box():
    boxes = [
        [0, 0, 100, 100],
        [0, 0, 100, 100],
    ]
    scores = [0.9, 0.8]

    result = non_max_suppression(
        boxes,
        scores,
        iou_threshold=1.0,
    )

    np.testing.assert_array_equal(result, [0, 1])


def test_rejects_invalid_box_shape():
    with pytest.raises(ValueError):
        non_max_suppression([[0, 0, 10]], [0.9])


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        non_max_suppression(
            [[0, 0, 10, 10]],
            [0.9, 0.8],
        )


def test_rejects_invalid_threshold():
    with pytest.raises(ValueError):
        non_max_suppression(
            [[0, 0, 10, 10]],
            [0.9],
            iou_threshold=1.5,
        )


def test_rejects_invalid_coordinates():
    with pytest.raises(ValueError):
        non_max_suppression(
            [[10, 0, 5, 10]],
            [0.9],
        )


def test_rejects_nan_scores():
    with pytest.raises(ValueError):
        non_max_suppression(
            [[0, 0, 10, 10]],
            [float("nan")],
        )


def test_zero_max_detections():
    result = non_max_suppression(
        [[0, 0, 10, 10]],
        [0.9],
        max_detections=0,
    )

    assert len(result) == 0
