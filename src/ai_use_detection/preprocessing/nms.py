"""Custom implementation of Non-Maximum Suppression (NMS)."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def non_max_suppression(
    boxes: NDArray[np.floating] | Sequence[Sequence[float]],
    scores: NDArray[np.floating] | Sequence[float],
    iou_threshold: float = 0.5,
    max_detections: int | None = None,
) -> NDArray[np.int64]:
    """Filter overlapping bounding boxes using IoU.

    Bounding boxes use the format [x1, y1, x2, y2].

    Args:
        boxes: Array of bounding boxes with shape (N, 4).
        scores: Confidence scores with shape (N,).
        iou_threshold: Maximum permitted IoU for keeping both boxes.
        max_detections: Optional maximum number of returned indices.

    Returns:
        Indices of retained boxes, sorted by descending confidence.

    Raises:
        ValueError: If input shapes, values or parameters are invalid.
    """
    boxes_array = np.asarray(boxes, dtype=np.float64)
    scores_array = np.asarray(scores, dtype=np.float64)

    if boxes_array.ndim != 2 or boxes_array.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4)")

    if scores_array.ndim != 1:
        raise ValueError("scores must be a one-dimensional array")

    if len(boxes_array) != len(scores_array):
        raise ValueError("boxes and scores must have equal lengths")

    if not np.all(np.isfinite(boxes_array)):
        raise ValueError("boxes must contain only finite values")

    if not np.all(np.isfinite(scores_array)):
        raise ValueError("scores must contain only finite values")

    if np.any(boxes_array[:, 2] < boxes_array[:, 0]):
        raise ValueError("box x2 must be greater than or equal to x1")

    if np.any(boxes_array[:, 3] < boxes_array[:, 1]):
        raise ValueError("box y2 must be greater than or equal to y1")

    if not np.isfinite(iou_threshold) or not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be in the range [0, 1]")

    if max_detections is not None:
        if (
            isinstance(max_detections, bool)
            or not isinstance(max_detections, int)
            or max_detections < 0
        ):
            raise ValueError("max_detections must be a non-negative integer")

    if len(boxes_array) == 0 or max_detections == 0:
        return np.empty(0, dtype=np.int64)

    x1 = boxes_array[:, 0]
    y1 = boxes_array[:, 1]
    x2 = boxes_array[:, 2]
    y2 = boxes_array[:, 3]

    areas = (x2 - x1) * (y2 - y1)

    # Stable sorting preserves the original order for equal scores.
    order = np.argsort(-scores_array, kind="stable")

    selected: list[int] = []

    while order.size > 0:
        current = int(order[0])
        selected.append(current)

        if max_detections is not None and len(selected) >= max_detections:
            break

        remaining = order[1:]

        if remaining.size == 0:
            break

        intersection_x1 = np.maximum(x1[current], x1[remaining])
        intersection_y1 = np.maximum(y1[current], y1[remaining])
        intersection_x2 = np.minimum(x2[current], x2[remaining])
        intersection_y2 = np.minimum(y2[current], y2[remaining])

        intersection_width = np.maximum(0.0, intersection_x2 - intersection_x1)
        intersection_height = np.maximum(0.0, intersection_y2 - intersection_y1)

        intersection = intersection_width * intersection_height

        union = areas[current] + areas[remaining] - intersection

        iou = np.divide(
            intersection,
            union,
            out=np.zeros_like(intersection),
            where=union > 0,
        )

        # Suppress boxes whose IoU is strictly greater than the threshold.
        order = remaining[iou <= iou_threshold]

    return np.asarray(selected, dtype=np.int64)
