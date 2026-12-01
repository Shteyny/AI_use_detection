"""Conservative fusion only for synchronized observations of the same subject."""

import numpy as np

from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel


def fuse_results(results: list[DetectionResult]) -> DetectionResult:
    """Equal-weight probability pooling; missing modalities are excluded.

    Caller must establish speaker/face association. Conference audio must never
    be attributed to every visible face. AI_ASSISTED is not inferred here.
    """
    usable = [r for r in results if r.label != DetectionLabel.UNKNOWN]
    if not usable:
        return DetectionResult(DetectionLabel.UNKNOWN, 0.0, explanation="No model evidence")
    scores = {label: 0.0 for label in DetectionLabel if label != DetectionLabel.UNKNOWN}
    for result in usable:
        probabilities = dict(result.probabilities)
        if not probabilities:
            raise ValueError("fusion requires full probabilities")
        total = sum(probabilities.values())
        if not np.isclose(total, 1.0):
            raise ValueError("probabilities must sum to 1")
        for label, probability in probabilities.items():
            if label == DetectionLabel.UNKNOWN or label == DetectionLabel.AI_ASSISTED:
                raise ValueError("unsupported fusion evidence")
            scores[label] += probability / len(usable)
    label = max(scores, key=scores.get)
    return DetectionResult(label, scores[label], scores, "Pooled evidence for human review")
