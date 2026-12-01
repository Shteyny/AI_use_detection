"""Shared offline audio analysis with quality gates and measured coverage."""

from time import perf_counter

from ai_use_detection.application.quality import assess_audio
from ai_use_detection.application.reporting import audio_report, result_window
from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel


def analyze_audio(samples, rate, classifier, model_name):
    started = perf_counter()
    results, windows = [], []
    for start in range(0, len(samples) - 32000 + 1, 32000):
        chunk = samples[start : start + 32000]
        quality = assess_audio(chunk, rate)
        if classifier is None:
            result = DetectionResult(DetectionLabel.UNKNOWN, 0, explanation="Модель не загружена")
        elif not quality.usable:
            result = DetectionResult(
                DetectionLabel.UNKNOWN, 0, explanation="; ".join(quality.reasons)
            )
        else:
            result = classifier.predict(chunk, rate)
        results.append(result)
        windows.append(result_window(result, quality, start / rate, (start + 32000) / rate))
    elapsed = (perf_counter() - started) * 1000
    report = audio_report(windows, model_name, len(samples) / rate, elapsed)
    return results, report
