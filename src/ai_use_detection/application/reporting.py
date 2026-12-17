"""Deterministic Russian reports grounded exclusively in measured results."""

from datetime import datetime, timezone
from statistics import median

from ai_use_detection.core.domain.labels import DetectionLabel

LABELS_RU = {
    "LIVE": "Признаки подделки не выявлены моделью",
    "TTS": "Признаки синтетической или преобразованной речи",
    "DEEPFAKE": "Признаки изменения лица",
    "UNKNOWN": "Недостаточно данных для вывода",
    "AI_ASSISTED": "Требует отдельной проверки; поведенческий детектор не реализован",
}
LIMITATIONS = [
    "Оценка модели не является доказательством подделки или гарантией подлинности.",
    "Конкретный сервис генерации не устанавливается.",
    "Проверка современных конференций и русской речи ограничена имеющимися данными.",
]


def audio_report(windows: list[dict], model_name: str, duration: float, elapsed_ms: float) -> dict:
    usable = [w for w in windows if w["label"] != "UNKNOWN"]
    flagged = [w for w in usable if w["label"] == "TTS"]
    analyzed = sum(w["end_s"] - w["start_s"] for w in usable)
    label = "UNKNOWN"
    if not usable:
        conclusion = "Недостаточно пригодного аудио для заключения. Причины указаны по интервалам."
    elif flagged and len(flagged) * 2 <= len(usable):
        conclusion = (
            f"Модель отметила признаки синтеза в {len(flagged)} из {len(usable)} "
            "пригодных интервалов. Оценки расходятся, проверьте отмеченные фрагменты."
        )
    elif flagged:
        label = "TTS"
        conclusion = (
            f"Модель отметила признаки синтеза в {len(flagged)} из {len(usable)} "
            "пригодных интервалов. Рекомендуется прослушать отмеченные фрагменты."
        )
    else:
        label = "LIVE"
        conclusion = (
            "На проанализированных интервалах модель не выявила признаков синтеза. "
            "Это не подтверждает подлинность записи."
        )
    return {
        "version": 1,
        "kind": "audio",
        "label": label,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "duration_s": duration,
        "analyzed_s": analyzed,
        "coverage": min(1.0, analyzed / duration) if duration else 0.0,
        "processing_ms": elapsed_ms,
        "review_required": bool(flagged),
        "conclusion_ru": conclusion,
        "windows": windows,
        "limitations_ru": LIMITATIONS,
        "method_ru": "Классификация измеренных аудиопризнаков обученной моделью. "
        "Словесные объяснения не добавляют невычисленные признаки.",
    }


def classify_face_windows(scores, fallback=False):
    """Use one score per inference, keeping borderline or short tracks undecided."""
    if len(scores) < 3:
        return "UNKNOWN"
    typical = median(scores)
    if typical >= (0.95 if fallback else 0.6):
        return "DEEPFAKE"
    if typical <= 0.4:
        return "LIVE"
    return "UNKNOWN"


def legacy_verdict(events, flagged, usable):
    # A cached frame label is not a new inference. Require strong raw scores
    # from two disjoint windows within one continuous run on the same face.
    first_end = {}
    last_seen = {}
    confirmed = False
    for event in sorted(events, key=lambda e: e["frame"]):
        track, frame = event["track_id"], event["frame"]
        if last_seen.get(track) != frame - 1 or event["label"] != "DEEPFAKE":
            first_end.pop(track, None)
        last_seen[track] = frame
        score = event.get("window_score")
        if score is None:
            continue
        if score < 0.95 or event["label"] != "DEEPFAKE":
            first_end.pop(track, None)
        elif event["window_start"] > first_end.setdefault(track, frame):
            confirmed = True
            break
    return "DEEPFAKE" if confirmed else "UNKNOWN" if flagged or not usable else "LIVE"


def track_verdict(events):
    tracks = {}
    for event in events:
        if event.get("window_score") is not None:
            tracks.setdefault(event["track_id"], []).append(event)
    labels = set()
    for windows in tracks.values():
        fallback = sum(w.get("fallback_head", False) for w in windows) * 2 >= len(windows)
        labels.add(classify_face_windows([w["window_score"] for w in windows], fallback))
    if "DEEPFAKE" in labels:
        return "DEEPFAKE"
    if labels == {"LIVE"}:
        return "LIVE"
    return "UNKNOWN"


def video_report(
    events: list[dict],
    frames: int,
    fps: float,
    model_name: str,
    elapsed_ms: float,
    *,
    aggregation: str = "legacy",
) -> dict:
    usable = [e for e in events if e["label"] != "UNKNOWN"]
    flagged = [e for e in usable if e["label"] == "DEEPFAKE"]
    detected_frames = len({e["frame"] for e in events})
    analyzed_frames = len({e["frame"] for e in usable})
    intervals = []
    for event in sorted(events, key=lambda e: (e["track_id"], e["frame"])):
        if event["label"] != "DEEPFAKE":
            continue
        previous = intervals[-1] if intervals else None
        if (
            previous
            and previous["track_id"] == event["track_id"]
            and event["frame"] == previous["last_frame"] + 1
        ):
            previous["last_frame"] = event["frame"]
            previous["end_s"] = (event["frame"] + 1) / fps
        else:
            intervals.append(
                {
                    "track_id": event["track_id"],
                    "start_s": event["frame"] / fps,
                    "end_s": (event["frame"] + 1) / fps,
                    "last_frame": event["frame"],
                }
            )
    if aggregation == "track_median":
        label = track_verdict(events)
    else:
        label = legacy_verdict(events, flagged, usable)
    return {
        "version": 1,
        "kind": "video",
        "aggregation": aggregation,
        "label": label,
        "model": model_name,
        "frames_processed": frames,
        "fps": fps,
        "frames_with_face": detected_frames,
        "frames_with_prediction": analyzed_frames,
        "coverage": analyzed_frames / frames if frames else 0.0,
        "processing_ms": elapsed_ms,
        "review_required": bool(flagged),
        "conclusion_ru": (
            "В отдельных интервалах модель отметила признаки изменения лица. "
            "Проверьте соответствующие фрагменты."
            if label == "DEEPFAKE"
            else "Устойчивых признаков подмены лица нет. Проверьте отмеченные фрагменты."
            if label == "LIVE" and flagged
            else "Есть срабатывания по лицу, но их недостаточно для вывода о подделке записи."
            if flagged
            else "Модель не отметила подделку на пригодных кадрах."
            if label == "LIVE"
            else "Слишком мало окон с лицом или оценки близки к границе решения."
            if usable
            else "Недостаточно кадров с пригодным лицом для вывода."
        ),
        "intervals": sorted(intervals, key=lambda i: i["start_s"]),
        "events": events,
        "limitations_ru": LIMITATIONS
        + [
            "ID трекера не устанавливает личность человека.",
            "Доля кадров не является долей независимых проверок: соседние кадры связаны.",
            "Аудио не привязано к отдельным лицам.",
        ],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def result_window(result, quality, start: float, end: float) -> dict:
    return {
        "start_s": start,
        "end_s": end,
        "label": result.label.value,
        "label_ru": LABELS_RU[result.label.value],
        "score": result.confidence,
        "p_tts": result.probabilities.get(DetectionLabel.TTS),
        "quality": quality.to_dict(),
        "reason_ru": result.explanation,
    }
