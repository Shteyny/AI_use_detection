"""Deterministic Russian reports grounded exclusively in measured results."""

from datetime import datetime, timezone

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
    if not usable:
        conclusion = "Недостаточно пригодного аудио для заключения. Причины указаны по интервалам."
    elif flagged:
        conclusion = (
            f"Модель отметила признаки синтеза в {len(flagged)} из {len(usable)} "
            "пригодных интервалов. Рекомендуется прослушать отмеченные фрагменты."
        )
    else:
        conclusion = (
            "На проанализированных интервалах модель не выявила признаков синтеза. "
            "Это не подтверждает подлинность записи."
        )
    return {
        "version": 1,
        "kind": "audio",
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


def video_report(
    events: list[dict], frames: int, fps: float, model_name: str, elapsed_ms: float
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
    return {
        "version": 1,
        "kind": "video",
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
            if flagged
            else "Модель не отметила подделку на пригодных кадрах."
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
