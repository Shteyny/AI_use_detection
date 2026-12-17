"""Local moderator console. Models are optional; unknown is an explicit state."""

import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import streamlit as st

from ai_use_detection.application.pipeline import VideoPipeline
from ai_use_detection.application.quality import assess_audio
from ai_use_detection.application.reporting import (
    LABELS_RU,
    audio_report,
    result_window,
    video_report,
)
from ai_use_detection.application.triage import TriageService
from ai_use_detection.audio.io import read_wav
from ai_use_detection.audio.mel_spectrogram import log_mel_spectrogram
from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel
from ai_use_detection.ui.streaming import LiveAudioProcessor, LiveVideoProcessor, draw_observations
from ai_use_detection.video.capture import OpenCVSource
from ai_use_detection.video.faces import HaarFaceDetector

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def demo_config() -> dict:
    path = PROJECT_ROOT / "demo/config.json"
    if os.getenv("AI_USE_DEMO", "1") == "0" or not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def observation_rows(observations: list) -> list[dict]:
    return [
        {
            "Участник": item.track_id,
            "Метка": item.result.label.value,
            "Результат": LABELS_RU[item.result.label.value],
            "Оценка модели": round(item.result.confidence, 3)
            if item.result.probabilities
            else None,
            "Приоритет проверки": item.priority.value,
            "Пояснение": item.result.explanation,
        }
        for item in observations
    ]


def load_classifier(path: str, kind: str):
    if not path.strip():
        return None
    import torch

    from ai_use_detection.models.inference import TorchAudioClassifier, TorchVideoClassifier

    torch.set_num_threads(4)
    cv2.setNumThreads(2)

    if Path(path).suffix.lower() == ".json":
        from ai_use_detection.models.transfer import TransferClassifier

        if kind == "video" and "weights" in json.loads(Path(path).read_text(encoding="utf8")):
            from ai_use_detection.models.temporal import TemporalClassifier

            return TemporalClassifier(path)
        return TransferClassifier(path, kind)
    return TorchVideoClassifier(path) if kind == "video" else TorchAudioClassifier(path)


def make_detector(config: dict):
    if config.get("face_detector"):
        from ai_use_detection.video.yunet import YuNetFaceDetector

        return YuNetFaceDetector(PROJECT_ROOT / config["face_detector"])
    return HaarFaceDetector()


def render_report(report: dict) -> None:
    st.subheader("Подробный анализ")
    st.write(report["conclusion_ru"])
    st.metric("Покрытие пригодными данными", f"{report['coverage']:.0%}")
    if report["kind"] == "audio":
        st.caption(
            "Доля записи, для которой удалось получить решение. "
            "Остаток короче двух секунд не оценивается."
        )
        st.dataframe(
            [
                {
                    "Начало, с": w["start_s"],
                    "Конец, с": w["end_s"],
                    "Результат": w["label_ru"],
                    "P(TTS)": w["p_tts"],
                    "Уровень, дБFS": round(w["quality"]["rms_dbfs"], 1),
                    "Доля речи по VAD": w["quality"]["speech_fraction"],
                    "Причины ограничений": "; ".join(w["quality"]["reasons"]),
                }
                for w in report["windows"]
            ],
            hide_index=True,
        )
        timeline = {w["start_s"]: w["p_tts"] for w in report["windows"] if w["p_tts"] is not None}
        if timeline:
            import pandas as pd

            st.line_chart(pd.DataFrame({"Оценка TTS": timeline}))
    else:
        st.write(
            f"Обработано кадров: {report['frames_processed']}; "
            f"лицо найдено на {report['frames_with_face']} кадрах."
        )
        if report["intervals"]:
            st.dataframe(
                [
                    {
                        "Лицо": i["track_id"],
                        "Начало, с": round(i["start_s"], 2),
                        "Конец, с": round(i["end_s"], 2),
                    }
                    for i in report["intervals"]
                ],
                hide_index=True,
            )
    with st.expander("Как понимать результат и его ограничения"):
        st.write(
            "Модель сравнивает вычисленные признаки с закономерностями обучающих данных. "
            "Числовая оценка пока не является калиброванной вероятностью подделки."
        )
        for limitation in report["limitations_ru"]:
            st.write("• " + limitation)
    st.download_button(
        "Скачать подробный отчёт JSON",
        json.dumps(report, indent=2, ensure_ascii=False),
        "analysis-report.json",
        "application/json",
        on_click="ignore",
    )


def main() -> None:
    st.set_page_config(page_title="AI Use Detection", page_icon="🔎", layout="wide")
    st.title("AI Use Detection")
    st.caption("Помощник модератора видеоконференции · исследовательский прототип")
    st.info(
        "Оценки предназначены для ручной проверки. Поведение не доказывает использование AI. "
        "Автоматическая блокировка участников не выполняется."
    )
    config = demo_config()
    with st.sidebar:
        st.header("Модели")
        video_path = st.text_input(
            "Checkpoint видео (.pt)",
            value=str(PROJECT_ROOT / config["video_checkpoint"])
            if config.get("video_checkpoint")
            else "",
        )
        audio_path = st.text_input(
            "Checkpoint аудио (.pt)",
            value=str(PROJECT_ROOT / config["audio_checkpoint"])
            if config.get("audio_checkpoint")
            else "",
        )
        st.caption("Подключайте обученные и проверенные веса. Без них результат — UNKNOWN.")
        sources = ["Видео или аудиофайл", "Камера и микрофон"]
        if config.get("examples"):
            sources.insert(0, "Готовые примеры")
        mode = st.radio("Источник", sources)
    try:
        # Per-session, not global cached model objects shared across concurrent users.
        paths = (video_path, audio_path)
        if st.session_state.get("model_paths") != paths:
            models = (load_classifier(video_path, "video"), load_classifier(audio_path, "audio"))
            st.session_state.models, st.session_state.model_paths = models, paths
        video_model, audio_model = st.session_state.models
    except Exception as error:
        st.error(f"Не удалось загрузить модель: {error}")
        return
    if config.get("evaluation"):
        st.caption(config["evaluation"])
        st.warning(
            "Учебная демонстрация на небольших подвыборках. "
            "Качество на современных конференциях и русской речи не проверено."
        )
    else:
        st.warning("Качество обнаружения пока не подтверждено независимой тестовой выборкой.")
    if mode == "Камера и микрофон":
        from streamlit_webrtc import webrtc_streamer

        st.write("Нажмите START и разрешите доступ к камере/микрофону. Запись не сохраняется.")
        context = webrtc_streamer(
            key=f"moderator-{video_path}-{audio_path}",
            video_processor_factory=lambda: LiveVideoProcessor(
                VideoPipeline(make_detector(config), video_model)
            ),
            audio_processor_factory=lambda: LiveAudioProcessor(audio_model),
            media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": True},
            sendback_audio=False,
            async_processing=True,
        )

        @st.fragment(run_every=1.0)
        def display_live() -> None:
            if not context.state.playing:
                st.caption("Поток остановлен.")
                return
            if context.video_processor:
                observations, latency, error = context.video_processor.snapshot()
                st.metric("Обработка видеокадра, мс", round(latency, 1))
                if error:
                    st.error(error)
                st.dataframe(observation_rows(observations), hide_index=True)
            st.caption("Аудио относится ко всему потоку, привязка к участникам не установлена.")
            if context.audio_processor:
                result, error = context.audio_processor.snapshot()
                if error:
                    st.error(error)
                if result:
                    st.write(
                        f"Аудио: {result.label.value} · оценка {result.confidence:.3f} · "
                        f"{TriageService().evaluate(result).value}"
                    )
                else:
                    st.write("Аудио: UNKNOWN — модель не загружена или окно ещё не собрано.")

        display_live()
        return
    selected = None
    if mode == "Готовые примеры":
        examples = config["examples"]
        name = st.selectbox("Пример из отложенной выборки", [item["title"] for item in examples])
        selected = next(item for item in examples if item["title"] == name)
        st.caption(
            f"Разметка источника: {selected['truth']}. "
            "Это исходная метка датасета, а не ответ модели."
        )
        demo_path = PROJECT_ROOT / selected["path"]
        if demo_path.suffix.lower() == ".wav":
            st.audio(str(demo_path))
        uploaded = None
    else:
        uploaded = st.file_uploader(
            "Выберите видео или PCM WAV", type=["mp4", "avi", "mov", "mkv", "wav"]
        )
    max_frames = st.slider("Лимит анализируемых видеокадров", 16, 2000, 300, step=1)
    if (uploaded is None and selected is None) or not st.button("Анализировать", type="primary"):
        return
    suffix = Path(uploaded.name).suffix.lower() if uploaded else demo_path.suffix.lower()
    try:
        with tempfile.TemporaryDirectory(prefix="ai-use-") as temporary:
            path = Path(temporary) / f"input{suffix}"
            path.write_bytes(uploaded.getvalue() if uploaded else demo_path.read_bytes())
            if suffix == ".wav":
                samples, rate = read_wav(path)
                # Bound feature memory and session inference duration.
                if len(samples) > rate * 120:
                    raise ValueError("Выберите аудиофайл длительностью не более 120 секунд.")
                features = log_mel_spectrogram(samples)
                if not len(features):
                    raise ValueError("Аудиофайл пуст.")
                st.write(f"Аудио: {len(samples) / rate:.2f} с · {rate} Гц")
                st.image(
                    np.clip((features.T + 100) / 100, 0, 1),
                    clamp=True,
                    caption="Log-mel: время по горизонтали, мел-полосы по вертикали",
                )
                st.line_chart(features.mean(axis=1))
                if audio_model is None:
                    st.write("UNKNOWN — аудиомодель не загружена.")
                else:
                    started = perf_counter()
                    results, windows = [], []
                    for start in range(0, len(samples) - 32000 + 1, 32000):
                        chunk = samples[start : start + 32000]
                        quality = assess_audio(chunk, rate)
                        result = (
                            audio_model.predict(chunk, rate)
                            if quality.usable
                            else DetectionResult(
                                DetectionLabel.UNKNOWN, 0, explanation="; ".join(quality.reasons)
                            )
                        )
                        results.append(result)
                        windows.append(
                            result_window(result, quality, start / rate, (start + 32000) / rate)
                        )
                    elapsed = (perf_counter() - started) * 1000
                    st.metric("Время аудиоанализа, мс", round(elapsed, 1))
                    st.dataframe(
                        [
                            {
                                "Начало, с": i * 2,
                                "Метка": r.label.value,
                                "Оценка": r.confidence,
                                "P(TTS)": r.probabilities.get(DetectionLabel.TTS),
                                "Приоритет": TriageService().evaluate(r).value,
                            }
                            for i, r in enumerate(results)
                        ]
                    )
                    if not results:
                        st.write("UNKNOWN — для анализа нужно не менее 2 секунд аудио.")
                    render_report(
                        audio_report(windows, Path(audio_path).stem, len(samples) / rate, elapsed)
                    )
            else:
                pipeline = VideoPipeline(make_detector(config), video_model)
                preview, table, progress = st.empty(), st.empty(), st.progress(0.0)
                events, detailed_events = [], []
                latencies = []
                started = perf_counter()
                with OpenCVSource(path) as capture:
                    fps = capture.fps
                    processed = 0
                    for index, frame in capture.frames():
                        observations = pipeline.process(frame)
                        rows = observation_rows(observations)
                        latencies.append(pipeline.last_latency_ms)
                        # Process every frame, publish previews at 5-frame intervals.
                        if index % 5 == 0:
                            preview.image(draw_observations(frame, observations), channels="BGR")
                            table.dataframe(rows, hide_index=True)
                        events.extend({"Кадр": index, **row} for row in rows)
                        detailed_events.extend(
                            {
                                "frame": index,
                                **(
                                    {
                                        "window_start": index - o.window_start_frame_offset,
                                        "window_score": o.window_deepfake_score,
                                        "fallback_head": o.result.fallback_head,
                                    }
                                    if o.window_start_frame_offset is not None
                                    else {}
                                ),
                                "track_id": o.track_id,
                                "label": o.result.label.value,
                                "score": o.result.confidence,
                                "reason_ru": o.result.explanation,
                            }
                            for o in observations
                        )
                        processed += 1
                        if index % 5 == 0:
                            progress.progress(min(1.0, processed / max_frames))
                        if processed >= max_frames:
                            break
                if not processed:
                    raise ValueError("В видео нет доступных кадров.")
                progress.progress(1.0)
                preview.image(draw_observations(frame, observations), channels="BGR")
                table.dataframe(rows, hide_index=True)
                st.metric("Обработка кадра p95, мс", round(float(np.percentile(latencies, 95)), 1))
                st.success(f"Обработано кадров: {processed}")
                render_report(
                    video_report(
                        detailed_events,
                        processed,
                        fps,
                        Path(video_path).stem if video_path else "не загружена",
                        (perf_counter() - started) * 1000,
                        aggregation=getattr(video_model, "info", {}).get("aggregation", "legacy"),
                    )
                )
                st.download_button(
                    "Скачать журнал JSON",
                    json.dumps(events, ensure_ascii=False),
                    "review.json",
                    "application/json",
                    on_click="ignore",
                )
    except Exception as error:
        st.error(f"Не удалось обработать файл: {error}")
