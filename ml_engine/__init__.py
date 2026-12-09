import json
import logging
import os
from pathlib import Path
from threading import RLock
from time import perf_counter

import av

from ai_use_detection.application.audio_analysis import analyze_audio
from ai_use_detection.application.reporting import video_report
from ai_use_detection.audio.media import read_media_audio
from scripts.prepare_wavlm import FILES, encoder_dir

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "demo/config.json").read_text(encoding="utf8"))
LOCK = RLock()
CACHE = {}
ERRORS = {}


def use_expanded(kind):
    return kind == "audio" and os.getenv("AUDIO_MODEL", "expanded_002") == "expanded_002"


def bundle(kind):
    if kind == "audio" and os.getenv("AUDIO_MODEL", "expanded_002") not in {
        "expanded_002",
        "baseline",
    }:
        raise ValueError("AUDIO_MODEL")
    if use_expanded(kind):
        path = ROOT / "experiments/audio_expansion/selected_head.npz"
        if not path.is_file() or not all((encoder_dir(ROOT) / name).is_file() for name in FILES):
            raise FileNotFoundError("expanded_002 requires the exported head and WavLM Base Plus")
        return path
    path = ROOT / CONFIG[kind + "_checkpoint"]
    data = json.loads(path.read_text(encoding="utf8"))
    if data["kind"] != kind or data["version"] != 1:
        raise ValueError("bundle")
    for key in ("encoder_path", "head_path"):
        if not (path.parent / data[key]).exists():
            raise FileNotFoundError(key)
    if kind == "video" and not (ROOT / CONFIG["face_detector"]).is_file():
        raise FileNotFoundError("YuNet")
    return path


def status():
    states = {}
    for k in ("audio", "video"):
        try:
            bundle(k)
            states[k] = ERRORS.get(k, "loaded" if k in CACHE else "unverified")
        except FileNotFoundError:
            states[k] = "missing_checkpoint"
        except (OSError, ValueError, TypeError, KeyError):
            states[k] = "invalid_bundle"
    return states


def model(kind):
    with LOCK:
        if kind not in CACHE:
            path = bundle(kind)
            try:
                from ai_use_detection.models.transfer import TransferClassifier

                device = os.getenv("DEVICE", "auto")
                if device not in ("auto", "cpu", "cuda"):
                    raise ValueError("DEVICE")
                if use_expanded(kind):
                    from ml_engine.expanded_audio import ExpandedAudioClassifier

                    CACHE[kind] = ExpandedAudioClassifier(path, encoder_dir(ROOT), device)
                else:
                    CACHE[kind] = TransferClassifier(path, kind, device)
                ERRORS.pop(kind, None)
            except Exception:
                ERRORS[kind] = "load_failed"
                raise
        return CACHE[kind]


def audio(path, classifier, *, with_visuals=True):
    samples, rate = read_media_audio(path, 601)
    if len(samples) > 600 * rate:
        raise ValueError("duration")
    name = (
        classifier.model_name if hasattr(classifier, "model_name") else classifier.bundle_path.name
    )
    _, report = analyze_audio(samples, rate, classifier, name)
    if hasattr(classifier, "head"):
        report["tts_threshold"] = classifier.head.threshold
    if with_visuals:
        try:
            from ml_engine.visuals import audio_preview

            report["visualization"] = audio_preview(samples, rate)
        except Exception:
            logging.exception("Audio visualization failed")
            report["visualization_error"] = "Не удалось построить спектрограмму."
    for w in report["windows"]:
        if w["label"] == "UNKNOWN":
            w["score"] = None
    return report


def video(path, classifier, *, with_visuals=True):
    from ai_use_detection.application.pipeline import VideoPipeline
    from ai_use_detection.video.yunet import YuNetFaceDetector

    pipe = VideoPipeline(YuNetFaceDetector(ROOT / CONFIG["face_detector"]), classifier)
    start = perf_counter()
    events = []
    count = 0
    previews = []
    next_preview = 0.0
    captured_detection = False
    can_explain = with_visuals and hasattr(classifier, "explain")
    visual_error = None
    with av.open(str(path), options={"protocol_whitelist": "file"}) as media:
        fps = float(media.streams.video[0].average_rate or 0)
        if not 0 < fps <= 120:
            raise ValueError("fps")
        duration = float(media.duration / av.time_base) if media.duration else 0
        preview_interval = max(1.0, duration / 6)
        for i, frame in enumerate(media.decode(video=0)):
            t = frame.time if frame.time is not None else i / fps
            if i >= 72000 or t > 600 or frame.width * frame.height > 8294400:
                raise ValueError("limits")
            count += 1
            image = frame.to_ndarray(format="bgr24")
            for obs in pipe.process(image):
                r = obs.result
                events.append(
                    dict(
                        frame=i,
                        start_s=t,
                        track_id=obs.track_id,
                        label=r.label.value,
                        score=r.confidence if r.probabilities else None,
                    )
                )
                first_detection = r.label.value == "DEEPFAKE" and not captured_detection
                if can_explain and (first_detection or (len(previews) < 6 and t >= next_preview)):
                    window = pipe.explanation_window(obs.track_id)
                    if window is not None:
                        try:
                            from ml_engine.visuals import video_preview

                            preview = video_preview(image, obs, classifier.explain(window), t)
                            if len(previews) == 6:
                                previews[-1] = preview
                            else:
                                previews.append(preview)
                            captured_detection |= first_detection
                            next_preview = t + preview_interval
                        except Exception:
                            logging.exception("Video visualization failed")
                            visual_error = "Не удалось построить тепловую карту."
                            can_explain = False
    if not count:
        raise ValueError("empty video")
    report = video_report(
        events, count, fps, classifier.bundle_path.name, (perf_counter() - start) * 1000
    )
    if with_visuals:
        report["previews"] = previews
    if visual_error:
        report["visualization_error"] = visual_error
    return report


def analyze(path, kinds, *, with_visuals=True):
    out = {"warnings": []}
    for k, fn, positive in [("audio", audio, "TTS"), ("video", video, "DEEPFAKE")]:
        item = out[k] = dict(status="absent", label="UNKNOWN", score=None)
        if k not in kinds:
            out["warnings"].append(k + ": absent")
            continue
        try:
            report = fn(path, model(k), with_visuals=with_visuals)
            label = (
                positive
                if report["review_required"]
                else "LIVE"
                if report["coverage"]
                else "UNKNOWN"
            )
            item.update(status="completed", label=label, report=report)
            if label == "UNKNOWN":
                out["warnings"].append(k + ": insufficient_data")
        except Exception as exc:
            logging.exception("Inference failed for %s", k)
            reason = status()[k]
            item["status"] = (
                reason if reason not in ("loaded", "unverified") else "inference_failed"
            )
            out["warnings"].append(f"{k}: {item['status']} ({type(exc).__name__})")
    out["status"] = "completed" if any(out[k]["status"] == "completed" for k in kinds) else "failed"
    return out
