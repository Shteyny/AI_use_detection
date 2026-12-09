import json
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


def audio(path, classifier):
    samples, rate = read_media_audio(path, 601)
    if len(samples) > 600 * rate:
        raise ValueError("duration")
    name = (
        classifier.model_name if hasattr(classifier, "model_name") else classifier.bundle_path.name
    )
    _, report = analyze_audio(samples, rate, classifier, name)
    if hasattr(classifier, "head"):
        report["tts_threshold"] = classifier.head.threshold
    for w in report["windows"]:
        if w["label"] == "UNKNOWN":
            w["score"] = None
    return report


def video(path, classifier):
    from ai_use_detection.application.pipeline import VideoPipeline
    from ai_use_detection.video.yunet import YuNetFaceDetector

    pipe = VideoPipeline(YuNetFaceDetector(ROOT / CONFIG["face_detector"]), classifier)
    start = perf_counter()
    events = []
    count = 0
    with av.open(str(path), options={"protocol_whitelist": "file"}) as media:
        fps = float(media.streams.video[0].average_rate or 0)
        if not 0 < fps <= 120:
            raise ValueError("fps")
        for i, frame in enumerate(media.decode(video=0)):
            t = frame.time if frame.time is not None else i / fps
            if i >= 72000 or t > 600 or frame.width * frame.height > 8294400:
                raise ValueError("limits")
            count += 1
            for obs in pipe.process(frame.to_ndarray(format="bgr24")):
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
    if not count:
        raise ValueError("empty video")
    return video_report(
        events, count, fps, classifier.bundle_path.name, (perf_counter() - start) * 1000
    )


def analyze(path, kinds):
    out = {"warnings": []}
    for k, fn, positive in [("audio", audio, "TTS"), ("video", video, "DEEPFAKE")]:
        item = out[k] = dict(status="absent", label="UNKNOWN", score=None)
        if k not in kinds:
            out["warnings"].append(k + ": absent")
            continue
        try:
            report = fn(path, model(k))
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
            import logging

            logging.exception("Inference failed for %s", k)
            reason = status()[k]
            item["status"] = (
                reason if reason not in ("loaded", "unverified") else "inference_failed"
            )
            out["warnings"].append(f"{k}: {item['status']} ({type(exc).__name__})")
    out["status"] = "completed" if any(out[k]["status"] == "completed" for k in kinds) else "failed"
    return out
