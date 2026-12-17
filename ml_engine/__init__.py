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
    if kind == "video":
        variant = os.getenv("VIDEO_MODEL") or "temporal"
        if variant == "baseline":
            path = ROOT / "checkpoints/video-uadfv.json"
        elif variant == "ff23":
            path = ROOT / "checkpoints/ff23/video-ff23.json"
        elif variant != "temporal":
            raise ValueError("VIDEO_MODEL")
    data = json.loads(path.read_text(encoding="utf8"))
    if data["kind"] != kind or data["version"] != 1:
        raise ValueError("bundle")
    keys = (
        ("weights",)
        if path == ROOT / "checkpoints/temporal/video.json"
        else ("encoder_path", "head_path")
    )
    for key in keys:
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
                if path == ROOT / "checkpoints/temporal/video.json":
                    from ai_use_detection.models.temporal import TemporalClassifier

                    CACHE[kind] = TemporalClassifier(path, device)
                elif use_expanded(kind):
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


def video(path, classifier, *, with_visuals=True, on_frame=None):
    from ai_use_detection.application.pipeline import VideoPipeline
    from ai_use_detection.video.faces import face_bounds
    from ai_use_detection.video.yunet import YuNetFaceDetector

    pipe = VideoPipeline(YuNetFaceDetector(ROOT / CONFIG["face_detector"]), classifier)
    start = perf_counter()
    events = []
    count = 0
    previews = []
    next_live = 0.0
    live_mask = None
    next_map = 0.0
    heatmaps = []
    next_preview = 0.0
    captured_detection = False
    can_explain = with_visuals and hasattr(classifier, "explain")
    visual_error = None
    with av.open(str(path), options={"protocol_whitelist": "file"}) as media:
        fps = float(media.streams.video[0].average_rate or 0)
        # Screen recordings can omit the rate or report the container time base as FPS.
        if not 0 < fps <= 120:
            fps = 0.0
        duration = float(media.duration / av.time_base) if media.duration else 0
        media_start = (media.start_time or 0) / av.time_base
        preview_interval = max(1.0, duration / 6)
        first_time = None
        for i, frame in enumerate(media.decode(video=0)):
            if frame.time is None and not fps:
                raise ValueError("missing frame timing")
            t = max(0.0, frame.time - media_start) if frame.time is not None else i / fps
            if first_time is None:
                first_time = t
            observed_fps = i / (t - first_time) if t > first_time else 0.0
            if i >= 72000 or t > 600 or frame.width * frame.height > 8294400:
                raise ValueError("limits")
            count += 1
            image = frame.to_ndarray(format="bgr24")
            observations = pipe.process(image)
            if heatmaps:
                last = heatmaps[-1]
                if not any(o.track_id == last["track_id"] for o in observations):
                    last["end_s"] = min(last["end_s"], t)
            for obs in observations:
                r = obs.result
                events.append(
                    dict(
                        frame=i,
                        **(
                            {
                                "window_start": i - obs.window_start_frame_offset,
                                "window_score": obs.window_deepfake_score,
                                "fallback_head": obs.result.fallback_head,
                            }
                            if obs.window_start_frame_offset is not None
                            else {}
                        ),
                        start_s=t,
                        track_id=obs.track_id,
                        label=r.label.value,
                        score=r.confidence if r.probabilities else None,
                    )
                )
                first_detection = r.label.value == "DEEPFAKE" and not captured_detection
                snapshot = first_detection or (len(previews) < 6 and t >= next_preview)
                if can_explain and (snapshot or t >= next_map):
                    window = pipe.explanation_window(obs.track_id)
                    if window is not None:
                        try:
                            from ml_engine.visuals import playback_mask, video_preview

                            explanation = classifier.explain(window)
                            if t >= next_map:
                                if heatmaps:
                                    heatmaps[-1]["end_s"] = min(heatmaps[-1]["end_s"], t)
                                heatmaps.append(
                                    dict(
                                        time_s=t,
                                        end_s=t
                                        + 0.5
                                        + pipe.inference_stride / (fps or observed_fps or 1),
                                        mask=playback_mask(explanation),
                                        positions=[],
                                        track_id=obs.track_id,
                                    )
                                )
                                live_mask = explanation["heatmap"]
                                next_live = t
                                next_map = t + 0.5
                            if not snapshot:
                                continue
                            preview = video_preview(image, obs, explanation, t)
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
            current = heatmaps[-1] if heatmaps and t < heatmaps[-1]["end_s"] else None
            face = next(
                (o for o in observations if current and o.track_id == current["track_id"]), None
            )
            if face is not None:
                x1, y1, x2, y2 = face_bounds(image, face.bbox, 0.1)
                current["positions"].append(
                    [
                        t,
                        x1 / frame.width,
                        y1 / frame.height,
                        (x2 - x1) / frame.width,
                        (y2 - y1) / frame.height,
                    ]
                )
            if on_frame is not None and t >= next_live:
                from ml_engine.visuals import processing_frame

                on_frame(
                    dict(
                        time_s=t,
                        mapped=face is not None,
                        image=processing_frame(image, face.bbox if face else None, live_mask),
                    )
                )
                next_live = t + 0.125
    if not count:
        raise ValueError("empty video")
    fps = fps or observed_fps or 1.0
    if fps > 120:
        raise ValueError("fps")
    report = video_report(
        events,
        count,
        fps,
        classifier.bundle_path.name,
        (perf_counter() - start) * 1000,
        aggregation=getattr(classifier, "info", {}).get("aggregation", "legacy"),
    )
    if with_visuals:
        report["previews"] = previews
        report["heatmaps"] = heatmaps
    if visual_error:
        report["visualization_error"] = visual_error
    return report


def analyze(path, kinds, *, with_visuals=True, on_frame=None):
    out = {"warnings": []}
    for k, fn in [("video", video), ("audio", audio)]:
        item = out[k] = dict(status="absent", label="UNKNOWN", score=None)
        if k not in kinds:
            out["warnings"].append(k + ": absent")
            continue
        try:
            options = {"on_frame": on_frame} if k == "video" and on_frame else {}
            report = fn(path, model(k), with_visuals=with_visuals, **options)
            label = report["label"]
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
