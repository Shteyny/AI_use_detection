"""Small, self-contained previews retained with the analysis result."""

import base64
import math

import cv2
import numpy as np

from ai_use_detection.audio.mel_spectrogram import AudioFeatures, log_mel_spectrogram


def jpeg(image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("Preview encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def face_overlay(explanation, size):
    face = cv2.cvtColor((explanation["face"] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    face = cv2.resize(face, (size, size))
    heatmap = cv2.resize(explanation["heatmap"], (size, size))
    heat = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    alpha = (heatmap * 0.65)[:, :, None]
    overlay = (face * (1 - alpha) + heat * alpha).astype(np.uint8)
    return face, overlay


def playback_mask(explanation):
    mask = cv2.resize(explanation["heatmap"], (64, 64))
    heat = cv2.applyColorMap((mask * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    rgba = np.dstack((heat, (mask * (255 * 0.65)).astype(np.uint8)))
    ok, encoded = cv2.imencode(".png", rgba)
    if not ok:
        raise ValueError("Heatmap encoding failed")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def video_preview(frame, observation, explanation, time_s):
    height, width = frame.shape[:2]
    scale = min(1.0, 720 / max(height, width))
    preview = cv2.resize(frame, None, fx=scale, fy=scale)
    x1, y1, x2, y2 = (int(value * scale) for value in observation.bbox)
    color = (80, 175, 255) if observation.result.label.value == "DEEPFAKE" else (160, 220, 80)
    cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
    face, overlay = face_overlay(explanation, 320)
    return {
        "time_s": time_s,
        "track_id": observation.track_id,
        "label": observation.result.label.value,
        "p_deepfake": explanation["p_deepfake"],
        "has_signal": explanation["has_signal"],
        "frame": jpeg(preview),
        "face": jpeg(face),
        "overlay": jpeg(overlay),
    }


def processing_frame(frame, bbox, heatmap):
    """Composite Grad-CAM in the same padded region used by the face encoder."""
    from ai_use_detection.video.faces import face_bounds

    scale = min(1.0, 720 / max(frame.shape[:2]))
    preview = cv2.resize(frame, None, fx=scale, fy=scale)
    if bbox is not None:
        bounds = face_bounds(frame, bbox, 0.1)
        x1, y1, x2, y2 = (round(value * scale) for value in bounds)
        region = preview[y1:y2, x1:x2]
        if region.size:
            mask = cv2.resize(heatmap, (region.shape[1], region.shape[0]))
            heat = cv2.applyColorMap((mask * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            alpha = (mask * 0.65)[:, :, None]
            region[:] = region * (1 - alpha) + heat * alpha
    return jpeg(preview)


def audio_preview(samples, rate):
    # The preview needs at most a few thousand FFT windows even for a long upload.
    config = AudioFeatures(sample_rate=rate, hop_length=max(160, math.ceil(len(samples) / 3000)))
    features = log_mel_spectrogram(samples, config)
    if not features.size:
        return None
    image = cv2.resize(
        np.clip((features.T[::-1] + 100) / 100, 0, 1),
        (min(1000, len(features)), 180),
        interpolation=cv2.INTER_AREA,
    )
    image = cv2.applyColorMap((image * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    peaks = [
        float(np.max(np.abs(chunk))) if len(chunk) else 0
        for chunk in np.array_split(samples, min(600, len(samples)))
    ]
    return {
        "spectrogram": jpeg(image),
        "peaks": peaks,
        "duration_s": len(samples) / rate,
    }
