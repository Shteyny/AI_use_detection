"""Measure warm CPU inference and actual video processing, not a random-frame proxy."""

import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from ai_use_detection.application.pipeline import VideoPipeline
from ai_use_detection.audio.io import read_wav
from ai_use_detection.models.inference import TorchAudioClassifier, TorchVideoClassifier
from ai_use_detection.video.faces import HaarFaceDetector

ROOT = Path(__file__).resolve().parents[1]


def summary(values):
    return {"mean_ms": float(np.mean(values)), "p95_ms": float(np.percentile(values, 95))}


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    config = json.loads((ROOT / "demo/config.json").read_text(encoding="utf-8"))
    audio = TorchAudioClassifier(ROOT / config["audio_checkpoint"])
    sample = next(x for x in config["examples"] if x["path"].endswith(".wav"))
    values, rate = read_wav(ROOT / sample["path"])
    for _ in range(10):
        audio.predict(values, rate)
    times = []
    for _ in range(100):
        start = perf_counter()
        audio.predict(values, rate)
        times.append((perf_counter() - start) * 1000)
    result = {"cpu_threads": 4, "audio_2s": summary(times)}
    if config.get("video_checkpoint"):
        model = TorchVideoClassifier(ROOT / config["video_checkpoint"])
        sample = next(x for x in config["examples"] if x["path"].endswith(".mp4"))
        capture = cv2.VideoCapture(str(ROOT / sample["path"]))
        pipeline = VideoPipeline(HaarFaceDetector(), model)
        times, labels = [], []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            observations = pipeline.process(frame)
            times.append(pipeline.last_latency_ms)
            labels.extend(o.result.label.value for o in observations)
        capture.release()
        result["video_512x384"] = summary(times)
        result["video_frames"] = len(times)
        result["video_observation_labels"] = sorted(set(labels))
    (ROOT / "reports/trained-benchmark.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
