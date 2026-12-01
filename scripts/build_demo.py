"""Build deterministic held-out demo examples, never selected by prediction success."""

import json
from pathlib import Path

import av
import cv2
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def main():
    media = ROOT / "data/raw/demo"
    media.mkdir(exist_ok=True)
    config = {"audio_checkpoint": "checkpoints/audio-demo-long.pt", "examples": []}
    audio_rows = json.loads((ROOT / "data/processed/asvspoof-demo/splits.json").read_text())
    for label in (0, 1):
        rows = [r for r in audio_rows if r["split"] == "test" and r["label"] == label]
        for row in sorted(rows, key=lambda r: r["source_id"])[:3]:
            path = media / f"{row['source_id']}.wav"
            with np.load(row["path"]) as sample:
                sf.write(path, sample["audio"], 16000, subtype="PCM_16")
            truth = "LIVE" if label == 0 else "TTS"
            config["examples"].append(
                {
                    "title": f"Аудио · {truth} · {row['source_id']}",
                    "path": path.relative_to(ROOT).as_posix(),
                    "truth": truth,
                }
            )
    video_manifest = ROOT / "data/processed/deepfaketimit-demo/demo_sources.json"
    video_checkpoint = ROOT / "checkpoints/video-demo-spatial.pt"
    if video_manifest.exists() and video_checkpoint.exists():
        config["video_checkpoint"] = "checkpoints/video-demo-spatial.pt"
        for row in json.loads(video_manifest.read_text()):
            source = Path(row["path"])
            path = media / (source.stem + ".mp4")
            if not path.exists():
                capture = cv2.VideoCapture(str(source))
                with av.open(str(path), "w") as target:
                    stream = target.add_stream("libx264", rate=25)
                    stream.width, stream.height = 512, 384
                    stream.pix_fmt = "yuv420p"
                    stream.options = {"crf": "18", "preset": "fast"}
                    while True:
                        ok, array = capture.read()
                        if not ok:
                            break
                        frame = av.VideoFrame.from_ndarray(array, format="bgr24")
                        for packet in stream.encode(frame):
                            target.mux(packet)
                    for packet in stream.encode():
                        target.mux(packet)
                capture.release()
            truth = "LIVE" if row["label"] == 0 else "DEEPFAKE"
            config["examples"].append(
                {
                    "title": f"Видео · {truth} · {row['person']}",
                    "path": path.relative_to(ROOT).as_posix(),
                    "truth": truth,
                }
            )
    descriptions = []
    for kind in ("audio", "video"):
        report = ROOT / f"reports/{kind}-test.json"
        if report.exists():
            metrics = json.loads(report.read_text())["metrics"]
            descriptions.append(
                f"{kind}: test n={metrics['samples']}, "
                f"F1={metrics['f1']:.3f}, recall={metrics['recall']:.3f}, "
                f"specificity={metrics['specificity']:.3f}"
            )
    config["evaluation"] = "Отложенные подвыборки: " + "; ".join(descriptions)
    directory = ROOT / "demo"
    directory.mkdir(exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Demo ready:", len(config["examples"]), "examples", flush=True)


if __name__ == "__main__":
    main()
