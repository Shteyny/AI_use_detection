"""Replay full test videos with identical YuNet tracks for both versions."""

import json
from concurrent.futures import ThreadPoolExecutor

import av
import cv2
import numpy as np

from ai_use_detection.application.pipeline import VideoPipeline
from ai_use_detection.video.yunet import YuNetFaceDetector
from scripts.prepare_ff23 import CACHE, ROOT, manifest


def collect(row):
    dest = CACHE / (row["path"] + ".windows.npz")
    if dest.exists():
        return
    detector = YuNetFaceDetector("checkpoints/face_detection_yunet_2023mar.onnx")
    pipeline = VideoPipeline(detector)
    clips, tracks = [], []
    with av.open(str(ROOT / row["path"])) as media:
        media.streams.video[0].thread_count = 1
        for frame in media.decode(video=0):
            for obs in pipeline.process(frame.to_ndarray(format="bgr24")):
                window = pipeline.explanation_window(obs.track_id)
                if window:
                    clips.append([window[i] for i in [0, 5, 10, 15]])
                    tracks.append(obs.track_id)
    np.savez(dest, clips=np.rint(np.asarray(clips) * 255).astype("uint8"), tracks=tracks)
    print(row["path"], len(tracks), flush=True)


def test_rows():
    return [r for r in manifest() if r["split"] == "test"]


def compare():
    from ai_use_detection.application.reporting import track_verdict
    from ai_use_detection.models.transfer import TransferClassifier
    from scripts.finetune_video import DEVICE, OUT, encode, torch

    models = {
        "baseline": TransferClassifier("checkpoints/video-uadfv.json", "video", DEVICE),
        "candidate": TransferClassifier(OUT / "video-ff23.json", "video", DEVICE),
    }
    trunk = models["baseline"].encoder.model[:7]
    for key, value in trunk.state_dict().items():
        assert torch.equal(value, models["candidate"].encoder.model[:7].state_dict()[key])
    rows = test_rows()
    with torch.inference_mode():
        for row in rows:
            with np.load(CACHE / (row["path"] + ".windows.npz")) as data:
                clips = data["clips"]
                tracks = data["tracks"]
            events = {name: [] for name in models}
            for start in range(0, len(clips), 12):
                batch = (
                    torch.from_numpy(clips[start : start + 12])
                    .flatten(0, 1)
                    .permute(0, 3, 1, 2)
                    .float()
                    / 255
                )
                batch = torch.nn.functional.interpolate(
                    batch, size=(224, 224), mode="bilinear", align_corners=False, antialias=True
                )
                batch = (
                    batch - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
                ) / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
                shared = trunk(batch.to(DEVICE)).unflatten(0, (-1, 4))
                for name, model in models.items():
                    features = encode(model.encoder.model[7:], shared).cpu().numpy()
                    for i, (vector, score) in enumerate(
                        zip(features, model.probabilities(features))
                    ):
                        events[name].append(
                            dict(
                                track_id=tracks[start + i],
                                window_score=score,
                                fallback_head=model._select_head(vector) is model.fallback,
                            )
                        )
            for name in models:
                row[name] = track_verdict(events[name])
            print(row["path"], row["baseline"], row["candidate"], flush=True)
    (OUT / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(collect, test_rows()))

    compare()
