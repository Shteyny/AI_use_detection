"""Extract four encoder samples from each 16-frame window for the training experiment."""

import argparse
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import av
import cv2
import numpy as np

from ai_use_detection.video.faces import prepare_face
from ai_use_detection.video.yunet import YuNetFaceDetector

ROOT = Path("data/raw/ff23")
CACHE = Path("data/processed/ff23")
local = threading.local()


def extract(row):
    if not hasattr(local, "detector"):
        local.detector = YuNetFaceDetector("checkpoints/face_detection_yunet_2023mar.onnx")
    dest = CACHE / (row["path"] + ".npy")
    if dest.exists():
        return
    with av.open(str(ROOT / row["path"])) as media:
        video = media.streams.video[0]
        video.thread_count = 1
        length = video.frames or int(video.duration * video.time_base * video.average_rate)
        starts = np.linspace(0, length - 16, 5, dtype=int)
        indices = {int(i + j) for i in starts for j in (0, 5, 10, 15)}
        crops = {}
        for i, frame in enumerate(media.decode(video=0)):
            if i not in indices:
                continue
            image = frame.to_ndarray(format="bgr24")
            boxes = local.detector.detect_boxes(image)
            if len(boxes) == 1:
                crops[i] = prepare_face(image, boxes[0])
    clips = []
    for start in starts:
        samples = [crops.get(start + j) for j in (0, 5, 10, 15)]
        if all(sample is not None for sample in samples):
            clips.append(samples)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.save(dest, np.asarray(clips, dtype=np.float32))
    print(row["path"], len(clips), flush=True)


def manifest():
    return json.loads(Path(__file__).with_name("ff23_manifest.json").read_text())


def unpack(folder):
    with (
        ZipFile(folder / "FaceForensics++_C23.zip") as ff,
        ZipFile(folder / "uadfv-real.zip") as real,
        ZipFile(folder / "uadfv-fake.zip") as fake,
    ):
        for row in manifest():
            name = row["path"]
            dest = ROOT / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if name.startswith("ua/"):
                archive = fake if row["label"] else real
                member = name[3:]
            else:
                archive = ff
                member = "FaceForensics++_C23/" + name
            with archive.open(member) as source, dest.open("wb") as target:
                shutil.copyfileobj(source, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", type=Path)
    args = parser.parse_args()
    if args.archives:
        unpack(args.archives)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(extract, manifest()))
