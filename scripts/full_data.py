"""Prepare the six matched FaceForensics++ C23 subsets on a bounded disk budget."""

import io
import json
import random
import shutil
import struct
import subprocess
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np

from ai_use_detection.video.faces import prepare_face
from ai_use_detection.video.yunet import YuNetFaceDetector

ROOT = Path("data/processed/full")
ARCHIVE = (
    "https://huggingface.co/datasets/bitmind/FaceForensicsC23/resolve/main/FaceForensics++_C23.zip"
)
SIZE = 17883848075
TAIL = 1000000
METHODS = ["real", "FaceSwap", "Deepfakes", "Face2Face", "FaceShifter", "NeuralTextures"]
local = threading.local()


def download(start, end):
    for attempt in range(6):
        result = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "15",
                "--max-time",
                "150",
                "--max-filesize",
                str(end - start),
                "-r",
                f"{start}-{end - 1}",
                f"{ARCHIVE}?download=true&pos={start}&end={end}&retry={attempt}",
            ],
            capture_output=True,
        )
        if result.returncode == 0 and len(result.stdout) == end - start:
            return result.stdout
        print("retry", start, attempt, result.stderr[-140:], flush=True)
        time.sleep(2**attempt)
    raise OSError(f"Failed range {start}..{end}")


class Directory(io.BytesIO):
    """Expose the ZIP64 directory at its original offsets."""

    def tell(self):
        return super().tell() + SIZE - TAIL

    def seek(self, pos, whence=0):
        return super().seek(pos if whence else pos - SIZE + TAIL, whence) + SIZE - TAIL


def contents():
    path = ROOT / "central.bin"
    if not path.exists():
        path.write_bytes(download(SIZE - TAIL, SIZE))
    with zipfile.ZipFile(Directory(path.read_bytes())) as archive:
        return {
            i.filename.split("/", 1)[1]: i
            for i in archive.infolist()
            if i.filename.endswith(".mp4")
        }


def make_rows(infos):
    partners = {}
    for key in infos:
        if key.startswith("fake/FaceSwap/"):
            a, b = Path(key).stem.split("_")
            partners[a] = b
    if len(partners) != 1000 or any(partners[b] != a for a, b in partners.items()):
        raise ValueError("Unexpected pairing")
    groups = {tuple(sorted((a, b))) for a, b in partners.items()}
    old = json.loads(Path("scripts/ff23_manifest.json").read_text())
    splits = {
        tuple(sorted(Path(r["path"]).stem.split("_"))): r["split"]
        for r in old
        if r["label"] and r["method"] != "UADFV"
    }
    rng = random.Random(741)
    fresh = sorted(groups - splits.keys())
    rng.shuffle(fresh)
    for index, pair in enumerate(fresh):
        splits[pair] = "test" if index < 25 else "val" if index < 55 else "train"
    rows = []
    for group, (a, b) in enumerate(sorted(groups)):
        for src, dst in [(a, b), (b, a)]:
            for method in METHODS:
                key = f"real/{src}.mp4" if method == "real" else f"fake/{method}/{src}_{dst}.mp4"
                rows.append(
                    dict(
                        path=key,
                        split=splits[a, b],
                        group=group,
                        method=method,
                        source=src,
                        prior=tuple(sorted((a, b))) not in fresh,
                        label=int(method != "real"),
                    )
                )
    return rows


def target(row):
    return ROOT / row["method"] / (row["source"] + ".npy")


def process(data, row):
    if not hasattr(local, "detector"):
        local.detector = YuNetFaceDetector("checkpoints/face_detection_yunet_2023mar.onnx")
    with av.open(io.BytesIO(data), options={"protocol_whitelist": "file"}) as media:
        video = media.streams.video[0]
        video.thread_count = 1
        length = video.frames or int(video.duration * video.time_base * video.average_rate)
        clips = []
        for start in np.linspace(0, max(0, length - 17), 4, dtype=int):
            timestamp = int(start / float(video.average_rate) / float(video.time_base))
            media.seek(timestamp, stream=video)
            frames = []
            for frame in media.decode(video=0):
                if frame.pts < timestamp:
                    continue
                if len(frames) in (0, 5, 10, 15):
                    image = frame.to_ndarray(format="bgr24")
                    boxes = local.detector.detect_boxes(image)
                    if len(boxes) != 1:
                        break
                    frames.append(prepare_face(image, boxes[0]))
                else:
                    frames.append(None)
                if len(frames) == 16:
                    clips.append([frames[i] for i in (0, 5, 10, 15)])
                    break
    dest = target(row)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.save(file, np.rint(np.array(clips) * 255).astype(np.uint8))
    tmp.replace(dest)


def prepare(chunk):
    items = [(row, info) for row, info in chunk if not target(row).exists()]
    if not items:
        return
    if shutil.disk_usage(ROOT).free < 5 * 1024**3:
        raise OSError("Low free disk space")
    start = items[0][1].header_offset
    last = items[-1][1]
    end = last.header_offset + last.compress_size + 512
    data = download(start, end)
    for row, info in items:
        offset = info.header_offset - start
        if data[offset : offset + 4] != b"PK\x03\x04":
            raise ValueError("Bad range")
        pos = offset + 30 + sum(struct.unpack_from("<HH", data, offset + 26))
        raw = data[pos : pos + info.compress_size]
        if info.compress_type == 8:
            raw = zlib.decompress(raw, -15)
        if zlib.crc32(raw) != info.CRC:
            raise ValueError("CRC mismatch")
        process(raw, row)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    infos = contents()
    rows = make_rows(infos)
    (ROOT / "manifest.json").write_text(json.dumps(rows, indent=2))
    chunks = {method: [] for method in METHODS}
    for row in sorted(rows, key=lambda r: infos[r["path"]].header_offset):
        info = infos[row["path"]]
        blocks = chunks[row["method"]]
        if not blocks or info.header_offset - blocks[-1][0][1].header_offset > 12000000:
            blocks.append([])
        blocks[-1].append((row, info))
    queue = [
        blocks[i]
        for i in range(max(map(len, chunks.values())))
        for blocks in chunks.values()
        if i < len(blocks)
    ]
    print("blocks", len(queue), flush=True)
    for attempt in range(3):
        with ThreadPoolExecutor(5) as pool:
            futures = [pool.submit(prepare, chunk) for chunk in queue]
            for i, future in enumerate(futures):
                try:
                    future.result()
                except Exception as exc:
                    print("block error", i, repr(exc), flush=True)
                if i % 10 == 0:
                    print("blocks processed", i, flush=True)
        if all(target(row).exists() for row in rows):
            return
    raise RuntimeError("Incomplete download, rerun to resume")


if __name__ == "__main__":
    main()
