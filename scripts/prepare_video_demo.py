"""Bounded author-hosted VidTIMIT/DeepfakeTIMIT subset, disjoint swap pairs."""

import argparse
import hashlib
import json
import tarfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import requests

from ai_use_detection.video.faces import HaarFaceDetector, prepare_face

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/vidtimit"
OUT = ROOT / "data/processed/deepfaketimit-demo"


def download(subject):
    path = RAW / f"{subject}.zip"
    if not path.exists():
        url = f"https://zenodo.org/records/158963/files/{subject}.zip?download=1"
        with requests.get(url, stream=True, timeout=90) as response:
            response.raise_for_status()
            temporary = path.with_suffix(".partial")
            with temporary.open("wb") as writer:
                for block in response.iter_content(1024 * 1024):
                    writer.write(block)
            temporary.rename(path)
    return path


def main(full: bool = False):
    global OUT
    if full:
        OUT = ROOT / "data/processed/deepfaketimit-full"
    cv2.setNumThreads(2)
    RAW.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    archive_path = ROOT / "data/raw/DeepfakeTIMIT.tar.gz"
    if hashlib.md5(archive_path.read_bytes()).hexdigest() != "79b5dcee896ab825db43f1dfbdc8fdb5":
        raise ValueError("DeepfakeTIMIT checksum mismatch")
    # Preserve the original license/attribution notice in its entirety.
    notice = """The VidTIMIT dataset is Copyright © 2001 Conrad Sanderson.
Distribution and research usage of this dataset is permitted under the following conditions:
1. This notice is left intact and not modified in any way.
2. The dataset is provided as is. There is no warranty as to the fitness for any particular purpose.
3. The author of the dataset is not responsible for any direct or indirect losses resulting from
the use of the dataset.
4. Any publication (eg. conference paper, journal article, technical report, book chapter, etc)
resulting from the usage of VidTIMIT must cite the following paper:
C. Sanderson and B.C. Lovell
Multi-Region Probabilistic Histograms for Robust and Scalable Identity Inference.
Lecture Notes in Computer Science (LNCS), Vol. 5558, pp. 199-208, 2009.
"""
    (RAW / "ORIGINAL_NOTICE.txt").write_text(notice, encoding="utf-8")
    detector = HaarFaceDetector()
    rows = []
    demos = []
    with tarfile.open(archive_path) as archive:
        names = [n for n in archive.getnames() if "/higher_quality/" in n and n.endswith(".avi")]
        pairs = sorted(
            {tuple(sorted((Path(n).parent.name, Path(n).stem.rsplit("-", 1)[-1]))) for n in names}
        )
        rng = np.random.default_rng(42)
        indices = rng.permutation(len(pairs))
        if not full:
            indices = indices[:8]
        selected = [pairs[i] for i in indices]

        def split_for(index):
            if not full:
                return "test" if index < 2 else "validation" if index < 4 else "train"
            # Old test identities are excluded, never recycled into training.
            return (
                "regression"
                if index < 2
                else "validation"
                if index < 4
                else "train"
                if index < 12
                else "test"
            )

        assignments = {
            person: (
                split_for(i),
                "swap-pair-" + "-".join(pair),
            )
            for i, pair in enumerate(selected)
            if split_for(i) != "regression"
            for person in pair
        }
        print("Selected pairs:", selected, flush=True)
        for person, (split, group) in assignments.items():
            source_zip = download(person)  # Sequential: required by VidTIMIT host.
            with zipfile.ZipFile(source_zip) as original:
                person_names = [n for n in names if Path(n).parent.name == person]
                for fake_name in person_names:
                    sentence = Path(fake_name).name.split("-video-")[0]
                    jpgs = sorted(
                        n
                        for n in original.namelist()
                        if n.startswith(f"{person}/video/{sentence}/") and not n.endswith("/")
                    )
                    fake_path = RAW / f"{person}-{sentence}-fake.avi"
                    if not fake_path.exists():
                        fake_path.write_bytes(archive.extractfile(fake_name).read())
                    capture = cv2.VideoCapture(str(fake_path))
                    count = min(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), len(jpgs))
                    for part, start in enumerate(
                        [max(0, count // 3 - 8), max(0, 2 * count // 3 - 8)]
                    ):
                        frames = {0: [], 1: []}
                        for index in range(start, start + 16):
                            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                            ok, fake = capture.read()
                            if not ok or index >= len(jpgs):
                                break
                            real = cv2.imdecode(
                                np.frombuffer(original.read(jpgs[index]), np.uint8),
                                cv2.IMREAD_COLOR,
                            )
                            frames[0].append(real)
                            frames[1].append(fake)
                        if len(frames[0]) != 16:
                            continue
                        # Same initial geometry for matched original/manipulation.
                        boxes = detector.detect_boxes(frames[0][0])
                        if len(boxes) != 1:
                            continue
                        box = tuple(boxes[0])
                        for label in (0, 1):
                            path = OUT / f"{person}-{sentence}-{part}-{label}.npz"
                            if not path.exists():
                                faces = np.stack([prepare_face(f, box) for f in frames[label]])
                                np.savez_compressed(path, faces=faces)
                            rows.append(
                                {
                                    "path": str(path),
                                    "label": label,
                                    "group": group,
                                    "split": split,
                                    "person": person,
                                    "sentence": sentence,
                                }
                            )
                        if split == "test" and sentence == "sa1" and part == 0:
                            real_path = RAW / f"{person}-{sentence}-real.avi"
                            writer = cv2.VideoWriter(
                                str(real_path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (512, 384)
                            )
                            for name in jpgs:
                                frame = cv2.imdecode(
                                    np.frombuffer(original.read(name), np.uint8), cv2.IMREAD_COLOR
                                )
                                writer.write(frame)
                            writer.release()
                            demos.extend(
                                [
                                    {"path": str(real_path), "label": 0, "person": person},
                                    {"path": str(fake_path), "label": 1, "person": person},
                                ]
                            )
                    capture.release()
            print("Prepared", person, split, "total clips", len(rows), flush=True)
    from ai_use_detection.training.data import read_manifest, validate_splits

    manifest = OUT / "splits.json"
    manifest.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    validate_splits(read_manifest(manifest))
    (OUT / "demo_sources.json").write_text(json.dumps(demos, indent=2), encoding="utf-8")
    (OUT / "provenance.json").write_text(
        json.dumps(
            {
                "sources": [
                    "https://zenodo.org/records/4068245",
                    "https://zenodo.org/records/158963",
                ],
                "pairs": selected,
                "seed": 42,
                "preparation": "two 16-frame windows/sentence; matched initial crop geometry",
                "limitations": "Small controlled English corpus; conference accuracy unknown",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Video manifest:", manifest, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    main(parser.parse_args().full)
