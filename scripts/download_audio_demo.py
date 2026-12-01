"""Reproducible bounded ASVspoof subset; retains official split and speaker IDs."""

import io
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
REPO = "Bisher/ASVspoof_2019_LA"
REVISION = "aea92dd83a9c56e070c0b1e9f02e7c0d96216a4c"
OUT = ROOT / "data/processed/asvspoof-demo"
RAW = ROOT / "data/raw/asvspoof-demo"


def get(url, **kwargs):
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=40, **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def page(task):
    split, offset, length = task
    result = get(
        "https://datasets-server.huggingface.co/rows",
        params={
            "dataset": REPO,
            "config": "default",
            "split": split,
            "offset": offset,
            "length": length,
        },
    ).json()
    return [(split, item["row"]) for item in result["rows"]]


def download(item):
    split, row = item
    name = row["audio_file_name"]
    raw = RAW / f"{name}.flac"
    output = OUT / f"{name}.npz"
    url = row["audio"][0]["src"]
    if REVISION not in url:
        raise ValueError("dataset revision changed")
    if not raw.exists():
        content = get(url).content
        # Decode before persisting, so errors cannot masquerade as audio.
        sf.read(io.BytesIO(content))
        raw.write_bytes(content)
    if not output.exists():
        audio, rate = sf.read(raw, dtype="float32")
        if rate != 16000 or audio.ndim != 1:
            raise ValueError("unexpected source audio format")
        start = max(0, (len(audio) - 32000) // 2)
        values = audio[start : start + 32000]
        values = np.pad(values, (0, 32000 - len(values)))
        np.savez_compressed(output, audio=values, sample_rate=np.array(rate))
    return {
        "path": str(output),
        "label": row["key"],
        "group": row["speaker_id"],
        "split": split,
        "source_id": name,
        "attack": row["system_id"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    tasks = []
    # Index strata: train/dev have a bonafide prefix. Eval is not label-sorted;
    # preserve the actual sampled eval distribution and report its class counts.
    for split, real, total, per_class in [
        ("train", 2580, 25380, 1000),
        ("validation", 2548, 24844, 200),
        ("test", 7355, 71237, 300),
    ]:
        for lower, upper in [(0, real), (real, total)]:
            # Spread 25-sample blocks throughout speakers and attack systems.
            possible = np.arange(lower, upper - 25, 25)
            for offset in rng.choice(possible, size=per_class // 25, replace=False):
                tasks.append((split, int(offset), 25))
    with ThreadPoolExecutor(max_workers=8) as pool:
        items = [item for result in pool.map(page, tasks) for item in result]
        print("Metadata received:", len(items), flush=True)
        rows = []
        for index, result in enumerate(pool.map(download, items)):
            rows.append(result)
            if (index + 1) % 100 == 0:
                print("Downloaded", index + 1, "/", len(items), flush=True)
    # Validate that official speaker partitions are indeed disjoint.
    from ai_use_detection.training.data import read_manifest, validate_splits

    manifest = OUT / "splits.json"
    manifest.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    validate_splits(read_manifest(manifest))
    summary = {
        "dataset": REPO,
        "revision": REVISION,
        "seed": 42,
        "counts": dict(Counter(r["split"] for r in rows)),
        "class_counts": {
            s: dict(Counter(r["label"] for r in rows if r["split"] == s))
            for s in ("train", "validation", "test")
        },
        "groups": {
            s: sorted({r["group"] for r in rows if r["split"] == s})
            for s in ("train", "validation", "test")
        },
        "preparation": "one center-cropped/padded two-second window per utterance",
    }
    (OUT / "provenance.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
