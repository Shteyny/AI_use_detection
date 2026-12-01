"""Modern TTS pairs with held-out narrators AND generator names."""

import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

from ai_use_detection.audio.io import resample_mono

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/mlaad-tiny"
OUT = ROOT / "data/processed/audio-modern"


def get(url):
    last = None
    for _ in range(4):
        try:
            response = requests.get(url, timeout=40)
            response.raise_for_status()
            return response.content
        except requests.RequestException as error:
            last = error
    raise last


def main():
    metadata = json.loads((RAW / "metadata.json").read_text())
    records, files, revision = metadata["rows"], set(metadata["files"]), metadata["revision"]
    base = f"https://huggingface.co/datasets/mueller91/MLAAD-tiny/resolve/{revision}/"
    for notice in ["LICENSE", "NOTICE_NO_COMMERCIAL_USE.txt", "original/LICENSE", "README.md"]:
        path = RAW / notice.replace("/", "_")
        path.write_bytes(get(base + notice))
    OUT.mkdir(parents=True, exist_ok=True)
    models = sorted({r["model_name"] for r in records})
    rng = np.random.default_rng(20261201)
    rng.shuffle(models)
    train_models, val_models, test_models = set(models[:48]), set(models[48:56]), set(models[56:])
    groups = {
        "train": {"elizabeth_klett", "elliot_miller"},
        "validation": {"mary_ann"},
        "test": {"judy_bieber"},
    }
    tasks = []
    for split, narrators in groups.items():
        systems = (
            train_models
            if split == "train"
            else train_models | val_models
            if split == "validation"
            else test_models
        )
        limit = 8 if split == "train" else 2 if split == "validation" else 10
        for system in sorted(systems):
            for narrator in sorted(narrators):
                available = [
                    r
                    for r in records
                    if r["model_name"] == system
                    and r["narrator"] == narrator
                    and "original/en/" + Path(r["original_file"]).name in files
                ]
                rng.shuffle(available)
                for row in available[:limit]:
                    tasks.extend(
                        [
                            {
                                "source": row["path"].removeprefix("./"),
                                "label": 1,
                                "group": "mlaad:" + narrator,
                                "split": split,
                                "attack": system,
                            },
                            {
                                "source": "original/en/" + Path(row["original_file"]).name,
                                "label": 0,
                                "group": "mlaad:" + narrator,
                                "split": split,
                                "attack": "bonafide",
                            },
                        ]
                    )
    # One original can be paired to several systems; never duplicate it as training weight.
    tasks = list({(t["source"], t["split"]): t for t in tasks}.values())

    def prepare(task):
        source_id = __import__("hashlib").sha256(task["source"].encode()).hexdigest()[:20]
        raw = RAW / (source_id + ".wav")
        output = OUT / (source_id + ".npz")
        if not raw.exists():
            content = get(base + task["source"])
            sf.read(io.BytesIO(content))
            raw.write_bytes(content)
        if not output.exists():
            audio, rate = sf.read(raw, dtype="float32")
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            audio = resample_mono(audio, int(rate), 16000)
            start = max(0, (len(audio) - 32000) // 2)
            audio = audio[start : start + 32000]
            np.savez_compressed(
                output,
                audio=np.pad(audio, (0, 32000 - len(audio))).astype(np.float32),
                sample_rate=np.array(16000),
            )
        return {**task, "path": str(output), "source_id": source_id, "language": "en"}

    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, row in enumerate(pool.map(prepare, tasks)):
            rows.append(row)
            if index % 100 == 0:
                print("Modern audio", index, "/", len(tasks), flush=True)
    # Old test is retained as a named regression benchmark, not reused for training.
    asv = json.loads((ROOT / "data/processed/asvspoof-demo/splits.json").read_text())
    combined = [r for r in asv if r["split"] != "test"] + rows
    manifest = OUT / "splits.json"
    manifest.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    from ai_use_detection.training.data import read_manifest, validate_splits

    validate_splits(read_manifest(manifest))
    provenance = {
        "dataset": "mueller91/MLAAD-tiny",
        "revision": revision,
        "train_generators": sorted(train_models),
        "validation_extra_generators": sorted(val_models),
        "held_out_generators": sorted(test_models),
        "narrators": {s: sorted(g) for s, g in groups.items()},
        "counts": {
            s: dict(Counter(r["label"] for r in combined if r["split"] == s)) for s in groups
        },
        "limitations": "Four original narrators; upstream encoder pretraining overlap unknown",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    main()
