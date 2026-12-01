"""JSON manifests keep identities/source recordings together across splits."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_manifest(path: str | Path) -> list[dict]:
    """Rows: path to NPZ, label 0/1, group (identity/source), optional split.

    NPZ contains only `faces` (T,96,96,3) RGB [0,1], or `audio` (mono)
    and scalar `sample_rate`. Preprocessing is shared with inference.
    """
    source = Path(path).resolve()
    rows = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("manifest must be a nonempty JSON list")
    seen = set()
    hashes: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("manifest rows must be objects")
        if type(row.get("label")) is not int or row["label"] not in (0, 1):
            raise ValueError("label must be integer 0 or 1")
        if not isinstance(row.get("group"), str) or not row["group"].strip():
            raise ValueError("group is required for leakage prevention")
        if not isinstance(row.get("path"), str) or not row["path"].strip():
            raise ValueError("sample path is required")
        file = (source.parent / row["path"]).resolve()
        if file in seen or not file.is_file() or file.suffix.lower() != ".npz":
            raise ValueError(f"missing, duplicate or non-NPZ sample: {file}")
        seen.add(file)
        fingerprint = hashlib.sha256()
        with np.load(file, allow_pickle=False) as archive:
            for key in sorted(archive.files):
                array = archive[key]
                fingerprint.update(key.encode())
                fingerprint.update(str((array.dtype.str, array.shape)).encode())
                fingerprint.update(array.tobytes(order="C"))
        digest = fingerprint.hexdigest()
        if digest in hashes:
            raise ValueError(f"duplicate sample content: {file} and {hashes[digest]}")
        hashes[digest] = str(file)
        row["path"] = str(file)
        row["sha256"] = digest
    return rows


def split_groups(rows: list[dict], seed: int = 42) -> list[dict]:
    """Deterministic group-disjoint 60/20/20 split; each split needs both classes.

    Reject unsuitable small/imbalanced datasets instead of silently leaking
    identities. Caller can provide a reviewed split manifest instead.
    """
    groups = sorted({row["group"] for row in rows})
    if len(groups) < 5:
        raise ValueError("at least five independent groups are required")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    heldout = max(1, round(len(groups) * 0.2))
    assignments = {}
    for index, group in enumerate(groups):
        split = "test" if index < heldout else "validation" if index < 2 * heldout else "train"
        assignments[group] = split
    result = [{**row, "split": assignments[row["group"]]} for row in rows]
    validate_splits(result)
    return result


def validate_splits(rows: list[dict]) -> None:
    group_splits: dict[str, set] = defaultdict(set)
    classes: dict[str, set] = defaultdict(set)
    for row in rows:
        split = row.get("split")
        if split not in ("train", "validation", "test"):
            raise ValueError("every row needs train/validation/test split")
        group_splits[row["group"]].add(split)
        classes[split].add(row["label"])
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError("group leakage between splits")
    if any(classes[split] != {0, 1} for split in ("train", "validation", "test")):
        raise ValueError("each split must contain both classes; review group assignments")
