import json

import numpy as np
import pytest

from ai_use_detection.training.data import read_manifest, split_groups, validate_splits


def test_group_split_is_reproducible_disjoint_and_has_both_classes():
    rows = [{"group": str(group), "label": label} for group in range(10) for label in (0, 1)]
    first = split_groups(rows)
    assert first == split_groups(rows)
    validate_splits(first)
    for group in range(10):
        assert len({r["split"] for r in first if r["group"] == str(group)}) == 1
    assert all("split" not in r for r in rows)


def test_leakage_and_missing_class_rejected():
    rows = [
        {"group": f"{split}-{label}", "label": label, "split": split}
        for split in ("train", "validation", "test")
        for label in (0, 1)
    ]
    validate_splits(rows)
    rows[-1]["group"] = rows[0]["group"]
    with pytest.raises(ValueError, match="leakage"):
        validate_splits(rows)
    with pytest.raises(ValueError):
        split_groups([{"group": "only", "label": 0}])


def test_manifest_duplicate_content_and_paths(tmp_path):
    np.savez(tmp_path / "a.npz", audio=np.arange(8.0))
    (tmp_path / "b.npz").write_bytes((tmp_path / "a.npz").read_bytes())
    path = tmp_path / "manifest.json"
    rows = [{"path": f"{name}.npz", "label": 0, "group": name} for name in ("a", "b")]
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="duplicate sample content"):
        read_manifest(path)
    path.write_text(json.dumps(rows[:1]))
    result = read_manifest(path)
    assert result[0]["sha256"]
    assert result[0]["path"] == str((tmp_path / "a.npz").resolve())
