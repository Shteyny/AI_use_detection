import json
import wave

import numpy as np
import pytest

pytest.importorskip("cv2")

from ai_use_detection.training.prepare import prepare_manifest


def test_prepare_pcm_into_full_clips(tmp_path):
    path = tmp_path / "input.wav"
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(np.arange(70000, dtype=np.int16).tobytes())
    source = tmp_path / "sources.json"
    source.write_text(json.dumps([{"path": "input.wav", "label": 1, "group": "speaker-1"}]))
    manifest = prepare_manifest(source, tmp_path / "prepared", "audio")
    rows = json.loads(manifest.read_text())
    assert len(rows) == 2
    assert all(row["group"] == "speaker-1" and row["label"] == 1 for row in rows)
    with np.load(manifest.parent / rows[0]["path"]) as clip:
        assert clip["audio"].shape == (32000,)
        assert int(clip["sample_rate"]) == 16000
    with pytest.raises(FileExistsError):
        prepare_manifest(source, tmp_path / "prepared", "audio")
