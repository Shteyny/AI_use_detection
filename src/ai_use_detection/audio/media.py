"""Decode common audio formats and video soundtracks with a bounded sample budget."""

from pathlib import Path

import av
import numpy as np


def read_media_audio(path: str | Path, max_seconds: float = 600) -> tuple[np.ndarray, int]:
    if not np.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("Лимит длительности должен быть положительным")
    limit = int(max_seconds * 16000)
    chunks, count = [], 0
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return np.empty(0, dtype=np.float32), 16000
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        for frame in container.decode(audio=0):
            for converted in resampler.resample(frame):
                values = converted.to_ndarray().reshape(-1)[: limit - count]
                chunks.append(values.copy())
                count += len(values)
                if count >= limit:
                    return np.concatenate(chunks), 16000
        for converted in resampler.resample(None):
            values = converted.to_ndarray().reshape(-1)[: limit - count]
            if len(values):
                chunks.append(values.copy())
                count += len(values)
    return (np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)), 16000
