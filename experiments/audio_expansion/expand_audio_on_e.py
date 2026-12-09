"""Download a bounded, verified real-speech reference pool to E:.

This is a separate reference corpus, never an automatic replacement of training
data: source/domain effects must be checked before combining it with fake speech.
"""

import argparse
import hashlib
import io
import json
import shutil
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

ARCHIVES = {
    "dev-clean": "42e2234ba48799c1f50f24a7926300a1",
    "dev-other": "c8d0bcc9cca99d4f8b62fcc847357931",
    "test-clean": "32fa31d27d2e1cad72775fee3f4849a9",
    "test-other": "fb5a50374b501bb3bac4815ee91d3135",
}
BASE_URL = "https://openslr.trmal.net/resources/12/"
MAX_ARCHIVE = 512 * 1024**2
RESERVE = 1024**3


def checksum(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def require_space(root, amount=0):
    if shutil.disk_usage(root).free < RESERVE + amount:
        raise RuntimeError(
            "Less than 1 GiB safety reserve remains; stopped without deleting data."
        )


def download(name, expected, folder, session):
    target = folder / (name + ".tar.gz")
    if target.exists():
        if checksum(target) != expected:
            raise RuntimeError(
                f"Checksum mismatch: {target}. Existing file preserved for inspection."
            )
        return target
    partial = target.with_suffix(target.suffix + ".part")
    url = BASE_URL + target.name
    last = None
    for attempt in range(3):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > MAX_ARCHIVE:
                raise RuntimeError("Partial download exceeds permitted size")
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with session.get(
                url, headers=headers, stream=True, timeout=(15, 60)
            ) as response:
                response.raise_for_status()
                append = offset > 0 and response.status_code == 206
                if response.status_code == 206 and not response.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {offset}-"):
                    raise RuntimeError(
                        "Unexpected HTTP range; refusing to corrupt partial file"
                    )
                if not append:
                    offset = 0
                content_length = response.headers.get("Content-Length")
                if content_length and offset + int(content_length) > MAX_ARCHIVE:
                    raise RuntimeError("Remote file exceeds 512 MiB limit")
                print(
                    "Downloading",
                    name,
                    "starting at",
                    offset // 1024**2,
                    "MiB",
                    flush=True,
                )
                require_space(folder, 8 * 1024**2)
                with partial.open("ab" if append else "wb") as handle:
                    progress = offset
                    for block in response.iter_content(1024**2):
                        if not block:
                            continue
                        offset += len(block)
                        if offset > MAX_ARCHIVE:
                            raise RuntimeError("Download exceeds 512 MiB limit")
                        require_space(folder, len(block))
                        handle.write(block)
                        if offset - progress >= 32 * 1024**2:
                            print(name, offset // 1024**2, "MiB", flush=True)
                            progress = offset
            if checksum(partial) != expected:
                raise RuntimeError(f"MD5 mismatch: {partial}; no extraction performed")
            partial.replace(target)
            return target
        except requests.RequestException as error:
            last = error
            print("Network error; partial file kept. Retry", attempt + 1, flush=True)
            time.sleep(min(2**attempt, 4))
    raise RuntimeError("Download failed; rerun the same command to resume") from last


def split_for(speaker, corpus):
    if corpus.startswith("test-"):
        return "test"
    bucket = (
        int(hashlib.sha256(("AIUse-42:" + speaker).encode()).hexdigest()[:8], 16) % 5
    )
    return "validation" if bucket == 0 else "train"


def prepare_audio(blob, seconds=6):
    audio, rate = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    if rate != 16000:
        raise ValueError("Unexpected sample rate; no unverified resampling performed")
    audio = audio.mean(axis=1)
    size = rate * seconds
    if len(audio) < size or not np.isfinite(audio).all():
        return None
    start = (len(audio) - size) // 2
    audio = audio[start : start + size]
    if np.sqrt(np.mean(audio**2)) < 1e-4:
        return None
    return audio


def self_test():
    assert split_for("123", "dev-clean") == split_for("123", "dev-other")
    assert split_for("123", "test-clean") == "test"
    buf = io.BytesIO()
    sf.write(buf, np.zeros((32000, 1)), 16000, format="FLAC")
    assert prepare_audio(buf.getvalue()) is None
    buf = io.BytesIO()
    sf.write(buf, np.ones(96000, dtype="float32") * 0.1, 16000, format="FLAC")
    assert prepare_audio(buf.getvalue()).shape == (96000,)
    print("Offline checks passed. No downloads or writes to E: performed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("E:/AIUseData/librispeech-reference")
    )
    parser.add_argument("--per-speaker", type=int, default=12)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not 1 <= args.per_speaker <= 20:
        parser.error("--per-speaker must be between 1 and 20")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    require_space(root, 512 * 1024**2)
    raw = root / "archives"
    processed = root / "processed"
    notices = root / "notices"
    for folder in (raw, processed, notices):
        folder.mkdir(exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "AIUseDetectionResearch/1.0"
    rows = []
    seen = set()
    counts = Counter()
    speaker_splits = {}
    processed_bytes = sum(p.stat().st_size for p in processed.glob("*.npz"))
    for corpus, expected in ARCHIVES.items():
        archive = download(corpus, expected, raw, session)
        with tarfile.open(archive, "r:gz") as handle:
            for member in handle:
                if not member.isfile():
                    continue
                filename = Path(member.name).name
                if (
                    filename.upper()
                    in ("LICENSE.TXT", "NOTICE.TXT", "README.TXT", "SPEAKERS.TXT")
                    and member.size < 2 * 1024**2
                ):
                    stream = handle.extractfile(member)
                    if stream is not None:
                        (notices / (corpus + "-" + filename)).write_bytes(stream.read())
                if not filename.endswith(".flac") or member.size > 8 * 1024**2:
                    continue
                speaker = filename.split("-")[0]
                if not speaker.isdigit() or counts[speaker] >= args.per_speaker:
                    continue
                split = split_for(speaker, corpus)
                if speaker in speaker_splits and speaker_splits[speaker] != split:
                    raise RuntimeError("Speaker overlap in official archive partitions")
                stream = handle.extractfile(member)
                if stream is None:
                    continue
                blob = stream.read()
                audio = prepare_audio(blob)
                if audio is None:
                    continue
                digest = hashlib.sha256(audio.tobytes()).hexdigest()
                if digest in seen:
                    continue
                require_space(root, 2 * 1024**2)
                if processed_bytes > 1024**3:
                    raise RuntimeError(
                        "Processed corpus limit 1 GiB reached; existing results preserved"
                    )
                output = processed / (Path(filename).stem + ".npz")
                previous_size = output.stat().st_size if output.exists() else 0
                np.savez_compressed(output, audio=audio, sample_rate=np.array(16000))
                processed_bytes += output.stat().st_size - previous_size
                counts[speaker] += 1
                seen.add(digest)
                speaker_splits[speaker] = split
                rows.append(
                    {
                        "path": str(output),
                        "label": 0,
                        "group": "librispeech:" + speaker,
                        "split": split,
                        "source_id": Path(filename).stem,
                        "language": "en",
                        "corpus": corpus,
                        "source_member": member.name,
                        "audio_sha256": digest,
                        "source_sha256": hashlib.sha256(blob).hexdigest(),
                        "duration_s": 6,
                        "license": "CC-BY-4.0",
                        "use": "reference_pool_pending_domain_audit",
                    }
                )
                if len(rows) % 100 == 0:
                    print(
                        "Prepared",
                        len(rows),
                        "clips;",
                        len(counts),
                        "speakers",
                        flush=True,
                    )
        (root / "manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    report = {
        "clips": len(rows),
        "speakers": len(counts),
        "split_clips": dict(Counter(r["split"] for r in rows)),
        "source": "https://www.openslr.org/12/",
        "archives_md5": ARCHIVES,
        "language": "en",
        "label": "LIVE only",
        "duration_s": 6,
        "license": "CC-BY-4.0",
        "attribution": "Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur; LibriSpeech, ICASSP 2015",
        "limitations": "Extra reference pool, not a balanced anti-spoofing benchmark. Encoder pretraining overlap is possible. No automatic training, merging or app replacement.",
    }
    (root / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2), flush=True)
    print("Completed. Data:", root, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(type(error).__name__ + ": " + str(error), file=sys.stderr)
        sys.exit(1)
