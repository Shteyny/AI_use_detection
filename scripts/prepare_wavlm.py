"""Install the public encoder used by the expanded audio experiment."""

import hashlib
import os
from pathlib import Path

REVISION = "4c66d4806a428f2e922ccfa1a962776e232d487b"
WEIGHTS_SHA256 = "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51"
FILES = ("config.json", "preprocessor_config.json", "pytorch_model.bin")


def encoder_dir(root):
    return Path(os.getenv("AI_USE_WAVLM_PATH", root / "checkpoints" / "wavlm-base-plus"))


def verified(directory):
    if not all((directory / filename).is_file() for filename in FILES):
        return False
    checksum = hashlib.sha256()
    with (directory / FILES[-1]).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest() == WEIGHTS_SHA256


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    target = encoder_dir(Path(__file__).resolve().parents[1])
    if not verified(target):
        snapshot_download(
            "microsoft/wavlm-base-plus",
            revision=REVISION,
            allow_patterns=list(FILES),
            local_dir=target,
            force_download=True,
        )
        if not verified(target):
            raise ValueError("WavLM weights checksum mismatch")
    print(f"WavLM Base Plus ready: {target}")
