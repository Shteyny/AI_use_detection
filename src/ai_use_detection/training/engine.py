"""CPU experiment runner with validation selection and separate held-out evaluation."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ai_use_detection.evaluation.metrics import binary_metrics
from ai_use_detection.models.inference import audio_input, checkpoint_metadata, video_input
from ai_use_detection.models.networks import build_network
from ai_use_detection.training.data import read_manifest, validate_splits


class MediaDataset(Dataset):
    def __init__(self, rows: list[dict], kind: str, cache: bool = False) -> None:
        self.rows, self.kind = rows, kind
        self.cache = {} if cache else None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        if self.cache is not None and index in self.cache:
            return self.cache[index]
        row = self.rows[index]
        with np.load(row["path"], allow_pickle=False) as sample:
            if self.kind == "video":
                values = video_input(sample["faces"])
                # Match the serving window. Long clips should be prepared as separate samples.
                if values.shape[0] != 16:
                    raise ValueError("video training clips must contain exactly 16 faces")
            else:
                values = audio_input(sample["audio"], int(sample["sample_rate"]))
        result = torch.from_numpy(values).float(), row["label"]
        if self.cache is not None:
            self.cache[index] = result
        return result


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        if not np.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be finite and nonnegative")
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probability = logits.log_softmax(dim=1).gather(1, targets[:, None]).squeeze(1)
        return (-((1 - log_probability.exp()) ** self.gamma) * log_probability).mean()


def train(
    manifest: str | Path,
    kind: str,
    output: str | Path,
    epochs: int = 10,
    seed: int = 42,
    loss: str = "cross_entropy",
    weighted_sampler: bool = False,
    batch_size: int = 1,
    cache_features: bool = False,
    cpu_threads: int = 4,
) -> dict:
    if epochs <= 0 or loss not in ("cross_entropy", "focal"):
        raise ValueError("epochs must be positive and loss must be cross_entropy or focal")
    if batch_size < 1 or cpu_threads < 1:
        raise ValueError("batch_size and cpu_threads must be positive")
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint: {destination}")
    torch.set_num_threads(cpu_threads)
    rows = read_manifest(manifest)
    validate_splits(rows)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = build_network(kind)
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    # batch_size=1 accommodates variable audio duration without hidden padding effects.
    sampler = None
    if weighted_sampler:
        counts = np.bincount([r["label"] for r in training], minlength=2)
        weights = [1.0 / counts[r["label"]] for r in training]
        sampler = WeightedRandomSampler(weights, len(training), replacement=True)
    loader = DataLoader(
        MediaDataset(training, kind, cache_features),
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
    )
    validation_loader = DataLoader(
        MediaDataset(validation, kind, cache_features), batch_size=batch_size
    )
    criterion = FocalLoss() if loss == "focal" else nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_loss, best_state, history = float("inf"), None, []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for values, target in loader:
            optimizer.zero_grad()
            error = criterion(model(values), target)
            if not torch.isfinite(error):
                raise ValueError("nonfinite training loss")
            error.backward()
            optimizer.step()
            total += error.item() * len(target)
        model.eval()
        validation_loss = 0.0
        with torch.inference_mode():
            for values, target in validation_loader:
                validation_loss += nn.functional.cross_entropy(model(values), target).item() * len(
                    target
                )
        validation_loss /= len(validation)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": total / len(training),
                "validation_loss": validation_loss,
            }
        )
        print(
            f"Epoch {epoch + 1}/{epochs}: train={total / len(training):.4f} "
            f"validation={validation_loss:.4f}",
            flush=True,
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    payload = {
        "metadata": checkpoint_metadata(kind),
        "state_dict": best_state,
        "training_samples": len(training),
        "seed": seed,
        "loss": loss,
        "weighted_sampler": weighted_sampler,
        "history": history,
        "batch_size": batch_size,
        "training_hashes": [r["sha256"] for r in training + validation],
        "training_groups": sorted({r["group"] for r in training + validation}),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint: {destination}")
    torch.save(payload, destination)
    return {"checkpoint": str(destination), "history": history}


def evaluate(manifest: str | Path, checkpoint: str | Path, output: str | Path) -> dict:
    rows = read_manifest(manifest)
    validate_splits(rows)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    kind = payload["metadata"]["kind"]
    from ai_use_detection.models.inference import CheckpointClassifier

    classifier = CheckpointClassifier(checkpoint, kind)
    test = [row for row in rows if row["split"] == "test"]
    used_hashes, used_groups = set(payload["training_hashes"]), set(payload["training_groups"])
    if any(row["sha256"] in used_hashes or row["group"] in used_groups for row in test):
        raise ValueError("test data overlaps checkpoint training or validation data")
    scores = []
    with torch.inference_mode():
        for values, _ in DataLoader(MediaDataset(test, kind), batch_size=1):
            scores.append(float(classifier.model(values).softmax(dim=1)[0, 1]))
    metrics = binary_metrics([r["label"] for r in test], scores)
    reviews = [
        {
            "path": row["path"],
            "label": row["label"],
            "score": score,
            "error": "false_positive" if row["label"] == 0 else "false_negative",
        }
        for row, score in zip(test, scores, strict=True)
        if (score >= 0.5) != bool(row["label"])
    ]
    report = {
        "kind": kind,
        "metrics": metrics,
        "errors": reviews,
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "test_samples": [{"sha256": r["sha256"], "group": r["group"]} for r in test],
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report
