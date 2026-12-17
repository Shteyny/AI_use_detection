"""Fine-tune the last EfficientNet stages on disjoint source pairs."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn
from torchvision.models import efficientnet_b0

from scripts.prepare_ff23 import CACHE, manifest

DEVICE = (
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)
OUT = Path("checkpoints/ff23")
torch.set_num_threads(4)


def backbone():
    model = efficientnet_b0(weights=None)
    model.load_state_dict(
        torch.load("checkpoints/efficientnet_b0.pth", map_location="cpu", weights_only=True)
    )
    return model.eval()


@torch.no_grad()
def cache_features():
    encoder = backbone().features[:7].to(DEVICE)
    start = time.monotonic()
    for i, row in enumerate(manifest()):
        path = CACHE / (row["path"] + ".npy")
        dest = path.with_suffix(".pt")
        if row["split"] == "test" or dest.exists():
            continue
        samples = np.load(path)
        if not len(samples):
            continue
        batch = torch.from_numpy(samples).flatten(0, 1).permute(0, 3, 1, 2)
        batch = nn.functional.interpolate(
            batch, size=(224, 224), mode="bilinear", align_corners=False, antialias=True
        )
        batch = (batch - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        features = encoder(batch.to(DEVICE)).cpu()
        torch.save(features.unflatten(0, (-1, 4)), dest)
        if i % 10 == 0:
            print(DEVICE, i, features.shape, round(time.monotonic() - start, 1), flush=True)


def load_data(split):
    clips, labels, groups = [], [], []
    for row in manifest():
        if row["split"] != split:
            continue
        path = CACHE / (row["path"] + ".pt")
        if not path.exists():
            if not len(np.load(path.with_suffix(".npy"))):
                continue
            raise FileNotFoundError(path)
        features = torch.load(path, weights_only=True, map_location="cpu")
        clips.append(features)
        labels.extend([row["label"]] * len(features))
        groups.extend([row["group"]] * len(features))
    return torch.cat(clips), torch.tensor(labels, dtype=torch.float32), np.array(groups)


def encode(tail, batch):
    features = tail(batch.flatten(0, 1)).flatten(2)
    spatial = torch.cat([features.mean(2), features.std(2, unbiased=False)], 1).reshape(
        len(batch), 4, -1
    )
    return torch.cat([spatial.mean(1), spatial.std(1, unbiased=False)], 1)


def fit():
    start = time.monotonic()
    torch.manual_seed(42)
    model = backbone()
    tail = model.features[7:].to(DEVICE).eval()
    head = nn.Linear(5120, 1).to(DEVICE)
    x, y, g = load_data("train")
    val, truth, groups = load_data("val")
    print("training", len(x), "validation", len(val), flush=True)
    optimizer = torch.optim.AdamW(
        [dict(params=tail.parameters(), lr=0.00015), dict(params=head.parameters(), lr=0.002)],
        weight_decay=0.01,
    )
    loss_fn = nn.BCEWithLogitsLoss()
    best = -1
    y_np = y.numpy()
    pairs = []
    for group in np.unique(g):
        real = np.flatnonzero((g == group) & (y_np == 0))
        fake = np.flatnonzero((g == group) & (y_np == 1))
        pairs.extend(zip(real, fake))
    pairs = torch.tensor(pairs)
    val_masks = [
        (groups == group) & (truth.numpy() == label)
        for group in np.unique(groups)
        for label in [0, 1]
    ]
    val_masks = [mask for mask in val_masks if mask.any()]
    targets = np.array([truth.numpy()[mask][0] for mask in val_masks])
    OUT.mkdir(exist_ok=True)
    for epoch in range(12):
        # Keep pretrained BN statistics fixed on small batches.
        for batch in torch.randperm(len(pairs)).split(12):
            ids = pairs[batch].flatten()
            optimizer.zero_grad()
            vectors = encode(tail, x[ids].to(DEVICE))
            logits = head(nn.functional.dropout(vectors, 0.25, training=True)).flatten()
            loss = (
                loss_fn(logits, y[ids].to(DEVICE))
                + nn.functional.softplus(logits[::2] - logits[1::2]).mean()
            )
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            pred = torch.cat(
                [head(encode(tail, v.to(DEVICE))).flatten().cpu() for v in val.split(24)]
            )
            scores = np.array([np.median(pred.numpy()[mask]) for mask in val_masks])
            auc = roc_auc_score(targets, scores)
            loss = loss_fn(pred, truth).item()
            print("validation AUC", auc, flush=True)
            print(
                epoch,
                round(loss, 4),
                round(float(((pred > 0) == truth).float().mean()), 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
            if auc > best:
                best = auc
                calibration = LogisticRegression().fit(scores[:, None], targets)
                slope = calibration.coef_[0, 0]
                bias = calibration.intercept_[0]
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, OUT / "encoder.pth")
                np.savez_compressed(
                    OUT / "head.npz",
                    mean=np.zeros(5120),
                    scale=np.ones(5120),
                    coef=head.weight[0].cpu().numpy() * slope,
                    intercept=head.bias.cpu().numpy() * slope + bias,
                )
                config = dict(
                    kind="video",
                    version=1,
                    encoder_path="encoder.pth",
                    head_path="head.npz",
                    aggregation="track_median",
                    epoch=epoch + 1,
                    training_samples=len(pairs) * 2,
                    validation_auc=float(auc),
                    validation_loss=loss,
                )
                (OUT / "video-ff23.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    cache_features()
    fit()
