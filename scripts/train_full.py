"""Resumable M4 training. Warm up on existing crops while FF++ is being expanded."""

import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn

from ai_use_detection.models.temporal import TemporalDetector, inputs
from scripts.finetune_video import DEVICE, backbone
from scripts.full_data import ROOT, target
from scripts.prepare_ff23 import CACHE, manifest

OUT = Path("checkpoints/temporal")
EPOCHS = 15
BATCH = 8


def save(path, data):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def read(path):
    data = np.load(path, allow_pickle=False)
    return data.astype(np.float32) / 255 if data.dtype == np.uint8 else data


def pairs(rows, initial=False):
    items = {}
    for row in rows:
        path = CACHE / (row["path"] + ".npy") if initial else target(row)
        if not path.exists() or path.stat().st_size < 1024:
            continue
        group = row["group"] if initial else row["source"]
        entry = items.setdefault(group, {})
        entry[row["method"] if row["label"] else "real"] = path
    return [
        (g, entry["real"], sorted(p for k, p in entry.items() if k != "real"))
        for g, entry in items.items()
        if "real" in entry and len(entry) > 1
    ]


def sample_pair(real, fake, rng):
    a, b = read(real), read(fake)
    i = rng.randrange(min(len(a), len(b)))
    clips = np.stack([a[i], b[i]])
    if rng.random() < 0.5:
        clips = clips[:, :, :, ::-1]
    if rng.random() < 0.5:
        clips = np.clip(clips * rng.uniform(0.8, 1.15) + rng.uniform(-0.06, 0.06), 0, 1)
    if rng.random() < 0.35:
        size = rng.choice([56, 72, 80])
        clips = np.array(
            [
                [
                    cv2.resize(
                        cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA), (96, 96)
                    )
                    for frame in clip
                ]
                for clip in clips
            ]
        )
    if rng.random() < 0.3:
        quality = rng.randint(50, 90)
        clips = (
            np.array(
                [
                    [
                        cv2.imdecode(
                            cv2.imencode(
                                ".jpg",
                                np.rint(frame * 255).astype(np.uint8),
                                [cv2.IMWRITE_JPEG_QUALITY, quality],
                            )[1],
                            1,
                        )
                        for frame in clip
                    ]
                    for clip in clips
                ],
                dtype=np.float32,
            )
            / 255
        )
    return clips


def epoch(model, optimizer, rows, number):
    rng = random.Random(3100 + number)
    rng.shuffle(rows)
    model.train()
    # Freeze BatchNorm statistics so small, correlated pairs do not shift them.
    model.encoder.eval()
    total = 0.0
    for i in range(0, len(rows), BATCH):
        examples = [
            sample_pair(real, fakes[(int(group) + number) % len(fakes)], rng)
            for group, real, fakes in rows[i : i + BATCH]
        ]
        optimizer.zero_grad(set_to_none=True)
        scores = model(*inputs(np.concatenate(examples), DEVICE)).reshape(-1, 2)
        loss = (
            nn.functional.softplus(scores[:, 0])
            + nn.functional.softplus(-scores[:, 1])
            + 0.5 * nn.functional.softplus(scores[:, 0] - scores[:, 1])
        ).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2)
        optimizer.step()
        total += loss.item() * len(examples)
        if i % 80 == 0:
            print(
                "step",
                number,
                i + len(examples),
                "/",
                len(rows),
                "loss",
                round(loss.item(), 4),
                flush=True,
            )
    return total / len(rows)


@torch.no_grad()
def scores_for(model, rows):
    model.eval()
    result = []
    for row in rows:
        clips = read(target(row))
        value = (
            float(np.median(model(*inputs(clips, DEVICE)).cpu().numpy()))
            if len(clips) >= 3
            else None
        )
        result.append(dict(**row, logit=value))
    return result


def validate(model, rows):
    valid = [r for r in scores_for(model, rows) if r["logit"] is not None]
    logits = np.array([r["logit"] for r in valid])
    y = np.array([r["label"] for r in valid])
    calibration = LogisticRegression(class_weight="balanced").fit(logits[:, None], y)
    return dict(
        auc=float(roc_auc_score(y, logits)),
        scale=float(calibration.coef_[0, 0]),
        bias=float(calibration.intercept_[0]),
        usable=len(valid),
    )


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    torch.manual_seed(741)
    model = TemporalDetector()
    model.encoder.load_state_dict(backbone().features.state_dict())
    model.encoder[:6].requires_grad_(False)
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(
        [
            dict(params=model.encoder[6:].parameters(), lr=7e-5),
            dict(
                params=[v for k, v in model.named_parameters() if not k.startswith("encoder.")],
                lr=6e-4,
            ),
        ],
        weight_decay=0.01,
    )
    checkpoint = OUT / "resume.pt"
    previous = -3
    best = -1
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        previous = state["epoch"]
        best = state["best"]
    print("Device", DEVICE, "resume", previous, flush=True)
    rows = json.loads((ROOT / "manifest.json").read_text())
    warm = pairs([r for r in manifest() if r["split"] == "train"], True)
    ua = pairs([r for r in manifest() if r["method"] == "UADFV"], True)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    for number in range(previous + 1, EPOCHS):
        if number < 0:
            dataset = warm.copy()
        else:
            if number == 0 or number == previous + 1:
                while True:
                    count = sum(target(r).exists() for r in rows)
                    if count == len(rows):
                        break
                    print("Prepared", count, "/", len(rows), flush=True)
                    pid = int((ROOT / "prepare.pid").read_text())
                    os.kill(pid, 0)
                    time.sleep(30)
                full = pairs(train) + ua
            dataset = full.copy()
        torch.manual_seed(741 + number)
        start = time.monotonic()
        loss = epoch(model, optimizer, dataset, number)
        stats = dict(epoch=number, pairs=len(dataset), loss=loss)
        if number >= 0:
            metrics = validate(model, val)
            stats.update(metrics)
            if metrics["auc"] > best:
                best = metrics["auc"]
                save(OUT / "best.pt", model.state_dict())
                config = dict(
                    version=1, kind="video", weights="best.pt", aggregation="track_median", **stats
                )
                temp = OUT / "video.json.tmp"
                temp.write_text(json.dumps(config, indent=2))
                temp.replace(OUT / "video.json")
        stats["seconds"] = round(time.monotonic() - start, 1)
        save(
            checkpoint,
            dict(
                epoch=number, best=best, model=model.state_dict(), optimizer=optimizer.state_dict()
            ),
        )
        print("saved", stats, flush=True)
        with (OUT / "epochs.jsonl").open("a") as log:
            print(json.dumps(stats), file=log)
    model.load_state_dict(torch.load(OUT / "best.pt", map_location="cpu", weights_only=True))
    from scripts.evaluate_full import evaluate

    evaluate(model, [r for r in rows if r["split"] == "test"])


if __name__ == "__main__":
    main()
