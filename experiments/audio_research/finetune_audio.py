"""Fine tune the final two WavLM blocks, with validation-only selection."""

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from transformers import AutoFeatureExtractor, AutoModel

ROOT = Path(os.environ.get("AI_USE_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path(
    os.environ.get("AI_USE_TRAINING_OUTPUT", ROOT / "reports/audio-research")
) / os.getenv("AUDIO_RUN_NAME", "finetune")
OUT.mkdir(parents=True, exist_ok=True)
ENCODER = os.environ.get("AI_USE_WAVLM_PATH", str(ROOT / "checkpoints/wavlm-base-plus"))
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(4)
if not torch.cuda.is_available():
    raise RuntimeError("GPU required for this experiment")
rows = json.loads((OUT.parent / "splits.json").read_text())
rows = [r for r in rows if r["split"] != "test"]
processor = AutoFeatureExtractor.from_pretrained(ENCODER, local_files_only=True)
signals = []
for i, row in enumerate(rows):
    with np.load(row["path"], allow_pickle=False) as data:
        assert int(data["sample_rate"]) == 16000
        signal = data["audio"]
        assert signal.shape == (32000,) and np.isfinite(signal).all()
        signals.append(
            processor(signal, sampling_rate=16000, return_tensors="pt")["input_values"][
                0
            ]
        )
    if i % 500 == 0:
        print("Loaded", i, "/", len(rows), flush=True)
signals = torch.stack(signals)
labels = torch.tensor([r["label"] for r in rows], dtype=torch.float32)
train_mask = torch.tensor([r["split"] == "train" for r in rows])
val_mask = ~train_mask
domains = np.array([r["group"].startswith("mlaad:") for r in rows])
group = [
    f"{r['group'].startswith('mlaad:')}:{r['label']}"
    for r in rows
    if r["split"] == "train"
]
from collections import Counter

counts = Counter(group)
weights = torch.tensor([1 / counts[g] for g in group], dtype=torch.double)
loader = DataLoader(
    TensorDataset(signals[train_mask], labels[train_mask]),
    batch_size=4,
    sampler=WeightedRandomSampler(weights, len(weights), replacement=True),
    pin_memory=True,
)
validation = DataLoader(
    TensorDataset(signals[val_mask], labels[val_mask]), batch_size=8, pin_memory=True
)


class FineTunedAudio(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            ENCODER, local_files_only=True, trust_remote_code=False
        )
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.encoder.encoder.layers[
            -int(os.getenv("AUDIO_TRAIN_LAYERS", "2")) :
        ].parameters():
            p.requires_grad = True
        self.head = nn.Sequential(
            nn.LayerNorm(6144),
            nn.Linear(6144, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        states = self.encoder(x, output_hidden_states=True).hidden_states
        pooled = torch.cat(
            [
                v
                for i in [1, 3, 6, 12]
                for v in [states[i].mean(1), states[i].std(1, unbiased=False)]
            ],
            dim=1,
        )
        return self.head(pooled).squeeze(1)


def metrics(y, pred):
    tp = np.sum((y == 1) & pred)
    tn = np.sum((y == 0) & ~pred)
    fp = np.sum((y == 0) & pred)
    fn = np.sum((y == 1) & ~pred)
    return {
        "recall": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(2 * tp / (2 * tp + fp + fn)),
    }


def select_threshold(scores):
    truth = labels[val_mask].numpy()
    domain = domains[val_mask.numpy()]
    best = None
    for t in np.unique(np.r_[0.5, np.quantile(scores, np.linspace(0, 1, 201))]):
        pred = scores >= t
        parts = {
            name: metrics(truth[mask], pred[mask])
            for name, mask in [("asvspoof", ~domain), ("modern", domain)]
        }
        worst = min(v for p in parts.values() for v in p.values())
        key = (worst, np.mean([v for p in parts.values() for v in p.values()]))
        if best is None or key > best[0]:
            best = (key, float(t), parts)
    return best


def main():
    model = FineTunedAudio().cuda()
    model.encoder.eval()
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.encoder.parameters() if p.requires_grad],
                "lr": float(os.getenv("AUDIO_ENCODER_LR", "1e-5")),
            },
            {
                "params": model.head.parameters(),
                "lr": float(os.getenv("AUDIO_HEAD_LR", "3e-4")),
            },
        ],
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda")
    best = -1
    no_improvement = 0
    records = []
    epochs = 10
    total_steps = epochs * math.ceil(len(loader) / 4)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min(1.0, (step + 1) / 50)
            * 0.5
            * (1 + math.cos(math.pi * min(step, total_steps) / total_steps))
        ),
    )
    for epoch in range(epochs):
        started = time.perf_counter()
        model.head.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for step, (audio, truth) in enumerate(loader):
            audio, truth = audio.cuda(non_blocking=True), truth.cuda(non_blocking=True)
            if os.getenv("AUDIO_AUGMENT") == "1":
                # Identical random augmentation distribution for both classes/domains.
                n = int(audio.shape[1] * random.uniform(0.9, 1.1))
                audio = nn.functional.interpolate(
                    audio[:, None], size=n, mode="linear", align_corners=False
                )[:, 0]
                if n < 32000:
                    audio = nn.functional.pad(audio, (0, 32000 - n))
                else:
                    audio = audio[:, (n - 32000) // 2 : (n - 32000) // 2 + 32000]
                spectrum = torch.fft.rfft(audio)
                cutoff = random.uniform(2500, 7900)
                spectrum[:, int(cutoff / 8000 * spectrum.shape[1]) :] = 0
                audio = torch.fft.irfft(spectrum, n=32000)
                noise = torch.randn_like(audio)
                rms = audio.square().mean(1, keepdim=True).sqrt()
                audio = audio + noise * rms * 10 ** (-random.uniform(20, 40) / 20)
                audio = (audio - audio.mean(1, keepdim=True)) / (
                    audio.var(1, keepdim=True, unbiased=False) + 1e-7
                ).sqrt()
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(audio)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits.float(), truth
                )
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            scaler.scale(loss / 4).backward()
            losses.append(float(loss.detach()))
            if (step + 1) % 4 == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                schedule.step()
            if step % 100 == 0:
                print(
                    "Epoch",
                    epoch + 1,
                    "batch",
                    step,
                    "/",
                    len(loader),
                    "loss",
                    np.mean(losses[-100:]),
                    flush=True,
                )
        model.head.eval()
        scores = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for audio, _ in validation:
                scores.extend(torch.sigmoid(model(audio.cuda()).float()).cpu().tolist())
        key, threshold, parts = select_threshold(np.array(scores))
        record = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "objective": key[0],
            "threshold": threshold,
            "validation": parts,
            "seconds": time.perf_counter() - started,
        }
        records.append(record)
        print(json.dumps(record), flush=True)
        if key[0] > best:
            best = key[0]
            no_improvement = 0
            names = {name for name, p in model.named_parameters() if p.requires_grad}
            state = {
                name: p.detach().cpu()
                for name, p in model.state_dict().items()
                if name in names
            }
            torch.save(state, OUT / "best_weights.pt")
            (OUT / "best_validation.json").write_text(json.dumps(record, indent=2))
            np.savez_compressed(
                OUT / "validation_predictions.npz",
                scores=np.array(scores),
                truth=labels[val_mask].numpy(),
            )
        else:
            no_improvement += 1
        (OUT / "training_history.json").write_text(json.dumps(records, indent=2))
        if best >= 0.9 or no_improvement >= 3:
            break
    print("Fine tuning finished. Test not evaluated.", flush=True)


if __name__ == "__main__":
    main()
