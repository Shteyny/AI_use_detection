"""Four ordered face samples, spatial EfficientNet features and frequency residuals."""

import json
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from torch import nn
from torchvision.models import efficientnet_b0

from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel


def inputs(clips, device):
    # Compute FFT on CPU so training and live inference share preprocessing on MPS.
    frames = torch.from_numpy(np.ascontiguousarray(clips)).float().flatten(0, 1).permute(0, 3, 1, 2)
    gray = frames.mean(1)
    window = torch.hann_window(gray.shape[1])
    residual = (gray - gray.mean((1, 2), keepdim=True)) * window[:, None] * window[None, :]
    spectrum = torch.fft.rfft2(residual).abs().log1p()
    spectrum = nn.functional.adaptive_avg_pool2d(spectrum[:, None], (12, 8)).flatten(1)
    frames = nn.functional.interpolate(
        frames, size=(160, 160), mode="bilinear", align_corners=False
    )
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return ((frames - mean) / std).to(device), spectrum.to(device)


class TemporalDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = efficientnet_b0(weights=None).features
        self.visual = nn.Sequential(nn.LayerNorm(2560), nn.Linear(2560, 192), nn.SiLU())
        self.frequency = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 32), nn.SiLU())
        self.motion = nn.GRU(224, 96, batch_first=True)
        self.output = nn.Sequential(nn.Dropout(0.3), nn.Linear(320, 1))

    def classify(self, activations, spectrum):
        maps = activations.flatten(2)
        spatial = torch.cat([maps.mean(2), maps.std(2, unbiased=False)], dim=1)
        sequence = torch.cat([self.visual(spatial), self.frequency(spectrum)], dim=1).reshape(
            -1, 4, 224
        )
        _, hidden = self.motion(sequence)
        return self.output(torch.cat([sequence.mean(1), hidden[-1]], dim=1)).flatten()

    def forward(self, frames, spectrum):
        return self.classify(self.encoder(frames), spectrum)


class TemporalClassifier:
    def __init__(self, bundle, device="auto"):
        self.bundle_path = Path(bundle)
        self.info = json.loads(self.bundle_path.read_text())
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        self.model = TemporalDetector()
        self.model.load_state_dict(
            torch.load(
                self.bundle_path.parent / self.info["weights"],
                map_location="cpu",
                weights_only=True,
            )
        )
        self.model.to(self.device).eval()
        self.lock = Lock()

    def score(self, logits):
        return (logits * self.info["scale"] + self.info["bias"]).sigmoid()

    def prepare(self, samples):
        frames = np.asarray(samples, dtype=np.float32)
        indices = np.linspace(0, len(frames) - 1, 4, dtype=int)
        return inputs(frames[indices][None], self.device)

    def predict(self, samples):
        with self.lock, torch.inference_mode():
            score = float(self.score(self.model(*self.prepare(samples)))[0])
        label = DetectionLabel.DEEPFAKE if score >= 0.5 else DetectionLabel.LIVE
        probs = {DetectionLabel.DEEPFAKE: score, DetectionLabel.LIVE: 1 - score}
        return DetectionResult(
            label, probs[label], probs, "Оценка по лицу, спектру и последовательности кадров"
        )

    def explain(self, samples):
        with self.lock, torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
            frames, spectrum = self.prepare(samples)
            maps = self.model.encoder(frames)
            logit = self.model.classify(maps, spectrum)[0]
            grad = torch.autograd.grad(logit, maps)[0]
            heat = (maps * grad.mean((2, 3), keepdim=True)).sum(1).relu()[-1]
            peak = heat.max()
            return dict(
                heatmap=(heat / peak.clamp_min(1e-12)).detach().cpu().numpy(),
                face=samples[-1],
                p_deepfake=self.score(logit).item(),
                has_signal=peak.item() > 1e-12,
            )
