"""Frozen public encoders and locally trained, portable linear classifiers."""

import json
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from torch import nn

from ai_use_detection.audio.io import resample_mono
from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel


class SpeechEncoder:
    def __init__(self, path: str, device: str = "auto"):
        from transformers import AutoFeatureExtractor, AutoModel

        self.device = torch.device(
            "cuda"
            if device == "auto" and torch.cuda.is_available()
            else "cpu"
            if device == "auto"
            else device
        )
        self.processor = AutoFeatureExtractor.from_pretrained(path, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            .eval()
            .to(self.device)
        )
        depth = self.model.config.num_hidden_layers
        self.layers = sorted(set([1, 3, 6, depth // 2, depth]))
        self.lock = Lock()

    def encode(self, samples: list[np.ndarray]) -> np.ndarray:
        inputs = self.processor(samples, sampling_rate=16000, padding=True, return_tensors="pt")
        with self.lock, torch.inference_mode():
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            states = self.model(**inputs, output_hidden_states=True).hidden_states
            features = []
            for index in self.layers:
                features.extend(
                    [states[index].mean(dim=1), states[index].std(dim=1, unbiased=False)]
                )
            return torch.cat(features, dim=1).cpu().numpy()


class VisionEncoder:
    def __init__(self, path: str, device: str = "auto"):
        from torchvision.models import efficientnet_b0

        self.device = torch.device(
            "cuda"
            if device == "auto" and torch.cuda.is_available()
            else "cpu"
            if device == "auto"
            else device
        )
        backbone = efficientnet_b0(weights=None)
        backbone.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model = backbone.features.eval().to(self.device)
        self.lock = Lock()

    def encode(self, clips: list[np.ndarray]) -> np.ndarray:
        array = np.stack([clip[np.linspace(0, len(clip) - 1, 4).astype(int)] for clip in clips])
        batch, time, height, width, _ = array.shape
        frames = (
            torch.from_numpy(array).permute(0, 1, 4, 2, 3).reshape(batch * time, 3, height, width)
        )
        with self.lock, torch.inference_mode():
            frames = frames.to(self.device).float()
            frames = nn.functional.interpolate(
                frames, size=(224, 224), mode="bilinear", align_corners=False, antialias=True
            )
            mean = frames.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = frames.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            features = self.model((frames - mean) / std).flatten(2)
            spatial = torch.cat([features.mean(2), features.std(2, unbiased=False)], dim=1)
            spatial = spatial.reshape(batch, time, -1)
            return torch.cat([spatial.mean(1), spatial.std(1, unbiased=False)], dim=1).cpu().numpy()


class TransferClassifier:
    def __init__(self, bundle: str | Path, kind: str, device: str = "auto"):
        self.bundle_path = Path(bundle).resolve()
        self.info = json.loads(self.bundle_path.read_text(encoding="utf-8"))
        if self.info.get("version") != 1 or self.info.get("kind") != kind:
            raise ValueError("unsupported classifier bundle")
        root = self.bundle_path.parent
        self.encoder = (SpeechEncoder if kind == "audio" else VisionEncoder)(
            str((root / self.info["encoder_path"]).resolve()), device
        )
        with np.load(root / self.info["head_path"], allow_pickle=False) as head:
            self.mean, self.scale = head["mean"], head["scale"]
            self.coef, self.intercept = head["coef"], float(head["intercept"].item())
        if self.mean.shape != self.scale.shape or self.coef.shape != self.mean.shape:
            raise ValueError("invalid linear classifier dimensions")
        if np.any(self.scale <= 0) or not all(
            np.isfinite(v).all() for v in (self.mean, self.scale, self.coef, self.intercept)
        ):
            raise ValueError("nonfinite or invalid classifier parameters")
        self.kind = kind
        self.positive = DetectionLabel.TTS if kind == "audio" else DetectionLabel.DEEPFAKE

    def explain(self, samples) -> dict:
        """Grad-CAM of the trained positive logit for the last sampled frame."""
        if self.kind != "video":
            raise ValueError("Grad-CAM is available for video")
        array = np.asarray(samples, dtype=np.float32)
        indices = np.linspace(0, len(array) - 1, 4).astype(int)
        with self.encoder.lock, torch.enable_grad():
            frames = torch.tensor(
                array[indices].transpose(0, 3, 1, 2),
                device=self.encoder.device,
                requires_grad=True,
            )
            frames = nn.functional.interpolate(
                frames,
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            mean = frames.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = frames.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            activations = self.encoder.model((frames - mean) / std)
            flattened = activations.flatten(2)
            spatial = torch.cat([flattened.mean(2), flattened.std(2, unbiased=False)], dim=1)
            features = torch.cat([spatial.mean(0), spatial.std(0, unbiased=False)], dim=0)
            logit = (
                (features - features.new_tensor(self.mean)) / features.new_tensor(self.scale)
            ) @ features.new_tensor(self.coef) + self.intercept
            gradient = torch.autograd.grad(logit, activations)[0]
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            heatmap = (activations * weights).sum(1).relu()[-1]
            peak = heatmap.max()
            heatmap = heatmap / peak.clamp_min(1e-12)
            return {
                "heatmap": heatmap.detach().cpu().numpy(),
                "face": array[indices[-1]],
                "p_deepfake": float(logit.sigmoid().detach().cpu()),
                "has_signal": bool(peak.detach().cpu() > 1e-12),
            }

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        logit = ((features - self.mean) / self.scale) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -50, 50)))

    def predict(self, samples, sample_rate: int | None = None) -> DetectionResult:
        if self.kind == "audio":
            audio = resample_mono(samples, sample_rate, 16000)
            if len(audio) < 8000 or np.sqrt(np.mean(audio**2)) < 1e-4:
                return DetectionResult(
                    DetectionLabel.UNKNOWN, 0, explanation="Недостаточно пригодного аудиосигнала"
                )
            features = self.encoder.encode([audio.astype(np.float32)])
        else:
            array = np.asarray(samples, dtype=np.float32)
            if array.ndim != 4 or array.shape[-1] != 3 or len(array) < 1:
                raise ValueError("expected a sequence of prepared RGB faces")
            if not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
                raise ValueError("prepared faces must be finite RGB values in [0,1]")
            features = self.encoder.encode([array])
        score = float(self.probabilities(features)[0])
        probabilities = {DetectionLabel.LIVE: 1 - score, self.positive: score}
        label = self.positive if score >= 0.5 else DetectionLabel.LIVE
        return DetectionResult(
            label,
            probabilities[label],
            probabilities,
            "Решение обученного классификатора по признакам энкодера; "
            "оценка не является доказательством подделки",
        )
