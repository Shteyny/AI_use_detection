"""Small baselines for experiments, not pretrained detectors."""

import torch
from torch import nn


class ConvEncoder(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(x)).flatten(1)


class VideoNetwork(nn.Module):
    """Per-frame CNN features followed by temporal GRU aggregation."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = ConvEncoder(6)
        self.encoder.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.temporal = nn.GRU(128, 32, batch_first=True)
        self.head = nn.Linear(32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, channels, height, width = x.shape
        frames = x.reshape(batch * time, channels, height, width)
        # Preserve the external crop contract while reducing CNN work by 4x.
        frames = nn.functional.avg_pool2d(frames, 2)
        residual = frames - nn.functional.avg_pool2d(frames, 3, stride=1, padding=1)
        features = self.encoder(torch.cat((frames * 2 - 1, residual * 8), dim=1))
        _, state = self.temporal(features.reshape(batch, time, 128))
        return self.head(state[-1])


class AudioNetwork(nn.Module):
    """CNN over normalized log-mel features (B, 1, time, mel)."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = ConvEncoder(1)
        # Keep coarse frequency position: global frequency pooling discards
        # spectral-envelope cues needed for speech synthesis detection.
        self.encoder.pool = nn.AdaptiveAvgPool2d((1, 5))
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(160, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def build_network(kind: str) -> nn.Module:
    if kind == "video":
        return VideoNetwork()
    if kind == "audio":
        return AudioNetwork()
    raise ValueError("kind must be video or audio")
