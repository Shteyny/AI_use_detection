"""Safe NumPy inference for the experimental frozen-WavLM linear head."""

import numpy as np


class ExperimentalHead:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.columns = data["columns"].copy()
            self.mean = data["mean"].copy()
            self.scale = data["scale"].copy()
            self.coef = data["coef"].copy()
            self.intercept = float(data["intercept"].item())
            self.threshold = float(data["threshold"].item())
            self.feature_dim = int(data["feature_dim"].item())
        if self.columns.ndim != 1 or self.columns.dtype.kind not in "iu":
            raise ValueError("invalid feature indices")
        if len(set(self.columns.tolist())) != len(self.columns) or not len(
            self.columns
        ):
            raise ValueError("duplicate or empty feature indices")
        if (
            self.feature_dim <= 0
            or np.any(self.columns < 0)
            or np.any(self.columns >= self.feature_dim)
        ):
            raise ValueError("feature index outside encoder output")
        if not (
            self.mean.shape == self.scale.shape == self.coef.shape == self.columns.shape
        ):
            raise ValueError("incompatible classifier dimensions")
        if np.any(self.scale <= 0) or not 0 <= self.threshold <= 1:
            raise ValueError("invalid scale or threshold")
        if not all(
            np.isfinite(v).all()
            for v in [self.mean, self.scale, self.coef, self.intercept, self.threshold]
        ):
            raise ValueError("nonfinite classifier parameters")

    def scores(self, features):
        features = np.asarray(features)
        if (
            features.ndim != 2
            or features.shape[1] != self.feature_dim
            or not np.isfinite(features).all()
        ):
            raise ValueError(
                "expected finite batch of WavLM features with exact feature width"
            )
        logits = (
            (features[:, self.columns] - self.mean) / self.scale
        ) @ self.coef + self.intercept
        return 1 / (1 + np.exp(-np.clip(logits, -50, 50)))

    def predict(self, features):
        return self.scores(features) >= self.threshold
