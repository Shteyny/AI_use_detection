"""Grad-CAM for CNN feature layers; heatmaps are explanations, not evidence."""

import numpy as np
import torch
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model, self.target_layer = model, target_layer

    def explain(self, model_input: np.ndarray, class_index: int) -> np.ndarray:
        if class_index not in (0, 1):
            raise ValueError("class_index must be 0 or 1")
        activations = []

        def capture(_module, _args, output):
            output.retain_grad()
            activations.append(output)

        handle = self.target_layer.register_forward_hook(capture)
        was_training = self.model.training
        try:
            self.model.eval()
            with torch.enable_grad():
                values = torch.tensor(model_input, dtype=torch.float32, requires_grad=True)
                output = self.model(values)
                if output.shape != (1, 2):
                    raise ValueError("Grad-CAM expects exactly one input example")
                self.model.zero_grad(set_to_none=True)
                output[0, class_index].backward()
                features = activations[0]
                weights = features.grad.mean(dim=(2, 3), keepdim=True)
                heatmap = (features * weights).sum(dim=1).relu()
                maximum = heatmap.flatten(1).amax(dim=1)[:, None, None].clamp_min(1e-12)
                return (heatmap / maximum).detach().cpu().numpy()
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)
            self.model.train(was_training)
