"""Grad-CAM for ResNet-style backbones."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from piano_timbre_hapa.utils.plotting import save_figure


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module, _inp, out) -> None:
        self.activations = out.detach()

    def _backward_hook(self, _module, _grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def generate(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        out = self.model(x)
        logits = out["logits"] if isinstance(out, dict) else out
        score = logits[0, class_idx]
        score.backward()
        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture tensors.")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1).relu()
        cam = cam[0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def _resolve_target_layer(model: nn.Module, layer_name: str | None = None) -> nn.Module:
    if layer_name:
        for name, module in model.named_modules():
            if name == layer_name:
                return module
        raise ValueError(f"Layer not found: {layer_name}")

    if hasattr(model, "backbone"):
        backbone = model.backbone
        if hasattr(backbone, "layer4"):
            return backbone.layer4
        if hasattr(backbone, "features"):
            feats = backbone.features
            if isinstance(feats, nn.Sequential) and len(feats) >= 2:
                return feats[-2]
            return feats
    raise ValueError("Could not auto-detect Grad-CAM target layer; pass layer_name.")


def save_grad_cam_overlay(
    model: nn.Module,
    image_tensor: torch.Tensor,
    class_idx: int,
    output_path: Path,
    layer_name: str | None = None,
) -> None:
    import matplotlib.pyplot as plt

    model.eval()
    target = _resolve_target_layer(model, layer_name)
    cam = GradCAM(model, target).generate(image_tensor, class_idx)

    img = image_tensor[0].detach().cpu().numpy()
    if img.shape[0] == 3:
        display = img.transpose(1, 2, 0).mean(axis=2)
    else:
        display = img[0]

    import cv2

    cam_resized = cv2.resize(cam, (display.shape[1], display.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    base = (display - display.min()) / (display.max() - display.min() + 1e-8)
    base_rgb = np.stack([base, base, base], axis=-1)
    overlay = 0.5 * base_rgb + 0.5 * heatmap

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.imshow(overlay)
    ax.set_title(f"Grad-CAM (class {class_idx})")
    ax.axis("off")
    fig.tight_layout()
    save_figure(fig, output_path)
