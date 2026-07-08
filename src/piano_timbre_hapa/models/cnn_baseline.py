"""CNN baseline classifiers."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import SqueezeNet1_1_Weights


class SqueezeNetClassifier(nn.Module):
    """SqueezeNet1_1 backbone with 8-class head."""

    def __init__(self, num_classes: int = 8, pretrained: bool = True) -> None:
        super().__init__()
        weights = SqueezeNet1_1_Weights.DEFAULT if pretrained else None
        self.backbone = models.squeezenet1_1(weights=weights)
        in_features = self.backbone.classifier[1].in_channels
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Conv2d(in_features, num_classes, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self._return_embedding = False

    def set_return_embedding(self, enabled: bool) -> None:
        self._return_embedding = enabled

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        features = self.backbone.features(x)
        logits = self.backbone.classifier(features)
        output: dict[str, torch.Tensor | None] = {"logits": logits}
        if self._return_embedding:
            pooled = features.mean(dim=(2, 3))
            output["embedding"] = pooled
        else:
            output["embedding"] = None
        return output
