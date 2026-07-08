"""Factory for creating CNN backbones with unified forward interface."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    ResNet34_Weights,
)

from piano_timbre_hapa.models.cnn_baseline import SqueezeNetClassifier

SUPPORTED_MODELS = (
    "squeezenet1_1",
    "resnet18",
    "resnet34",
    "efficientnet_b0",
    "mobilenet_v3_small",
)


def _freeze_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


class _ResNetClassifier(nn.Module):
    """ResNet backbone with replaced FC head."""

    def __init__(self, net: nn.Module, return_embedding: bool) -> None:
        super().__init__()
        self.features = nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool,
            net.layer1,
            net.layer2,
            net.layer3,
            net.layer4,
            net.avgpool,
        )
        self.head = net.fc
        self.return_embedding = return_embedding

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        x = self.features(x)
        embedding = torch.flatten(x, 1)
        logits = self.head(embedding)
        return {
            "logits": logits,
            "embedding": embedding if self.return_embedding else None,
        }


class _EfficientNetClassifier(nn.Module):
    def __init__(self, net: nn.Module, return_embedding: bool) -> None:
        super().__init__()
        self.features = net.features
        self.avgpool = net.avgpool
        self.classifier = net.classifier
        self.return_embedding = return_embedding

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        x = self.features(x)
        x = self.avgpool(x)
        embedding = torch.flatten(x, 1)
        logits = self.classifier(embedding)
        return {
            "logits": logits,
            "embedding": embedding if self.return_embedding else None,
        }


class _MobileNetClassifier(nn.Module):
    def __init__(self, net: nn.Module, return_embedding: bool) -> None:
        super().__init__()
        self.features = net.features
        self.avgpool = net.avgpool
        self.classifier = net.classifier
        self.return_embedding = return_embedding

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        x = self.features(x)
        x = self.avgpool(x)
        embedding = torch.flatten(x, 1)
        logits = self.classifier(embedding)
        return {
            "logits": logits,
            "embedding": embedding if self.return_embedding else None,
        }


def create_model(
    model_name: str,
    num_classes: int = 8,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    return_embedding: bool = False,
    **kwargs: object,
) -> nn.Module:
    """Create a classifier with unified forward dict output."""
    name = model_name.lower()
    if name == "hapa_lite":
        from piano_timbre_hapa.models.hapa_lite import HAPALiteModel

        model_cfg = kwargs.get("model_cfg") or {}
        return HAPALiteModel(
            backbone_name=str(model_cfg.get("backbone_name", "resnet18")),
            num_piano_classes=int(model_cfg.get("num_piano_classes", num_classes)),
            num_zones=int(model_cfg.get("num_zones", 3)),
            embedding_dim=int(model_cfg.get("embedding_dim", 512)),
            pretrained=bool(model_cfg.get("pretrained", pretrained)),
            grl_lambda=float(model_cfg.get("grl_lambda", 1.0)),
        )
    if name == "hapa_full":
        from piano_timbre_hapa.models.hapa_full import HAPAFullModel

        model_cfg = kwargs.get("model_cfg") or {}
        return HAPAFullModel(
            backbone_name=str(model_cfg.get("backbone_name", "resnet18")),
            num_piano_classes=int(model_cfg.get("num_piano_classes", num_classes)),
            num_zones=int(model_cfg.get("num_zones", 3)),
            embedding_dim=int(model_cfg.get("embedding_dim", 512)),
            pretrained=bool(model_cfg.get("pretrained", pretrained)),
            grl_lambda=float(model_cfg.get("grl_lambda", 1.0)),
            input_mode=str(model_cfg.get("input_mode", "mel_harmonic")),
            use_zone_adversary=bool(model_cfg.get("use_zone_adversary", True)),
        )
    if name == "hapa_ensemble_top5":
        from piano_timbre_hapa.models.hapa_ensemble_vote import HAPAEnsembleTop5Model

        manifest_path = kwargs.get("manifest_path")
        project_root = kwargs.get("project_root")
        device = kwargs.get("device", "cpu")
        return HAPAEnsembleTop5Model.from_manifest(
            manifest_path=manifest_path,
            project_root=project_root,
            device=device,
        )
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model_name '{model_name}'. Supported: {SUPPORTED_MODELS}")

    if name == "squeezenet1_1":
        model = SqueezeNetClassifier(num_classes=num_classes, pretrained=pretrained)
        model.set_return_embedding(return_embedding)
        if freeze_backbone:
            _freeze_module(model.backbone.features)
        return model

    if name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        in_features = net.fc.in_features
        net.fc = nn.Linear(in_features, num_classes)
        model = _ResNetClassifier(net, return_embedding)
        if freeze_backbone:
            _freeze_module(model.features)
            for param in model.head.parameters():
                param.requires_grad = True
        return model

    if name == "resnet34":
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        net = models.resnet34(weights=weights)
        in_features = net.fc.in_features
        net.fc = nn.Linear(in_features, num_classes)
        model = _ResNetClassifier(net, return_embedding)
        if freeze_backbone:
            _freeze_module(model.features)
            for param in model.head.parameters():
                param.requires_grad = True
        return model

    if name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        in_features = net.classifier[1].in_features
        net.classifier[1] = nn.Linear(in_features, num_classes)
        model = _EfficientNetClassifier(net, return_embedding)
        if freeze_backbone:
            _freeze_module(model.features)
            for param in model.classifier.parameters():
                param.requires_grad = True
        return model

    if name == "mobilenet_v3_small":
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v3_small(weights=weights)
        in_features = net.classifier[0].in_features
        net.classifier = nn.Sequential(nn.Linear(in_features, num_classes))
        model = _MobileNetClassifier(net, return_embedding)
        if freeze_backbone:
            _freeze_module(model.features)
            for param in model.classifier.parameters():
                param.requires_grad = True
        return model

    raise ValueError(f"Unhandled model_name: {model_name}")
