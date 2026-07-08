"""HAPA-lite: timbre embedding with pitch-zone adversarial branch (GRL)."""

from __future__ import annotations

import torch
import torch.nn as nn

from piano_timbre_hapa.models.gradient_reversal import GradientReversalLayer
from piano_timbre_hapa.models.model_factory import create_model


class HAPALiteModel(nn.Module):
    """Mel-CNN backbone + piano classifier + zone adversary via GRL."""

    def __init__(
        self,
        backbone_name: str,
        num_piano_classes: int = 8,
        num_zones: int = 3,
        embedding_dim: int = 512,
        pretrained: bool = True,
        grl_lambda: float = 1.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_piano_classes = num_piano_classes
        self.num_zones = num_zones

        backbone = create_model(
            backbone_name,
            num_classes=num_piano_classes,
            pretrained=pretrained,
            return_embedding=True,
        )
        self.backbone = backbone

        # Infer feature dim with a dummy forward is expensive; probe from backbone head.
        self._feature_dim = self._infer_feature_dim()

        self.embedding_proj = nn.Sequential(
            nn.Linear(self._feature_dim, embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.piano_head = nn.Linear(embedding_dim, num_piano_classes)
        self.grl = GradientReversalLayer(lambda_=grl_lambda)
        self.zone_head = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_zones),
        )

    def _infer_feature_dim(self) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            out = self.backbone(dummy)
            embedding = out.get("embedding")
            if embedding is None:
                raise RuntimeError(f"Backbone {self.backbone_name} did not return embedding.")
            return int(embedding.shape[1])

    def set_grl_lambda(self, lambda_: float) -> None:
        self.grl.set_lambda(lambda_)

    def forward(self, x: torch.Tensor, return_embedding: bool = True) -> dict[str, torch.Tensor]:
        backbone_out = self.backbone(x)
        raw_embedding = backbone_out["embedding"]
        if raw_embedding is None:
            raise RuntimeError("Backbone embedding is None; enable return_embedding on backbone.")

        embedding = self.embedding_proj(raw_embedding)
        piano_logits = self.piano_head(embedding)
        zone_logits = self.zone_head(self.grl(embedding))

        output: dict[str, torch.Tensor] = {
            "logits": piano_logits,
            "zone_logits": zone_logits,
        }
        if return_embedding:
            output["embedding"] = embedding
        return output
