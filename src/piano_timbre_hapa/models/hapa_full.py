"""HAPA-full: harmonic-aligned Mel input + zone adversarial debiasing (GRL)."""

from __future__ import annotations

import torch
import torch.nn as nn

from piano_timbre_hapa.models.gradient_reversal import GradientReversalLayer
from piano_timbre_hapa.models.hapa_lite import HAPALiteModel


class HAPAFullModel(HAPALiteModel):
    """Mel + harmonic mask (3-channel) backbone with piano + zone heads."""

    def __init__(
        self,
        backbone_name: str,
        num_piano_classes: int = 8,
        num_zones: int = 3,
        embedding_dim: int = 512,
        pretrained: bool = True,
        grl_lambda: float = 1.0,
        input_mode: str = "mel_harmonic",
        use_zone_adversary: bool = True,
    ) -> None:
        super().__init__(
            backbone_name=backbone_name,
            num_piano_classes=num_piano_classes,
            num_zones=num_zones,
            embedding_dim=embedding_dim,
            pretrained=pretrained,
            grl_lambda=grl_lambda,
        )
        self.input_mode = input_mode
        self.use_zone_adversary = use_zone_adversary

    def forward(self, x: torch.Tensor, return_embedding: bool = True) -> dict[str, torch.Tensor | None]:
        if self.input_mode == "mel_harmonic" and x.shape[1] != 3:
            raise ValueError(
                f"mel_harmonic mode expects 3-channel input [B,3,H,W], got {tuple(x.shape)}. "
                "Enable harmonic_input in config or set input_mode=mel_only."
            )
        backbone_out = self.backbone(x)
        raw_embedding = backbone_out["embedding"]
        if raw_embedding is None:
            raise RuntimeError("Backbone embedding is None; enable return_embedding on backbone.")

        embedding = self.embedding_proj(raw_embedding)
        piano_logits = self.piano_head(embedding)
        if self.use_zone_adversary:
            zone_logits = self.zone_head(self.grl(embedding))
        else:
            zone_logits = None

        output: dict[str, torch.Tensor | None] = {
            "logits": piano_logits,
            "zone_logits": zone_logits,
        }
        if return_embedding:
            output["embedding"] = embedding
        return output
