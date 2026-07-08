"""Single-audio analysis request schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    session_id: str
    model_id: str = "resnet18_eval"
    analysis_mode: str = Field(default="standard", pattern="^(quick|standard|fine|快速分析|标准分析|精细分析)$")
    slice_length: float | None = None
    overlap: float | None = None
    aggregation_method: str = "confidence_weighted"
    confidence_threshold: float | None = 0.35
    device: str = "auto"
    segmentation_mode: str = Field(default="fixed", pattern="^(fixed|onset_energy)$")
