"""Single-audio analysis routes."""

from __future__ import annotations

from fastapi import APIRouter

from apps.api.schemas.analyze import AnalyzeRequest
from apps.api.services.inference_service import InferenceService

router = APIRouter(prefix="/api/analyze", tags=["analyze"])


@router.post("/single")
def analyze_single(request: AnalyzeRequest) -> dict:
    return {"ok": True, "data": InferenceService().analyze_single(request)}
