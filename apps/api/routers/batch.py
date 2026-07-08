"""Batch analysis routes."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, UploadFile

from apps.api.services.batch_analysis import BatchAnalysisService

router = APIRouter(prefix="/api/batch", tags=["batch"])


@router.post("/analyze")
def analyze_batch(
    files: list[UploadFile] = File(...),
    model_id: str = Form("resnet18_eval"),
    analysis_mode: str = Form("standard"),
) -> dict:
    return {"ok": True, "data": BatchAnalysisService().analyze_files(files, model_id, analysis_mode)}
