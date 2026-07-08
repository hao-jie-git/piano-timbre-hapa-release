"""Batch analysis service."""

from __future__ import annotations

import json

from apps.api.config import settings
from apps.api.schemas.analyze import AnalyzeRequest
from apps.api.services.audio_preprocess import AudioPreprocessService
from apps.api.services.inference_service import InferenceService


class BatchAnalysisService:
    def analyze_files(self, files: list, model_id: str, analysis_mode: str) -> dict:
        rows = []
        for upload in files:
            try:
                uploaded = AudioPreprocessService().save_upload(upload.filename or "audio.wav", upload.file)
                request = AnalyzeRequest(
                    session_id=uploaded["session_id"],
                    model_id=model_id,
                    analysis_mode=analysis_mode,
                )
                result = InferenceService().analyze_single(request)
                rows.append(
                    {
                        "file_name": result["audio_info"]["file_name"],
                        "duration_seconds": result["audio_info"]["duration_seconds"],
                        "model": result["model"]["display_name"],
                        "predicted_class": result["top1"]["class_name"],
                        "confidence": result["top1"]["probability"],
                        "top3": result["top3"],
                        "bass_score": result["scores"]["bass_score"],
                        "mid_score": result["scores"]["mid_score"],
                        "treble_score": result["scores"]["treble_score"],
                        "avg_score": result["scores"]["avg_score"],
                        "zone": result["zone"]["zone_label"],
                        "effective_slice_count": result["effective_slice_count"],
                        "elapsed_ms": result["elapsed_ms"],
                        "status": "success",
                        "failure_reason": "",
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "file_name": getattr(upload, "filename", "unknown"),
                        "status": "failed",
                        "failure_reason": str(exc),
                    }
                )

        export_dir = settings.report_dir / "batch_exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        json_path = export_dir / "latest_batch_results.json"
        json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"rows": rows, "json_export_path": str(json_path)}
