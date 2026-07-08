"""Report generation and download routes."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import FileResponse

from apps.api.errors import ApiError
from apps.api.services.report_service import ReportService

router = APIRouter(prefix="/api/reports", tags=["reports"])


@router.post("/{record_id}/generate")
def generate_report(record_id: str) -> dict:
    return {"ok": True, "data": ReportService().generate_html(record_id)}


@router.get("/{record_id}/download")
def download_report(record_id: str) -> FileResponse:
    path = ReportService().path_for(record_id)
    if not path.is_file():
        raise ApiError("REPORT_NOT_FOUND", "报告文件不存在，请先生成报告。", 404)
    return FileResponse(path, filename=path.name, media_type="text/html")
