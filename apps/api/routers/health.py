"""Health-check routes."""

from __future__ import annotations

from fastapi import APIRouter

from apps.api.config import PROJECT_ROOT, settings

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health_check() -> dict:
    return {
        "ok": True,
        "data": {
            "status": "ok",
            "version": settings.version,
            "project_root": str(PROJECT_ROOT),
            "runtime": {
                "uploads": str(settings.upload_dir),
                "reports": str(settings.report_dir),
                "history": str(settings.history_dir),
            },
        },
    }
