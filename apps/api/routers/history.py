"""History record routes."""

from __future__ import annotations

from fastapi import APIRouter

from apps.api.services.history_service import HistoryService

router = APIRouter(prefix="/api/history", tags=["history"])


@router.get("")
def list_history() -> dict:
    return {"ok": True, "data": {"records": HistoryService().list_records()}}


@router.get("/{record_id}")
def get_history(record_id: str) -> dict:
    return {"ok": True, "data": HistoryService().get(record_id)}


@router.delete("/{record_id}")
def delete_history(record_id: str) -> dict:
    HistoryService().delete(record_id)
    return {"ok": True, "data": {"deleted": record_id}}
