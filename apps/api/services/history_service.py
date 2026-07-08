"""Persistent JSON history for UI analyses."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from apps.api.config import settings
from apps.api.errors import ApiError


class HistoryService:
    def _path(self, record_id: str) -> Path:
        return settings.history_dir / f"{record_id}.json"

    def save(self, summary: dict) -> dict:
        settings.ensure_runtime_dirs()
        record_id = summary.get("record_id") or uuid.uuid4().hex
        record = {
            "record_id": record_id,
            "analysis_time": datetime.now().isoformat(timespec="seconds"),
            **summary,
        }
        self._path(record_id).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return record

    def list_records(self) -> list[dict]:
        settings.ensure_runtime_dirs()
        records = []
        for path in sorted(settings.history_dir.glob("*.json"), reverse=True):
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
        return records

    def get(self, record_id: str) -> dict:
        path = self._path(record_id)
        if not path.is_file():
            raise ApiError("HISTORY_NOT_FOUND", "历史记录不存在。", 404)
        return json.loads(path.read_text(encoding="utf-8"))

    def delete(self, record_id: str) -> None:
        path = self._path(record_id)
        if not path.is_file():
            raise ApiError("HISTORY_NOT_FOUND", "历史记录不存在。", 404)
        path.unlink()
