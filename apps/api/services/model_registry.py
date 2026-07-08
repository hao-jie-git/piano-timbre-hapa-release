"""Model registry loading and health checks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from apps.api.config import resolve_project_path, settings


@dataclass(frozen=True)
class ModelEntry:
    model_id: str
    display_name: str
    model_type: str
    checkpoint_path: Path
    config_path: Path
    input_size: int
    num_classes: int
    recommended: bool
    usage: str
    note: str

    def to_public_dict(self) -> dict[str, Any]:
        available, reason = self.health()
        return {
            "model_id": self.model_id,
            "display_name": self.display_name,
            "model_type": self.model_type,
            "checkpoint_path": str(self.checkpoint_path),
            "config_path": str(self.config_path),
            "input_size": self.input_size,
            "num_classes": self.num_classes,
            "recommended": self.recommended,
            "usage": self.usage,
            "note": self.note,
            "available": available,
            "unavailable_reason": reason,
        }

    def health(self) -> tuple[bool, str | None]:
        if self.num_classes != 8:
            return False, "当前 UI 只支持 8 类钢琴音色模型。"
        if self.model_type == "hapa_ensemble":
            return self._ensemble_health()
        if not self.config_path.is_file():
            return False, f"配置文件不存在：{self.config_path}"
        if not self.checkpoint_path.is_file():
            return False, f"模型文件不存在：{self.checkpoint_path}"
        return True, None

    def _ensemble_health(self) -> tuple[bool, str | None]:
        from piano_timbre_hapa.utils.config import load_config

        if not self.config_path.is_file():
            return False, f"集成清单不存在：{self.config_path}"
        payload = load_config(self.config_path)
        members = payload.get("members", [])
        if len(members) != 5:
            return False, f"集成清单应包含 5 个成员，当前为 {len(members)} 个。"
        for entry in members:
            config_path = resolve_project_path(entry["config"])
            checkpoint_path = resolve_project_path(entry["checkpoint"])
            if not config_path.is_file():
                return False, f"成员配置不存在：{config_path}"
            if not checkpoint_path.is_file():
                return False, f"成员权重不存在：{checkpoint_path}"
        return True, None


class ModelRegistryService:
    def __init__(self, registry_path: Path | None = None) -> None:
        self.registry_path = registry_path or settings.model_registry_path

    def _load_payload(self) -> dict[str, Any]:
        if not self.registry_path.is_file():
            return {"recommended_model_id": None, "models": []}
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def list_models(self) -> list[ModelEntry]:
        payload = self._load_payload()
        models = []
        for item in payload.get("models", []):
            models.append(
                ModelEntry(
                    model_id=str(item["model_id"]),
                    display_name=str(item["display_name"]),
                    model_type=str(item["model_type"]),
                    checkpoint_path=resolve_project_path(item["checkpoint_path"]),
                    config_path=resolve_project_path(item["config_path"]),
                    input_size=int(item.get("input_size", 224)),
                    num_classes=int(item.get("num_classes", 8)),
                    recommended=bool(item.get("recommended", False)),
                    usage=str(item.get("usage", "")),
                    note=str(item.get("note", "")),
                )
            )
        return models

    def get_model(self, model_id: str) -> ModelEntry | None:
        return next((model for model in self.list_models() if model.model_id == model_id), None)

    def recommended(self) -> ModelEntry | None:
        payload = self._load_payload()
        recommended_id = payload.get("recommended_model_id")
        if recommended_id:
            model = self.get_model(str(recommended_id))
            if model is not None:
                return model
        return next((model for model in self.list_models() if model.recommended), None)
