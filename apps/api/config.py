"""UI API configuration loaded from environment and project-relative paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_project_path(value: str | Path) -> Path:
    """Resolve a project-relative path without hardcoding local absolute paths."""
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    app_name: str = "钢琴音色智能分析平台"
    version: str = "0.1.0"
    api_host: str = os.getenv("UI_API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("UI_API_PORT", "8000"))
    web_port: int = int(os.getenv("UI_WEB_PORT", "5173"))
    model_registry_path: Path = resolve_project_path(os.getenv("MODEL_REGISTRY_PATH", "configs/model_registry.json"))
    upload_dir: Path = resolve_project_path(os.getenv("UPLOAD_DIR", "runtime/uploads"))
    report_dir: Path = resolve_project_path(os.getenv("REPORT_DIR", "runtime/reports"))
    history_dir: Path = resolve_project_path(os.getenv("HISTORY_DIR", "runtime/history"))
    score_table_path: Path = resolve_project_path(
        os.getenv("SCORE_TABLE_PATH", "data/processed/piano_score_table.json")
    )
    default_device: str = os.getenv("UI_DEFAULT_DEVICE", "auto")
    allowed_origins: tuple[str, ...] = (
        os.getenv("UI_WEB_ORIGIN", "http://localhost:5173"),
        os.getenv("UI_WEB_ORIGIN_127", "http://127.0.0.1:5173"),
    )

    def ensure_runtime_dirs(self) -> None:
        for path in (self.upload_dir, self.report_dir, self.history_dir):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
