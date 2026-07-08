"""Model loading adapter for UI inference."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from apps.api.errors import ApiError
from apps.api.services.model_registry import ModelEntry
from piano_timbre_hapa.inference.predictor import PianoSlicePredictor
from piano_timbre_hapa.utils.config import load_config


@lru_cache(maxsize=4)
def _load_predictor(checkpoint_path: str, config_path: str, device: str) -> PianoSlicePredictor:
    config = load_config(Path(config_path))
    return PianoSlicePredictor(checkpoint_path=Path(checkpoint_path), config=config, device=device)


class ModelLoaderService:
    def load_predictor(self, model: ModelEntry, device: str = "auto") -> tuple[PianoSlicePredictor, dict]:
        available, reason = model.health()
        if not available:
            raise ApiError("MODEL_NOT_AVAILABLE", reason or "模型不可用。", 400)
        if model.model_type != "cnn":
            raise ApiError("MODEL_ADAPTER_UNAVAILABLE", "当前 HAPA checkpoint 或适配器不可用，无法执行高级分析。", 400)
        config = load_config(model.config_path)
        predictor = _load_predictor(str(model.checkpoint_path), str(model.config_path), device)
        return predictor, config
