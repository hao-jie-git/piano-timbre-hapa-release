"""Model registry routes."""

from __future__ import annotations

from fastapi import APIRouter

from apps.api.errors import ApiError
from apps.api.services.model_registry import ModelRegistryService

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("")
def list_models() -> dict:
    service = ModelRegistryService()
    return {"ok": True, "data": {"models": [model.to_public_dict() for model in service.list_models()]}}


@router.get("/recommended")
def recommended_model() -> dict:
    service = ModelRegistryService()
    model = service.recommended()
    if model is None:
        raise ApiError("MODEL_REGISTRY_EMPTY", "模型注册表中没有推荐模型。", 404)
    return {"ok": True, "data": {"model": model.to_public_dict()}}


@router.get("/{model_id}/health")
def model_health(model_id: str) -> dict:
    service = ModelRegistryService()
    model = service.get_model(model_id)
    if model is None:
        raise ApiError("MODEL_NOT_REGISTERED", "模型没有注册，请检查模型注册表。", 404)
    available, reason = model.health()
    return {"ok": True, "data": {"model": model.to_public_dict(), "available": available, "reason": reason}}
