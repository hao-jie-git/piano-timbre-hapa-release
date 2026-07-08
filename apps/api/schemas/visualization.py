"""Signal visualization schemas."""

from __future__ import annotations

from pydantic import BaseModel


class VisualizationResponse(BaseModel):
    ok: bool = True
    data: dict
