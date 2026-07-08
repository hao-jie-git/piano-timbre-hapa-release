"""Audio upload and preprocessing schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AudioInfo(BaseModel):
    session_id: str
    file_name: str
    format: str
    file_size_bytes: int
    sample_rate: int
    channels: int
    duration_seconds: float
    peak: float
    rms: float
    clipped: bool
    low_energy: bool
    original_path: str
    processed_path: str


class ProcessingStep(BaseModel):
    name: str
    status: str = Field(pattern="^(success|warning|failed|pending)$")
    message: str


class UploadResponse(BaseModel):
    ok: bool = True
    data: dict
