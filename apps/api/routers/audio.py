"""Audio upload and preprocessing routes."""

from __future__ import annotations

from fastapi import APIRouter, File, UploadFile

from apps.api.services.audio_preprocess import AudioPreprocessService, SUPPORTED_EXTENSIONS

router = APIRouter(prefix="/api/audio", tags=["audio"])


@router.post("/upload")
def upload_audio(file: UploadFile = File(...)) -> dict:
    result = AudioPreprocessService().save_upload(file.filename or "audio.wav", file.file)
    return {"ok": True, "data": {**result, "supported_formats": sorted(SUPPORTED_EXTENSIONS)}}


@router.get("/{session_id}/info")
def audio_info(session_id: str) -> dict:
    return {"ok": True, "data": AudioPreprocessService().get_session_info(session_id)}
