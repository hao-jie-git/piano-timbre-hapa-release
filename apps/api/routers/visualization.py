"""Signal visualization routes."""

from __future__ import annotations

from fastapi import APIRouter

from apps.api.services.signal_visualization import SignalVisualizationService

router = APIRouter(prefix="/api/visualization", tags=["visualization"])


@router.get("/{session_id}/waveform")
def waveform(session_id: str) -> dict:
    return {"ok": True, "data": SignalVisualizationService().waveform(session_id)}


@router.get("/{session_id}/stft")
def stft(session_id: str) -> dict:
    return {"ok": True, "data": SignalVisualizationService().stft(session_id)}


@router.get("/{session_id}/mel")
def mel(session_id: str) -> dict:
    return {"ok": True, "data": SignalVisualizationService().mel(session_id)}


@router.get("/{session_id}/mfcc")
def mfcc(session_id: str) -> dict:
    return {"ok": True, "data": SignalVisualizationService().mfcc(session_id)}


@router.get("/{session_id}/harmonic")
def harmonic(session_id: str) -> dict:
    return {"ok": True, "data": SignalVisualizationService().harmonic(session_id)}
