"""Timbre scoring schemas."""

from __future__ import annotations

from pydantic import BaseModel


class TimbreScores(BaseModel):
    bass_score: float
    mid_score: float
    treble_score: float
    avg_score: float
