"""Coarse pitch-zone analysis from spectral energy."""

from __future__ import annotations

import librosa
import numpy as np


class ZoneAnalysisService:
    zones = {
        "bass": (20.0, 250.0, "低音区"),
        "mid": (250.0, 2000.0, "中音区"),
        "treble": (2000.0, 8000.0, "高音区"),
    }

    def analyze(self, y: np.ndarray, sr: int) -> dict:
        if y.size == 0:
            return {"zone": "unknown", "zone_label": "未知", "method": "spectral_energy", "confidence": 0.0}
        spec = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        energies = {}
        total = float(spec.sum()) + 1e-12
        for key, (low, high, label) in self.zones.items():
            mask = (freqs >= low) & (freqs < high)
            energies[key] = float(spec[mask].sum() / total)
        zone = max(energies, key=energies.get)
        return {
            "zone": zone,
            "zone_label": self.zones[zone][2],
            "method": "spectral_energy_estimate",
            "confidence": round(float(energies[zone]), 4),
            "energy_distribution": {key: round(value, 4) for key, value in energies.items()},
            "note": "未使用可靠音高标签时，音区由频谱能量粗略估计。",
        }
