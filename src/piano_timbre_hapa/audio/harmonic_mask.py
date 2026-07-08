"""Harmonic attention mask from piano key index (approximate Mel-axis alignment)."""

from __future__ import annotations

import math

import torch

from piano_timbre_hapa.audio.pitch_zone import key_index_to_frequency


def key_index_to_f0(key_index: int) -> float:
    """Fundamental frequency for piano key index (A0=27.5 Hz at index 0)."""
    if not 0 <= key_index <= 87:
        raise ValueError(f"key_index must be in [0, 87], got {key_index}")
    return key_index_to_frequency(key_index)


def hz_to_mel(hz: float, mel_scale: str = "htk") -> float:
    if mel_scale == "htk":
        return 2595.0 * math.log10(1.0 + hz / 700.0)
    return 1127.0 * math.log10(1.0 + hz / 700.0)


def hz_to_mel_bin(
    frequency_hz: float,
    n_mels: int,
    fmin: float,
    fmax: float,
    mel_scale: str = "htk",
) -> float:
    """Map Hz to continuous Mel bin index."""
    mel_min = hz_to_mel(fmin, mel_scale)
    mel_max = hz_to_mel(fmax, mel_scale)
    mel = hz_to_mel(max(fmin, min(frequency_hz, fmax)), mel_scale)
    if mel_max <= mel_min:
        return 0.0
    return (mel - mel_min) / (mel_max - mel_min) * (n_mels - 1)


def create_harmonic_mask(
    key_index: int,
    n_mels: int,
    n_frames: int,
    *,
    fmin: float = 20.0,
    fmax: float = 8000.0,
    max_harmonics: int = 12,
    bandwidth_bins: float = 1.5,
    decay: float = 0.85,
    normalize: bool = True,
    mel_scale: str = "htk",
) -> torch.Tensor:
    """Build [n_mels, n_frames] harmonic attention mask."""
    if n_mels < 1 or n_frames < 1:
        raise ValueError("n_mels and n_frames must be positive.")
    mask = torch.zeros(n_mels, n_frames, dtype=torch.float32)
    f0 = key_index_to_f0(key_index)

    for harmonic in range(1, max_harmonics + 1):
        freq = f0 * harmonic
        if freq > fmax:
            continue
        center = hz_to_mel_bin(freq, n_mels, fmin, fmax, mel_scale=mel_scale)
        weight = decay ** (harmonic - 1)
        low = int(max(0, math.floor(center - bandwidth_bins)))
        high = int(min(n_mels - 1, math.ceil(center + bandwidth_bins)))
        for mel_bin in range(low, high + 1):
            dist = abs(mel_bin - center)
            gauss = math.exp(-0.5 * (dist / max(bandwidth_bins, 1e-6)) ** 2)
            value = float(weight * gauss)
            mask[mel_bin, :] = torch.maximum(mask[mel_bin, :], torch.full((n_frames,), value))

    if normalize and float(mask.max()) > 0:
        mask = mask / mask.max()
    return mask.clamp(0.0, 1.0)
