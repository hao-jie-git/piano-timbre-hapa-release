"""Mel-spectrogram perturbations for robustness evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def apply_perturbation(
    image: torch.Tensor,
    name: str,
    severity: str | float,
    seed: int = 0,
) -> torch.Tensor:
    """Apply named perturbation to a single image tensor (C, H, W)."""
    rng = np.random.default_rng(seed)
    out = image.clone()
    if name == "clean":
        return out
    if name == "gain":
        db = float(severity)
        scale = 10 ** (db / 20.0)
        return (out * scale).clamp(-10.0, 10.0)
    if name == "gaussian_noise":
        snr_db = float(severity)
        signal_power = float(out.pow(2).mean().item()) + 1e-8
        noise_power = signal_power / (10 ** (snr_db / 10.0))
        noise = torch.randn_like(out) * (noise_power**0.5)
        return out + noise
    if name == "time_shift":
        shift = int(severity)
        return torch.roll(out, shifts=shift, dims=-1)
    if name == "mel_mask":
        frac = float(severity)
        _, h, w = out.shape
        mask_h = max(1, int(h * frac))
        mask_w = max(1, int(w * frac))
        y0 = int(rng.integers(0, max(1, h - mask_h)))
        x0 = int(rng.integers(0, max(1, w - mask_w)))
        out[:, y0 : y0 + mask_h, x0 : x0 + mask_w] = 0.0
        return out
    if name == "compression_like":
        levels = max(8, int(256 / max(float(severity), 1.0)))
        out = (out - out.min()) / (out.max() - out.min() + 1e-8)
        out = torch.round(out * levels) / levels
        return out * 2.0 - 1.0
    raise ValueError(f"Unknown perturbation: {name}")


def list_perturbation_specs(config: dict[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [{"name": "clean", "severity": 0}]
    for item in config.get("perturbations", []):
        name = item["name"]
        for sev in item.get("severities", [0]):
            specs.append({"name": name, "severity": sev})
    return specs
