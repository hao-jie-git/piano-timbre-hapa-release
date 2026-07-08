"""Construct 3-channel harmonic-aligned CNN inputs from Mel tensors."""

from __future__ import annotations

from typing import Any

import torch
import torchvision.transforms.functional as TF

from piano_timbre_hapa.audio.harmonic_mask import create_harmonic_mask


def _mel_tensor_from_pil(pil_image, image_size: int) -> torch.Tensor:
    """Grayscale Mel tensor [1, H, W] resized to image_size."""
    tensor = TF.to_tensor(pil_image)
    if tensor.shape[0] == 3:
        tensor = tensor.mean(dim=0, keepdim=True)
    tensor = TF.resize(tensor, [image_size, image_size])
    return tensor


def build_harmonic_input(
    mel_tensor: torch.Tensor,
    key_index: int,
    config: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return harmonic_input [3,H,W] and harmonic_mask [n_mels,n_frames]."""
    if mel_tensor.ndim == 3 and mel_tensor.shape[0] == 3:
        raw_mel = mel_tensor.mean(dim=0, keepdim=True)
    elif mel_tensor.ndim == 3 and mel_tensor.shape[0] == 1:
        raw_mel = mel_tensor
    elif mel_tensor.ndim == 2:
        raw_mel = mel_tensor.unsqueeze(0)
    else:
        raise ValueError(f"Expected Mel tensor [1,H,W] or [3,H,W], got {tuple(mel_tensor.shape)}")

    n_mels = int(config.get("n_mels", raw_mel.shape[1]))
    n_frames = int(config.get("n_frames", raw_mel.shape[2]))
    if raw_mel.shape[1] != n_mels or raw_mel.shape[2] != n_frames:
        raw_mel = TF.resize(raw_mel, [n_mels, n_frames])

    mask = create_harmonic_mask(
        key_index,
        n_mels=n_mels,
        n_frames=n_frames,
        fmin=float(config.get("fmin", 20.0)),
        fmax=float(config.get("fmax", 8000.0)),
        max_harmonics=int(config.get("max_harmonics", 12)),
        bandwidth_bins=float(config.get("bandwidth_bins", 1.5)),
        decay=float(config.get("decay", 0.85)),
        normalize=bool(config.get("normalize_mask", True)),
        mel_scale=str(config.get("mel_scale", "htk")),
    )

    strength = float(config.get("strength", config.get("mask_strength", 1.0)))
    mode = str(config.get("mode", "soft_attention"))
    masked = raw_mel * mask
    if mode in {"soft_attention", "raw_masked_mask"}:
        attended = raw_mel * (1.0 + strength * mask)
        harmonic_input = torch.cat([raw_mel, attended, mask.unsqueeze(0)], dim=0)
    elif mode == "residual_attention":
        residual = raw_mel + strength * masked
        harmonic_input = torch.cat([raw_mel, residual, mask.unsqueeze(0)], dim=0)
    elif mode == "two_channel_input":
        harmonic_input = torch.cat([raw_mel, masked, torch.zeros_like(raw_mel)], dim=0)
    else:
        raise ValueError(f"Unsupported harmonic input mode: {mode}")
    return harmonic_input, mask
