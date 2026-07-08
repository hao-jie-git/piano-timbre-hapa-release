"""Image transforms for Mel spectrogram inputs."""

from __future__ import annotations

from typing import Any, Callable

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def mel_to_pil(mel: object) -> Image.Image:
    """Convert dataset mel field to PIL Image."""
    if isinstance(mel, Image.Image):
        return mel.convert("RGB")
    raise TypeError(f"Unsupported mel type: {type(mel).__name__}")


class FrequencyMask:
    """Mask horizontal frequency bands (SpecAugment-style on Mel image)."""

    def __init__(self, max_width: int = 24) -> None:
        self.max_width = max_width

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.max_width <= 0:
            return img
        width, height = img.size
        mask_w = int(torch.randint(1, self.max_width + 1, (1,)).item())
        x0 = int(torch.randint(0, max(1, width - mask_w + 1), (1,)).item())
        tensor = TF.to_tensor(img)
        tensor[:, :, x0 : x0 + mask_w] = 0.0
        return TF.to_pil_image(tensor)


class TimeMask:
    """Mask vertical time bands on Mel image."""

    def __init__(self, max_height: int = 24) -> None:
        self.max_height = max_height

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.max_height <= 0:
            return img
        width, height = img.size
        mask_h = int(torch.randint(1, self.max_height + 1, (1,)).item())
        y0 = int(torch.randint(0, max(1, height - mask_h + 1), (1,)).item())
        tensor = TF.to_tensor(img)
        tensor[:, y0 : y0 + mask_h, :] = 0.0
        return TF.to_pil_image(tensor)


def build_transform(
    transform_name: str,
    image_size: int = 224,
    augmentation: dict[str, Any] | None = None,
) -> Callable[[Image.Image], torch.Tensor]:
    """Build train or eval transform pipeline."""
    resize = T.Resize((image_size, image_size))
    to_tensor = T.ToTensor()
    normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    aug_cfg = augmentation or {}
    aug_enabled = bool(aug_cfg.get("enabled", False))

    if transform_name in ("train", "default") and aug_enabled:
        transforms: list[Any] = [resize]
        if bool(aug_cfg.get("random_crop", True)):
            crop_scale = float(aug_cfg.get("crop_scale", 0.9))
            transforms.append(T.RandomResizedCrop(image_size, scale=(crop_scale, 1.0)))
        if bool(aug_cfg.get("color_jitter", True)):
            transforms.append(
                T.ColorJitter(
                    brightness=float(aug_cfg.get("brightness", 0.1)),
                    contrast=float(aug_cfg.get("contrast", 0.1)),
                )
            )
        if bool(aug_cfg.get("freq_mask", True)):
            transforms.append(FrequencyMask(max_width=int(aug_cfg.get("freq_mask_width", 24))))
        if bool(aug_cfg.get("time_mask", True)):
            transforms.append(TimeMask(max_height=int(aug_cfg.get("time_mask_height", 24))))
        transforms.extend([to_tensor, normalize])
        return T.Compose(transforms)

    if transform_name in ("train", "default", "eval", "validation", "test"):
        return T.Compose([resize, to_tensor, normalize])

    raise ValueError(f"Unknown transform_name: {transform_name}")


def ensure_three_channels(tensor: torch.Tensor) -> torch.Tensor:
    """Replicate single-channel tensor to 3 channels."""
    if tensor.ndim != 3:
        raise ValueError(f"Expected CHW tensor, got shape {tuple(tensor.shape)}")
    if tensor.shape[0] == 3:
        return tensor
    if tensor.shape[0] == 1:
        return tensor.repeat(3, 1, 1)
    raise ValueError(f"Expected 1 or 3 channels, got {tensor.shape[0]}")
