"""PyTorch Dataset for piano Mel spectrogram classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from datasets import Audio, Dataset
import torch
from torch.utils.data import Dataset as TorchDataset

from piano_timbre_hapa.data.download import load_dataset_split
from piano_timbre_hapa.data.label_mapping import extract_class_mapping_from_dataset
from piano_timbre_hapa.data.metadata import SCORE_FIELDS
from piano_timbre_hapa.audio.pitch_zone import pitch_to_zone, pitch_zone_config_from_dict
from piano_timbre_hapa.data.harmonic_transforms import _mel_tensor_from_pil, build_harmonic_input
from piano_timbre_hapa.data.transforms import build_transform, ensure_three_channels, mel_to_pil


class PianoMelDataset(TorchDataset):
    """Mel spectrogram dataset returning tensors for CNN training."""

    def __init__(
        self,
        hf_name: str,
        config_name: str,
        split: str,
        cache_dir: str | Path,
        transform_name: str = "eval",
        image_size: int = 224,
        transform: Callable | None = None,
        augmentation: dict | None = None,
        pitch_zone: dict | None = None,
        harmonic_input: dict | None = None,
    ) -> None:
        self.hf_name = hf_name
        self.config_name = config_name
        self.split = split
        self.cache_dir = Path(cache_dir)
        self.image_size = image_size
        self.transform = transform or build_transform(
            transform_name,
            image_size=image_size,
            augmentation=augmentation,
        )

        self._ds: Dataset = load_dataset_split(hf_name, config_name, split, cache_dir)
        if config_name == "8_class" and "audio" in self._ds.features:
            self._ds = self._ds.cast_column("audio", Audio(decode=False))
        self._mapping = extract_class_mapping_from_dataset(self._ds)
        self._class_names: list[str] = self._mapping["class_names"]
        self._pitch_zone_cfg = pitch_zone_config_from_dict(pitch_zone)
        self._harmonic_cfg = dict(harmonic_input or {})
        self._harmonic_enabled = bool(self._harmonic_cfg.get("enabled", False))

    def __len__(self) -> int:
        return len(self._ds)

    @property
    def class_names(self) -> list[str]:
        return self._class_names

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._ds[int(index)]
        pil_image = mel_to_pil(row["mel"])
        label = int(row["label"])
        pitch = row["pitch"]
        zone_label, zone_name, key_index = pitch_to_zone(
            pitch,
            pitch_format=self._pitch_zone_cfg["pitch_format"],
            boundaries=self._pitch_zone_cfg["boundaries"],
        )
        scores = torch.tensor(
            [float(row[field]) for field in SCORE_FIELDS],
            dtype=torch.float32,
        )

        harmonic_mask = None
        harmonic_input_tensor = None
        if self._harmonic_enabled:
            raw_mel = _mel_tensor_from_pil(pil_image, self.image_size)
            h_cfg = {
                **self._harmonic_cfg,
                "n_mels": int(self._harmonic_cfg.get("n_mels", raw_mel.shape[1])),
                "n_frames": int(self._harmonic_cfg.get("n_frames", raw_mel.shape[2])),
            }
            harmonic_input_tensor, harmonic_mask = build_harmonic_input(raw_mel, key_index, h_cfg)
            image = harmonic_input_tensor.to(dtype=torch.float32)
        else:
            image = self.transform(pil_image)
            image = ensure_three_channels(image).to(dtype=torch.float32)

        sample = {
            "image": image,
            "label": label,
            "pitch": int(pitch) if isinstance(pitch, (int, float)) else pitch,
            "key_index": key_index,
            "zone_label": zone_label,
            "zone_name": zone_name,
            "scores": scores,
            "class_name": self._class_names[label],
            "sample_id": f"{self.config_name}_{self.split}_{index}",
            "split": self.split,
            "config_name": self.config_name,
        }
        if harmonic_mask is not None:
            sample["harmonic_mask"] = harmonic_mask
        if harmonic_input_tensor is not None:
            sample["harmonic_input"] = harmonic_input_tensor
        return sample
