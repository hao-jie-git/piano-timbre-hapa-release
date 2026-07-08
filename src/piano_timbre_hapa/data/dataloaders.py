"""DataLoader builders for piano Mel datasets."""

from __future__ import annotations

from pathlib import Path

from piano_timbre_hapa.data.piano_mel_dataset import PianoMelDataset
from torch.utils.data import DataLoader

DEFAULT_HF_NAME = "ccmusic-database/pianos"


def build_dataloader(
    config_name: str,
    split: str,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    transform_name: str,
    dataset_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    hf_name: str = DEFAULT_HF_NAME,
    image_size: int = 224,
    augmentation: dict | None = None,
    pitch_zone: dict | None = None,
    harmonic_input: dict | None = None,
) -> DataLoader:
    """Build a DataLoader for the requested dataset config and split."""
    if cache_dir is None:
        if dataset_root is None:
            raise ValueError("cache_dir or dataset_root must be provided.")
        cache_dir = Path(dataset_root) / "hf_datasets_cache"

    dataset = PianoMelDataset(
        hf_name=hf_name,
        config_name=config_name,
        split=split,
        cache_dir=cache_dir,
        transform_name=transform_name,
        image_size=image_size,
        augmentation=augmentation,
        pitch_zone=pitch_zone,
        harmonic_input=harmonic_input,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
    )
