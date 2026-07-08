"""PyTorch dataset: 8_class raw audio → canonical Mel for continuous-music training."""

from __future__ import annotations

import io
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from datasets import load_dataset
from torch.utils.data import Dataset

from piano_timbre_hapa.audio.audio_to_mel import onset_energy_slice
from piano_timbre_hapa.audio.canonical_mel import (
    CanonicalMelConfig,
    audio_to_model_tensor,
    extract_center_window,
    load_mono_resampled,
)
from piano_timbre_hapa.data.metadata import EXPECTED_CLASS_NAMES

HF_NAME = "ccmusic-database/pianos"
CONFIG_8_CLASS = "8_class"


def _apply_env_augment(y: np.ndarray, sr: int) -> np.ndarray:
    """Lightweight environment augmentation (librosa/numpy only)."""
    import librosa

    out = y.copy()
    # gain jitter
    gain = random.uniform(0.7, 1.3)
    out = out * gain
    # mild EQ tilt
    if random.random() < 0.5:
        out = librosa.effects.preemphasis(out, coef=random.uniform(0.85, 0.98))
    # background noise
    if random.random() < 0.4:
        noise_level = random.uniform(0.001, 0.02)
        out = out + np.random.randn(len(out)).astype(np.float32) * noise_level
    # simple reverb via short decay tail
    if random.random() < 0.3:
        delay = int(sr * random.uniform(0.02, 0.06))
        decay = random.uniform(0.15, 0.35)
        if delay < len(out):
            rev = np.zeros_like(out)
            rev[delay:] = out[:-delay] * decay
            out = out + rev
    peak = float(np.abs(out).max())
    if peak > 1e-8:
        out = out * (0.9 / peak)
    return out.astype(np.float32)


def _mix_same_class(waves: list[np.ndarray], sr: int, window_seconds: float) -> np.ndarray:
    """Sum 2–3 same-class notes with random offsets (chord/overlap simulation)."""
    win = int(window_seconds * sr)
    canvas = np.zeros(win, dtype=np.float32)
    for w in waves:
        seg = extract_center_window(w, sr, window_seconds)
        offset = random.randint(0, max(0, win - len(seg) // 2))
        end = min(win, offset + len(seg))
        seg_len = end - offset
        canvas[offset:end] += seg[:seg_len]
    peak = float(np.abs(canvas).max())
    if peak > 1e-8:
        canvas = canvas * (0.85 / peak)
    return canvas


class ContinuousMusicDataset(Dataset):
    """8_class audio samples rendered through canonical Mel."""

    def __init__(
        self,
        split: str,
        cache_dir: str | Path,
        *,
        augment: bool = False,
        chord_prob: float = 0.35,
        env_aug_prob: float = 0.6,
        mel_cfg: CanonicalMelConfig | None = None,
    ) -> None:
        self.split = split
        self.cache_dir = Path(cache_dir)
        self.augment = augment
        self.chord_prob = chord_prob
        self.env_aug_prob = env_aug_prob
        self.mel_cfg = mel_cfg or CanonicalMelConfig()
        self.class_names = list(EXPECTED_CLASS_NAMES)

        ds = load_dataset(HF_NAME, name=CONFIG_8_CLASS, split=split, cache_dir=str(self.cache_dir))
        self._pa = ds.data
        self._labels = self._pa.column("label").to_pylist()
        self._indices = list(range(len(self._labels)))

        self._by_label: dict[int, list[int]] = defaultdict(list)
        for i, lab in enumerate(self._labels):
            self._by_label[int(lab)].append(i)

    def __len__(self) -> int:
        return len(self._indices)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def _load_wave(self, idx: int) -> np.ndarray:
        raw = self._pa.column("audio")[idx].as_py()
        arr, sr = sf.read(io.BytesIO(raw["bytes"]))
        return load_mono_resampled(arr, sr, self.mel_cfg.sample_rate)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | str]:
        idx = self._indices[index]
        label = int(self._labels[idx])
        sr = self.mel_cfg.sample_rate

        if self.augment and random.random() < self.chord_prob:
            pool = self._by_label[label]
            partners = random.sample(pool, k=min(random.randint(1, 2), len(pool)))
            waves = [self._load_wave(idx)] + [self._load_wave(p) for p in partners if p != idx]
            y = _mix_same_class(waves, sr, self.mel_cfg.note_window_seconds)
        else:
            y = self._load_wave(idx)
            if self.augment and random.random() < 0.5:
                chunks, _ = onset_energy_slice(
                    y, sr, note_window_seconds=self.mel_cfg.note_window_seconds, max_slices=3
                )
                y = chunks[0] if chunks else extract_center_window(y, sr, self.mel_cfg.note_window_seconds)
            else:
                y = extract_center_window(y, sr, self.mel_cfg.note_window_seconds)

        if self.augment and random.random() < self.env_aug_prob:
            y = _apply_env_augment(y, sr)

        tensor = audio_to_model_tensor(
            y,
            sr,
            cfg=self.mel_cfg,
            transform_name="train" if self.augment else "eval",
        )
        return {
            "image": tensor,
            "label": label,
            "class_name": self.class_names[label],
            "sample_id": f"continuous_music_{self.split}_{idx}",
        }
