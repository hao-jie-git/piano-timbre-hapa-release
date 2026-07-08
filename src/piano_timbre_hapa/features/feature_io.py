"""I/O helpers for DSP feature CSV tables and HF audio decoding."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from datasets import Audio, Dataset

from piano_timbre_hapa.audio.audio_io import normalize_waveform
from piano_timbre_hapa.data.metadata import SCORE_FIELDS


def decode_hf_audio(audio_field: dict[str, Any], target_sr: int) -> tuple[np.ndarray, int]:
    """Decode Hugging Face Audio column dict to mono float32 waveform."""
    if not isinstance(audio_field, dict):
        raise TypeError(f"Expected audio dict, got {type(audio_field)}")

    if audio_field.get("array") is not None:
        y = np.asarray(audio_field["array"], dtype=np.float32)
        sr = int(audio_field.get("sampling_rate", target_sr))
    elif audio_field.get("bytes"):
        y, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32", always_2d=False)
        y = np.asarray(y, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        sr = int(sr)
    elif audio_field.get("path"):
        y, sr = sf.read(audio_field["path"], dtype="float32", always_2d=False)
        y = np.asarray(y, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        sr = int(sr)
    else:
        raise ValueError("Audio field has no array, bytes, or path.")

    if y.size == 0:
        raise ValueError("Decoded audio is empty.")

    if sr != target_sr:
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return normalize_waveform(y), sr


def prepare_audio_dataset(ds: Dataset) -> Dataset:
    """Use decode=False and manual decode via soundfile (no torchcodec required)."""
    if "audio" not in ds.features:
        return ds
    return ds.cast_column("audio", Audio(decode=False))


def feature_column_names(n_mfcc: int = 20, n_chroma: int = 12) -> list[str]:
    """Return ordered feat_* column names."""
    from piano_timbre_hapa.features.dsp_features import extract_dsp_feature_dict

    dummy = np.sin(2 * np.pi * 440 * np.linspace(0, 0.5, 11025)).astype(np.float32)
    keys = list(extract_dsp_feature_dict(dummy, 22050, n_mfcc=n_mfcc, n_chroma=n_chroma).keys())
    return sorted(keys)


def metadata_columns() -> list[str]:
    return [
        "split",
        "row_id",
        "label",
        "class_name",
        "pitch",
        "zone_label",
        "zone_name",
        *SCORE_FIELDS,
        "audio_duration",
        "sample_rate",
        "source_id",
    ]


def save_features_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_features_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Feature CSV not found: {path}")
    return pd.read_csv(path)


def validate_feature_frame(df: pd.DataFrame) -> list[str]:
    """Return list of validation issues."""
    issues: list[str] = []
    feat_cols = [c for c in df.columns if c.startswith("feat_")]
    if not feat_cols:
        issues.append("No feat_* columns found.")
        return issues

    values = df[feat_cols].to_numpy(dtype=np.float64)
    if np.isnan(values).any():
        issues.append("NaN values in feature matrix.")
    if np.isinf(values).any():
        issues.append("Inf values in feature matrix.")

    for col in feat_cols:
        if df[col].nunique(dropna=True) <= 1:
            issues.append(f"Constant feature column: {col}")
    return issues
