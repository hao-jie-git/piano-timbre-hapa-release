"""Convert waveforms to Mel spectrograms for CNN inference."""

from __future__ import annotations

from pathlib import Path

import librosa
import matplotlib
import numpy as np
import torch
from PIL import Image

from piano_timbre_hapa.audio.audio_io import load_audio, normalize_waveform
from piano_timbre_hapa.data.transforms import build_transform, ensure_three_channels

# Rendering parameters of the ccmusic-database/pianos `mel` image field, recovered
# by matching the dataset-provided Mel images against librosa renderings of the same
# audio (8_class provides both `audio` and `mel`). The eval-protocol CNN/HAPA models
# were trained on those images, so serving must render Mel identically or they collapse.
DATASET_MEL_SAMPLE_RATE = 44100
DATASET_MEL_N_FFT = 2048
DATASET_MEL_HOP_LENGTH = 512
DATASET_MEL_N_MELS = 128

# The eval-protocol CNN/HAPA models are note-level classifiers. For whole-clip
# classification, cap the audio used (and the excerpt used for pyin key estimation)
# so long uploads stay responsive — use the continuous_music model for long passages.
EVAL_MAX_SECONDS = 12.0
EVAL_KEY_EST_SECONDS = 4.0


def slice_audio(
    y: np.ndarray,
    sr: int,
    window_seconds: float,
    hop_seconds: float,
) -> list[np.ndarray]:
    """Slice waveform into overlapping windows."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive.")
    window_samples = int(window_seconds * sr)
    hop_samples = max(1, int(hop_seconds * sr))
    if y.size < window_samples:
        return [y.copy()]

    slices: list[np.ndarray] = []
    start = 0
    while start + window_samples <= y.size:
        slices.append(y[start : start + window_samples].copy())
        start += hop_samples
    if not slices or start < y.size:
        tail = y[-window_samples:].copy()
        if not slices or not np.array_equal(slices[-1], tail):
            slices.append(tail)
    return slices


def waveform_to_log_mel(
    y: np.ndarray,
    sr: int,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Compute log-power Mel spectrogram (freq x time)."""
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float32)


def log_mel_to_pil(log_mel: np.ndarray) -> Image.Image:
    """Convert log-mel array to viridis RGB PIL image for torchvision transforms.

    The ccmusic-database Mel fields are RGB images close to matplotlib's
    viridis mapping. Matching that color distribution matters for checkpoints
    trained on the dataset-provided Mel images.
    """
    mel_min = float(log_mel.min())
    mel_max = float(log_mel.max())
    if mel_max - mel_min < 1e-8:
        norm = np.zeros_like(log_mel)
    else:
        norm = (log_mel - mel_min) / (mel_max - mel_min)
    rgb = matplotlib.colormaps["viridis"](norm)[..., :3]
    image = (rgb * 255.0).astype(np.uint8)
    return Image.fromarray(image).convert("RGB")


def mel_to_model_tensor(
    mel: np.ndarray,
    image_size: int = 224,
    augmentation: dict | None = None,
) -> torch.Tensor:
    """Apply eval transforms and return CHW float tensor."""
    pil_image = log_mel_to_pil(mel) if mel.ndim == 2 else mel
    if isinstance(pil_image, np.ndarray):
        pil_image = log_mel_to_pil(pil_image)
    transform = build_transform("eval", image_size=image_size, augmentation=augmentation)
    tensor = transform(pil_image)
    return ensure_three_channels(tensor).to(dtype=torch.float32)


def waveform_to_eval_mel_image(
    y: np.ndarray,
    sr: int,
    n_fft: int = DATASET_MEL_N_FFT,
    hop_length: int = DATASET_MEL_HOP_LENGTH,
    n_mels: int = DATASET_MEL_N_MELS,
) -> Image.Image:
    """Render a Mel image in the ccmusic `eval` style: **magma** colormap with
    **low frequency at the bottom** (librosa/``specshow`` convention).

    The eval-protocol checkpoints (squeezenet/resnet18/HAPA) were trained on magma
    ``specshow`` figures. Matching the colormap and the low-freq-at-bottom
    orientation is what prevents the single-class collapse; the exact mel-axis
    pixel warping is not needed (verified empirically), so we map the raw log-Mel
    array directly for speed instead of rendering a matplotlib figure per slice.
    """
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_min = float(mel_db.min())
    mel_max = float(mel_db.max())
    if mel_max - mel_min < 1e-8:
        norm = np.zeros_like(mel_db)
    else:
        norm = (mel_db - mel_min) / (mel_max - mel_min)
    norm = np.flipud(norm)  # low frequency at the bottom, matching specshow's mel axis
    rgb = matplotlib.colormaps["magma"](norm)[..., :3]
    return Image.fromarray((rgb * 255.0).astype(np.uint8)).convert("RGB")


def waveform_to_eval_mel_tensor(
    y: np.ndarray,
    sr: int,
    image_size: int = 224,
    n_fft: int = DATASET_MEL_N_FFT,
    hop_length: int = DATASET_MEL_HOP_LENGTH,
    n_mels: int = DATASET_MEL_N_MELS,
) -> torch.Tensor:
    """Render eval-style Mel image and apply the eval transform → CHW tensor."""
    pil_image = waveform_to_eval_mel_image(y, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    transform = build_transform("eval", image_size=image_size)
    tensor = transform(pil_image)
    return ensure_three_channels(tensor).to(dtype=torch.float32)


def onset_energy_slice(
    y: np.ndarray,
    sr: int,
    note_window_seconds: float = 0.5,
    pre_onset_seconds: float = 0.03,
    min_energy_db: float = -45.0,
    min_note_gap_seconds: float = 0.12,
    max_slices: int = 60,
) -> tuple[list[np.ndarray], list[dict]]:
    """Event-driven slicing for continuous piano music.

    Detects note onsets with librosa, extracts a short window after each onset,
    filters out low-energy frames (silence / decay tails), and deduplicates
    onsets that are too close together.  Returns up to *max_slices* chunks
    ordered by descending RMS energy (highest-quality notes first).

    Parameters
    ----------
    y: mono waveform
    sr: sample rate
    note_window_seconds: window length extracted per onset (default 0.5 s)
    pre_onset_seconds: how far before each onset to start the window (default 0.03 s)
    min_energy_db: RMS threshold relative to the loudest chunk, in dB (default -45 dB)
    min_note_gap_seconds: minimum gap between two consecutive onsets (default 0.12 s)
    max_slices: maximum number of chunks to return
    """
    window_samples = int(note_window_seconds * sr)
    pre_samples = int(pre_onset_seconds * sr)
    gap_samples = int(min_note_gap_seconds * sr)

    onset_frames = librosa.onset.onset_detect(
        y=y, sr=sr,
        units="samples",
        backtrack=True,
        hop_length=256,
        pre_max=10, post_max=10, pre_avg=100, post_avg=100, delta=0.07, wait=10,
    )
    if len(onset_frames) == 0:
        onset_frames = np.array([0])

    # deduplicate onsets too close together
    deduped: list[int] = []
    for s in sorted(int(x) for x in onset_frames):
        if not deduped or s - deduped[-1] >= gap_samples:
            deduped.append(s)

    chunks: list[np.ndarray] = []
    meta_list: list[dict] = []
    rms_list: list[float] = []
    for idx, onset in enumerate(deduped):
        start = max(0, onset - pre_samples)
        end = start + window_samples
        if end > len(y):
            if len(y) - start < window_samples // 2:
                continue
            chunk = np.zeros(window_samples, dtype=y.dtype)
            chunk[: len(y) - start] = y[start:]
        else:
            chunk = y[start:end].copy()
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        chunks.append(chunk)
        meta_list.append({"slice_index": idx, "start_sample": int(start), "num_samples": window_samples})
        rms_list.append(rms)

    if not chunks:
        fallback = y[:window_samples].copy() if len(y) >= window_samples else np.pad(y, (0, window_samples - len(y)))
        return [fallback], [{"slice_index": 0, "start_sample": 0, "num_samples": window_samples}]

    rms_arr = np.array(rms_list)
    rms_db = 20.0 * np.log10(np.maximum(rms_arr / (rms_arr.max() + 1e-12), 1e-12))
    keep_mask = rms_db >= min_energy_db

    if not keep_mask.any():
        keep_mask = rms_db >= rms_db.max() - 20.0

    filtered_chunks = [c for c, k in zip(chunks, keep_mask) if k]
    filtered_meta = [m for m, k in zip(meta_list, keep_mask) if k]
    filtered_rms = rms_arr[keep_mask]

    order = np.argsort(filtered_rms)[::-1][:max_slices]
    out_chunks = [filtered_chunks[i] for i in order]
    out_meta = [filtered_meta[i] for i in order]
    for new_idx, m in enumerate(out_meta):
        m["slice_index"] = new_idx

    return out_chunks, out_meta


def audio_path_to_slice_tensors(
    path: Path,
    audio_cfg: dict,
) -> tuple[list[torch.Tensor], list[dict]]:
    """Load audio file and return per-slice model tensors with metadata."""
    sample_rate = int(audio_cfg.get("sample_rate", 22050))
    y, sr = load_audio(path, sample_rate=sample_rate)
    y = normalize_waveform(y)

    window_seconds = float(audio_cfg.get("window_seconds", 0.18))
    hop_seconds = float(audio_cfg.get("hop_seconds", window_seconds))
    slices = slice_audio(y, sr, window_seconds=window_seconds, hop_seconds=hop_seconds)

    n_mels = int(audio_cfg.get("n_mels", 128))
    n_fft = int(audio_cfg.get("n_fft", 2048))
    hop_length = int(audio_cfg.get("hop_length", 512))
    image_size = int(audio_cfg.get("image_size", 224))
    # "eval_magma" reproduces the ccmusic eval Mel-image style (magma, low freq at
    # bottom); "raw" keeps the legacy viridis raw-array rendering.
    render_mode = str(audio_cfg.get("mel_render", "raw"))

    tensors: list[torch.Tensor] = []
    meta: list[dict] = []
    for index, chunk in enumerate(slices):
        if render_mode == "eval_magma":
            tensor = waveform_to_eval_mel_tensor(
                chunk, sr=sr, image_size=image_size, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
            )
        else:
            log_mel = waveform_to_log_mel(
                chunk,
                sr=sr,
                n_mels=n_mels,
                n_fft=n_fft,
                hop_length=hop_length,
            )
            tensor = mel_to_model_tensor(log_mel, image_size=image_size)
        tensors.append(tensor)
        meta.append(
            {
                "slice_index": index,
                "start_sample": index * int(hop_seconds * sr),
                "num_samples": len(chunk),
            }
        )
    return tensors, meta
