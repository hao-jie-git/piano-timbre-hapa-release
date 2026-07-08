"""Hand-crafted DSP features from mono audio waveforms."""

from __future__ import annotations

import numpy as np
import librosa


def _safe_stats(x: np.ndarray) -> tuple[float, float]:
    if x.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(x)), float(np.std(x))


def extract_dsp_feature_dict(
    y: np.ndarray,
    sr: int,
    *,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mfcc: int = 20,
    n_chroma: int = 12,
    n_mels: int = 128,
) -> dict[str, float]:
    """Extract feat_* columns from a mono waveform."""
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError("Empty or non-finite waveform.")

    feats: dict[str, float] = {}
    feats["feat_duration"] = float(len(y) / sr)

    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    feats["feat_rms_mean"], feats["feat_rms_std"] = _safe_stats(rms)

    zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop_length)[0]
    feats["feat_zcr_mean"], feats["feat_zcr_std"] = _safe_stats(zcr)

    feats["feat_amplitude_mean"] = float(np.mean(y))
    feats["feat_amplitude_std"] = float(np.std(y))
    feats["feat_amplitude_max"] = float(np.max(y))
    feats["feat_amplitude_min"] = float(np.min(y))

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    feats["feat_spectral_centroid_mean"], feats["feat_spectral_centroid_std"] = _safe_stats(centroid)

    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    feats["feat_spectral_bandwidth_mean"], feats["feat_spectral_bandwidth_std"] = _safe_stats(bandwidth)

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    feats["feat_spectral_rolloff_mean"], feats["feat_spectral_rolloff_std"] = _safe_stats(rolloff)

    flatness = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_length)[0]
    feats["feat_spectral_flatness_mean"], feats["feat_spectral_flatness_std"] = _safe_stats(flatness)

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
    feats["feat_spectral_contrast_mean"] = float(np.mean(contrast))
    feats["feat_spectral_contrast_std"] = float(np.std(contrast))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    for i in range(n_mfcc):
        idx = i + 1
        feats[f"feat_mfcc_{idx:02d}_mean"] = float(np.mean(mfcc[i]))
        feats[f"feat_mfcc_{idx:02d}_std"] = float(np.std(mfcc[i]))

    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_chroma=n_chroma)
    for i in range(n_chroma):
        idx = i + 1
        feats[f"feat_chroma_{idx:02d}_mean"] = float(np.mean(chroma[i]))
        feats[f"feat_chroma_{idx:02d}_std"] = float(np.std(chroma[i]))

    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    power = stft**2
    frame_energy = np.sum(power, axis=0)
    feats["feat_zero_energy_ratio"] = float(np.mean(frame_energy < 1e-10))

    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    mel_power = mel_spec / (np.sum(mel_spec, axis=0, keepdims=True) + 1e-10)
    n_bands = mel_spec.shape[0]
    low = mel_spec[: n_bands // 3].sum()
    mid = mel_spec[n_bands // 3 : 2 * n_bands // 3].sum()
    high = mel_spec[2 * n_bands // 3 :].sum()
    total = low + mid + high + 1e-10
    feats["feat_low_band_energy_ratio"] = float(low / total)
    feats["feat_mid_band_energy_ratio"] = float(mid / total)
    feats["feat_high_band_energy_ratio"] = float(high / total)

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    if onset_env.size:
        attack_idx = int(np.argmax(onset_env))
        feats["feat_attack_time_estimate"] = float(attack_idx * hop_length / sr)
    else:
        feats["feat_attack_time_estimate"] = float("nan")

    env = np.abs(librosa.effects.preemphasis(y))
    if env.size > hop_length:
        tail = env[len(env) // 2 :]
        x_axis = np.arange(tail.size)
        slope = np.polyfit(x_axis, tail + 1e-8, 1)[0]
        feats["feat_decay_slope_estimate"] = float(slope)
    else:
        feats["feat_decay_slope_estimate"] = float("nan")

    for key, value in list(feats.items()):
        if not np.isfinite(value):
            feats[key] = 0.0
    return feats
