"""Compute waveform and spectral visualization data from uploaded audio."""

from __future__ import annotations

import librosa
import numpy as np

from apps.api.services.audio_preprocess import AudioPreprocessService


def _downsample_series(values: np.ndarray, max_points: int = 1600) -> list[float]:
    if values.size <= max_points:
        return [float(x) for x in values]
    indices = np.linspace(0, values.size - 1, max_points).astype(int)
    return [float(values[i]) for i in indices]


def _matrix_payload(matrix: np.ndarray, max_rows: int = 96, max_cols: int = 160) -> list[list[float]]:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.shape[0] > max_rows:
        row_idx = np.linspace(0, arr.shape[0] - 1, max_rows).astype(int)
        arr = arr[row_idx]
    if arr.shape[1] > max_cols:
        col_idx = np.linspace(0, arr.shape[1] - 1, max_cols).astype(int)
        arr = arr[:, col_idx]
    return [[float(x) for x in row] for row in arr]


class SignalVisualizationService:
    def _load(self, session_id: str) -> tuple[np.ndarray, int, dict]:
        info = AudioPreprocessService().get_session_info(session_id)
        path = AudioPreprocessService().get_processed_path(session_id)
        y, sr = librosa.load(path, sr=int(info["sample_rate"]), mono=True)
        return y, sr, info

    def waveform(self, session_id: str) -> dict:
        y, sr, _info = self._load(session_id)
        return {
            "available": True,
            "sample_rate": sr,
            "time": _downsample_series(np.arange(len(y), dtype=np.float32) / sr),
            "amplitude": _downsample_series(y),
            "description": "波形展示音频随时间变化的振幅。",
        }

    def stft(self, session_id: str) -> dict:
        y, sr, _info = self._load(session_id)
        n_fft = 2048
        hop_length = 512
        spec = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
        db = librosa.amplitude_to_db(spec, ref=np.max)
        return {
            "available": True,
            "sample_rate": sr,
            "n_fft": n_fft,
            "hop_length": hop_length,
            "frequencies": _downsample_series(librosa.fft_frequencies(sr=sr, n_fft=n_fft), 96),
            "times": _downsample_series(librosa.frames_to_time(np.arange(db.shape[1]), sr=sr, hop_length=hop_length), 160),
            "values": _matrix_payload(db),
            "description": "STFT 频谱展示不同频率在时间上的能量变化。",
        }

    def mel(self, session_id: str) -> dict:
        y, sr, _info = self._load(session_id)
        n_fft = 2048
        hop_length = 512
        n_mels = 128
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
        db = librosa.power_to_db(mel, ref=np.max)
        return {
            "available": True,
            "sample_rate": sr,
            "n_fft": n_fft,
            "hop_length": hop_length,
            "mel_bins": n_mels,
            "times": _downsample_series(librosa.frames_to_time(np.arange(db.shape[1]), sr=sr, hop_length=hop_length), 160),
            "values": _matrix_payload(db),
            "description": "Mel 频谱更贴近人耳听感，是模型分析的重要输入。",
        }

    def mfcc(self, session_id: str) -> dict:
        y, sr, _info = self._load(session_id)
        hop_length = 512
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=hop_length)
        return {
            "available": True,
            "sample_rate": sr,
            "hop_length": hop_length,
            "coefficients": 20,
            "times": _downsample_series(librosa.frames_to_time(np.arange(mfcc.shape[1]), sr=sr, hop_length=hop_length), 160),
            "values": _matrix_payload(mfcc, max_rows=20),
            "description": "MFCC 用较少系数概括音色相关的谱包络信息。",
        }

    def harmonic(self, session_id: str) -> dict:
        mel = self.mel(session_id)
        values = np.asarray(mel["values"], dtype=np.float32)
        mask = np.clip((values - values.min()) / max(float(values.max() - values.min()), 1e-8), 0, 1)
        enhanced = values * (1.0 + 0.4 * mask)
        return {
            "available": True,
            "method": "energy_attention_estimate",
            "mask": _matrix_payload(mask),
            "enhanced": _matrix_payload(enhanced),
            "description": "谐波注意力图为基于当前 Mel 能量的近似可视化，用于辅助观察，不替代 HAPA 模型判断。",
        }
