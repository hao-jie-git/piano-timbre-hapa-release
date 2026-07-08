"""Plots for raw audio and Mel spectrograms."""

from __future__ import annotations

from pathlib import Path

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from piano_timbre_hapa.utils.plotting import save_figure


def plot_waveform(y: np.ndarray, sr: int, output_path: Path, title: str = "Waveform") -> None:
    """Save waveform plot."""
    fig, ax = plt.subplots(figsize=(10, 3))
    times = np.arange(len(y)) / sr
    ax.plot(times, y, linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_mel_spectrogram(
    log_mel: np.ndarray,
    sr: int,
    hop_length: int,
    output_path: Path,
    title: str = "Log-Mel Spectrogram",
) -> None:
    """Save Mel spectrogram image."""
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(
        log_mel,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        ax=ax,
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_stft_spectrogram(
    y: np.ndarray,
    sr: int,
    output_path: Path,
    n_fft: int = 2048,
    hop_length: int = 512,
    title: str = "STFT Magnitude",
) -> None:
    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    log_stft = librosa.amplitude_to_db(stft, ref=np.max)
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(log_stft, sr=sr, hop_length=hop_length, x_axis="time", y_axis="hz", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_mfcc_heatmap(
    y: np.ndarray,
    sr: int,
    output_path: Path,
    n_mfcc: int = 20,
    n_fft: int = 2048,
    hop_length: int = 512,
    title: str = "MFCC",
) -> None:
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(mfcc, x_axis="time", ax=ax)
    fig.colorbar(img, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_energy_curve(
    y: np.ndarray,
    sr: int,
    output_path: Path,
    frame_length: int = 2048,
    hop_length: int = 512,
    title: str = "RMS Energy",
) -> None:
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(times, rms)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RMS")
    ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_audio_analysis_bundle(
    y: np.ndarray,
    sr: int,
    output_dir: Path,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_waveform(y, sr, output_dir / "waveform.png")
    plot_stft_spectrogram(y, sr, output_dir / "stft_spectrogram.png", n_fft=n_fft, hop_length=hop_length)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    plot_mel_spectrogram(log_mel, sr, hop_length, output_dir / "mel_spectrogram.png")
    plot_mfcc_heatmap(y, sr, output_dir / "mfcc_heatmap.png", n_fft=n_fft, hop_length=hop_length)
    plot_energy_curve(y, sr, output_dir / "energy_curve.png", frame_length=n_fft, hop_length=hop_length)
