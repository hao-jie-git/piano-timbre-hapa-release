"""Audio upload, validation, and preprocessing service."""

from __future__ import annotations

import re
import shutil
import subprocess
import uuid
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import librosa
import numpy as np
import soundfile as sf

from apps.api.config import settings
from apps.api.errors import ApiError

SUPPORTED_EXTENSIONS = {".wav", ".wave", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".aiff", ".aif"}


def safe_filename(name: str) -> str:
    stem = Path(name).stem or "audio"
    suffix = Path(name).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "audio"
    return f"{stem[:80]}{suffix}"


def _step(name: str, status: str, message: str) -> dict:
    return {"name": name, "status": status, "message": message}


class AudioPreprocessService:
    def __init__(self) -> None:
        settings.ensure_runtime_dirs()

    def save_upload(self, filename: str, file_obj: BinaryIO) -> dict:
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ApiError(
                "UNSUPPORTED_AUDIO_FORMAT",
                f"暂不支持该格式。支持格式：{', '.join(sorted(SUPPORTED_EXTENSIONS))}",
                415,
            )

        session_id = uuid.uuid4().hex
        session_dir = settings.upload_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        original_path = session_dir / safe_filename(filename)
        with original_path.open("wb") as output:
            shutil.copyfileobj(file_obj, output)

        info, steps = self.preprocess(session_id, original_path)
        return {"session_id": session_id, "audio_info": info, "steps": steps}

    def get_session_info(self, session_id: str) -> dict:
        session_dir = settings.upload_dir / session_id
        info_path = session_dir / "audio_info.json"
        if not info_path.is_file():
            raise ApiError("SESSION_NOT_FOUND", "没有找到该音频会话，请重新上传。", 404)
        import json

        return json.loads(info_path.read_text(encoding="utf-8"))

    def get_processed_path(self, session_id: str) -> Path:
        info = self.get_session_info(session_id)
        path = Path(info["processed_path"])
        if not path.is_file():
            raise ApiError("PROCESSED_AUDIO_NOT_FOUND", "预处理音频不存在，请重新上传。", 404)
        return path

    def preprocess(self, session_id: str, original_path: Path) -> tuple[dict, list[dict]]:
        import json

        steps = [_step("读取音频", "pending", "准备读取用户上传音频。")]
        decoded_by = "soundfile"
        try:
            y_native, native_sr = sf.read(original_path, dtype="float32", always_2d=False)
            steps[0] = _step("读取音频", "success", "音频读取成功。")
        except Exception as exc:
            try:
                y_native, native_sr = librosa.load(original_path, sr=None, mono=False)
                decoded_by = "librosa"
                steps[0] = _step("读取音频", "success", "音频读取成功。")
            except Exception as fallback_exc:
                try:
                    y_native, native_sr = self._decode_with_bundled_ffmpeg(original_path)
                    decoded_by = "soundfile"
                    steps[0] = _step("读取音频", "success", "音频通过内置 ffmpeg 解码成功。")
                except Exception as ffmpeg_exc:
                    steps[0] = _step("读取音频", "failed", f"音频读取失败：{ffmpeg_exc}")
                    raise ApiError("AUDIO_READ_FAILED", f"音频读取失败：{ffmpeg_exc}", 400) from fallback_exc

        y_arr = np.asarray(y_native, dtype=np.float32)
        if y_arr.ndim == 1:
            channels = 1
            y_mono = y_arr
        elif decoded_by == "soundfile":
            # soundfile returns [samples, channels]; average channels without collapsing time.
            channels = int(y_arr.shape[1])
            y_mono = y_arr.mean(axis=1)
        else:
            # librosa with mono=False returns [channels, samples].
            channels = int(y_arr.shape[0])
            y_mono = librosa.to_mono(y_arr)
        steps.append(_step("转单声道", "success", "已转换为单声道用于模型分析。"))

        target_sr = 22050
        if native_sr != target_sr:
            y = librosa.resample(y_mono, orig_sr=int(native_sr), target_sr=target_sr)
            steps.append(_step("重采样", "success", f"已从 {native_sr} Hz 重采样到 {target_sr} Hz。"))
        else:
            y = y_mono
            steps.append(_step("重采样", "success", "采样率已符合模型输入。"))

        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 1e-8:
            y = y * (0.99 / peak)
        steps.append(_step("归一化", "success", "已进行峰值归一化，保留原始文件。"))

        rms = float(np.sqrt(np.mean(np.square(y)))) if y.size else 0.0
        clipped = bool(peak >= 0.999)
        low_energy = bool(rms < 1e-4)
        quality_status = "warning" if clipped or low_energy else "success"
        quality_msg = "检测到削波或能量过低，建议谨慎解读结果。" if quality_status == "warning" else "音频质量检查通过。"
        steps.append(_step("质量检测", quality_status, quality_msg))

        processed_path = original_path.parent / "processed_float.wav"
        sf.write(processed_path, y, target_sr, subtype="FLOAT")
        info = {
            "session_id": session_id,
            "file_name": original_path.name,
            "format": original_path.suffix.lower().lstrip("."),
            "file_size_bytes": original_path.stat().st_size,
            "sample_rate": target_sr,
            "original_sample_rate": int(native_sr),
            "channels": channels,
            "duration_seconds": float(len(y) / target_sr) if target_sr else 0.0,
            "peak": float(np.max(np.abs(y))) if y.size else 0.0,
            "rms": rms,
            "clipped": clipped,
            "low_energy": low_energy,
            "original_path": str(original_path),
            "processed_path": str(processed_path),
            "conversion_note": (
                "原始文件已完整保留；分析副本保存为 32-bit float WAV，不再进行 MP3/AAC 等有损再编码。"
                "若源文件本身是 MP3/M4A/AAC，无法恢复其编码前信息。"
            ),
        }
        (original_path.parent / "audio_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        return info, steps

    @staticmethod
    def _decode_with_bundled_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-f",
                "wav",
                "-acodec",
                "pcm_f32le",
                "-",
            ],
            check=True,
            capture_output=True,
        )
        y, sr = sf.read(BytesIO(proc.stdout), dtype="float32", always_2d=False)
        return y, int(sr)
