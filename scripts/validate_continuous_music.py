"""Validate continuous-music model on synthetic pieces and optional external audio."""

from __future__ import annotations

import io
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_dataset

from apps.api.services.continuous_music_predictor import ContinuousMusicPredictor
from apps.api.services.model_registry import ModelEntry
from piano_timbre_hapa.audio.canonical_mel import CanonicalMelConfig, load_mono_resampled
from piano_timbre_hapa.data.metadata import EXPECTED_CLASS_NAMES
from piano_timbre_hapa.utils.paths import find_project_root, resolve_path

OUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "continuous_music"
SYNTH_DIR = PROJECT_ROOT / "runtime" / "test_audio" / "synthetic"
EXT_DIR = PROJECT_ROOT / "runtime" / "test_audio"
CLASS_NAMES = list(EXPECTED_CLASS_NAMES)

ALL_CLASSES = {name: i for i, name in enumerate(CLASS_NAMES)}


def load_class_samples(pa_table, label_id: int, n: int = 8) -> list[np.ndarray]:
    labels = pa_table.column("label").to_pylist()
    pitches = pa_table.column("pitch").to_pylist()
    indices = [i for i, label in enumerate(labels) if label == label_id]
    indices.sort(key=lambda i: pitches[i])
    step = max(1, len(indices) // n)
    chosen = [indices[j] for j in range(0, len(indices), step)][:n]
    cfg = CanonicalMelConfig()
    result = []
    for idx in chosen:
        raw = pa_table.column("audio")[idx].as_py()
        arr, sr = sf.read(io.BytesIO(raw["bytes"]))
        result.append(load_mono_resampled(arr, sr, cfg.sample_rate))
    return result


def apply_envelope(arr: np.ndarray, sr: int, fade_out_ms: int = 300) -> np.ndarray:
    fade = int(sr * fade_out_ms / 1000)
    fade = min(fade, len(arr))
    out = arr.copy()
    out[-fade:] *= np.linspace(1.0, 0.0, fade)
    return out


def synthesize_piece(samples: list[np.ndarray], sr: int) -> np.ndarray:
    silence_short = np.zeros(int(sr * 0.55))
    silence_med = np.zeros(int(sr * 1.0))
    parts: list[np.ndarray] = []
    for i in range(min(4, len(samples))):
        parts.append(apply_envelope(samples[i], sr))
        parts.append(silence_short.copy())
    parts.append(silence_med.copy())
    chord = np.zeros(int(sr * 2.5), dtype=np.float32)
    for ci in [1, 3, min(5, len(samples) - 1)]:
        note = apply_envelope(samples[ci % len(samples)], sr)
        chord[: min(len(note), len(chord))] += note[: min(len(note), len(chord))]
    peak = np.abs(chord).max()
    if peak > 1e-8:
        chord = chord * (0.8 / peak)
    parts.append(chord)
    parts.append(np.zeros(int(sr * 0.8)))
    for i in [min(7, len(samples) - 1), 5, 3, 1]:
        parts.append(apply_envelope(samples[i % len(samples)], sr, 200)[: int(sr * 1.0)])
        parts.append(np.zeros(int(sr * 0.45)))
    return np.concatenate(parts).astype(np.float32)


def predict_wav(predictor: ContinuousMusicPredictor, wav_path: Path) -> tuple[str, float, int, int]:
    out, meta = predictor.predict_audio(wav_path, device="auto")
    agg = out["aggregated"]
    top1 = int(np.argmax(agg))
    vote = Counter(out["predictions"].tolist()).most_common(1)[0]
    return CLASS_NAMES[top1], float(agg[top1]), int(vote[1]), len(meta)


def main() -> int:
    ckpt_dir = resolve_path(find_project_root(), "checkpoints/production/continuous_music_resnet18")
    ckpt_path = ckpt_dir / "best_model.pth"
    cfg_path = ckpt_dir / "config_resolved.yaml"
    if not ckpt_path.is_file():
        print(f"Checkpoint not found: {ckpt_path}")
        print("Run: python scripts/train_continuous_music.py")
        return 1

    entry = ModelEntry(
        model_id="continuous_music",
        display_name="连续乐曲识别",
        model_type="continuous_music",
        checkpoint_path=ckpt_path,
        config_path=cfg_path,
        input_size=224,
        num_classes=8,
        recommended=True,
        usage="",
        note="",
    )
    predictor = ContinuousMusicPredictor(entry)

    ds = load_dataset(
        "ccmusic-database/pianos",
        name="8_class",
        split="train",
        cache_dir=str(PROJECT_ROOT / "data/raw/hf_datasets_cache"),
    )
    pa = ds.data
    cfg = CanonicalMelConfig()
    sr = cfg.sample_rate

    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    synth_results: list[dict] = []

    print("=== Synthetic 8-class pieces ===")
    for name, label_id in ALL_CLASSES.items():
        wav_path = SYNTH_DIR / f"synthetic_{name.lower().replace('-', '_')}.wav"
        if not wav_path.is_file():
            samples = load_class_samples(pa, label_id, n=8)
            if not samples:
                print(f"  [SKIP] {name}: no samples")
                continue
            piece = synthesize_piece(samples, sr)
            sf.write(str(wav_path), piece, sr)
            print(f"  [BUILD] {wav_path.name}")
        pred, conf, _, n_slices = predict_wav(predictor, wav_path)
        ok = pred == name
        synth_results.append({"class": name, "pred": pred, "conf": conf, "ok": ok, "slices": n_slices})
        print(f"  {name:12s} -> {pred:12s} p={conf:.3f} slices={n_slices}  {'OK' if ok else 'XX'}")

    synth_ok = sum(1 for r in synth_results if r["ok"])
    print(f"\nSynthetic accuracy: {synth_ok}/{len(synth_results)}")

    ext_map = {
        "steinway_lang_lang.wav": "Steinway",
        "kawai_scriabin.wav": "Kawai-G",
        "yamaha_cfx_chopin.wav": "Yamaha",
    }
    ext_results: list[dict] = []
    print("\n=== External recordings (optional) ===")
    for fname, expected in ext_map.items():
        path = EXT_DIR / fname
        if not path.is_file():
            continue
        pred, conf, _, n_slices = predict_wav(predictor, path)
        ok = pred == expected
        ext_results.append({"file": fname, "expected": expected, "pred": pred, "ok": ok})
        print(f"  {fname}: expect {expected}, got {pred} p={conf:.3f}  {'OK' if ok else 'XX'}")

    lines = [
        "# Continuous Music Evaluation Report",
        "",
        "## Model",
        f"- Checkpoint: `{ckpt_path}`",
        f"- Config: `{cfg_path}`",
        "",
        "## Synthetic pieces (8_class notes arranged as continuous music)",
        f"- **Accuracy: {synth_ok}/{len(synth_results)}**",
        "",
        "| True class | Predicted | Confidence | Slices | OK |",
        "|------------|-----------|------------|--------|-----|",
    ]
    for row in synth_results:
        lines.append(
            f"| {row['class']} | {row['pred']} | {row['conf']:.3f} | {row['slices']} | {'OK' if row['ok'] else 'XX'} |"
        )
    lines.extend(["", "## External recordings (optional)", ""])
    if ext_results:
        lines.append("| File | Expected | Predicted | OK |")
        lines.append("|------|----------|-----------|-----|")
        for row in ext_results:
            lines.append(f"| {row['file']} | {row['expected']} | {row['pred']} | {'OK' if row['ok'] else 'XX'} |")
    else:
        lines.append("_No external files in runtime/test_audio/_")

    report = OUT_DIR / "eval_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {report}")
    return 0 if synth_ok == len(synth_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
