"""Extract DSP features from 8_class raw audio per official split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def find_project_root() -> Path:
    current = Path(__file__).resolve().parent.parent
    if (current / "pyproject.toml").is_file():
        return current
    raise FileNotFoundError("Project root not found.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract DSP features from 8_class audio.")
    parser.add_argument("--config", type=str, default="configs/features.yaml")
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    project_root = find_project_root()
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import pandas as pd

    from piano_timbre_hapa.audio.pitch_zone import pitch_to_zone, pitch_zone_config_from_dict
    from piano_timbre_hapa.data.download import load_dataset_split
    from piano_timbre_hapa.data.label_mapping import extract_class_mapping_from_dataset
    from piano_timbre_hapa.data.metadata import SCORE_FIELDS
    from piano_timbre_hapa.features.dsp_features import extract_dsp_feature_dict
    from piano_timbre_hapa.features.feature_io import (
        decode_hf_audio,
        prepare_audio_dataset,
        save_features_csv,
        validate_feature_frame,
    )
    from piano_timbre_hapa.utils.config import load_config
    from piano_timbre_hapa.utils.logger import get_logger
    from piano_timbre_hapa.utils.paths import apply_env_path_overrides, load_dotenv_file, resolve_path

    logger = get_logger("extract_dsp_features")
    load_dotenv_file(project_root)
    apply_env_path_overrides(project_root)

    config = load_config(project_root / args.config)
    data_cfg = config.get("data", {})
    feat_cfg = config.get("features", {})
    hf_name = args.dataset_name or data_cfg.get("dataset_name", "ccmusic-database/pianos")
    dataset_config = data_cfg.get("dataset_config", "8_class")
    cache_dir = resolve_path(project_root, data_cfg.get("cache_dir", "data/raw/hf_datasets_cache"))
    sample_rate = int(feat_cfg.get("sample_rate", 22050))

    if args.split == "test":
        logger.info("Extracting test split features for final evaluation only (no fitting).")

    ds = load_dataset_split(hf_name, dataset_config, args.split, cache_dir)
    ds = prepare_audio_dataset(ds)
    mapping = extract_class_mapping_from_dataset(ds)
    class_names = mapping["class_names"]
    pitch_zone_cfg = pitch_zone_config_from_dict(config.get("pitch_zone"))

    n_rows = len(ds) if args.max_samples is None else min(len(ds), args.max_samples)
    rows: list[dict] = []
    errors: list[str] = []

    for index in range(n_rows):
        row = ds[int(index)]
        try:
            audio_field = row["audio"]
            y, sr = decode_hf_audio(audio_field, sample_rate)
            feats = extract_dsp_feature_dict(
                y,
                sr,
                n_fft=int(feat_cfg.get("n_fft", 2048)),
                hop_length=int(feat_cfg.get("hop_length", 512)),
                n_mfcc=int(feat_cfg.get("n_mfcc", 20)),
                n_chroma=int(feat_cfg.get("n_chroma", 12)),
                n_mels=int(feat_cfg.get("n_mels", 128)),
            )
            label = int(row["label"])
            pitch = row["pitch"]
            zone_label, zone_name, _ = pitch_to_zone(
                pitch,
                pitch_format=pitch_zone_cfg["pitch_format"],
                boundaries=pitch_zone_cfg["boundaries"],
            )
            meta = {
                "split": args.split,
                "row_id": index,
                "label": label,
                "class_name": class_names[label],
                "pitch": int(pitch) if isinstance(pitch, (int, float)) else pitch,
                "zone_label": zone_label,
                "zone_name": zone_name,
                **{field: float(row[field]) for field in SCORE_FIELDS},
                "audio_duration": float(len(y) / sr),
                "sample_rate": sr,
                "source_id": f"{dataset_config}_{args.split}_{index}",
            }
            rows.append({**meta, **feats})
        except Exception as exc:
            errors.append(f"row {index}: {exc}")
            logger.warning("Skip row %d: %s", index, exc)

    if not rows:
        logger.error("No features extracted. errors=%s", errors[:5])
        return 1

    df = pd.DataFrame(rows)
    issues = validate_feature_frame(df)
    for issue in issues:
        logger.warning("Feature validation: %s", issue)

    out_dir = resolve_path(
        project_root,
        args.output_dir or feat_cfg.get("output_dir", "outputs/features/dsp"),
    )
    out_name = f"{dataset_config}_{args.split}_features.csv"
    out_path = out_dir / out_name
    save_features_csv(df, out_path)
    logger.info("Saved %d rows to %s (skipped=%d)", len(df), out_path, len(errors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
