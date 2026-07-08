"""Evaluate a saved ML baseline on a feature split."""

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
    parser = argparse.ArgumentParser(description="Evaluate ML baseline model.")
    parser.add_argument("--config", type=str, default="configs/ml_baselines.yaml")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--split", type=str, choices=("train", "validation", "test"), default="test")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    project_root = find_project_root()
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import joblib

    from piano_timbre_hapa.ml.data import load_ml_splits
    from piano_timbre_hapa.ml.evaluation import evaluate_pipeline, save_ml_metrics
    from piano_timbre_hapa.utils.config import load_config
    from piano_timbre_hapa.utils.logger import get_logger
    from piano_timbre_hapa.utils.paths import apply_env_path_overrides, load_dotenv_file, resolve_path

    logger = get_logger("evaluate_ml_baseline")
    load_dotenv_file(project_root)
    apply_env_path_overrides(project_root)

    config = load_config(project_root / args.config)
    data_cfg = config.get("data", {})
    feature_dir = resolve_path(project_root, data_cfg.get("feature_dir", "outputs/features/dsp"))
    splits = load_ml_splits(
        feature_dir,
        data_cfg.get("train_csv", "8_class_train_features.csv"),
        data_cfg.get("validation_csv", "8_class_validation_features.csv"),
        data_cfg.get("test_csv", "8_class_test_features.csv"),
        feature_prefix=data_cfg.get("feature_prefix", "feat_"),
    )
    x, y, df = splits[args.split]
    label_names = sorted(df["class_name"].unique().tolist())

    pipe = joblib.load(resolve_path(project_root, args.model_path))
    metrics = evaluate_pipeline(pipe, x, y, label_names)

    out_dir = resolve_path(
        project_root,
        args.output_dir or f"outputs/ml_baselines/eval_{args.split}",
    )
    save_ml_metrics(metrics, out_dir, args.split, "loaded_model", label_names)
    logger.info(
        "split=%s acc=%.4f macro_f1=%.4f",
        args.split,
        metrics["accuracy"],
        metrics["macro_f1"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
