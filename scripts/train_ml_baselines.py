"""Train traditional ML baselines on DSP features."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


def find_project_root() -> Path:
    current = Path(__file__).resolve().parent.parent
    if (current / "pyproject.toml").is_file():
        return current
    raise FileNotFoundError("Project root not found.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ML baselines on DSP features.")
    parser.add_argument("--config", type=str, default="configs/ml_baselines.yaml")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--feature-dir", type=str, default=None)
    args = parser.parse_args()

    project_root = find_project_root()
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import joblib
    import pandas as pd

    from piano_timbre_hapa.ml.data import load_ml_splits
    from piano_timbre_hapa.ml.evaluation import evaluate_pipeline, save_ml_metrics
    from piano_timbre_hapa.ml.trainers import build_model_pipelines, train_and_select_best
    from piano_timbre_hapa.utils.config import load_config
    from piano_timbre_hapa.utils.logger import get_logger
    from piano_timbre_hapa.utils.paths import apply_env_path_overrides, load_dotenv_file, resolve_path

    logger = get_logger("train_ml_baselines")
    load_dotenv_file(project_root)
    apply_env_path_overrides(project_root)

    config = load_config(project_root / args.config)
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    models_cfg = config.get("models", {})

    feature_dir = resolve_path(
        project_root,
        args.feature_dir or data_cfg.get("feature_dir", "outputs/features/dsp"),
    )
    splits = load_ml_splits(
        feature_dir,
        data_cfg.get("train_csv", "8_class_train_features.csv"),
        data_cfg.get("validation_csv", "8_class_validation_features.csv"),
        data_cfg.get("test_csv", "8_class_test_features.csv"),
        feature_prefix=data_cfg.get("feature_prefix", "feat_"),
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )

    x_train, y_train, df_train = splits["train"]
    x_val, y_val, _ = splits["validation"]
    x_test, y_test, _ = splits["test"]
    label_names = sorted(df_train["class_name"].unique().tolist())

    pipelines = build_model_pipelines(models_cfg, random_state=int(train_cfg.get("random_state", 42)))

    def metric_fn(pipe, x, y):
        return evaluate_pipeline(pipe, x, y, label_names)

    best_name, best_pipe, val_results = train_and_select_best(
        pipelines, x_train, y_train, x_val, y_val, metric_fn
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = resolve_path(project_root, args.output_dir or f"outputs/ml_baselines/{timestamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    val_rows = []
    for name, metrics in val_results.items():
        save_ml_metrics(metrics, out_dir, "validation", name, label_names)
        val_rows.append({"model": name, **{k: metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1") if k in metrics}})
    pd.DataFrame(val_rows).to_csv(out_dir / "ml_results_validation.csv", index=False)

    if bool(train_cfg.get("refit_on_train_val", False)):
        import numpy as np

        x_refit = np.concatenate([x_train, x_val], axis=0)
        y_refit = np.concatenate([y_train, y_val], axis=0)
        best_pipe.fit(x_refit, y_refit)
    else:
        best_pipe.fit(x_train, y_train)

    test_metrics = evaluate_pipeline(best_pipe, x_test, y_test, label_names)
    save_ml_metrics(test_metrics, out_dir, "test", best_name, label_names)
    pd.DataFrame(
        [{"model": best_name, **{k: test_metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1") if k in test_metrics}}]
    ).to_csv(out_dir / "ml_results_test.csv", index=False)

    joblib.dump(best_pipe, out_dir / "best_ml_model.joblib")
    summary = {
        "best_model": best_name,
        "metric_for_selection": train_cfg.get("metric_for_selection", "macro_f1"),
        "refit_on_train_val": bool(train_cfg.get("refit_on_train_val", False)),
        "validation_results": val_results,
        "test_metrics": {k: test_metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1", "top3_accuracy") if k in test_metrics},
    }
    with (out_dir / "best_model_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info("Best model=%s saved to %s", best_name, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
