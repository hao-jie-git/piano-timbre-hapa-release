"""Validation-only hyperparameter search runner."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from piano_timbre_hapa.experiments.search_space import iter_trials
from piano_timbre_hapa.experiments.trial_logger import TrialLogger
from piano_timbre_hapa.safety.split_guard import assert_no_test_in_training
from piano_timbre_hapa.utils.config import load_config


def _deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def trial_params_to_train_config(base_config: dict, params: dict[str, Any]) -> dict:
    """Map HPO search params into train config structure."""
    cfg = copy.deepcopy(base_config)
    model = cfg.setdefault("model", {})
    train = cfg.setdefault("training", {})
    loss = cfg.setdefault("loss", {})
    aug = cfg.setdefault("augmentation", {})
    hapa = cfg.setdefault("hapa", {})

    if "model_name" in params:
        model["name"] = params["model_name"]
    if "learning_rate" in params:
        train["learning_rate"] = float(params["learning_rate"])
    if "weight_decay" in params:
        train["weight_decay"] = float(params["weight_decay"])
    if "batch_size" in params:
        train["batch_size"] = int(params["batch_size"])
    if "loss_name" in params:
        loss["name"] = params["loss_name"]
    if "focal_gamma" in params:
        loss["focal_gamma"] = float(params["focal_gamma"])
    if "use_class_weight" in params:
        loss["use_class_weights"] = bool(params["use_class_weight"])
    if "use_specaugment" in params:
        aug["enabled"] = bool(params["use_specaugment"])
    if "use_harmonic_mask" in params:
        hapa["use_harmonic_mask"] = bool(params["use_harmonic_mask"])
    if "use_zone_adversary" in params:
        hapa["use_zone_adversary"] = bool(params["use_zone_adversary"])
    if "grl_lambda" in params:
        hapa["adversarial_lambda"] = float(params["grl_lambda"])

    data = cfg.setdefault("data", {})
    data["train_split"] = data.get("train_split", "train")
    data["val_split"] = data.get("val_split", "validation")
    return cfg


def _select_train_script(params: dict[str, Any]) -> str:
    if params.get("use_harmonic_mask") and params.get("use_zone_adversary"):
        return "scripts/train_hapa_full.py"
    if params.get("use_zone_adversary"):
        return "scripts/train_hapa_lite.py"
    return "scripts/train_cnn.py"


def run_single_trial(
    project_root: Path,
    trial_config_path: Path,
    train_script: str,
    max_epochs: int,
    max_batches: int | None,
    experiment_name: str,
    device: str | None,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        train_script,
        "--config",
        str(trial_config_path.relative_to(project_root)),
        "--experiment-name",
        experiment_name,
        "--epochs",
        str(max_epochs),
    ]
    if max_batches is not None:
        if "hapa" in train_script:
            cmd.extend(["--max-train-batches", str(max_batches), "--max-val-batches", str(max_batches)])
        else:
            cmd.append("--max-batches")
            cmd.append(str(max_batches))
    if device:
        cmd.extend(["--device", device])
    return subprocess.run(cmd, cwd=project_root, capture_output=True, text=True)


def read_validation_metrics(experiment_dir: Path) -> dict[str, float]:
    log_path = experiment_dir / "train_log.csv"
    if not log_path.is_file():
        return {"macro_f1": 0.0, "accuracy": 0.0, "weighted_f1": 0.0, "top3_accuracy": 0.0}
    import csv

    best_f1 = 0.0
    best_row: dict[str, str] = {}
    with log_path.open(encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            f1 = float(row.get("val_macro_f1", 0) or 0)
            if f1 >= best_f1:
                best_f1 = f1
                best_row = row
    return {
        "macro_f1": float(best_row.get("val_macro_f1", 0) or 0),
        "accuracy": float(best_row.get("val_acc", best_row.get("val_accuracy", 0)) or 0),
        "weighted_f1": float(best_row.get("val_weighted_f1", 0) or 0),
        "top3_accuracy": float(best_row.get("val_top3_acc", 0) or 0),
    }


def run_hpo(
    hpo_config_path: Path,
    project_root: Path,
    output_dir: Path | None = None,
    max_trials: int | None = None,
    max_epochs: int | None = None,
    max_batches: int | None = None,
    smoke_test: bool = False,
    dry_run: bool = False,
    device: str | None = None,
) -> Path:
    """Run validation-only HPO and return output directory."""
    hpo_config = load_config(hpo_config_path)
    assert_no_test_in_training(hpo_config, "hpo")

    search_cfg = hpo_config.get("search", {})
    if search_cfg.get("allow_test_split", False):
        raise ValueError("HPO must not allow test split.")

    data_cfg = hpo_config.get("data", {})
    assert data_cfg.get("train_split", "train") != "test"
    assert data_cfg.get("val_split", "validation") != "test"

    seed = int(hpo_config.get("project", {}).get("seed", 42))
    space = hpo_config.get("space", {})
    train_cfg = hpo_config.get("training", {})
    base_train_config_rel = hpo_config.get("base_train_config", "configs/train_squeezenet.yaml")
    base_train_config = load_config(project_root / base_train_config_rel)

    n_trials = max_trials or int(search_cfg.get("max_trials", 12))
    epochs = max_epochs or int(train_cfg.get("max_epochs", 20))
    if smoke_test:
        n_trials = min(n_trials, 2)
        epochs = min(epochs, 1)
        max_batches = max_batches or 2

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = output_dir or (project_root / "outputs" / "hpo" / timestamp)
    out_root.mkdir(parents=True, exist_ok=True)

    shutil.copy(hpo_config_path, out_root / "hpo_config.yaml")
    logger = TrialLogger(out_root)

    metric_name = search_cfg.get("metric_to_optimize", "macro_f1")
    direction = search_cfg.get("direction", "maximize")
    strategy = search_cfg.get("strategy", "random")

    for trial_id, params in enumerate(iter_trials(space, n_trials, seed=seed, strategy=strategy), start=1):
        trial_dir = out_root / f"trial_{trial_id:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        merged = trial_params_to_train_config(base_train_config, params)
        assert_no_test_in_training(merged, "hpo")
        trial_config_path = trial_dir / "config.yaml"
        with trial_config_path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(merged, file, sort_keys=False)

        if dry_run:
            logger.log_trial(trial_id, params, {}, "dry_run", trial_dir=trial_dir)
            continue

        train_script = _select_train_script(params)
        exp_name = f"hpo_trial_{trial_id:04d}"
        try:
            if not smoke_test and not (project_root / "data" / "raw" / "hf_datasets_cache").is_dir():
                raise FileNotFoundError("Dataset cache missing; use --smoke-test or download data first.")
            result = run_single_trial(
                project_root,
                trial_config_path,
                train_script,
                epochs,
                max_batches,
                exp_name,
                device,
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr[-2000:] if result.stderr else "training failed")

            exp_root = project_root / "outputs" / "experiments"
            candidates = sorted(exp_root.glob(f"{exp_name}*"), key=lambda p: p.stat().st_mtime)
            experiment_dir = candidates[-1] if candidates else exp_root / exp_name
            metrics = read_validation_metrics(experiment_dir)
            logger.log_trial(
                trial_id,
                params,
                metrics,
                "ok",
                trial_dir=trial_dir,
            )
        except Exception as exc:
            logger.log_trial(
                trial_id,
                params,
                {},
                "failed",
                error=str(exc),
                trial_dir=trial_dir,
            )

    metric_col = f"metric_{metric_name}"
    logger.write_leaderboard(metric_key=metric_col, direction=direction)
    logger.write_best_summary(metric_key=metric_col, direction=direction)
    return out_root
