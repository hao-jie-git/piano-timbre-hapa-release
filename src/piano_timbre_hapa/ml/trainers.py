"""sklearn Pipeline trainers for ML baselines."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_model_pipelines(models_cfg: dict[str, Any], random_state: int = 42) -> dict[str, Pipeline]:
    """Build named sklearn pipelines with StandardScaler fit on train only."""
    pipelines: dict[str, Pipeline] = {}

    if models_cfg.get("logistic_regression", {}).get("enabled", True):
        lr_cfg = models_cfg.get("logistic_regression", {})
        pipelines["logistic_regression"] = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=float(lr_cfg.get("C", 1.0)),
                        max_iter=int(lr_cfg.get("max_iter", 2000)),
                        random_state=random_state,
                    ),
                ),
            ]
        )

    if models_cfg.get("svm_linear", {}).get("enabled", True):
        svm_cfg = models_cfg.get("svm_linear", {})
        pipelines["svm_linear"] = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        kernel="linear",
                        C=float(svm_cfg.get("C", 1.0)),
                        probability=True,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    if models_cfg.get("svm_rbf", {}).get("enabled", True):
        svm_cfg = models_cfg.get("svm_rbf", {})
        pipelines["svm_rbf"] = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        C=float(svm_cfg.get("C", 1.0)),
                        gamma=svm_cfg.get("gamma", "scale"),
                        probability=True,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    if models_cfg.get("random_forest", {}).get("enabled", True):
        rf_cfg = models_cfg.get("random_forest", {})
        pipelines["random_forest"] = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=int(rf_cfg.get("n_estimators", 200)),
                        max_depth=rf_cfg.get("max_depth"),
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    if models_cfg.get("knn", {}).get("enabled", True):
        knn_cfg = models_cfg.get("knn", {})
        pipelines["knn"] = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    KNeighborsClassifier(n_neighbors=int(knn_cfg.get("n_neighbors", 5))),
                ),
            ]
        )

    return pipelines


def train_and_select_best(
    pipelines: dict[str, Pipeline],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    metric_fn,
) -> tuple[str, Pipeline, dict[str, dict[str, float]]]:
    """Fit each pipeline on train and pick best by validation metric."""
    val_results: dict[str, dict[str, float]] = {}
    best_name = ""
    best_pipe: Pipeline | None = None
    best_score = float("-inf")

    for name, pipe in pipelines.items():
        pipe.fit(x_train, y_train)
        metrics = metric_fn(pipe, x_val, y_val)
        val_results[name] = metrics
        score = metrics.get("macro_f1", metrics.get("accuracy", 0.0))
        if score > best_score:
            best_score = score
            best_name = name
            best_pipe = pipe

    if best_pipe is None:
        raise RuntimeError("No ML model pipelines were trained.")
    return best_name, best_pipe, val_results
