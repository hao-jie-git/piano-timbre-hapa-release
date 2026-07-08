"""Validation-only model selection utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class SelectedModels:
    """Selected deployment model and observed test best model."""

    deployment_best_run_id: str
    test_best_observed_run_id: str


def _sort_with_tiebreakers(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    columns = [
        f"{prefix}_macro_f1",
        f"{prefix}_accuracy",
        f"{prefix}_ece",
        "parameter_count",
        "inference_latency_ms",
    ]
    working = df.copy()
    for column in columns:
        if column not in working:
            working[column] = pd.NA

    return working.sort_values(
        by=columns,
        ascending=[False, False, True, True, True],
        na_position="last",
        kind="mergesort",
    )


def select_models_validation_only(metrics: pd.DataFrame) -> SelectedModels:
    """Select deployment model by validation metrics only.

    The test-best model is reported for analysis and must not be used to tune
    or change the deployment model.
    """
    eligible = metrics[metrics["status"].eq("completed")].copy()
    if eligible.empty:
        raise ValueError("No completed runs available for model selection")
    if "validation_macro_f1" not in eligible:
        raise ValueError("metrics table must contain validation_macro_f1")
    if eligible["validation_macro_f1"].isna().all():
        raise ValueError("validation_macro_f1 is required for deployment selection")

    deployment = _sort_with_tiebreakers(eligible, "validation").iloc[0]
    test_best = _sort_with_tiebreakers(eligible, "test").iloc[0]
    return SelectedModels(
        deployment_best_run_id=str(deployment["run_id"]),
        test_best_observed_run_id=str(test_best["run_id"]),
    )


def annotate_selection(metrics: pd.DataFrame, selected: SelectedModels) -> pd.DataFrame:
    """Add validation-only selection flags to the metrics table."""
    df = metrics.copy()
    df["selected_by_validation"] = df["run_id"].astype(str).eq(selected.deployment_best_run_id)
    df["test_best_observed"] = df["run_id"].astype(str).eq(selected.test_best_observed_run_id)
    return df


def build_model_selection_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Return a one-row model selection summary table."""
    selected = select_models_validation_only(metrics)
    annotated = annotate_selection(metrics, selected)
    deployment = annotated[annotated["selected_by_validation"]].iloc[0]
    observed = annotated[annotated["test_best_observed"]].iloc[0]
    return pd.DataFrame(
        [
            {
                "selection_name": "deployment_best_model",
                "run_id": deployment["run_id"],
                "model_name": deployment["model_name"],
                "selection_rule": "validation_macro_f1_validation_accuracy_validation_ece_efficiency",
                "validation_macro_f1": deployment.get("validation_macro_f1", pd.NA),
                "test_macro_f1": deployment.get("test_macro_f1", pd.NA),
            },
            {
                "selection_name": "test_best_observed_model",
                "run_id": observed["run_id"],
                "model_name": observed["model_name"],
                "selection_rule": "post_hoc_test_macro_f1_analysis_only",
                "validation_macro_f1": observed.get("validation_macro_f1", pd.NA),
                "test_macro_f1": observed.get("test_macro_f1", pd.NA),
            },
        ]
    )


def validate_selection_does_not_use_names(metrics: pd.DataFrame, name_markers: Iterable[str]) -> None:
    """Guard against selecting by names such as final, HAPA, or ours."""
    selected = select_models_validation_only(metrics)
    row = metrics[metrics["run_id"].astype(str).eq(selected.deployment_best_run_id)].iloc[0]
    model_name = str(row["model_name"]).lower()
    markers = [marker.lower() for marker in name_markers]
    if any(marker in model_name for marker in markers):
        tied = _sort_with_tiebreakers(metrics[metrics["status"].eq("completed")], "validation")
        if str(tied.iloc[0]["run_id"]) != selected.deployment_best_run_id:
            raise AssertionError("Model selection appears to depend on model name markers")
