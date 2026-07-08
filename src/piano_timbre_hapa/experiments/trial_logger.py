"""CSV/JSON logging for HPO trials."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


class TrialLogger:
    """Append trial results to trials.csv and per-trial directories."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.trials_csv = self.output_dir / "trials.csv"
        self._fieldnames: list[str] | None = None
        self._rows: list[dict[str, Any]] = []

    def log_trial(
        self,
        trial_id: int,
        params: dict[str, Any],
        metrics: dict[str, Any],
        status: str,
        error: str | None = None,
        trial_dir: Path | None = None,
    ) -> None:
        row: dict[str, Any] = {
            "trial_id": trial_id,
            "status": status,
            "error": error or "",
            **{f"param_{k}": v for k, v in params.items()},
            **{f"metric_{k}": v for k, v in metrics.items()},
        }
        if trial_dir is not None:
            row["trial_dir"] = str(trial_dir)
        self._rows.append(row)

        if trial_dir is not None:
            trial_dir.mkdir(parents=True, exist_ok=True)
            (trial_dir / "config.yaml").write_text(
                json.dumps({"params": params, "metrics": metrics, "status": status}, indent=2),
                encoding="utf-8",
            )
            (trial_dir / "val_metrics.json").write_text(
                json.dumps(metrics, indent=2),
                encoding="utf-8",
            )
            if error:
                (trial_dir / "error.txt").write_text(error, encoding="utf-8")

    def flush(self) -> None:
        if not self._rows:
            return
        fieldnames: list[str] = []
        for row in self._rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with self.trials_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self._rows)

    def write_leaderboard(
        self,
        metric_key: str = "metric_macro_f1",
        direction: str = "maximize",
    ) -> Path:
        self.flush()
        completed = [r for r in self._rows if r.get("status") == "ok"]
        reverse = direction == "maximize"
        completed.sort(key=lambda r: float(r.get(metric_key, 0) or 0), reverse=reverse)
        path = self.output_dir / "leaderboard_validation.csv"
        if not completed:
            path.write_text("trial_id,status\n", encoding="utf-8")
            return path
        fieldnames = list(completed[0].keys())
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(completed)
        return path

    def write_best_summary(
        self,
        metric_key: str = "metric_macro_f1",
        direction: str = "maximize",
    ) -> dict[str, Any]:
        self.flush()
        completed = [r for r in self._rows if r.get("status") == "ok"]
        if not completed:
            summary = {"status": "no_completed_trials"}
            (self.output_dir / "best_validation_summary.json").write_text(
                json.dumps(summary, indent=2),
                encoding="utf-8",
            )
            return summary
        if direction == "minimize":
            best = min(
                completed,
                key=lambda r: float(r.get(metric_key, float("inf")) or float("inf")),
            )
        else:
            best = max(
                completed,
                key=lambda r: float(r.get(metric_key, 0) or 0),
            )
        params = {
            k.replace("param_", ""): v
            for k, v in best.items()
            if k.startswith("param_")
        }
        summary = {
            "best_trial_id": best.get("trial_id"),
            "best_metric_key": metric_key,
            "best_metric_value": best.get(metric_key),
            "params": params,
            "trial_dir": best.get("trial_dir"),
        }
        (self.output_dir / "best_validation_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
        (self.output_dir / "best_validation_config.yaml").write_text(
            json.dumps({"trial_params": params}, indent=2),
            encoding="utf-8",
        )
        return summary
