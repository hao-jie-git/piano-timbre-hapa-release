"""Orchestrate final acceptance checks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from piano_timbre_hapa.qa.repository_audit import audit_git_index
from piano_timbre_hapa.qa.reproducibility_audit import audit_reproducibility
from piano_timbre_hapa.qa.split_leakage_audit import audit_repository
from piano_timbre_hapa.utils.config import load_config


REQUIRED_SCRIPTS = [
    "scripts/check_env.py",
    "scripts/train_cnn.py",
    "scripts/evaluate_cnn.py",
    "scripts/predict_audio.py",
    "scripts/run_validation_hpo.py",
    "scripts/analyze_errors.py",
    "scripts/evaluate_robustness.py",
    "scripts/calibrate_probabilities.py",
    "scripts/generate_report_assets.py",
    "scripts/final_acceptance_check.py",
]


def run_final_checks(
    project_root: Path,
    config_path: Path,
    output_dir: Path,
    smoke_test: bool = False,
) -> tuple[bool, dict[str, Any]]:
    cfg = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"smoke_test": smoke_test, "checks": {}}

    script_checks = {}
    for rel in REQUIRED_SCRIPTS:
        path = project_root / rel
        script_checks[rel] = path.is_file()
        if path.is_file():
            help_result = subprocess.run(
                [sys.executable, str(path), "--help"],
                cwd=project_root,
                capture_output=True,
            )
            script_checks[f"{rel}_help"] = help_result.returncode == 0
    report["checks"]["scripts"] = script_checks

    split_audit = audit_repository(project_root)
    report["checks"]["split_leakage"] = split_audit
    repro = audit_reproducibility(project_root, smoke=smoke_test)
    report["checks"]["reproducibility"] = repro
    repo = audit_git_index(project_root)
    report["checks"]["repository"] = repo

    ckpt = project_root / cfg.get("checkpoint", {}).get("path", "checkpoints/best_model.pth")
    report["checks"]["checkpoint_exists"] = ckpt.is_file()

    report_path = output_dir / "reproducibility_audit.json"
    report_path.write_text(json.dumps(repro, indent=2), encoding="utf-8")
    (output_dir / "repository_audit.json").write_text(json.dumps(repo, indent=2), encoding="utf-8")

    md_lines = ["# Split Leakage Audit", ""]
    for f in split_audit["findings"]:
        md_lines.append(f"- {f['file']}: **{f['risk']}**")
    (output_dir / "split_leakage_audit.md").write_text("\n".join(md_lines), encoding="utf-8")

    passed = (
        split_audit["passed"]
        and repo["passed"]
        and all(v for k, v in script_checks.items() if k.endswith(".py") and not k.endswith("_help"))
    )
    if smoke_test:
        passed = passed and split_audit["passed"]
    elif not report["checks"]["checkpoint_exists"]:
        passed = False

    summary_lines = [
        "# Final Acceptance Report",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "## Checks",
    ]
    for section, data in report["checks"].items():
        summary_lines.append(f"### {section}")
        summary_lines.append(f"```json\n{json.dumps(data, indent=2)[:2000]}\n```")
    (output_dir / "final_acceptance_report.md").write_text("\n".join(summary_lines), encoding="utf-8")
    return passed, report
