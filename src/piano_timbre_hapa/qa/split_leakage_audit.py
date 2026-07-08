"""Static audit for test-split leakage in training/tuning scripts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


HIGH_RISK_SCRIPTS = (
    "train_cnn.py",
    "train_hapa_lite.py",
    "train_hapa_full.py",
    "run_validation_hpo.py",
    "calibrate_probabilities.py",
    "train_ml_baselines.py",
)

LOW_RISK_SCRIPTS = ("evaluate_cnn.py", "analyze_errors.py", "evaluate_robustness.py")


def audit_repository(project_root: Path) -> dict[str, Any]:
    findings: list[dict[str, str]] = []
    scripts_dir = project_root / "scripts"
    for path in sorted(scripts_dir.glob("*.py")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "test" not in text.lower():
            continue
        risk = "LOW"
        if path.name in HIGH_RISK_SCRIPTS:
            risk = "HIGH" if re.search(
                r'(train_split|val_split|split)\s*=\s*["\']test["\']', text
            ) else "LOW"
        elif path.name in LOW_RISK_SCRIPTS:
            risk = "LOW"
        if "allow-test-readonly" in text or "allow_test_readonly" in text:
            risk = "LOW" if path.name.startswith("evaluate") or path.name.startswith("analyze") else risk
        findings.append({"file": str(path.relative_to(project_root)), "risk": risk})

    critical = [f for f in findings if f["risk"] == "CRITICAL"]
    high = [f for f in findings if f["risk"] == "HIGH"]
    passed = not critical and not high
    return {"findings": findings, "passed": passed, "critical_count": len(critical), "high_count": len(high)}
