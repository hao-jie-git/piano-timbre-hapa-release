"""Check reproducibility-related files and commands."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any


def audit_reproducibility(project_root: Path, smoke: bool = False) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    required = [
        "README.md",
        "requirements.txt",
        "pyproject.toml",
        "scripts/run_smoke_pipeline.py",
        "configs/default.yaml",
    ]
    for rel in required:
        checks[rel] = (project_root / rel).is_file()

    if smoke:
        return {"files": checks, "pytest": "skipped_smoke"}

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--co"],
        cwd=project_root,
        capture_output=True,
        text=True,
    )
    checks["pytest_collect"] = result.returncode == 0
    return {"files": checks, "passed": all(checks.values())}
