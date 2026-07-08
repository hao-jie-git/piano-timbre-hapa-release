"""Audit repository for files that should not be committed."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _is_forbidden_tracked_path(path: str) -> bool:
    if path == ".env" or path.endswith("/.env"):
        return True
    if path.startswith(".venv/") or "/.venv/" in path:
        return True
    if path.endswith((".pth", ".pt", ".ckpt")):
        return True
    if path.startswith("data/raw/") and not path.endswith(".gitkeep"):
        return True
    if path.startswith("outputs/") and not path.endswith(".gitkeep"):
        return True
    return False


def audit_git_index(project_root: Path) -> dict[str, Any]:
    import subprocess

    result = subprocess.run(
        ["git", "ls-files"],
        cwd=project_root,
        capture_output=True,
        text=True,
    )
    tracked = result.stdout.splitlines() if result.returncode == 0 else []
    violations = [path for path in tracked if _is_forbidden_tracked_path(path)]
    return {"violations": violations, "passed": len(violations) == 0}
