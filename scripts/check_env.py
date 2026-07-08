"""Environment check script for piano-timbre-hapa."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path


def _bootstrap_imports():
    """Bootstrap project imports from scripts directory."""
    scripts_dir = Path(__file__).resolve().parent
    project_root = scripts_dir.parent
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from piano_timbre_hapa.utils.config import load_config
    from piano_timbre_hapa.utils.logger import get_logger
    from piano_timbre_hapa.utils.paths import (
        apply_env_path_overrides,
        find_project_root,
        is_running_in_venv,
        load_dotenv_file,
    )

    return project_root, load_config, get_logger, load_dotenv_file, apply_env_path_overrides, is_running_in_venv


def try_import(module_name: str) -> tuple[bool, str | None]:
    """Attempt to import a module and return status with optional version."""
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        return False, str(exc)

    version = getattr(module, "__version__", None)
    if version is None:
        return True, None
    return True, str(version)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check project environment.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration YAML file.",
    )
    args = parser.parse_args()

    try:
        (
            project_root,
            load_config,
            get_logger,
            load_dotenv_file,
            apply_env_path_overrides,
            is_running_in_venv,
        ) = _bootstrap_imports()
    except ImportError:
        print(
            "ERROR: Could not import piano_timbre_hapa. "
            "Run `python -m pip install -e .` from the project root."
        )
        return 1

    logger = get_logger("check_env")
    env_source = load_dotenv_file(project_root)
    apply_env_path_overrides(project_root)

    cwd = Path.cwd().resolve()
    if cwd != project_root.resolve():
        logger.warning("Current working directory is not project root: %s", cwd)
    else:
        logger.info("Working directory is project root.")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path

    try:
        config = load_config(config_path)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    project_name = config.get("project", {}).get("name", "unknown")
    logger.info("Python version: %s", sys.version.split()[0])
    logger.info("Python executable: %s", sys.executable)
    logger.info("Running in .venv: %s", is_running_in_venv())
    logger.info("Project name: %s", project_name)
    logger.info("Project root: %s", project_root)

    if env_source is None:
        logger.warning(".env and .env.example not found; using defaults only.")
    elif env_source.name == ".env":
        logger.info(".env loaded: %s", env_source)
    else:
        logger.warning(".env missing; loaded defaults from .env.example")

    required_dirs = [
        project_root / "data" / "raw",
        project_root / "data" / "processed",
        project_root / "data" / "features",
        project_root / "outputs",
        project_root / "checkpoints",
    ]
    for directory in required_dirs:
        status = "OK" if directory.exists() else "MISSING"
        logger.info("Directory %s: %s", directory.name if directory.parent.name != str(project_root.name) else directory.relative_to(project_root), status)

    dependencies = [
        "numpy",
        "pandas",
        "sklearn",
        "scipy",
        "librosa",
        "matplotlib",
        "PIL",
        "torch",
        "torchvision",
        "torchaudio",
        "datasets",
        "huggingface_hub",
        "yaml",
        "dotenv",
    ]

    missing: list[str] = []
    for module_name in dependencies:
        ok, detail = try_import(module_name)
        if ok:
            if detail:
                logger.info("Dependency OK: %s (%s)", module_name, detail)
            else:
                logger.info("Dependency OK: %s", module_name)
        else:
            missing.append(module_name)
            logger.warning("Dependency MISSING: %s (%s)", module_name, detail)

    try:
        import torch

        logger.info("torch version: %s", torch.__version__)
        logger.info("CUDA available: %s", torch.cuda.is_available())
        if torch.cuda.is_available():
            logger.info("CUDA device count: %s", torch.cuda.device_count())
            logger.info("CUDA device name: %s", torch.cuda.get_device_name(0))
    except ImportError:
        logger.warning("torch is not installed; skipped CUDA check.")

    logger.info("HF_HOME: %s", os.getenv("HF_HOME", "(not set)"))
    logger.info("HF_DATASETS_CACHE: %s", os.getenv("HF_DATASETS_CACHE", "(not set)"))

    if missing:
        logger.error("Missing dependencies: %s", ", ".join(missing))
        logger.error("Install with: python -m pip install -r requirements.txt")
        return 1

    logger.info("Environment check completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
