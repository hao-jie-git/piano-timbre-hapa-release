"""Project path and environment helpers."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv


def find_project_root(start: Path | None = None) -> Path:
    """Locate project root by searching for pyproject.toml."""
    current = (start or Path.cwd()).resolve()
    if current.is_file():
        current = current.parent

    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("Could not locate project root (pyproject.toml not found).")


def load_dotenv_file(project_root: Path | None = None) -> Path | None:
    """Load .env if present, otherwise log via returned path hint only."""
    root = project_root or find_project_root()
    env_path = root / ".env"
    example_path = root / ".env.example"

    if env_path.is_file():
        load_dotenv(env_path, override=False)
        return env_path
    if example_path.is_file():
        load_dotenv(example_path, override=False)
        return example_path
    return None


def ensure_src_on_path(project_root: Path | None = None) -> Path:
    """Insert src directory into sys.path if needed."""
    root = project_root or find_project_root()
    src_dir = root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return src_dir


def is_running_in_venv() -> bool:
    """Return True if the current interpreter appears to be a virtual environment."""
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def resolve_path(project_root: Path, value: str) -> Path:
    """Resolve a config or env path relative to project root."""
    path = Path(value)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


# Canonical artifact locations (relative to project root).
REPORTS_FINAL = Path("reports/final")
REPORTS_THESIS_CH6 = Path("reports/thesis_chapter6")
REPORTS_TEST_EVAL = Path("reports/test_eval")
CHECKPOINTS_PRODUCTION = Path("checkpoints/production")
CHECKPOINTS_BASELINES = Path("checkpoints/baselines")
OUTPUTS_EXPERIMENTS = Path("outputs/experiments")

PRODUCTION_SQUEEZENET_EVAL_CKPT = (
    CHECKPOINTS_PRODUCTION / "cnn_squeezenet_eval" / "best_model.pth"
)
PRODUCTION_RESNET18_CH6_CKPT = (
    CHECKPOINTS_PRODUCTION / "cnn_resnet18_chapter6" / "best_model.pth"
)
PRODUCTION_RESNET18_CH6_CONFIG = (
    CHECKPOINTS_PRODUCTION / "cnn_resnet18_chapter6" / "config_resolved.yaml"
)

BACKBONE_CHECKPOINT_BY_METHOD: dict[str, Path] = {
    "SqueezeNet": CHECKPOINTS_BASELINES / "squeezenet1_1" / "best_model.pth",
    "ResNet18": PRODUCTION_RESNET18_CH6_CKPT,
    "ResNet34": CHECKPOINTS_BASELINES / "resnet34" / "best_model.pth",
    "EfficientNet": CHECKPOINTS_BASELINES / "efficientnet_b0" / "best_model.pth",
}

BACKBONE_CHECKPOINT_BY_DIR: dict[str, Path] = {
    "squeezenet1_1": CHECKPOINTS_BASELINES / "squeezenet1_1" / "best_model.pth",
    "resnet18": PRODUCTION_RESNET18_CH6_CKPT,
    "resnet34": CHECKPOINTS_BASELINES / "resnet34" / "best_model.pth",
    "efficientnet_b0": CHECKPOINTS_BASELINES / "efficientnet_b0" / "best_model.pth",
}

CNN_8CLASS_CHECKPOINT = CHECKPOINTS_BASELINES / "squeezenet_8class" / "best_model.pth"

SQUEEZENET_EVAL_TRAIN_LOG = (
    OUTPUTS_EXPERIMENTS / "20260528_002305_squeezenet_train_only_full" / "train_log.csv"
)


def backbone_checkpoint_rel(method: str) -> str:
    """Return a project-relative checkpoint path for chapter-6 backbone display names."""
    try:
        return BACKBONE_CHECKPOINT_BY_METHOD[method].as_posix()
    except KeyError as exc:
        raise KeyError(f"Unknown backbone method: {method}") from exc


def apply_env_path_overrides(project_root: Path) -> None:
    """Apply HF and PYTHONPATH overrides from environment variables."""
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        os.environ["HF_HOME"] = str(resolve_path(project_root, hf_home))

    hf_cache = os.getenv("HF_DATASETS_CACHE")
    if hf_cache:
        os.environ["HF_DATASETS_CACHE"] = str(resolve_path(project_root, hf_cache))

    pythonpath = os.getenv("PYTHONPATH")
    if pythonpath:
        for entry in pythonpath.split(os.pathsep):
            entry = entry.strip()
            if not entry:
                continue
            resolved = str(resolve_path(project_root, entry))
            if resolved not in sys.path:
                sys.path.insert(0, resolved)
