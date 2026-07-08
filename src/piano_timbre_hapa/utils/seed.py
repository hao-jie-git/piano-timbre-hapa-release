"""Random seed utilities for reproducibility."""

from __future__ import annotations

import random


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch (if available).

    Args:
        seed: Random seed value.
    """
    random.seed(seed)

    try:
        import numpy as np
    except ImportError:
        np = None

    if np is not None:
        np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
