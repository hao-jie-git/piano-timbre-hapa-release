"""Hyperparameter search space sampling for validation-only HPO."""

from __future__ import annotations

import itertools
import random
from typing import Any, Iterator


def _normalize_space(space: dict[str, Any]) -> dict[str, list[Any]]:
    normalized: dict[str, list[Any]] = {}
    for key, value in space.items():
        if isinstance(value, list):
            normalized[key] = value
        else:
            normalized[key] = [value]
    return normalized


def grid_trials(space: dict[str, Any], max_trials: int | None = None) -> list[dict[str, Any]]:
    """Enumerate grid combinations (capped by max_trials)."""
    normalized = _normalize_space(space)
    keys = list(normalized.keys())
    values = [normalized[k] for k in keys]
    trials: list[dict[str, Any]] = []
    for combo in itertools.product(*values):
        trials.append(dict(zip(keys, combo)))
        if max_trials is not None and len(trials) >= max_trials:
            break
    return trials


def random_trials(
    space: dict[str, Any],
    max_trials: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample random combinations from discrete search space."""
    normalized = _normalize_space(space)
    rng = random.Random(seed)
    trials: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    keys = list(normalized.keys())
    attempts = 0
    while len(trials) < max_trials and attempts < max_trials * 20:
        attempts += 1
        combo = tuple(rng.choice(normalized[k]) for k in keys)
        if combo in seen:
            continue
        seen.add(combo)
        trials.append(dict(zip(keys, combo)))
    return trials


def iter_trials(
    space: dict[str, Any],
    max_trials: int,
    seed: int = 42,
    strategy: str = "random",
) -> Iterator[dict[str, Any]]:
    """Yield trial parameter dicts."""
    if strategy == "grid":
        for trial in grid_trials(space, max_trials=max_trials):
            yield trial
    else:
        for trial in random_trials(space, max_trials=max_trials, seed=seed):
            yield trial
