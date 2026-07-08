"""Logging utilities."""

from __future__ import annotations

import logging

_LOGGERS: dict[str, logging.Logger] = {}


def get_logger(name: str = "piano_timbre_hapa") -> logging.Logger:
    """Return a configured logger instance.

    Args:
        name: Logger name.

    Returns:
        Logger configured with a single console handler at INFO level.
    """
    if name in _LOGGERS:
        return _LOGGERS[name]

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    _LOGGERS[name] = logger
    return logger
