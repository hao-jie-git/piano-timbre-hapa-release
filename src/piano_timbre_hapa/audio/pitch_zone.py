"""Pitch normalization and bass/mid/treble zone labels for HAPA-lite."""

from __future__ import annotations

from typing import Any

PITCH_FORMATS = ("auto", "key_index", "one_based", "midi")
ZONE_NAMES = ("bass", "mid", "treble")

DEFAULT_BOUNDARIES: dict[str, list[int]] = {
    "bass": [0, 27],
    "mid": [28, 59],
    "treble": [60, 87],
}


def normalize_pitch_to_key_index(pitch: int | str, pitch_format: str = "auto") -> int:
    """Convert dataset pitch to 0-87 piano key index (A0=0)."""
    if pitch_format not in PITCH_FORMATS:
        raise ValueError(f"Unknown pitch_format '{pitch_format}'. Use one of {PITCH_FORMATS}.")

    if isinstance(pitch, str):
        pitch = pitch.strip()
        if not pitch:
            raise ValueError("Empty pitch string.")
        try:
            value = int(pitch)
        except ValueError as exc:
            raise ValueError(f"Cannot parse pitch string '{pitch}' as int.") from exc
    else:
        value = int(pitch)

    if pitch_format == "key_index":
        key_index = value
    elif pitch_format == "one_based":
        key_index = value - 1
    elif pitch_format == "midi":
        key_index = value - 21
    elif pitch_format == "auto":
        if 0 <= value <= 87:
            key_index = value
        elif 1 <= value <= 88:
            key_index = value - 1
        elif 21 <= value <= 108:
            key_index = value - 21
        else:
            raise ValueError(
                f"Pitch value {value} not in recognized ranges "
                "(0-87 key index, 1-88 one-based, 21-108 MIDI)."
            )
    else:
        raise ValueError(f"Unhandled pitch_format: {pitch_format}")

    if not 0 <= key_index <= 87:
        raise ValueError(f"key_index {key_index} out of range [0, 87] (from pitch={pitch!r}).")
    return key_index


def key_index_to_frequency(key_index: int) -> float:
    """A0=27.5 Hz at key_index=0."""
    if not 0 <= key_index <= 87:
        raise ValueError(f"key_index must be in [0, 87], got {key_index}.")
    return 27.5 * (2.0 ** (key_index / 12.0))


def _boundaries_from_config(boundaries: dict[str, list[int]] | None) -> dict[str, list[int]]:
    return boundaries if boundaries is not None else DEFAULT_BOUNDARIES


def key_index_to_zone(
    key_index: int,
    boundaries: dict[str, list[int]] | None = None,
) -> tuple[int, str]:
    """Return (zone_label, zone_name) for key_index."""
    if not 0 <= key_index <= 87:
        raise ValueError(f"key_index must be in [0, 87], got {key_index}.")

    bounds = _boundaries_from_config(boundaries)
    for zone_label, name in enumerate(ZONE_NAMES):
        low, high = bounds[name]
        if low <= key_index <= high:
            return zone_label, name

    raise ValueError(f"key_index {key_index} not covered by boundaries {bounds}.")


def pitch_to_zone(
    pitch: int | str,
    pitch_format: str = "auto",
    boundaries: dict[str, list[int]] | None = None,
) -> tuple[int, str, int]:
    """Return zone_label, zone_name, key_index."""
    key_index = normalize_pitch_to_key_index(pitch, pitch_format=pitch_format)
    zone_label, zone_name = key_index_to_zone(key_index, boundaries=boundaries)
    return zone_label, zone_name, key_index


def pitch_zone_config_from_dict(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Extract pitch_zone settings from YAML config."""
    cfg = cfg or {}
    return {
        "pitch_format": cfg.get("pitch_format", "auto"),
        "boundaries": cfg.get("boundaries", DEFAULT_BOUNDARIES),
    }
