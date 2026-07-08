"""Registry of ablation experiment specifications."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AblationSpec:
    experiment_id: str
    model_name: str
    config_path: str
    train_script: str
    backbone: str
    use_focal_loss: bool
    use_class_weight: bool
    use_augmentation: bool
    use_zone_adversary: bool
    use_harmonic_mask: bool
    input_mode: str
    extra_args: dict[str, Any]


ABLATION_REGISTRY: dict[str, AblationSpec] = {
    "A0": AblationSpec(
        "A0", "mel_squeezenet", "configs/default.yaml", "scripts/train_cnn.py",
        "squeezenet1_1", False, False, False, False, False, "mel_only", {"model.name": "squeezenet1_1"},
    ),
    "A1": AblationSpec(
        "A1", "mel_resnet18", "configs/default.yaml", "scripts/train_cnn.py",
        "resnet18", False, False, False, False, False, "mel_only", {"model.name": "resnet18"},
    ),
    "A2": AblationSpec(
        "A2", "resnet18_focal", "configs/default.yaml", "scripts/train_cnn.py",
        "resnet18", True, False, False, False, False, "mel_only",
        {"model.name": "resnet18", "loss.name": "focal"},
    ),
    "A3": AblationSpec(
        "A3", "resnet18_focal_aug", "configs/default.yaml", "scripts/train_cnn.py",
        "resnet18", True, False, True, False, False, "mel_only",
        {"model.name": "resnet18", "loss.name": "focal", "data.augmentation.enabled": True},
    ),
    "A4": AblationSpec(
        "A4", "hapa_lite", "configs/hapa_lite.yaml", "scripts/train_hapa_lite.py",
        "resnet18", True, False, False, True, False, "mel_only", {},
    ),
    "A5": AblationSpec(
        "A5", "harmonic_only", "configs/harmonic_input.yaml", "scripts/train_hapa_lite.py",
        "resnet18", False, False, False, False, True, "mel_harmonic",
        {"harmonic_input.enabled": True, "model.name": "hapa_lite"},
    ),
    "A6": AblationSpec(
        "A6", "hapa_full", "configs/hapa_full.yaml", "scripts/train_hapa_full.py",
        "resnet18", True, False, False, True, True, "mel_harmonic", {},
    ),
}


def get_ablation_spec(experiment_id: str) -> AblationSpec:
    key = experiment_id.upper()
    if key not in ABLATION_REGISTRY:
        raise KeyError(f"Unknown ablation id: {experiment_id}. Known: {list(ABLATION_REGISTRY)}")
    return ABLATION_REGISTRY[key]
