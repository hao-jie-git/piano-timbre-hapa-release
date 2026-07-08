"""Dual-protocol ablation experiment specifications.

ML baselines (M0/M1) use the 8_class audio-level protocol.
Deep learning ablations (A0–A6) use the eval slice-level protocol.

See prompts/cursor_round_21_ablation_experiments_prompt.md for protocol rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class DualProtocolAblationSpec:
    experiment_id: str
    display_name: str
    protocol: Literal["8_class", "eval"]
    model_family: Literal["ml", "cnn", "hapa_lite", "hapa_full"]
    config_path: str
    train_script: str | None
    eval_script: str
    # Module flags for reporting
    backbone: str
    use_focal_loss: bool
    use_class_weight: bool
    use_augmentation: bool
    use_zone_adversary: bool
    use_harmonic_mask: bool
    input_mode: str
    # Optional pre-trained checkpoint (skip train when set and --use-existing)
    existing_checkpoint: str | None = None
    existing_ml_config: str | None = None
    # Use when production checkpoint was trained with a different config than ablation yaml
    eval_config_path: str | None = None


DUAL_PROTOCOL_ABLATIONS: dict[str, DualProtocolAblationSpec] = {
    "M0": DualProtocolAblationSpec(
        experiment_id="M0",
        display_name="Random Forest (8_class)",
        protocol="8_class",
        model_family="ml",
        config_path="configs/ml_rf_full.yaml",
        train_script=None,
        eval_script="scripts/evaluate_ml_baseline.py",
        backbone="DSP+RF",
        use_focal_loss=False,
        use_class_weight=False,
        use_augmentation=False,
        use_zone_adversary=False,
        use_harmonic_mask=False,
        input_mode="dsp_features",
        existing_checkpoint="checkpoints/baselines/ml_rf_full/best_ml_model.joblib",
        existing_ml_config="configs/ml_rf_full.yaml",
    ),
    "M1": DualProtocolAblationSpec(
        experiment_id="M1",
        display_name="SVM-RBF (8_class)",
        protocol="8_class",
        model_family="ml",
        config_path="configs/ml_svm_full.yaml",
        train_script=None,
        eval_script="scripts/evaluate_ml_baseline.py",
        backbone="DSP+SVM",
        use_focal_loss=False,
        use_class_weight=False,
        use_augmentation=False,
        use_zone_adversary=False,
        use_harmonic_mask=False,
        input_mode="dsp_features",
        existing_checkpoint="checkpoints/baselines/ml_svm_full/best_ml_model.joblib",
        existing_ml_config="configs/ml_svm_full.yaml",
    ),
    "A0": DualProtocolAblationSpec(
        experiment_id="A0",
        display_name="Mel + SqueezeNet",
        protocol="eval",
        model_family="cnn",
        config_path="configs/ablations/A0_squeezenet_eval.yaml",
        train_script="scripts/train_cnn.py",
        eval_script="scripts/evaluate_cnn.py",
        backbone="squeezenet1_1",
        use_focal_loss=False,
        use_class_weight=False,
        use_augmentation=False,
        use_zone_adversary=False,
        use_harmonic_mask=False,
        input_mode="mel_only",
        existing_checkpoint="checkpoints/production/cnn_squeezenet_eval/best_model.pth",
        eval_config_path="configs/train_squeezenet.yaml",
    ),
    "A1": DualProtocolAblationSpec(
        experiment_id="A1",
        display_name="Mel + ResNet18",
        protocol="eval",
        model_family="cnn",
        config_path="configs/ablations/A1_resnet18_eval.yaml",
        train_script="scripts/train_cnn.py",
        eval_script="scripts/evaluate_cnn.py",
        backbone="resnet18",
        use_focal_loss=False,
        use_class_weight=False,
        use_augmentation=False,
        use_zone_adversary=False,
        use_harmonic_mask=False,
        input_mode="mel_only",
        existing_checkpoint="checkpoints/baselines/resnet18/best_model.pth",
        eval_config_path="configs/train_resnet18.yaml",
    ),
    "A2": DualProtocolAblationSpec(
        experiment_id="A2",
        display_name="ResNet18 + focal/class weight",
        protocol="eval",
        model_family="cnn",
        config_path="configs/ablations/A2_resnet18_focal.yaml",
        train_script="scripts/train_cnn.py",
        eval_script="scripts/evaluate_cnn.py",
        backbone="resnet18",
        use_focal_loss=True,
        use_class_weight=True,
        use_augmentation=False,
        use_zone_adversary=False,
        use_harmonic_mask=False,
        input_mode="mel_only",
    ),
    "A3": DualProtocolAblationSpec(
        experiment_id="A3",
        display_name="ResNet18 + focal + augmentation",
        protocol="eval",
        model_family="cnn",
        config_path="configs/ablations/A3_resnet18_focal_aug.yaml",
        train_script="scripts/train_cnn.py",
        eval_script="scripts/evaluate_cnn.py",
        backbone="resnet18",
        use_focal_loss=True,
        use_class_weight=True,
        use_augmentation=True,
        use_zone_adversary=False,
        use_harmonic_mask=False,
        input_mode="mel_only",
    ),
    "A4": DualProtocolAblationSpec(
        experiment_id="A4",
        display_name="HAPA-lite (zone adversary)",
        protocol="eval",
        model_family="hapa_lite",
        config_path="configs/ablations/A4_hapa_lite.yaml",
        train_script="scripts/train_hapa_lite.py",
        eval_script="scripts/evaluate_hapa_lite.py",
        backbone="resnet18",
        use_focal_loss=True,
        use_class_weight=False,
        use_augmentation=False,
        use_zone_adversary=True,
        use_harmonic_mask=False,
        input_mode="mel_only",
    ),
    "A5": DualProtocolAblationSpec(
        experiment_id="A5",
        display_name="Harmonic-only",
        protocol="eval",
        model_family="hapa_full",
        config_path="configs/ablations/A5_harmonic_only.yaml",
        train_script="scripts/train_hapa_full.py",
        eval_script="scripts/evaluate_hapa_full.py",
        backbone="resnet18",
        use_focal_loss=True,
        use_class_weight=False,
        use_augmentation=False,
        use_zone_adversary=False,
        use_harmonic_mask=True,
        input_mode="mel_harmonic",
    ),
    "A6": DualProtocolAblationSpec(
        experiment_id="A6",
        display_name="HAPA-full",
        protocol="eval",
        model_family="hapa_full",
        config_path="configs/ablations/A6_hapa_full.yaml",
        train_script="scripts/train_hapa_full.py",
        eval_script="scripts/evaluate_hapa_full.py",
        backbone="resnet18",
        use_focal_loss=True,
        use_class_weight=False,
        use_augmentation=False,
        use_zone_adversary=True,
        use_harmonic_mask=True,
        input_mode="mel_harmonic",
        existing_checkpoint="checkpoints/production/hapa_best/best_model.pth",
        eval_config_path="reports/final/hapa_search/configs/hapa_best.yaml",
    ),
}


def get_dual_protocol_spec(experiment_id: str) -> DualProtocolAblationSpec:
    key = experiment_id.upper()
    if key not in DUAL_PROTOCOL_ABLATIONS:
        known = ", ".join(sorted(DUAL_PROTOCOL_ABLATIONS))
        raise KeyError(f"Unknown dual-protocol ablation id: {experiment_id}. Known: {known}")
    return DUAL_PROTOCOL_ABLATIONS[key]
