"""HAPA deduplicated top-5 majority-vote ensemble classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from piano_timbre_hapa.data.harmonic_transforms import build_harmonic_input
from piano_timbre_hapa.utils.config import load_config
from piano_timbre_hapa.utils.paths import find_project_root, resolve_path

DEFAULT_MANIFEST = Path("configs/hapa_ensemble_top5.yaml")


@dataclass(frozen=True)
class EnsembleMemberSpec:
    trial_id: str
    config_path: Path
    checkpoint_path: Path


class _MemberModule(nn.Module):
    """Single HAPA member with its harmonic-input settings."""

    def __init__(
        self,
        trial_id: str,
        harmonic_cfg: dict[str, Any],
        model: nn.Module,
    ) -> None:
        super().__init__()
        self.trial_id = trial_id
        self.harmonic_cfg = harmonic_cfg
        self.net = model

    def build_input(self, raw_mel: torch.Tensor, key_index: int) -> torch.Tensor:
        """Build member-specific 3-channel harmonic input from raw Mel [1,H,W]."""
        h_cfg = {
            **self.harmonic_cfg,
            "n_mels": int(self.harmonic_cfg.get("n_mels", raw_mel.shape[-2])),
            "n_frames": int(self.harmonic_cfg.get("n_frames", raw_mel.shape[-1])),
        }
        harmonic_input, _ = build_harmonic_input(raw_mel, key_index, h_cfg)
        return harmonic_input


class HAPAEnsembleTop5Model(nn.Module):
    """Majority-vote ensemble over five deduplicated HAPA checkpoints."""

    def __init__(
        self,
        members: list[_MemberModule],
        num_classes: int = 8,
        vote: str = "majority",
    ) -> None:
        super().__init__()
        if len(members) != 5:
            raise ValueError(f"hapa_ensemble_top5 expects 5 members, got {len(members)}")
        if vote != "majority":
            raise ValueError(f"Unsupported vote mode: {vote}")
        self.num_classes = num_classes
        self.vote = vote
        self.members = nn.ModuleList(members)
        self.member_trial_ids = [m.trial_id for m in members]

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path | None = None,
        project_root: Path | None = None,
        device: torch.device | str = "cpu",
    ) -> HAPAEnsembleTop5Model:
        root = project_root or find_project_root()
        manifest = resolve_path(root, str(manifest_path or DEFAULT_MANIFEST))
        cfg = load_config(manifest)
        model_cfg = cfg.get("model", {})
        num_classes = int(model_cfg.get("num_piano_classes", 8))
        vote = str(model_cfg.get("vote", "majority"))

        member_modules: list[_MemberModule] = []
        for entry in cfg.get("members", []):
            trial_id = str(entry["trial_id"])
            config_path = resolve_path(root, str(entry["config"]))
            checkpoint_path = resolve_path(root, str(entry["checkpoint"]))
            member_modules.append(
                _load_member(trial_id, config_path, checkpoint_path, num_classes, device)
            )

        model = cls(member_modules, num_classes=num_classes, vote=vote)
        return model.to(device)

    def forward(
        self,
        x: torch.Tensor | dict[str, torch.Tensor | int | list[int]],
        key_index: torch.Tensor | None = None,
        return_member_logits: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        if isinstance(x, dict):
            image = x["image"]
            batch_key_index = x.get("key_index")
            if batch_key_index is None:
                raise ValueError(
                    "hapa_ensemble_top5 requires batch['key_index'] when forward receives a dict."
                )
            if not isinstance(batch_key_index, torch.Tensor):
                batch_key_index = torch.tensor(batch_key_index, device=image.device)
            return self._forward_impl(
                image,
                batch_key_index.to(image.device),
                return_member_logits=return_member_logits,
            )

        if key_index is None:
            raise ValueError(
                "hapa_ensemble_top5 requires key_index tensor (or a batch dict with key_index)."
            )
        return self._forward_impl(x, key_index.to(x.device), return_member_logits=return_member_logits)

    def _forward_impl(
        self,
        image: torch.Tensor,
        key_index: torch.Tensor,
        return_member_logits: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        raw_mel_batch = self._extract_raw_mel(image)
        batch_size = image.shape[0]
        device = image.device

        member_logits_list: list[torch.Tensor] = []
        for member in self.members:
            member_inputs: list[torch.Tensor] = []
            for b in range(batch_size):
                mel_1ch = raw_mel_batch[b].detach().cpu()
                ki = int(key_index[b].item())
                member_inputs.append(member.build_input(mel_1ch, ki))
            member_batch = torch.stack(member_inputs, dim=0).to(device)
            member_logits_list.append(member.net(member_batch)["logits"])

        member_logits = torch.stack(member_logits_list, dim=0)
        member_preds = member_logits.argmax(dim=2)
        vote_logits = self._majority_vote_logits(member_preds)
        output: dict[str, torch.Tensor | list[torch.Tensor] | None] = {
            "logits": vote_logits,
            "embedding": None,
            "zone_logits": None,
        }
        if return_member_logits:
            output["member_logits"] = member_logits_list
            output["member_preds"] = member_preds
        return output

    @staticmethod
    def _extract_raw_mel(image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError(f"Expected image [B,C,H,W], got {tuple(image.shape)}")
        if image.shape[1] == 1:
            return image
        return image[:, 0:1]

    def _majority_vote_logits(self, member_preds: torch.Tensor) -> torch.Tensor:
        """member_preds: [M, B] -> vote counts as pseudo-logits [B, C]."""
        num_members, batch_size = member_preds.shape
        counts = torch.zeros(batch_size, self.num_classes, device=member_preds.device)
        ones = torch.ones(batch_size, 1, device=member_preds.device, dtype=counts.dtype)
        for m in range(num_members):
            counts.scatter_add_(1, member_preds[m].unsqueeze(1), ones)
        return counts


def _load_member(
    trial_id: str,
    config_path: Path,
    checkpoint_path: Path,
    num_classes: int,
    device: torch.device | str,
) -> _MemberModule:
    from piano_timbre_hapa.models.model_factory import create_model

    if not config_path.is_file():
        raise FileNotFoundError(f"Member config not found: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Member checkpoint not found: {checkpoint_path}")

    cfg = load_config(config_path)
    model_cfg = cfg.get("model", {})
    harmonic_cfg = dict(cfg.get("harmonic_input", {}))
    if not harmonic_cfg.get("enabled", False):
        raise ValueError(f"Member {trial_id} harmonic_input.enabled must be true.")

    model = create_model(
        model_name=str(model_cfg.get("name", "hapa_full")),
        num_classes=int(model_cfg.get("num_piano_classes", num_classes)),
        pretrained=False,
        freeze_backbone=False,
        return_embedding=True,
        model_cfg=model_cfg,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    return _MemberModule(trial_id=trial_id, harmonic_cfg=harmonic_cfg, model=model)
