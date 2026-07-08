"""Temperature scaling on validation logits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class TemperatureScaler(nn.Module):
    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(torch.tensor(np.log(init_temperature), dtype=torch.float32))

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature


def fit_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    max_iter: int = 50,
    lr: float = 0.01,
) -> float:
    """Fit scalar temperature minimizing NLL on validation logits."""
    x = torch.tensor(logits, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.long)
    scaler = TemperatureScaler(1.0)
    optimizer = torch.optim.LBFGS([scaler.log_temperature], lr=lr, max_iter=max_iter)
    nll = nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = nll(scaler(x), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(scaler.temperature.item())


def apply_temperature(logits: np.ndarray | torch.Tensor, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("Temperature must be positive.")
    if isinstance(logits, torch.Tensor):
        logits = logits.detach().cpu().numpy()
    return logits / temperature


def save_temperature(path: Path, temperature: float, split: str = "validation") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"temperature": temperature, "fit_split": split, "method": "temperature_scaling"}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_temperature(path: str | Path) -> float:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return float(payload["temperature"])
