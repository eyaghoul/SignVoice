"""Bidirectional GRU classifier for sign landmark sequences."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

# Support both direct script execution and package imports
try:
    from .config import CLASSES, DROPOUT, FEATURE_DIM, HIDDEN_SIZE, N_CLASSES, N_LAYERS
except ImportError:
    from config import CLASSES, DROPOUT, FEATURE_DIM, HIDDEN_SIZE, N_CLASSES, N_LAYERS


class SignGRU(nn.Module):
    def __init__(
        self,
        input_size: int = FEATURE_DIM,
        hidden_size: int = HIDDEN_SIZE,
        n_layers: int = N_LAYERS,
        n_classes: int = N_CLASSES,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        if input_size <= 0 or hidden_size <= 0 or n_layers <= 0 or n_classes <= 0:
            raise ValueError("Model dimensions must be positive")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.n_classes = n_classes
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        output_size = hidden_size * 2
        self.classifier = nn.Sequential(
            nn.LayerNorm(output_size),
            nn.Dropout(dropout),
            nn.Linear(output_size, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected (batch, frames, features), got {x.shape}")
        if x.shape[2] != self.input_size:
            raise ValueError(
                f"Expected feature dimension {self.input_size}, got {x.shape[2]}"
            )
        _, hidden = self.gru(x)
        final_hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.classifier(final_hidden)


def save_checkpoint(
    model: SignGRU,
    path: str | Path,
    *,
    epoch: int = 0,
    val_accuracy: float | None = None,
    classes: tuple[str, ...] | list[str] = CLASSES,
    extra: dict | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "classes": list(classes),
        "feature_dim": model.input_size,
        "n_frames": 30,
        "hidden_size": model.hidden_size,
        "n_layers": model.n_layers,
        "n_classes": model.n_classes,
        "bidirectional": True,
        "epoch": epoch,
        "val_accuracy": val_accuracy,
    }
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, path)
    return path


def load_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[SignGRU, list[str]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No trained model found at {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    classes = list(checkpoint["classes"])
    n_classes = int(checkpoint.get("n_classes", len(classes)))
    if classes != list(CLASSES) or n_classes != len(CLASSES):
        raise RuntimeError(
            f"Model class mismatch: checkpoint has {n_classes} classes "
            f"{classes}, but the application expects {len(CLASSES)}: "
            f"{list(CLASSES)}. Retrain with python src/train.py."
        )
    model = SignGRU(
        input_size=int(checkpoint["feature_dim"]),
        hidden_size=int(checkpoint["hidden_size"]),
        n_layers=int(checkpoint["n_layers"]),
        n_classes=n_classes,
        dropout=0.0,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, classes
