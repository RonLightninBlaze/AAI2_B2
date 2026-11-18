"""Frozen Task 2 architecture. No loading, preprocessing, or calibration here."""

import torch
from torch import nn


class ConnectivityCNN(nn.Module):
    """Map float32 [B,1,H,W] to raw [B,2] logits ordered [TD, ASD].

    The project data boundary is H=W=116. Adaptive pooling intentionally lets
    the architecture accept other spatial sizes (at least 4), for debugging.
    Matrix-index adjacency is not necessarily anatomical adjacency.
    """

    def __init__(self, dropout: float = 0.30):
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"Expected [B,1,H,W]; received {tuple(x.shape)}")
        if min(x.shape[-2:]) < 4:
            raise ValueError("Both spatial dimensions must be at least 4")
        if x.dtype != torch.float32:
            raise TypeError(f"Expected float32 connectivity; received {x.dtype}")
        return self.classifier(self.dropout(self.features(x).flatten(1)))


def count_parameters(model: nn.Module) -> int:
    """The unmodified v1 CNN has exactly 16,434 trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
